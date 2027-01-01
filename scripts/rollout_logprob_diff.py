# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Rollout with vLLM / SGLang, recompute old_log_probs with Megatron or VeOmni, and report the rollout-vs-actor gap.

Exits non-zero if k3_kl exceeds --max-k3-kl. For multimodal models (detected via hf_processor),
automatically adds image prompts loaded into memory from docs/_static so all Ray nodes can access
them via DataProto, reports per-modality metrics, and enforces --max-k3-kl on each split as well.
Trailing arguments are passed to Hydra as config overrides.

Examples (8 GPUs):
    # bf16 rollout
    .venv/bin/python scripts/rollout_logprob_diff.py --model-path ~/models/Qwen3.5-0.8B
    # fp8 blockwise rollout on a MoE model
    .venv/bin/python scripts/rollout_logprob_diff.py --model-path ~/models/Qwen3.5-35B-A3B --ep 8 \\
        --quant-linear FP8_BLOCK --quant-moe FP8_BLOCK
    # VeOmni actor backend with FSDP2 CPU offload and R3 router replay
    .venv-vllm/bin/python scripts/rollout_logprob_diff.py --backend veomni \\
        --model-path ~/models/Qwen3.5-35B-A3B --ep 8 --enable-fsdp-offload --r3-router-replay
    # VeOmni actor backend on Qwen3.8-Flash-Next (PLE + EP sharded stream load)
    .venv-vllm/bin/python scripts/rollout_logprob_diff.py --backend veomni \\
        --model-path /mnt/efs/model/Qwen/Qwen3.8-Flash-Next --ep 8 --ple 8 --gen-tp 8 --r3-router-replay
    # MXFP8 rollout on Blackwell (linear only for a dense model, linear + MoE for a MoE model)
    .venv-vllm/bin/python scripts/rollout_logprob_diff.py --model-path ~/models/Qwen3.5-0.8B \\
        --quant-linear MXFP8 --quant-ignore 're:.*linear_attn\\.in_proj_[ab]$'
    .venv-vllm/bin/python scripts/rollout_logprob_diff.py --model-path ~/models/Qwen3.5-35B-A3B --ep 8 \\
        --quant-linear MXFP8 --quant-moe MXFP8 --qat-mode mxfp8 \\
        --quant-ignore 're:.*linear_attn\\.in_proj_[ab]$' \\
        --qat-ignore '*linear_attn.in_proj_a' --qat-ignore '*linear_attn.in_proj_b' \\
        --r3-router-replay
    # MXFP4 expert weights with dynamic MXFP8 expert activations
    .venv-vllm/bin/python scripts/rollout_logprob_diff.py --model-path ~/models/Qwen3.5-35B-A3B --ep 8 \\
        --quant-moe MXFP4 --qat-mode mxfp4 --r3-router-replay
    # NVFP4 W4A4 experts with per-token activations on FlashInfer TRT-LLM
    .venv-vllm/bin/python scripts/rollout_logprob_diff.py --model-path ~/models/Qwen3.5-35B-A3B --ep 8 \\
        --quant-moe NVFP4 --qat-mode nvfp4
    # same, with Megatron ModelOpt QAT fake-quantizing to the rollout scheme
    .venv/bin/python scripts/rollout_logprob_diff.py --model-path ~/models/Qwen3.5-35B-A3B --ep 8 \\
        --quant-linear FP8_BLOCK --quant-moe FP8_BLOCK --qat-mode fp8
    # SGLang rollout
    .venv-sglang/bin/python scripts/rollout_logprob_diff.py --engine sglang --model-path ~/models/Qwen3.5-35B-A3B \\
        --ep 8 --quant-linear FP8_BLOCK --quant-moe FP8_BLOCK
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import ray
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from PIL import Image

import verl
from verl.checkpoint_engine import CheckpointEngineManager, RolloutPoolHandle
from verl.experimental.agent_loop import AgentLoopManager
from verl.experimental.reward_loop import RewardLoopManager
from verl.protocol import DataProto
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup, ResourcePoolManager
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo.rollout_corr_helper import compute_offpolicy_metrics
from verl.trainer.ppo.utils import Role
from verl.trainer.utils.debug.metrics import calculate_debug_metrics
from verl.utils import hf_processor, omega_conf_to_dataclass
from verl.utils.distributed.device import get_device_name
from verl.utils.misc.fs import copy_to_local
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import left_right_2_no_padding, no_padding_2_padding
from verl.workers.engine_workers import ActorRolloutRefWorker
from verl.workers.rollout.llm_server import LLMServerManager

MULTIMODAL_PROMPT_LENGTH = 2048

QUESTIONS = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?",
    "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
    "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. "
    "Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. "
    "How much more money does Betty need to buy the wallet?",
    "James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year?",
    "Write a short poem about the ocean.",
    "Explain the difference between TCP and UDP in a few sentences.",
    "Let's play a role playing game. Your name is Alice, your favorite color is blue. Introduce yourself.",
    "What is the derivative of x^3 * sin(x)?",
]


def _resolve_static_dir() -> Path:
    for root in (Path(__file__).resolve().parent.parent, Path.cwd()):
        candidate = root / "docs" / "_static"
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not find docs/_static directory relative to scripts/rollout_logprob_diff.py or the current directory."
    )


def _load_static_rgb_image(static_dir: Path, filename: str, background: tuple[int, int, int]) -> Image.Image:
    # Load on the driver as an in-memory RGB PIL.Image so Ray serializes pixels inside DataProto
    # to every worker node without requiring shared local paths or external network access.
    with Image.open(static_dir / filename) as img:
        rgba = img.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (*background, 255))
        return Image.alpha_composite(canvas, rgba).convert("RGB")


def is_multimodal_model(config: DictConfig) -> bool:
    model_config = config.actor_rollout_ref.model
    tokenizer_path = model_config.get("tokenizer_path") or model_config.path
    local_tokenizer_path = copy_to_local(tokenizer_path, use_shm=bool(model_config.get("use_shm", False)))
    processor = hf_processor(local_tokenizer_path, trust_remote_code=bool(model_config.get("trust_remote_code", False)))
    return processor is not None and getattr(processor, "image_processor", None) is not None


def build_raw_prompts(include_multimodal: bool) -> list[list[dict]]:
    raw_prompts: list[list[dict]] = [[{"role": "user", "content": q}] for q in QUESTIONS]
    if not include_multimodal:
        return raw_prompts

    static_dir = _resolve_static_dir()
    icon = _load_static_rgb_image(static_dir, "verl-icon.png", (255, 255, 255))
    logo_light = _load_static_rgb_image(static_dir, "verl-logo-light.png", (255, 255, 255))
    logo_dark = _load_static_rgb_image(static_dir, "verl-logo-dark.png", (0, 0, 0))
    logo_portrait = logo_light.transpose(Image.Transpose.ROTATE_90)
    icon_small = icon.resize((256, 256))

    multimodal_prompts: list[list[dict]] = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": icon.copy()},
                    {"type": "text", "text": "Describe the shapes, colors, and overall design of this icon."},
                ],
            }
        ],
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": logo_light.copy()},
                    {"type": "text", "text": "What text appears in this logo, and what colors are used?"},
                ],
            }
        ],
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": logo_dark.copy()},
                    {"type": "text", "text": "Describe this logo, including its background, icon, and text."},
                ],
            }
        ],
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": logo_portrait.copy()},
                    {"type": "text", "text": "What is shown in this rotated image, and how is it oriented?"},
                ],
            }
        ],
        [
            {
                "role": "system",
                "content": "You are a concise visual assistant. Answer in two sentences.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": icon_small.copy()},
                    {"type": "text", "text": "Summarize the visual elements of this image."},
                ],
            },
        ],
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look carefully at the following logo:"},
                    {"type": "image", "image": logo_light.copy()},
                    {"type": "text", "text": "How many letters are in the text on the right, and what do they spell?"},
                ],
            }
        ],
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": logo_light.copy()},
                    {"type": "image", "image": logo_dark.copy()},
                    {"type": "text", "text": "Compare these two logos and briefly list the visual differences."},
                ],
            }
        ],
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": icon.copy()},
                    {"type": "image", "image": logo_dark.copy()},
                    {"type": "text", "text": "How is the first image related to the second image?"},
                ],
            }
        ],
    ]
    raw_prompts.extend(multimodal_prompts)
    return raw_prompts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default="~/models/Qwen3.5-35B-A3B")
    parser.add_argument("--backend", default="megatron", choices=["megatron", "veomni"], help="actor training backend")
    parser.add_argument("--engine", default="vllm", choices=["vllm", "sglang"])
    parser.add_argument("--n-gpus", type=int, default=8)
    parser.add_argument("--tp", type=int, default=2, help="Megatron tensor parallel size")
    parser.add_argument("--pp", type=int, default=1, help="Megatron pipeline parallel size")
    parser.add_argument("--cp", type=int, default=1, help="Megatron context / VeOmni Ulysses parallel size")
    parser.add_argument("--ep", type=int, default=1, help="Megatron / VeOmni expert parallel size")
    parser.add_argument("--ple", type=int, default=1, help="VeOmni PLE parallel size (e.g. 8 for Qwen3.8-Flash-Next)")
    parser.add_argument("--etp", type=int, default=1, help="Megatron expert tensor parallel size")
    parser.add_argument(
        "--enable-fsdp-offload",
        action="store_true",
        help="use FSDP2 CPUOffloadPolicy on the VeOmni actor instead of manual param/optimizer offload",
    )
    parser.add_argument("--gen-tp", type=int, default=2, help="rollout tensor parallel size")
    parser.add_argument("--quant-linear", default=None, help="rollout.quantization.linear preset: FP8_BLOCK or MXFP8")
    parser.add_argument(
        "--quant-moe",
        default=None,
        help="rollout.quantization.moe preset: FP8_BLOCK, MXFP8, MXFP4, or NVFP4",
    )
    parser.add_argument(
        "--quant-ignore",
        action="append",
        default=[],
        help='extra rollout ignore pattern; repeat as needed, e.g. "re:.*linear_attn\\\\.in_proj_[ab]$"',
    )
    parser.add_argument("--qat-mode", default=None, help="Megatron ModelOpt QAT mode matching the rollout")
    parser.add_argument(
        "--qat-ignore",
        action="append",
        default=[],
        help="extra Megatron ModelOpt fnmatch ignore pattern; repeat as needed",
    )
    parser.add_argument(
        "--r3-router-replay",
        action="store_true",
        help="replay rollout expert choices in the actor log-prob recomputation",
    )
    parser.add_argument(
        "--refit-rounds",
        type=int,
        default=1,
        help="generate and measure after this many consecutive live-engine weight refits",
    )
    parser.add_argument("--max-k3-kl", type=float, default=1e-2)
    parser.add_argument("--output-json", default=None, help="optional file path to write the metrics JSON")
    parser.add_argument("overrides", nargs="*", help="extra Hydra overrides, e.g. actor_rollout_ref.rollout.n=8")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> tuple[DictConfig, bool]:
    if args.enable_fsdp_offload and args.backend != "veomni":
        raise ValueError("--enable-fsdp-offload is only supported with --backend veomni")
    if args.ple > 1 and args.backend != "veomni":
        raise ValueError("--ple > 1 is only supported with --backend veomni")
    if args.enable_fsdp_offload and args.ple > 1:
        raise ValueError(
            "--enable-fsdp-offload cannot be combined with --ple > 1 "
            "(VeOmni persistent ExtraParallel parameters use manual param/optimizer offload)"
        )
    if args.qat_mode and args.backend != "megatron":
        raise ValueError(
            "--qat-mode (ModelOpt QAT) requires --backend megatron; "
            "for --backend veomni pass actor_rollout_ref.actor.veomni.*_implementation overrides"
        )

    if args.backend == "megatron":
        engine_overrides = [
            "model_engine=megatron",
            "actor_rollout_ref.actor.megatron.use_remove_padding=True",
            f"actor_rollout_ref.actor.megatron.tensor_model_parallel_size={args.tp}",
            f"actor_rollout_ref.actor.megatron.pipeline_model_parallel_size={args.pp}",
            f"actor_rollout_ref.actor.megatron.context_parallel_size={args.cp}",
            f"actor_rollout_ref.actor.megatron.expert_model_parallel_size={args.ep}",
            f"actor_rollout_ref.actor.megatron.expert_tensor_parallel_size={args.etp}",
            "actor_rollout_ref.actor.megatron.param_offload=True",
            "actor_rollout_ref.actor.megatron.optimizer_offload=True",
            "++actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=auto",
            "+actor_rollout_ref.actor.megatron.override_transformer_config.moe_permute_fusion=True",
            "+actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm=True",
        ]
    else:
        offload_overrides = (
            [
                "actor_rollout_ref.actor.veomni.enable_fsdp_offload=True",
                "actor_rollout_ref.actor.veomni.param_offload=False",
                "actor_rollout_ref.actor.veomni.optimizer_offload=False",
            ]
            if args.enable_fsdp_offload
            else [
                "actor_rollout_ref.actor.veomni.enable_fsdp_offload=False",
                "actor_rollout_ref.actor.veomni.param_offload=True",
                "actor_rollout_ref.actor.veomni.optimizer_offload=True",
            ]
        )
        engine_overrides = [
            "model_engine=veomni",
            "actor_rollout_ref.model.use_remove_padding=True",
            *offload_overrides,
            "actor_rollout_ref.actor.veomni.enable_full_shard=True",
            f"actor_rollout_ref.actor.veomni.ulysses_parallel_size={args.cp}",
            f"actor_rollout_ref.actor.veomni.expert_parallel_size={args.ep}",
            f"actor_rollout_ref.actor.veomni.ple_parallel_size={args.ple}",
            "actor_rollout_ref.actor.veomni.moe_implementation=fused_triton",
            "actor_rollout_ref.actor.veomni.attn_implementation=flash_attention_2",
            "actor_rollout_ref.actor.veomni.rms_norm_gated_implementation=fla",
            "actor_rollout_ref.actor.veomni.causal_conv1d_implementation=fla",
            "actor_rollout_ref.actor.veomni.chunk_gated_delta_rule_implementation=fla",
        ]

    config_dir = os.path.join(os.path.dirname(verl.__file__), "trainer", "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(
            config_name="ppo_trainer",
            overrides=[
                *engine_overrides,
                f"trainer.n_gpus_per_node={args.n_gpus}",
                "trainer.nnodes=1",
                "actor_rollout_ref.actor.optim.total_training_steps=1",
                "actor_rollout_ref.actor.use_dynamic_bsz=True",
                f"actor_rollout_ref.rollout.name={args.engine}",
                "actor_rollout_ref.rollout.mode=async",
                f"actor_rollout_ref.rollout.tensor_model_parallel_size={args.gen_tp}",
                "actor_rollout_ref.rollout.gpu_memory_utilization=0.6",
                "actor_rollout_ref.rollout.prompt_length=1024",
                "actor_rollout_ref.rollout.response_length=2048",
                "actor_rollout_ref.rollout.n=4",
                "actor_rollout_ref.rollout.agent.num_workers=2",
                "actor_rollout_ref.rollout.skip_tokenizer_init=True",
                *args.overrides,
            ],
        )

    config.actor_rollout_ref.model.path = os.path.expanduser(args.model_path)
    config.actor_rollout_ref.rollout.quantization.linear = args.quant_linear
    config.actor_rollout_ref.rollout.quantization.moe = args.quant_moe
    config.actor_rollout_ref.rollout.quantization.ignore = args.quant_ignore
    if args.qat_mode:
        config.actor_rollout_ref.actor.megatron.qat.enable = True
        config.actor_rollout_ref.actor.megatron.qat.mode = args.qat_mode
        config.actor_rollout_ref.actor.megatron.qat.ignore_patterns = [
            *config.actor_rollout_ref.actor.megatron.qat.ignore_patterns,
            *args.qat_ignore,
        ]
    if args.r3_router_replay:
        if args.backend == "megatron":
            config.actor_rollout_ref.actor.megatron.router_replay.mode = "R3"
        else:
            config.actor_rollout_ref.actor.veomni.router_replay.mode = "R3"
        config.actor_rollout_ref.rollout.enable_rollout_routing_replay = True

    multimodal = is_multimodal_model(config)
    has_prompt_length_override = any(
        override.lstrip("+").split("=", 1)[0] == "actor_rollout_ref.rollout.prompt_length"
        for override in args.overrides
    )
    if multimodal and not has_prompt_length_override:
        config.actor_rollout_ref.rollout.prompt_length = max(
            int(config.actor_rollout_ref.rollout.prompt_length), MULTIMODAL_PROMPT_LENGTH
        )
    return config, multimodal


def init_workers(config: DictConfig) -> tuple[AgentLoopManager, RayWorkerGroup, CheckpointEngineManager, dict]:
    """Hybrid actor/rollout workers + agent loop, without reward model."""
    pool_id = "global_pool"
    resource_pool_manager = ResourcePoolManager(
        resource_pool_spec={pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes},
        mapping={Role.ActorRollout: pool_id},
    )
    resource_pool_manager.create_resource_pool()
    resource_pool = resource_pool_manager.get_resource_pool(Role.ActorRollout)

    class_dict = {
        "actor_rollout": RayClassWithInitArgs(
            cls=ray.remote(ActorRolloutRefWorker), config=config.actor_rollout_ref, role="actor_rollout"
        )
    }
    wg_dict = RayWorkerGroup(
        resource_pool=resource_pool,
        ray_cls_with_init=create_colocated_worker_cls(class_dict=class_dict),
        device_name=get_device_name(),
    )
    actor_rollout_wg = wg_dict.spawn(prefix_set=class_dict.keys())["actor_rollout"]
    actor_rollout_wg.init_model()

    reward_loop_manager = RewardLoopManager(config=config, rm_resource_pool=None)
    llm_server_manager = LLMServerManager.create(config=config)
    ray.get(llm_server_manager.init_hybrid_pool.remote(worker_handles=actor_rollout_wg.workers))
    agent_loop_manager = AgentLoopManager.create(
        config=config,
        llm_client=LLMServerManager.build_client(llm_server_manager, config),
        reward_loop_worker_handles=reward_loop_manager.reward_loop_workers,
    )
    checkpoint_manager = CheckpointEngineManager(
        config=omega_conf_to_dataclass(config.actor_rollout_ref.rollout.checkpoint_engine),
        actor_wg=actor_rollout_wg,
        rollout=RolloutPoolHandle(llm_server_manager, LLMServerManager.HYBRID_POOL),
    )
    checkpoint_manager.sleep_replicas()
    t0 = time.perf_counter()
    sync_metrics = checkpoint_manager.update_weights() or {}
    sync_s = time.perf_counter() - t0
    print(f"[timing] refit round 1 update_weights: {sync_s:.2f}s (metrics={sync_metrics})", flush=True)
    return (
        agent_loop_manager,
        actor_rollout_wg,
        checkpoint_manager,
        {"sync_time_s": sync_s, "sync_metrics": sync_metrics},
    )


def compute_old_log_prob(actor_rollout_wg: RayWorkerGroup, batch: DataProto) -> DataProto:
    """Same as RayPPOTrainer._compute_old_log_prob."""
    batch_td = left_right_2_no_padding(batch.to_tensordict())
    tu.assign_non_tensor(batch_td, calculate_entropy=True, compute_loss=False)
    output = actor_rollout_wg.compute_log_prob(batch_td)
    log_probs = no_padding_2_padding(tu.get(output, "log_probs"), batch_td)
    return DataProto.from_tensordict(tu.get_tensordict({"old_log_probs": log_probs.float()}))


def compute_metrics(result: DataProto) -> dict:
    old_log_probs = result.batch["old_log_probs"]
    rollout_log_probs = result.batch["rollout_log_probs"]
    response_mask = result.batch["response_mask"].bool()

    metrics = compute_offpolicy_metrics(
        old_log_prob=old_log_probs, rollout_log_prob=rollout_log_probs, response_mask=response_mask
    )
    metrics.update(calculate_debug_metrics(result))
    log_prob_abs_diff = (old_log_probs - rollout_log_probs).abs()[response_mask]
    metrics["log_prob_abs_diff_mean"] = log_prob_abs_diff.mean().item()
    metrics["log_prob_abs_diff_max"] = log_prob_abs_diff.max().item()
    metrics["num_response_tokens"] = int(response_mask.sum().item())
    return metrics


def _check_threshold(label: str, split_metrics: dict, max_k3_kl: float) -> str | None:
    kl = split_metrics["kl"]
    k3_kl = split_metrics["k3_kl"]
    if not (np.isfinite(kl) and np.isfinite(k3_kl)) or k3_kl >= max_k3_kl:
        return f"{label}: k3_kl {k3_kl} (kl {kl}, threshold {max_k3_kl})"
    return None


def main() -> int:
    args = parse_args()
    if args.refit_rounds < 1:
        raise ValueError("--refit-rounds must be at least 1")
    config, multimodal = build_config(args)

    raw_prompts = build_raw_prompts(include_multimodal=multimodal)
    num_text_prompts = len(QUESTIONS)
    num_mm_prompts = len(raw_prompts) - num_text_prompts

    if os.environ.get("RAY_ADDRESS"):
        # Running inside an existing Ray cluster (e.g. via `ray job submit --runtime-env ...`):
        # attach without overriding the job's runtime_env (pip packages, py_modules, device env vars).
        ray.init(address="auto")
    else:
        ray.init(
            runtime_env={
                "env_vars": {
                    "TOKENIZERS_PARALLELISM": "true",
                    "NCCL_DEBUG": "WARN",
                    "VLLM_LOGGING_LEVEL": "INFO",
                    "VEOMNI_VERBOSITY": os.environ.get("VEOMNI_VERBOSITY", "WARNING"),
                    "VLLM_USE_V1": "1",
                    "VLLM_ALLREDUCE_USE_SYMM_MEM": "0",
                    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                }
            }
        )
    agent_loop_manager, actor_rollout_wg, checkpoint_manager, first_sync = init_workers(config)

    raw_prompt_arr = np.empty(len(raw_prompts), dtype=object)
    raw_prompt_arr[:] = raw_prompts
    batch = DataProto(
        non_tensor_batch={
            "raw_prompt": raw_prompt_arr,
            "agent_name": np.array(["single_turn_agent"] * len(raw_prompts)),
            "data_source": np.array(["openai/gsm8k"] * len(raw_prompts)),
            "reward_model": np.array([{"style": "rule", "ground_truth": "1.0"}] * len(raw_prompts)),
        },
    ).repeat(config.actor_rollout_ref.rollout.n)

    refit_runs = []
    for round_index in range(args.refit_rounds):
        if round_index:
            t0 = time.perf_counter()
            sync_metrics = checkpoint_manager.update_weights() or {}
            sync_s = time.perf_counter() - t0
            print(
                f"[timing] refit round {round_index + 1} update_weights: {sync_s:.2f}s (metrics={sync_metrics})",
                flush=True,
            )
            round_sync = {"sync_time_s": sync_s, "sync_metrics": sync_metrics}
        else:
            round_sync = first_sync
        result = agent_loop_manager.generate_sequences(prompts=batch)
        checkpoint_manager.sleep_replicas()
        result.meta_info.pop("timing", None)

        result.meta_info["temperature"] = config.actor_rollout_ref.rollout.temperature
        result.meta_info["global_token_num"] = torch.sum(result.batch["attention_mask"], dim=-1).tolist()
        result = result.union(compute_old_log_prob(actor_rollout_wg, result))

        metrics = compute_metrics(result)
        metrics["sync_time_s"] = round_sync["sync_time_s"]
        if round_sync["sync_metrics"]:
            metrics["sync_metrics"] = round_sync["sync_metrics"]
        metrics["multimodal"] = multimodal
        if multimodal:
            mm_inputs = result.non_tensor_batch.get("multi_modal_inputs")
            if mm_inputs is None:
                raise RuntimeError("Multimodal prompts were enabled, but result has no multi_modal_inputs.")
            mm_mask = np.array([bool(item) for item in mm_inputs], dtype=bool)
            expected_mm = num_mm_prompts * config.actor_rollout_ref.rollout.n
            expected_text = num_text_prompts * config.actor_rollout_ref.rollout.n
            if int(mm_mask.sum()) != expected_mm or int((~mm_mask).sum()) != expected_text:
                raise RuntimeError(
                    f"Unexpected multimodal sample split: got {int(mm_mask.sum())} multimodal and "
                    f"{int((~mm_mask).sum())} text samples, expected {expected_mm} and {expected_text}."
                )
            metrics["by_modality"] = {
                "text": compute_metrics(result.select_idxs(~mm_mask)),
                "multimodal": compute_metrics(result.select_idxs(mm_mask)),
            }
        refit_runs.append(metrics)

    metrics = dict(refit_runs[-1])
    if len(refit_runs) > 1:
        metrics["refit_runs"] = refit_runs
    metrics_json = json.dumps(metrics, indent=2)
    if args.output_json:
        with open(os.path.expanduser(args.output_json), "w") as f:
            f.write(metrics_json + "\n")
    print(metrics_json)
    ray.shutdown()

    failures = []
    if err := _check_threshold("overall", metrics, args.max_k3_kl):
        failures.append(err)
    for modality, split_metrics in metrics.get("by_modality", {}).items():
        if err := _check_threshold(modality, split_metrics, args.max_k3_kl):
            failures.append(err)
    if failures:
        print(f"FAILED: {'; '.join(failures)}")
        return 1
    print("PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
