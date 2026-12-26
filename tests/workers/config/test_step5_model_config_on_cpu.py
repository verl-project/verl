# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config import HFModelConfig
from verl.workers.engine.fsdp.models.monkey_patch import supports_packed_cu_seqlens


@pytest.fixture
def step5_launch_config(tmp_path):
    """Capture the example's actual Bash arguments without starting Ray or the trainer."""
    script = Path(__file__).resolve().parents[3] / "examples/ascend_extras/gspo_trainer/run_step5_fsdp_turbo.sh"
    (tmp_path / "fsdp_turbo").mkdir()
    (tmp_path / "fsdp_turbo/fsdp_turbo.py").touch()
    env = {
        "PATH": os.environ["PATH"],
        "FSDPTURBO_ROOT": str(tmp_path),
        "MODEL_PATH": "/tmp/step5-ckpt",
        "TRAIN_FILE": "/tmp/train.parquet",
        "TEST_FILE": "/tmp/val.parquet",
    }
    command = r'python3() { printf "%s\0" "$@"; }; source "$0"'
    result = subprocess.run(["bash", "-c", command, str(script)], env=env, capture_output=True, text=True, check=True)
    args = result.stdout.rstrip("\0").split("\0")
    assert args[:2] == ["-m", "verl.trainer.main_ppo"]
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        return compose(config_name="ppo_trainer", overrides=args[2:])


def test_step5_config_loads_image_processor_and_turbo_model(tmp_path, step5_launch_config):
    pytest.importorskip("fsdp_turbo", exc_type=ModuleNotFoundError)
    from fsdp_turbo.models.step.step5 import Step5Config, Step5Processor, Step5VisionConfig, Step5VLConfig
    from fsdp_turbo.models.utils import get_model_by_name
    from PIL import Image
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import AutoConfig, PretrainedConfig, PreTrainedTokenizerFast

    from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
    from verl.workers.config import MtpConfig

    markers = ["<im_patch>", "<im_start>", "<im_end>", "<patch_start>", "<patch_end>", "<patch_newline>"]
    vocab = {token: index for index, token in enumerate(["<unk>", "image", *markers])}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.add_special_tokens(markers)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", pad_token="<unk>")
    tokenizer.chat_template = "{{ messages[0]['content'] }}"
    tokenizer.save_pretrained(tmp_path)
    vl_cfg = Step5VLConfig(
        architectures=["Step5ForConditionalGeneration"],
        text_config=Step5Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_nextn_predict_layers=0,
            num_attention_heads=2,
            num_attention_groups=2,
            head_dim=8,
            moe_layer_list=[1],
            moe_num_experts=4,
            moe_top_k=2,
            moe_intermediate_size=16,
            share_expert_dim=16,
            sparse_config=None,
        ),
        vision_config=Step5VisionConfig(image_size=28, patch_size=14, width=16, layers=1, heads=2),
        image_token_id=vocab["<im_patch>"],
        image_token_len=3,
        patch_token_len=2,
        freeze_vision_encoder=True,
        freeze_vision_projector=True,
    )
    vl_cfg.save_pretrained(tmp_path)

    config = step5_launch_config.actor_rollout_ref.model
    config.path = str(tmp_path)
    model_cfg = omega_conf_to_dataclass(config)
    assert type(model_cfg) is HFModelConfig
    assert isinstance(model_cfg.mtp, MtpConfig)
    assert isinstance(model_cfg.hf_config, Step5VLConfig)
    assert model_cfg.hf_config.text_config.ops["flash_attention"] == "ascendc"
    assert isinstance(model_cfg.processor, Step5Processor)
    text = model_cfg.processor.apply_chat_template([{"role": "user", "content": "<im_patch>image"}], tokenize=False)
    inputs = model_cfg.processor(text=text, images=Image.new("RGB", (28, 28)), return_tensors="pt")
    assert inputs.pixel_values.shape == (1, 3, 28, 28)
    prompt_ids = model_cfg.processor.collapse_image_tokens(inputs.input_ids[0].tolist())
    assert prompt_ids == [vocab["<im_patch>"], vocab["image"]]

    worker = SimpleNamespace(processor=model_cfg.processor, tokenizer=model_cfg.tokenizer)
    image = Image.new("RGB", (200, 100))
    tiled = model_cfg.processor(text=text, images=image, return_tensors="pt")
    output = SimpleNamespace(multi_modal_data={"images": [image]}, mm_processor_kwargs={})
    # A sampled image marker in the response does not refer to another input image.
    trajectory = torch.cat((tiled.input_ids, torch.tensor([[vocab["<im_patch>"]]])), dim=1)
    features = AgentLoopWorker._compute_multi_modal_inputs(worker, output, trajectory)
    torch.testing.assert_close(features["patch_pixel_values"], tiled.patch_pixel_values)
    positions = AgentLoopWorker._compute_position_ids(worker, inputs.input_ids, torch.ones_like(inputs.input_ids), {})
    torch.testing.assert_close(positions, torch.arange(inputs.input_ids.shape[1]).unsqueeze(0))

    # Another library can replace AutoConfig between trainer and rollout initialization.
    class OtherConfig(PretrainedConfig):
        model_type = Step5VLConfig.model_type

    AutoConfig.register(OtherConfig.model_type, OtherConfig, exist_ok=True)
    server_cfg = omega_conf_to_dataclass(config, dataclass_type=HFModelConfig)
    assert type(server_cfg) is HFModelConfig
    assert isinstance(server_cfg.hf_config, Step5VLConfig)
    assert isinstance(server_cfg.processor, Step5Processor)
    assert isinstance(server_cfg.mtp, MtpConfig)

    turbo_cls = get_model_by_name("step5")
    assert turbo_cls is not None
    meta_model = turbo_cls.from_pretrained_for_fsdp(config=model_cfg.hf_config, dtype=torch.bfloat16)
    assert all(p.is_meta for p in meta_model.parameters())
    assert supports_packed_cu_seqlens(meta_model) is True
    assert hasattr(meta_model.model.layers[1].moe, "experts")
    assert meta_model.model.layers[1].expert_merge_dtype == torch.bfloat16
    assert meta_model.model.layers[1].self_attn.indexer_projection_dtype == torch.float32
    assert meta_model.model.layers[1].self_attn.rope_compute_dtype == torch.float32
    assert meta_model.model.layers[1].moe.gate.weight.dtype == torch.float32
    assert meta_model.model.norm.weight.dtype == torch.float32
    assert meta_model.lm_head.weight.dtype == torch.bfloat16
    assert not any(p.requires_grad for p in meta_model.vision_model.parameters())
    assert not any(p.requires_grad for p in meta_model.vit_large_projector.parameters())


def test_launch_script_composes_cleanly_with_hydra(step5_launch_config):
    job = step5_launch_config
    cfg = job.actor_rollout_ref
    assert job.trainer.nnodes * job.trainer.n_gpus_per_node == 64
    assert (job.data.train_batch_size, job.data.val_batch_size) == (128, 300)
    assert job.algorithm.adv_estimator == "grpo"
    assert cfg.actor.policy_loss.loss_mode == "gspo"
    assert cfg.actor.loss_agg_mode == "seq-mean-token-mean"
    assert (cfg.actor.clip_ratio_low, cfg.actor.clip_ratio_high, cfg.actor.clip_ratio_c) == (3e-4, 4e-4, 10.0)
    assert cfg.actor.ppo_mini_batch_size == 32
    assert cfg.actor.ppo_max_token_len_per_gpu == cfg.rollout.log_prob_max_token_len_per_gpu == 6144
    assert cfg.rollout.n == 8
    assert cfg.rollout.tensor_model_parallel_size * cfg.rollout.data_parallel_size == cfg.rollout.expert_parallel_size
    assert cfg.rollout.name == "vllm"
    assert cfg.actor.fsdp_config.router_replay.mode == "R3"
    assert cfg.model._target_ == "verl.workers.config.HFModelConfig"
    assert cfg.model.external_lib == "fsdp_turbo.models.step.step5:register_step5_hf"
    assert not cfg.model.use_fused_kernels and not cfg.model.use_liger
    assert cfg.model.override_config.attn_implementation == "eager"
    assert cfg.model.use_remove_padding is True
    assert "use_deepep_layout" not in cfg.model.override_config
    turbo_dict = OmegaConf.to_container(cfg.actor.fsdp_config.turbo_config, resolve=True)
    modules = turbo_dict["distributed"]["fsdp_plan"]["apply_modules"]
    assert modules["model.layers.{*}"]["mp_policy"] == {
        "output_dtype": None,
        "cast_forward_inputs": False,
    }
    assert modules["model.norm"]["mp_policy"]["param_dtype"] == "fp32"
    assert all(set(options) <= {"mp_policy"} for options in modules.values())


def test_step5_turbo_plan(step5_launch_config):
    pytest.importorskip("fsdp_turbo", exc_type=ModuleNotFoundError)
    from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, _dict_to_dataclass
    from fsdp_turbo.utils.str_match import module_name_match

    cfg = step5_launch_config.actor_rollout_ref
    turbo_dict = OmegaConf.to_container(cfg.actor.fsdp_config.turbo_config, resolve=True)
    parsed_turbo = _dict_to_dataclass(FSDPTurboConfig, turbo_dict)
    assert parsed_turbo.distributed.ep_plan.use_swiglu is True
    assert parsed_turbo.distributed.ep_plan.dispatcher == "all2all"
    assert parsed_turbo.distributed.fully_shard_parallel_size == 64
    assert parsed_turbo.distributed.expert_parallel_size == 16
    assert parsed_turbo.distributed.expert_fully_shard_parallel_size == 4
    assert parsed_turbo.rl_accelerate.router_replay_plan.num_experts == 352
    assert not parsed_turbo.distributed.fsdp_plan.pin_memory
    assert cfg.ref.fsdp_config.turbo_config.distributed == cfg.actor.fsdp_config.turbo_config.distributed

    modules = parsed_turbo.distributed.fsdp_plan.apply_modules
    for pattern in modules:
        assert module_name_match(pattern, pattern.replace("{*}", "0"))
    assert modules["model.layers.{*}.moe.gate"] == modules["model.norm"]
    for name in ("q_norm", "k_norm", "sparse_indexer_w"):
        assert modules[f"model.layers.{{*}}.self_attn.{name}"]["mp_policy"]["param_dtype"] == "fp32"
    for name in ("sparse_indexer_q_norm", "sparse_indexer_k_norm"):
        assert modules[f"model.layers.{{*}}.self_attn.{name}"] == modules["model.layers.{*}"]
