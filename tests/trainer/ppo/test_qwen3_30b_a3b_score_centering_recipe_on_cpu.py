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

"""CPU validation for the Qwen3-30B-A3B 32K Score Centering recipe script and EOSNaiveRewardManager."""

import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

import verl.experimental.reward_loop  # noqa: F401 - break reward <-> reward_loop import order
from verl import DataProto
from verl.trainer.ppo.reward import load_reward_manager
from verl.trainer.utils.config import validate_config

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPE_SCRIPT = REPO_ROOT / "examples" / "rollout_correction" / "run_qwen3_30b_a3b_score_centering.sh"
REWARD_MANAGER_REL = "examples/rollout_correction/eos_reward_manager.py"


def _capture_script_overrides(env_overrides: dict[str, str], tmp_path: Path, cli_args: list[str] | None = None):
    """Run the recipe shell script against a stub python3 to capture emitted Hydra overrides."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    out_file = tmp_path / "args.txt"
    fake_python = bin_dir / "python3"
    fake_python.write_text(
        "#!/usr/bin/env bash\n" + 'printf "%s\\n" "$@" > "' + str(out_file) + '"\n',
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env.update(
        {
            "VERL_USE_UV": "0",
            "PATH": f"{bin_dir}:{env.get('PATH', '')}",
            **env_overrides,
        }
    )
    cmd = ["bash", str(RECIPE_SCRIPT), *(cli_args or [])]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    if proc.returncode == 0:
        lines = out_file.read_text(encoding="utf-8").splitlines()
        assert lines[:2] == ["-m", "verl.trainer.main_ppo"]
        proc.overrides = lines[2:]
    return proc


@pytest.mark.parametrize(
    "sc_mode, expected_is, expected_threshold",
    [
        ("sc", None, 2.0),
        ("sc_tis", "token", 2.0),
        ("sc_mis", "token", "0.5_5.0"),
    ],
)
def test_qwen3_30b_a3b_score_centering_default_backend_tilelang_and_fp8_rollout(
    sc_mode, expected_is, expected_threshold, tmp_path
):
    """Verify default Megatron + TileLang fused head + FP8_BLOCK rollout + BF16 KV cache across SC modes."""
    proc = _capture_script_overrides({"SC_MODE": sc_mode}, tmp_path)
    assert proc.returncode == 0, proc.stderr

    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=proc.overrides)

    validate_config(cfg, use_reference_policy=False, use_critic=False)
    assert cfg.actor_rollout_ref.actor.strategy == "megatron"
    mc = cfg.actor_rollout_ref.actor.megatron
    assert mc.tensor_model_parallel_size == 1
    assert mc.pipeline_model_parallel_size == 1
    assert mc.context_parallel_size == 4
    assert mc.expert_model_parallel_size == 8
    assert mc.expert_tensor_parallel_size == 1
    assert mc.sequence_parallel is False
    assert mc.use_dist_checkpointing is False
    assert cfg.actor_rollout_ref.model.use_fused_kernels is True
    assert cfg.actor_rollout_ref.actor.use_fused_kernels is True
    assert cfg.actor_rollout_ref.model.fused_kernel_options.impl_backend == "tilelang"
    assert cfg.actor_rollout_ref.model.use_remove_padding is True
    assert cfg.actor_rollout_ref.actor.loss_agg_mode == "seq-mean-token-sum-norm"
    assert cfg.actor_rollout_ref.actor.loss_scale_factor == 16384
    assert cfg.actor_rollout_ref.rollout.topk_log_probs == 128
    assert cfg.actor_rollout_ref.rollout.tensor_model_parallel_size == 4
    assert cfg.actor_rollout_ref.rollout.expert_parallel_size == 4
    assert cfg.actor_rollout_ref.rollout.gpu_memory_utilization == 0.8
    assert cfg.actor_rollout_ref.rollout.checkpoint_engine.backend == "naive"
    assert cfg.actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes == 2048
    assert cfg.actor_rollout_ref.rollout.quantization.linear is None
    assert cfg.actor_rollout_ref.rollout.quantization.moe == "FP8_BLOCK"
    assert cfg.actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype == "auto"
    assert cfg.data.seed == 42
    assert mc.seed == 42
    assert cfg.actor_rollout_ref.rollout.seed == 42
    assert cfg.reward.preset == "math_dapo"
    assert cfg.reward.reward_manager.source == "importlib"
    assert cfg.reward.reward_manager.name == "EOSNaiveRewardManager"
    assert cfg.reward.reward_manager.module.path == REWARD_MANAGER_REL
    assert cfg.reward.reward_kwargs.missing_eos_reward == -1.0
    assert cfg.data.train_files.endswith("dapo_filter/train/dapo_filter.parquet")
    assert cfg.data.val_files.endswith("aime2024-2026.parquet")
    assert cfg.data.max_prompt_length == 1024
    assert cfg.data.max_response_length == 31744
    assert cfg.actor_rollout_ref.rollout.max_model_len == 32768
    assert cfg.trainer.use_v1 is True
    assert cfg.trainer.v1.trainer_mode == "colocate_async"
    assert cfg.trainer.v1.colocate_async.watermark_batches == 4
    assert cfg.algorithm.adv_estimator == "rloo"
    assert cfg.trainer.test_freq == -1
    assert cfg.trainer.val_before_train is False
    assert cfg.trainer.save_freq == 80

    for rc in (cfg.algorithm.rollout_correction, cfg.actor_rollout_ref.actor.policy_loss.rollout_correction):
        assert rc.score_centering is True
        assert rc.bypass_mode is True
        assert rc.loss_type == "reinforce"
        assert rc.rollout_is == expected_is
        assert rc.rollout_is_threshold == expected_threshold


@pytest.mark.parametrize(
    "train_backend, expected_strategy, expected_max_tokens, expected_quant_moe",
    [
        ("megatron", "megatron", 32768, "FP8_BLOCK"),
        ("veomni", "veomni", 32768, "FP8_BLOCK"),
        ("fsdp2", "fsdp2", 16384, None),
    ],
)
def test_qwen3_30b_a3b_score_centering_backend_toggles(
    train_backend, expected_strategy, expected_max_tokens, expected_quant_moe, tmp_path
):
    """Verify TRAIN_BACKEND=megatron, veomni, and fsdp2 compose and validate with TileLang fused kernels."""
    proc = _capture_script_overrides({"SC_MODE": "sc_tis", "TRAIN_BACKEND": train_backend}, tmp_path)
    assert proc.returncode == 0, proc.stderr

    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=proc.overrides)

    validate_config(cfg, use_reference_policy=False, use_critic=False)
    assert cfg.actor_rollout_ref.actor.strategy == expected_strategy
    assert cfg.actor_rollout_ref.model.use_fused_kernels is True
    assert cfg.actor_rollout_ref.model.fused_kernel_options.impl_backend == "tilelang"
    assert cfg.actor_rollout_ref.actor.ppo_max_token_len_per_gpu == expected_max_tokens
    assert cfg.actor_rollout_ref.rollout.quantization.moe == expected_quant_moe
    assert cfg.actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype == "auto"
    if train_backend == "veomni":
        assert cfg.actor_rollout_ref.actor.veomni.ulysses_parallel_size == 4
        assert cfg.actor_rollout_ref.actor.veomni.expert_parallel_size == 8
    elif train_backend == "megatron":
        mc = cfg.actor_rollout_ref.actor.megatron
        assert mc.tensor_model_parallel_size == 1
        assert mc.pipeline_model_parallel_size == 1
        assert mc.context_parallel_size == 4
        assert mc.expert_model_parallel_size == 8
        assert mc.expert_tensor_parallel_size == 1
        assert mc.sequence_parallel is False
        assert mc.override_transformer_config.moe_token_dispatcher_type == "flex"
        assert mc.override_transformer_config.moe_flex_dispatcher_backend == "deepep"
        assert mc.override_transformer_config.apply_rope_fusion is True
        assert mc.override_transformer_config.gradient_accumulation_fusion is True
        assert mc.override_ddp_config.overlap_grad_reduce is True
    elif train_backend == "fsdp2":
        assert cfg.actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size == 8


def test_recipe_seed_and_rollout_overrides(tmp_path):
    proc = _capture_script_overrides(
        {
            "SEED": "17",
            "ROLLOUT_TP": "2",
            "ROLLOUT_GPU_MEM_UTIL": "0.85",
            "ROLLOUT_QUANT_MOE": "FP8_BLOCK",
            "ROLLOUT_KV_CACHE_DTYPE": "fp8_e4m3",
            "WATERMARK_BATCHES": "3",
            "TRAIN_BACKEND": "megatron",
        },
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=proc.overrides)
    validate_config(cfg, use_reference_policy=False, use_critic=False)
    assert cfg.data.seed == 17
    assert cfg.actor_rollout_ref.actor.megatron.seed == 17
    assert cfg.actor_rollout_ref.rollout.seed == 17
    assert cfg.actor_rollout_ref.rollout.tensor_model_parallel_size == 2
    assert cfg.actor_rollout_ref.rollout.expert_parallel_size == 2
    assert cfg.actor_rollout_ref.rollout.gpu_memory_utilization == 0.85
    assert cfg.actor_rollout_ref.rollout.quantization.moe == "FP8_BLOCK"
    assert cfg.actor_rollout_ref.rollout.quantization.moe_activation is None
    assert cfg.actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype == "fp8_e4m3"
    assert cfg.trainer.v1.colocate_async.watermark_batches == 3


@pytest.mark.parametrize(
    ("quant_moe", "quant_act"),
    [("MXFP4", "bf16"), ("MXFP4A16", "null")],
)
def test_recipe_mxfp4_w4a16_rollout_overrides(tmp_path, quant_moe, quant_act):
    proc = _capture_script_overrides(
        {
            "SC_MODE": "sc_tis",
            "TRAIN_BACKEND": "veomni",
            "ROLLOUT_QUANT_MOE": quant_moe,
            "ROLLOUT_QUANT_MOE_ACTIVATION": quant_act,
        },
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=proc.overrides)
    validate_config(cfg, use_reference_policy=False, use_critic=False)
    assert cfg.actor_rollout_ref.rollout.quantization.moe == quant_moe
    assert cfg.actor_rollout_ref.rollout.quantization.moe_activation == (None if quant_act == "null" else quant_act)


def test_recipe_megatron_tp_sequence_parallel_auto_toggle_and_cli_passthrough(tmp_path):
    """Verify ACTOR_TP>=2 enables sequence_parallel=True while forwarding extra CLI Hydra overrides."""
    proc = _capture_script_overrides(
        {
            "SC_MODE": "sc",
            "TRAIN_BACKEND": "megatron",
            "ACTOR_TP": "2",
        },
        tmp_path,
        cli_args=["trainer.total_training_steps=10"],
    )
    assert proc.returncode == 0, proc.stderr
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=proc.overrides)
    validate_config(cfg, use_reference_policy=False, use_critic=False)
    mc = cfg.actor_rollout_ref.actor.megatron
    assert mc.tensor_model_parallel_size == 2
    assert mc.sequence_parallel is True
    assert cfg.trainer.total_training_steps == 10
    assert cfg.actor_rollout_ref.rollout.quantization.moe == "FP8_BLOCK"


def _make_sample(response_tokens: list[int], *, data_source: str = "math_dapo", extra_info: dict | None = None):
    """Construct a single-sample DataProto matching AgentLoopWorker._compute_score layout."""
    r_len = len(response_tokens)
    return DataProto.from_dict(
        tensors={
            "prompts": torch.tensor([[1, 2]], dtype=torch.long),
            "responses": torch.tensor([response_tokens], dtype=torch.long)
            if r_len
            else torch.zeros((1, 0), dtype=torch.long),
            "attention_mask": torch.ones((1, 2 + r_len), dtype=torch.long),
        },
        non_tensors={
            "data_source": np.array([data_source], dtype=object),
            "reward_model": np.array([{"ground_truth": "42"}], dtype=object),
            "extra_info": np.array([extra_info], dtype=object),
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "missing_eos_env, expected_unfinished_score",
    [
        ("-1.0", -1.0),
        ("0.0", 0.0),
        ("null", 1.0),
    ],
)
async def test_eos_naive_reward_manager_via_importlib(
    missing_eos_env, expected_unfinished_score, tmp_path, monkeypatch
):
    """Verify importlib EOSNaiveRewardManager + reward.preset=math_dapo across dapo_filter and AIME."""
    model_dir = tmp_path / "qwen3_stub"
    model_dir.mkdir()
    # Primary tokenizer EOS is 151643 (<|endoftext|>); generation_config.json adds 151645 (<|im_end|>).
    (model_dir / "generation_config.json").write_text(json.dumps({"eos_token_id": [151645, 151643]}), encoding="utf-8")

    proc = _capture_script_overrides(
        {"MODEL_PATH": str(model_dir), "MISSING_EOS_REWARD": missing_eos_env},
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr

    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=proc.overrides)

    monkeypatch.chdir(REPO_ROOT)
    decode_calls = 0

    def fake_decode(token_ids, skip_special_tokens=True):
        nonlocal decode_calls
        decode_calls += 1
        return r"Preliminary reasoning \boxed{42}"

    tokenizer = SimpleNamespace(eos_token_id=151643, name_or_path=str(model_dir), decode=fake_decode)
    manager = load_reward_manager(cfg, tokenizer)

    # 1. Primary EOS (151643) + unmapped "dapo_filter" data_source -> routed via reward.preset=math_dapo (+1.0).
    shared_extra = {"split": "train"}
    out_primary = await manager.run_single(
        _make_sample([10, 20, 151643], data_source="dapo_filter", extra_info=shared_extra)
    )
    assert out_primary["reward_score"] == 1.0
    assert out_primary["reward_extra_info"]["acc"] is True
    assert shared_extra == {"split": "train"}

    # 2. Secondary generation_config EOS (151645) + AIME session data_source -> scored normally (+1.0).
    aime_sample = _make_sample([10, 20, 151645], data_source="aime2026-II")
    out_secondary = await manager.run_single(aime_sample)
    assert out_secondary["reward_score"] == 1.0
    assert out_secondary["reward_extra_info"]["acc"] is True

    # 3. Unfinished response (no trailing EOS despite early \boxed{42}) -> assigned missing_eos_reward.
    before_calls = decode_calls
    out_unfinished = await manager.run_single(_make_sample([10, 20, 999], data_source="dapo_filter"))
    assert out_unfinished["reward_score"] == expected_unfinished_score
    assert out_unfinished["reward_extra_info"]["acc"] is (missing_eos_env == "null")
    if missing_eos_env != "null":
        assert out_unfinished["reward_extra_info"]["pred"] == "[INVALID]"
        # Truncated responses short-circuit in O(1) without running tokenizer.decode.
        assert decode_calls == before_calls

    # 4. Empty response -> handled cleanly without IndexError or prompt-mask miscount.
    if missing_eos_env != "null":
        out_empty = await manager.run_single(_make_sample([]))
        assert out_empty["reward_score"] == expected_unfinished_score


def test_eos_naive_reward_manager_rejects_incompatible_config(monkeypatch):
    """Verify EOSNaiveRewardManager fails fast when ignore_eos=True or no EOS IDs exist."""
    monkeypatch.chdir(REPO_ROOT)
    base_cfg = {
        "actor_rollout_ref": {"model": {"path": None}, "rollout": {"ignore_eos": True}},
        "reward": {
            "preset": "math_dapo",
            "reward_manager": {
                "source": "importlib",
                "name": "EOSNaiveRewardManager",
                "module": {"path": REWARD_MANAGER_REL},
            },
            "reward_kwargs": {"missing_eos_reward": -1.0},
            "custom_reward_function": {"path": None, "name": "compute_score"},
        },
    }
    tok = SimpleNamespace(eos_token_id=151643, name_or_path=None, decode=lambda ids, skip_special_tokens=True: "")
    with pytest.raises(ValueError, match="ignore_eos=False"):
        load_reward_manager(OmegaConf.create(base_cfg), tok)

    base_cfg["actor_rollout_ref"]["rollout"]["ignore_eos"] = False
    tok_no_eos = SimpleNamespace(eos_token_id=None, name_or_path=None, decode=lambda ids, skip_special_tokens=True: "")
    with pytest.raises(ValueError, match="eos_token_id"):
        load_reward_manager(OmegaConf.create(base_cfg), tok_no_eos)


@pytest.mark.parametrize("test_freq, before_train", [(80, False), (-1, True)])
def test_score_centering_inline_validation_requires_explicit_opt_in(tmp_path, test_freq, before_train):
    proc = _capture_script_overrides({"TEST_FREQ": str(test_freq), "VAL_BEFORE_TRAIN": str(before_train)}, tmp_path)
    assert proc.returncode == 0, proc.stderr
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=proc.overrides)
    assert cfg.trainer.test_freq == test_freq
    assert cfg.trainer.val_before_train is before_train


def test_documented_multi_node_full_state_resume_overrides_compose(tmp_path):
    """Extract documented multi-node full-state resume overrides from launcher header and verify Hydra compose."""
    header_lines = RECIPE_SCRIPT.read_text(encoding="utf-8").splitlines()
    collecting = False
    joined_parts: list[str] = []
    for line in header_lines:
        if "Multi-node full-state resume overrides" in line:
            collecting = True
            continue
        if collecting:
            if not line.startswith("#"):
                break
            stripped = line.lstrip("#").strip()
            if not stripped:
                break
            has_cont = stripped.endswith("\\")
            if has_cont:
                stripped = stripped[:-1].strip()
            joined_parts.append(stripped)
            if not has_cont:
                break

    cli_args = shlex.split(" ".join(joined_parts))
    assert cli_args, "Failed to parse documented resume overrides from launcher header"

    proc = _capture_script_overrides({}, tmp_path, cli_args=cli_args)
    assert proc.returncode == 0, proc.stderr
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=proc.overrides)
    validate_config(cfg, use_reference_policy=False, use_critic=False)
    assert cfg.trainer.default_local_dir == "/shared/checkpoints"
    assert cfg.trainer.default_hdfs_dir is None
    assert cfg.trainer.max_actor_ckpt_to_keep == 8
    assert cfg.trainer.resume_mode == "auto"
    assert cfg.actor_rollout_ref.actor.megatron.use_dist_checkpointing is False
    assert cfg.actor_rollout_ref.actor.optim.use_checkpoint_opt_param_scheduler is True
    assert cfg.actor_rollout_ref.actor.checkpoint.async_save is False
    assert list(cfg.actor_rollout_ref.actor.checkpoint.save_contents) == ["model", "optimizer", "extra"]
    assert list(cfg.actor_rollout_ref.actor.checkpoint.load_contents) == ["model", "optimizer", "extra"]


def test_qwen3_30b_a3b_score_centering_rejects_unknown_mode_or_backend(tmp_path):
    """Verify invalid SC_MODE or TRAIN_BACKEND values fail fast with clear error messages."""
    proc_mode = _capture_script_overrides({"SC_MODE": "invalid_mode"}, tmp_path)
    assert proc_mode.returncode != 0
    assert "Unsupported SC_MODE" in proc_mode.stderr

    proc_backend = _capture_script_overrides({"TRAIN_BACKEND": "invalid_backend"}, tmp_path)
    assert proc_backend.returncode != 0
    assert "Unsupported TRAIN_BACKEND" in proc_backend.stderr

    proc_val = _capture_script_overrides({"VAL_ONLY": "maybe"}, tmp_path)
    assert proc_val.returncode != 0
    assert "Unsupported VAL_ONLY" in proc_val.stderr


@pytest.mark.parametrize("train_backend", ["megatron", "veomni", "fsdp2"])
def test_val_only_mode_auto_configures_single_node_eval_and_train_file_fallback(train_backend, tmp_path):
    """Verify VAL_ONLY=True auto-configures NNODES=1, val_before_train, console logger, and VAL_FILE fallback."""
    fake_home = tmp_path / f"home_{train_backend}"
    fake_home.mkdir()
    val_parquet = fake_home / "aime2024-2026.parquet"
    val_parquet.write_bytes(b"stub")
    val_data_dir = tmp_path / f"eval_out_{train_backend}"

    proc = _capture_script_overrides(
        {
            "HOME": str(fake_home),
            "TRAIN_BACKEND": train_backend,
            "VAL_ONLY": "True",
            "VAL_FILE": str(val_parquet),
            "VAL_DATA_DIR": str(val_data_dir),
        },
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=proc.overrides)
    validate_config(cfg, use_reference_policy=False, use_critic=False)

    assert cfg.trainer.nnodes == 1
    assert cfg.trainer.n_gpus_per_node == 8
    assert cfg.trainer.val_only is True
    assert cfg.trainer.val_before_train is True
    assert cfg.trainer.save_freq == -1
    assert cfg.trainer.test_freq == -1
    assert list(cfg.trainer.logger) == ["console"]
    assert cfg.trainer.validation_data_dir == str(val_data_dir)
    assert cfg.data.train_files == str(val_parquet)
    assert cfg.data.val_files == str(val_parquet)


def test_val_only_triggers_post_eval_summary_when_jsonl_exists(tmp_path):
    """Verify VAL_ONLY=True automatically invokes --summarize-eval when VAL_DATA_DIR contains *.jsonl."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    invocations_file = tmp_path / "invocations.jsonl"
    fake_python = bin_dir / "python3"
    fake_python.write_text(
        f"#!{sys.executable}\n"
        f"import json, sys\n"
        f"with open({str(invocations_file)!r}, 'a', encoding='utf-8') as f:\n"
        f"    f.write(json.dumps(sys.argv[1:]) + '\\n')\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)

    val_data_dir = tmp_path / "eval_dump"
    val_data_dir.mkdir()
    (val_data_dir / "0.jsonl").write_text(
        json.dumps({"uid": "p0_0_0", "acc": True, "pred": "42", "score": 1.0}) + "\n",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env.update(
        {
            "VERL_USE_UV": "0",
            "PATH": f"{bin_dir}:{env.get('PATH', '')}",
            "VAL_ONLY": "1",
            "VAL_DATA_DIR": str(val_data_dir),
        }
    )
    proc = subprocess.run(["bash", str(RECIPE_SCRIPT)], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    calls = [json.loads(line) for line in invocations_file.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 2
    assert calls[0][:2] == ["-m", "verl.trainer.main_ppo"]
    assert calls[1] == [REWARD_MANAGER_REL, "--summarize-eval", str(val_data_dir)]


def test_summarize_validation_jsonl_exact_cohort_metrics_and_cli(tmp_path):
    """Verify exact Mean@n, Pass@n, tie-averaged Maj@n, multi-turn dedup, and CLI summary.json output."""
    spec = importlib.util.spec_from_file_location("eos_reward_manager_mod", REPO_ROOT / REWARD_MANAGER_REL)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    eval_dir = tmp_path / "eval_step"
    eval_dir.mkdir()
    # Older file should be ignored in favor of highest numeric step file (80.jsonl).
    (eval_dir / "0.jsonl").write_text(
        json.dumps({"uid": "old_0_0", "acc": False, "pred": "0"}) + "\n", encoding="utf-8"
    )

    rows = [
        # Problem A (4 samples): 2x "42" (correct) vs 2x "13" (wrong) -> mean=0.5, pass=1.0, tied maj=0.5
        {"uid": "probA_0_0", "acc": False, "pred": "draft"},  # earlier turn overwritten by turn 1
        {"uid": "probA_0_1", "acc": True, "pred": "42"},
        {"uid": "probA_1_0", "acc": True, "pred": "42"},
        {"uid": "probA_2_0", "acc": False, "pred": "13"},
        {"uid": "probA_3_0", "acc": False, "pred": "13"},
        # Problem B (4 samples): 3x "[INVALID]" (non-EOS) + 1x "7" (acc=True) -> mean=0.25, pass=1.0, maj=0.0
        {"uid": "probB_0_0", "acc": False, "pred": None},
        {"uid": "probB_1_0", "acc": False, "pred": "[INVALID]"},
        {"uid": "probB_2_0", "acc": False, "pred": "[INVALID]"},
        {"uid": "probB_3_0", "acc": True, "pred": "7"},
    ]
    jsonl_80 = eval_dir / "80.jsonl"
    jsonl_80.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / REWARD_MANAGER_REL), "--summarize-eval", str(eval_dir)],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")]))},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Mean@4=37.50%" in proc.stdout
    assert "Pass@4=100.00%" in proc.stdout
    assert "Maj@4=25.00%" in proc.stdout

    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["source_jsonl"] == str(jsonl_80)
    assert summary["num_problems"] == 2
    assert summary["num_responses"] == 8
    assert summary["n"] == 4
    assert summary["mean"] == pytest.approx(0.375)
    assert summary["pass@4"] == pytest.approx(1.0)
    assert summary["maj@4"] == pytest.approx(0.25)

    # Unequal response counts per problem fail fast rather than silently skewing cohort metrics.
    bad_jsonl = tmp_path / "incomplete.jsonl"
    bad_jsonl.write_text(
        "\n".join(
            [
                json.dumps({"uid": "p1_0_0", "acc": True, "pred": "1"}),
                json.dumps({"uid": "p1_1_0", "acc": True, "pred": "1"}),
                json.dumps({"uid": "p2_0_0", "acc": False, "pred": "2"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="uniform positive number of responses"):
        mod.summarize_validation_jsonl(bad_jsonl)
