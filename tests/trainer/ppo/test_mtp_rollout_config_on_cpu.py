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

import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from verl.trainer.utils.config import _validate_mtp_rollout_config, validate_config


def _compose_ppo_config(model_engine: str, extra_overrides: list[str] | None = None):
    config_dir = Path(__file__).resolve().parents[3] / "verl" / "trainer" / "config"
    overrides = [
        f"model_engine={model_engine}",
        "trainer.n_gpus_per_node=1",
        "trainer.nnodes=1",
        "data.train_batch_size=8",
        "actor_rollout_ref.actor.ppo_mini_batch_size=8",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2",
        *(extra_overrides or []),
    ]
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        return compose(config_name="ppo_trainer", overrides=overrides)


@pytest.mark.parametrize("model_engine", ["dp", "veomni", "torchtitan"])
@pytest.mark.parametrize("load_format", ["dummy", "dummy_dtensor"])
def test_mtp_rollout_rejects_dummy_load_format_for_non_megatron(model_engine, load_format):
    cfg = _compose_ppo_config(
        model_engine,
        [
            "actor_rollout_ref.model.mtp.enable=true",
            "actor_rollout_ref.model.mtp.enable_rollout=true",
            f"actor_rollout_ref.rollout.load_format={load_format}",
        ],
    )
    with pytest.raises(ValueError, match="load_format=auto"):
        validate_config(cfg, use_reference_policy=True, use_critic=False)


def test_mtp_rollout_rejects_dummy_load_format_for_fsdp2():
    cfg = _compose_ppo_config(
        "dp",
        [
            "actor_rollout_ref.actor.strategy=fsdp2",
            "actor_rollout_ref.model.mtp.enable=true",
            "actor_rollout_ref.model.mtp.enable_rollout=true",
        ],
    )
    with pytest.raises(ValueError, match="actor strategy 'fsdp2'.*load_format='dummy'"):
        _validate_mtp_rollout_config(cfg)


@pytest.mark.parametrize("load_format", ["auto", "safetensors"])
def test_mtp_rollout_allows_real_load_format_for_fsdp(load_format):
    cfg = _compose_ppo_config(
        "dp",
        [
            "actor_rollout_ref.model.mtp.enable=true",
            "actor_rollout_ref.model.mtp.enable_rollout=true",
            f"actor_rollout_ref.rollout.load_format={load_format}",
        ],
    )
    validate_config(cfg, use_reference_policy=True, use_critic=False)


def test_mtp_rollout_allows_dummy_load_format_for_megatron():
    cfg = _compose_ppo_config(
        "megatron",
        [
            "actor_rollout_ref.model.mtp.enable=true",
            "actor_rollout_ref.model.mtp.enable_rollout=true",
            "actor_rollout_ref.rollout.load_format=dummy",
        ],
    )
    validate_config(cfg, use_reference_policy=True, use_critic=False)


def test_mtp_disabled_for_rollout_allows_dummy_load_format_for_fsdp():
    cfg_disabled = _compose_ppo_config(
        "dp",
        [
            "actor_rollout_ref.model.mtp.enable=true",
            "actor_rollout_ref.model.mtp.enable_rollout=false",
            "actor_rollout_ref.rollout.load_format=dummy",
        ],
    )
    validate_config(cfg_disabled, use_reference_policy=True, use_critic=False)

    cfg_rollout_null = _compose_ppo_config(
        "dp",
        [
            "actor_rollout_ref.model.mtp.enable=true",
            "actor_rollout_ref.model.mtp.enable_rollout=true",
            "actor_rollout_ref.rollout.mtp=null",
            "actor_rollout_ref.rollout.load_format=dummy",
        ],
    )
    validate_config(cfg_rollout_null, use_reference_policy=True, use_critic=False)


@pytest.mark.parametrize(
    "backend, top_level, override, rejected",
    [
        ("vllm", "dummy", "auto", False),
        ("vllm", "auto", "dummy", True),
        ("vllm", "dummy", "null", True),
        ("sglang", "dummy", "auto", False),
        ("sglang", "auto", "dummy", True),
        ("sglang", "dummy", "null", False),
    ],
)
def test_mtp_rollout_uses_effective_backend_load_format(backend, top_level, override, rejected):
    cfg = _compose_ppo_config(
        "dp",
        [
            f"actor_rollout_ref.rollout.name={backend}",
            "actor_rollout_ref.model.mtp.enable=true",
            "actor_rollout_ref.model.mtp.enable_rollout=true",
            f"actor_rollout_ref.rollout.load_format={top_level}",
            f"+actor_rollout_ref.rollout.engine_kwargs.{backend}.load_format={override}",
        ],
    )
    if rejected:
        expected_key = (
            f"actor_rollout_ref.rollout.engine_kwargs.{backend}.load_format"
            if override != "null"
            else "actor_rollout_ref.rollout.load_format=auto"
        )
        with pytest.raises(ValueError, match="load_format='dummy'") as exc_info:
            validate_config(cfg, use_reference_policy=True, use_critic=False)
        assert expected_key in str(exc_info.value)
    else:
        validate_config(cfg, use_reference_policy=True, use_critic=False)


@pytest.mark.parametrize(
    "target_format, draft_config, rejected",
    [
        ("auto", {"load_format": "dummy"}, True),
        ("dummy", {"load_format": "auto"}, False),
        ("dummy", {}, False),
        ("dummy", None, True),
    ],
)
@pytest.mark.parametrize("as_json", [False, True])
def test_vllm_mtp_uses_draft_load_config_before_target(target_format, draft_config, rejected, as_json):
    cfg = _compose_ppo_config(
        "dp",
        [
            "actor_rollout_ref.rollout.name=vllm",
            "actor_rollout_ref.model.mtp.enable=true",
            "actor_rollout_ref.model.mtp.enable_rollout=true",
            f"actor_rollout_ref.rollout.load_format={target_format}",
        ],
    )
    key = "actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config"
    spec = {"draft_load_config": draft_config}
    OmegaConf.update(cfg, key, json.dumps(spec) if as_json else spec, force_add=True)

    if rejected:
        with pytest.raises(ValueError, match="load_format='dummy'") as exc_info:
            _validate_mtp_rollout_config(cfg)
        expected_key = (
            f"{key}.draft_load_config.load_format" if draft_config else "actor_rollout_ref.rollout.load_format"
        )
        assert expected_key in str(exc_info.value)
    else:
        _validate_mtp_rollout_config(cfg)


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize(
    "common, override, enabled, rejected_key",
    [
        ("auto", {"speculative_config": {"draft_load_config": {"load_format": "dummy"}}}, True, "role_draft"),
        ("auto", {"speculative_config": {}, "load_format": "dummy"}, True, "role_target"),
        ("dummy", {"speculative_config": None}, True, "common_draft"),
        ("dummy", {"speculative_config": {}}, True, None),
        ("auto", {"speculative_config": {"draft_load_config": {"load_format": "dummy"}}}, False, None),
    ],
)
def test_vllm_mtp_checks_effective_pd_load_formats(role, common, override, enabled, rejected_key):
    cfg = _compose_ppo_config(
        "dp",
        [
            "actor_rollout_ref.rollout.name=vllm",
            "actor_rollout_ref.model.mtp.enable=true",
            "actor_rollout_ref.model.mtp.enable_rollout=true",
            "actor_rollout_ref.rollout.load_format=auto",
        ],
    )
    root = "actor_rollout_ref.rollout"
    draft = "speculative_config.draft_load_config.load_format"
    common_key = f"{root}.engine_kwargs.vllm.{draft}"
    role_key = f"{root}.disaggregation.{role}_engine_kwargs"
    other = "decode" if role == "prefill" else "prefill"
    OmegaConf.update(cfg, common_key, common, force_add=True)
    OmegaConf.update(cfg, f"{root}.disaggregation.enabled", enabled, force_add=True)
    OmegaConf.update(cfg, role_key, override, force_add=True)
    # The other server always has a separate, valid loader.
    OmegaConf.update(cfg, f"{root}.disaggregation.{other}_engine_kwargs.{draft}", "auto", force_add=True)

    if rejected_key is None:
        _validate_mtp_rollout_config(cfg)
    else:
        expected = {
            "common_draft": common_key,
            "role_draft": f"{role_key}.{draft}",
            "role_target": f"{role_key}.load_format",
        }
        with pytest.raises(ValueError, match="load_format='dummy'") as exc_info:
            _validate_mtp_rollout_config(cfg)
        assert expected[rejected_key] in str(exc_info.value)
