# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

from dataclasses import fields
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config.engine import FSDPEngineConfig, McoreEngineConfig, VeOmniEngineConfig


class TestMcoreEngineConfig:
    def test_default_values(self):
        config = McoreEngineConfig()
        assert config.tensor_model_parallel_size == 1
        assert config.sequence_parallel is False  # Should be auto-corrected
        assert config.seed == 42

    def test_post_init_validation(self):
        # Test TP size 1 forces sequence_parallel=False
        config = McoreEngineConfig(tensor_model_parallel_size=1)
        assert config.sequence_parallel is False

        # Test TP >1 keeps sequence_parallel=True
        config = McoreEngineConfig(tensor_model_parallel_size=2)
        assert config.sequence_parallel is True

    def test_mutable_fields(self):
        config = McoreEngineConfig()
        config.sequence_parallel = True  # Should be mutable
        with pytest.raises(AttributeError):
            config.tensor_model_parallel_size = 2  # Frozen field

    @pytest.mark.parametrize("offload_field", ["param_offload", "optimizer_offload"])
    def test_offload_flags(self, offload_field):
        config = McoreEngineConfig(**{offload_field: True})
        assert getattr(config, offload_field) is True


class TestFSDPEngineConfigCPU:
    def test_default_values(self):
        config = FSDPEngineConfig()
        assert config.param_offload is False
        assert config.optimizer_offload is False
        assert config.fsdp_size == -1
        assert config.use_no_sync_for_gradient_accumulation is True

    def test_gradient_accumulation_sync_can_be_restored_per_micro_batch(self):
        config = FSDPEngineConfig(use_no_sync_for_gradient_accumulation=False)
        assert config.use_no_sync_for_gradient_accumulation is False

    @pytest.mark.parametrize(
        "offload_params",
        [{"param_offload": True}, {"optimizer_offload": True}, {"param_offload": True, "optimizer_offload": True}],
    )
    def test_offload_combinations(self, offload_params):
        config = FSDPEngineConfig(**offload_params)
        assert config.param_offload == offload_params.get("param_offload", False)
        assert config.optimizer_offload == offload_params.get("optimizer_offload", False)

    def test_wrap_policy_configuration(self):
        test_policy = {"layer_class": "TransformerBlock"}
        config = FSDPEngineConfig(wrap_policy=test_policy)
        assert config.wrap_policy == test_policy


_QAT_SELECTORS = {
    "linear_implementation": "qat",
    "gated_mlp_implementation": "qat",
    "moe_implementation": "qat",
    "kv_round_implementation": "triton",
}


def _veomni_engines(*overrides):
    config_dir = Path(__file__).parents[3] / "verl" / "trainer" / "config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=["model_engine=veomni", *overrides])
    return tuple(omega_conf_to_dataclass(config.actor_rollout_ref[role].veomni) for role in ("actor", "ref"))


def test_veomni_ref_inherits_actor_qat_selectors():
    overrides = [f"actor_rollout_ref.actor.veomni.{name}={value}" for name, value in _QAT_SELECTORS.items()]
    for engine in _veomni_engines(*overrides):
        assert {name: getattr(engine, name) for name in _QAT_SELECTORS} == _QAT_SELECTORS

    actor, ref = _veomni_engines(*overrides, "actor_rollout_ref.ref.veomni.kv_round_implementation=none")
    assert actor.kv_round_implementation == "triton"
    assert ref.kv_round_implementation == "none"


def test_veomni_qat_defaults_and_structured_selectors():
    for engine in _veomni_engines():
        assert engine.moe_implementation is None
        assert engine.gated_mlp_implementation == engine.linear_implementation == "eager"
        assert engine.kv_round_implementation == "none"

    # DeepSeek-V4.1 also passes per-family kernel arguments.
    for engine in _veomni_engines(
        "actor_rollout_ref.actor.veomni.linear_implementation={name:qat,kwargs:{block_size:128}}"
    ):
        assert engine.linear_implementation == {"name": "qat", "kwargs": {"block_size": 128}}


def test_veomni_selectors_match_installed_ops_config():
    try:
        from veomni.arguments.arguments_types import OpsImplementationConfig
    except ModuleNotFoundError as exc:
        if exc.name not in {"veomni", "veomni.arguments.arguments_types"}:
            raise
        pytest.skip("VeOmni is absent or stubbed by another CPU test")

    from verl.workers.engine.veomni.transformer_impl import _build_ops_implementation_config

    selectors = {f.name for f in fields(VeOmniEngineConfig) if f.name.endswith("_implementation")}
    supported = {f.name for f in fields(OpsImplementationConfig)}
    assert _QAT_SELECTORS.keys() <= supported
    # The pinned VeOmni predates these two selectors. Only their defaults may be ignored.
    missing = selectors - supported
    assert missing <= {"engram_implementation", "moe_router_implementation"}
    ops = _build_ops_implementation_config(VeOmniEngineConfig(**_QAT_SELECTORS))
    assert {name: getattr(ops, name) for name in _QAT_SELECTORS} == _QAT_SELECTORS
    for name in missing:
        with pytest.raises(ValueError, match=name):
            _build_ops_implementation_config(VeOmniEngineConfig(**{name: "tilelang"}))
