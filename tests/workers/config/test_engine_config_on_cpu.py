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

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from verl.utils.config import omega_conf_to_dataclass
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


class TestVeOmniEngineConfigCPU:
    def test_per_family_qat_defaults(self):
        config = VeOmniEngineConfig()
        assert config.moe_implementation == "fused"
        assert config.gated_mlp_implementation == "eager"
        assert config.linear_implementation == "eager"
        assert config.kv_round_implementation == "none"

    def test_per_family_qat_overrides_and_ops_selection_dicts(self):
        cfg = OmegaConf.create(
            {
                "_target_": "verl.workers.config.VeOmniEngineConfig",
                "moe_implementation": {"impl": "qat", "dtype": "fp4"},
                "gated_mlp_implementation": "qat",
                "linear_implementation": "qat",
                "kv_round_implementation": "triton",
            }
        )
        config = omega_conf_to_dataclass(cfg)
        assert isinstance(config, VeOmniEngineConfig)
        assert config.moe_implementation == {"impl": "qat", "dtype": "fp4"}
        assert config.gated_mlp_implementation == "qat"
        assert config.linear_implementation == "qat"
        assert config.kv_round_implementation == "triton"

    def test_hydra_veomni_compose_and_ref_mirroring(self):
        config_dir = str(Path(__file__).resolve().parents[3] / "verl" / "trainer" / "config")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(
                config_name="ppo_trainer",
                overrides=[
                    "model_engine=veomni",
                    "actor_rollout_ref.actor.veomni.moe_implementation=qat",
                    "actor_rollout_ref.actor.veomni.gated_mlp_implementation=qat",
                    "actor_rollout_ref.actor.veomni.linear_implementation=qat",
                    "actor_rollout_ref.actor.veomni.kv_round_implementation=triton",
                ],
            )
        actor_cfg = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
        ref_engine = omega_conf_to_dataclass(cfg.actor_rollout_ref.ref.veomni)
        assert isinstance(ref_engine, VeOmniEngineConfig)
        assert actor_cfg.veomni.moe_implementation == "qat"
        assert actor_cfg.veomni.gated_mlp_implementation == "qat"
        assert actor_cfg.veomni.linear_implementation == "qat"
        assert actor_cfg.veomni.kv_round_implementation == "triton"
        assert ref_engine.linear_implementation == "qat"
        assert ref_engine.kv_round_implementation == "triton"
