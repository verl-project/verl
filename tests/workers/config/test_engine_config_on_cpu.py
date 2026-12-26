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

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from verl.workers.config.engine import FSDPEngineConfig, McoreEngineConfig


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

    @pytest.mark.parametrize("vision_dim", [None, 1024])
    def test_deepseek_v4_cp_provider_overrides(self, monkeypatch, vision_dim):
        pytest.importorskip("megatron.core")
        from verl.workers.engine.megatron.transformer_impl import MegatronEngine

        engine = object.__new__(MegatronEngine)
        engine.engine_config = McoreEngineConfig(context_parallel_size=2)
        hf_config = SimpleNamespace(model_type="deepseek_v4", vision_dim=vision_dim)
        engine.model_config = Mock(hf_config=hf_config, mtp=SimpleNamespace(enable=False), lora={})
        engine._real_nvfp4_enabled = engine.enable_routing_replay = False

        bridge = Mock()
        monkeypatch.setitem(sys.modules, "verl.workers.engine.megatron.models.bridge", bridge)
        provider = bridge.AutoBridge.from_hf_pretrained.return_value.to_megatron_provider.return_value
        provider.mtp_num_layers = 0
        engine._build_tf_config()

        overrides = provider.apply_overrides_and_finalize.call_args.kwargs["overrides"]
        assert overrides["context_parallel_size"] == 2
        if vision_dim is None:
            assert overrides["cp_partition_mode"] == "contiguous"
            assert overrides["sequence_packing_scheduler"] == "default_dynamic_cp"
        else:
            assert "cp_partition_mode" not in overrides
            assert "sequence_packing_scheduler" not in overrides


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
