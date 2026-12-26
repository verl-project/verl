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

import pytest

from verl.workers.config.engine import FSDPEngineConfig, McoreEngineConfig, validate_fsdp_mixed_precision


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

    @pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
    @pytest.mark.parametrize("model_dtype", ["bfloat16", "bf16"])
    @pytest.mark.parametrize("param_dtype", ["fp16", "float16"])
    def test_rejects_bf16_model_with_fp16_mixed_precision(self, strategy, model_dtype, param_dtype):
        with pytest.raises(ValueError, match="ShardedGradScaler"):
            FSDPEngineConfig(
                strategy=strategy,
                model_dtype=model_dtype,
                mixed_precision={"param_dtype": param_dtype, "reduce_dtype": "fp32", "buffer_dtype": "fp32"},
            )

    def test_allows_bf16_model_with_fp16_mixed_precision_for_fsdp_turbo(self):
        config = FSDPEngineConfig(
            strategy="fsdp_turbo",
            model_dtype="bfloat16",
            mixed_precision={"param_dtype": "fp16", "reduce_dtype": "fp32", "buffer_dtype": "fp32"},
        )
        assert config.strategy == "fsdp_turbo"

    def test_allows_bf16_model_with_fp16_mixed_precision_for_fsdp2_cpu_offload(self):
        config = FSDPEngineConfig(
            strategy="fsdp2",
            offload_policy=True,
            model_dtype="bfloat16",
            mixed_precision={"param_dtype": "fp16", "reduce_dtype": "fp32", "buffer_dtype": "fp32"},
        )
        assert config.offload_policy is True

    def test_rejects_bf16_model_with_fp16_mixed_precision_for_fsdp1_with_offload_policy(self):
        with pytest.raises(ValueError, match="ShardedGradScaler"):
            FSDPEngineConfig(
                strategy="fsdp",
                offload_policy=True,
                model_dtype="bfloat16",
                mixed_precision={"param_dtype": "fp16", "reduce_dtype": "fp32", "buffer_dtype": "fp32"},
            )

    @pytest.mark.parametrize(
        "model_dtype,param_dtype,forward_only",
        [
            ("fp32", "fp16", False),
            ("fp16", "fp16", False),
            ("bf16", "bf16", False),
            (None, "fp16", False),
            ("bf16", "fp16", True),
        ],
    )
    def test_allows_valid_model_and_mixed_precision_combinations(self, model_dtype, param_dtype, forward_only):
        config = FSDPEngineConfig(
            model_dtype=model_dtype,
            mixed_precision={"param_dtype": param_dtype, "reduce_dtype": "fp32", "buffer_dtype": "fp32"},
            forward_only=forward_only,
        )
        assert config.model_dtype == model_dtype

    def test_validate_fsdp_mixed_precision_after_forward_only_mutation(self):
        config = FSDPEngineConfig(
            model_dtype="bfloat16",
            mixed_precision={"param_dtype": "fp16"},
            forward_only=True,
        )
        config.forward_only = False
        with pytest.raises(ValueError, match="ShardedGradScaler"):
            validate_fsdp_mixed_precision(
                config.model_dtype,
                config.mixed_precision,
                forward_only=config.forward_only,
                strategy=config.strategy,
                offload_policy=config.offload_policy,
            )
