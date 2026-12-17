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

"""Model configuration for FSDPTurbo Step5 multimodal MoE integration."""

from __future__ import annotations

from dataclasses import dataclass

from verl.workers.config import HFModelConfig


@dataclass
class Step5HFModelConfig(HFModelConfig):
    """Load the Step5 processor and training model provided by FSDPTurbo.

    Select it with ``actor_rollout_ref.model._target_=verl.workers.engine.fsdp.models.step5.Step5HFModelConfig``.
    """

    use_fused_kernels: bool = False

    def __post_init__(self) -> None:
        from transformers import AutoProcessor

        from fsdp_turbo.models.step.step5 import Step5Processor, Step5VLConfig, register_step5

        # vLLM can register its own Step5 config between two verl initializations.
        register_step5()
        AutoProcessor.register(Step5VLConfig, Step5Processor, exist_ok=True)
        # Step5 dispatches AscendC/Triton kernels through FSDPTurbo OpsConfig rather than HF FA2.
        self.override_config.setdefault("attn_implementation", "eager")
        super().__post_init__()
        if self.use_fused_kernels or self.use_liger:
            raise ValueError(
                "Step5 FSDPTurbo requires the standard logits forward (disable use_fused_kernels and use_liger)"
            )
        # Drop any remote-code auto_map inherited from checkpoint config.json and
        # opt into FSDPTurbo's CPU/meta expert-fusion and FP32 norm preparation.
        if hasattr(self.hf_config, "auto_map"):
            delattr(self.hf_config, "auto_map")
        self.hf_config.prepare_for_fsdp = True
        # Defer safetensors loading until after FSDPTurbo shards the meta model so
        # every rank (including rank 0) materializes and reads only its 1/W shard.
        if not getattr(self, "lora_rank", 0):
            self.hf_config.defer_weight_loading = True
        text_config = getattr(self.hf_config, "text_config", None)
        validate_kernels = getattr(text_config, "validate_training_kernels", None)
        if callable(validate_kernels):
            validate_kernels()
