# Copyright 2026 Huawei Technologies Co., Ltd.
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

"""Model configuration for the optional FSDPTurbo Step5 integration."""

from __future__ import annotations

import dataclasses
from copy import deepcopy
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from verl.utils.torch_dtypes import PrecisionType
from verl.workers.config import FSDPEngineConfig, HFModelConfig

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPTurboConfig
    from torch import Tensor, nn


@lru_cache(maxsize=1)
def _step5_fsdp_turbo_config_class() -> type[FSDPTurboConfig]:
    """Build the FSDPTurboConfig subclass binding Step5 FSDP and EP policies."""
    import torch
    from torch.distributed.fsdp import MixedPrecisionPolicy

    from dataclasses import dataclass, field
    from typing import Optional

    from fsdp_turbo.fsdp_turbo_config import DistributedConfig, EPPlanConfig, FSDPTurboConfig
    from fsdp_turbo.models.step.step5 import Step5EPPlanConfig, configure_step5_fsdp_plan
    from fsdp_turbo.utils.dtype import get_dtype

    @dataclass
    class Step5DistributedConfig(DistributedConfig):
        ep_plan: Optional[Step5EPPlanConfig] = None

    @dataclass
    class Step5FSDPTurboConfig(FSDPTurboConfig):
        """Configure nested FP32 units, FP32 residuals, and Step5 expert parallelism."""

        distributed: Step5DistributedConfig = field(default_factory=Step5DistributedConfig)

        def validate_fsdp_config(self) -> None:
            super().validate_fsdp_config()
            plan = self.distributed.fsdp_plan
            if plan.apply_modules is None:
                plan.apply_modules = {}
            decoder = plan.apply_modules.setdefault("model.layers.{*}", {})
            policy = decoder.get("mp_policy")
            if policy is None:
                decoder["mp_policy"] = MixedPrecisionPolicy(
                    param_dtype=get_dtype(plan.param_dtype) if plan.param_dtype else None,
                    reduce_dtype=get_dtype(plan.reduce_dtype) if plan.reduce_dtype else None,
                    output_dtype=None,
                    cast_forward_inputs=False,
                )
            elif policy.output_dtype not in (None, torch.float32) or (
                policy.cast_forward_inputs and policy.param_dtype not in (None, torch.float32)
            ):
                raise ValueError("Step5 decoder mp_policy must preserve FP32 residual inputs and outputs")
            configure_step5_fsdp_plan(plan)
            if plan.prefetch_modules is not None:
                plan.prefetch_modules.extend(
                    pattern for pattern in plan.apply_modules if pattern not in plan.prefetch_modules
                )

        def validate_ep_config(self) -> None:
            if self.distributed.expert_parallel_size > 1 and self.distributed.ep_plan is not None:
                if not isinstance(self.distributed.ep_plan, Step5EPPlanConfig):
                    ep_fields = {
                        f.name: getattr(self.distributed.ep_plan, f.name) for f in dataclasses.fields(EPPlanConfig)
                    }
                    ep_fields["use_swiglu"] = False
                    self.distributed.ep_plan = Step5EPPlanConfig(**ep_fields)
                else:
                    self.distributed.ep_plan.use_swiglu = False
            super().validate_ep_config()

    # Resolve PEP 563 string annotations so FSDPTurbo's _dict_to_dataclass inspects real types.
    Step5DistributedConfig.__dataclass_fields__["ep_plan"].type = Optional[Step5EPPlanConfig]
    Step5FSDPTurboConfig.__dataclass_fields__["distributed"].type = Step5DistributedConfig
    return Step5FSDPTurboConfig


def _build_step5_fsdp_model(
    checkpoint_path: str,
    hf_config,
    distributed_config: DistributedConfig,
    *,
    dtype,
    init_device: Literal["cpu", "meta"],
) -> nn.Module:
    """Build a Step5 actor before FSDP/EP sharding using FSDPTurbo Step5 APIs."""
    import torch

    from fsdp_turbo.models.step.step5 import (
        Step5ForConditionalGeneration,
        convert_step5_model_dtype,
        prepare_step5_model_for_fsdp,
    )
    from fsdp_turbo.models.step.step5.checkpoint_compat import configure_step5_checkpoint_expert_layout
    from fsdp_turbo.models.step.step5.experts import Step5MoE

    if init_device not in ("cpu", "meta"):
        raise ValueError(f"Expected a CPU or meta initialization device, got {init_device!r}")
    if dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise ValueError(f"Expected a floating-point model dtype, got {dtype}")

    config = deepcopy(hf_config)
    configure_step5_checkpoint_expert_layout(config, str(checkpoint_path))
    if init_device == "meta":
        with torch.device("meta"):
            model = Step5ForConditionalGeneration._from_config(config, dtype=dtype)
    else:
        model = Step5ForConditionalGeneration.from_pretrained(checkpoint_path, config=config, dtype=dtype)

    if any(isinstance(module, Step5MoE) for module in model.modules()):
        ep_enabled = distributed_config.expert_parallel_size > 1
        ep_plan = getattr(distributed_config, "ep_plan", None)
        use_deepep = ep_enabled and (
            bool(getattr(ep_plan, "use_deepep", False))
            or getattr(ep_plan, "dispatcher", None) in ("deepep", "custom_native_deepep_mc2_forward")
        )
        prepare_step5_model_for_fsdp(model, fuse_gate_up=ep_enabled, use_deepep_layout=use_deepep)
    convert_step5_model_dtype(model, dtype)
    if getattr(config, "freeze_vision_encoder", False):
        model.vision_model.requires_grad_(False)
    if getattr(config, "freeze_vision_projector", False):
        model.vit_large_projector.requires_grad_(False)
    return model


class Step5HFModelConfig(HFModelConfig):
    """Load the Step5 processor and training model provided by FSDPTurbo.

    Select it with ``actor_rollout_ref.model._target_=verl.models.transformers.step5.Step5HFModelConfig``.
    """

    def __post_init__(self) -> None:
        from fsdp_turbo.models.step.step5 import Step5Processor, Step5VLConfig, register_step5
        from transformers import AutoProcessor

        # vLLM can register its own Step5 config between two verl initializations.
        register_step5()
        AutoProcessor.register(Step5VLConfig, Step5Processor, exist_ok=True)
        super().__post_init__()
        text_config = getattr(self.hf_config, "text_config", None)
        validate_kernels = getattr(text_config, "validate_training_kernels", None)
        if callable(validate_kernels):
            validate_kernels()

    @property
    def fsdp_turbo_config_class(self) -> type[FSDPTurboConfig]:
        """Use the Step5 sharding and EP policies when validating the Turbo config."""
        return _step5_fsdp_turbo_config_class()

    def build_fsdp_turbo_model(
        self,
        engine_config: FSDPEngineConfig,
        distributed_config: DistributedConfig,
        *,
        init_device: Literal["cpu", "meta"],
    ) -> nn.Module:
        """Build mixed-precision Step5 parameters before the engine captures its unsharded state."""
        if engine_config.ulysses_sequence_parallel_size != 1 or distributed_config.ulysses_parallel_size != 1:
            raise ValueError("Step5 FSDPTurbo requires Ulysses sequence parallel size 1")
        if self.use_remove_padding and any(
            size != 1
            for size in (
                distributed_config.tensor_parallel_size,
                distributed_config.ulysses_parallel_size,
                distributed_config.kcp_parallel_size,
                distributed_config.kv_allgather_parallel_size,
            )
        ):
            raise ValueError("Step5 packed TND requires TP and context parallel sizes of 1")
        if self.use_fused_kernels or self.use_liger:
            raise ValueError(
                "Step5 FSDPTurbo requires the standard logits forward (disable use_fused_kernels and use_liger)"
            )
        dtype = engine_config.model_dtype
        if dtype is None:
            dtype = "bf16" if engine_config.forward_only else "fp32"
        model = _build_step5_fsdp_model(
            self.local_path,
            self.hf_config,
            distributed_config,
            dtype=PrecisionType.to_dtype(dtype),
            init_device=init_device,
        )
        if self.enable_gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return model

    @staticmethod
    def prepare_fsdp_turbo_model_inputs(micro_batch, model_inputs: dict, output_args: dict) -> dict:
        """Attach Step5 TND document boundaries when remove-padding packs trajectories into [1, T]."""
        import torch

        from verl.utils import tensordict_utils as tu

        if not tu.get_non_tensor_data(micro_batch, "use_remove_padding", default=True):
            return model_inputs
        tokens = micro_batch["input_ids"]
        packed_tokens = model_inputs["input_ids"]
        if not tokens.is_nested or packed_tokens.ndim != 2 or packed_tokens.shape[0] != 1:
            raise ValueError("Step5 remove padding requires nested tokens packed into [1, T]")
        offsets = tokens.offsets().to(device=packed_tokens.device, dtype=torch.long)
        valid_length = int(offsets[-1].item())
        pad_size = packed_tokens.shape[1] - valid_length
        if pad_size < 0:
            raise ValueError("Step5 packed inputs cannot be shorter than their token offsets")
        actual_seq_len = offsets[1:]
        if pad_size:
            # Isolate engine-added alignment padding as a separate trailing document.
            actual_seq_len = torch.cat([actual_seq_len, actual_seq_len.new_tensor([packed_tokens.shape[1]])])
            positions = model_inputs.get("position_ids")
            if positions is not None:
                positions = positions.clone()
                positions[..., valid_length:] = torch.arange(
                    pad_size, device=positions.device, dtype=positions.dtype
                )
                model_inputs["position_ids"] = positions
        model_inputs.pop("cu_seqlens", None)
        model_inputs.pop("cu_seqlens_cpu", None)
        model_inputs["actual_seq_len"] = actual_seq_len
        model_inputs["sfa_layout"] = "TND"
        return model_inputs

    @staticmethod
    def export_fsdp_turbo_weights(weights: Iterable[tuple[str, Tensor]]) -> Iterator[tuple[str, Tensor]]:
        """Restore Hugging Face checkpoint names and layouts for rollout weight sync."""
        from fsdp_turbo.models.step.step5.checkpoint_compat import iter_step5_hf_weights

        return iter_step5_hf_weights(weights)
