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

import os
from functools import wraps
from pathlib import Path

import torch
import torch.nn.functional as F

from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.torch_dtypes import PrecisionType
from verl.workers.config.model import get_hf_head_dtype
from verl.workers.engine.fsdp.models.monkey_patch import supports_packed_cu_seqlens
from verl.workers.engine.fsdp.utils.fsdp_utils import fsdp2_load_full_state_dict

from ..base import EngineRegistry
from .transformer_impl import FSDPEngineWithLMHead


def _has_safetensors(path):
    # An index can reference shards stored in subdirectories.
    return any(
        p.is_file() and p.name.endswith((".safetensors", ".safetensors.index.json"))
        for p in Path(path).glob("*.safetensors*")
    )


def _streaming_enabled():
    return os.getenv("VERL_FSDP_TURBO_STREAMING_LOAD", "1").strip().lower() in ("1", "true", "yes", "on")


class _Float32Projection(torch.overrides.TorchFunctionMode):
    """Run only the output projection in FP32, preserving the head's own forward."""

    def __init__(self, weight):
        self.weight = weight

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.linear:
            return self._linear(*args, **(kwargs or {}))
        return func(*args, **(kwargs or {}))

    def _linear(self, input, weight, bias=None):
        if weight is not self.weight or bias is not None:
            return F.linear(input, weight, bias)
        with torch.autocast(device_type=input.device.type, enabled=False):
            return F.linear(input.float(), weight.float())


def _enable_fp32_projection(module):
    get_output_embeddings = getattr(module, "get_output_embeddings", None)
    head = get_output_embeddings() if callable(get_output_embeddings) else None
    if head is None:
        head = getattr(module, "lm_head", None)
    if not isinstance(head, torch.nn.Linear) or head.bias is not None or not head.weight.is_floating_point():
        raise ValueError("FP32 projection requires a floating-point, bias-free linear LM head")

    forward = head.forward

    @wraps(forward)
    def project(*args, **kwargs):
        # Plain projection may include an explicit None for an optional loss context.
        # Leave calls with actual labels or a loss callback to the original head.
        if sum(value is not None for value in (*args, *kwargs.values())) != 1:
            return forward(*args, **kwargs)
        # Read the live weight after FSDP's pre-forward hook has unsharded it.
        with _Float32Projection(head.weight):
            return forward(*args, **kwargs)

    head.forward = project


@EngineRegistry.register(model_type="language_model", backend="fsdp_turbo", device=["cuda", "npu"])
class FSDPTurboEngineWithLMHead(FSDPEngineWithLMHead):
    _fp32_head = False
    _freeze_vocab = False
    _streaming_loader = None

    def _init_device_mesh(self):
        super()._init_device_mesh()
        self._init_turbo_config()

    def _init_turbo_config(self):
        from fsdp_turbo.distributed.parallel_state import get_parallel_state, init_parallel_state
        from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, _dict_to_dataclass
        from fsdp_turbo.utils.device import set_accelerator_compatible

        set_accelerator_compatible()
        self.fsdp_turbo_config = _dict_to_dataclass(FSDPTurboConfig, self.engine_config.turbo_config)
        plan = getattr(self.fsdp_turbo_config.distributed, "vp_plan", None)
        self._freeze_vocab = getattr(plan, "freeze", False)
        # Older Turbo parsers silently ignore unknown fields.
        distributed = self.engine_config.turbo_config.get("distributed") or {}
        if (distributed.get("vp_plan") or {}).get("freeze") and not self._freeze_vocab:
            raise RuntimeError("Frozen vocabulary requires FSDP-Turbo with distributed.vp_plan.freeze support.")
        self.fsdp_turbo_config.distributed.fsdp_plan.cpu_offload = (
            self.engine_config.offload_policy or self.engine_config.forward_only
        )
        rr_cfg = getattr(self.engine_config, "router_replay", None)
        rr_mode = (
            rr_cfg.get("mode", "disabled") if hasattr(rr_cfg, "get") else getattr(rr_cfg, "mode", "disabled")
        ) or "disabled"
        rl_accel = getattr(self.fsdp_turbo_config, "rl_accelerate", None)
        rr_plan = getattr(rl_accel, "router_replay_plan", None)
        if rr_mode != "disabled":
            if rr_mode not in ("R3", "rollout_routing_replay"):
                raise ValueError(
                    f"Unsupported fsdp_turbo router_replay.mode: {rr_mode!r}; "
                    "FSDPTurboEngineWithLMHead only supports 'disabled' or 'R3' ('rollout_routing_replay')."
                )
            if rr_plan is None:
                raise RuntimeError(
                    "fsdp_config.router_replay.mode='R3' requires a newer FSDPTurbo providing "
                    "rl_accelerate.router_replay_plan."
                )
            rr_plan.mode = "rollout_routing_replay"
            validate_rr = getattr(self.fsdp_turbo_config, "validate_router_replay_config", None)
            if callable(validate_rr):
                validate_rr()
        elif getattr(rr_plan, "enabled", False):
            if getattr(self.engine_config, "forward_only", False):
                # Ref workers may inherit the actor's turbo_config with router_replay_plan enabled
                # while keeping verl router_replay disabled.
                rr_plan.mode = "disabled"
            else:
                raise ValueError(
                    "fsdp_config.turbo_config.rl_accelerate.router_replay_plan.mode is enabled, "
                    "but actor fsdp_config.router_replay.mode is 'disabled'. "
                    "Set +actor_rollout_ref.actor.fsdp_config.router_replay.mode=R3 so verl passes routed_experts."
                )
        init_parallel_state(self.fsdp_turbo_config)
        self._parallel_state = get_parallel_state()
        if self._is_cp_enabled():
            self._process_cp_config()

    def _init_language_model(self, model_cls, torch_dtype):
        if self._streaming_loader is not None:
            from accelerate import init_empty_weights

            config = self.model_config.hf_config
            with init_empty_weights():
                if hasattr(model_cls, "from_config"):
                    return model_cls.from_config(
                        config=config, torch_dtype=torch_dtype, trust_remote_code=self.model_config.trust_remote_code
                    )
                return model_cls._from_config(config=config, torch_dtype=torch_dtype)
        if not self._freeze_vocab:
            return super()._init_language_model(model_cls, torch_dtype)

        from fsdp_turbo.distributed.vocab_parallel import load_frozen_vocab_model

        if model_cls is None or self._is_lora:
            raise ValueError("Frozen vocabulary requires a registered FSDP-Turbo model without LoRA")
        return load_frozen_vocab_model(
            model_cls,
            self.model_config.hf_config,
            self.model_config.local_path,
            torch_dtype,
            self.fsdp_turbo_config.distributed.vp_plan,
        )

    def _build_module(self, model_cls=None):
        from fsdp_turbo.models.utils import get_model_by_name
        from fsdp_turbo.utils.model import set_fused_overrides

        set_fused_overrides(self.model_config.hf_config, self.fsdp_turbo_config)
        if model_cls is None:
            model_cls = get_model_by_name(self.fsdp_turbo_config.model.model_name_or_path)

        # Resolve once so meta initialization and post-sharding loading use the same model class.
        self._streaming_loader = None
        if not self._freeze_vocab and not self._is_lora and _streaming_enabled():
            candidate = model_cls or get_model_by_name(self.model_config.hf_config.model_type)
            loader = getattr(candidate, "load_checkpoint_to_local_shards", None)
            if callable(loader) and _has_safetensors(self.model_config.local_path):
                model_cls = candidate
                self._streaming_loader = loader

        # FSDP-Turbo performs the CP split after fusion.
        cp_size = self.ulysses_sequence_parallel_size
        self.ulysses_sequence_parallel_size = 1
        try:
            return super()._build_module(model_cls=model_cls)
        finally:
            self.ulysses_sequence_parallel_size = cp_size

    def _build_fsdp_module(self, module):
        from fsdp_turbo.fsdp_turbo import FSDPTurbo

        self._fp32_head = PrecisionType.is_fp32(get_hf_head_dtype(self.model_config.hf_config))
        if self._fp32_head:
            if self.model_config.use_fused_kernels:
                raise ValueError("FP32 projection requires model.use_fused_kernels=False")
            _enable_fp32_projection(module)
            # FSDP wraps both the head and the root; preserve native output dtypes.
            self.fsdp_turbo_config.distributed.fsdp_plan.output_dtype = None

        full_state = None if self._streaming_loader is not None else module.state_dict()
        self._turbo = FSDPTurbo(self.fsdp_turbo_config, module)
        module = self._turbo.model
        self.pass_packed_cu_seqlens = getattr(self, "pass_packed_cu_seqlens", False) or supports_packed_cu_seqlens(
            module
        )
        offload_policy = None
        if self.engine_config.offload_policy or self.engine_config.forward_only:
            self._is_offload_param = False
            self._is_offload_optimizer = False
            offload_policy = True
            self._uses_fsdp2_cpu_offload_policy = True
        if self._streaming_loader is not None:
            from verl.utils.distributed.device import get_device_id

            materialize_device = "cpu" if offload_policy else get_device_id()
            self._streaming_loader(module, self.model_config.local_path, materialize_device=materialize_device)
            if offload_policy:
                for buffer in module.buffers():
                    buffer.data = buffer.data.to(get_device_id())
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.barrier()
        else:
            fsdp2_load_full_state_dict(module, full_state, None, offload_policy)

        return module

    def _quantization_enabled(self) -> bool:
        """Return whether turbo_config enables FSDP-Turbo weight quantization."""
        configs = (
            getattr(self, "fsdp_turbo_config", None),
            getattr(getattr(self, "engine_config", None), "turbo_config", None),
        )
        for config in configs:
            if config is None:
                continue
            if isinstance(config, dict):
                quant = config.get("quantization")
                plan = quant.get("quantization_plan") if isinstance(quant, dict) else None
                recipe = plan.get("quant_recipe") if isinstance(plan, dict) else None
            else:
                quant = getattr(config, "quantization", None)
                plan = getattr(quant, "quantization_plan", None)
                recipe = getattr(plan, "quant_recipe", None) if plan is not None else None
            if recipe:
                return True
        return False

    def _build_optimizer(self, module):
        optimizer = super()._build_optimizer(module)
        # FSDPTurbo's trainer clears the quantized-weight cache before each
        # optimizer step; verl builds the optimizer itself, so attach the same hook.
        # Only quantized runs use cached_weight_quant, and older FSDP-Turbo
        # releases may not provide the cache hook at all.
        if self._quantization_enabled():
            self._attach_quant_cache_hook(module, optimizer)
        return optimizer

    @staticmethod
    def _attach_quant_cache_hook(module, optimizer):
        if not isinstance(getattr(optimizer, "__dict__", None), dict):
            return
        if optimizer.__dict__.get("_verl_quant_cache_hook"):
            return
        try:
            from fsdp_turbo.quantization import cache as quant_cache
        except ImportError:
            return
        hook = getattr(quant_cache, "hook_optimizer_step", None)
        clear_cache = getattr(quant_cache, "clear_weight_cache", None)
        step_key = "step"
        before = optimizer.__dict__.get(step_key)
        if callable(hook):
            hook(module, optimizer)
        if optimizer.__dict__.get(step_key) is before and callable(clear_cache):
            # hook_optimizer_step guards itself with a module-global flag, so a
            # second optimizer in the same process would otherwise be skipped.
            original_step = optimizer.step

            def step_with_cache_clear(*args, **kwargs):
                clear_cache()
                return original_step(*args, **kwargs)

            optimizer.__dict__[step_key] = step_with_cache_clear
        if optimizer.__dict__.get(step_key) is before:
            return
        optimizer._verl_quant_cache_hook = True

    def prepare_model_inputs(self, micro_batch):
        model_inputs, output_args = super().prepare_model_inputs(micro_batch)
        if not tu.get_non_tensor_data(micro_batch, "enable_routing_replay", default=False):
            return model_inputs, output_args

        routes = micro_batch.get("routed_experts")
        if routes is None:
            raise ValueError(
                "Rollout routing replay requires routed_experts from rollout.enable_rollout_routing_replay=True"
            )
        input_ids = micro_batch["input_ids"]
        if routes.is_nested:
            if (
                routes.ndim != 4
                or not input_ids.is_nested
                or not torch.equal(routes.offsets().to(input_ids.offsets().device), input_ids.offsets())
            ):
                raise ValueError(
                    "Rollout routing replay requires routed_experts aligned with the absolute input token positions"
                )
        elif routes.ndim < 3:
            raise ValueError(
                "Rollout routing replay requires routed_experts with at least 3 dimensions (..., num_layers, top_k)"
            )

        packed_tokens = model_inputs["input_ids"]
        targets = (routes.values() if routes.is_nested else routes.reshape(-1, *routes.shape[-2:])).to(
            device=packed_tokens.device, dtype=torch.int32
        )
        pad_size = int(output_args.get("pad_size", 0))
        if pad_size:
            targets = torch.cat((targets, targets.new_full((pad_size, *targets.shape[1:]), -1)), dim=0)
        # Non-VLM CP already sliced input_ids; VLM slices post-embedding inside FSDPTurbo.
        if self.use_ulysses_sp and packed_tokens.shape[1] != targets.shape[0]:
            cp_size = self.ulysses_sequence_parallel_size
            if targets.shape[0] % cp_size != 0:
                raise ValueError(
                    f"Rollout routing replay routes length ({targets.shape[0]}) is not divisible by "
                    f"CP/SP size ({cp_size})."
                )
            if getattr(self, "ulysses_parallel_group", None) is not None:
                cp_rank = torch.distributed.get_rank(self.ulysses_parallel_group)
            else:
                cp_rank = self._parallel_state.get_cp_rank()
            chunk = targets.shape[0] // cp_size
            targets = targets.narrow(0, cp_rank * chunk, chunk).contiguous()
        if packed_tokens.shape[1] != targets.shape[0]:
            raise ValueError(
                f"Rollout routing replay routes length ({targets.shape[0]}) does not match "
                f"packed input_ids length ({packed_tokens.shape[1]})."
            )
        model_inputs["routed_experts"] = targets.unsqueeze(0)
        return model_inputs, output_args

    def prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func):
        if self._fp32_head and output.logits.dtype != torch.float32:
            raise RuntimeError("The LM head did not return FP32 logits as requested by head_dtype")
        return super().prepare_model_outputs(output, output_args, micro_batch, logits_processor_func)

    def _get_per_tensor_param(self, layered_summon=False, base_sync_done=False, **kwargs):
        weights, peft_config = super()._get_per_tensor_param(
            layered_summon=layered_summon, base_sync_done=base_sync_done, **kwargs
        )
        export_weights = getattr(getattr(self, "_turbo", None), "export_hf_weights", None)
        if callable(export_weights) and (peft_config is None or not base_sync_done):
            weights = export_weights(weights)
        return weights, peft_config

    def _get_hf_export_per_tensor_param(self):
        if self._freeze_vocab:
            # Only standalone HF checkpoints include the immutable source tensors.
            weights, peft_config = super()._get_per_tensor_param()
            return self._turbo.export_hf_weights(weights, include_frozen_vocab=True), peft_config
        weights, peft_config = super()._get_hf_export_per_tensor_param()
        if getattr(self, "_is_lora", False):
            export_weights = getattr(getattr(self, "_turbo", None), "export_hf_weights", None)
            if callable(export_weights):
                weights = export_weights(weights)
        return weights, peft_config

    def _is_cp_enabled(self):
        return self._parallel_state.get_cp_group_size() > 1

    def _process_cp_config(self):
        if self.ulysses_sequence_parallel_size > 1:
            raise ValueError(
                "Do not enable both FSDP-Turbo CP and verl Ulysses SP. "
                "Configure CP through fsdp_config.turbo_config.distributed "
                "and set ulysses_sequence_parallel_size=1."
            )

        self.model_config.hf_config._attn_implementation = "eager"
        # Reuse VERL sequence slicing/gathering for the complete Turbo CP group.
        # KV AllGather must also enable this path when Ulysses itself has size 1.
        self.ulysses_sequence_parallel_size = self._parallel_state.get_cp_group_size()
        self.ulysses_parallel_group = self._parallel_state.get_cp_group()
        self.use_ulysses_sp = True

    def get_data_parallel_rank(self):
        if not hasattr(self, "_parallel_state"):
            return super().get_data_parallel_rank()
        return self._parallel_state.get_data_rank()

    def get_data_parallel_size(self):
        if not hasattr(self, "_parallel_state"):
            return super().get_data_parallel_size()
        return self._parallel_state.get_data_group_size()

    def get_data_parallel_group(self):
        if not hasattr(self, "_parallel_state"):
            return super().get_data_parallel_group()
        return self._parallel_state.get_data_group()

    def is_mp_src_rank_with_outputs(self):
        if not hasattr(self, "_parallel_state"):
            return super().is_mp_src_rank_with_outputs()

        # Dispatch uses the ``data`` axis of (data, kvallgather, ulysses, tp),
        # not the ``dp`` axis of (dp, fsdp, tp). FSDP ranks therefore process
        # distinct data shards and must all participate in the data-group
        # loss/metrics collectives in TrainingWorker._postprocess_output.
        # Select one model-parallel source per data rank, without filtering
        # the FSDP coordinate.
        is_collect = self._parallel_state.get_tp_rank() == 0
        if self._is_cp_enabled():
            is_collect = is_collect and self._parallel_state.get_cp_rank() == 0
        return is_collect

    def optimizer_step(self):
        """
        Clip gradients, skip update if non-finite, and step optimizer.

        Returns:
            grad_norm (float): Norm of gradients before clipping.
        """
        assert self.optimizer_config.clip_grad is not None

        # getattr fallback: some subclasses (e.g. VeOmniEngine) bypass FSDPEngine.__init__.
        scaler = getattr(self, "scaler", None)

        # Unscale gradients before clip so the clip threshold is applied to true gradient
        # magnitudes, not scaled ones. scaler.step() will skip the update if any grad is inf/nan.
        if scaler is not None:
            scaler.unscale_(self.optimizer)

        from fsdp_turbo.training.clip_grads import clip_grad_norm

        grad_norm_value = clip_grad_norm(model=self.module, max_norm=self.optimizer_config.clip_grad)
        grad_norm = torch.tensor(grad_norm_value, device=next(self.module.parameters()).device, dtype=torch.float32)

        try:
            if scaler is not None:
                # scaler handles inf/nan skipping internally via _check_inf_per_device.
                scaler.step(self.optimizer)
                scaler.update()
            else:
                # if grad_norm is not finite, skip the update
                if not torch.isfinite(grad_norm):
                    print(f"WARN: grad_norm is not finite: {grad_norm}")
                    self.optimizer.zero_grad()
                else:
                    self.optimizer.step()
        finally:
            on_step_end = getattr(getattr(self, "_turbo", None), "on_step_end", None)
            if callable(on_step_end):
                on_step_end()

        return grad_norm.item()

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        if device == "cpu":
            on_step_end = getattr(getattr(self, "_turbo", None), "on_step_end", None)
            if callable(on_step_end):
                on_step_end()
        return super().to(device=device, model=model, optimizer=optimizer, grad=grad)
