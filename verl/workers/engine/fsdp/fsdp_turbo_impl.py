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

import gc
import os

import torch

from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_name, get_torch_device
from verl.utils.fsdp_utils import fsdp2_load_full_state_dict

from ..base import EngineRegistry
from .transformer_impl import EngineTrainModeCtx, FSDPEngineWithLMHead


class _FSDPTurboTrainModeCtx(EngineTrainModeCtx):
    """Defer optimizer state loading to optimizer_step() when optimizer_offload is enabled.

    Eagerly loading optimizer states at train_mode() entry keeps params, grads,
    AdamW states, and backward activations resident on device simultaneously from
    step 2 onward, causing multi-step OOM on large MoE models. Keep optimizer
    states on CPU during forward_backward_batch() and stage them onto device only
    inside optimizer_step().
    """

    def _context_switch(self, device):
        if self.disable_auto_offload:
            return
        if device != "cpu" and self.mode == "train" and self.engine.is_optimizer_offload_enabled:
            if not self.engine.is_param_offload_enabled:
                return
            self.engine.to(device=device, model=True, optimizer=False, grad=True)
            return
        super()._context_switch(device)


@EngineRegistry.register(model_type="language_model", backend="fsdp_turbo", device=["cuda", "npu"])
class FSDPTurboEngineWithLMHead(FSDPEngineWithLMHead):
    def _init_device_mesh(self):
        super()._init_device_mesh()
        self._init_turbo_config()

    def _init_turbo_config(self):
        from fsdp_turbo.distributed.parallel_state import get_parallel_state, init_parallel_state
        from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, _dict_to_dataclass
        from fsdp_turbo.utils.device import set_accelerator_compatible

        set_accelerator_compatible()
        config_class = getattr(self.model_config, "fsdp_turbo_config_class", FSDPTurboConfig)
        self.fsdp_turbo_config = _dict_to_dataclass(config_class, self.engine_config.turbo_config)
        self.fsdp_turbo_config.distributed.fsdp_plan.cpu_offload = (
            self.engine_config.offload_policy or self.engine_config.forward_only
        )
        init_parallel_state(self.fsdp_turbo_config)
        self._parallel_state = get_parallel_state()
        if self._is_ulysses_enabled():
            self._process_ulysses_config()

    def _build_module(self):
        from fsdp_turbo.models.utils import get_model_by_name
        from fsdp_turbo.utils.model import set_fused_overrides

        import verl.utils.model as verl_model_utils

        set_fused_overrides(self.model_config.hf_config, self.fsdp_turbo_config)
        build_model = getattr(self.model_config, "build_fsdp_turbo_model", None)
        if build_model is not None:
            # fsdp2_load_full_state_dict broadcasts the materialized state from global rank zero.
            return build_model(
                self.engine_config, self.fsdp_turbo_config.distributed, init_device="cpu" if self.rank == 0 else "meta"
            )

        turbo_model_cls = get_model_by_name(self.fsdp_turbo_config.model.model_name_or_path)
        _orig_get_class = verl_model_utils.get_hf_auto_model_class
        if turbo_model_cls is not None:
            verl_model_utils.get_hf_auto_model_class = lambda **kw: turbo_model_cls

        # Do not let verl's Qwen VLM monkey patch slice the text model before
        # FSDP-Turbo's post-fusion model patch does the CP split.
        cp_size = self.ulysses_sequence_parallel_size
        self.ulysses_sequence_parallel_size = 1
        try:
            return super()._build_module()
        finally:
            self.ulysses_sequence_parallel_size = cp_size
            if turbo_model_cls is not None:
                verl_model_utils.get_hf_auto_model_class = _orig_get_class

    def _build_fsdp_module(self, module):
        if self.engine_config.router_replay["mode"] == "R3" and not getattr(
            module, "supports_rollout_router_replay", False
        ):
            raise ValueError(f"{type(module).__name__} does not support FSDPTurbo rollout router replay (R3)")

        from fsdp_turbo.fsdp_turbo import FSDPTurbo

        full_state = module.state_dict()
        module = FSDPTurbo(self.fsdp_turbo_config, module).model
        offload_policy = None
        if self.engine_config.offload_policy or self.engine_config.forward_only:
            self._is_offload_param = False
            self._is_offload_optimizer = False
            offload_policy = True
            self._uses_fsdp2_cpu_offload_policy = True
        fsdp2_load_full_state_dict(module, full_state, None, offload_policy)

        return module

    def prepare_model_inputs(self, micro_batch):
        model_inputs, output_args = super().prepare_model_inputs(micro_batch)
        prepare_inputs = getattr(getattr(self, "model_config", None), "prepare_fsdp_turbo_model_inputs", None)
        if prepare_inputs is not None:
            model_inputs = prepare_inputs(micro_batch, model_inputs, output_args)
        if not tu.get_non_tensor_data(micro_batch, "enable_routing_replay", default=False):
            return model_inputs, output_args
        if self.engine_config.router_replay["mode"] != "R3":
            raise ValueError("FSDPTurbo supports rollout router replay (R3) only")
        if self.use_ulysses_sp:
            raise ValueError("FSDPTurbo router replay does not support sequence parallelism")

        routes = micro_batch.get("routed_experts")
        if routes is None:
            raise ValueError("R3 requires routed_experts from rollout.enable_rollout_routing_replay=True")
        input_ids = micro_batch["input_ids"]
        if routes.ndim != 4 or not routes.is_nested or not torch.equal(routes.offsets(), input_ids.offsets()):
            raise ValueError("R3 requires routed_experts aligned with the absolute input token positions")
        use_remove_padding = tu.get_non_tensor_data(micro_batch, "use_remove_padding", default=True)
        response_mask = micro_batch["response_mask"]
        if use_remove_padding:
            packed_tokens = model_inputs["input_ids"]
            offsets = input_ids.offsets().to(device=packed_tokens.device, dtype=torch.long)
            valid_length = int(offsets[-1].item())
            pad_size = packed_tokens.shape[1] - valid_length
            if pad_size < 0:
                raise ValueError("Packed inputs cannot be shorter than their token offsets")
            # TransferQueue stores compact int16 indices. Ascend masked_fill needs int32.
            packed_routes = routes.values().to(device=packed_tokens.device, dtype=torch.int32)
            sample_has_response = (
                torch.stack([row.bool().any() for row in response_mask.unbind()])
                if response_mask.is_nested
                else response_mask.bool().any(dim=1)
            ).to(device=packed_tokens.device)
            lengths = offsets.diff()
            replay_mask = sample_has_response.repeat_interleave(lengths)
            nonempty_ends = offsets[1:][lengths > 0] - 1
            if nonempty_ends.numel():
                replay_mask[nonempty_ends] = False
            packed_routes = packed_routes.masked_fill(~replay_mask[:, None, None], -1)
            if pad_size:
                suffix = packed_routes.new_full((pad_size, *packed_routes.shape[1:]), -1)
                packed_routes = torch.cat((packed_routes, suffix), dim=0)
            model_inputs["routed_experts"] = packed_routes.unsqueeze(0)
            return model_inputs, output_args

        attention_mask = model_inputs["attention_mask"]
        # TransferQueue stores compact int16 indices. Ascend masked_fill needs int32.
        routes = routes.to(torch.int32).to_padded_tensor(-1, output_size=(*attention_mask.shape, *routes.shape[2:]))
        if response_mask.is_nested:
            response_mask = response_mask.to_padded_tensor(0)
        # The last input token was never fed back to vLLM. Synthetic padding
        # samples have no generated tokens and use the model's normal routing.
        replay_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
        replay_mask[:, :-1] = attention_mask[:, 1:].bool() & response_mask.any(dim=1, keepdim=True)
        model_inputs["routed_experts"] = routes.masked_fill_(~replay_mask[:, :, None, None], -1)
        return model_inputs, output_args

    def get_per_tensor_param(self, layered_summon=False, base_sync_done=False, **kwargs):
        weights, peft_config = super().get_per_tensor_param(layered_summon, base_sync_done, **kwargs)
        export_weights = getattr(self.model_config, "export_fsdp_turbo_weights", None)
        if export_weights is not None and (peft_config is None or not base_sync_done):
            weights = export_weights(weights)
        return weights, peft_config

    def _is_ulysses_enabled(self):
        return self._parallel_state.is_group_enable("ulysses")

    def _process_ulysses_config(self):
        if self.ulysses_sequence_parallel_size > 1:
            raise ValueError(
                "Do not enable both FSDP-Turbo CP and verl Ulysses SP. "
                "Use fsdp_kwargs.distributed.ulysses_parallel_size for Turbo CP "
                "and set ulysses_sequence_parallel_size=1."
            )

        self.model_config.hf_config._attn_implementation = "eager"
        self.ulysses_sequence_parallel_size = self._parallel_state.get_ulysses_group_size()
        self.ulysses_parallel_group = self._parallel_state.get_ulysses_group()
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
        is_collect = self._parallel_state.get_tp_rank() == 0
        if self._is_ulysses_enabled():
            is_collect = is_collect and self._parallel_state.get_ulysses_rank() == 0
        return is_collect

    def train_mode(self, **kwargs):
        return _FSDPTurboTrainModeCtx(self, **kwargs)

    def forward_backward_batch(self, data, loss_function, forward_only=False):
        """Suspend automatic Python cyclic GC during micro-batches to avoid cross-rank ~300ms stalls.

        Set ``VERL_FSDP_TURBO_SUSPEND_GC=0`` to disable this behavior.
        """
        suspend_gc = os.environ.get("VERL_FSDP_TURBO_SUSPEND_GC", "1").lower() not in ("0", "false", "no")
        was_gc_enabled = suspend_gc and gc.isenabled()
        if was_gc_enabled:
            gc.disable()
        try:
            return super().forward_backward_batch(data, loss_function, forward_only=forward_only)
        finally:
            if was_gc_enabled:
                gc.collect()
                gc.enable()

    def optimizer_step(self):
        """
        Clip gradients, skip update if non-finite, and step optimizer.

        When optimizer_offload is enabled, optimizer states stay on CPU during
        forward_backward_batch() and are staged onto device only around the step.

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

        needs_step = scaler is not None or bool(torch.isfinite(grad_norm))
        offload_optimizer_for_step = (
            needs_step and self.is_optimizer_offload_enabled and self.optimizer is not None
        )
        if offload_optimizer_for_step:
            get_torch_device().empty_cache()
            self.to(device=get_device_name(), model=False, optimizer=True, grad=False)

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
            if offload_optimizer_for_step:
                self.to(device="cpu", model=False, optimizer=True, grad=False)
                get_torch_device().empty_cache()

        return grad_norm.item()
