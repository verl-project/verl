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

from itertools import groupby

import torch
from torch.distributed.tensor import DTensor

from verl.utils.distributed.device import get_device_id, get_device_name
from verl.utils.expert_weight_shards import ExpertWeightFragment, iter_expert_weight_fragments
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.fsdp.models.monkey_patch import supports_packed_cu_seqlens
from verl.workers.engine.fsdp.utils.fsdp_utils import fsdp2_load_full_state_dict

from ..base import EngineRegistry
from .transformer_impl import FSDPEngineWithLMHead


@EngineRegistry.register(model_type="language_model", backend="fsdp_turbo", device=["cuda", "npu"])
class FSDPTurboEngineWithLMHead(FSDPEngineWithLMHead):
    def supports_expert_weight_fragments(self):
        """Whether this actor can export every packed expert using the fragment protocol."""
        peft_model = getattr(self.module, "_fsdp_wrapped_module", self.module)
        if (
            self.model_config.hf_config.model_type != "deepseek_v4"
            or get_device_name() != "npu"
            or hasattr(peft_model, "peft_config")
            or self._rollout_weight_quantizer is not None
        ):
            return False
        experts = [
            param
            for name, param in self.module.named_parameters()
            if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj"))
        ]
        return bool(experts) and all(
            isinstance(param, DTensor) and "ep" in (param.device_mesh.mesh_dim_names or ()) for param in experts
        )

    def _iter_rollout_parameters(self, params, *, expert_fragments=False):
        """Stream EP/E-FSDP shards without reconstructing packed expert tensors."""
        if not expert_fragments:
            yield from super()._iter_rollout_parameters(params)
            return
        if not self.supports_expert_weight_fragments():
            raise ValueError("Expert fragments require unquantized NPU DeepSeek-V4 EP experts without PEFT")
        for name, param in params.items():
            if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
                for fragment in iter_expert_weight_fragments(name, param, device=get_device_id()):
                    yield fragment.name, fragment
            else:
                yield from super()._iter_rollout_parameters({name: param})

    def _init_device_mesh(self):
        super()._init_device_mesh()
        self._init_turbo_config()

    def _init_turbo_config(self):
        from fsdp_turbo.distributed.parallel_state import get_parallel_state, init_parallel_state
        from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, _dict_to_dataclass
        from fsdp_turbo.utils.device import set_accelerator_compatible

        set_accelerator_compatible()
        self.fsdp_turbo_config = _dict_to_dataclass(FSDPTurboConfig, self.engine_config.turbo_config)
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

    def _build_module(self):
        from fsdp_turbo.models.utils import get_model_by_name
        from fsdp_turbo.utils.model import set_fused_overrides

        import verl.utils.tensor.model as verl_model_utils

        set_fused_overrides(self.model_config.hf_config, self.fsdp_turbo_config)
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
        from fsdp_turbo.fsdp_turbo import FSDPTurbo

        full_state = module.state_dict()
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
        fsdp2_load_full_state_dict(module, full_state, None, offload_policy)

        return module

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

    def _get_per_tensor_param(self, layered_summon=False, base_sync_done=False, **kwargs):
        weights, peft_config = super()._get_per_tensor_param(
            layered_summon=layered_summon, base_sync_done=base_sync_done, **kwargs
        )
        export_weights = getattr(getattr(self, "_turbo", None), "export_hf_weights", None)
        if callable(export_weights) and (peft_config is None or not base_sync_done):
            if kwargs.get("expert_fragments"):
                weights = self._export_fragment_stream(weights, export_weights)
            else:
                weights = export_weights(weights)
        return weights, peft_config

    @staticmethod
    def _export_fragment_stream(weights, export_weights):
        """Only ordinary tensors need Turbo conversion. Fragments already have HF names and coordinates."""
        for fragmented, group in groupby(weights, key=lambda item: isinstance(item[1], ExpertWeightFragment)):
            if fragmented:
                yield from group
            else:
                yield from export_weights(group)

    def _get_hf_export_per_tensor_param(self):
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
