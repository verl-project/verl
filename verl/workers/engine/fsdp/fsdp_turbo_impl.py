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

import logging

import torch

from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.fsdp.models.monkey_patch import supports_packed_cu_seqlens
from verl.workers.engine.fsdp.utils.fsdp_utils import fsdp2_load_full_state_dict

from ..base import EngineRegistry
from .transformer_impl import FSDPEngineWithLMHead

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class _Float32LMHead(torch.nn.Linear):
    """Project the same BF16 parameters as vLLM without rounding the logits to BF16."""

    def forward(self, hidden_states, loss_function=None, labels=None):
        if loss_function is not None:
            return loss_function(hidden_states, self.weight, self.bias, labels)
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            return torch.nn.functional.linear(hidden_states.float(), self.weight.float())


@EngineRegistry.register(model_type="language_model", backend="fsdp_turbo", device=["cuda", "npu"])
class FSDPTurboEngineWithLMHead(FSDPEngineWithLMHead):
    _qwen4_r3 = False
    _fp32_head = False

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

    def _init_language_model(self, model_cls, torch_dtype):
        config = self.model_config.hf_config
        if getattr(self.engine_config, "ple_sharded_load", False):
            if config.model_type != "qwen4_moe" or self._is_lora:
                raise ValueError("ple_sharded_load requires a non-LoRA qwen4_moe model")
            from .qwen4_ple import init_ple_model

            return init_ple_model(model_cls, config, self.model_config.local_path, torch_dtype)
        return super()._init_language_model(model_cls, torch_dtype)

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

        config = getattr(module, "config", None)
        is_qwen4 = getattr(config, "model_type", None) == "qwen4_moe"
        plan = getattr(getattr(self.fsdp_turbo_config, "rl_accelerate", None), "router_replay_plan", None)
        self._qwen4_r3 = is_qwen4 and getattr(plan, "enabled", False)
        if self._qwen4_r3:
            if not self.model_config.use_remove_padding or self._is_cp_enabled() or self.use_ulysses_sp:
                raise ValueError("Qwen4 R3 requires remove_padding and CP=SP=1")
            if plan.num_experts != config.text_config.num_experts:
                raise ValueError("Qwen4 R3 num_experts must match the checkpoint")
            if config.text_config.num_experts_per_tok < 2:
                raise ValueError("Qwen4 R3 requires top_k >= 2 to recognize zero-filled rows")
            gates = [layer.mlp.gate for layer in module.model.language_model.layers]
            if len(set(gates)) != config.text_config.num_hidden_layers:
                raise ValueError("Qwen4 R3 requires a distinct gate per decoder layer")

        self._fp32_head = is_qwen4 and getattr(config, "head_dtype", None) == "float32"
        if self._fp32_head:
            if self.model_config.use_fused_kernels:
                raise ValueError("Qwen4 FP32 projection requires model.use_fused_kernels=False")
            head = module.lm_head
            if (
                not isinstance(head, torch.nn.Linear)
                or type(head).__name__ not in ("Linear", "Qwen4MoeLMHead")
                or head.bias is not None
            ):
                raise ValueError("The Qwen4 FP32 head requires an unquantized, bias-free Linear")
            # Keep the parameter object, its state-dict key and optimizer state.
            module.lm_head = _Float32LMHead(head.in_features, head.out_features, bias=False, device="meta")
            module.lm_head.weight = head.weight
            # FSDP wraps both the head and the root; preserve native output dtypes.
            self.fsdp_turbo_config.distributed.fsdp_plan.output_dtype = None

        full_state = module.state_dict()
        self._turbo = FSDPTurbo(self.fsdp_turbo_config, module)
        module = self._turbo.model
        if self._qwen4_r3:
            controller = self._turbo.router_replay_controller
            if controller is None or controller.num_moe_layers != config.text_config.num_hidden_layers:
                raise ValueError("Qwen4 R3 requires one gate per decoder layer")
            self._logged_phases = set()
        self.pass_packed_cu_seqlens = getattr(self, "pass_packed_cu_seqlens", False) or supports_packed_cu_seqlens(
            module
        )
        offload_policy = None
        if self.engine_config.offload_policy or self.engine_config.forward_only:
            self._is_offload_param = False
            self._is_offload_optimizer = False
            offload_policy = True
            self._uses_fsdp2_cpu_offload_policy = True
        if getattr(self.engine_config, "ple_sharded_load", False):
            from functools import partial

            from .qwen4_ple import load_state_dict_with_sharded_ple, materialize_ple_shards, restore_ple_device

            materialize_ple_shards(module)
            loader = partial(
                load_state_dict_with_sharded_ple,
                model_dir=self.model_config.local_path,
                expected_parts=config.text_config.split_ngram_parts,
            )

            fsdp2_load_full_state_dict(module, full_state, None, offload_policy, state_dict_loader=loader)
            if offload_policy:
                restore_ple_device(module)
        else:
            fsdp2_load_full_state_dict(module, full_state, None, offload_policy)
        return module

    def _export_weight(self, name, param, device):
        config = self.model_config.hf_config
        if config.model_type == "qwen4_moe" and name.endswith(".ple.ple_embedding.ngram_embedding.weight"):
            from .qwen4_ple import iter_ple_shards

            expected = getattr(getattr(config, "text_config", config), "split_ngram_parts", None)
            yield from iter_ple_shards(name, param, self.model_config.local_path, expected, device)
            return
        yield from super()._export_weight(name, param, device)

    def forward_backward_batch(self, data, loss_function, forward_only=False):
        try:
            return super().forward_backward_batch(data, loss_function, forward_only)
        except Exception:
            # A failed forward will not reach Turbo's optimizer-step cleanup.
            if self._qwen4_r3:
                self._turbo.router_replay_controller.clear()
            raise

    def prepare_model_inputs(self, micro_batch):
        model_inputs, output_args = super().prepare_model_inputs(micro_batch)
        if not tu.get_non_tensor_data(micro_batch, "enable_routing_replay", default=False):
            return model_inputs, output_args

        routes = micro_batch.get("routed_experts")
        if routes is None:
            raise ValueError(
                "Rollout routing replay requires routed_experts from rollout.enable_rollout_routing_replay=True"
            )
        if self._qwen4_r3:
            text = self.model_config.hf_config.text_config
            if routes.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64):
                raise ValueError("Qwen4 R3 requires integer expert IDs")
            if routes.shape[-2:] != (text.num_hidden_layers, text.num_experts_per_tok):
                raise ValueError("Qwen4 R3 layer count or top-k does not match the checkpoint")
            output_args["replay_start"] = self._turbo.router_replay_controller.resolve_count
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
        elif self._qwen4_r3:
            # A matching packed total can still put a token's routes in the next sample.
            if (
                routes.ndim != 4
                or routes.size(0) != input_ids.size(0)
                or not torch.all(input_ids.offsets().diff() == routes.size(1))
            ):
                raise ValueError("Qwen4 R3 requires dense routes to match each input sequence length")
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
            raise RuntimeError("Qwen4 FP32 projection did not return FP32 logits")
        if "replay_start" in output_args:
            controller = self._turbo.router_replay_controller
            resolved = controller.resolve_count - output_args.pop("replay_start")
            if not controller.is_active or resolved != controller.num_moe_layers:
                raise RuntimeError(f"Qwen4 R3 replayed {resolved} of {controller.num_moe_layers} gates")
            phase = "update_actor" if torch.is_grad_enabled() else "old_log_prob"
            if phase not in self._logged_phases:
                logger.info(
                    "[Q4_R3] rank=%s phase=%s gates=%s logits=%s", self.rank, phase, resolved, output.logits.dtype
                )
                self._logged_phases.add(phase)
        return super().prepare_model_outputs(output, output_args, micro_batch, logits_processor_func)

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

        try:
            # Clip the true gradient magnitudes after undoing loss scaling.
            if scaler is not None:
                scaler.unscale_(self.optimizer)

            from fsdp_turbo.training.clip_grads import clip_grad_norm

            grad_norm_value = clip_grad_norm(model=self.module, max_norm=self.optimizer_config.clip_grad)
            grad_norm = torch.tensor(grad_norm_value, device=next(self.module.parameters()).device, dtype=torch.float32)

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
