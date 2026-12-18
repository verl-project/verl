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


_QWEN4_RL_ALIGNMENT = __import__("os").environ.get("QWEN4_RL_ALIGNMENT") == "1"

if _QWEN4_RL_ALIGNMENT:
    import logging
import torch

from verl.workers.engine.fsdp.models.monkey_patch import supports_packed_cu_seqlens
from verl.workers.engine.fsdp.utils.fsdp_utils import fsdp2_load_full_state_dict

from ..base import EngineRegistry
from .transformer_impl import FSDPEngineWithLMHead


if _QWEN4_RL_ALIGNMENT:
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
    def _init_device_mesh(self):
        if _QWEN4_RL_ALIGNMENT:
            import torch
            import torch_npu as q4n
            q4n.npu.set_deterministic_level(3)
            assert q4n._C._npu_get_deterministic_level() == 3 and torch.are_deterministic_algorithms_enabled()
            torch.set_num_threads(16)
            print('Q4_LEVEL', __file__, __import__('os').getpid(), torch.npu.current_device(), q4n._C._npu_get_deterministic_level(), 'cpu_threads=', torch.get_num_threads(), flush=True)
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
        init_parallel_state(self.fsdp_turbo_config)
        self._parallel_state = get_parallel_state()
        if self._is_cp_enabled():
            self._process_cp_config()

    if _QWEN4_RL_ALIGNMENT:
        def _init_language_model(self, model_cls, torch_dtype):
            config = self.model_config.hf_config
            if getattr(self.engine_config, "qwen4_ple_sharded_load", False):
                if config.model_type != "qwen4_moe" or self._is_lora:
                    raise ValueError("qwen4_ple_sharded_load requires a non-LoRA qwen4_moe model")
                if self.rank != 0:
                    # Only rank zero needs the complete CPU table for the initial broadcast.
                    with torch.device("meta"):
                        return model_cls._from_config(config, dtype=torch_dtype).eval()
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

        if _QWEN4_RL_ALIGNMENT:
            config = self.model_config.hf_config
            replay_config = getattr(self.engine_config, "router_replay", None) or {}
            mode = replay_config.get("mode", "disabled") if hasattr(replay_config, "get") else replay_config.mode
            replay = mode != "disabled" and not self.engine_config.forward_only
            if replay:
                if mode != "R3" or config.model_type != "qwen4_moe" or not self.model_config.use_remove_padding:
                    raise ValueError("FSDP-Turbo gate replay requires Qwen4 MoE with R3 and remove_padding")
                if self._is_cp_enabled() or self.use_ulysses_sp:
                    raise ValueError("Qwen4 gate replay requires CP=SP=1")
                plan = getattr(self.fsdp_turbo_config.distributed, "router_replay_plan", None)
                if getattr(plan, "enabled", False):
                    raise ValueError("Cannot combine Qwen4 gate hooks with native Turbo router replay")

            self._fp32_head = config.model_type == "qwen4_moe" and getattr(config, "head_dtype", None) == "float32"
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
        module = FSDPTurbo(self.fsdp_turbo_config, module).model
        if _QWEN4_RL_ALIGNMENT:
            self._routing = None
            if replay:
                self._routing = Qwen4Routing(module)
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
        if _QWEN4_RL_ALIGNMENT:
            if getattr(self.engine_config, "qwen4_ple_sharded_load", False):
                from verl.workers.engine.fsdp.utils.fsdp_utils import load_state_dict_with_sharded_ple, restore_ple_device

                fsdp2_load_full_state_dict(
                    module, full_state, None, offload_policy, state_dict_loader=load_state_dict_with_sharded_ple
                )
                if offload_policy and not self.engine_config.forward_only:
                    restore_ple_device(module)
            else:
                fsdp2_load_full_state_dict(module, full_state, None, offload_policy)
        else:
            fsdp2_load_full_state_dict(module, full_state, None, offload_policy)

        return module

    if _QWEN4_RL_ALIGNMENT:
        def _export_weight(self, name, param, device):
            if self.model_config.hf_config.model_type == "qwen4_moe" and name.endswith(
                ".ple.ple_embedding.ngram_embedding.weight"
            ):
                from verl.workers.engine.fsdp.utils.fsdp_utils import iter_ple_shards

                yield from iter_ple_shards(name, param, self.model_config.local_path, device)
            else:
                for key, value in super()._export_weight(name, param, device):
                    if key.endswith(".linear_attn.A_log"):
                        value = value.to(torch.bfloat16)
                    yield key, value

        def forward_backward_batch(self, data, loss_function, forward_only=False):
            from time import perf_counter
            start = perf_counter()
            try:
                result = super().forward_backward_batch(data, loss_function, forward_only)
                print(f"Q4_BATCH rank={self.rank} forward_only={forward_only} "
                      f"host_s={perf_counter()-start:.6f}", flush=True)
                return result
            finally:
                # FSDP runs backward before advancing to the next micro-batch.
                if self._routing is not None:
                    self._routing.clear()

        def prepare_model_inputs(self, micro_batch):
            inputs, output_args = super().prepare_model_inputs(micro_batch)
            if self._routing is not None:
                self._routing.prepare(micro_batch, output_args["pad_size"])
            return inputs, output_args

        def prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func):
            if self._fp32_head and output.logits.dtype != torch.float32:
                raise RuntimeError("Qwen4 FP32 projection did not return FP32 logits")
            if self._routing is not None:
                self._routing.validate_replay()
                phase = "update_actor" if torch.is_grad_enabled() else "old_log_prob"
                if phase not in self._logged_phases:
                    logger.info(
                        "[Q4_HOOK] rank=%s phase=%s gates=%s logits=%s",
                        self.rank,
                        phase,
                        self._routing.layer_count,
                        output.logits.dtype,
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
        if _QWEN4_RL_ALIGNMENT:
            from time import perf_counter
            from verl.utils.logger.rollout_trace import record_qwen4_policy
            record_qwen4_policy(self.module, "actor_before")
            started = perf_counter()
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

        if _QWEN4_RL_ALIGNMENT:
            clipped = perf_counter()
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

        if _QWEN4_RL_ALIGNMENT:
            print(f"Q4_OPT rank={self.rank} grad_clip_s={clipped-started:.6f} "
                  f"optimizer_host_s={perf_counter()-clipped:.6f}", flush=True)
            record_qwen4_policy(self.module, "actor_after")
        return grad_norm.item()


if _QWEN4_RL_ALIGNMENT:
    from functools import partial

    class Qwen4Routing:
        """Bind each gate to its decoder slot, independent of forward or recompute order."""

        def __init__(self, model):
            layers = model.model.language_model.layers
            gates = [layer.mlp.gate for layer in layers]
            if not gates or len(set(gates)) != len(gates):
                raise ValueError("Qwen4 R3 requires a distinct gate per decoder layer")
            self.layer_count = len(gates)
            self.top_k = model.config.text_config.num_experts_per_tok
            if self.top_k < 2:
                raise ValueError("Qwen4 R3 requires top_k >= 2 to recognize zero-filled rows")
            self.clear()
            for index, gate in enumerate(gates):
                gate.register_forward_hook(partial(self._select, index))

        def clear(self):
            self._routes = None
            self._seen = set()

        def prepare(self, micro_batch, pad_size):
            """Keep the current packed routes alive through the matching backward."""
            self.clear()
            routes = micro_batch.get("routed_experts")
            if routes is None:
                raise RuntimeError("Missing rollout routes. Enable rollout.enable_rollout_routing_replay.")
            ids = micro_batch["input_ids"]
            if routes.is_nested:
                if not torch.equal(routes.offsets(), ids.offsets()):
                    raise ValueError("Qwen4 R3 route offsets do not match packed input_ids")
                routes = routes.values()
            expected = (ids.values().numel(), self.layer_count, self.top_k)
            if routes.shape != expected or routes.dtype not in (
                torch.uint8,
                torch.int16,
                torch.int32,
                torch.int64,
            ):
                raise ValueError(
                    f"Qwen4 R3 expected integer routes {expected}, got {routes.shape} {routes.dtype}"
                )
            # The agent zero-fills the final unobserved token. Static packing adds a suffix.
            if pad_size:
                routes = torch.nn.functional.pad(routes, (0, 0, 0, 0, 0, pad_size))
            self._routes = routes.long()

        def validate_replay(self):
            if len(self._seen) != self.layer_count:
                missing = sorted(set(range(self.layer_count)) - self._seen)
                raise RuntimeError(f"Qwen4 R3 missed decoder gates {missing}")

        def _select(self, index, gate, inputs, output):
            if self._routes is None:
                return None
            logits, weights, native_ids = output
            targets = self._routes[:, index]
            if targets.shape != native_ids.shape:
                raise ValueError(f"Qwen4 R3 gate {index} expected {targets.shape}, got {native_ids.shape}")
            self._seen.add(index)
            missing = (targets == 0).all(dim=-1, keepdim=True) | (targets < 0).any(dim=-1, keepdim=True)
            ids = torch.where(missing, native_ids, targets)
            if gate.norm_topk_prob:
                # Gathering after a full softmax can underflow every replayed expert to zero.
                selected = torch.softmax(logits.gather(-1, ids), dim=-1, dtype=torch.float32)
            else:
                selected = torch.softmax(logits, dim=-1, dtype=torch.float32).gather(-1, ids)
            return logits, selected.to(weights.dtype), ids
