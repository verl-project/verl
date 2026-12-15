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

import copy
import logging
import math
import os

import torch

from verl.utils.distributed.device import get_device_id, get_device_name
from verl.workers.engine.fsdp.models.monkey_patch import supports_packed_cu_seqlens
from verl.workers.engine.fsdp.utils.fsdp_utils import fsdp2_load_full_state_dict

from ..base import EngineRegistry
from .transformer_impl import FSDPEngineWithLMHead

logger = logging.getLogger(__file__)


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
        turbo_config = copy.deepcopy(self.engine_config.turbo_config)
        fsdp_plan = turbo_config.setdefault("distributed", {}).setdefault("fsdp_plan", {})
        # Preserve the historical forward-only default unless the launcher explicitly
        # selects a CPU offload policy for this engine.
        cpu_offload = bool(
            fsdp_plan.get("cpu_offload", self.engine_config.offload_policy or self.engine_config.forward_only)
        )
        fsdp_plan["cpu_offload"] = cpu_offload
        if cpu_offload and get_device_name() == "npu":
            fsdp_plan.setdefault("pin_memory", False)
        reshard_after_forward = self.engine_config.reshard_after_forward
        fsdp_plan["reshard_after_forward"] = True if reshard_after_forward is None else reshard_after_forward
        self.fsdp_turbo_config = _dict_to_dataclass(FSDPTurboConfig, turbo_config)
        if "ops" in turbo_config:
            from fsdp_turbo.ops.registry import set_ops_backend_config

            set_ops_backend_config(self.fsdp_turbo_config.ops)
        attn_implementation = getattr(self.fsdp_turbo_config.model, "attn_implementation", "eager")
        for config in (
            self.model_config.hf_config,
            getattr(self.model_config.hf_config, "text_config", None),
        ):
            if config is not None:
                config._attn_implementation = attn_implementation
        vision_config = getattr(self.model_config.hf_config, "vision_config", None)
        if vision_config is not None:
            vision_config._attn_implementation = (
                "flash_attention_2"
                if self.model_config.hf_config.model_type in {"kimi_k3", "kimi_k31"}
                else attn_implementation
            )
        init_parallel_state(self.fsdp_turbo_config)
        self._parallel_state = get_parallel_state()
        if self._is_cp_enabled():
            self._process_cp_config()

    def _build_module(self):
        if self.model_config.hf_config.model_type == "kimi_k31":
            # The checkpoint's reviewed HF view supplies the DSA and replay wrappers.
            # Build on meta, then load only final local shards after Turbo wrapping.
            cp_size = self.ulysses_sequence_parallel_size
            self.ulysses_sequence_parallel_size = 1
            try:
                return super()._build_module(load_pretrained=False, force_meta=True)
            finally:
                self.ulysses_sequence_parallel_size = cp_size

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

        if self.model_config.hf_config.model_type in {"kimi_k3", "kimi_k31"}:
            # Wrap the meta model first, then materialize only final local shards.
            module = FSDPTurbo(self.fsdp_turbo_config, module).model
            if self.fsdp_turbo_config.distributed.fsdp_plan.cpu_offload:
                self._is_offload_param = False
                self._is_offload_optimizer = False
                self._uses_fsdp2_cpu_offload_policy = True

            from .streaming_loader import load_kimi_k3_checkpoint_to_local_shards

            materialize_device = "cpu" if self.fsdp_turbo_config.distributed.fsdp_plan.cpu_offload else get_device_id()
            zero_init = os.environ.get("VERL_KIMI_ZERO_INIT") == "1"
            if zero_init and torch.distributed.get_rank() == 0:
                logger.warning(
                    "KIMI_ZERO_INIT: materializing zero local parameter shards without reading model weights"
                )
            load_kimi_k3_checkpoint_to_local_shards(
                module,
                None if zero_init else self.model_config.local_path,
                materialize_device=materialize_device,
            )
            moon_runtime = getattr(module, "_moonep_runtime", None)
            if moon_runtime is not None and getattr(moon_runtime.config, "kimi_k31_shmem_ring", False):
                logger.warning("MOONEP_STREAM_LOAD_RING: expert parameters owned by FSDP; shmem populated on use")
            if moon_runtime is not None and getattr(moon_runtime, "fsdp_owned_weights", False):
                # eFSDP>1 owns local shards; the VMM home is a transient full mirror.
                # Comparing shard storage with that mirror is not an alias invariant.
                for projection in moon_runtime._projections:
                    if projection.module_parameter().is_meta:
                        raise RuntimeError("MoonEP FSDP-owned parameter remained meta after streaming load")
                if torch.distributed.get_rank() == 0:
                    logger.warning(
                        "MOONEP_STREAM_LOAD_FSDP_OWNED projections=%s zero_init=%s",
                        len(moon_runtime._projections),
                        zero_init,
                    )
            elif moon_runtime is not None and not getattr(moon_runtime.config, "kimi_k31_shmem_ring", False):
                for projection in moon_runtime._projections:
                    local = projection.parameter.to_local()
                    if local.data_ptr() != projection.resources.home_weight.data_ptr():
                        raise RuntimeError("Kimi streaming load detached a MoonEP symmetric expert parameter")
                if torch.distributed.get_rank() == 0:
                    logger.warning(
                        "MOONEP_STREAM_LOAD_BOUND projections=%s zero_init=%s",
                        len(moon_runtime._projections),
                        zero_init,
                    )
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.barrier()
            return module

        full_state = module.state_dict()
        module = FSDPTurbo(self.fsdp_turbo_config, module).model
        self.pass_packed_cu_seqlens = getattr(self, "pass_packed_cu_seqlens", False) or supports_packed_cu_seqlens(
            module
        )
        offload_policy = None
        if self.fsdp_turbo_config.distributed.fsdp_plan.cpu_offload:
            self._is_offload_param = False
            self._is_offload_optimizer = False
            offload_policy = True
            self._uses_fsdp2_cpu_offload_policy = True
        fsdp2_load_full_state_dict(module, full_state, None, offload_policy)

        return module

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

        grad_norm = clip_grad_norm(model=self.module, max_norm=self.optimizer_config.clip_grad)
        if not math.isfinite(grad_norm):
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            marker = f"FSDP-Turbo NONFINITE GRADIENT: rank={rank} grad_norm={grad_norm} optimizer_step=False"
            logger.error(marker)
            self.optimizer.zero_grad()
            raise FloatingPointError(marker)
        elif scaler is not None:
            # scaler handles inf/nan skipping internally via _check_inf_per_device.
            scaler.step(self.optimizer)
            scaler.update()
        else:
            self.optimizer.step()

        return float(grad_norm)
