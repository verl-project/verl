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
import os

import torch

from verl.utils.distributed.device import get_device_id, get_device_name
from verl.workers.engine.fsdp.models.monkey_patch import supports_packed_cu_seqlens
from verl.workers.engine.fsdp.utils.fsdp_utils import fsdp2_load_full_state_dict

from ..base import EngineRegistry
from .transformer_impl import FSDPEngineWithLMHead

logger = logging.getLogger(__file__)


def _use_kimi_training_state_dict(module, incompatible_keys=None):
    """Keep packed training shards; rollout export uses get_per_tensor_param."""
    for child in module.modules():
        if hasattr(child, "_export_external_state_dict"):
            child._export_external_state_dict = False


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
                "flash_attention_2" if self.model_config.hf_config.model_type == "kimi_k31" else attn_implementation
            )
        init_parallel_state(self.fsdp_turbo_config)
        self._parallel_state = get_parallel_state()
        if self._is_cp_enabled():
            self._process_cp_config()

    def _build_module(self):
        if self.model_config.hf_config.model_type == "kimi_k31":
            from accelerate import init_empty_weights
            from fsdp_turbo.models.kimi.kimi_k31_pro.configuration_kimi_k31_pro import (
                KimiK31ProConfig,
                KimiK31ProVisionConfig,
                KimiLinearConfig,
            )
            from fsdp_turbo.models.kimi.kimi_k31_pro.dsa import KimiK31ProForConditionalGeneration

            from verl.utils.tensor.torch_dtypes import PrecisionType

            # Preserve the rollout/checkpoint identity; normalize only the
            # training model's configuration to the current Turbo schema.
            original = self.model_config.hf_config
            config = KimiK31ProConfig(**original.to_dict())
            if isinstance(config.text_config, dict):
                config.text_config = KimiLinearConfig(**config.text_config)
            if isinstance(config.vision_config, dict):
                config.vision_config = KimiK31ProVisionConfig(**config.vision_config)
            for source, target in (
                (original, config),
                (original.text_config, config.text_config),
                (original.vision_config, config.vision_config),
            ):
                target._attn_implementation = source._attn_implementation
            text = config.text_config
            dsa = text.dsa_config
            full_layers = set(text.linear_attn_config["full_attn_layers"])
            if dsa is None or set(dsa["dsa_layers"]) != full_layers:
                raise ValueError("Kimi K3.1 DSA layers must match the non-KDA layers")
            dsa.setdefault("implementation", os.environ.get("VERL_DSA_IMPLEMENTATION", "eager"))
            if (
                dsa.get("index_topk_freq", 1) != 1
                or dsa.get("index_rope_dim", 0) != 0
                or dsa.get("indexer_use_fp8", False)
            ):
                raise ValueError("Kimi K3.1 GRPO requires a BF16 NoPE indexer on each DSA layer")
            with init_empty_weights():
                module = KimiK31ProForConditionalGeneration(config)
            dtype = self.engine_config.model_dtype or (
                torch.float32 if not self.engine_config.forward_only else torch.bfloat16
            )
            module.to(PrecisionType.to_dtype(dtype))
            for index, layer in enumerate(module.language_model.model.layers):
                if index + 1 in full_layers:
                    # GRPO has no auxiliary indexer objective in this adapter.
                    layer.self_attn.indexer.requires_grad_(False)
            if self.model_config.enable_gradient_checkpointing:
                module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            return module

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

        if self.model_config.hf_config.model_type == "kimi_k31":
            # Wrap the meta model first, then materialize only final local shards.
            module = FSDPTurbo(self.fsdp_turbo_config, module).model
            if self.fsdp_turbo_config.distributed.fsdp_plan.cpu_offload:
                self._is_offload_param = False
                self._is_offload_optimizer = False
                self._uses_fsdp2_cpu_offload_policy = True

            from .streaming_loader import load_kimi_k31_checkpoint_to_local_shards

            materialize_device = "cpu" if self.fsdp_turbo_config.distributed.fsdp_plan.cpu_offload else get_device_id()
            zero_init = os.environ.get("VERL_KIMI_ZERO_INIT") == "1"
            if zero_init and torch.distributed.get_rank() == 0:
                logger.warning(
                    "KIMI_ZERO_INIT: materializing zero local parameter shards without reading model weights"
                )
            load_kimi_k31_checkpoint_to_local_shards(
                module,
                None if zero_init else self.model_config.local_path,
                materialize_device=materialize_device,
            )
            # The native model defaults to inference-style w1/w2/w3 export
            # after EP wrapping. Standard FSDP checkpoints must retain packed
            # DTensor names and placements instead. Restore this training
            # contract after resume too, without changing the checkpoint manager.
            _use_kimi_training_state_dict(module)
            module.register_load_state_dict_post_hook(_use_kimi_training_state_dict)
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

        return grad_norm.item()
