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

"""VeOmni SeedOmni multi-module RL engine for verl.

Composes VeOmni's :class:`~veomni.models.seed_omni.omni_model_runtime.OmniModelRuntime`
via :func:`build_omni_model_runtime` directly — no inheritance from VeOmni's standalone
``OmniTrainer`` — so multi-module FSDP2/EP/CP wrapping, per-module ``ParallelState``
scoping, mixed AdamW/Muon optimizers, and DCP checkpointing stay inside VeOmni without
coupling verl to ``OmniTrainer``'s SFT lifecycle.
"""

from __future__ import annotations

import logging
import math
import os
from contextlib import nullcontext
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
from tensordict import TensorDict
from veomni.arguments.omni_arguments_types import (
    OmniArguments,
    OmniDataArguments,
    OmniModelRuntimeArguments,
    build_omni_model_runtime_args,
)
from veomni.distributed.async_offload import reset_async_activation_offload
from veomni.distributed.parallel_state import init_parallel_state_from_config
from veomni.distributed.sequence_parallel.ulysses import _Gather as _SpGather
from veomni.models.seed_omni.modules.base.sp_shard import sp_local_len, sp_valid_in_window
from veomni.models.seed_omni.omni_model_runtime import OmniModelRuntime, build_omni_model_runtime
from veomni.trainer.callbacks import TrainerState

import verl.utils.tensor.torch_functional as verl_F
from verl.utils.distributed.device import get_device_id, get_device_name, get_torch_device
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.model import extract_multi_modal_inputs
from verl.workers.config import CheckpointConfig, HFModelConfig, OptimizerConfig, VeOmniOmniEngineConfig
from verl.workers.engine.fsdp.utils.ulysses import (
    get_ulysses_sequence_parallel_group,
    set_ulysses_sequence_parallel_group,
)
from verl.workers.engine.fused_lm_head import (
    fused_lm_head_forward,
    resolve_and_validate_fused_backend,
    resolve_hf_lm_head_postprocess,
    validate_fused_backend_for_head,
)

from ..base import BaseEngine, BaseEngineCtx, EngineRegistry
from ..utils import detach_tree, postprocess_batch_func, prepare_micro_batches
from .utils.router_replay import RouterReplayAction, VeOmniRouterReplay
from .utils.veomni_utils import (
    load_veomni_model_to_gpu,
    load_veomni_optimizer,
    offload_veomni_model_to_cpu,
    offload_veomni_optimizer,
)

logger = logging.getLogger(__name__)


def _empty_host_cache() -> None:
    """Release cached pinned host buffers (e.g. from async activation offload) back to the OS."""
    if hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()


def _to_plain_config(val: Any) -> Any:
    """Convert OmegaConf containers to plain Python dict/list when passed inline from Hydra."""
    if isinstance(val, (str, os.PathLike)) or val is None:
        return val
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(val):
            return OmegaConf.to_container(val, resolve=True)
    except ImportError:
        pass
    return val


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class VeOmniOmniEngine(BaseEngine):
    """verl ``BaseEngine`` composing VeOmni's :class:`OmniModelRuntime`.

    Owns only the verl <-> SeedOmni adapter boundary:
    - translates verl configs into :class:`OmniArguments` and builds :class:`OmniModelRuntime`;
    - manages per-module CPU/device offload (respecting FSDP2 ``CPUOffloadPolicy`` and
      ``extra_parallel_only`` modules) and forwards checkpointing, optimizer/scheduler
      stepping, and lockstep HF-source weight streaming to :class:`OmniModelRuntime`.
    """

    def __init__(
        self,
        model_config: HFModelConfig,
        engine_config: VeOmniOmniEngineConfig,
        optimizer_config: OptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config

        self.args: Optional[OmniArguments] = None
        self.device: Optional[torch.device] = None
        self.model: Optional[OmniModelRuntime] = None
        self.mode: Optional[str] = None
        self._rollout_weight_quantizer = None
        self._router_replay_mode: str = self.engine_config.router_replay.mode
        self.enable_routing_replay: bool = self._router_replay_mode != "disabled"
        self._router_replay: Optional[VeOmniRouterReplay] = None
        self._primary_backbone_name: str = ""
        self._text_encoder_name: str = ""
        self._fused_backend: Optional[str] = None
        self._lm_head_spec = None
        self._optimizer_deferred: bool = False

        self._for_inference = bool(engine_config.forward_only)
        role_tag = "ref" if self._for_inference else "actor"
        self._parallel_state_prefix = f"verl_omni_{role_tag}_{id(self)}"
        self.args = self._build_omni_arguments()
        self._base_parallel_state = init_parallel_state_from_config(
            self.args.model.accelerator, name=f"{self._parallel_state_prefix}:base"
        )

    # ------------------------------------------------------------------
    # BaseEngine lifecycle
    # ------------------------------------------------------------------

    def _build_omni_arguments(self) -> OmniArguments:
        """Translate verl's model/engine/optimizer/checkpoint configs into :class:`OmniArguments`."""
        ec = self.engine_config
        oc = self.optimizer_config
        mc = self.model_config

        if not ec.modules_config or not ec.train_graph:
            raise ValueError(
                "VeOmniOmniEngine requires `modules_config` and `train_graph` "
                "(YAML path or inline spec; see examples/veomni_omni/deepseek_v41_flash/)."
            )

        modules_spec = _to_plain_config(ec.modules_config)
        graph_spec = _to_plain_config(ec.train_graph)
        if isinstance(modules_spec, dict):
            modules_dict = dict(modules_spec)
        else:
            import yaml

            with open(modules_spec, encoding="utf-8") as f:
                modules_dict = yaml.safe_load(f) or {}

        # Apply optional per-module overrides (e.g. cp_size, ep_size, muon optimizer, QAT ops).
        overrides = _to_plain_config(ec.module_overrides)
        if overrides:
            for mod_name, mod_override in overrides.items():
                if mod_name in modules_dict and isinstance(mod_override, dict):
                    modules_dict[mod_name] = _deep_merge(modules_dict[mod_name], mod_override)

        args = OmniArguments(
            model=OmniModelRuntimeArguments(model_path=mc.local_path),
            data=OmniDataArguments(train_path=""),
        )
        args.model.set_launcher_config("modules", modules_dict)
        args.model.set_launcher_config(
            "train_graph", {"default": list(graph_spec)} if isinstance(graph_spec, (list, tuple)) else graph_spec
        )
        args.model.broadcast_model_weights_from_rank0 = ec.broadcast_model_weights_from_rank0
        args.model.extra_parallel_stream_load = ec.extra_parallel_stream_load

        acc = args.model.accelerator
        acc.init_device = ec.init_device
        # Sync top-level SP topology from the primary backbone module so `base` ParallelState
        # and `_validate_omni_dp_size` agree with per-module configs (never copy `ep_size`,
        # which would leak an EP dimension onto non-MoE modules).
        primary_name = ec.primary_backbone_module or next(
            (n for n in modules_dict if "llm" in n), next(iter(modules_dict), None)
        )
        primary_acc = (modules_dict.get(primary_name) or {}).get("accelerator") or {} if primary_name else {}
        acc.cp_size = int(primary_acc.get("cp_size", 1))
        acc.ulysses_size = int(primary_acc.get("ulysses_size", 1))
        acc.skip_sp_gather_between_modules = bool(primary_acc.get("skip_sp_gather_between_modules", False))
        acc.dp_replicate_size = -1
        acc.dp_shard_size = -1
        acc._resolve_topology()
        acc.fsdp_config.fsdp_mode = "fsdp2"
        acc.fsdp_config.fsdp_scope = ec.fsdp_scope
        acc.fsdp_config.reshard_after_forward = ec.enable_full_shard
        acc.fsdp_config.forward_prefetch = ec.forward_prefetch
        acc.fsdp_config.offload = ec.enable_fsdp_offload
        acc.fsdp_config.mixed_precision.enable = ec.mixed_precision
        acc.gradient_checkpointing.enable_reentrant = ec.enable_reentrant
        acc.offload_config.enable_async_activation = ec.enable_async_activation_offload
        acc.offload_config.activation_offload_modules = list(ec.activation_offload_modules)
        acc.offload_config.activation_offload_host_cache_limit_gb = ec.activation_offload_host_cache_limit_gb

        if oc is not None and not self._for_inference:
            opt = args.model.optimizer
            opt.type = getattr(oc, "optimizer", "adamw")
            opt.lr = oc.lr
            opt.weight_decay = oc.weight_decay
            opt.max_grad_norm = oc.clip_grad if oc.clip_grad is not None else 1.0
            opt.lr_warmup_ratio = getattr(oc, "lr_warmup_steps_ratio", 0.0)
            opt.lr_decay_style = getattr(oc, "lr_scheduler_type", "constant")
            opt.lr_min = getattr(oc, "min_lr_ratio", 0.0) * oc.lr if getattr(oc, "min_lr_ratio", None) else 0.0

        args.train.seed = ec.seed
        args.train.enable_full_determinism = ec.full_determinism
        args.train.hook_prefix = "packed"
        args.train.checkpoint.load_path = ec.load_checkpoint_path or None

        return args

    def _resolve_role_modules(self) -> None:
        """Identify primary backbone (for DP/CP/R3 queries) and text encoder (for lm_head)."""
        names = list(self.model.module_runtimes.keys())
        self._primary_backbone_name = self.engine_config.primary_backbone_module or next(
            (n for n in names if "llm" in n), names[-1]
        )
        self._text_encoder_name = (
            self.engine_config.text_encoder_module
            or next(
                (
                    n
                    for n, rt in self.model.module_runtimes.items()
                    if getattr(rt.omni_module, "lm_head", None) is not None
                ),
                None,
            )
            or next((n for n in names if "text_encoder" in n), names[0])
        )

    def initialize(self) -> None:
        self.device = torch.device(f"{get_device_name()}:{get_device_id()}")

        self.model = build_omni_model_runtime(
            build_omni_model_runtime_args(self.args),
            train_args=None if self._for_inference else self.args.train,
            for_inference=self._for_inference,
            parallel_state_prefix=self._parallel_state_prefix,
        )
        self.model.validate_hook_prefix(self.args.train.hook_prefix)
        if not self._for_inference:
            if self.model.optimizer is None:
                raise ValueError("VeOmniOmniEngine has nothing to train: every module is frozen.")
            total_steps = max(1, int(getattr(self.optimizer_config, "total_training_steps", 1) or 1))
            self.model._build_lr_scheduler(total_steps)

        self._resolve_role_modules()

        if self.model_config.use_fused_kernels:
            text_mod = self.model.module_runtimes[self._text_encoder_name].omni_module
            lm_head = getattr(text_mod, "lm_head", None)
            if lm_head is not None:
                fused_opts = self.model_config.fused_kernel_options or {}
                self._fused_backend = resolve_and_validate_fused_backend(fused_opts.get("impl_backend"))
                self._lm_head_spec = resolve_hf_lm_head_postprocess(text_mod)
                validate_fused_backend_for_head(
                    self._fused_backend,
                    has_bias=getattr(lm_head, "bias", None) is not None,
                    spec=self._lm_head_spec,
                )

        if self.enable_routing_replay:
            self._router_replay = VeOmniRouterReplay()
            backbone = self.model.module_runtimes[self._primary_backbone_name].model
            self._router_replay.install(backbone, mode=self._router_replay_mode)

        if self.is_param_offload_enabled:
            self.to("cpu", model=True, optimizer=self.is_optimizer_offload_enabled)

    @property
    def primary_parallel_state(self):
        if self.model is not None:
            return self.model.module_runtimes[self._primary_backbone_name].parallel_state
        return self._base_parallel_state

    @property
    def is_param_offload_enabled(self) -> bool:
        return bool(self.engine_config.param_offload)

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return bool(self.engine_config.optimizer_offload)

    def get_data_parallel_group(self):
        ps = self.primary_parallel_state
        return ps.dp_group if ps.dp_group is not None else dist.group.WORLD

    def get_data_parallel_rank(self) -> int:
        return int(self.primary_parallel_state.dp_rank)

    def get_data_parallel_size(self) -> int:
        return int(self.primary_parallel_state.dp_size)

    def get_context_parallel_group(self):
        ps = self.primary_parallel_state
        return ps.sp_group

    def get_model_parallel_group(self):
        raise NotImplementedError

    def is_mp_src_rank_with_outputs(self) -> bool:
        ps = self.primary_parallel_state
        return int(ps.sp_rank) == 0 if ps.sp_size > 1 else True

    def train_mode(self, **kwargs):
        return _OmniEngineModeCtx(self, mode="train", **kwargs)

    def eval_mode(self, **kwargs):
        return _OmniEngineModeCtx(self, mode="eval", **kwargs)

    @staticmethod
    def _uses_fsdp2_cpu_offload_policy(module_runtime) -> bool:
        """Whether FSDP2 ``CPUOffloadPolicy`` owns this module's CPU/device placement."""
        fsdp_cfg = module_runtime.mesh_accelerator.fsdp_config
        return fsdp_cfg.fsdp_mode == "fsdp2" and bool(fsdp_cfg.offload) and not bool(fsdp_cfg.extra_parallel_only)

    @torch.no_grad()
    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        del grad
        device_name = get_device_name()
        assert device in (device_name, "cpu"), f"Invalid device type: {device}"

        from torch.distributed.fsdp import FSDPModule

        if device == "cpu":
            for rt in self.model.module_runtimes.values():
                uses_policy = self._uses_fsdp2_cpu_offload_policy(rt)
                if model and not rt.reads_offline_cache:
                    if isinstance(rt.model, FSDPModule):
                        if uses_policy:
                            from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
                            from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state

                            for sub in rt.model.modules():
                                state = _get_module_fsdp_state(sub)
                                if state is not None and state._fsdp_param_group is not None:
                                    state._fsdp_param_group._training_state = TrainingState.IDLE
                            rt.model.reshard()
                        else:
                            offload_veomni_model_to_cpu(rt.model, empty_cache=False)
                    elif not uses_policy:
                        rt.model.cpu()
                if optimizer and rt.optimizer is not None and not uses_policy:
                    offload_veomni_optimizer(rt.optimizer)
            get_torch_device().empty_cache()
            _empty_host_cache()
        else:
            device_id = get_device_id()
            for rt in self.model.module_runtimes.values():
                uses_policy = self._uses_fsdp2_cpu_offload_policy(rt)
                if model and not rt.reads_offline_cache and not uses_policy:
                    load_veomni_model_to_gpu(rt.model)
                if optimizer and rt.optimizer is not None and not uses_policy:
                    load_veomni_optimizer(rt.optimizer, device_id)

    def optimizer_zero_grad(self) -> None:
        if self.model.optimizer is not None:
            self.model.optimizer.zero_grad()

    def _load_optimizers_to_device(self) -> None:
        device_id = get_device_id()
        for rt in self.model.module_runtimes.values():
            if rt.optimizer is not None and not self._uses_fsdp2_cpu_offload_policy(rt):
                load_veomni_optimizer(rt.optimizer, device_id)

    def _offload_optimizers_to_cpu(self) -> None:
        for rt in self.model.module_runtimes.values():
            if rt.optimizer is not None and not self._uses_fsdp2_cpu_offload_policy(rt):
                offload_veomni_optimizer(rt.optimizer)

    def optimizer_step(self) -> float:
        # Release idle cached activation blocks back to the CUDA driver before
        # clip_grad_norm's NCCL all_reduce (which allocates via cudaMallocAsync),
        # and flush PyTorch's CachingHostAllocator pinned shmem cache from async
        # activation offload so host RAM does not accumulate across RL steps.
        get_torch_device().empty_cache()
        _empty_host_cache()
        grad_norm = float(self.model.clip_grad_norm())
        if math.isfinite(grad_norm):
            defer_opt = self._optimizer_deferred
            if defer_opt:
                self._load_optimizers_to_device()
            try:
                self.model.optimizer.step()
            finally:
                if defer_opt:
                    self._offload_optimizers_to_cpu()
                    get_torch_device().empty_cache()
        else:
            logger.warning("VeOmniOmniEngine: non-finite grad_norm=%s, skipping optimizer.step()", grad_norm)
        return grad_norm

    def lr_scheduler_step(self):
        if self.model.lr_scheduler is None:
            return 0.0
        self.model.lr_scheduler.step()
        lrs = self.model.lr_scheduler.get_last_lr()
        return lrs[0] if lrs else 0.0

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        **kwargs,
    ) -> None:
        del hdfs_path, max_ckpt_to_keep, kwargs
        self.args.train.checkpoint.output_dir = local_path
        self.args.train.checkpoint.save_path = local_path
        self.model.save_dcp(TrainerState(global_step=global_step))
        self.model.wait_for_pending_save()

    def load_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        del_local_after_load: bool = True,
        **kwargs,
    ) -> None:
        del hdfs_path, del_local_after_load, kwargs
        resolved_path = local_path
        if not os.path.isdir(os.path.join(local_path, "model")) and os.path.isdir(local_path):
            step_dirs = sorted(
                (
                    (int(name.removeprefix("global_step_")), os.path.join(local_path, name))
                    for name in os.listdir(local_path)
                    if name.startswith("global_step_") and name.removeprefix("global_step_").isdigit()
                ),
                key=lambda item: item[0],
            )
            if step_dirs:
                resolved_path = step_dirs[-1][1]
        self.args.train.checkpoint.load_path = resolved_path
        self.model.load()

    def _reset_async_activation_offload(self) -> None:
        for rt in self.model.module_runtimes.values():
            if rt.args.accelerator.offload_config.enable_async_activation:
                reset_async_activation_offload(rt.model)

    def _cascade_module_reshard(self, micro_step: int, num_micro_steps: int) -> None:
        """Keep every module's FSDP2 params gathered across grad accumulation until the final micro-step."""
        if num_micro_steps <= 1:
            return
        if micro_step == 0:
            reshard = False
        elif micro_step == num_micro_steps - 1:
            reshard = True
        else:
            return
        for rt in self.model.module_runtimes.values():
            rt._model_reshard(reshard)

    def set_rollout_weight_quantizer(self, quantizer) -> None:
        self._rollout_weight_quantizer = quantizer

    @torch.no_grad()
    def _iter_hf_source_weights(self, *, skip_frozen_modules: bool = True):
        """Stream lockstep full GPU ``(hf_source_key, tensor)`` pairs across active SeedOmni modules.

        Mirrors ``VeOmniEngine._export_per_tensor_param`` in ``transformer_impl.py``:
        verl orchestrates the online RL weight refit loop while delegating to VeOmni's
        underlying export primitives (``OmniHFModuleLayout.export_weights``,
        ``ModelState`` for ``extra_parallel_only`` modules, and ``export_weights``).
        """
        from torch.distributed.tensor import DTensor
        from veomni.checkpoint.dcp_checkpointer import ModelState
        from veomni.models.checkpoint.convert import export_weights
        from veomni.models.seed_omni.utils.hf_layout import read_source_weight_files

        hf_source = self.model.hf_source
        layout = hf_source.layout if hf_source is not None else None
        available = set(read_source_weight_files(hf_source.path)) if hf_source is not None else None
        device = get_torch_device().current_device()
        device = torch.device(get_device_name(), device) if isinstance(device, int) else device

        for name, module_runtime in self.model.module_runtimes.items():
            if module_runtime.reads_offline_cache:
                continue
            if skip_frozen_modules and not module_runtime.has_trainable_parameters:
                continue

            mod_layout = layout.modules.get(name) if layout is not None else None
            with module_runtime._scoped():
                ps = module_runtime.parallel_state
                if mod_layout is not None and mod_layout.export_weights is not None:
                    raw_iter = mod_layout.export_weights(module_runtime.model)
                elif getattr(ps, "extra_parallel_only", False):
                    raw_iter = ModelState(module_runtime.model, parallel_state=ps).state_dict().items()
                else:
                    raw_iter = export_weights(module_runtime.model)

                for mod_key, tensor in raw_iter:
                    if layout is not None:
                        src_key = layout.source_key(name, mod_key, available)
                        if src_key is None:
                            continue
                        out_key = src_key
                    else:
                        out_key = f"{name}.{mod_key}"
                    if isinstance(tensor, DTensor):
                        tensor = tensor.to(device, non_blocking=True).full_tensor()
                    elif tensor.device != device:
                        tensor = tensor.to(device, non_blocking=True)
                    yield out_key, tensor

    def get_per_tensor_param(self, **kwargs):
        del kwargs
        # Under manual param_offload or FSDP2 CPUOffloadPolicy the actor shards sit on CPU
        # and ``_iter_hf_source_weights`` stages one parameter at a time onto the accelerator
        # inside ``export_weights()``, avoiding whole-model reload alongside awake vLLM weights.
        raw_stream = self._iter_hf_source_weights(skip_frozen_modules=True)
        if self._rollout_weight_quantizer is not None:
            raw_stream = self._rollout_weight_quantizer(raw_stream)

        def _stream_and_cleanup():
            try:
                yield from raw_stream
            finally:
                if self.is_param_offload_enabled or self.engine_config.enable_fsdp_offload:
                    get_torch_device().empty_cache()

        return _stream_and_cleanup(), None


class _OmniEngineModeCtx(BaseEngineCtx):
    def __init__(self, engine: VeOmniOmniEngine, mode: str, **kwargs):
        super().__init__(engine=engine, mode=mode, **kwargs)

    def _context_switch(self, device):
        if self.disable_auto_offload:
            return
        if device != "cpu":
            if not self.engine.is_param_offload_enabled and not self.engine.is_optimizer_offload_enabled:
                return
            # Defer optimizer GPU load until optimizer_step() so AdamW states do not
            # occupy ~35 GiB/GPU during forward_backward_batch on large MoE models.
            self.engine._optimizer_deferred = self.mode == "train" and self.engine.is_optimizer_offload_enabled
            self.engine.to(
                device=device,
                model=self.engine.is_param_offload_enabled,
                optimizer=False,
                grad=self.engine.is_param_offload_enabled,
            )
            return
        self.engine._optimizer_deferred = False
        super()._context_switch(device)

    def __enter__(self):
        super().__enter__()
        assert isinstance(self.engine, VeOmniOmniEngine)
        for rt in self.engine.model.module_runtimes.values():
            rt.model.train(self.mode == "train")

    def __exit__(self, exc_type, exc_val, exc_tb):
        assert isinstance(self.engine, VeOmniOmniEngine)
        if self.mode == "train" and (self.zero_grad_on_exit or exc_type is not None):
            self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_val, exc_tb)


@EngineRegistry.register(model_type="language_model", backend=["veomni_omni"], device=["cuda", "npu"])
class VeOmniOmniEngineWithLMHead(VeOmniOmniEngine):
    """Language-model RL engine over SeedOmni DAGs (e.g. DeepSeek-V4.1 text/multimodal RL)."""

    def _build_packed_micro_batch(
        self, micro_batch: TensorDict
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, int, int]:
        """Build a flat packed batch for SeedOmni's ``packed_pre_forward`` / ``packed_post_forward`` hooks.

        Uses the standard SeedOmni packed vocabulary (``input_ids``, ``position_ids``,
        ``cu_seqlens``, plus any family modality inputs/masks), avoiding ``ConversationItem`` carriers.

        Returns ``(packed_batch, local_shift_labels, orig_offsets, orig_total_len, pad_size)``.
        """
        input_ids_nested = micro_batch["input_ids"]
        if input_ids_nested.is_nested:
            flat_ids = input_ids_nested.values().to(self.device, non_blocking=True)
            offsets = input_ids_nested.offsets().to(self.device, non_blocking=True)
        else:
            bsz, seqlen = input_ids_nested.shape
            flat_ids = input_ids_nested.reshape(-1).to(self.device, non_blocking=True)
            offsets = torch.arange(0, (bsz + 1) * seqlen, seqlen, device=flat_ids.device, dtype=torch.int64)

        orig_total_len = int(flat_ids.numel())
        ps = self.primary_parallel_state
        sp_size = int(ps.sp_size)
        sp_rank = int(ps.sp_rank)

        pad_size = 0
        if self.engine_config.pad_to_length:
            bucket = max(sp_size, int(self.engine_config.pad_to_length_bucket))
            if bucket % sp_size != 0:
                bucket = ((bucket + sp_size - 1) // sp_size) * sp_size
            target_len = ((orig_total_len + bucket - 1) // bucket) * bucket
            pad_size = target_len - orig_total_len

        offsets_cpu = offsets.cpu().tolist()
        sample_seqlens = [end - start for start, end in zip(offsets_cpu[:-1], offsets_cpu[1:], strict=True)]

        pos_chunks = [torch.arange(slen, device=self.device, dtype=torch.long) for slen in sample_seqlens]
        shift_label_chunks = []
        for start, end in zip(offsets_cpu[:-1], offsets_cpu[1:], strict=True):
            s_shift = torch.roll(flat_ids[start:end], shifts=-1, dims=0)
            s_shift[-1] = 0
            shift_label_chunks.append(s_shift)

        cu_offsets = list(offsets_cpu)
        if pad_size > 0:
            pad_id = int(getattr(self.model_config.tokenizer, "pad_token_id", 0) or 0)
            flat_ids = torch.cat([flat_ids, torch.full((pad_size,), pad_id, device=self.device, dtype=flat_ids.dtype)])
            pos_chunks.append(torch.arange(pad_size, device=self.device, dtype=torch.long))
            shift_label_chunks.append(torch.zeros((pad_size,), device=self.device, dtype=flat_ids.dtype))
            cu_offsets.append(orig_total_len + pad_size)

        position_ids = torch.cat(pos_chunks, dim=0).unsqueeze(0)
        packed_cu_seqlens = torch.tensor(cu_offsets, device=self.device, dtype=torch.int32)
        full_shift_labels = torch.cat(shift_label_chunks, dim=0)
        total_len = orig_total_len + pad_size

        if sp_size > 1 and ps.skip_sp_gather_between_modules:
            local_len = sp_local_len(total_len, sp_size)
            rows = sp_valid_in_window(total_len, sp_rank, sp_size)
            shard_start = sp_rank * local_len
            local_shift_labels = full_shift_labels[shard_start : shard_start + rows].contiguous()
        else:
            local_shift_labels = full_shift_labels

        packed_batch: dict[str, Any] = {
            "input_ids": flat_ids.unsqueeze(0),
            "position_ids": position_ids,
            "cu_seqlens": packed_cu_seqlens,
        }
        mm_inputs = extract_multi_modal_inputs(micro_batch.get("multi_modal_inputs", []))
        if mm_inputs:
            packed_batch.update(mm_inputs)
        if "image_mask" in micro_batch.keys():
            packed_batch["image_mask"] = micro_batch["image_mask"]
        elif mm_inputs and mm_inputs.get("pixel_values") is not None:
            image_token_id = getattr(self.model_config.hf_config, "image_token_id", None)
            if image_token_id is None and self.model_config.processor is not None:
                image_token_id = getattr(self.model_config.processor, "image_token_id", None)
            if image_token_id is not None:
                packed_batch["image_mask"] = (flat_ids == int(image_token_id)).unsqueeze(0)

        return packed_batch, local_shift_labels, offsets, orig_total_len, pad_size

    def _arm_router_replay(self, micro_batch: TensorDict, total_len: int, pad_size: int) -> None:
        rr = self._router_replay
        if rr is None or rr.action is RouterReplayAction.DISABLED:
            return
        if rr.action is RouterReplayAction.RECORD:
            rr.begin_microbatch()
            return

        routed = micro_batch.get("routed_experts", None)
        if routed is None:
            raise RuntimeError("router_replay REPLAY: micro_batch missing 'routed_experts'.")
        targets = (routed.values() if routed.is_nested else routed).to(device=self.device, dtype=torch.int64)
        if pad_size > 0:
            targets = torch.cat([targets, targets.new_zeros((pad_size, *targets.shape[1:]))], dim=0)

        ps = self.primary_parallel_state
        if ps.sp_size > 1:
            local_len = sp_local_len(total_len, ps.sp_size)
            padded_len = local_len * ps.sp_size
            if padded_len > total_len:
                targets = torch.cat([targets, targets.new_zeros((padded_len - total_len, *targets.shape[1:]))], dim=0)
            start = ps.sp_rank * local_len
            targets = targets[start : start + local_len].contiguous()
        rr.begin_microbatch(targets=list(targets.unbind(dim=1)))

    def _gather_recorded_experts(self, recorded_local: torch.Tensor, orig_total_len: int) -> torch.Tensor:
        """All-gather per-rank ``[local_len, L, topk]`` int16 routing indices across SP/CP and trim."""
        ps = self.primary_parallel_state
        if ps.sp_size <= 1:
            return recorded_local[:orig_total_len]
        local_bytes = recorded_local.contiguous().view(torch.uint8)
        gathered_bytes = _SpGather.apply(ps.sp_group, local_bytes, 0, False, False)[:orig_total_len]
        return gathered_bytes.view(torch.int16)

    def _gather_sp_token_tensor(
        self,
        local_tensor: torch.Tensor,
        total_len: int,
        orig_total_len: int,
        *,
        grad_scaler: bool = True,
    ) -> torch.Tensor:
        """Differentiable all-gather of a per-token tensor across ``sp_group`` and trim to ``orig_total_len``."""
        ps = self.primary_parallel_state
        if ps.sp_size <= 1 or not ps.skip_sp_gather_between_modules:
            return local_tensor[:orig_total_len]

        local_len = sp_local_len(total_len, ps.sp_size)
        pad_tail = local_len - local_tensor.shape[0]
        if pad_tail > 0:
            pad_shape = (pad_tail, *local_tensor.shape[1:])
            padded = torch.cat([local_tensor, local_tensor.new_zeros(pad_shape)], dim=0)
        else:
            padded = local_tensor.contiguous()

        return _SpGather.apply(ps.sp_group, padded, 0, grad_scaler, False)[:orig_total_len]

    def _compute_log_probs_and_entropy(
        self,
        local_hidden_states: torch.Tensor,
        local_shift_labels: torch.Tensor,
        temperature: float,
        calculate_entropy: bool,
        topk_labels: Optional[torch.Tensor] = None,
        return_logits: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        text_rt = self.model.module_runtimes[self._text_encoder_name]
        empty_shard = local_hidden_states.shape[0] == 0
        hidden_in = (
            local_hidden_states.new_zeros((1, local_hidden_states.shape[-1])) if empty_shard else local_hidden_states
        )
        labels_in = local_shift_labels.new_zeros((1,)) if empty_shard else local_shift_labels
        topk_in = None
        if topk_labels is not None:
            topk_in = topk_labels.new_zeros((1, topk_labels.shape[-1])) if empty_shard else topk_labels

        topk_log_probs: Optional[torch.Tensor] = None
        logits_out: Optional[torch.Tensor] = None
        with text_rt._scoped():
            lm_head = getattr(text_rt.model, "lm_head", None) or text_rt.omni_module.lm_head
            if (
                lm_head is not None
                and self.model_config.use_fused_kernels
                and self._fused_backend is not None
                and not return_logits
            ):
                log_probs, topk_lp, entropy = fused_lm_head_forward(
                    lm_head,
                    hidden_in.unsqueeze(0),
                    labels_in.unsqueeze(0),
                    temperature,
                    self._fused_backend,
                    topk_labels=topk_in.unsqueeze(0) if topk_in is not None else None,
                    head_spec=self._lm_head_spec,
                )
                log_probs = log_probs.squeeze(0)
                if topk_lp is not None:
                    topk_log_probs = topk_lp.squeeze(0)
                entropy = entropy.squeeze(0) if calculate_entropy and entropy is not None else None
            else:
                logits = lm_head(hidden_in) if lm_head is not None else text_rt.omni_module._project(hidden_in)
                logits = logits / temperature
                inplace_backward = not (calculate_entropy or return_logits)
                log_probs = verl_F.logprobs_from_logits(logits, labels_in, inplace_backward=inplace_backward)
                if return_logits:
                    logits_out = logits
                entropy = None
                if calculate_entropy:
                    if self.engine_config.entropy_from_logits_with_chunking:
                        entropy = verl_F.entropy_from_logits_with_chunking(
                            logits, chunk_size=self.engine_config.entropy_from_logits_chunk_size
                        )
                    else:
                        entropy = verl_F.entropy_from_logits(logits)

        if empty_shard:
            return (
                log_probs[:0],
                (topk_log_probs[:0] if topk_log_probs is not None else None),
                (entropy[:0] if entropy is not None else None),
                (logits_out[:0] if logits_out is not None else None),
            )
        return log_probs, topk_log_probs, entropy, logits_out

    def forward_backward_batch(
        self,
        data: TensorDict,
        loss_function: Optional[Callable],
        forward_only: bool = False,
    ) -> dict[str, Any]:
        ps = self.primary_parallel_state
        tu.assign_non_tensor(data, sp_size=int(ps.sp_size))
        return_model_output = tu.get_non_tensor_data(data=data, key="return_model_output", default=False)
        calculate_entropy = tu.get_non_tensor_data(data=data, key="calculate_entropy", default=False)
        temperature = float(tu.get_non_tensor_data(data=data, key="temperature", default=1.0))

        batch_num_tokens = data["loss_mask"].sum().to(self.device)
        dist.all_reduce(batch_num_tokens, op=dist.ReduceOp.SUM, group=self.get_data_parallel_group())
        tu.assign_non_tensor(data, batch_num_tokens=batch_num_tokens.item())
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )

        self._reset_async_activation_offload()
        num_micro_steps = len(micro_batches)
        output_lst = []
        grad_ctx = torch.no_grad() if forward_only else nullcontext()

        rr_active = self.enable_routing_replay and tu.get_non_tensor_data(data, "enable_routing_replay", default=False)
        if rr_active:
            assert self._router_replay is not None
            if self._router_replay_mode == "R2" and forward_only:
                self._router_replay.begin_record()
            else:
                self._router_replay.begin_replay()

        try:
            for micro_step, micro_batch in enumerate(micro_batches):
                micro_batch = micro_batch.to(self.device)
                if not forward_only:
                    self._cascade_module_reshard(micro_step, num_micro_steps)

                packed_batch, local_shift_labels, offsets, orig_total_len, pad_size = self._build_packed_micro_batch(
                    micro_batch
                )
                total_len = orig_total_len + pad_size
                self._arm_router_replay(micro_batch, total_len=total_len, pad_size=pad_size)
                score_centering = bool(
                    loss_function is not None
                    and tu.get_non_tensor_data(data=micro_batch, key="score_centering", default=False)
                )

                with grad_ctx, torch.profiler.record_function(f"omni_micro_batch{micro_step}"):
                    dag_out = self.model.forward(packed_batch, hook_prefix=self.args.train.hook_prefix)
                    local_hidden_states = dag_out["hidden_states"][f"{self._primary_backbone_name}.forward"]
                    if local_hidden_states.dim() == 3 and local_hidden_states.size(0) == 1:
                        local_hidden_states = local_hidden_states.squeeze(0)

                    sharded_lm = ps.sp_size > 1 and ps.skip_sp_gather_between_modules
                    local_topk_labels: Optional[torch.Tensor] = None
                    use_fused_sc = (
                        score_centering and self.model_config.use_fused_kernels and self._fused_backend is not None
                    )
                    if score_centering:
                        # Align last SP rank's tail to ``local_len`` so it matches
                        # ``score_centering_logits_processor``'s Ulysses pad+slice width.
                        if sharded_lm:
                            local_len = sp_local_len(total_len, int(ps.sp_size))
                            tail = local_len - local_hidden_states.shape[0]
                            if tail > 0:
                                local_hidden_states = torch.cat(
                                    [
                                        local_hidden_states,
                                        local_hidden_states.new_zeros((tail, local_hidden_states.shape[-1])),
                                    ],
                                    dim=0,
                                )
                                local_shift_labels = torch.cat(
                                    [local_shift_labels, local_shift_labels.new_zeros((tail,))],
                                    dim=0,
                                )
                        if use_fused_sc:
                            topk_nested = micro_batch["rollout_topk_ids"]
                            full_topk = (
                                topk_nested.values()
                                if topk_nested.is_nested
                                else topk_nested.reshape(-1, topk_nested.shape[-1])
                            ).to(self.device, non_blocking=True)
                            if pad_size > 0:
                                full_topk = torch.nn.functional.pad(full_topk, (0, 0, 0, pad_size), value=0)
                            if sharded_lm:
                                local_len = sp_local_len(total_len, int(ps.sp_size))
                                sp_pad = local_len * int(ps.sp_size) - total_len
                                if sp_pad > 0:
                                    full_topk = torch.nn.functional.pad(full_topk, (0, 0, 0, sp_pad), value=0)
                                shard_start = int(ps.sp_rank) * local_len
                                local_topk_labels = full_topk[shard_start : shard_start + local_len].contiguous()
                            else:
                                local_topk_labels = full_topk.contiguous()

                    local_log_probs, local_topk_log_probs, local_entropy, local_logits = (
                        self._compute_log_probs_and_entropy(
                            local_hidden_states,
                            local_shift_labels,
                            temperature=temperature,
                            calculate_entropy=calculate_entropy,
                            topk_labels=local_topk_labels,
                            return_logits=(score_centering and not use_fused_sc),
                        )
                    )

                    full_log_probs = self._gather_sp_token_tensor(local_log_probs, total_len, orig_total_len)
                    model_output: dict[str, Any] = {
                        "log_probs": torch.nested.nested_tensor_from_jagged(full_log_probs, offsets)
                    }
                    if local_entropy is not None:
                        full_entropy = self._gather_sp_token_tensor(local_entropy, total_len, orig_total_len)
                        model_output["entropy"] = torch.nested.nested_tensor_from_jagged(full_entropy, offsets)

                    if score_centering:
                        lp_kwargs: dict[str, Any] = {"data": micro_batch}
                        if self.engine_config.pad_to_length:
                            bucket = max(int(ps.sp_size), int(self.engine_config.pad_to_length_bucket))
                            if bucket % int(ps.sp_size) != 0:
                                bucket = ((bucket + int(ps.sp_size) - 1) // int(ps.sp_size)) * int(ps.sp_size)
                            lp_kwargs["pad_to_length_bucket"] = bucket
                        prev_sp_group = get_ulysses_sequence_parallel_group()
                        try:
                            set_ulysses_sequence_parallel_group(ps.sp_group if sharded_lm else None)
                            if local_topk_log_probs is not None:
                                sc_outputs = loss_function(
                                    student_topk_log_probs=local_topk_log_probs.unsqueeze(0), **lp_kwargs
                                )
                            else:
                                assert local_logits is not None
                                sc_outputs = loss_function(student_logits=local_logits.unsqueeze(0), **lp_kwargs)
                        finally:
                            set_ulysses_sequence_parallel_group(prev_sp_group)
                        for k, v in sc_outputs.items():
                            full_v = self._gather_sp_token_tensor(v.squeeze(0), total_len, orig_total_len)
                            model_output[k] = torch.nested.nested_tensor_from_jagged(full_v, offsets)

                    if self._router_replay is not None:
                        if self._router_replay.action is RouterReplayAction.RECORD:
                            rec = self._gather_recorded_experts(self._router_replay.take_recorded(), orig_total_len)
                            model_output["routed_experts"] = torch.nested.nested_tensor_from_jagged(rec, offsets)
                        elif self._router_replay.action is RouterReplayAction.REPLAY:
                            self._router_replay.validate_replay()

                    if loss_function is not None:
                        loss, metrics = loss_function(
                            model_output=model_output, data=micro_batch, dp_group=self.get_data_parallel_group()
                        )
                    else:
                        loss, metrics = None, {}

                if not forward_only and loss is not None:
                    loss.backward()
                    if self.engine_config.enable_async_activation_offload:
                        # Evicted pinned buffers from varying-shape MoE/packed micro-batches
                        # accumulate in PyTorch's unbounded C++ CachingHostAllocator (Shmem)
                        # unless flushed per micro-step.
                        _empty_host_cache()

                meta_info: dict[str, Any] = {"metrics": metrics}
                if loss is not None:
                    meta_info["loss"] = loss.detach().item()
                if forward_only or return_model_output:
                    meta_info["model_output"] = detach_tree(model_output)
                output_lst.append(meta_info)

            return postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)
        finally:
            if rr_active:
                self._router_replay.clear()
