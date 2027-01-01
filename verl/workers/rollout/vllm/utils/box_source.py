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
"""vLLM box-source selection for unified one-sided READ ``sharded_p2p``.

======================  ===============================================  ==========================================
source                  when                                             what it tracks
======================  ===============================================  ==========================================
``plan_loads``          vLLM >= 0.34 with active direct reload           single & multi-dest scatters, quantized
                        (``direct_reload_active(model)``), no EPLB/spec  weights, PP/EP skips, real dtypes
``rank_local_bake``     fallback without native ``plan_loads`` (e.g.     ``narrow`` + ``copy_`` sub-boxes and
                        vllm-ascend without direct reload), plain BF16,  full-tensor scatters (MoE experts, norms)
                        PP=1, no quant/LoRA/spec/EPLB
``ownership``           PP>1 or EP>1 fallback for quantized, layerwise,  skips unowned PP layers & EP experts;
                        or vllm-ascend reloads without ``plan_loads``    loads owned tensors Whole via ``load_weights``
``none`` (BoxSource)    otherwise (EPLB, MTP drafter, explicit ``none``) every tensor read Whole via ``load_weights``
======================  ===============================================  ==========================================

IMPORTANT: ``PlanLoadsSource`` must run strictly inside the real cold ``_weight_reload_context()``
(when ``direct_reload_active(model)`` is already True). It never opens a destructive temporary
``start_reload / finish_reload`` probe outside a real weight update.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Mapping, Sequence
from typing import Optional

import torch

from verl.checkpoint_engine.sharded_p2p.installer import (
    SKIP_ACTION,
    WHOLE_ACTION,
    BoxSource,
    RankLocalBakeSource,
    Scatter,
    ScatterTarget,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = [
    "BoxSource",
    "OwnershipFilterBoxSource",
    "PlanLoadsSource",
    "RankLocalBakeSource",
    "select_box_source",
]

# Decoder-only layer regex (deliberately excludes vision/audio encoder stacks such as
# `visual.blocks.0.` or `vision_tower.encoder.layers.0.`).
_LAYER_RE = re.compile(r"(?:^|(?:^|\.)(?:model|language_model)\.)layers\.(\d+)\.")
_EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")


def _half_open_to_box(vllm_box: Sequence[tuple[int, int]]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Convert vLLM's half-open ``((start, stop), ...)`` box to verl's ``(offset, shape)``."""
    offset = tuple(int(start) for start, _ in vllm_box)
    shape = tuple(int(stop - start) for start, stop in vllm_box)
    return offset, shape


def _view_as_box(dst: torch.Tensor, box_shape: tuple[int, ...]) -> Optional[torch.Tensor]:
    """Return a view of ``dst`` shaped as ``box_shape``, or ``None`` if it cannot be viewed in place."""
    if tuple(dst.shape) == box_shape:
        return dst
    if dst.numel() != math.prod(box_shape):
        return None
    try:
        return dst.view(box_shape)
    except RuntimeError:
        return None


def _tensor_signature(t: torch.Tensor) -> tuple[int, int, tuple[int, ...], tuple[int, ...], torch.dtype, torch.device]:
    return (
        int(t.data_ptr()),
        int(t.storage_offset()),
        tuple(int(d) for d in t.shape),
        tuple(int(s) for s in t.stride()),
        t.dtype,
        t.device,
    )


def _write_param_name(write_obj) -> Optional[str]:
    """Extract fully-qualified parameter name from a vLLM ``reload.Write`` entry."""
    ten = getattr(write_obj, "tensor", None)
    if isinstance(ten, str) and ten:
        mod = getattr(write_obj, "module", None)
        if isinstance(mod, str) and mod:
            return f"{mod}.{ten}"
        return ten
    pn = getattr(write_obj, "param_name", None) or getattr(write_obj, "name", None)
    return pn if isinstance(pn, str) and pn else None


def _default_model_dtype(model: torch.nn.Module, vllm_config=None) -> torch.dtype:
    model_config = getattr(vllm_config, "model_config", None)
    dtype = getattr(model_config, "dtype", None)
    if isinstance(dtype, torch.dtype):
        return dtype
    first_param = next(model.parameters(), None)
    return first_param.dtype if first_param is not None else torch.bfloat16


def _has_vllm_plan_loads() -> bool:
    try:
        from vllm.distributed.weight_transfer.base import ParamMeta  # noqa: F401
        from vllm.model_executor.model_loader.reload import check_plannable, plan_loads  # noqa: F401
        from vllm.model_executor.model_loader.reload.direct import direct_reload_active  # noqa: F401
    except ImportError:
        return False
    return True


def _is_direct_reload_active(model: torch.nn.Module) -> bool:
    try:
        from vllm.model_executor.model_loader.reload.direct import direct_reload_active
    except ImportError:
        return False
    return bool(direct_reload_active(model))


def _is_layerwise_reload(model: torch.nn.Module) -> bool:
    """True when vLLM's reload.direct subsystem is present and ``model`` is NOT in direct reload."""
    try:
        from vllm.model_executor.model_loader.reload.direct import direct_reload_active
    except ImportError:
        return False
    return not bool(direct_reload_active(model))


class PlanLoadsSource(BoxSource):
    """vLLM >= 0.34 native box tracer backed by ``reload.plan_loads``.

    Supports single- and multi-destination ``Scatter`` writes, exact PP/EP skips, real checkpoint
    dtypes, and quantized models. Must be constructed inside an active direct-reload window
    (``_weight_reload_context()``).
    """

    name: str = "plan_loads"

    def __init__(
        self,
        model: torch.nn.Module,
        shapes: Mapping[str, Sequence[int]],
        *,
        vllm_config=None,
        dtypes: Optional[Mapping[str, torch.dtype]] = None,
    ) -> None:
        from vllm.distributed.weight_transfer.base import ParamMeta
        from vllm.model_executor.model_loader import reload
        from vllm.model_executor.model_loader.reload.direct import direct_reload_active

        from verl.workers.rollout.vllm.patch.npu_patch import normalize_npu_mxfp4_weight_names

        super().__init__()
        reload.check_plannable(model)
        if not direct_reload_active(model):
            raise RuntimeError(
                "PlanLoadsSource must be constructed inside an active _weight_reload_context() "
                "(direct_reload_active(model) is False)"
            )

        self.model = model
        default_dtype = _default_model_dtype(model, vllm_config)
        # Mirror `_update_weights()` so Ascend W4A8_MXFP models that use unpacked `.weight`
        # parameter names match `reload.plan_loads` instead of marking `.weight_packed` as SKIP.
        self._model_name_by_source: dict[str, str] = {
            src_name: model_name
            for model_name, src_name in normalize_npu_mxfp4_weight_names(model, ((name, name) for name in shapes))
        }
        metas = [
            ParamMeta(
                name=self._model_name_by_source[name],
                dtype=(dtypes or {}).get(name, default_dtype),
                shape=tuple(int(d) for d in shape),
            )
            for name, shape in shapes.items()
        ]
        self.plan = reload.plan_loads(model, metas)
        buffer_names = {n for n, _ in model.named_buffers()}
        named_params = dict(model.named_parameters())
        param_by_storage: dict[int, list[str]] = {}
        for pname, param in named_params.items():
            param_by_storage.setdefault(param.untyped_storage().data_ptr(), []).append(pname)
        self._written_params: dict[str, tuple[str, ...]] = {}
        self._param_sigs: dict[str, tuple] = {}
        plan_entries = getattr(self.plan, "entries", None)

        for name in shapes:
            model_name = self._model_name_by_source[name]
            vllm_boxes = self.plan.get_boxes(model_name)
            if vllm_boxes is None:
                # Never skip a model buffer that `model.load_weights` doesn't handle directly.
                self.plans[name] = WHOLE_ACTION if (name in buffer_names or model_name in buffer_names) else SKIP_ACTION
                continue

            dests = self.plan.get_dest(model_name)
            if not dests:
                self.plans[name] = WHOLE_ACTION
                continue

            scatter_targets: list[ScatterTarget] = []
            all_viewable = True
            for vllm_box, dst in dests:
                offset, box_shape = _half_open_to_box(vllm_box)
                viewed = _view_as_box(dst, box_shape)
                if viewed is None:
                    all_viewable = False
                    break
                scatter_targets.append(ScatterTarget(box=(offset, box_shape), dst=viewed))

            if all_viewable and scatter_targets:
                self.plans[name] = Scatter(targets=tuple(scatter_targets))
                written: list[str] = []
                entry = plan_entries.get(model_name) if isinstance(plan_entries, Mapping) else None
                entry_writes = getattr(entry, "writes", None)
                if entry_writes:
                    for w in entry_writes:
                        pn = _write_param_name(w)
                        if pn is not None:
                            written.append(pn)
                if not written:
                    for target in scatter_targets:
                        written.extend(param_by_storage.get(target.dst.untyped_storage().data_ptr(), ()))
                if written:
                    dedup = tuple(dict.fromkeys(written))
                    self._written_params[name] = dedup
                    for pn in dedup:
                        p = named_params.get(pn)
                        if p is not None and pn not in self._param_sigs:
                            self._param_sigs[pn] = _tensor_signature(p)
            else:
                self.plans[name] = WHOLE_ACTION

    def is_valid(self) -> bool:
        """Verify direct reload is still active and scattered parameter storages have not moved."""
        if not _is_direct_reload_active(self.model):
            return False
        if not self._param_sigs:
            return True
        live_params = dict(self.model.named_parameters())
        for pname, sig in self._param_sigs.items():
            param = live_params.get(pname)
            if param is None or _tensor_signature(param) != sig:
                return False
        return True

    def mark_loaded(self, names: Sequence[str]) -> None:
        """Report direct-scattered parameters to vLLM's reload tracker when available."""
        if not names:
            return
        plan_mark = getattr(self.plan, "mark_loaded", None)
        if callable(plan_mark):
            plan_mark([self._model_name_by_source.get(n, n) for n in names])
            return
        try:
            from vllm.model_executor.model_loader.reload.direct import mark_loaded as vllm_mark_loaded
        except ImportError:
            return
        param_names: list[str] = []
        for name in names:
            param_names.extend(self._written_params.get(name, ()))
        for pname in dict.fromkeys(param_names):
            vllm_mark_loaded(self.model, pname)


class OwnershipFilterBoxSource(BoxSource):
    """Lightweight PP/EP ownership skip filter for quantized, layerwise, or ``vllm-ascend`` reloads.

    Marks unowned pipeline-parallel decoder layers and unowned expert-parallel routed experts
    (both weight and scale keys) as :class:`Skip` so this worker pulls 0 bytes for them, while
    leaving all owned tensors on the :class:`Whole` ``model.load_weights`` path.
    """

    name: str = "ownership"

    def __init__(
        self,
        model: torch.nn.Module,
        shapes: Mapping[str, Sequence[int]],
        *,
        vllm_config=None,
    ) -> None:
        super().__init__()
        pc = getattr(vllm_config, "parallel_config", None)
        if bool(getattr(pc, "enable_eplb", False)):
            raise ValueError("OwnershipFilterBoxSource does not support EPLB")

        pp_size = int(getattr(pc, "pipeline_parallel_size", 1) or 1)
        layer_range: Optional[tuple[int, int]] = None
        if pp_size > 1:
            for mod in model.modules():
                if hasattr(mod, "start_layer") and hasattr(mod, "end_layer"):
                    layer_range = (int(mod.start_layer), int(mod.end_layer))
                    break

        local_experts: dict[int, set[int]] = {}
        if bool(getattr(pc, "enable_expert_parallel", False)):
            for mod_name, mod in model.named_modules():
                mgr = getattr(mod, "expert_map_manager", None)
                emap = getattr(mgr, "expert_map", None) if mgr is not None else None
                if emap is None:
                    emap = getattr(mod, "expert_map", None)
                if emap is None:
                    continue
                m = _LAYER_RE.search(mod_name + ".")
                if m is None:
                    continue
                emap_cpu = emap.detach().cpu()
                local_experts[int(m.group(1))] = {int(i) for i in torch.nonzero(emap_cpu >= 0).flatten().tolist()}

        buffer_names = {n for n, _ in model.named_buffers()}
        for name in shapes:
            if name in buffer_names:
                continue
            lm = _LAYER_RE.search(name)
            if lm is None:
                continue
            layer_id = int(lm.group(1))
            if layer_range is not None and not (layer_range[0] <= layer_id < layer_range[1]):
                self.plans[name] = SKIP_ACTION
                continue
            if layer_id in local_experts:
                em = _EXPERT_RE.search(name)
                if em is not None and int(em.group(1)) not in local_experts[layer_id]:
                    self.plans[name] = SKIP_ACTION


def select_box_source(
    model: torch.nn.Module,
    shapes: Mapping[str, Sequence[int]],
    vllm_config,
    prefer: Optional[str] = None,
    *,
    dtypes: Optional[Mapping[str, torch.dtype]] = None,
) -> BoxSource:
    """Select the best :class:`BoxSource` for this vLLM worker inside ``_weight_reload_context()``.

    Failures to set up a candidate source are non-fatal: falls through to the next candidate and
    ultimately to ``BoxSource()`` (read every tensor whole via ``model.load_weights``).
    """
    if prefer in (None, "", "auto"):
        norm_prefer: Optional[str] = None
    elif prefer in ("none", "full", "whole"):
        return BoxSource()
    elif prefer in ("plan_loads", "rank_local_bake", "ownership"):
        norm_prefer = prefer
    else:
        raise ValueError(
            f"Unknown box_source prefer={prefer!r}; expected 'auto', 'plan_loads', "
            "'rank_local_bake', 'ownership', or 'none'"
        )

    pc = vllm_config.parallel_config
    eplb = bool(getattr(pc, "enable_eplb", False))
    spec = getattr(vllm_config, "speculative_config", None) is not None
    layerwise = _is_layerwise_reload(model)
    pp_size = int(getattr(pc, "pipeline_parallel_size", 1) or 1)
    enable_ep = bool(getattr(pc, "enable_expert_parallel", False))
    plain = (
        getattr(vllm_config, "quant_config", None) is None
        and getattr(vllm_config, "lora_config", None) is None
        and not spec
    )
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    model_type = getattr(hf_config, "model_type", None)

    can_plan_loads = (
        (not eplb) and (not spec) and (not layerwise) and _has_vllm_plan_loads() and _is_direct_reload_active(model)
    )
    can_rank_local_bake = (not eplb) and (not layerwise) and plain and pp_size == 1
    can_ownership = (not eplb) and (not spec)

    candidates: list[type[BoxSource]] = []
    if norm_prefer == "plan_loads":
        if can_plan_loads:
            candidates.append(PlanLoadsSource)
    elif norm_prefer == "rank_local_bake":
        if can_rank_local_bake:
            candidates.append(RankLocalBakeSource)
    elif norm_prefer == "ownership":
        if can_ownership:
            candidates.append(OwnershipFilterBoxSource)
    else:
        if can_plan_loads:
            candidates.append(PlanLoadsSource)
        if can_rank_local_bake:
            candidates.append(RankLocalBakeSource)
        if can_ownership and (pp_size > 1 or enable_ep):
            candidates.append(OwnershipFilterBoxSource)

    for cls in candidates:
        try:
            if cls is PlanLoadsSource:
                source: BoxSource = cls(model, shapes, vllm_config=vllm_config, dtypes=dtypes)
            elif cls is OwnershipFilterBoxSource:
                source = cls(model, shapes, vllm_config=vllm_config)
            else:
                source = cls(model, shapes, model_type=model_type)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Box source %s unavailable, trying next: %s: %s", cls.name, type(exc).__name__, exc)
            continue
        scattered, skipped, whole = source.summary(len(shapes))
        logger.info(
            "Box source %s: %d scattered, %d skipped, %d whole of %d names",
            source.name,
            scattered,
            skipped,
            whole,
            len(shapes),
        )
        return source
    return BoxSource()
