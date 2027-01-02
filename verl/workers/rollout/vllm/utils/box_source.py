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
from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class _TargetBinding:
    """Storage-relative recipe to rebind one ``ScatterTarget.dst`` when its owner tensor moves."""

    owner: str
    rel_bytes: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype


def _storage_key(t: torch.Tensor) -> int:
    storage = t.untyped_storage()
    cdata = getattr(storage, "_cdata", None)
    return int(cdata if cdata is not None else storage.data_ptr())


def _byte_span(t: torch.Tensor) -> Optional[tuple[int, int]]:
    """Return ``(start, end)`` byte span in ``t.untyped_storage()``, or ``None`` for negative strides."""
    stride = t.stride()
    if any(s < 0 for s in stride):
        return None
    itemsize = t.element_size()
    start = int(t.storage_offset()) * itemsize
    span = 0 if 0 in t.shape else 1 + sum((n - 1) * s for n, s in zip(t.shape, stride, strict=True))
    return start, start + span * itemsize


def _loadable_tensors(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return live model parameters and persistent buffers keyed by qualified name."""
    tensors: dict[str, torch.Tensor] = dict(model.named_parameters(remove_duplicate=False))
    for mod_name, mod in model.named_modules():
        non_persistent = getattr(mod, "_non_persistent_buffers_set", ())
        for buf_name, buf in mod._buffers.items():
            if buf is None or buf_name in non_persistent:
                continue
            qname = f"{mod_name}.{buf_name}" if mod_name else buf_name
            tensors[qname] = buf
    return tensors


def _resolve_binding(
    dst: torch.Tensor,
    tensors_by_storage: Mapping[int, Sequence[tuple[str, torch.Tensor, tuple[int, int]]]],
) -> Optional[_TargetBinding]:
    """Resolve the unique owning model tensor whose byte span contains ``dst``."""
    dst_span = _byte_span(dst)
    if dst_span is None:
        return None
    dst_start, dst_end = dst_span
    matched_name: Optional[str] = None
    matched_start = 0
    matched_id: Optional[int] = None
    for cand_name, cand_t, (cand_start, cand_end) in tensors_by_storage.get(_storage_key(dst), ()):
        if cand_start <= dst_start and dst_end <= cand_end:
            if matched_id is None:
                matched_id = id(cand_t)
                matched_name = cand_name
                matched_start = cand_start
            elif id(cand_t) != matched_id:
                return None  # Ambiguous overlapping owners sharing one storage.
    if matched_name is None:
        return None
    return _TargetBinding(
        owner=matched_name,
        rel_bytes=dst_start - matched_start,
        shape=tuple(int(d) for d in dst.shape),
        stride=tuple(int(s) for s in dst.stride()),
        dtype=dst.dtype,
    )


def _rebind_view(owner: torch.Tensor, b: _TargetBinding) -> Optional[torch.Tensor]:
    """Reconstruct a destination view on ``owner``'s current storage, checking alignment and bounds."""
    itemsize = b.dtype.itemsize
    base_bytes = int(owner.storage_offset()) * owner.element_size() + b.rel_bytes
    if base_bytes < 0 or base_bytes % itemsize != 0:
        return None
    new_offset = base_bytes // itemsize
    span = 0 if 0 in b.shape else 1 + sum((n - 1) * s for n, s in zip(b.shape, b.stride, strict=True))
    storage = owner.untyped_storage()
    if (new_offset + span) * itemsize > int(storage.nbytes()):
        return None
    return torch.empty(0, dtype=b.dtype, device=owner.device).set_(storage, new_offset, b.shape, b.stride)


def _has_moved_owner_overlap(moved_names: set[str], live_tensors: Mapping[str, torch.Tensor]) -> bool:
    """Return True if a moved owner now overlaps another distinct live model tensor on the same storage."""
    moved_storages = {_storage_key(live_tensors[name]) for name in moved_names}
    spans_by_storage: dict[int, list[tuple[int, int]]] = {}
    seen_ids: set[int] = set()
    for t in live_tensors.values():
        if id(t) in seen_ids:
            continue
        skey = _storage_key(t)
        if skey not in moved_storages:
            continue
        seen_ids.add(id(t))
        span = _byte_span(t)
        if span is None:
            return True
        spans_by_storage.setdefault(skey, []).append(span)
    for spans in spans_by_storage.values():
        if len(spans) <= 1:
            continue
        spans.sort()
        for (_, prev_end), (start, _) in zip(spans, spans[1:], strict=False):
            if start < prev_end:
                return True
    return False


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
        plan = reload.plan_loads(model, metas)
        # Do not retain `plan`: real vLLM LoadPlan.dests holds Step-1 destination views (and has no
        # mark_loaded method) so dropping `plan` avoids pinning old parameter storages on relocation.
        self._plan_mark_loaded = getattr(plan, "mark_loaded", None)
        buffer_names = {n for n, _ in model.named_buffers()}
        loadable = _loadable_tensors(model)
        tensors_by_storage: dict[int, list[tuple[str, torch.Tensor, tuple[int, int]]]] = {}
        for tname, tensor in loadable.items():
            span = _byte_span(tensor)
            if span is not None:
                tensors_by_storage.setdefault(_storage_key(tensor), []).append((tname, tensor, span))
        self._written_params: dict[str, tuple[str, ...]] = {}
        self._param_sigs: dict[str, tuple] = {}
        self._scatter_bindings: dict[str, tuple[_TargetBinding, ...]] = {}
        self._names_by_param: dict[str, set[str]] = {}
        self._all_bound: bool = True
        plan_entries = getattr(plan, "entries", None)

        for name in shapes:
            model_name = self._model_name_by_source[name]
            vllm_boxes = plan.get_boxes(model_name)
            if vllm_boxes is None:
                # Never skip a model buffer that `model.load_weights` doesn't handle directly.
                self.plans[name] = WHOLE_ACTION if (name in buffer_names or model_name in buffer_names) else SKIP_ACTION
                continue

            dests = plan.get_dest(model_name)
            if not dests:
                self.plans[name] = WHOLE_ACTION
                continue

            scatter_targets: list[ScatterTarget] = []
            bindings: list[Optional[_TargetBinding]] = []
            all_viewable = True
            for vllm_box, dst in dests:
                offset, box_shape = _half_open_to_box(vllm_box)
                viewed = _view_as_box(dst, box_shape)
                if viewed is None:
                    all_viewable = False
                    break
                scatter_targets.append(ScatterTarget(box=(offset, box_shape), dst=viewed))
                bindings.append(_resolve_binding(viewed, tensors_by_storage))

            if all_viewable and scatter_targets:
                self.plans[name] = Scatter(targets=tuple(scatter_targets))
                if all(b is not None for b in bindings):
                    resolved = tuple(b for b in bindings if b is not None)
                    self._scatter_bindings[name] = resolved
                    for b in resolved:
                        self._names_by_param.setdefault(b.owner, set()).add(name)
                        if b.owner not in self._param_sigs:
                            self._param_sigs[b.owner] = _tensor_signature(loadable[b.owner])
                else:
                    self._all_bound = False

                written: list[str] = []
                entry = plan_entries.get(model_name) if isinstance(plan_entries, Mapping) else None
                entry_writes = getattr(entry, "writes", None)
                if entry_writes:
                    for w in entry_writes:
                        pn = _write_param_name(w)
                        if pn is not None:
                            written.append(pn)
                if not written:
                    written.extend(b.owner for b in bindings if b is not None)
                if written:
                    self._written_params[name] = tuple(dict.fromkeys(written))
            else:
                self.plans[name] = WHOLE_ACTION

    def _inspect_params(self) -> Optional[tuple[dict[str, torch.Tensor], list[tuple[str, torch.Tensor, tuple]]]]:
        """Return ``(live_tensors, moved)`` when direct reload is active and layouts match, else ``None``."""
        if not _is_direct_reload_active(self.model) or not self._all_bound:
            return None
        if not self._param_sigs:
            return {}, []
        live_tensors = _loadable_tensors(self.model)
        moved: list[tuple[str, torch.Tensor, tuple]] = []
        for pname, sig in self._param_sigs.items():
            tensor = live_tensors.get(pname)
            if tensor is None:
                return None
            cur_sig = _tensor_signature(tensor)
            if cur_sig == sig:
                continue
            if cur_sig[2:] != sig[2:]:
                return None
            moved.append((pname, tensor, cur_sig))
        return live_tensors, moved

    def is_valid(self) -> bool:
        """Verify direct reload is still active and cached scatter views still match live storages."""
        res = self._inspect_params()
        return res is not None and not res[1]

    def refresh(self) -> bool:
        """Validate cached scatter views, rebinding them atomically if only storage location moved.

        When post-load processing reallocates or relocates a tensor's storage while
        ``begin_direct_reload`` restores the same checkpoint layout ``(shape, stride, dtype, device)``
        (e.g. ``vllm-ascend`` rectangular MoE ``FRACTAL_NZ`` weights or fused-buffer ``set_``),
        rebind affected ``ScatterTarget.dst`` views in place and increment :attr:`targets_version`
        instead of re-running ``reload.plan_loads`` and ``compile_read_batches``.
        """
        res = self._inspect_params()
        if res is None:
            return False
        live_tensors, moved = res
        if not moved:
            return True

        moved_names = {pname for pname, _, _ in moved}
        if _has_moved_owner_overlap(moved_names, live_tensors):
            return False
        affected_keys: set[str] = set()
        for pname in moved_names:
            affected_keys.update(self._names_by_param.get(pname, ()))

        rebound_plans: dict[str, Scatter] = {}
        for key in affected_keys:
            action = self.plans[key]
            bindings = self._scatter_bindings[key]
            new_targets: list[ScatterTarget] = []
            for target, binding in zip(action.targets, bindings, strict=True):
                if binding.owner not in moved_names:
                    new_targets.append(target)
                    continue
                new_dst = _rebind_view(live_tensors[binding.owner], binding)
                if new_dst is None:
                    return False
                new_targets.append(ScatterTarget(box=target.box, dst=new_dst))
            rebound_plans[key] = Scatter(targets=tuple(new_targets))

        self.plans.update(rebound_plans)
        for pname, _, cur_sig in moved:
            self._param_sigs[pname] = cur_sig
        self.targets_version += 1
        return True

    def mark_loaded(self, names: Sequence[str]) -> None:
        """Report direct-scattered parameters to vLLM's reload tracker when available."""
        if not names:
            return
        if callable(self._plan_mark_loaded):
            self._plan_mark_loaded([self._model_name_by_source.get(n, n) for n in names])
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
