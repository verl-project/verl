# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""Which part of each HF tensor this vLLM TP rank keeps, for ``rank_local_named_tensors``.

With it the ``sharded_p2p`` trainer sends a TP rank only its own box of a tensor. Instead of
per-model rules, a single-pass streaming dry run of ``model.load_weights`` feeds all checkpoint
names as storage-less fake tensors that record ``narrow`` / ``chunk`` / dummy-axis calls and
catch each loader's final ``copy_``.

- A name whose loader copies one strict sub-box (<= 2-D) into one parameter view gets both a
  ``slices`` entry (advertised in ``RolloutLayout.slices``) and a :class:`Scatter`.
- A name whose loader copies the whole tensor (e.g. routed MoE experts, norms, biases, or
  expanded per-expert 2-D names for 3-D fused MoE checkpoints) into one parameter view gets a
  local :class:`Scatter` so runtime ``apply()`` copies directly into the parameter view without
  going through ``model.load_weights``.
- Any other op on a fake tensor executes on ``meta`` tensors and propagates a tainted fake so the
  single-pass stream completes without aborting; tainted/multi-destination/failing names fall back
  to ``model.load_weights``.
"""

from __future__ import annotations

import glob
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

Box = tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class Scatter:
    """Where a received tensor goes: ``param.data.as_strided(shape, stride, param.storage_offset() + offset)``."""

    param: str
    offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]


@dataclass
class RankLocalPlan:
    slices: dict[str, dict] = field(default_factory=dict)
    boxes: dict[str, Box] = field(default_factory=dict)
    scatters: dict[str, Scatter] = field(default_factory=dict)
    skip: set[str] = field(default_factory=set)
    errors: dict[str, str] = field(default_factory=dict)
    _params_cache: tuple[int, dict[str, torch.nn.Parameter]] | None = field(
        default=None, init=False, repr=False, compare=False
    )


class _Unsupported(RuntimeError):
    pass


class _BoxFake(torch.Tensor):
    """No storage; carries the box ``[(start, length), ...]`` of the full HF tensor it stands for.

    A dummy size-1 axis inserted by ``unsqueeze`` is tracked as ``(None, 1)`` so loaders that
    temporarily prepend an expert axis (e.g. ``loaded_weight.unsqueeze(0).unbind()``) round-trip
    back to the original box without triggering data-dependent dispatch. Any other op executes on
    ``meta`` tensors and wraps the output as ``tainted=True`` so single-pass streaming continues.
    """

    @staticmethod
    def __new__(cls, box, device, sink, dtype=torch.bfloat16, tainted=False):
        t = torch.Tensor._make_wrapper_subclass(cls, [n for _, n in box], dtype=dtype, device=device)
        t._box, t._sink, t._tainted = list(box), sink, tainted
        return t

    def _narrow(self, dim, start, length):
        dim %= self.dim()
        s, n = self._box[dim]
        if s is None:
            raise _Unsupported("narrow on unsqueezed dim")
        if start < 0 or start + length > n:
            raise _Unsupported(f"narrow({dim}, {start}, {length}) out of {n}")
        box = list(self._box)
        box[dim] = (s + start, length)
        return _BoxFake(box, self.device, self._sink, self.dtype, tainted=self._tainted)

    def _unsqueeze(self, dim):
        nd = self.dim() + 1
        dim %= nd
        box = list(self._box)
        box.insert(dim, (None, 1))
        return _BoxFake(box, self.device, self._sink, self.dtype, tainted=self._tainted)

    def _unbind(self, dim=0):
        dim %= self.dim()
        s, n = self._box[dim]
        if s is None and n == 1:
            box = list(self._box)
            box.pop(dim)
            return (_BoxFake(box, self.device, self._sink, self.dtype, tainted=self._tainted),)
        raise _Unsupported(f"unbind on non-dummy dim {dim} size {n}")

    def _squeeze(self, dim=None):
        box = list(self._box)
        if dim is None:
            box = [b for b in box if not (b[0] is None and b[1] == 1)]
        else:
            dim %= self.dim()
            if box[dim][0] is None and box[dim][1] == 1:
                box.pop(dim)
            else:
                raise _Unsupported(f"squeeze on non-dummy dim {dim}")
        return _BoxFake(box, self.device, self._sink, self.dtype, tainted=self._tainted)

    def _chunk(self, chunks, dim=0):
        dim %= self.dim()
        s, n = self._box[dim]
        if s is None or chunks <= 0:
            raise _Unsupported("chunk on unsqueezed dim")
        step = (n + chunks - 1) // chunks
        out = []
        off = 0
        while off < n:
            ln = min(step, n - off)
            out.append(self._narrow(dim, off, ln))
            off += ln
        return tuple(out)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.Tensor.copy_:
            src = args[1] if len(args) > 1 else kwargs["src"]
            if isinstance(args[0], cls) or not isinstance(src, cls):
                raise _Unsupported("copy_ into a fake")
            if src._tainted:
                src._sink((None, "tainted copy_"))
                return args[0]
            if any(b[0] is None for b in src._box):
                raise _Unsupported("copy_ with unsqueezed dim")
            src._sink((src._box, args[0]))
            return args[0]
        if func in (torch.Tensor.narrow, torch.narrow) and isinstance(args[0], cls):
            return args[0]._narrow(*args[1:], **kwargs)
        if func in (torch.Tensor.unsqueeze, torch.unsqueeze) and isinstance(args[0], cls):
            return args[0]._unsqueeze(*args[1:], **kwargs)
        if func in (torch.Tensor.unbind, torch.unbind) and isinstance(args[0], cls):
            return args[0]._unbind(*args[1:], **kwargs)
        if func in (torch.Tensor.squeeze, torch.squeeze) and isinstance(args[0], cls):
            return args[0]._squeeze(*args[1:], **kwargs)
        if func in (torch.Tensor.chunk, torch.chunk) and isinstance(args[0], cls):
            return args[0]._chunk(*args[1:], **kwargs)
        # metadata (shape, dim, numel, ...) works on the wrapper; any op that needs data reaches dispatch
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.copy_.default and len(args) >= 2:
            dst, src = args[0], args[1]
            if not isinstance(dst, cls) and isinstance(src, cls) and src._tainted:
                src._sink((None, "tainted copy_"))
                return dst
        ref = None

        def _to_meta(obj):
            nonlocal ref
            if isinstance(obj, cls):
                if ref is None:
                    ref = obj
                return torch.empty(obj.shape, dtype=obj.dtype, device="meta")
            if isinstance(obj, torch.Tensor):
                raise _Unsupported(f"{func} mixing real tensor and fake")
            if isinstance(obj, tuple):
                return tuple(_to_meta(x) for x in obj)
            if isinstance(obj, list):
                return [_to_meta(x) for x in obj]
            return obj

        def _wrap_tainted(obj):
            assert ref is not None
            if isinstance(obj, torch.Tensor):
                return cls([(0, n) for n in obj.shape], ref.device, ref._sink, obj.dtype, tainted=True)
            if isinstance(obj, tuple):
                return tuple(_wrap_tainted(x) for x in obj)
            if isinstance(obj, list):
                return [_wrap_tainted(x) for x in obj]
            return obj

        try:
            meta_args = _to_meta(args)
            meta_kwargs = {k: _to_meta(v) for k, v in kwargs.items()}
            if ref is None:
                raise _Unsupported(f"{func} on the weight")
            with torch._C.DisableTorchFunctionSubclass():
                out = func(*meta_args, **meta_kwargs)
            wrapped = _wrap_tainted(out)
        except _Unsupported:
            raise
        except Exception as exc:
            raise _Unsupported(f"{func} on the weight ({exc})") from exc
        ref._sink((None, f"_Unsupported: {func} on the weight"))
        return wrapped


def read_manifest(model_path: str) -> dict[str, list[int]]:
    """HF name -> full shape, from the safetensors headers only (no tensor data is read)."""
    from safetensors import safe_open

    files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if not files:
        logger.warning("rank-local bake: no *.safetensors in %r, every tensor is sent full", model_path)
    manifest = {}
    for f in files:
        with safe_open(f, framework="pt") as st:
            for k in st.keys():
                manifest[k] = list(st.get_slice(k).get_shape())
    return manifest


def _dry_run(
    model: torch.nn.Module,
    entries: list[tuple[str, list[int]]],
    device: torch.device,
) -> tuple[dict[str, list], int, Exception | None, bool]:
    copies: dict[str, list] = {}
    at, ahead = [-1], [False]

    def sink(i: int, caught: list):
        def put(c):
            ahead[0] |= i != at[0]
            caught.append(c)

        return put

    def stream():
        for i, (name, shape) in enumerate(entries):
            at[0] = i
            yield name, _BoxFake([(0, n) for n in shape], device, sink(i, copies.setdefault(name, [])))

    try:
        with torch.no_grad():
            model.load_weights(stream())
    except Exception as e:  # noqa: BLE001
        return copies, at[0], e, ahead[0]
    return copies, at[0], None, ahead[0]


def _run_entries(
    model: torch.nn.Module,
    entries: list[tuple[str, list[int]]],
    device: torch.device,
    plan: RankLocalPlan,
) -> dict[str, list]:
    copies: dict[str, list] = {}
    remaining = list(entries)
    while remaining:
        got, at, err, ahead = _dry_run(model, remaining, device)
        if err is None:
            copies.update(got)
            break
        if at < 0 or ahead:
            # The loader buffered entries before consuming them, so attribute failures one by one.
            for entry in remaining:
                one_got, _, one_err, _ = _dry_run(model, [entry], device)
                if one_err is None:
                    copies.update(one_got)
                else:
                    plan.errors[entry[0]] = f"{type(one_err).__name__}: {one_err}"
            break
        plan.errors[remaining[at][0]] = f"{type(err).__name__}: {err}"
        got.pop(remaining[at][0], None)
        copies.update(got)
        remaining = remaining[at + 1 :]
    return copies


def _resolve_model_type(
    model: torch.nn.Module, manifest_or_path: str | Mapping[str, Sequence[int]], model_type: str | None
) -> str | None:
    if model_type is not None:
        return model_type
    cfg_model_type = getattr(getattr(model, "config", None), "model_type", None)
    if cfg_model_type is not None:
        return str(cfg_model_type)
    if isinstance(manifest_or_path, str):
        cfg_path = os.path.join(manifest_or_path, "config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, encoding="utf-8") as f:
                    mt = json.load(f).get("model_type")
                if mt is not None:
                    return str(mt)
            except Exception:  # noqa: BLE001
                pass
    return None


def bake(
    model: torch.nn.Module,
    manifest_or_path: str | Mapping[str, Sequence[int]],
    model_type: str | None = None,
) -> RankLocalPlan:
    """Single-pass dry-run of ``model.load_weights`` over checkpoint names; see the module docstring.

    Runs on the real parameters: a loader may still write before it reaches the weight (e.g. zeroing
    the vocab padding rows), which is harmless because the trainer sends every weight right after.
    """
    from verl.checkpoint_engine.sharded_p2p_layout import expand_fused_moe_entry

    resolved_model_type = _resolve_model_type(model, manifest_or_path, model_type)
    manifest = read_manifest(manifest_or_path) if isinstance(manifest_or_path, str) else manifest_or_path
    device = next(model.parameters()).device
    owners = {p.untyped_storage().data_ptr(): (n, p) for n, p in model.named_parameters()}
    plan = RankLocalPlan()

    # Build a single-pass list of <=2D checkpoint entries PLUS expanded 2D names for 3D fused MoE
    entries: list[tuple[str, list[int]]] = []
    allow_slice_map: dict[str, bool] = {}
    shapes_map: dict[str, list[int]] = {}
    for name, shape in manifest.items():
        shape_list = list(shape)
        if len(shape_list) == 3 and name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
            expanded = expand_fused_moe_entry(name, tuple(shape_list), torch.bfloat16, model_type=resolved_model_type)
            if len(expanded) > 1:
                for e in expanded:
                    es = list(e.shape)
                    entries.append((e.name, es))
                    allow_slice_map[e.name] = False
                    shapes_map[e.name] = es
                continue
        if len(shape_list) <= 2:
            entries.append((name, shape_list))
            allow_slice_map[name] = True
            shapes_map[name] = shape_list

    copies = _run_entries(model, entries, device, plan)

    for name, shape_list in shapes_map.items():
        caught = copies.get(name, [])
        tainted_reasons = [dest for box, dest in caught if box is None]
        if tainted_reasons:
            plan.errors.setdefault(name, str(tainted_reasons[0]))
            continue
        if not caught and name in copies and name not in plan.errors:
            plan.skip.add(name)
        if len(caught) != 1:
            continue
        box, dest = caught[0]
        lens = tuple(n for _, n in box)
        owner = owners.get(dest.untyped_storage().data_ptr())
        if owner is None or tuple(dest.shape) != lens:
            continue
        pname, p = owner
        scatter = Scatter(pname, dest.storage_offset() - p.storage_offset(), lens, tuple(dest.stride()))
        if list(lens) == shape_list:
            # Full-tensor copy (e.g. routed MoE experts, norms, biases): bypass model.load_weights()
            # locally via direct scatter without advertising a TP sub-box in RolloutLayout.slices.
            plan.scatters[name] = scatter
        elif allow_slice_map.get(name, False) and len(shape_list) <= 2:
            plan.slices[name] = {"full_shape": shape_list, "box": [list(b) for b in box]}
            plan.boxes[name] = (tuple(s for s, _ in box), lens)
            plan.scatters[name] = scatter

    logger.info(
        "rank-local bake: %d names sliced, %d scatters, %d skipped, %d unsupported%s",
        len(plan.slices),
        len(plan.scatters),
        len(plan.skip),
        len(plan.errors),
        f" (e.g. {next(iter(plan.errors.items()))})" if plan.errors else "",
    )
    return plan


def apply(model: torch.nn.Module, plan: RankLocalPlan, weights):
    """Copy every received box or full-tensor scatter straight into its parameter view; return the rest.

    Dispatches on shape: a tensor matching its baked scatter shape (either a rank-local TP box or a
    full-tensor single-destination weight such as a routed MoE expert) copies directly into the
    target parameter view; all other tensors fall back to ``model.load_weights``.
    """
    try:
        from vllm.model_executor.model_loader.reload.direct import mark_loaded
    except ImportError:
        mark_loaded = None

    cache = plan._params_cache
    if cache is None or cache[0] != id(model):
        cache = (id(model), dict(model.named_parameters()))
        plan._params_cache = cache
    params = cache[1]
    rest = []
    for name, t in weights:
        sc = plan.scatters.get(name)
        if sc is None or tuple(t.shape) != sc.shape:
            rest.append((name, t))
            continue
        p = params[sc.param]
        p.data.as_strided(sc.shape, sc.stride, p.storage_offset() + sc.offset).copy_(t)
        if mark_loaded is not None:
            mark_loaded(model, sc.param)
    return rest
