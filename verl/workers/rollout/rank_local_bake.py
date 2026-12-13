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
"""Which box of each HF tensor an inference rank keeps, and which parameter view it lands in.

Instead of per-model rules, a single-pass dry run of ``model.load_weights`` feeds every checkpoint
name as a storage-less fake tensor that records ``narrow`` calls and catches the loader's final
``copy_``. A name whose loader copied exactly one strict sub-box into exactly one parameter view
gets a box (``plan.boxes``), a ``RolloutLayout.slices`` entry (``plan.slices``), and a
:class:`Scatter` (``plan.scatters``). Every other name (copied whole, several copies, more than 2
dims, any other op on the weight, loader error) is sent/read whole and goes through
``load_weights``.

Pure PyTorch with zero inference-engine dependencies, so ``sharded_p2p``, ``sharded_nixl``, vLLM,
SGLang, and any other backend whose model exposes ``load_weights`` can share it directly.
"""

from __future__ import annotations

import glob
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

Box = tuple[tuple[int, ...], tuple[int, ...]]
"""``(offset, shape)`` of a dense box in a tensor, in row-major order."""


@dataclass(frozen=True)
class Scatter:
    """Where a received box goes: ``param.data.as_strided(shape, stride, param.storage_offset() + offset)``."""

    param: str
    offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]


@dataclass
class RankLocalPlan:
    slices: dict[str, dict] = field(default_factory=dict)
    """``{hf_name: {"full_shape": [...], "box": [[start, len], ...]}}`` (``RolloutLayout.slices`` format)."""
    boxes: dict[str, Box] = field(default_factory=dict)
    """``{hf_name: (offset, shape)}`` in the full tensor, for every name with a single target."""
    scatters: dict[str, Scatter] = field(default_factory=dict)
    skip: set[str] = field(default_factory=set)
    """Names the loader consumed without writing anything (e.g. non-resident EP experts, tied ``lm_head``)."""
    errors: dict[str, str] = field(default_factory=dict)


class _Unsupported(RuntimeError):
    pass


class _BoxFake(torch.Tensor):
    """No storage; carries the box ``[(start, length), ...]`` of the full HF tensor it stands for."""

    @staticmethod
    def __new__(cls, box, device, sink, dtype=torch.bfloat16, tainted=False):
        t = torch.Tensor._make_wrapper_subclass(cls, [n for _, n in box], dtype=dtype, device=device)
        t._box, t._sink, t._tainted = list(box), sink, tainted
        return t

    def _narrow(self, dim, start, length):
        dim %= self.dim()
        s, n = self._box[dim]
        if start < 0 or start + length > n:
            raise _Unsupported(f"narrow({dim}, {start}, {length}) out of {n}")
        box = list(self._box)
        box[dim] = (s + start, length)
        return _BoxFake(box, self.device, self._sink, self.dtype, tainted=self._tainted)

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
            src._sink((src._box, args[0]))
            return args[0]
        if func in (torch.Tensor.narrow, torch.narrow) and isinstance(args[0], cls):
            return args[0]._narrow(*args[1:], **kwargs)
        # metadata (shape, dim, numel, ...) works on the wrapper; any op that needs data reaches dispatch
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        # Propagate shape/view/split/unsqueeze ops (e.g. FusedMoE weight_loader's unsqueeze(0) on
        # 36k per-expert tensors) as tainted fakes on meta storage so model.load_weights() finishes
        # in a single pass instead of aborting and restarting per unsupported tensor.
        kwargs = kwargs or {}
        if func is torch.ops.aten.copy_.default and len(args) >= 2:
            dst, src = args[0], args[1]
            if not isinstance(dst, cls) and isinstance(src, cls) and src._tainted:
                src._sink((None, "tainted copy_"))
                return dst
        ref: _BoxFake | None = None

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


def _dry_run(model: torch.nn.Module, entries: list, device) -> tuple[dict, int, Exception | None, bool]:
    """One ``model.load_weights`` call over ``entries`` (``[(name, full_shape), ...]``) as fakes.

    Returns the copies caught per name read, the index of the last entry read (``-1``: none), the
    exception the loader raised (``None`` if it finished), and whether a copy arrived for an entry
    other than the last one read (a loader that reads ahead: the index then need not be the culprit).
    """
    copies, at, ahead = {}, [-1], [False]

    def sink(i, caught):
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
    except Exception as e:
        return copies, at[0], e, ahead[0]
    return copies, at[0], None, ahead[0]


def bake(model: torch.nn.Module, manifest_or_path: str | Mapping[str, Sequence[int]]) -> RankLocalPlan:
    """Dry-run ``model.load_weights`` over ``manifest_or_path``.

    ``manifest_or_path`` may be either a ``{hf_name: full_shape}`` mapping (from a snapshot registry
    manifest, with no local checkpoint files needed) or a local checkpoint directory path (whose
    ``*.safetensors`` headers are read via :func:`read_manifest`).

    All names go through one ``load_weights`` call, since every call rebuilds the model's
    name -> parameter tables (``O(#modules)`` per call: one call per name took ~28 s on
    Qwen3-30B-A3B vs ~1.1 s in one pass). A name the loader raises on is dropped and the call
    resumes after it; when the failing name cannot be identified (the loader reads ahead), the
    remaining names of that call are retried one call each.

    Runs on the real parameters: a loader may still write before it reaches the weight (e.g. zeroing
    the vocab padding rows), which is harmless because the weights are installed right after.
    """
    manifest = read_manifest(manifest_or_path) if isinstance(manifest_or_path, str) else manifest_or_path
    device = next(model.parameters()).device
    owners = {p.untyped_storage().data_ptr(): (n, p) for n, p in model.named_parameters()}
    plan = RankLocalPlan()
    # Box planners cut at most 2-D tensors on one dim, so >2-D entries (e.g. packed 3-D MoE
    # experts) can never produce slices and must not trigger thousands of wasted loader dispatches.
    entries = [(name, list(shape)) for name, shape in manifest.items() if len(shape) <= 2]
    copies = {}
    while entries:
        got, at, err, ahead = _dry_run(model, entries, device)
        if err is None:
            copies.update(got)
            break
        if at < 0 or ahead:
            for entry in entries:
                got, _, err, _ = _dry_run(model, [entry], device)
                if err is None:
                    copies.update(got)
                else:
                    plan.errors[entry[0]] = f"{type(err).__name__}: {err}"
            break
        plan.errors[entries[at][0]] = f"{type(err).__name__}: {err}"
        got.pop(entries[at][0], None)
        copies.update(got)
        entries = entries[at + 1 :]

    for name, shape in manifest.items():
        shape_list = list(shape)
        caught = copies.get(name, [])
        tainted_reasons = [dest for box, dest in caught if box is None]
        if tainted_reasons:
            plan.errors.setdefault(name, str(tainted_reasons[0]))
            continue
        if not caught and name in copies and name not in plan.errors:
            plan.skip.add(name)
        if len(caught) != 1:  # >1: several destinations
            continue
        box, dest = caught[0]
        lens = tuple(n for _, n in box)
        owner = owners.get(dest.untyped_storage().data_ptr())
        # box planners cut at most 2-D tensors on one dim (e.g. not stacked 3-D experts)
        if owner is None or tuple(dest.shape) != lens or list(lens) == shape_list or len(shape_list) > 2:
            continue
        pname, p = owner
        plan.slices[name] = {"full_shape": shape_list, "box": [list(b) for b in box]}
        plan.boxes[name] = (tuple(s for s, _ in box), lens)
        plan.scatters[name] = Scatter(pname, dest.storage_offset() - p.storage_offset(), lens, tuple(dest.stride()))

    logger.info(
        "rank-local bake: %d of %d names sliced, %d skipped, %d unsupported%s",
        len(plan.boxes),
        len(manifest),
        len(plan.skip),
        len(plan.errors),
        f" (e.g. {next(iter(plan.errors.items()))})" if plan.errors else "",
    )
    return plan


def apply(model: torch.nn.Module, plan: RankLocalPlan, weights):
    """Copy every received box straight into its parameter view; return the rest for ``load_weights``.

    Dispatches on shape: a tensor with its box's local shape is rank-local, a full-shape one (a
    ``named_tensors`` sync, or a name without a box) goes to the loader.
    """
    params, rest = dict(model.named_parameters()), []
    for name, t in weights:
        sc = plan.scatters.get(name)
        if sc is None or tuple(t.shape) != sc.shape:
            rest.append((name, t))
            continue
        p = params[sc.param]
        p.data.as_strided(sc.shape, sc.stride, p.storage_offset() + sc.offset).copy_(t)
    return rest


def targets(model: torch.nn.Module, plan: RankLocalPlan) -> dict[str, torch.Tensor]:
    """``{hf_name: parameter view}`` for every name with a box, each of the box's shape."""
    params = dict(model.named_parameters())
    out = {}
    for name, sc in plan.scatters.items():
        p = params[sc.param]
        out[name] = p.data.as_strided(sc.shape, sc.stride, p.storage_offset() + sc.offset)
    return out
