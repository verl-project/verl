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
per-model rules, a dry run of ``model.load_weights`` feeds each checkpoint name as a storage-less
fake tensor that only records ``narrow`` calls, and catches the loader's final ``copy_``. A name
whose loader copied exactly one strict sub-box into exactly one parameter view gets a ``slices``
entry (advertised in ``RolloutLayout.slices``) and a :class:`Scatter` (where a received box lands).
Every other name (copied whole, several copies, more than 2 dims, any other op on the weight,
loader error) is sent full and goes through ``load_weights``.
"""

from __future__ import annotations

import glob
import logging
import os
from dataclasses import dataclass, field

import torch

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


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
    scatters: dict[str, Scatter] = field(default_factory=dict)
    _params_cache: tuple[int, dict[str, torch.nn.Parameter]] | None = field(
        default=None, init=False, repr=False, compare=False
    )


class _Unsupported(RuntimeError):
    pass


class _BoxFake(torch.Tensor):
    """No storage; carries the box ``[(start, length), ...]`` of the full HF tensor it stands for.

    A dummy size-1 axis inserted by ``unsqueeze`` is tracked as ``(None, 1)`` so loaders that
    temporarily prepend an expert axis (e.g. ``loaded_weight.unsqueeze(0).unbind()``) round-trip
    back to the original box without triggering data-dependent dispatch.
    """

    @staticmethod
    def __new__(cls, box, device, sink):
        t = torch.Tensor._make_wrapper_subclass(cls, [n for _, n in box], dtype=torch.bfloat16, device=device)
        t._box, t._sink = list(box), sink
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
        return _BoxFake(box, self.device, self._sink)

    def _unsqueeze(self, dim):
        nd = self.dim() + 1
        dim %= nd
        box = list(self._box)
        box.insert(dim, (None, 1))
        return _BoxFake(box, self.device, self._sink)

    def _unbind(self, dim=0):
        dim %= self.dim()
        s, n = self._box[dim]
        if s is None and n == 1:
            box = list(self._box)
            box.pop(dim)
            return (_BoxFake(box, self.device, self._sink),)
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
        return _BoxFake(box, self.device, self._sink)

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
        raise _Unsupported(f"{func} on the weight")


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


def _probe_entry(
    model: torch.nn.Module,
    name: str,
    shape: list[int],
    device: torch.device,
    owners: dict[int, tuple[str, torch.nn.Parameter]],
    plan: RankLocalPlan,
    errors: dict[str, str],
    *,
    allow_slice: bool = True,
) -> bool:
    copies = []
    try:
        with torch.no_grad():
            model.load_weights([(name, _BoxFake([(0, n) for n in shape], device, copies.append))])
    except Exception as e:  # any loader we cannot follow keeps the full tensor
        errors[name] = f"{type(e).__name__}: {e}"
        return False
    if len(copies) != 1:  # 0: skipped by the model (e.g. tied lm_head); >1: several destinations
        return False
    box, dest = copies[0]
    lens = tuple(n for _, n in box)
    owner = owners.get(dest.untyped_storage().data_ptr())
    if owner is None or tuple(dest.shape) != lens:
        return False
    pname, p = owner
    scatter = Scatter(pname, dest.storage_offset() - p.storage_offset(), lens, tuple(dest.stride()))
    if list(lens) == shape:
        # Full-tensor copy (e.g. routed MoE experts, norms, biases): bypass model.load_weights()
        # locally via direct scatter without advertising a TP sub-box in RolloutLayout.slices.
        plan.scatters[name] = scatter
        return True
    # the trainer's box planner cuts at most 2-D tensors (e.g. not stacked 3-D experts)
    if allow_slice and len(shape) <= 2:
        plan.slices[name] = {"full_shape": shape, "box": [list(b) for b in box]}
        plan.scatters[name] = scatter
        return True
    return False


def bake(model: torch.nn.Module, model_path: str) -> RankLocalPlan:
    """Dry-run ``model.load_weights`` once per checkpoint name; see the module docstring.

    Runs on the real parameters: a loader may still write before it reaches the weight (e.g. zeroing
    the vocab padding rows), which is harmless because the trainer sends every weight right after.
    """
    from verl.checkpoint_engine.sharded_p2p_layout import expand_fused_moe_entry

    device = next(model.parameters()).device
    owners = {p.untyped_storage().data_ptr(): (n, p) for n, p in model.named_parameters()}
    plan, errors = RankLocalPlan(), {}
    for name, shape in read_manifest(model_path).items():
        if _probe_entry(model, name, shape, device, owners, plan, errors, allow_slice=True):
            continue
        # Checkpoints with fused 3-D MoE weights (e.g. Qwen3.5) are expanded on the wire into
        # per-expert 2-D names; probe those expanded names for local direct-copy scatters too.
        if len(shape) == 3 and name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
            expanded = expand_fused_moe_entry(name, tuple(shape), torch.bfloat16)
            if len(expanded) > 1:
                errors.pop(name, None)
                for entry in expanded:
                    _probe_entry(model, entry.name, list(entry.shape), device, owners, plan, errors, allow_slice=False)
    logger.info(
        "rank-local bake: %d names sliced, %d scatters, %d unsupported%s",
        len(plan.slices),
        len(plan.scatters),
        len(errors),
        f" (e.g. {next(iter(errors.items()))})" if errors else "",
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
