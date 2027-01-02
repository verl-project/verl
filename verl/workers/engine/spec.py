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
"""The shard-export contract between training engines and the sharded delta engine.

``BaseEngine.get_per_tensor_param_shard`` yields ``(name, local_shard, ShardSpec)``
per local parameter, in an order identical on every rank. The spec describes the
parameter's distribution declaratively with torch's own vocabulary -- a
:class:`~torch.distributed.device_mesh.DeviceMesh` plus
:class:`~torch.distributed.tensor.placement_types.Placement` per mesh dim -- and
the engine derives everything else (this rank's flat offset, the gather group,
whether this rank contributes) via ``compute_local_shape_and_global_offset``.
DTensor-based trainers (FSDP, veomni, ...) pass ``param.device_mesh`` /
``param.placements`` verbatim; ``mesh=None`` means the local tensor already is
the whole parameter (replicated / unsharded).

``BaseEngine.get_per_tensor_param_delta_shard`` is the delta engine's single
export entry and yields FINAL HF-coordinate payloads: the weight->HF naming,
the to-HF conversion, the diff and its snapshot are all the backend's business
(a backend may already hold a previous-step checkpoint, e.g. Decoupled PPO, and
diff against that); the delta engine only gathers, buckets and ships. This
module stays purely declarative -- the converter-agnostic execution helpers
live in :mod:`verl.workers.engine.utils` (``hf_delta_export`` /
``prime_delta_snapshots``), and backend-specific converters ride the specs.

``to_hf_chunk`` + ``hf_slots`` describe trainers whose logical parameter differs
from the HF tensor(s) (e.g. veomni's fused expert stacks): a dim-0-separable
converter plus its static output enumeration. Both are None for identity params
(local coordinates translate straight into HF coordinates).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup
    from torch.distributed.device_mesh import DeviceMesh

__all__ = [
    "BlockPlacement",
    "IndexedPlacement",
    "ShardSpec",
    "derive_dtensor_placement",
    "index_runs_1d",
    "runs_to_block_placement",
    "translate_flat_indices",
]


@dataclass
class ShardSpec:
    """Declarative placement descriptor for one exported local parameter shard."""

    # Logical (full) tensor shape; the distribution facts below refer to it.
    full_shape: tuple
    # Distribution: torch DeviceMesh + per-mesh-dim Placement. None = unsharded.
    mesh: Optional[DeviceMesh] = None
    placements: Optional[tuple] = None
    # Explicit placement override for trainers whose sharding is not fully captured
    # by DTensor placements (e.g. veomni's manual expert-dim split or Megatron's
    # HF-coordinate indexed runs): ``place`` is an int flat offset, a
    # BlockPlacement, or an IndexedPlacement in the HF full tensor, and
    # ``gather_group`` is the ProcessGroup covering every rank that holds a block
    # (pass a real group object -- the engine treats ``None`` as "unsharded").
    # ``contributes=False`` marks a rank whose block is a replica owned by a
    # peer (e.g. HSDP replicate dims): it keeps lockstep with an empty delta.
    place: Optional[int | BlockPlacement | IndexedPlacement] = None
    gather_group: Optional[ProcessGroup] = None
    contributes: bool = True
    # When True, the local shard already carries its exact wire dtype (e.g.
    # quantized weights/scales or FP32 buffers like DeepSeek-V4.1 attn_sink /
    # gate.bias / hc_*) and must not be cast to ``rollout_dtype``.
    preserve_dtype: bool = False
    # Optional dim-0-separable converter: ``to_hf_chunk(dim0_start, segment)`` converts a
    # contiguous dim-0 segment ``full[dim0_start : dim0_start + segment.shape[0]]`` of the
    # logical tensor to ``[(hf_name, hf_tensor)]``. Consumed by the SENDER-side NaN row
    # probe (see the veomni backend's ``convert_row_to_hf``): each rank converts only its
    # own touched dim-0 rows, so no rank ever materializes the whole logical tensor (e.g.
    # a fused expert stack: each segment is a run of whole experts and the converter only
    # needs the segment plus its starting expert id).
    to_hf_chunk: Optional[Callable[[int, torch.Tensor], list[tuple[str, torch.Tensor]]]] = None
    # Optional full slot enumeration for dim-0-separable converters: one
    # ``(hf_name, hf_shape)`` per converter output, in dim-0 order and matching
    # ``to_hf_chunk``'s per-segment output order. When present (together with
    # ``to_hf_chunk``) the engine can convert on the SENDER side: every rank
    # converts only its own touched dim-0 rows and ships final HF-coordinate
    # entries keyed by slot index -- rank 0 does no conversion at all.
    # Without ``to_hf_chunk`` the split is the identity: slot ``e`` is ``full[e]``, handled by index math.
    hf_slots: Optional[list[tuple[str, tuple]]] = None
    # When True, advancing the shard iterator to yield this entry executes a
    # distributed collective across participating trainer ranks (e.g. Megatron ETP
    # RowParallel coalescing).
    collective_before: bool = False
    # When True (sharded_p2p multi-replica publishing), every HSDP/DP replica contributes
    # its local shard so rollout workers can read with replica affinity (O(dp_shard) peers
    # and linear egress bandwidth scaling with dp_replicate).
    publish_all_replicas: bool = False

    @classmethod
    def from_param(cls, param: torch.Tensor, *, publish_all_replicas: bool = False) -> ShardSpec:
        if isinstance(param, DTensor):
            return cls(
                full_shape=tuple(param.shape),
                mesh=param.device_mesh,
                placements=tuple(param.placements),
                publish_all_replicas=publish_all_replicas,
            )
        return cls(full_shape=tuple(param.shape), publish_all_replicas=publish_all_replicas)


def _prod(xs: tuple | list) -> int:
    n = 1
    for x in xs:
        n *= int(x)
    return n


def _row_major_strides(shape: tuple | list) -> tuple:
    strides, acc = [], 1
    for d in reversed([int(x) for x in shape]):
        strides.append(acc)
        acc *= d
    return tuple(reversed(strides))


@dataclass(frozen=True)
class BlockPlacement:
    """This rank's local shard is one hyper-rectangular block of the full tensor:
    ``full[o0:o0+l0, o1:o1+l1, ...]`` with ``local_shape=(l0, l1, ...)`` and
    ``global_offset=(o0, o1, ...)``. Produced by :func:`derive_dtensor_placement` for every
    sharded geometry, including the dim-0 cut (FSDP2 ``Shard(0)``): that block is
    flat-contiguous, and :func:`translate_flat_indices` detects it via
    ``is_flat_contiguous`` and keeps the single-add fast path."""

    local_shape: tuple
    global_offset: tuple
    full_shape: tuple

    @property
    def local_strides(self) -> tuple:
        return _row_major_strides(self.local_shape)

    @property
    def full_strides(self) -> tuple:
        return _row_major_strides(self.full_shape)

    @property
    def is_flat_contiguous(self) -> bool:
        """True when the block is one contiguous flat range (only dim 0 is cut).

        Then every trailing dim is whole, so the trailing offsets are all zero
        and the block occupies flat positions ``[flat_offset, flat_offset+numel)``.
        """
        return all(int(lo) == int(fu) for lo, fu in zip(self.local_shape[1:], self.full_shape[1:], strict=False))

    @property
    def flat_offset(self) -> int:
        """Flat start of the block; only meaningful when ``is_flat_contiguous``."""
        return int(self.global_offset[0]) * _prod(self.full_shape[1:]) if self.full_shape else 0


@dataclass(frozen=True)
class IndexedPlacement:
    """This rank's local shard occupies explicit flat HF runs in ``full_shape``.

    ``runs`` is a tuple of contiguous ``(hf_elem, val_elem, n)`` intervals mapping ``n`` elements
    starting at ``val_elem`` in the flat local shard to ``hf_elem`` in the flattened full tensor.
    ``indices`` optionally carries the raw flat HF index tensor (present on step-1 /
    ``with_indices=True`` exports and ``None`` on steady-state replays).
    """

    full_shape: tuple[int, ...]
    runs: Optional[tuple[tuple[int, int, int], ...]] = None
    indices: Optional[torch.Tensor] = None


def index_runs_1d(indices: Optional[torch.Tensor]) -> tuple[tuple[int, int, int], ...]:
    """Compress a 1D flat HF index tensor into contiguous ``(hf_elem, val_elem, n)`` runs."""
    if indices is None or indices.numel() == 0:
        return ()
    idx = indices.reshape(-1)
    n = idx.numel()
    if n == 1:
        return ((int(idx[0].item()), 0, 1),)
    breaks = (idx[1:] != idx[:-1] + 1).nonzero(as_tuple=False).view(-1).cpu().tolist()
    starts = [0, *(b + 1 for b in breaks)]
    ends = [*(b + 1 for b in breaks), n]
    firsts = idx[starts].cpu().tolist()
    return tuple((int(h), int(s), int(e - s)) for h, s, e in zip(firsts, starts, ends, strict=True))


def runs_to_block_placement(
    runs: list[tuple[int, int, int]] | tuple[tuple[int, int, int], ...],
    full_shape: tuple[int, ...],
) -> Optional[BlockPlacement]:
    """Promote contiguous HF ``(hf_elem, val_elem, n)`` runs to a :class:`BlockPlacement` when rectangular."""
    if not runs:
        return None
    shape = tuple(int(d) for d in full_shape)
    if len(runs) == 1:
        hf0, val0, n = runs[0]
        if val0 != 0 or n <= 0:
            return None
        if len(shape) == 0:
            return BlockPlacement((), (), ()) if hf0 == 0 and n == 1 else None
        if len(shape) == 1:
            return BlockPlacement((n,), (hf0,), shape)
        trailing = _prod(shape[1:])
        if trailing > 0 and hf0 % trailing == 0 and n % trailing == 0:
            return BlockPlacement(
                (n // trailing, *shape[1:]),
                (hf0 // trailing, *([0] * (len(shape) - 1))),
                shape,
            )
        if len(shape) == 2:
            _m, cols = shape
            if cols > 0 and hf0 // cols == (hf0 + n - 1) // cols:
                return BlockPlacement((1, n), (hf0 // cols, hf0 % cols), shape)
        return None

    if len(shape) == 2:
        _m, cols = shape
        if cols <= 0:
            return None
        hf0, val0, w = runs[0]
        if val0 != 0 or w <= 0:
            return None
        r0, c0 = divmod(hf0, cols)
        if c0 + w > cols:
            return None
        for k, (hf, val, n) in enumerate(runs):
            if n != w or val != k * w or hf != (r0 + k) * cols + c0:
                return None
        return BlockPlacement((len(runs), w), (r0, c0), shape)

    return None


def _shard_dim(p) -> Optional[int]:
    """Which tensor dim this placement cuts, or None. ``is_shard()`` misses ``_StridedShard`` on torch 2.13."""
    if p.is_shard():
        return int(p.dim)
    return int(p.dim) if type(p).__name__ == "_StridedShard" else None


def _assert_even_strided(spec: ShardSpec, placements: tuple) -> None:
    """Strided offsets assume equal shards, and switch every tensor dim to that rule -- so check them all."""
    if not any(type(p).__name__ == "_StridedShard" for p in placements):
        return
    cuts: dict[int, int] = {}
    for mesh_dim, p in enumerate(placements):
        tdim = _shard_dim(p)
        if tdim is not None:
            cuts[tdim] = cuts.get(tdim, 1) * spec.mesh.size(mesh_dim)
    for tdim, total in cuts.items():
        if spec.full_shape[tdim] % total:
            raise NotImplementedError(
                f"sharded delta does not support uneven strided sharding: tensor dim {tdim} "
                f"has size {spec.full_shape[tdim]}, which {total} shards do not divide evenly "
                f"(placements={placements})"
            )


def translate_flat_indices(lidx: torch.Tensor, place: int | BlockPlacement | IndexedPlacement) -> torch.Tensor:
    """Map shard-local flat positions to full-tensor flat positions.

    ``place`` is what the caller's dispatch produced (``spec.place`` or
    :func:`derive_dtensor_placement`): an ``int`` for the
    identity cases (unsharded / replicated / explicit exporter overrides, translate
    = add), a :class:`BlockPlacement`, or an :class:`IndexedPlacement`. A
    flat-contiguous block (only dim 0 cut, e.g. FSDP2 ``Shard(0)``) keeps the
    single-add fast path; any other block does a mixed-radix decompose by the
    local shape, adds the per-dim offset, and recomposes with the full-tensor
    strides -- a few divmods on the nnz tensor, no collectives.
    """
    if isinstance(place, int):
        return lidx + place if place else lidx
    if isinstance(place, IndexedPlacement):
        if place.indices is not None:
            return place.indices.to(device=lidx.device)[lidx]
        if not place.runs or lidx.numel() == 0:
            return lidx
        val_starts = torch.tensor([v for _h, v, _n in place.runs], dtype=torch.int64, device=lidx.device)
        hf_deltas = torch.tensor([h - v for h, v, _n in place.runs], dtype=torch.int64, device=lidx.device)
        bucket = torch.bucketize(lidx.to(torch.int64), val_starts, right=True) - 1
        return lidx.to(torch.int64) + hf_deltas[bucket]
    if place.is_flat_contiguous:
        off = place.flat_offset
        return lidx + off if off else lidx
    out = torch.zeros_like(lidx)
    rem = lidx
    for lstride, off, fstride in zip(place.local_strides, place.global_offset, place.full_strides, strict=False):
        coord = torch.div(rem, lstride, rounding_mode="floor")
        rem = rem - coord * lstride
        out = out + (coord + int(off)) * fstride
    return out


def derive_dtensor_placement(spec: ShardSpec) -> tuple[int | BlockPlacement, bool, Optional[ProcessGroup]]:
    """Derive ``(place, contributes, gather_group)`` for THIS rank from a spec
    whose distribution is fully declared by ``mesh`` + ``placements`` (or is
    unsharded). Specs carrying an explicit exporter override (``spec.place``)
    never reach this function -- the caller dispatches on ``spec.place`` and
    reads the exporter's own ``(place, contributes, gather_group)`` triple
    verbatim, because a hybrid geometry (e.g. veomni's manual ep split) is not
    derivable from the DTensor facts alone.

    ``place`` feeds :func:`translate_flat_indices`:

    * unsharded (``mesh is None``) or fully replicated: ``0``; no group (the local
      tensor is already the full parameter).
    * any sharded geometry: a :class:`BlockPlacement` computed from
      ``compute_local_shape_and_global_offset`` (pure math, no collective). For a
      single Shard dim, only ranks at coordinate 0 of every Replicate dim
      contribute and the gather group is the Shard dim's subgroup; the FSDP2
      default ``Shard(0)`` yields a flat-contiguous block, which keeps the add
      fast path in :func:`translate_flat_indices`. With several Shard dims (e.g.
      automodel's EP x FSDP ``(Shard(0), Shard(1))`` expert mesh) every rank holds
      a distinct block and the gather group spans every Shard dim at once; a
      Replicate dim beside them is held fixed rather than spanned.

    ``_StridedShard`` is a block too: it permutes which block a rank gets, and
    ``compute_local_shape_and_global_offset`` returns the permuted offset.
    """
    import torch.distributed as dist

    assert spec.place is None, "explicit-place specs are dispatched by the caller, not derived"

    if spec.mesh is None:
        return (
            0,
            (True if spec.publish_all_replicas else (dist.get_rank() == 0 if dist.is_initialized() else True)),
            None,
        )

    placements = spec.placements
    shard_dims = [d for d, p in enumerate(placements) if _shard_dim(p) is not None]
    _assert_even_strided(spec, placements)

    coord = spec.mesh.get_coordinate()
    contributes = True
    if coord is not None and not spec.publish_all_replicas:
        for d, p in enumerate(placements):
            if p.is_replicate() and coord[d] != 0:
                contributes = False
                break

    if not shard_dims:
        # replicated across every mesh dim: full tensor on each rank, no gather
        return 0, contributes, None

    local_shape, global_offset = compute_local_shape_and_global_offset(spec.full_shape, spec.mesh, list(placements))
    place = BlockPlacement(tuple(local_shape), tuple(global_offset), tuple(spec.full_shape))

    if len(shard_dims) == 1:
        return place, contributes, spec.mesh.get_group(mesh_dim=shard_dims[0])
    return place, contributes, _shard_dims_group(spec.mesh, shard_dims)


_GATHER_GROUPS: dict[tuple, ProcessGroup] = {}


def _shard_dims_group(mesh: DeviceMesh, shard_dims: list[int]) -> ProcessGroup:
    """The ranks reached by varying the Shard mesh dims, with this rank's coordinate fixed on the others."""
    import itertools

    import torch.distributed as dist

    coord = mesh.get_coordinate()
    assert coord is not None, "cannot derive a gather group for a rank outside the mesh it exports from"
    other = [d for d in range(mesh.ndim) if d not in shard_dims]
    mine = None
    for combo in itertools.product(*[range(mesh.size(d)) for d in other]):
        index: list = [slice(None)] * mesh.ndim
        for d, c in zip(other, combo, strict=True):
            index[d] = c
        ranks = tuple(sorted(int(r) for r in mesh.mesh[tuple(index)].flatten().tolist()))
        got = _GATHER_GROUPS.get(ranks)
        if got is None:
            got = dist.new_group(list(ranks))
            _GATHER_GROUPS[ranks] = got
        if all(coord[d] == c for d, c in zip(other, combo, strict=True)):
            mine = got
    assert mine is not None, f"no gather group covers coordinate {coord} of mesh {tuple(mesh.mesh.shape)}"
    return mine
