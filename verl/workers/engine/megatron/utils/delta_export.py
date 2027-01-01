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
"""Megatron-side delta export machinery, built on Megatron-Bridge param mappings.

The delta engine consumes final HF-coordinate entries; everything mcore-specific
lives here: enumerating parameters through :meth:`AutoBridge.get_conversion_tasks`,
routing each parameter's entries to its wire merge group, and probing the
bridge's own ``megatron_to_hf`` converters with NaN sentinels to translate a
shard-local delta into HF coordinates.

The probe never runs a collective, yet executes the mapping's REAL parallel
code paths: a "group" carries two separable meanings -- its SIZE/RANK (which
value math like Mamba's ``local_dim = global // tp_size`` consumes) and its
COMMUNICATION. The probe copies keep the first faithful and replace only the
second: groups become :class:`_ProbeGroup` (real size/rank, any actual use for
communication raises), and the bridge's comm helpers are stubbed with local
synthesis -- ``gather_from_tp_ranks`` returns this rank's shard at its true
rank index with NaN placeholders for every other rank (their contributions are
exported by those ranks' own probes). Feeding ``megatron_to_hf`` the LOCAL
shard as a NaN buffer with the rank's own delta scattered in yields HF tensors
whose non-NaN survivors are exactly this rank's contributions in final HF
coordinates.

Scope (asserted in the exporter): TP + EP + PP/VPP, no LoRA. Under PP the
bridge's conversion tasks already enumerate the GLOBAL parameter directory
(identical order on every rank, tied embeddings deduped, placeholders for
other stages); non-owner ranks ship zero-count lockstep rows and every
param merges over the WORLD group, so the wire master needs no relay.

Safety boundary: communication must stay confined to the four stubbed helpers
(``gather_from_tp_ranks`` / ``gather_from_ep_ranks[_scale]`` / the PP
broadcasts, whose ``pp_size == 1`` fast path the probe keeps) -- anything else
touching a probe group raises instead of skewing silently. The remaining
assumption is that transforms REARRANGE elements rather than arithmetically
BLEND chunks (blending would eat the NaN sentinels); the TP>1 differential
test (real ``megatron_to_hf`` vs probe assembly, bitwise) is the regression
oracle for both assumptions on every Megatron-Bridge upgrade.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Optional

import torch

from verl.workers.engine.spec import (
    BlockPlacement,
    IndexedPlacement,
    ShardSpec,
    derive_dtensor_placement,
    runs_to_block_placement,
)

logger = logging.getLogger(__name__)

_EXPERT_ID_PATTERNS = (
    r"local_experts\.(\d+)",
    r"(?:weight|bias)(\d+)",
    r"experts\.(\d+)",
)


def _extract_expert_id(param_name: str) -> int:
    """Extract the global expert index from a Megatron global parameter name.

    Mirrors ``megatron.bridge.utils.common_utils.extract_expert_number_from_param``
    with a regex fallback so CPU unit tests do not require Megatron-Bridge.
    """
    try:
        from megatron.bridge.utils.common_utils import extract_expert_number_from_param

        return int(extract_expert_number_from_param(param_name))
    except ImportError:
        for pattern in _EXPERT_ID_PATTERNS:
            match = re.search(pattern, param_name)
            if match:
                return int(match.group(1))
        raise ValueError(f"No expert number found in parameter name: {param_name}") from None


def _get_num_moe_experts(megatron_model, module) -> int:
    """Resolve ``num_moe_experts`` from the task module or unwrapped model config."""
    candidates = [module]
    if isinstance(megatron_model, list | tuple):
        candidates.extend(megatron_model)
    elif megatron_model is not None:
        candidates.append(megatron_model)
    for obj in candidates:
        cur = obj
        while cur is not None:
            cfg = getattr(cur, "config", None)
            num_experts = getattr(cfg, "num_moe_experts", None)
            if num_experts is not None:
                num_experts = int(num_experts)
                if num_experts <= 0:
                    raise ValueError(f"Expected positive num_moe_experts, got {num_experts}")
                return num_experts
            cur = getattr(cur, "module", None)
    raise ValueError("Could not determine num_moe_experts for grouped-export MoE parameter")


# Sentinel cache entry recording that every shard header has already been walked.
_SCANNED_SHARDS = "\0scanned-shards"


def _get_hf_expected_shape(
    bridge,
    key: str,
    cache: dict[str, Optional[tuple[int, ...]]],
) -> Optional[tuple[int, ...]]:
    """Read an HF tensor's expected shape without loading tensor bytes when possible.

    For ``is_grouped_export=True`` mappings this is the only external ground truth the
    probe has: it both mirrors ``MegatronModelBridge._accumulate_grouped_export``'s
    adaptive transpose check and lets ``mcore_hf_delta_entry`` verify that the stacked
    slot shape it reports actually matches the checkpoint.
    """
    if key in cache:
        return cache[key]
    shape: Optional[tuple[int, ...]] = None
    hf_pretrained = getattr(bridge, "hf_pretrained", None)
    hf_state = getattr(hf_pretrained, "state", None) if hf_pretrained is not None else None
    if hf_state is not None:
        source = getattr(hf_state, "source", None)
        if source is not None and hasattr(source, "path") and hasattr(source, "key_to_filename_map"):
            try:
                from safetensors import safe_open

                file_path = None
                filename = (source.key_to_filename_map or {}).get(key)
                if filename:
                    candidate = source.path / filename
                    if candidate.exists():
                        file_path = candidate
                if file_path is not None:
                    with safe_open(file_path, framework="pt", device="cpu") as f:
                        if key in f.keys():
                            shape = tuple(int(d) for d in f.get_slice(key).get_shape())
                elif _SCANNED_SHARDS not in cache:
                    # No index to resolve this key, so walk the shards once and cache
                    # every header shape rather than re-globbing for each key.
                    cache[_SCANNED_SHARDS] = None
                    for candidate in sorted(source.path.glob("*.safetensors")):
                        with safe_open(candidate, framework="pt", device="cpu") as f:
                            for k in f.keys():
                                cache.setdefault(k, tuple(int(d) for d in f.get_slice(k).get_shape()))
                    shape = cache.get(key)
            except Exception as e:  # pragma: no cover - defensive fallback to state dict
                logger.debug("safetensors header shape lookup failed for %s: %s", key, e)
        if shape is None:
            try:
                if key in hf_state:
                    shape = tuple(int(d) for d in hf_state[key].shape)
            except Exception as e:  # pragma: no cover - defensive
                logger.debug("hf_state shape lookup failed for %s: %s", key, e)
    cache[key] = shape
    return shape


def _slot_idx_dtype(slots: list[tuple[str, tuple[int, ...]]]) -> torch.dtype:
    """Choose the flat-index dtype for a directory row from its global slot table.

    Every rank shares the identical ``rec.slots`` table after ``_exchange_slot_tables``,
    so all ranks agree on ``idx_dtype`` even for zero-count or PP placeholder rows.
    Keeps ``int32`` whenever every slot fits in signed 32-bit offsets and promotes to
    ``int64`` if any stacked tensor has ``>= 2**31`` elements to avoid silent wraparound.
    """
    return torch.int64 if any(math.prod(shape) >= (1 << 31) for _, shape in slots) else torch.int32


@dataclass(frozen=True)
class _GroupedExportMeta:
    """Metadata for a Megatron-Bridge ``is_grouped_export=True`` parameter.

    Mappings such as ``FusedGatedExpertMapping`` / ``FusedExpertMapping``
    (Qwen3.5-MoE, Qwen3-VL-MoE, Gemma4(-VL), stacked-key GLM4.5(-V), Step3.5/3.7)
    emit one per-expert slice under a shared HF tensor name and rely on
    ``MegatronModelBridge._accumulate_grouped_export`` to stack all
    ``num_experts`` slices along dim 0 (and optionally transpose the last two
    dims when ``transpose_on_export=True``).

    Because the probe invokes ``megatron_to_hf`` directly per task, each task
    promotes its per-expert slice into stacked ``(num_experts, *slice_shape)``
    coordinates by shifting flat indices by ``expert_id * slice_numel``.
    """

    expert_id: int
    num_experts: int
    transpose_on_export: bool = False
    expected_shapes: Optional[dict[str, tuple[int, ...]]] = None


def _apply_grouped_transpose(
    outs: dict[str, torch.Tensor], ge: Optional[_GroupedExportMeta], transposed: Optional[set[str]] = None
) -> dict[str, torch.Tensor]:
    """Mirror ``MegatronModelBridge._accumulate_grouped_export``'s adaptive transpose."""
    if ge is None or not ge.transpose_on_export:
        return outs
    transformed: dict[str, torch.Tensor] = {}
    for sname, out in outs.items():
        if out.ndim >= 2:
            stacked_shape = (ge.num_experts, *(int(x) for x in out.shape))
            transposed_shape = (
                ge.num_experts,
                *(int(x) for x in out.shape[:-2]),
                int(out.shape[-1]),
                int(out.shape[-2]),
            )
            expected = ge.expected_shapes.get(sname) if ge.expected_shapes else None
            if expected is None or (stacked_shape != expected and transposed_shape == expected):
                out = out.transpose(-1, -2).contiguous()
                if (
                    transposed is not None
                    and out.ndim == 2
                    and sname.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj"))
                ):
                    transposed.add(sname)
        transformed[sname] = out
    return transformed


class _ProbeGroup:
    """Size/rank-faithful stand-in for a process group on probe copies: value
    math inside ``megatron_to_hf`` (e.g. Mamba's per-rank de-interleave dims)
    sees the REAL parallel sizes, while any attempt to actually communicate
    through the group fails loud (the probe stubs the bridge's comm helpers;
    anything else reaching a group is an unstubbed communication pattern)."""

    def __init__(self, size: int, rank: int):
        self._size = int(size)
        self._rank = int(rank)

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank

    def __getattr__(self, name):
        raise RuntimeError(
            f"probe process group asked for {name!r}: this mapping communicates outside "
            "the stubbed helpers (gather_from_tp_ranks / gather_from_ep_ranks[_scale] / "
            "pp broadcasts) -- extend make_probe's comm stubs before trusting its export"
        )


_NAN_POOL: dict = {}


def _nan_block(shape, dtype, device) -> torch.Tensor:
    """Read-only all-NaN placeholder for another rank's gather chunk, pooled by
    (shape, dtype, device): the gather stub hands these out on every probe call
    for every param, and they are only ever READ (the transforms are functional),
    so one block per distinct shape serves the whole model for the run's
    lifetime instead of a fresh cudaMalloc+fill per param per sync."""
    if not dtype.is_floating_point:
        # int64 position markers (one-time run discovery): -1 is never a position; not pooled
        return torch.full(tuple(shape), -1, dtype=dtype, device=device)
    key = (tuple(shape), dtype, str(device))
    t = _NAN_POOL.get(key)
    if t is None:
        t = torch.full(tuple(shape), float("nan"), dtype=dtype, device=device)
        _NAN_POOL[key] = t
    return t


def _warm_lazy_mappings(mapping, module) -> None:
    """Force AutoMapping's lazy concrete delegate into existence: AutoMapping
    resolves its Column/Row/Replicated delegate on first use, snapshotting
    whatever process groups exist at that moment -- if that first use happened
    inside the probe, the delegate would be born with the REAL groups and
    gather for real (the qkv-bias double-size bug). Self-only on purpose:
    ``_inject`` warms every child right before copying it, so each node of the
    mapping tree is warmed exactly once."""
    if hasattr(mapping, "_detect_parallelism_type") and getattr(mapping, "_mapping", None) is None:
        try:
            t = mapping._detect_parallelism_type(module)
            mapping._mapping = mapping._get_or_create_mapping(t)
            mapping._detected_type = t
        except Exception as e:  # pragma: no cover - defensive; probe falls back to real groups
            logger.warning("could not warm lazy mapping %s: %s", type(mapping).__name__, e)


def make_probe(mapping, module):
    """Copy a Megatron-Bridge param mapping tree and turn ``megatron_to_hf``
    into a communication-free LOCAL transform that still runs the REAL
    (tp_size > 1) code paths: every copy's groups become size-faithful
    :class:`_ProbeGroup` stand-ins and the bridge's comm helpers are stubbed
    with local synthesis. The copy is recursive (composite mappings delegate to
    inner mappings -- QKVMapping._tp_mapping is an AutoMapping which itself
    delegates to a lazily-created concrete mapping; none of these receive the
    outer stubbing on their own)."""
    from megatron.bridge.models.conversion.param_mapping import MegatronParamMapping
    from megatron.core.utils import get_pg_rank, get_pg_size

    _warm_lazy_mappings(mapping, module)

    def _stub(c):
        # size-faithful groups, sizes/ranks read from the ORIGINAL (real) groups
        # BEFORE replacement. The probe only ever runs on the stage that OWNS
        # the param, where a pp broadcast is the identity -- a (1, 0) group
        # keeps the pp helpers on that fast path regardless of the real pp size.
        c.pp_group = _ProbeGroup(1, 0)
        for attr in ("ep_group", "_tp_group", "_etp_group"):
            g = getattr(c, attr, None)
            setattr(c, attr, _ProbeGroup(get_pg_size(g), get_pg_rank(g)))

        def _gather_tp(tensor, _c=c):
            override = getattr(_c, "_override_tp_chunks", None)
            if override is not None:
                return list(override)
            # what a real all_gather over the tp group would produce, minus the
            # other ranks' data: our shard rides at its true rank index, every
            # other chunk is a pooled read-only NaN block (those ranks export
            # their own contributions; transforms never write into their inputs,
            # which the TP>1 bitwise differential revalidates).
            nan = _nan_block(tensor.shape, tensor.dtype, tensor.device)
            out = [nan] * _c.tp_size
            out[_c.tp_rank] = tensor
            return out

        c.gather_from_tp_ranks = _gather_tp
        # each rank's probe emits only its own local experts, under the hf name
        # bound with the GLOBAL expert id at task construction; the engine
        # merges entries over the etp x ep group, so the ep fan-out reduces to
        # the bound name.
        c.gather_from_ep_ranks = lambda w, mod, name: {str(name): w}
        # mirrors the real helper's tail (unsqueeze(0) ... squeeze().unsqueeze(-1))
        c.gather_from_ep_ranks_scale = lambda w, mod, name: {str(name): w.unsqueeze(0).squeeze().unsqueeze(-1)}
        return c

    def _inject(m):
        c = _stub(copy.copy(m))
        for attr, value in list(vars(c).items()):
            if isinstance(value, MegatronParamMapping):
                # warm BEFORE copying the child: the lazy delegate must exist so
                # the child copy's vars() include it and the recursion reaches it.
                _warm_lazy_mappings(value, module)
                setattr(c, attr, _inject(value))
        return c

    return _inject(mapping)


def _is_row_parallel_mapping(probe, param: torch.Tensor) -> bool:
    """True when an ETP-sharded 2D+ expert parameter is column-sharded
    (``RowParallelMapping`` / ``partition_dim == 1``) so each local shard
    would decompose into O(rows) tiny scattered runs in row-major HF layout."""
    if param.ndim < 2:
        return False
    inner = getattr(probe, "_mapping", probe)
    if type(inner).__name__ == "RowParallelMapping":
        return True
    return getattr(param, "partition_dim", None) == 1


@contextlib.contextmanager
def _override_probe_tp_chunks(probe, chunks: list[torch.Tensor]):
    """Temporarily feed real gathered TP/ETP chunks into a probe's
    ``gather_from_tp_ranks`` stub (recursively across composite mappings)."""
    nodes: list[Any] = []
    seen: set[int] = set()

    def _collect(obj):
        if obj is None or isinstance(obj, _ProbeGroup) or id(obj) in seen:
            return
        seen.add(id(obj))
        if hasattr(obj, "gather_from_tp_ranks"):
            nodes.append(obj)
        for v in getattr(obj, "__dict__", {}).values():
            if not isinstance(v, _ProbeGroup) and hasattr(v, "gather_from_tp_ranks"):
                _collect(v)

    _collect(probe)
    for node in nodes:
        node._override_tp_chunks = chunks
    try:
        yield
    finally:
        for node in nodes:
            if hasattr(node, "_override_tp_chunks"):
                delattr(node, "_override_tp_chunks")


@dataclass
class McoreParamExport:
    """One mcore parameter's export record: geometry + probe + module handle.
    ``param is None`` marks a parameter owned by another pipeline stage: the
    rank ships a zero-count lockstep row for it (probe/module unused)."""

    megatron_name: str
    param: Optional[torch.Tensor]
    spec: ShardSpec
    probe: Any  # comm-stubbed mapping copy (local megatron_to_hf evaluator)
    module: Any  # module handle megatron_to_hf reads config from
    # GLOBAL slot table for this directory row (set by the index-build
    # exchange): identical on every rank of the row's merge group.
    slots: Optional[list] = None
    # full-shard ``(counts, source runs)`` discovered once by :func:`_shard_runs`;
    # runs is None when the mapping is not a pure rearrangement (NaN probe kept).
    shard_runs: Optional[tuple] = None
    # Set for Megatron-Bridge ``is_grouped_export=True`` expert parameters so
    # ``mcore_hf_delta_entry`` promotes each per-expert slice into stacked
    # ``(num_experts, *slice_shape)`` coordinates.
    grouped_export: Optional[_GroupedExportMeta] = None
    # When set (only for ``etp_size > 1`` RowParallel expert params),
    # ``(etp_group, etp_rank, etp_size, owner_etp_rank)`` used by
    # :func:`mcore_hf_shard_export` to gather column-sharded strips over
    # intra-node ETP NVLink into one contiguous run per expert.
    etp_coalesce: Optional[tuple[Any, int, int, int]] = None
    # A separate run cache and slot table only for fused experts whose checkpoint
    # axes differ from the per-expert Linear weights consumed by sharded_nixl.
    shard_view: Optional[McoreParamExport] = None


@dataclass
class _FusedExportGroup:
    """One HF slot backed by several ordered source parameters, not an MoE row."""

    target: str
    members: tuple[McoreParamExport, ...]
    pp_stage: Optional[int] = None  # local owner stage, even for a non-contributing replica
    slots: Optional[list] = None

    @property
    def megatron_name(self) -> str:
        return self.members[0].megatron_name

    @property
    def spec(self) -> ShardSpec:
        return self.members[0].spec


McoreExportRow = McoreParamExport | _FusedExportGroup


def _shard_placement(spec):
    if spec.place is not None:
        return spec.place, spec.contributes, spec.gather_group
    return derive_dtensor_placement(spec)


def _make_export_rows(index, markers, pp_stage):
    """Coalesce annotated members at first occurrence; leave the raw directory ordered."""
    by_target = {}
    for rec in index:
        if (marker := markers.get(rec.megatron_name)) is not None:
            by_target.setdefault(marker.group_key, []).append((marker, rec))

    groups = {}
    for target, items in by_target.items():
        roles = items[0][0].required_roles
        members = {marker.role: rec for marker, rec in items}
        if (
            len(roles) < 2
            or len(items) != len(roles)
            or len(members) != len(roles)
            or set(members) != set(roles)
            or any(marker.required_roles != roles for marker, _ in items)
        ):
            raise ValueError(f"{target}: expected one fused export member per role {roles}, got {list(members)}")
        ordered = tuple(members[role] for role in roles)
        local_stage = pp_stage if any(rec.param is not None for rec in ordered) else None
        groups[target] = _FusedExportGroup(target, ordered, local_stage)

    rows: list[McoreExportRow] = []
    emitted = set()
    for rec in index:
        marker = markers.get(rec.megatron_name)
        if marker is None:
            rows.append(rec)
        elif marker.group_key not in emitted:
            rows.append(groups[marker.group_key])
            emitted.add(marker.group_key)
    return rows


def build_export_index(
    bridge,
    megatron_model,
    slot_cache: dict | None = None,
    *,
    raw_index: list[McoreParamExport] | None = None,
    publish_all_replicas: bool = False,
) -> list[McoreExportRow]:
    """Enumerate every mcore parameter through the bridge's conversion tasks
    and precompute its probe + wire routing.

    No shard geometry is hand-computed here: the comm-stubbed probe emits final
    HF coordinates straight from the local shard, so the engine only needs to
    know WHICH group's entries to merge per parameter (the spec's
    ``gather_group``; ``full_shape`` is the nominal local shape) and which
    ranks contribute. The index is built once (parameter sets are static) and
    reused by the HF shard and delta exports. If requested, ``raw_index`` is
    populated with the original member directory for shard callers and seeding.

    Lockstep: ``get_conversion_tasks`` already enumerates the GLOBAL parameter
    list in an order identical on every rank (the bridge allgathers and sorts
    names across pp ranks, dedupes tied embeddings, and leaves
    ``param_weight=None`` placeholders for parameters owned by other pipeline
    stages). Under PP>1 those placeholders become zero-count lockstep rows and
    every param's entries merge over the WORLD group (owner-stage ranks
    contribute, dp/cp replicas and other stages stay empty); their slot tables
    are pre-seeded once via :func:`_preseed_slot_tables`. Under PP=1 the
    routing is unchanged (tp / etp x ep subgroups, replicated rank-0 direct).
    """
    from megatron.core import parallel_state as mpu

    if slot_cache is None:
        slot_cache = {}

    pp_world = mpu.get_pipeline_model_parallel_world_size()
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_world = torch.distributed.get_world_size(group=tp_group)
    ep_size = mpu.get_expert_model_parallel_world_size()
    etp_size = (
        mpu.get_expert_tensor_parallel_world_size() if hasattr(mpu, "get_expert_tensor_parallel_world_size") else 1
    )
    etp_group = mpu.get_expert_tensor_parallel_group() if etp_size > 1 else None
    etp_rank = mpu.get_expert_tensor_parallel_rank() if etp_size > 1 else 0
    edp_world = mpu.get_expert_data_parallel_world_size()
    edp_rank = mpu.get_expert_data_parallel_rank()
    world = torch.distributed.group.WORLD

    tasks = bridge.get_conversion_tasks(megatron_model)
    hf_shape_cache: dict[str, Optional[tuple[int, ...]]] = {}
    index: list[McoreParamExport] = []
    markers = {}
    n_expert = 0
    n_etp_coalesce = 0
    for task in tasks:
        mapping = task.mapping
        param = task.param_weight
        name = task.global_param_name
        marker = getattr(mapping, "fused_export_spec", None)
        if marker is not None:
            if mapping.is_expert or getattr(mapping, "is_grouped_export", False):
                raise ValueError(f"{name}: fused export does not support expert mappings")
            markers[name] = marker
        if param is None:
            if pp_world == 1:
                # not a pp placeholder (e.g. a skipped mapping); nothing to ship
                continue
            # owned by another pipeline stage: zero-count lockstep row -- the
            # rank walks the same global directory and contributes nothing.
            index.append(
                McoreParamExport(
                    megatron_name=name,
                    param=None,
                    spec=ShardSpec(full_shape=(0,), place=0, gather_group=world, contributes=False),
                    probe=None,
                    module=None,
                )
            )
            continue
        module = task.megatron_module
        local_shape = tuple(int(x) for x in param.shape)

        is_expert = mapping.is_expert and (ep_size > 1 or tp_world > 1 or etp_size > 1)
        is_tp_sharded = getattr(param, "tensor_model_parallel", False) and tp_world > 1

        if pp_world > 1:
            # single WORLD merge group for every param: the wire master (global
            # rank 0) sits in every gather regardless of which stage owns the
            # param, so no relay hop is needed. Owner-stage ranks contribute
            # their shard pieces; when ``publish_all_replicas=False`` (delta_sync)
            # dp/cp/edp replicas dedupe via ``contributes`` so only one replica
            # set ships. When ``publish_all_replicas=True`` (sharded_p2p), every
            # dp/cp/edp replica publishes in parallel so rollout readers spread
            # uniformly across replicas with O(model_parallel_replica) peer degree
            # (replicated non-TP weights stay on tp_rank == 0 per DP replica to
            # preserve replica affinity without adding extra peer connections).
            if is_expert:
                contributes = True if publish_all_replicas else (mpu.get_expert_data_parallel_rank() == 0)
            elif is_tp_sharded:
                contributes = (
                    True
                    if publish_all_replicas
                    else (mpu.get_data_parallel_rank(with_context_parallel=True) == 0)
                )
            else:
                contributes = (
                    mpu.get_tensor_model_parallel_rank() == 0
                    if publish_all_replicas
                    else (
                        mpu.get_tensor_model_parallel_rank() == 0
                        and mpu.get_data_parallel_rank(with_context_parallel=True) == 0
                    )
                )
            spec = ShardSpec(
                full_shape=local_shape,
                place=0,
                gather_group=world,
                contributes=contributes,
                publish_all_replicas=publish_all_replicas,
            )
        elif is_expert:
            # every rank holding a piece of this expert set contributes; the
            # engine merges their probe entries over the joint etp x ep group.
            # When ``publish_all_replicas=False``, expert-dp replicas ship
            # round-robin over WORLD so rank 0 sees every expert once. When
            # ``publish_all_replicas=True``, all expert-dp replicas publish in
            # parallel and any gather fallback stays within the local etp x ep group.
            spec = ShardSpec(
                full_shape=local_shape,
                place=0,
                gather_group=(
                    mpu.get_expert_tensor_and_model_parallel_group()
                    if (edp_world == 1 or publish_all_replicas)
                    else world
                ),
                contributes=True if publish_all_replicas else (n_expert % edp_world == edp_rank),
                publish_all_replicas=publish_all_replicas,
            )
            n_expert += 1
        elif is_tp_sharded:
            # dp/cp replicas hold identical copies: single replica ships for
            # delta_sync, while all dp/cp replicas publish in parallel for sharded_p2p.
            spec = ShardSpec(
                full_shape=local_shape,
                place=0,
                gather_group=tp_group,
                contributes=(
                    True
                    if publish_all_replicas
                    else (mpu.get_data_parallel_rank(with_context_parallel=True) == 0)
                ),
                publish_all_replicas=publish_all_replicas,
            )
        else:
            # replicated across TP and DP/CP: for sharded_p2p publish once per
            # DP/CP replica (tp_rank == 0) to preserve replica affinity; for
            # delta_sync keep rank 0 direct.
            if publish_all_replicas:
                spec = ShardSpec(
                    full_shape=local_shape,
                    place=0,
                    gather_group=None,
                    contributes=mpu.get_tensor_model_parallel_rank() == 0,
                    publish_all_replicas=True,
                )
            else:
                spec = ShardSpec(full_shape=local_shape)

        grouped_export: Optional[_GroupedExportMeta] = None
        if getattr(mapping, "is_grouped_export", False):
            expert_id = _extract_expert_id(name)
            num_experts = _get_num_moe_experts(megatron_model, module)
            assert 0 <= expert_id < num_experts, (
                f"{name}: extracted global expert_id={expert_id} out of range [0, {num_experts})"
            )
            transpose_on_export = bool(getattr(mapping, "transpose_on_export", False))
            # Always resolve the checkpoint shape, not just for transpose_on_export:
            # it is the only check that can catch a wrong num_experts or a slice that
            # already carries a leading expert dim. Header-only reads, cached per key.
            expected_shapes: dict[str, tuple[int, ...]] = {}
            candidate_keys: list[str] = []
            hf_param = getattr(mapping, "hf_param", None)
            if isinstance(hf_param, str):
                candidate_keys.append(hf_param)
            elif isinstance(hf_param, dict):
                candidate_keys.extend(v for v in hf_param.values() if isinstance(v, str))
            group_key = getattr(mapping, "group_key", None)
            if isinstance(group_key, str) and group_key not in candidate_keys:
                candidate_keys.append(group_key)
            for hf_key in candidate_keys:
                exp_shape = _get_hf_expected_shape(bridge, hf_key, hf_shape_cache)
                if exp_shape is not None:
                    expected_shapes[hf_key] = exp_shape
            grouped_export = _GroupedExportMeta(
                expert_id=expert_id,
                num_experts=num_experts,
                transpose_on_export=transpose_on_export,
                expected_shapes=expected_shapes or None,
            )

        probe = make_probe(mapping, module)
        etp_coalesce: Optional[tuple[Any, int, int, int]] = None
        if etp_size > 1 and mapping.is_expert and _is_row_parallel_mapping(probe, param):
            # Round-robin ownership across ETP ranks spreads staging memory and
            # RDMA/NVLink send load evenly across the ETP group.
            etp_coalesce = (etp_group, etp_rank, etp_size, n_etp_coalesce % etp_size)
            n_etp_coalesce += 1

        index.append(
            McoreParamExport(
                megatron_name=name,
                param=param,
                spec=spec,
                probe=probe,
                module=module,
                grouped_export=grouped_export,
                etp_coalesce=etp_coalesce,
            )
        )

    pp_stage = mpu.get_pipeline_model_parallel_rank() if markers and pp_world > 1 else None
    rows = _make_export_rows(index, markers, pp_stage) if markers else index
    _exchange_slot_tables(rows, slot_cache)
    # Ordinary rows with an empty union are outside the bridge's export scope.
    unowned = [rec.megatron_name for rec in rows if rec.slots is None]
    if unowned:
        logger.warning(
            "delta export drops %d row(s) the bridge skipped on every rank "
            "(no mapping or missing HF key; out of export scope): %s",
            len(unowned),
            unowned[:8],
        )
        rows = [rec for rec in rows if rec.slots is not None]
    if raw_index is not None:
        raw_index.extend(rec for rec in index if rec.slots is not None or rec.megatron_name in markers)
    return rows


def _probe_fused_group(group: _FusedExportGroup, inputs) -> torch.Tensor:
    """Run the existing stateful converters back-to-back in declared order."""
    for member in group.members[:-1]:
        if member.probe.megatron_to_hf(next(inputs), member.module):
            raise ValueError(f"{group.target}: {member.megatron_name} emitted an output before the final role")
    last = group.members[-1]
    outs = last.probe.megatron_to_hf(next(inputs), last.module)
    if outs.keys() != {group.target}:
        raise ValueError(f"{group.target}: final fused export member returned {list(outs)}")
    return outs[group.target]


@dataclass(frozen=True)
class _FusedSlotRow:
    target: str
    pp_stage: Optional[int]
    shape: Optional[tuple[int, ...]] = None
    error: Optional[str] = None


def _fused_slot_row(group: _FusedExportGroup) -> _FusedSlotRow:
    try:
        placement = _shard_placement(group.spec)
        owned = group.members[0].param is not None
        for member in group.members[1:]:
            if (member.param is not None) != owned or _shard_placement(member.spec) != placement:
                raise ValueError("members must share the same ownership and shard routing")
        if not owned or not placement[1]:
            return _FusedSlotRow(group.target, group.pp_stage)
        inputs = (
            torch.full(tuple(m.param.shape), float("nan"), dtype=torch.bfloat16, device=m.param.device)
            for m in group.members
        )
        shape = tuple(_probe_fused_group(group, inputs).shape)
        return _FusedSlotRow(group.target, group.pp_stage, shape=shape)
    except Exception as exc:
        # A group may only be locally visible on its owner stage. Report any
        # local probe failure through the metadata exchange so all ranks raise.
        return _FusedSlotRow(group.target, group.pp_stage, error=f"{type(exc).__name__}: {exc}")


def _exchange_slot_tables(index: list[McoreExportRow], slot_cache: dict) -> None:
    """One-time GLOBAL slot-table exchange, run at every world size, keyed by
    DIRECTORY ROW (not by param name).

    The engine's batched gather merges entries BY SLOT POSITION within each
    directory row and rank 0 names the merged pieces from ITS OWN list, so
    the per-row list must be identical on every rank of the row's merge
    group. Name-keyed merging is not enough on mcore: expert param NAMES
    embed the expert ids (``...experts.linear_fc1.weight0`` on ep rank 0 vs
    ``weight1`` on ep rank 1), so the same row carries different names per
    rank while still gathering together. Each rank therefore probes a zero
    delta through its OWNED rows to reveal its local ``(hf_name, hf_shape)``
    list, one ``all_gather_object`` over WORLD exchanges the ordered row
    lists, and every row's table becomes the rank-order first-seen union --
    identical everywhere by construction. Dense/TP rows (same list on every
    rank) dedup to themselves; expert rows concatenate the per-ep-rank
    lists; PP placeholder rows inherit the owners' union."""
    local_rows: list = []
    for rec in index:
        if isinstance(rec, _FusedExportGroup):
            local_rows.append(_fused_slot_row(rec))
            continue
        if rec.param is None:
            local_rows.append(None)
            continue
        transposed = set() if rec.grouped_export and rec.grouped_export.transpose_on_export else None
        if rec.megatron_name not in slot_cache or transposed is not None:
            empty_idx = torch.empty(0, dtype=torch.int64, device=rec.param.device)
            empty_val = torch.empty(0, dtype=torch.bfloat16, device=rec.param.device)
            mcore_hf_delta_entry(rec, 0, empty_idx, empty_val, slot_cache, transposed=transposed)
        local_rows.append((slot_cache[rec.megatron_name], tuple(transposed or ())))

    world = torch.distributed.get_world_size()
    gathered: list = [None] * world
    torch.distributed.all_gather_object(gathered, local_rows)
    n_rows = len(local_rows)
    assert all(len(rows) == n_rows for rows in gathered), (
        f"directory row counts diverge across ranks: {[len(r) for r in gathered]} -- "
        "the bridge's global enumeration is expected to be structurally parallel"
    )
    for k, rec in enumerate(index):
        # Fused rows always carry metadata, including on non-owner stages.
        if isinstance(rec, _FusedExportGroup):
            peers = [rows[k] for rows in gathered]
            if not all(isinstance(row, _FusedSlotRow) and row.target == rec.target for row in peers):
                raise ValueError(f"{rec.target}: fused export directory differs across ranks")
            for rank, row in enumerate(peers):
                if row.error is not None:
                    raise ValueError(f"{rec.target}: fused export probe on rank {rank}: {row.error}")
            stages = {row.pp_stage for row in peers if row.pp_stage is not None}
            shapes = {row.shape for row in peers if row.shape is not None}
            if len(stages) > 1 or len(shapes) != 1:
                raise ValueError(
                    f"{rec.target}: expected one owning PP stage and one HF shape; got {stages=}, {shapes=}"
                )
            rec.slots = [(rec.target, shapes.pop())]
            continue
        union: dict = {}
        transposed = set()
        for rows in gathered:  # rank order -> identical result on every rank
            row = rows[k]
            if row is None:
                continue
            slots, swapped = row
            transposed.update(swapped)
            for slot in slots:
                union[(slot[0], tuple(slot[1]))] = None  # ordered-set semantics
        rec.slots = [(n, tuple(shape)) for (n, shape) in union.keys()] if union else None
        if transposed:
            # Delta patches address the original HF tensor. The sharded path
            # instead unfuses into [out, in] Linear weights. Keep the probe's
            # pre-transpose coordinates there, including on PP placeholders.
            canonical = [(n, (s[0], s[2], s[1]) if n in transposed else s) for n, s in rec.slots]
            ge = rec.grouped_export
            if ge is not None:
                ge = replace(ge, transpose_on_export=False, expected_shapes=dict(canonical))
            rec.shard_view = replace(rec, slots=canonical, grouped_export=ge, shard_runs=None)


_MAX_SHARD_RUNS = 4096


def _take_runs(lval: torch.Tensor, runs: list) -> torch.Tensor:
    if len(runs) == 1:
        start, length = runs[0]
        return lval[start : start + length]
    return torch.cat([lval[start : start + length] for start, length in runs])


def _shard_runs(rec: McoreParamExport, lval: torch.Tensor, slot_cache: dict) -> tuple:
    """Discover, once, the contiguous local-shard runs whose concatenation is the
    full-shard entry's ``hf_val`` (slot-major, HF order) by pushing an int64
    position marker through the probe, validated against the NaN probe."""
    lidx = torch.arange(lval.numel(), dtype=torch.int64, device=lval.device)
    _slots, _dtype, counts, hf_idx, hf_val = mcore_hf_delta_entry(rec, 0, lidx, lval, slot_cache)
    ge = rec.grouped_export
    try:
        outs = _apply_grouped_transpose(rec.probe.megatron_to_hf(lidx.view(rec.param.shape), rec.module), ge)
        dst, src = [], []
        for name, _shape in rec.slots:
            flat = outs[name].reshape(-1) if name in outs else lidx[:0]
            pos = (flat >= 0).nonzero(as_tuple=False).view(-1)
            if ge is not None and pos.numel():
                dst.append(pos + ge.expert_id * flat.numel())
            else:
                dst.append(pos)
            src.append(flat[pos])
        src = torch.cat(src)
        starts = torch.cat([src.new_zeros(1), (src[1:] != src[:-1] + 1).nonzero(as_tuple=False).view(-1) + 1])
        lengths = torch.diff(starts, append=src.new_tensor([src.numel()]))
        runs = list(zip(src[starts].tolist(), lengths.tolist(), strict=False))
        valid = (
            len(runs) <= _MAX_SHARD_RUNS
            and [d.numel() for d in dst] == counts.tolist()
            and torch.equal(torch.cat(dst).to(hf_idx.dtype), hf_idx)
            and torch.equal(_take_runs(lval, runs), hf_val)
        )
    except Exception as e:  # pragma: no cover - bridge-version dependent
        logger.warning("%s: position-marker probe failed: %s", rec.megatron_name, e)
        valid = False
    if not valid:
        logger.warning("%s: no cached HF runs, full-shard export keeps the NaN probe", rec.megatron_name)
        runs = None
    return counts, runs


def mcore_hf_delta_entry(
    rec: McoreParamExport,
    _place,
    lidx: torch.Tensor,
    lval: torch.Tensor,
    slot_cache: dict,
    *,
    transposed: Optional[set[str]] = None,
):
    """Probe one mcore param's shard-local delta into its final HF-coordinate
    entry ``(slots, dtype_str, counts, hf_idx, hf_val)``.

    Scatters the delta into a NaN buffer of the LOCAL shard shape (exactly what
    the real ``megatron_to_hf`` receives), runs the comm-stubbed probe -- real
    group sizes, gathers synthesized locally, so the mapping executes its real
    TP>1 code paths -- and extracts each output slot's surviving positions.
    The slot list is cached after the first call (the converter's output names
    are deterministic, so every rank's cache agrees and the batched gather
    stays aligned).

    ``lidx=None`` means "the full shard, HF positions not needed" (the caller
    planned its writes already): values are replayed from cached source runs,
    ``hf_idx`` is None and no probe runs."""
    dtype_str = str(lval.dtype).replace("torch.", "")
    assert lval.numel() == 0 or lval.is_floating_point(), (
        f"{rec.megatron_name}: NaN sentinels require a floating-point param, got {lval.dtype}"
    )

    cached = rec.slots if rec.slots is not None else slot_cache.get(rec.megatron_name)
    if lidx is None:
        if rec.shard_runs is None:
            rec.shard_runs = _shard_runs(rec, lval, slot_cache)
        counts, runs = rec.shard_runs
        if runs is not None:
            return cached, dtype_str, counts, None, _take_runs(lval, runs)
        lidx = torch.arange(lval.numel(), dtype=torch.int64, device=lval.device)
    if rec.param is None:
        # owned by another pipeline stage: pure lockstep row. The slot table
        # was pre-seeded from the owner stage (fail loud if not -- an
        # unsized entry would silently misalign the batched gather).
        assert cached is not None, f"{rec.megatron_name}: slot table not pre-seeded for a non-owned PP param"
        assert lidx.numel() == 0, f"{rec.megatron_name}: delta reported for a param this rank does not own"
    if lidx.numel() == 0 and cached is not None and transposed is None:
        # empty delta: the slot table froze after the first probe, so the
        # zero-count lockstep entry needs no probe run at all -- skip the
        # buffer build, the transform and the full-output NaN scan.
        idx_dtype = _slot_idx_dtype(cached)
        return (
            cached,
            dtype_str,
            torch.zeros(len(cached), dtype=torch.int64),
            torch.empty(0, dtype=idx_dtype, device=lval.device),
            torch.empty(0, dtype=lval.dtype, device=lval.device),
        )

    buf = torch.full(tuple(rec.param.shape), float("nan"), dtype=lval.dtype, device=lval.device)
    if lidx.numel():
        buf.view(-1)[lidx] = lval

    ge = rec.grouped_export
    outs = _apply_grouped_transpose(rec.probe.megatron_to_hf(buf, rec.module), ge, transposed)

    key = rec.megatron_name
    slots = rec.slots if rec.slots is not None else slot_cache.get(key)
    if slots is None:
        # only reachable from the index-build exchange itself, which probes a
        # zero delta to reveal this rank's local list before the row unions
        # are installed on the recs; steady entries always find rec.slots.
        if ge is not None:
            slots = [(n, (ge.num_experts, *(int(x) for x in t.shape))) for n, t in outs.items()]
        else:
            slots = [(n, tuple(int(x) for x in t.shape)) for n, t in outs.items()]
        slot_cache[key] = slots
    unknown = set(outs) - {n for n, _ in slots}
    assert not unknown, (
        f"{key}: probe emitted slots missing from the global table {sorted(unknown)[:4]} -- "
        "non-deterministic converter naming would misalign the batched gather"
    )
    idx_dtype = _slot_idx_dtype(slots)
    counts = torch.zeros(len(slots), dtype=torch.int64)
    idx_pieces: list[torch.Tensor] = []
    val_pieces: list[torch.Tensor] = []
    for s_i, (sname, sshape) in enumerate(slots):
        out = outs.get(sname)
        if out is None:
            continue  # another rank's slot (e.g. its ep-local experts): zero count here
        if ge is not None:
            expected_slot_shape = (ge.num_experts, *(int(x) for x in out.shape))
            assert tuple(sshape) == expected_slot_shape, (
                f"{key}/{sname}: grouped-export slice shape {tuple(out.shape)} with "
                f"num_experts={ge.num_experts} does not match slot shape {tuple(sshape)}"
            )
            # The assert above only proves this rank agrees with the shared slot
            # table, which was built from the same probe; the checkpoint header is
            # the only independent witness that num_experts is right and that the
            # slice is a single expert rather than an already-stacked tensor.
            checkpoint_shape = ge.expected_shapes.get(sname) if ge.expected_shapes else None
            assert checkpoint_shape is None or tuple(sshape) == checkpoint_shape, (
                f"{key}/{sname}: stacked slot shape {tuple(sshape)} (num_experts="
                f"{ge.num_experts} x slice {tuple(out.shape)}) does not match the "
                f"checkpoint tensor shape {checkpoint_shape}"
            )
        fl = out.reshape(-1)
        p_ = (~torch.isnan(fl)).nonzero(as_tuple=False).view(-1)
        if p_.numel():
            counts[s_i] = p_.numel()
            val_pieces.append(fl[p_])
            if ge is not None:
                p_ = p_ + ge.expert_id * fl.numel()
            idx_pieces.append(p_.to(idx_dtype))
    if idx_pieces:
        hf_idx = torch.cat(idx_pieces)
        hf_val = torch.cat(val_pieces)
    else:
        hf_idx = torch.empty(0, dtype=idx_dtype, device=lval.device)
        hf_val = torch.empty(0, dtype=lval.dtype, device=lval.device)
    return slots, dtype_str, counts, hf_idx, hf_val


def _mcore_etp_coalesced_entry(
    rec: McoreParamExport,
    local: torch.Tensor,
    slot_cache: dict,
    with_indices: bool,
):
    """Gather a column-sharded (RowParallel) expert parameter across its intra-node
    ``etp_group`` so the designated ``owner_etp_rank`` emits a single contiguous
    HF tensor (1 run instead of O(hidden_size) tiny scattered strips) and the
    other ETP ranks emit empty counts.

    Every rank in ``etp_group`` has the same ``spec.contributes`` value. The
    consumer must advance bucket notifications even on ranks with no writes
    before requesting the next collective.
    """
    etp_group, etp_rank, etp_size, owner_etp_rank = rec.etp_coalesce
    dtype_str = str(local.dtype).replace("torch.", "")
    slots = rec.slots if rec.slots is not None else slot_cache[rec.megatron_name]
    idx_dtype = _slot_idx_dtype(slots)

    gathered = torch.empty((etp_size, *rec.param.shape), dtype=local.dtype, device=local.device)
    torch.distributed.all_gather_into_tensor(gathered, local.view(rec.param.shape), group=etp_group)

    if etp_rank != owner_etp_rank:
        return (
            slots,
            dtype_str,
            torch.zeros(len(slots), dtype=torch.int64),
            torch.empty(0, dtype=idx_dtype, device=local.device) if with_indices else None,
            torch.empty(0, dtype=local.dtype, device=local.device),
        )

    chunks = list(gathered.unbind(0))
    ge = rec.grouped_export
    with _override_probe_tp_chunks(rec.probe, chunks):
        outs = _apply_grouped_transpose(rec.probe.megatron_to_hf(chunks[etp_rank], rec.module), ge)

    unknown = set(outs) - {n for n, _ in slots}
    assert not unknown, (
        f"{rec.megatron_name}: probe emitted slots missing from the global table {sorted(unknown)[:4]} -- "
        "non-deterministic converter naming would misalign the batched gather"
    )
    counts = torch.zeros(len(slots), dtype=torch.int64)
    idx_pieces: list[torch.Tensor] = []
    val_pieces: list[torch.Tensor] = []
    for s_i, (sname, sshape) in enumerate(slots):
        out = outs.get(sname)
        if out is None:
            continue
        if ge is not None:
            expected_slot_shape = (ge.num_experts, *(int(x) for x in out.shape))
            assert tuple(sshape) == expected_slot_shape, (
                f"{rec.megatron_name}/{sname}: grouped-export slice shape {tuple(out.shape)} with "
                f"num_experts={ge.num_experts} does not match slot shape {tuple(sshape)}"
            )
            checkpoint_shape = ge.expected_shapes.get(sname) if ge.expected_shapes else None
            assert checkpoint_shape is None or tuple(sshape) == checkpoint_shape, (
                f"{rec.megatron_name}/{sname}: stacked slot shape {tuple(sshape)} (num_experts="
                f"{ge.num_experts} x slice {tuple(out.shape)}) does not match the "
                f"checkpoint tensor shape {checkpoint_shape}"
            )
        fl = out.contiguous().view(-1)
        if fl.numel():
            counts[s_i] = fl.numel()
            val_pieces.append(fl)
            if with_indices:
                pos = torch.arange(fl.numel(), dtype=idx_dtype, device=fl.device)
                if ge is not None:
                    pos = pos + ge.expert_id * fl.numel()
                idx_pieces.append(pos)

    hf_val = torch.cat(val_pieces) if val_pieces else torch.empty(0, dtype=local.dtype, device=local.device)
    if with_indices:
        hf_idx = torch.cat(idx_pieces) if idx_pieces else torch.empty(0, dtype=idx_dtype, device=local.device)
    else:
        hf_idx = None
    return slots, dtype_str, counts, hf_idx, hf_val


def _local_shard(rec: McoreParamExport, device) -> torch.Tensor:
    if rec.param is None:
        return torch.empty(0, dtype=torch.bfloat16, device=device)
    local = rec.param.detach()
    if local.is_floating_point() and local.dtype != torch.bfloat16:
        local = local.to(torch.bfloat16)
    return local.reshape(-1)


def mcore_local_shards(rows, device):
    """Raw rows use their own shard; an HF group row starts with its first role."""
    for row in rows:
        rec = row.members[0] if isinstance(row, _FusedExportGroup) else row
        yield row.megatron_name, _local_shard(rec, device), rec.spec


def _empty_fused_entry(group, local):
    slots = group.slots
    return (
        slots,
        str(local.dtype).removeprefix("torch."),
        torch.zeros(1, dtype=torch.int64),
        torch.empty(0, dtype=_slot_idx_dtype(slots), device=local.device),
        local[:0],
    )


def _fused_entry(group, local, inputs, expected_count):
    out = _probe_fused_group(group, inputs)
    slots = group.slots
    if tuple(out.shape) != slots[0][1]:
        raise ValueError(f"{group.target}: fused output shape {tuple(out.shape)} does not match slot {slots[0][1]}")
    flat = out.reshape(-1)
    pos = (~torch.isnan(flat)).nonzero(as_tuple=True)[0]
    if pos.numel() != expected_count:
        raise ValueError(f"{group.target}: fused export retained {pos.numel()} of {expected_count} local elements")
    return (
        slots,
        str(local.dtype).removeprefix("torch."),
        torch.tensor([pos.numel()], dtype=torch.int64),
        pos.to(_slot_idx_dtype(slots)),
        flat[pos],
    )


def _fused_delta_entry(group, local, snaps, contributes):
    from verl.workers.engine.utils import _compute_shard_delta

    shards = []
    deltas = []
    for i, member in enumerate(group.members):
        shard = (local if i == 0 else _local_shard(member, local.device)).contiguous()
        shards.append(shard)
        deltas.append(_compute_shard_delta(member.megatron_name, shard, snaps, contributes))
    changed = sum(indices.numel() for indices, _ in deltas)

    if not contributes or not changed:
        # Unchanged members need no conversion; replicas still track their shard.
        for member, shard in zip(group.members, shards, strict=True):
            snaps[member.megatron_name].copy_(shard, non_blocking=True)
        return _empty_fused_entry(group, local)

    def inputs():
        for member, (indices, values) in zip(group.members, deltas, strict=True):
            buf = torch.full(tuple(member.param.shape), float("nan"), dtype=values.dtype, device=values.device)
            buf.view(-1)[indices] = values
            yield buf

    entry = _fused_entry(group, local, inputs(), changed)

    # Advance the member snapshots only after the whole group converts and
    # validates successfully; a failed export can then be retried without
    # losing the delta (the diff is re-computed against the old snapshot).
    for member, shard in zip(group.members, shards, strict=True):
        snaps[member.megatron_name].copy_(shard, non_blocking=True)
    return entry


def mcore_hf_delta_export(gen, records_by_name: dict[str, McoreExportRow], slot_cache: dict, snaps: dict):
    """Build one sparse HF entry per logical row, retaining member-level diff bases."""
    from verl.workers.engine.utils import _diff_shard

    for name, local, spec in gen:
        place, contributes, pg = _shard_placement(spec)
        rec = records_by_name[name]
        if isinstance(rec, _FusedExportGroup):
            yield (*_fused_delta_entry(rec, local, snaps, contributes), pg)
        else:
            lidx, lval = _diff_shard(name, local.contiguous(), snaps, contributes)
            yield (*mcore_hf_delta_entry(rec, place, lidx, lval, slot_cache), pg)


def _iter_mcore_hf_shard_export(
    gen,
    records_by_name: dict[str, McoreExportRow],
    slot_cache: dict,
    with_indices: bool = True,
):
    """Internal helper yielding ``(name, slots, dtype, counts, indices, values, pg, is_etp_collective)``."""
    for name, local, spec in gen:
        local = local.detach().contiguous().view(-1)
        place, contributes, pg = _shard_placement(spec)
        rec = records_by_name[name]
        if isinstance(rec, _FusedExportGroup):
            if contributes:
                inputs = (
                    (local if i == 0 else _local_shard(m, local.device)).view(m.param.shape)
                    for i, m in enumerate(rec.members)
                )
                count = sum(m.param.numel() for m in rec.members)
                slots, dtype, counts, indices, values = _fused_entry(rec, local, inputs, count)
            else:
                slots, dtype, counts, indices, values = _empty_fused_entry(rec, local)
            # Same HF order as the indexed pass; no group-specific replay cache.
            yield name, slots, dtype, counts, indices if with_indices else None, values, pg, False
            continue

        rec = rec.shard_view or rec
        if contributes and rec.etp_coalesce is not None:
            yield name, *_mcore_etp_coalesced_entry(rec, local, slot_cache, with_indices), pg, True
            continue

        if contributes:
            lidx = torch.arange(local.numel(), dtype=torch.int64, device=local.device) if with_indices else None
            lval = local
        else:
            lidx = torch.empty(0, dtype=torch.int64, device=local.device)
            lval = torch.empty(0, dtype=local.dtype, device=local.device)
        yield name, *mcore_hf_delta_entry(rec, place, lidx, lval, slot_cache), pg, False


def mcore_hf_shard_export(
    gen,
    records_by_name: dict[str, McoreExportRow],
    slot_cache: dict,
    with_indices: bool = True,
):
    """Convert complete local mcore shards into final HF-coordinate entries for
    the ``sharded_p2p`` checkpoint engine.

    Under ``ETP > 1`` any column-sharded (RowParallel) expert parameter is
    coalesced over ``etp_group`` so each expert emits 1 contiguous run instead
    of O(hidden_size) tiny scattered strips (preventing multi-million-slice
    planning / staging-padding explosions). ``delta_checkpoint_engine`` uses
    :func:`mcore_hf_delta_entry` directly and remains 100% collective-free.
    """
    for name, slots, dtype, counts, indices, values, pg, _is_etp in _iter_mcore_hf_shard_export(
        gen, records_by_name, slot_cache, with_indices=with_indices
    ):
        yield name, slots, dtype, counts, indices, values, pg


def _expand_grouped_slot_for_expert(
    slot_name: str,
    slot_shape: tuple[int, ...],
    expert_id: int,
    model_type: Optional[str] = None,
) -> Optional[list[tuple[str, tuple[int, ...], int]]]:
    """Return ``[(sub_name, sub_shape, elem_offset)]`` for one expert of a 3D fused MoE slot, or ``None``."""
    shape = tuple(int(d) for d in slot_shape)
    if len(shape) != 3 or model_type == "gpt_oss":
        return None
    if slot_name.endswith(".mlp.experts.gate_up_proj"):
        _e, two_i, h = shape
        assert two_i % 2 == 0, f"{slot_name}: dim 1 ({two_i}) is not 2*intermediate"
        inter = two_i // 2
        base = slot_name.removesuffix(".gate_up_proj")
        start = expert_id * two_i * h
        return [
            (f"{base}.{expert_id}.gate_proj.weight", (inter, h), start),
            (f"{base}.{expert_id}.up_proj.weight", (inter, h), start + inter * h),
        ]
    if slot_name.endswith(".mlp.experts.down_proj"):
        _e, h, inter = shape
        base = slot_name.removesuffix(".down_proj")
        return [(f"{base}.{expert_id}.down_proj.weight", (h, inter), expert_id * h * inter)]
    return None


def _is_expandable_grouped_slot(
    slot_name: str,
    slot_shape: tuple[int, ...],
    model_type: Optional[str] = None,
) -> bool:
    return (
        len(slot_shape) == 3
        and model_type != "gpt_oss"
        and (slot_name.endswith(".mlp.experts.gate_up_proj") or slot_name.endswith(".mlp.experts.down_proj"))
    )


def _build_grouped_row_expansion(
    rows: list[McoreExportRow],
    model_type: Optional[str] = None,
) -> dict[str, list[tuple[str, tuple[int, ...], str, int]]]:
    """Synchronize per-row expanded MoE sub-entries across ranks once (metadata only, O(1) tensor memory).

    Returns ``{megatron_name: [(sub_name, sub_shape, parent_slot_name, parent_elem_offset), ...]}``
    for rows carrying 3D grouped-export MoE slots, identical on every rank.
    """
    local_per_row: list[list[tuple[str, tuple[int, ...], str, int]]] = []
    has_any = False
    for row in rows:
        if isinstance(row, _FusedExportGroup):
            local_per_row.append([])
            continue
        rec = row.shard_view or row
        ge = rec.grouped_export
        row_items: list[tuple[str, tuple[int, ...], str, int]] = []
        if rec.slots:
            for sname, sshape in rec.slots:
                if _is_expandable_grouped_slot(sname, tuple(int(d) for d in sshape), model_type):
                    # ``rec.slots`` is synchronized across all ranks by ``_exchange_slot_tables``,
                    # so gating on slot metadata keeps collective participation identical even on
                    # PP stages that own no grouped MoE layers (where ``grouped_export`` is None).
                    has_any = True
                if ge is not None:
                    parts = _expand_grouped_slot_for_expert(sname, sshape, ge.expert_id, model_type)
                    if parts is not None:
                        for sub_name, sub_shape, sub_off in parts:
                            row_items.append((sub_name, sub_shape, sname, sub_off))
        local_per_row.append(row_items)

    if not has_any:
        return {}

    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        gathered: list[list[list[tuple[str, tuple[int, ...], str, int]]]] = [
            None  # type: ignore[list-item]
        ] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(gathered, local_per_row)
    else:
        gathered = [local_per_row]

    out: dict[str, list[tuple[str, tuple[int, ...], str, int]]] = {}
    seen: set[str] = set()
    for row_idx, row in enumerate(rows):
        merged: list[tuple[str, tuple[int, ...], str, int]] = []
        for rank_rows in gathered:
            for item in rank_rows[row_idx]:
                if item[0] not in seen:
                    seen.add(item[0])
                    merged.append(item)
        if merged:
            out[row.megatron_name] = merged
    return out


def _clip_runs_to_subrange(
    runs: tuple[tuple[int, int, int], ...],
    sub_start: int,
    sub_numel: int,
) -> tuple[tuple[tuple[int, int, int], ...], list[tuple[int, int]]]:
    """Clip ``(hf_elem, val_elem, n)`` runs to ``[sub_start, sub_start + sub_numel)``.

    Returns ``(rebased_runs, val_slices)`` where ``rebased_runs`` have ``hf_elem``
    relative to ``sub_start`` and ``val_elem`` rebased from 0, and ``val_slices``
    are ``(orig_val_start, length)`` slices into the parent slot's value buffer.
    """
    sub_end = sub_start + sub_numel
    out_runs: list[tuple[int, int, int]] = []
    val_slices: list[tuple[int, int]] = []
    cursor = 0
    for hf, val, n in runs:
        lo = max(hf, sub_start)
        hi = min(hf + n, sub_end)
        if lo < hi:
            length = hi - lo
            out_runs.append((lo - sub_start, cursor, length))
            val_slices.append((val + (lo - hf), length))
            cursor += length
    return tuple(out_runs), val_slices


def _slice_values(values: torch.Tensor, val_slices: list[tuple[int, int]]) -> torch.Tensor:
    if not val_slices:
        return values[:0]
    if len(val_slices) == 1:
        start, length = val_slices[0]
        return values[start : start + length]
    return torch.cat([values[s : s + length] for s, length in val_slices])


def _place_from_runs(
    runs: tuple[tuple[int, int, int], ...],
    full_shape: tuple[int, ...],
    indices: Optional[torch.Tensor],
) -> BlockPlacement | IndexedPlacement:
    if not runs:
        return IndexedPlacement(full_shape=full_shape, runs=(), indices=None)
    block = runs_to_block_placement(runs, full_shape)
    if block is not None:
        return block
    return IndexedPlacement(full_shape=full_shape, runs=runs, indices=indices)


_McoreExportEntry = tuple[
    str,
    tuple[int, ...],
    int,
    list[tuple[int, int]],
    BlockPlacement | IndexedPlacement,
]


@dataclass(slots=True)
class McoreRowPlan:
    entries: tuple[_McoreExportEntry, ...]
    etp_collective: bool


@dataclass(slots=True)
class McoreShardPlan:
    grouped_expansion: Optional[dict[str, list[tuple[str, tuple[int, ...], str, int]]]] = None
    rows: dict[str, McoreRowPlan] = field(default_factory=dict)


def compile_mcore_sparse_replay(
    rows: Sequence[McoreExportRow],
    shard_plan: McoreShardPlan,
    active_ordinals: Sequence[int],
) -> tuple[tuple[McoreExportRow, ...], dict[str, tuple[_McoreExportEntry, ...]]]:
    """Compile a rank-local sparse replay table from cold ``shard_plan`` and active HF ordinals.

    Filters ``rows`` down to Megatron rows with at least one selected HF output so
    steady-state streaming skips ``_local_shard()`` and ``mcore_hf_delta_entry()`` on
    unselected rows, while enforcing that every ETP-coalesced collective row keeps its
    original head entry (which carries ``collective_before=True``).
    """
    remaining = set(active_ordinals)
    active_rows: list[McoreExportRow] = []
    selected_entries: dict[str, tuple[_McoreExportEntry, ...]] = {}
    ordinal = 0

    for row in rows:
        name = row.megatron_name
        row_plan = shard_plan.rows[name]
        if row_plan.etp_collective and ordinal not in remaining:
            raise RuntimeError(f"{name}: ETP collective row head must remain selected in sparse replay")
        kept: list[_McoreExportEntry] = []
        for entry in row_plan.entries:
            if ordinal in remaining:
                remaining.remove(ordinal)
                kept.append(entry)
            ordinal += 1
        if kept:
            active_rows.append(row)
            selected_entries[name] = tuple(kept)

    if remaining:
        raise RuntimeError(
            f"compile_mcore_sparse_replay: {len(remaining)} active ordinals exceed cold export directory ({ordinal})"
        )

    return tuple(active_rows), selected_entries


def mcore_unified_hf_shard_export(
    gen,
    rows: Sequence[McoreExportRow],
    records_by_name: dict[str, McoreExportRow],
    slot_cache: dict,
    shard_plan: McoreShardPlan,
    *,
    with_indices: bool = True,
    meta_only: bool = False,
    model_type: Optional[str] = None,
    selected_entries: Optional[dict[str, tuple[_McoreExportEntry, ...]]] = None,
):
    """Yield unified HF-mapped ``(hf_name, local_flat, ShardSpec)`` entries for Megatron.

    Unifies Megatron's shard export with FSDP/VeOmni: every yielded entry is a
    single final HF safetensor (3D grouped-export MoE slots are expanded into
    per-expert 2D HF tensors deterministically across ranks), with rectangular
    TP/EP shards promoted to :class:`BlockPlacement` and general permutations
    carried as :class:`IndexedPlacement`. Step-2+ calls with ``with_indices=False``
    replay cached placements and value slices without allocating HF index tensors.
    """
    from verl.workers.engine.spec import index_runs_1d

    if shard_plan.grouped_expansion is None:
        if selected_entries is not None:
            raise RuntimeError("mcore_unified_hf_shard_export: sparse replay requires a populated McoreShardPlan")
        shard_plan.grouped_expansion = _build_grouped_row_expansion(rows, model_type=model_type)
    grouped_expansion = shard_plan.grouped_expansion

    meta_empty_by_dtype: dict[torch.dtype, torch.Tensor] = {}

    for src_name, slots, _dtype_name, counts, indices, values, pg, is_etp_collective in _iter_mcore_hf_shard_export(
        gen, records_by_name, slot_cache, with_indices=with_indices
    ):
        counts_list = [int(c) for c in counts.tolist()]
        val_offsets: list[int] = []
        cursor = 0
        for c in counts_list:
            val_offsets.append(cursor)
            cursor += c

        cached_row = shard_plan.rows.get(src_name)
        if cached_row is None:
            if indices is None:
                raise RuntimeError(
                    f"{src_name}: mcore_unified_hf_shard_export requires with_indices=True on first pass"
                )
            slot_runs_by_name: dict[str, tuple[tuple[int, int, int], ...]] = {}
            slot_idx_by_name: dict[str, Optional[torch.Tensor]] = {}
            slot_pos_by_name: dict[str, int] = {}
            for s_i, (sname, _sshape) in enumerate(slots):
                c = counts_list[s_i]
                slot_pos_by_name[sname] = s_i
                if c == 0:
                    slot_runs_by_name[sname] = ()
                    slot_idx_by_name[sname] = None
                    continue
                v0 = val_offsets[s_i]
                s_idx = indices[v0 : v0 + c]
                slot_runs_by_name[sname] = index_runs_1d(s_idx)
                slot_idx_by_name[sname] = s_idx

            expanded_meta = grouped_expansion.get(src_name)
            expanded_parents = {parent for _, _, parent, _ in expanded_meta} if expanded_meta else set()
            row_plan: list[_McoreExportEntry] = []

            for s_i, (sname, sshape) in enumerate(slots):
                if sname in expanded_parents:
                    continue
                shape = tuple(int(d) for d in sshape)
                runs = slot_runs_by_name[sname]
                c = counts_list[s_i]
                place = _place_from_runs(runs, shape, slot_idx_by_name[sname] if with_indices else None)
                val_slices = [(0, c)] if c > 0 else []
                row_plan.append((sname, shape, s_i, val_slices, place))

            if expanded_meta:
                for sub_name, sub_shape, parent_name, parent_off in expanded_meta:
                    s_i = slot_pos_by_name[parent_name]
                    parent_runs = slot_runs_by_name[parent_name]
                    if not parent_runs:
                        sub_runs: tuple[tuple[int, int, int], ...] = ()
                        val_slices = []
                    else:
                        sub_runs, val_slices = _clip_runs_to_subrange(parent_runs, parent_off, math.prod(sub_shape))
                    place = _place_from_runs(sub_runs, sub_shape, None)
                    row_plan.append((sub_name, sub_shape, s_i, val_slices, place))

            if is_etp_collective and not row_plan:
                raise RuntimeError(f"{src_name}: ETP-coalesced export row produced no HF entries")

            # Store index-free placements in cache so GPU index tensors are never retained across steps.
            cached_entries = tuple(
                (
                    en,
                    es,
                    si,
                    vs,
                    IndexedPlacement(full_shape=pl.full_shape, runs=pl.runs, indices=None)
                    if isinstance(pl, IndexedPlacement)
                    else pl,
                )
                for en, es, si, vs, pl in row_plan
            )
            shard_plan.rows[src_name] = McoreRowPlan(entries=cached_entries, etp_collective=bool(is_etp_collective))
            emit_entries: Sequence[_McoreExportEntry] = row_plan
        elif selected_entries is not None:
            emit_entries = selected_entries[src_name]
        else:
            emit_entries = cached_row.entries

        val_dtype = values.dtype
        for idx, (hf_name, hf_shape, s_i, val_slices, place) in enumerate(emit_entries):
            if meta_only:
                if not val_slices:
                    sub_vals = meta_empty_by_dtype.get(val_dtype)
                    if sub_vals is None:
                        sub_vals = torch.empty((0,), dtype=val_dtype, device="meta")
                        meta_empty_by_dtype[val_dtype] = sub_vals
                    contributes = False
                else:
                    sub_numel = sum(length for _s, length in val_slices)
                    sub_vals = torch.empty((sub_numel,), dtype=val_dtype, device="meta")
                    contributes = sub_numel > 0
            else:
                v0 = val_offsets[s_i]
                c = counts_list[s_i]
                slot_vals = values[v0 : v0 + c]
                sub_vals = _slice_values(slot_vals, val_slices)
                contributes = sub_vals.numel() > 0
            yield (
                hf_name,
                sub_vals,
                ShardSpec(
                    full_shape=hf_shape,
                    place=place,
                    gather_group=pg,
                    contributes=contributes,
                    collective_before=bool(is_etp_collective and idx == 0),
                ),
            )
