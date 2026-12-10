# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import torch
from tensordict import TensorDict

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.misc.py_functional import append_to_dict
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.seqlen_balancing import rearrange_micro_batches, restore_dynamic_batch


def pad_packed_inputs(
    input_ids_rmpad: torch.Tensor,
    position_ids_rmpad: torch.Tensor | None,
    pad_size: int,
    pad_value: float = 0,
):
    """Right-pad a packed ``(1, total_nnz)`` batch by ``pad_size`` tokens.

    Mirrors the padding :func:`verl.workers.engine.fsdp.utils.ulysses.ulysses_pad` applies to reach a multiple of the
    sequence-parallel size: the appended ``position_ids`` restart from 0, so the pad tokens form
    one trailing varlen segment instead of extending the last real sequence.
    """
    if pad_size <= 0:
        return input_ids_rmpad, position_ids_rmpad

    input_ids_rmpad = torch.nn.functional.pad(input_ids_rmpad, (0, pad_size), value=pad_value)
    if position_ids_rmpad is not None:
        pad_position_ids = torch.arange(
            pad_size, dtype=position_ids_rmpad.dtype, device=position_ids_rmpad.device
        ).unsqueeze(0)
        if position_ids_rmpad.dim() == 3:  # (rope_dim, 1, total_nnz) mRoPE layout
            pad_position_ids = pad_position_ids.unsqueeze(0).repeat(position_ids_rmpad.size(0), 1, 1)
        position_ids_rmpad = torch.cat((position_ids_rmpad, pad_position_ids), dim=-1)
    return input_ids_rmpad, position_ids_rmpad


def prepare_micro_batches(
    data: TensorDict,
    dp_group=None,
    num_batches_divided_by=None,
    same_micro_num_in_dp=True,
    min_num_micro_batch=None,
    use_dynamic_bsz_balance=True,
):
    """
    Prepare micro batches from data.
    """
    use_dynamic_bsz = tu.get_non_tensor_data(data=data, key="use_dynamic_bsz", default=True)
    sp_size = tu.get_non_tensor_data(data=data, key="sp_size", default=1)

    force_group_size = tu.get_non_tensor_data(data=data, key="force_group_size", default=1)

    if use_dynamic_bsz:
        assert "max_token_len_per_gpu" in data.keys(), "max_token_len_per_gpu must be set when use_dynamic_bsz is True"
        max_token_len_per_gpu = data["max_token_len_per_gpu"]
        max_token_len = max_token_len_per_gpu * sp_size
        micro_batches, batch_idx_list = rearrange_micro_batches(
            data,
            max_token_len=max_token_len,
            dp_group=dp_group,
            num_batches_divided_by=num_batches_divided_by,
            same_micro_num_in_dp=same_micro_num_in_dp,
            min_num_micro_batch=min_num_micro_batch,
            use_dynamic_bsz_balance=use_dynamic_bsz_balance,
            force_group_size=force_group_size,
        )
    else:
        total_data_size = len(data)
        micro_batch_size_per_gpu = data["micro_batch_size_per_gpu"]
        assert total_data_size % (force_group_size * micro_batch_size_per_gpu) == 0, (
            "data size must be divisible by force_group_size * micro_batch_size_per_gpu"
        )
        micro_batches = tu.chunk_tensordict(data, total_data_size // (micro_batch_size_per_gpu * force_group_size))
        batch_idx_list = None
    return micro_batches, batch_idx_list


def detach_tree(obj):
    """Strip the autograd graph from reported tensors, keeping the data.

    Every backend accumulates one per-micro-batch output entry for the whole
    mini-batch -- ``output_lst`` in the single-program engines, Megatron's
    ``forward_data_store`` (megatron/core/pipeline_parallel/schedules.py) -- and
    only consumes it in :func:`postprocess_batch_func`, long after each backward
    has run. Anything grad-attached that lands there pins that micro-batch's
    entire autograd graph, so residency grows with the micro-batch count instead
    of staying flat: under PEFT's ``enable_input_require_grads`` the checkpointed
    embedding output and its gradient buffer, and under Megatron 1F1B also the
    graph's input, which is a freshly allocated P2P receive buffer
    (p2p_communication.py::create_tensor_recv_prev).

    Gradients are unaffected: backward runs on the separately returned live loss.
    """
    if isinstance(obj, torch.Tensor):
        return obj.detach() if obj.requires_grad else obj
    if isinstance(obj, dict):
        return {k: detach_tree(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return type(obj)(detach_tree(v) for v in obj)
    return obj


def postprocess_batch_func(output_lst, indices, data: TensorDict):
    """postprocess the output of a forward_backward_batch.
    output_lst is a list of dict containing outputs for each micro-batch
    reorder entropy and outputs. Return None for other pp ranks
    only on last rank. It should be on every tp rank

    each losses_reduced contains 1. model_output, 2. loss, 3. metrics.
    """

    use_dynamic_bsz = tu.get_non_tensor_data(data=data, key="use_dynamic_bsz", default=True)
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    assert pad_mode == DatasetPadMode.NO_PADDING, "postprocess_batch_func only support NO_PADDING pad_mode"

    # losses_reduced is a list of dict containing outputs for each micro-batch
    # reorder entropy and outputs. Return None for other pp ranks
    # only on last rank. It should be on every tp rank

    # losses_reduced contains 1. model_output, 2. loss, 3. metrics.
    # We perform reverse

    model_output = {}
    losses = []
    aggregated_metrics = {}

    # model output
    for o in output_lst:
        if "model_output" in o:
            for key, val in o["model_output"].items():
                if key not in model_output:
                    model_output[key] = []
                model_output[key].append(val)

    # concat results from micro batches
    for key, val in model_output.items():
        if pad_mode == DatasetPadMode.NO_PADDING:
            tensors = [tensor for nt in val for tensor in nt.unbind()]
            model_output[key] = tu.nested_tensor_from_tensor_list(
                tensors, ragged_idx=getattr(val[0], "_ragged_idx", val[0].dim() - 1)
            )
        else:
            raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        # reverse with dynamic bsz
        if use_dynamic_bsz:
            model_output[key] = restore_dynamic_batch(model_output[key], indices)

    # loss
    for o in output_lst:
        if "loss" in o:
            losses.append(o["loss"])

    # metrics
    for o in output_lst:
        if "metrics" in o:
            metrics = o["metrics"]
            append_to_dict(aggregated_metrics, metrics)

    output = {
        "model_output": model_output,
        "loss": losses,
        "metrics": aggregated_metrics,
    }

    return output


# ---- sharded-delta HF export (backend side) --------------------------------
# The delta checkpoint engine consumes FINAL HF-coordinate deltas; everything
# backend-specific -- the weight->HF naming, the to-HF conversion, the diff and
# its snapshot -- happens here, on the backend side of the contract. The engine
# keeps only collectives, bucketing and the wire. This module holds only the
# DTensor-generic pieces both backends share; EP/converter machinery lives in
# the veomni backend's own utils.


def _prodshape(shape) -> int:
    n = 1
    for x in shape:
        n *= int(x)
    return n


def _hf_entry_identity(name, spec, place, lidx, lval):
    """Identity profile: the param IS its own single slot (weight name == HF name)
    -- translate the shard-local delta to within-param coordinates. int32
    positions: the wire is int32 anyway and the engine asserts the range."""
    from .spec import translate_flat_indices

    gidx = (translate_flat_indices(lidx, place) if lidx.numel() else lidx).to(torch.int32)
    counts = torch.zeros(1, dtype=torch.int64)
    counts[0] = int(gidx.numel())
    return [(name, tuple(spec.full_shape))], str(lval.dtype).replace("torch.", ""), counts, gidx, lval


def hf_delta_export(gen, snaps: dict, entry_fn):
    """STEADY export: wrap a raw ``(name, local_shard, spec)`` exporter into final
    HF-coordinate delta entries ``(slots, dtype_str, counts, hf_idx, hf_val,
    gather_group)`` -- diff against the pinned snapshot, refresh it, then hand the
    shard-local delta to ``entry_fn(name, spec, place, lidx, lval)``, the engine's
    per-param entry builder (FSDP: identity only; veomni adds the EP converter).
    The delta engine consumes these entries verbatim (batch -> gather -> wire); no
    spec, no placement and no conversion cross the boundary. Requires a prior seed
    pass."""
    from verl.checkpoint_engine.delta_sync.sparse_gather import shard_delta_indices

    from .spec import derive_dtensor_placement

    for name, local, spec in gen:
        local = local.detach().contiguous().view(-1)
        snap = snaps.get(name)
        assert snap is not None and snap.numel() == local.numel(), (
            f"{name}: no seed snapshot for this shard; run the seed export first"
        )
        if spec.place is not None:
            # explicit exporter override: the backend declared the whole triple
            # (hybrid geometries are not derivable from DTensor facts alone).
            place, contributes, pg = spec.place, spec.contributes, spec.gather_group
        else:
            place, contributes, pg = derive_dtensor_placement(spec)
        if contributes:
            base = snap.to(local.device, non_blocking=True)
            lidx, lval = shard_delta_indices(local, base, 0)
        else:
            # replicated param owned by another rank; empty delta keeps lockstep.
            lidx = torch.empty(0, dtype=torch.int64, device=local.device)
            lval = torch.empty(0, dtype=local.dtype, device=local.device)
        snap.copy_(local, non_blocking=True)
        yield (*entry_fn(name, spec, place, lidx, lval), pg)


def hf_shard_export(gen, entry_fn, with_indices: bool = True):
    """Convert complete local shards into final HF-coordinate sparse entries.
    ``with_indices=False`` hands contributing shards to ``entry_fn`` with
    ``lidx=None``; the entry may then return ``hf_idx=None``."""
    from .spec import derive_dtensor_placement

    for name, local, spec in gen:
        local = local.detach().contiguous().view(-1)
        if spec.place is not None:
            place, contributes, pg = spec.place, spec.contributes, spec.gather_group
        else:
            place, contributes, pg = derive_dtensor_placement(spec)
        if contributes:
            lidx = torch.arange(local.numel(), dtype=torch.int64, device=local.device) if with_indices else None
            lval = local
        else:
            lidx = torch.empty(0, dtype=torch.int64, device=local.device)
            lval = torch.empty(0, dtype=local.dtype, device=local.device)
        yield name, *entry_fn(name, spec, place, lidx, lval), pg


def prime_delta_snapshots(gen, snaps: dict, pin: bool) -> None:
    """Snapshot each rank's current shards to CPU as the steady diff base. Run
    right after the seed's full-weight sync: weights do not move during the
    sync, so the snapshots equal exactly what the rollout side received.

    ``pin`` selects pinned vs pageable host memory and is the ENGINE's call
    (``BaseEngine.delta_pin_snapshots``): pinning a whole shard set
    (cudaHostAlloc) competes with everything else that pins on the node and its
    failure surfaces as a CUDA out-of-memory; pageable costs a slower H2D on
    the diff read-back but cannot OOM the device."""
    for name, local, _spec in gen:
        local = local.detach().contiguous().view(-1)
        snap = snaps.get(name)
        if snap is None or snap.numel() != local.numel():
            snap = torch.empty_like(local, device="cpu", pin_memory=pin)
            snaps[name] = snap
        snap.copy_(local, non_blocking=True)


def hf_sparse_record_export(gen, snaps: dict, geometry_cache: dict):
    """Yield FSDP-owned sparse records without gathering or target knowledge."""

    from verl.checkpoint_engine.delta_sync.sparse_gather import shard_delta_indices

    for name, local, spec in gen:
        local = local.detach().contiguous().view(-1)
        geometry = geometry_cache.get(name)
        if geometry is None:
            continue
        snap = snaps.get(name)
        assert snap is not None and snap.numel() == local.numel(), (
            f"{name}: no seed snapshot for this shard; run the seed export first"
        )
        base = snap.to(local.device, non_blocking=True)
        lidx, lval = shard_delta_indices(local, base, 0)
        if spec.to_hf_chunk is not None or spec.hf_slots is not None:
            raise NotImplementedError("sparse record export currently requires identity HF tensors")
        if local.numel() >= 2**31:
            raise ValueError(f"{name}: rank-local sparse coordinates exceed int32")
        if local.numel() != _prodshape(geometry.local_shape):
            raise ValueError(f"{name}: sparse record geometry changed after bootstrap")
        yield (
            name,
            str(lval.dtype).removeprefix("torch."),
            geometry,
            lidx.to(torch.int32),
            lval,
        )


def hf_dense_record_export(gen, geometry_cache: dict | None = None):
    """Yield current FSDP-owned records for a gather-free bootstrap."""

    from .spec import derive_dtensor_placement, shard_geometry_from_place

    for name, local, spec in gen:
        local = local.detach().contiguous().view(-1)
        if geometry_cache is not None:
            geometry = geometry_cache.get(name)
            if geometry is None:
                continue
            if local.numel() != _prodshape(geometry.local_shape):
                raise ValueError(f"{name}: dense record geometry changed after bootstrap")
        else:
            if spec.place is not None:
                place, contributes = spec.place, bool(spec.contributes)
            else:
                place, contributes, _group = derive_dtensor_placement(spec)
            if not contributes:
                continue
            geometry = shard_geometry_from_place(spec, local.numel(), place)
        if spec.to_hf_chunk is not None or spec.hf_slots is not None:
            raise NotImplementedError("dense record export currently requires identity HF tensors")
        yield name, str(local.dtype).removeprefix("torch."), geometry, local


def prime_sparse_record_snapshots(gen, snaps: dict, pin: bool) -> dict:
    """Snapshot only records physically owned by this rank."""

    from .spec import derive_dtensor_placement, shard_geometry_from_place

    geometry_cache = {}
    for name, local, spec in gen:
        local = local.detach().contiguous().view(-1)
        if spec.place is not None:
            place, contributes = spec.place, bool(spec.contributes)
        else:
            place, contributes, _group = derive_dtensor_placement(spec)
        if not contributes:
            snaps.pop(name, None)
            continue
        if spec.to_hf_chunk is not None or spec.hf_slots is not None:
            raise NotImplementedError("sparse record export currently requires identity HF tensors")
        geometry_cache[name] = shard_geometry_from_place(spec, local.numel(), place)
        snap = snaps.get(name)
        if snap is None or snap.numel() != local.numel():
            snap = torch.empty_like(local, device="cpu", pin_memory=pin)
            snaps[name] = snap
        snap.copy_(local, non_blocking=True)
    return geometry_cache


def commit_packed_sparse_record_snapshots(packed, snaps: dict) -> None:
    """Patch CPU baselines from one published tiled-COO stream."""

    boundaries = packed.tile_offsets.index_select(0, packed.record_boundary_indices).detach().to("cpu")
    coordinates = packed.local_flat_indices.detach().to("cpu")
    values = packed.current_values.detach().to("cpu")
    for record_index, record in enumerate(packed.layout.records):
        snapshot = snaps.get(str(record.tensor_id))
        if snapshot is None:
            raise RuntimeError(f"{record.tensor_id}: sparse baseline is missing")
        start = int(boundaries[2 * record_index])
        stop = int(boundaries[2 * record_index + 1])
        if stop == start:
            continue
        record_coordinates = coordinates.narrow(0, start, stop - start).to(torch.int64)
        record_values = values.narrow(0, start, stop - start)
        if record_values.dtype != snapshot.dtype:
            raise ValueError(f"{record.tensor_id}: sparse baseline dtype differs from published values")
        snapshot.index_copy_(0, record_coordinates, record_values)
