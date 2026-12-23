# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""CheckpointEngine integration for vLLM's native WeightTransferEngine backends."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Mapping
from functools import cached_property, lru_cache
from typing import Any

import ray
import torch

from verl.checkpoint_engine.base import CheckpointEngine, CheckpointEngineRegistry
from verl.utils.distributed.net_utils import get_free_port

try:
    from vllm.distributed.weight_transfer.base import WeightSource as _WeightSourceBase
    from vllm.distributed.weight_transfer.base import _dtensor_layout as _vllm_dtensor_layout
except ImportError:
    _WeightSourceBase = object
    _vllm_dtensor_layout = None

VLLM_NATIVE_BACKENDS: dict[str, str] = {
    "vllm_ipc": "ipc",
    "vllm_nccl": "nccl",
    "vllm_sparse_nccl": "sparse_nccl",
    "vllm_sharded_rdt": "sharded_rdt",
    "vllm_nccl_m2n": "nccl_m2n",
}

_SPARSE_MAX_ENTRY_ELEMS = 64 << 20
_SPARSE_INDEX_LIMIT = 1 << 31
logger = logging.getLogger(__name__)


def _large_expert_layout(name: str, shape: tuple[int, ...], dtype: torch.dtype, hf_config: Any):
    """vLLM requires int32 positions. Use the same 2-D Linear names as sharded_p2p."""
    from verl.checkpoint_engine.sharded_p2p_layout import expand_fused_moe_entry

    model_type = getattr(hf_config, "model_type", None)
    hidden = getattr(getattr(hf_config, "text_config", hf_config), "hidden_size", None)
    gate_up = name.endswith(".mlp.experts.gate_up_proj")
    if len(shape) != 3 or not (gate_up or name.endswith(".mlp.experts.down_proj")) or model_type == "gpt_oss":
        raise ValueError(f"{name}: vLLM sparse_nccl requires int32 positions; cannot split shape {shape}")
    if hidden not in shape[1:]:
        raise ValueError(f"{name}: cannot identify hidden axis of {shape} with hidden_size={hidden}")
    transpose = shape[2 if gate_up else 1] != hidden
    canonical = (shape[0], shape[2], shape[1]) if transpose else shape
    parts = expand_fused_moe_entry(name, canonical, dtype, model_type)
    if parts[0].numel >= _SPARSE_INDEX_LIMIT:
        raise ValueError(f"{name}: even a single expert projection exceeds the int32 position limit")
    return parts, transpose


def _split_large_expert_delta(
    parts, transpose: bool, shape: tuple[int, ...], indices: torch.Tensor, values: torch.Tensor
) -> Iterator[tuple[str, tuple[int, ...], torch.Tensor, torch.Tensor]]:
    """Map sparse checkpoint coordinates to uniform expert projections without densifying."""
    if indices.dtype != torch.int64:
        raise ValueError("large expert positions must be int64 before rebasing")
    if transpose:
        rows, cols = shape[1:]
        expert, offset = indices // (rows * cols), indices % (rows * cols)
        indices = expert * (rows * cols) + (offset % cols) * rows + offset // cols
    size = parts[0].numel
    groups = indices // size
    # Transposed gate/up columns can interleave within every original row.
    if transpose and len(parts) > shape[0]:
        order = groups.argsort(stable=True)
        groups, indices, values = groups[order], indices[order], values[order]
    ids, counts = torch.unique_consecutive(groups, return_counts=True)
    start = 0
    for part_id, count in zip(ids.tolist(), counts.tolist(), strict=True):
        if not 0 <= part_id < len(parts):
            raise ValueError(f"expert projection index {part_id} outside shape {shape}")
        part = parts[part_id]
        end = start + count
        yield part.name, part.shape, (indices[start:end] - part.src_elem_offset).int(), values[start:end]
        start = end


def resolve_vllm_weight_transfer_backend(
    checkpoint_backend: str | None,
    engine_kwargs: Mapping[str, Any] | None = None,
    *,
    allow_delta_sharded: bool = False,
) -> str | None:
    """Resolve vLLM's weight_transfer_config backend from checkpoint_engine and engine_kwargs."""
    if checkpoint_backend == "delta_sharded" and not allow_delta_sharded:
        raise ValueError(
            "checkpoint_engine.backend='delta_sharded' is no longer used with vLLM; "
            "use checkpoint_engine.backend='vllm_sparse_nccl' instead."
        )
    wtc = (engine_kwargs or {}).get("weight_transfer_config")
    if wtc is not None and not isinstance(wtc, Mapping):
        raise TypeError("rollout.engine_kwargs.vllm.weight_transfer_config must be a mapping")
    configured = wtc.get("backend") if wtc is not None else None
    expected = VLLM_NATIVE_BACKENDS.get(checkpoint_backend or "")
    if expected is not None and configured not in (None, expected):
        raise ValueError(
            f"checkpoint_engine.backend={checkpoint_backend!r} requires vLLM weight_transfer_config "
            f"backend={expected!r}, got {configured!r}"
        )
    return expected or configured


class VerlRayVLLMWeightSyncClient:
    """Structural VLLMWeightSyncClient fanning out to one or more vLLMHttpServer Ray actors."""

    def __init__(
        self, server_handles: list[Any], replica_world_sizes: list[int], *, settle_on_error: bool = True
    ) -> None:
        if not server_handles or len(server_handles) != len(replica_world_sizes):
            raise ValueError("server_handles and replica_world_sizes must be non-empty and have matching lengths")
        self.server_handles = list(server_handles)
        self.replica_world_sizes = [int(ws) for ws in replica_world_sizes]
        self._settle_on_error = settle_on_error
        self._rpc_error: Exception | None = None

    @property
    def total_workers(self) -> int:
        return sum(self.replica_world_sizes)

    def _wait_for_all(self, refs) -> None:
        """Wait for successful fanout; settle failures only for delta recovery."""
        if self._rpc_error is not None:
            raise RuntimeError(
                "Native weight-transfer RPC failed; remote state is uncertain. "
                "Recreate the workers and checkpoint manager before syncing."
            ) from self._rpc_error
        if not self._settle_on_error:
            try:
                ray.get(list(refs))
            except Exception as exc:
                # Return the first failure without permitting another fanout to
                # overlap peers that may still be running.
                self._rpc_error = exc
                logger.exception(
                    "Native weight-transfer RPC failed; other calls may still be active. "
                    "Recreate the workers and checkpoint manager before syncing."
                )
                raise
            return
        pending = []
        error = None

        def record_error(exc: Exception) -> None:
            nonlocal error
            if error is None:
                error = exc
                logger.error(
                    "Native weight-transfer RPC failed; waiting for all submitted RPCs to settle with no deadline. "
                    "If this wait stalls, recreate the affected workers and checkpoint manager.",
                    exc_info=(type(exc), exc, exc.__traceback__),
                )

        try:
            for ref in refs:
                pending.append(ref)
        except Exception as exc:
            record_error(exc)
        try:
            # Batch get reports any ready failure without waiting for an
            # earlier, pending reference. Logging must not wait for that peer.
            ray.get(pending)
        except Exception as exc:
            record_error(exc)
            for ref in pending:
                try:
                    # The batch error does not establish sibling settlement.
                    # Retrieve every outcome before allowing the caller to retry.
                    ray.get([ref])
                except Exception as exc:
                    record_error(exc)
        if error is not None:
            raise error

    def _fanout(self, method: str, *args: Any) -> None:
        self._wait_for_all(getattr(h, method).remote(*args) for h in self.server_handles)

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        if "rank_offset" in init_info:
            offset = int(init_info["rank_offset"])
            payloads = []
            for ws in self.replica_world_sizes:
                payloads.append({**init_info, "rank_offset": offset})
                offset += ws
        elif "num_consumers" in init_info and len(self.server_handles) > 1:
            if len(set(self.replica_world_sizes)) != 1:
                raise ValueError(
                    f"vllm_sharded_rdt requires uniform world sizes across replicas; got {self.replica_world_sizes}"
                )
            n = len(self.server_handles)
            payloads = [{**init_info, "replica_rank": i, "num_replicas": n} for i in range(n)]
        else:
            return self._fanout("init_weight_transfer_engine", init_info)
        self._wait_for_all(
            h.init_weight_transfer_engine.remote(p) for h, p in zip(self.server_handles, payloads, strict=True)
        )

    def shutdown_weight_transfer_engine(self) -> None:
        self._fanout("shutdown_weight_transfer_engine")

    def start_weight_update(self) -> None:
        self._fanout("start_weight_update")

    def update_weights(self, update_info: dict[str, Any] | list[dict[str, Any]]) -> None:
        self._fanout("update_weights", update_info)

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        self._fanout("finish_weight_update", weight_version)


def _iter_engine_params(engine: Any, *, shards: bool = False, layered_summon: bool = False):
    params, peft_config = (
        engine.get_per_tensor_param_shard()
        if shards
        else engine.get_per_tensor_param(layered_summon=layered_summon, base_sync_done=True)
    )
    if peft_config is not None:
        raise NotImplementedError(
            "vLLM native weight transfer does not support unmerged LoRA adapters; "
            "set actor_rollout_ref.model.lora.merge=True or checkpoint_engine.backend='naive'."
        )
    return iter(params)


def _shard_spec_layout(spec: Any, trainer_world_size: int) -> tuple[dict[str, Any], tuple[int, ...]]:
    """Map a verl ShardSpec to vLLM ParamMeta layout kwargs and this rank's local tensor shape."""
    from vllm.distributed.weight_transfer.base import Replicate, Shard

    full_shape = tuple(int(d) for d in spec.full_shape)
    if spec.mesh is None or not spec.placements:
        return {"owners": tuple(range(trainer_world_size))}, full_shape

    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
    from torch.distributed.tensor.placement_types import Replicate as TorchReplicate
    from torch.distributed.tensor.placement_types import Shard as TorchShard

    owners = tuple(int(r) for r in spec.mesh.mesh.reshape(-1).tolist())
    mesh_shape = tuple(int(d) for d in spec.mesh.shape)
    vllm_placements = []
    for p in spec.placements:
        if isinstance(p, TorchShard):
            vllm_placements.append(Shard(p.dim))
        elif isinstance(p, TorchReplicate):
            vllm_placements.append(Replicate())
        else:
            raise TypeError(f"Unsupported DTensor placement for vllm_nccl_m2n: {p!r}")
    local_shape, _ = compute_local_shape_and_global_offset(full_shape, spec.mesh, spec.placements)
    extra: dict[str, Any] = {
        "owners": owners,
        "mesh_shape": mesh_shape,
        "placements": None if all(isinstance(p, Replicate) for p in vllm_placements) else tuple(vllm_placements),
    }
    return extra, tuple(int(d) for d in local_shape)


class VerlEngineWeightSource(_WeightSourceBase):
    """WeightSource adapter over a verl training engine's HF parameter export."""

    def __init__(
        self, engine: Any, *, layered_summon: bool = False, use_local_shards: bool = False, trainer_world_size: int = 1
    ) -> None:
        self._engine = engine
        self._layered_summon = layered_summon
        self._use_local_shards = use_local_shards
        self._trainer_world_size = trainer_world_size

    @cached_property
    def metadata(self) -> list[Any]:
        from vllm.distributed.weight_transfer.base import ParamMeta

        if not self._use_local_shards:
            return [
                ParamMeta(name, t.dtype, tuple(t.shape))
                for name, t in _iter_engine_params(self._engine, layered_summon=self._layered_summon)
            ]
        all_ranks = tuple(range(self._trainer_world_size))
        metas = []
        for entry in _iter_engine_params(self._engine, shards=True):
            if len(entry) == 3:
                name, local_tensor, spec = entry
                extra, _ = _shard_spec_layout(spec, self._trainer_world_size)
                metas.append(ParamMeta(name, local_tensor.dtype, tuple(int(d) for d in spec.full_shape), **extra))
            else:
                name, p = entry
                layout = _vllm_dtensor_layout(p) if _vllm_dtensor_layout is not None else None
                extra = (
                    {"owners": all_ranks}
                    if layout is None
                    else {"owners": layout[0], "mesh_shape": layout[1], "placements": layout[2]}
                )
                metas.append(ParamMeta(name, p.dtype, tuple(p.shape), **extra))
        return metas

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        return _iter_engine_params(self._engine, layered_summon=self._layered_summon)

    def iter_local(self) -> Iterator[tuple[str, torch.Tensor]]:
        for entry in _iter_engine_params(self._engine, shards=True):
            if len(entry) == 3:
                name, local_tensor, spec = entry
                _, local_shape = _shard_spec_layout(spec, self._trainer_world_size)
                yield name, local_tensor.reshape(local_shape).contiguous()
            else:
                name, p = entry
                layout = _vllm_dtensor_layout(p) if _vllm_dtensor_layout is not None else None
                yield name, p if layout is None else (p.full_tensor() if layout[2] is None else p.to_local())


def _dist_rank_world() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


def _broadcast_rendezvous_endpoint(rank: int) -> tuple[str, int]:
    endpoint: list[Any] = [None]
    if rank == 0:
        ip = ray.util.get_node_ip_address().strip("[]")
        endpoint[0] = (ip, int(get_free_port(ip)[0]))
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(endpoint, src=0)
    return endpoint[0]


def _build_trainer_init_info(
    backend: str,
    *,
    rank: int,
    trainer_world_size: int,
    client: VerlRayVLLMWeightSyncClient,
    bucket_size: int,
    trainer_kwargs: dict[str, Any],
) -> Any:
    kw = dict(trainer_kwargs)
    if backend == "ipc":
        from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo

        return IPCTrainerInitInfo(rank=rank, **{"packed": True, "packed_buffer_size_bytes": bucket_size, **kw})
    if backend == "nccl":
        from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo

        addr, port = _broadcast_rendezvous_endpoint(rank)
        defaults = {"packed": True, "packed_buffer_size_bytes": bucket_size, "packed_num_buffers": 2}
        return NCCLTrainerInitInfo(
            master_address=addr, master_port=port, world_size=1 + client.total_workers, rank=rank, **{**defaults, **kw}
        )
    if backend == "sparse_nccl":
        from vllm.distributed.weight_transfer.sparse_nccl_engine import SparseNCCLTrainerInitInfo

        addr, port = _broadcast_rendezvous_endpoint(rank)
        return SparseNCCLTrainerInitInfo(
            master_address=addr, master_port=port, world_size=1 + client.total_workers, rank=rank
        )
    if backend == "sharded_rdt":
        from vllm.distributed.weight_transfer.sharded_rdt_trainer import ShardedRDTTrainerInitInfo

        defaults = {
            "workers_per_replica": client.replica_world_sizes[0] if len(set(client.replica_world_sizes)) == 1 else 0,
            "trainer_actor_namespace": ray.get_runtime_context().namespace if ray.is_initialized() else None,
        }
        return ShardedRDTTrainerInitInfo(rank=rank, num_consumers=client.total_workers, **{**defaults, **kw})
    if backend == "nccl_m2n":
        from vllm.distributed.weight_transfer.m2n_trainer import M2NTrainerInitInfo

        addr, port = _broadcast_rendezvous_endpoint(rank)
        if kw.get("dst_mesh_dims") is not None:
            kw["dst_mesh_dims"] = tuple(kw["dst_mesh_dims"])
        return M2NTrainerInitInfo(
            master_address=addr,
            master_port=port,
            world_size=trainer_world_size + client.total_workers,
            num_trainer_ranks=trainer_world_size,
            rank=rank,
            **kw,
        )
    raise ValueError(f"Unsupported vLLM native weight transfer backend: {backend!r}")


class VLLMWeightTransferCheckpointEngine(CheckpointEngine):
    """CheckpointEngine delegating transport and reload directly to vLLM's native WeightTransferEngine."""

    is_vllm_native = True
    requires_engine = True
    is_colocated = False
    vllm_backend: str = ""

    def __init__(
        self,
        bucket_size: int,
        is_master: bool = False,
        rebuild_group: bool = False,
        layered_summon: bool = False,
        rollout_dtype: torch.dtype | str = torch.bfloat16,
        batch_gather: int = 32,
        skip_seed: bool = False,
        **trainer_kwargs: Any,
    ) -> None:
        self.bucket_size = int(bucket_size)
        self.is_master = is_master
        self.rebuild_group = rebuild_group
        self.layered_summon = layered_summon
        self.rollout_dtype = getattr(torch, rollout_dtype) if isinstance(rollout_dtype, str) else rollout_dtype
        self.batch_gather = int(batch_gather)
        self.skip_seed = bool(skip_seed)
        self.trainer_kwargs = dict(trainer_kwargs)
        self._client: VerlRayVLLMWeightSyncClient | None = None
        self._target_sig: tuple[tuple[Any, int], ...] | None = None
        self._trainer_engine: Any = None
        self._native_state_error: Exception | None = None
        self._sparse_update_active = False
        self._weight_source: VerlEngineWeightSource | None = None
        self._shard_seeded = False

    def prepare(self) -> dict[str, Any]:
        return {}

    @classmethod
    def build_topology(cls, actor_wg_world_size: int, rollout_world_size: int, metadata: list[dict]):
        return {}, {}

    def init_process_group(self, **kwargs: Any) -> None:
        pass

    def configure_targets(self, server_handles: list[Any], replica_world_sizes: list[int]) -> None:
        """Bind target vLLM server actors; re-initializes if the replica set changed."""
        self._check_native_state()
        sig = tuple(
            (h._ray_actor_id.hex() if hasattr(getattr(h, "_ray_actor_id", None), "hex") else id(h), int(w))
            for h, w in zip(server_handles, replica_world_sizes, strict=True)
        )
        if sig == self._target_sig and self._client is not None:
            return
        self._shutdown_trainer_engine()
        self._client = VerlRayVLLMWeightSyncClient(
            server_handles, replica_world_sizes, settle_on_error=self.uses_delta_snapshots
        )
        self._target_sig = sig

    def _check_native_state(self) -> None:
        if self._sparse_update_active:
            raise RuntimeError(
                "Native sparse update session did not finish. "
                "Recreate the workers and checkpoint manager before syncing."
            )
        if self._native_state_error is not None:
            raise RuntimeError(
                "Native weight-transfer initialization, update or cleanup failed. "
                "Recreate the workers and checkpoint manager before syncing."
            ) from self._native_state_error

    def _shutdown_trainer_engine(self) -> None:
        self._check_native_state()
        if self._trainer_engine is None:
            return
        rank, _ = _dist_rank_world()
        try:
            self._trainer_engine.shutdown()
            if rank == 0 and self._client is not None:
                self._client.shutdown_weight_transfer_engine()
        except Exception as exc:
            # Cleanup may have partly closed local or remote native state.
            # Retain ownership and refuse reuse: another reset must not report
            # success just because the trainer reference was discarded.
            self._native_state_error = exc
            raise
        self._trainer_engine = None

    def finalize(self) -> None:
        if self.rebuild_group:
            self._shutdown_trainer_engine()

    def reset_delta_state(self) -> None:
        if self.vllm_backend == "sparse_nccl":
            self._shard_seeded = False
            # skip_seed only establishes the initial baseline. It cannot repair
            # a partially applied update, even when trainer weights have reverted.
            self.skip_seed = False
            self._shutdown_trainer_engine()

    def _ensure_trainer_engine(self, engine: Any) -> Any:
        self._check_native_state()
        if self._trainer_engine is not None:
            return self._trainer_engine
        if self._client is None:
            raise RuntimeError("configure_targets() must be called before send_weights()")

        from vllm.distributed.weight_transfer import WeightTransferTrainerFactory

        rank, world_size = _dist_rank_world()
        source = None
        if self.vllm_backend != "sparse_nccl":
            if self._weight_source is None or self._weight_source._engine is not engine:
                self._weight_source = VerlEngineWeightSource(
                    engine,
                    layered_summon=self.layered_summon,
                    use_local_shards=(self.vllm_backend == "nccl_m2n"),
                    trainer_world_size=world_size,
                )
            source = self._weight_source
        init_info = _build_trainer_init_info(
            self.vllm_backend,
            rank=rank,
            trainer_world_size=world_size,
            client=self._client,
            bucket_size=self.bucket_size,
            trainer_kwargs=self.trainer_kwargs,
        )
        try:
            self._trainer_engine = WeightTransferTrainerFactory.trainer_init(
                init_info=init_info, client=self._client, source=source
            )
        except Exception as exc:
            # The factory may have initialized remote state without returning
            # a trainer object to own its cleanup. A reset cannot certify it.
            self._native_state_error = exc
            raise
        return self._trainer_engine

    def _send_sparse_weights(self, engine: Any, trainer_engine: Any) -> dict[str, float] | None:
        from vllm.distributed.weight_transfer.sparse_nccl_engine import SparseWeightPatch

        from verl.checkpoint_engine.delta_checkpoint_engine import _GatherQueue

        assert self._client is not None
        is_sender = _dist_rank_world()[0] == 0
        pending: list[Any] = []
        pending_bytes = flushes = changed_elems = total_elems = wire_bytes = 0
        started = False
        hf_config = getattr(getattr(engine, "model_config", None), "hf_config", None)

        def _push(name: str, shape: tuple[int, ...], indices: torch.Tensor, values: torch.Tensor) -> None:
            nonlocal pending_bytes, flushes, changed_elems, wire_bytes, started
            n = int(indices.numel())
            if n == 0:
                return
            changed_elems += n
            eb = torch.int32.itemsize + values.element_size()
            wire_bytes += n * eb
            for s in range(0, n, _SPARSE_MAX_ENTRY_ELEMS):
                e = min(s + _SPARSE_MAX_ENTRY_ELEMS, n)
                pb = (e - s) * eb
                if not started:
                    # A failed start fanout can already have opened a session
                    # on some workers. vLLM exposes no abort here, and shutdown
                    # refuses an active update; finish would commit partial data.
                    self._sparse_update_active = True
                    self._client.start_weight_update()
                    started = True
                if pending and pending_bytes + pb > self.bucket_size:
                    trainer_engine.send_weight_chunk(pending)
                    pending.clear()
                    pending_bytes = 0
                    flushes += 1
                pending.append(SparseWeightPatch(name=name, indices=indices[s:e], values=values[s:e], full_shape=shape))
                pending_bytes += pb

        def _seed(name: str, tensor: torch.Tensor) -> None:
            flat = tensor.contiguous().view(-1)
            for s in range(0, flat.numel(), _SPARSE_MAX_ENTRY_ELEMS):
                e = min(s + _SPARSE_MAX_ENTRY_ELEMS, flat.numel())
                _push(name, tuple(tensor.shape), torch.arange(s, e, dtype=torch.int32, device=flat.device), flat[s:e])

        if not self._shard_seeded:
            if not self.skip_seed:
                for name, tensor in _iter_engine_params(engine, layered_summon=self.layered_summon):
                    tensor = tensor.detach()
                    if not tensor.is_floating_point():
                        continue
                    if tensor.dtype != self.rollout_dtype:
                        tensor = tensor.to(self.rollout_dtype)
                    if not is_sender:
                        del tensor
                        continue
                    total_elems += tensor.numel()
                    if tensor.numel() < _SPARSE_INDEX_LIMIT:
                        _seed(name, tensor)
                    else:
                        parts, transpose = _large_expert_layout(name, tuple(tensor.shape), tensor.dtype, hf_config)
                        canonical = tensor.transpose(1, 2) if transpose else tensor
                        # Keep copies bounded to one projection, even for transposed checkpoints.
                        for part in parts:
                            expert, offset = divmod(part.src_elem_offset, canonical[0].numel())
                            row = offset // part.shape[1]
                            _seed(part.name, canonical[expert, row : row + part.shape[0]])
            engine.prime_delta_snapshots()
            self._shard_seeded = True
        else:
            weights, _ = engine.get_per_tensor_param_delta_shard()

            # Consecutive per-expert rows share the same stacked slot. Expand
            # its names once per layer, not once per expert.
            @lru_cache(maxsize=4)
            def _layout(name, shape, dtype):
                return _large_expert_layout(name, shape, dtype, hf_config)

            def _consume(name, _dtype_str, full_shape, full_numel, aidx, aval):
                nonlocal total_elems
                total_elems += int(full_numel)
                if aidx is not None and aval is not None and aidx.numel() > 0:
                    if full_numel < _SPARSE_INDEX_LIMIT:
                        _push(name, tuple(full_shape), aidx.contiguous().int(), aval.contiguous())
                    else:
                        parts, transpose = _layout(name, tuple(full_shape), aval.dtype)
                        for patch in _split_large_expert_delta(parts, transpose, full_shape, aidx, aval):
                            _push(*patch)

            gq = _GatherQueue(self.batch_gather, self.bucket_size, is_sender, _consume)
            for slots, dtype_str, counts, hf_idx, hf_val, pg in weights:
                gq.put(pg, slots, dtype_str, counts, hf_idx, hf_val)
            gq.flush_all()

        if not is_sender:
            return None
        if pending:
            trainer_engine.send_weight_chunk(pending)
            flushes += 1
        if started:
            self._client.finish_weight_update()
            self._sparse_update_active = False
        if not total_elems:
            return None
        return {
            "checkpoint_engine/changed_ratio": changed_elems / total_elems,
            "checkpoint_engine/changed_elems": float(changed_elems),
            "checkpoint_engine/payload_mbytes": wire_bytes / (1 << 20),
            "checkpoint_engine/flushes": float(flushes),
        }

    async def send_weights(self, engine: Any, global_steps: int | None = None) -> dict[str, float] | None:
        t0 = time.perf_counter()
        trainer_engine = self._ensure_trainer_engine(engine)
        if self.vllm_backend == "sparse_nccl":
            return self._send_sparse_weights(engine, trainer_engine)
        try:
            trainer_engine.send_weights()
        except Exception as exc:
            # Non-sparse native errors can return while another RPC is active.
            # Retain the trainer and reject reconfiguration, sends and teardown.
            self._native_state_error = exc
            raise
        return {"checkpoint_engine/sync_time_s": time.perf_counter() - t0} if self.is_master else None

    async def receive_weights(self, global_steps: int | None = None):
        raise NotImplementedError("vLLM native weight transfer delivers weights directly to vLLM workers")


for _ce_name, _wt_name in VLLM_NATIVE_BACKENDS.items():
    CheckpointEngineRegistry.register(_ce_name)(
        type(
            f"VLLM{_wt_name.upper()}CheckpointEngine",
            (VLLMWeightTransferCheckpointEngine,),
            {
                "vllm_backend": _wt_name,
                "is_colocated": _wt_name == "ipc",
                "uses_delta_snapshots": _wt_name == "sparse_nccl",
            },
        )
    )
