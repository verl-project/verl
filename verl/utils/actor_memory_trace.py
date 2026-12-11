# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in actor allocator history, tensor ownership and phase timelines.

The native snapshot covers this process's caching allocator, not all device HBM.
Actor/reference may share that process; both engines are inventoried. CPU tensor
values are never copied, and inventory records never retain tensors. Detailed
capture is confined to the first requested actor updates; subsequent updates
only record counters/peaks. No device synchronization is introduced by default.
"""

from __future__ import annotations

import bisect
import contextlib
import json
import os
import pickle
import re
import socket
import sys
import time
import weakref
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

import torch

_ENGINES: list[tuple[weakref.ReferenceType, str]] = []


def register_memory_engine(engine, role: str) -> None:
    if not os.environ.get("VERL_ACTOR_MEMORY_TRACE_DIR"):
        return
    if not any(ref() is engine for ref, _ in _ENGINES):
        _ENGINES.append((weakref.ref(engine), role))


def _local(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def tensor_metadata(tensor, name: str, role: str, kind: str) -> dict:
    global_shape = list(tensor.shape) if not getattr(tensor, "is_nested", False) else None
    local = _local(tensor)
    nested = bool(getattr(local, "is_nested", False))
    offsets = None
    if nested:
        off = local.offsets()
        if off.device.type == "cpu":
            offsets = off.tolist()
        local = local.values()
    row = {
        "name": name,
        "role": role,
        "kind": kind,
        "global_shape": global_shape,
        "local_shape": list(local.shape),
        "dtype": str(local.dtype),
        "device": str(local.device),
        "numel": local.numel(),
        "logical_bytes": local.numel() * local.element_size(),
        "is_nested": nested,
        "requires_grad": tensor.requires_grad,
    }
    if offsets is not None:
        row["nested_offsets"] = offsets
    if hasattr(tensor, "placements"):
        row["placements"] = [str(p) for p in tensor.placements]
        row["mesh_shape"] = list(tensor.device_mesh.shape)
        row["mesh_dim_names"] = list(tensor.device_mesh.mesh_dim_names or ())
    if local.device.type != "meta":
        storage = local.untyped_storage()
        size = storage.nbytes()
        row.update(
            storage_address=storage.data_ptr(),
            storage_bytes=size,
            storage_offset=local.storage_offset(),
            stride=list(local.stride()),
            data_address=local.data_ptr() if size else 0,
        )
        if local.device.type == "cpu":
            row["pinned"] = bool(local.is_pinned())
    return row


def _walk_tensors(value, path, names, seen=None):
    if isinstance(value, torch.Tensor):
        yield path, value
        return
    if seen is None:
        seen = set()
    if id(value) in seen:
        return
    if isinstance(value, Mapping):
        seen.add(id(value))
        for key, item in value.items():
            label = names.get(id(key), f"parameter_id_{id(key):x}") if isinstance(key, torch.Tensor) else str(key)
            yield from _walk_tensors(item, f"{path}.{label}", names, seen)
    elif isinstance(value, list | tuple):
        seen.add(id(value))
        for index, item in enumerate(value):
            yield from _walk_tensors(item, f"{path}.{index}", names, seen)


def inventory_engines(extra_engine=None):
    engines = [(ref(), role) for ref, role in _ENGINES if ref() is not None]
    if extra_engine is not None and not any(e is extra_engine for e, _ in engines):
        engines.append((extra_engine, "actor"))
    rows, optimizers, errors = [], {}, []
    for engine, role in engines:
        module = getattr(engine, "module", None)
        if module is None:
            continue
        names = {id(p): name for name, p in module.named_parameters()}
        for name, param in module.named_parameters():
            try:
                rows.append(tensor_metadata(param, name, role, "parameter"))
                if param.grad is not None:
                    rows.append(tensor_metadata(param.grad, name + ".grad", role, "gradient"))
            except Exception as exc:
                errors.append({"role": role, "name": name, "error": str(exc)})
        for name, value in module.named_buffers():
            try:
                rows.append(tensor_metadata(value, name, role, "buffer"))
            except Exception as exc:
                errors.append({"role": role, "name": name, "error": str(exc)})
        opt = getattr(engine, "optimizer", None)
        if opt is None:
            continue
        metadata = {"class": type(opt).__module__ + "." + type(opt).__name__}
        for field in [
            "mem_fraction_static",
            "param_prefetch",
            "chunk_numel",
            "resident_states_ratio",
            "_prefetch_budget_ratio",
            "_prefetch_batches",
            "_prefetch_numel",
            "_extra_state_slots",
            "byte_param",
            "state_keys",
            "swap_state_keys",
        ]:
            value = getattr(opt, field, None)
            if isinstance(value, str | bool | int | float | list | tuple | set):
                metadata[field] = sorted(value) if isinstance(value, set) else value
        metadata["param_groups"] = [{k: v for k, v in group.items() if k != "params"} for group in opt.param_groups]
        optimizers[role] = metadata
        for field in ["state", "param_to_cpu_states_map", "param_to_device_states_map", "param_to_device_buffer"]:
            for path, tensor in _walk_tensors(getattr(opt, field, {}), field, names):
                try:
                    kind = "optimizer_parameter_alias" if id(tensor) in names else "optimizer_state"
                    rows.append(tensor_metadata(tensor, path, role, kind))
                except Exception as exc:
                    errors.append({"role": role, "name": path, "error": str(exc)})
    union = {}
    logical_by_category = defaultdict(int)
    for row in rows:
        logical_by_category[f"{row['role']}/{row['kind']}/{row['device']}"] += row["logical_bytes"]
        if row.get("storage_bytes", 0):
            union[(row["device"], row["storage_address"])] = row["storage_bytes"]
    storage_by_device = defaultdict(int)
    for (device, _), size in union.items():
        storage_by_device[device] += size
    return {
        "tensors": rows,
        "optimizers": optimizers,
        "errors": errors,
        "unique_known_storage_bytes_by_device": dict(storage_by_device),
        "logical_bytes_by_category_nonadditive": dict(logical_by_category),
    }


def allocation_ownership(snapshot, inventory):
    """Join tensor pointers to allocator blocks; each block is counted once."""
    blocks, lookup = [], defaultdict(list)
    for segment in snapshot.get("segments", []):
        device = segment.get("device", 0)
        address = segment["address"]
        for raw in segment.get("blocks", []):
            current = raw.get("address", address)
            block = {
                "device": device,
                "address": current,
                "size": raw["size"],
                "requested_size": raw.get("requested_size"),
                "state": raw["state"],
                "owners": [],
                "frames": raw.get("frames", []),
            }
            blocks.append(block)
            lookup[device].append(block)
            address = current + raw["size"]
    for group in lookup.values():
        group.sort(key=lambda b: b["address"])
    starts = {device: [b["address"] for b in group] for device, group in lookup.items()}
    for tensor in inventory["tensors"]:
        device_name = tensor.get("device", "")
        if device_name.split(":", 1)[0] in {"cpu", "meta"} or not tensor.get("storage_bytes"):
            continue
        device = int(device_name.split(":")[1]) if ":" in device_name else 0
        group = lookup.get(device, [])
        pointer = tensor.get("data_address") or tensor["storage_address"]
        index = bisect.bisect_right(starts.get(device, []), pointer) - 1
        if index >= 0:
            block = group[index]
            if pointer < block["address"] + block["size"]:
                block["owners"].append({"role": tensor["role"], "kind": tensor["kind"], "name": tensor["name"]})
    totals = defaultdict(int)
    for block in blocks:
        labels = sorted({f"{o['role']}/{o['kind']}" for o in block["owners"]})
        label = "+".join(labels) if labels else "unattributed"
        totals[f"device{block['device']}/{block['state']}/{label}"] += block["size"]
    return {
        "blocks": blocks,
        "bytes_by_block_ownership": dict(totals),
        "note": "Logical tensor totals overlap; block totals are disjoint. Unattributed blocks include activations, workspace and allocator bookkeeping.",  # noqa: E501
    }


def actor_memory_capture(engine):
    directory = os.environ.get("VERL_ACTOR_MEMORY_TRACE_DIR")
    if not directory or getattr(engine, "_actor_memory_trace", None) is not None:
        return contextlib.nullcontext()
    if getattr(getattr(engine, "model_config", None), "model_type", "language_model") != "language_model":
        return contextlib.nullcontext()
    if getattr(getattr(engine, "engine_config", None), "forward_only", False):
        return contextlib.nullcontext()
    count = getattr(engine, "_actor_memory_update_count", 0) + 1
    engine._actor_memory_update_count = count
    detailed = count <= int(os.environ.get("VERL_ACTOR_MEMORY_TRACE_UPDATES", "1"))
    return ActorMemoryTrace(engine, Path(directory), count, detailed)


class ActorMemoryTrace:
    def __init__(self, engine, directory, update, detailed, api=None):
        self.engine = engine
        self.update = update
        self.detailed = detailed
        if api is None:
            from verl.utils.distributed.device import get_torch_device

            api = get_torch_device()
        self.api = api
        self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self.directory = Path(directory) / f"rank{self.rank:03d}-pid{os.getpid()}" / f"update{update:03d}"
        self.phase = "entry"
        self.sequence = 0
        self.mini_batch = 0
        self.micro_batch = None
        self.handles = []
        self.capture_errors = []
        self.max_entries = int(os.environ.get("VERL_ACTOR_MEMORY_TRACE_MAX_ENTRIES", "1000000"))
        self.sync_snapshots = os.environ.get("VERL_ACTOR_MEMORY_TRACE_SYNC", "0") == "1"

    def counters(self):
        return {
            "allocated_bytes": self.api.memory_allocated(),
            "reserved_bytes": self.api.memory_reserved(),
            "peak_allocated_bytes": self.api.max_memory_allocated(),
            "peak_reserved_bytes": self.api.max_memory_reserved(),
        }

    def event(self, name, **extra):
        self.events.write(
            json.dumps(
                {
                    "time_unix": time.time(),
                    "monotonic_ns": time.monotonic_ns(),
                    "event": name,
                    "phase": self.phase,
                    "mini_batch": self.mini_batch,
                    "micro_batch": self.micro_batch,
                    **self.counters(),
                    **extra,
                },
                default=str,
            )
            + "\n"
        )

    def __enter__(self):
        try:
            return self._enter()
        except BaseException:
            for handle in self.handles:
                handle.remove()
            if self.detailed:
                try:
                    self.api.memory._record_memory_history(enabled=None)
                except Exception:
                    pass
            self.engine._actor_memory_trace = None
            if hasattr(self, "events"):
                self.events.close()
            raise

    def _enter(self):
        self.directory.mkdir(parents=True, exist_ok=False)
        self.events = (self.directory / "events.jsonl").open("w", buffering=1024 * 1024)
        self.started = time.perf_counter()
        self.engine._actor_memory_trace = self
        self.api.reset_peak_memory_stats()
        if self.detailed:
            self.api.memory._record_memory_history(
                enabled="all", context="all", stacks="all", max_entries=self.max_entries
            )
            self._install_hooks()
        metadata = {
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "rank": self.rank,
            "world_size": torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1,
            "device": self.api.current_device(),
            "update_index": self.update,
            "detailed": self.detailed,
            "synchronize_snapshots": self.sync_snapshots,
            "torch_version": torch.__version__,
            "history_max_entries": self.max_entries,
            "scope": "Actor training only; allocator snapshot also includes resident reference tensors in this process. Other processes and nonallocator HBM require host samples.",  # noqa: E501
        }
        try:
            import torch_npu

            metadata["torch_npu_version"] = torch_npu.__version__
        except ImportError:
            pass
        config = getattr(getattr(self.engine, "model_config", None), "hf_config", None)
        if config is not None and hasattr(config, "to_dict"):
            metadata["hf_config"] = config.to_dict()
        metadata["environment"] = {
            k: os.environ.get(k)
            for k in [
                "VERL_KIMI_ZERO_INIT",
                "ASCEND_RT_VISIBLE_DEVICES",
                "HCCL_BUFFSIZE",
                "KIMI_OPTIMIZER_PIN_MEMORY",
                "KIMI_TRAIN_PIN_MEMORY",
                "FSDP_TURBO_ROOT",
                "TORCH_NPU_DEVICE_CAPABILITY",
            ]
        }
        (self.directory / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
        self.mark("train_entry")
        return self

    def _install_hooks(self):
        module = getattr(self.engine, "module", None)
        if module is None:
            return

        def callback(name, point):
            def hook(*args):
                self.event(point, module=name)

            return hook

        for name, child in module.named_modules():
            chosen = (
                name
                in {
                    "language_model.model",
                    "language_model.model.embed_tokens",
                    "language_model.lm_head",
                    "mm_projector",
                    "vision_tower",
                }
                or re.search(r"(?:^|\.)layers\.\d+(?:\.(?:self_attn|mlp|block_sparse_moe))?$", name)
                or re.search(r"(?:^|\.)encoder\.blocks\.\d+$", name)
            )
            if chosen:
                self.handles.extend(
                    [
                        child.register_forward_pre_hook(callback(name, "module_pre_first"), prepend=True),
                        child.register_forward_pre_hook(callback(name, "module_pre_last")),
                        child.register_forward_hook(
                            callback(name, "module_post_first"), prepend=True, always_call=True
                        ),
                        child.register_forward_hook(callback(name, "module_post_last"), always_call=True),
                    ]
                )

    def mark(self, name, data=None):
        unwinding = sys.exc_info()[0] is not None
        try:
            return self._mark(name, data)
        except Exception as exc:
            self.capture_errors.append({"phase": name, "error": str(exc)})
            (self.directory / "capture-errors.json").write_text(json.dumps(self.capture_errors, indent=2))
            if not unwinding:
                raise

    def _mark(self, name, data=None):
        self.phase = name
        self.sequence += 1
        stem = f"{self.sequence:03d}-{name}"
        self.event(name)
        self.events.flush()
        if data is not None and self.detailed:
            rows = []
            for key, tensor in _walk_tensors(data, "batch", {}):
                try:
                    rows.append(tensor_metadata(tensor, key, "actor", "input"))
                except Exception as exc:
                    rows.append({"name": key, "metadata_error": str(exc)})
            (self.directory / f"{stem}-inputs.json").write_text(json.dumps(rows, indent=2))
        if not self.detailed:
            return
        if self.sync_snapshots:
            self.api.synchronize()
        snapshot = self.api.memory._snapshot()
        # _dump_snapshot also starts a profiler on some torch_npu builds. Writing
        # _snapshot directly avoids that side effect and keeps the native schema.
        with (self.directory / f"{stem}.pickle").open("wb") as f:
            pickle.dump(snapshot, f, protocol=pickle.HIGHEST_PROTOCOL)
        inventory = inventory_engines(self.engine)
        (self.directory / f"{stem}-tensors.json").write_text(json.dumps(inventory, indent=2, default=str))
        ownership = allocation_ownership(snapshot, inventory)
        (self.directory / f"{stem}-ownership.json").write_text(json.dumps(ownership, indent=2, default=str))
        trace_lengths = [len(v) for v in snapshot.get("device_traces", [])]
        device_memory = {}
        try:
            free_bytes, total_bytes = self.api.mem_get_info()
            device_memory = {
                "free_bytes": free_bytes,
                "total_bytes": total_bytes,
                "used_bytes_including_other_processes": total_bytes - free_bytes,
            }
        except Exception as exc:
            device_memory = {"query_error": str(exc)}
        import psutil

        process = psutil.Process().memory_info()
        stats = {
            "counters": self.counters(),
            "memory_stats": self.api.memory_stats(),
            "device_memory": device_memory,
            "process_memory": {"rss_bytes": process.rss, "vms_bytes": process.vms},
            "history_entries_per_device": trace_lengths,
            "history_may_be_truncated": any(n >= self.max_entries for n in trace_lengths),
            "synchronized": self.sync_snapshots,
        }
        (self.directory / f"{stem}-stats.json").write_text(json.dumps(stats, indent=2, default=str))

    def __exit__(self, exc_type, exc_value, traceback):
        capture_error = None
        try:
            self.mark("train_exit" if exc_type is None else "train_exception")
        except Exception as exc:
            capture_error = str(exc)
        finally:
            for handle in self.handles:
                handle.remove()
            if self.detailed:
                try:
                    self.api.memory._record_memory_history(enabled=None)
                except Exception as exc:
                    capture_error = str(exc)
            self.engine._actor_memory_trace = None
            summary = {
                "rank": self.rank,
                "update_index": self.update,
                "detailed": self.detailed,
                "elapsed_seconds_including_capture": time.perf_counter() - self.started,
                "training_exception": str(exc_value) if exc_value is not None else None,
                "capture_error": capture_error,
                "capture_errors": self.capture_errors,
                **self.counters(),
            }
            (self.directory / "summary.json").write_text(json.dumps(summary, indent=2))
            self.events.close()
        if capture_error is not None and exc_type is None:
            raise RuntimeError("Actor memory capture failed: " + capture_error)
        return False
