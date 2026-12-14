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
"""Runtime telemetry hooks and step-level aggregation for vLLM MooncakeStoreConnector.

Measures three operational metrics in colocated RL rollouts:
1. Initial Mooncake memory registration latency (worker CPU pinned local_buffer /
   global_segment in ``store.setup()`` and initial GPU KV cache ``register_buffer()``,
   plus optional standalone ``mooncake_client`` daemon CPU pinned registration).
2. Per-step training -> rollout GPU KV re-registration latency (``register_buffer()``
   during ``wake_up(tags=["kv_cache"])`` after ``sleep()`` / ``unregister_buffer()``,
   alongside full ``wake_up(tags=["kv_cache"])`` wall time).
3. Mooncake Store ``batch_put`` / ``batch_get`` KV transfer (RDMA/TCP) bandwidth (GB/s),
   bytes, call counts, and key hit/error counts per training step.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from ipaddress import ip_address
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def resolve_local_ipv6_address(preferred_ip: str | None = None) -> str | None:
    """Return a globally routable IPv6 address for this host, if available."""
    candidates: list[str] = []
    if preferred_ip:
        candidates.append(preferred_ip.strip("[]"))
    try:
        out = subprocess.check_output(["hostname", "-I"], text=True, timeout=5)
        candidates.extend(out.split())
    except Exception:
        pass

    fallback: str | None = None
    for raw in candidates:
        token = raw.strip("[]")
        if "%" in token:
            token = token.split("%", 1)[0]
        try:
            addr = ip_address(token)
        except ValueError:
            continue
        if addr.version != 6 or addr.is_loopback or addr.is_link_local or addr.is_unspecified:
            continue
        # Prefer global unicast (2000::/3) over ULA/virtual fdbd:: addresses.
        if addr.is_global:
            return str(addr)
        if fallback is None:
            fallback = str(addr)
    return fallback


_HOOK_LOCK = threading.Lock()
_HOOK_INSTALLED = False
_TRACKERS: list[_MooncakeStoreTracker] = []


def is_mooncake_store_enabled(config_or_kwargs: Any) -> bool:
    """Return True if a vLLM config or engine_kwargs mapping uses MooncakeStoreConnector."""
    if config_or_kwargs is None:
        return False

    kv_transfer_config = None
    if isinstance(config_or_kwargs, dict):
        vllm_kwargs = config_or_kwargs.get("vllm")
        if isinstance(vllm_kwargs, dict) and "kv_transfer_config" in vllm_kwargs:
            kv_transfer_config = vllm_kwargs.get("kv_transfer_config")
        else:
            kv_transfer_config = config_or_kwargs.get("kv_transfer_config")
    else:
        kv_transfer_config = getattr(config_or_kwargs, "kv_transfer_config", None)

    if kv_transfer_config is None:
        return False

    if isinstance(kv_transfer_config, str):
        try:
            kv_transfer_config = json.loads(kv_transfer_config)
        except Exception:
            return "MooncakeStoreConnector" in kv_transfer_config

    pending = [kv_transfer_config]
    while pending:
        curr = pending.pop()
        if curr is None:
            continue
        if isinstance(curr, dict):
            name = curr.get("kv_connector")
            extra = curr.get("kv_connector_extra_config") or {}
        else:
            name = getattr(curr, "kv_connector", None)
            extra = getattr(curr, "kv_connector_extra_config", None) or {}
        if name == "MooncakeStoreConnector":
            return True
        if name == "MultiConnector" and isinstance(extra, dict):
            connectors = extra.get("connectors")
            if isinstance(connectors, list | tuple):
                pending.extend(connectors)
    return False


def _sum_nested_sizes(sizes: Any, index: int) -> int:
    if not isinstance(sizes, list | tuple) or index >= len(sizes):
        return 0
    entry = sizes[index]
    if isinstance(entry, list | tuple):
        return sum(int(x) for x in entry)
    return int(entry)


@dataclass
class _MooncakeStoreTracker:
    lock: threading.Lock = field(default_factory=threading.Lock)

    # Initial registration (persists across steps)
    init_cpu_pinned_reg_s: float = 0.0
    init_cpu_local_buffer_bytes: int = 0
    init_cpu_global_segment_bytes: int = 0
    init_gpu_kv_reg_s: float = 0.0
    init_gpu_kv_reg_bytes: int = 0
    init_gpu_kv_reg_segments: int = 0

    # Sleep / wake-up re-registration state
    _has_unregistered: bool = False
    _in_wakeup_reg_cycle: bool = False
    _in_sleep_dereg_cycle: bool = False
    wakeup_reg_cycles: int = 0
    last_wakeup_gpu_kv_reg_s: float = 0.0
    last_wakeup_gpu_kv_reg_bytes: int = 0
    last_wakeup_gpu_kv_reg_segments: int = 0
    last_sleep_gpu_kv_dereg_s: float = 0.0

    # Per-step GPUDirect RDMA transfer accumulators (reset each step)
    put_calls: int = 0
    put_ok_keys: int = 0
    put_failed_keys: int = 0
    put_bytes: int = 0
    put_duration_s: float = 0.0
    put_call_gbps_max: float = 0.0
    put_call_gbps_sum: float = 0.0
    put_call_gbps_count: int = 0

    get_calls: int = 0
    get_ok_keys: int = 0
    get_failed_keys: int = 0
    get_bytes: int = 0
    get_duration_s: float = 0.0
    get_call_gbps_max: float = 0.0
    get_call_gbps_sum: float = 0.0
    get_call_gbps_count: int = 0

    def record_setup(self, duration_s: float, global_segment_bytes: int, local_buffer_bytes: int) -> None:
        with self.lock:
            self.init_cpu_pinned_reg_s += duration_s
            self.init_cpu_global_segment_bytes = max(self.init_cpu_global_segment_bytes, int(global_segment_bytes))
            self.init_cpu_local_buffer_bytes = max(self.init_cpu_local_buffer_bytes, int(local_buffer_bytes))
        logger.debug(
            "[MooncakeTelemetry] init CPU pinned memory registration: duration=%.4fs "
            "(global_segment=%.2f GiB, local_buffer=%.2f MiB)",
            duration_s,
            global_segment_bytes / (1024**3),
            local_buffer_bytes / (1024**2),
        )

    def record_register(self, duration_s: float, nbytes: int, num_segments: int = 1) -> None:
        with self.lock:
            self._in_sleep_dereg_cycle = False
            if not self._has_unregistered:
                self.init_gpu_kv_reg_s += duration_s
                self.init_gpu_kv_reg_bytes += int(nbytes)
                self.init_gpu_kv_reg_segments += int(num_segments)
            else:
                if not self._in_wakeup_reg_cycle:
                    self._in_wakeup_reg_cycle = True
                    self.wakeup_reg_cycles += 1
                    self.last_wakeup_gpu_kv_reg_s = 0.0
                    self.last_wakeup_gpu_kv_reg_bytes = 0
                    self.last_wakeup_gpu_kv_reg_segments = 0
                self.last_wakeup_gpu_kv_reg_s += duration_s
                self.last_wakeup_gpu_kv_reg_bytes += int(nbytes)
                self.last_wakeup_gpu_kv_reg_segments += int(num_segments)

    def record_unregister(self, duration_s: float) -> None:
        with self.lock:
            self._has_unregistered = True
            self._in_wakeup_reg_cycle = False
            if not self._in_sleep_dereg_cycle:
                self._in_sleep_dereg_cycle = True
                self.last_sleep_gpu_kv_dereg_s = 0.0
            self.last_sleep_gpu_kv_dereg_s += duration_s

    def record_put(self, duration_s: float, ok_keys: int, failed_keys: int, ok_bytes: int) -> None:
        with self.lock:
            self.put_calls += 1
            self.put_ok_keys += ok_keys
            self.put_failed_keys += failed_keys
            self.put_bytes += ok_bytes
            self.put_duration_s += duration_s
            if ok_bytes > 0 and duration_s > 0:
                gbps = (ok_bytes / 1e9) / duration_s
                self.put_call_gbps_sum += gbps
                self.put_call_gbps_count += 1
                if gbps > self.put_call_gbps_max:
                    self.put_call_gbps_max = gbps

    def record_get(self, duration_s: float, ok_keys: int, failed_keys: int, ok_bytes: int) -> None:
        with self.lock:
            self.get_calls += 1
            self.get_ok_keys += ok_keys
            self.get_failed_keys += failed_keys
            self.get_bytes += ok_bytes
            self.get_duration_s += duration_s
            if ok_bytes > 0 and duration_s > 0:
                gbps = (ok_bytes / 1e9) / duration_s
                self.get_call_gbps_sum += gbps
                self.get_call_gbps_count += 1
                if gbps > self.get_call_gbps_max:
                    self.get_call_gbps_max = gbps

    def snapshot(self, *, reset_step_counters: bool = True) -> dict[str, Any]:
        with self.lock:
            data = {
                "init_cpu_pinned_reg_s": self.init_cpu_pinned_reg_s,
                "init_cpu_local_buffer_bytes": self.init_cpu_local_buffer_bytes,
                "init_cpu_global_segment_bytes": self.init_cpu_global_segment_bytes,
                "init_gpu_kv_reg_s": self.init_gpu_kv_reg_s,
                "init_gpu_kv_reg_bytes": self.init_gpu_kv_reg_bytes,
                "init_gpu_kv_reg_segments": self.init_gpu_kv_reg_segments,
                "wakeup_reg_cycles": self.wakeup_reg_cycles,
                "last_wakeup_gpu_kv_reg_s": self.last_wakeup_gpu_kv_reg_s,
                "last_wakeup_gpu_kv_reg_bytes": self.last_wakeup_gpu_kv_reg_bytes,
                "last_wakeup_gpu_kv_reg_segments": self.last_wakeup_gpu_kv_reg_segments,
                "last_sleep_gpu_kv_dereg_s": self.last_sleep_gpu_kv_dereg_s,
                "put_calls": self.put_calls,
                "put_ok_keys": self.put_ok_keys,
                "put_failed_keys": self.put_failed_keys,
                "put_bytes": self.put_bytes,
                "put_duration_s": self.put_duration_s,
                "put_call_gbps_max": self.put_call_gbps_max,
                "put_call_gbps_sum": self.put_call_gbps_sum,
                "put_call_gbps_count": self.put_call_gbps_count,
                "get_calls": self.get_calls,
                "get_ok_keys": self.get_ok_keys,
                "get_failed_keys": self.get_failed_keys,
                "get_bytes": self.get_bytes,
                "get_duration_s": self.get_duration_s,
                "get_call_gbps_max": self.get_call_gbps_max,
                "get_call_gbps_sum": self.get_call_gbps_sum,
                "get_call_gbps_count": self.get_call_gbps_count,
            }
            if reset_step_counters:
                self.put_calls = 0
                self.put_ok_keys = 0
                self.put_failed_keys = 0
                self.put_bytes = 0
                self.put_duration_s = 0.0
                self.put_call_gbps_max = 0.0
                self.put_call_gbps_sum = 0.0
                self.put_call_gbps_count = 0
                self.get_calls = 0
                self.get_ok_keys = 0
                self.get_failed_keys = 0
                self.get_bytes = 0
                self.get_duration_s = 0.0
                self.get_call_gbps_max = 0.0
                self.get_call_gbps_sum = 0.0
                self.get_call_gbps_count = 0
            return data


class _InstrumentedMooncakeStore:
    """Thin delegating proxy around ``MooncakeDistributedStore`` for telemetry."""

    def __init__(self, inner: Any, tracker: _MooncakeStoreTracker) -> None:
        self._inner = inner
        self._tracker = tracker

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def setup(self, *args: Any, **kwargs: Any) -> Any:
        global_segment_size = kwargs.get("global_segment_size", args[2] if len(args) > 2 else 0)
        local_buffer_size = kwargs.get("local_buffer_size", args[3] if len(args) > 3 else 0)
        t0 = time.perf_counter()
        ret = self._inner.setup(*args, **kwargs)
        duration_s = time.perf_counter() - t0
        if ret == 0:
            self._tracker.record_setup(duration_s, int(global_segment_size or 0), int(local_buffer_size or 0))
        return ret

    def register_buffer(self, buffer: Any, size: int, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        ret = self._inner.register_buffer(buffer, size, *args, **kwargs)
        duration_s = time.perf_counter() - t0
        if ret == 0:
            self._tracker.record_register(duration_s, int(size), num_segments=1)
        return ret

    def batch_register_buffer(self, buffers: Any, sizes: Any, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        ret = self._inner.batch_register_buffer(buffers, sizes, *args, **kwargs)
        duration_s = time.perf_counter() - t0
        if ret == 0:
            total_bytes = sum(int(s) for s in sizes)
            self._tracker.record_register(duration_s, total_bytes, num_segments=len(sizes))
        return ret

    def unregister_buffer(self, buffer: Any, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        ret = self._inner.unregister_buffer(buffer, *args, **kwargs)
        duration_s = time.perf_counter() - t0
        self._tracker.record_unregister(duration_s)
        return ret

    def batch_unregister_buffer(self, buffers: Any, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        ret = self._inner.batch_unregister_buffer(buffers, *args, **kwargs)
        duration_s = time.perf_counter() - t0
        self._tracker.record_unregister(duration_s)
        return ret

    def _record_put_result(self, duration_s: float, sizes: Any, res: Any) -> None:
        ok_keys = 0
        failed_keys = 0
        ok_bytes = 0
        if isinstance(res, list | tuple):
            for idx, val in enumerate(res):
                if int(val) >= 0:
                    ok_keys += 1
                    ok_bytes += _sum_nested_sizes(sizes, idx)
                else:
                    failed_keys += 1
        elif isinstance(res, int):
            if res >= 0:
                ok_keys = 1
                ok_bytes = _sum_nested_sizes([sizes], 0)
            else:
                failed_keys = 1
        self._tracker.record_put(duration_s, ok_keys, failed_keys, ok_bytes)

    def _record_get_result(self, duration_s: float, sizes: Any, res: Any) -> None:
        ok_keys = 0
        failed_keys = 0
        ok_bytes = 0
        if isinstance(res, list | tuple):
            for idx, val in enumerate(res):
                ival = int(val)
                if ival >= 0:
                    ok_keys += 1
                    ok_bytes += ival if ival > 0 else _sum_nested_sizes(sizes, idx)
                else:
                    failed_keys += 1
        elif isinstance(res, int):
            if res >= 0:
                ok_keys = 1
                ok_bytes = res if res > 0 else _sum_nested_sizes([sizes], 0)
            else:
                failed_keys = 1
        self._tracker.record_get(duration_s, ok_keys, failed_keys, ok_bytes)

    def batch_put_from_multi_buffers(self, *args: Any, **kwargs: Any) -> Any:
        sizes = kwargs.get("sizes", args[2] if len(args) > 2 else ())
        t0 = time.perf_counter()
        res = self._inner.batch_put_from_multi_buffers(*args, **kwargs)
        self._record_put_result(time.perf_counter() - t0, sizes, res)
        return res

    def batch_put_from(self, *args: Any, **kwargs: Any) -> Any:
        sizes = kwargs.get("sizes", args[2] if len(args) > 2 else ())
        t0 = time.perf_counter()
        res = self._inner.batch_put_from(*args, **kwargs)
        self._record_put_result(time.perf_counter() - t0, sizes, res)
        return res

    def batch_get_into_multi_buffers(self, *args: Any, **kwargs: Any) -> Any:
        sizes = kwargs.get("sizes", args[2] if len(args) > 2 else ())
        t0 = time.perf_counter()
        res = self._inner.batch_get_into_multi_buffers(*args, **kwargs)
        self._record_get_result(time.perf_counter() - t0, sizes, res)
        return res

    def batch_get_into(self, *args: Any, **kwargs: Any) -> Any:
        sizes = kwargs.get("sizes", args[2] if len(args) > 2 else ())
        t0 = time.perf_counter()
        res = self._inner.batch_get_into(*args, **kwargs)
        self._record_get_result(time.perf_counter() - t0, sizes, res)
        return res


def install_mooncake_telemetry_hooks() -> bool:
    """Install the idempotent telemetry proxy on ``mooncake.store.MooncakeDistributedStore``."""
    global _HOOK_INSTALLED
    with _HOOK_LOCK:
        if _HOOK_INSTALLED:
            return True
        try:
            import mooncake.store as mooncake_store
        except Exception as exc:
            logger.debug("Skipping Mooncake telemetry hook install (mooncake.store unavailable): %s", exc)
            return False

        orig_cls = getattr(mooncake_store, "MooncakeDistributedStore", None)
        if orig_cls is None:
            return False

        def _factory(*args: Any, **kwargs: Any) -> _InstrumentedMooncakeStore:
            tracker = _MooncakeStoreTracker()
            with _HOOK_LOCK:
                _TRACKERS.append(tracker)
            return _InstrumentedMooncakeStore(orig_cls(*args, **kwargs), tracker)

        mooncake_store.MooncakeDistributedStore = _factory
        _HOOK_INSTALLED = True
        logger.debug("[MooncakeTelemetry] Installed MooncakeDistributedStore telemetry hooks in worker process.")
        return True


def collect_mooncake_worker_metrics(reset_step_counters: bool = True) -> dict[str, Any]:
    """Collect telemetry from all MooncakeDistributedStore instances in this worker process."""
    with _HOOK_LOCK:
        trackers = list(_TRACKERS)
    if not trackers:
        return {}
    if len(trackers) == 1:
        return trackers[0].snapshot(reset_step_counters=reset_step_counters)

    snaps = [t.snapshot(reset_step_counters=reset_step_counters) for t in trackers]
    merged = dict(snaps[0])
    sum_keys = (
        "init_cpu_pinned_reg_s",
        "init_cpu_local_buffer_bytes",
        "init_cpu_global_segment_bytes",
        "init_gpu_kv_reg_s",
        "init_gpu_kv_reg_bytes",
        "init_gpu_kv_reg_segments",
        "last_wakeup_gpu_kv_reg_s",
        "last_wakeup_gpu_kv_reg_bytes",
        "last_wakeup_gpu_kv_reg_segments",
        "last_sleep_gpu_kv_dereg_s",
        "put_calls",
        "put_ok_keys",
        "put_failed_keys",
        "put_bytes",
        "put_duration_s",
        "put_call_gbps_sum",
        "put_call_gbps_count",
        "get_calls",
        "get_ok_keys",
        "get_failed_keys",
        "get_bytes",
        "get_duration_s",
        "get_call_gbps_sum",
        "get_call_gbps_count",
    )
    max_keys = ("wakeup_reg_cycles", "put_call_gbps_max", "get_call_gbps_max")
    for s in snaps[1:]:
        for k in sum_keys:
            merged[k] += s[k]
        for k in max_keys:
            merged[k] = max(merged[k], s[k])
    return merged


def load_mooncake_daemon_init_metrics(path: str | None = None) -> dict[str, float]:
    """Load standalone ``mooncake_client`` CPU pinned memory registration metrics from JSON."""
    file_path = path or os.environ.get("MOONCAKE_DAEMON_METRICS_FILE")
    if not file_path:
        return {}
    try:
        payload = json.loads(Path(file_path).read_text(encoding="utf-8"))
    except Exception as exc:
        logger.debug("Could not read Mooncake daemon metrics file %s: %s", file_path, exc)
        return {}

    daemons = payload.get("daemons") if isinstance(payload, dict) else None
    if not isinstance(daemons, list) or not daemons:
        return {}

    reg_times = [float(d["reg_s"]) for d in daemons if "reg_s" in d and d["reg_s"] is not None]
    seg_bytes = [int(d.get("segment_bytes", 0)) for d in daemons]
    metrics: dict[str, float] = {}
    if reg_times:
        metrics["mooncake/init/daemon_cpu_pinned_reg_s_max"] = max(reg_times)
        metrics["mooncake/init/daemon_cpu_pinned_reg_s_mean"] = sum(reg_times) / len(reg_times)
    if seg_bytes:
        metrics["mooncake/init/daemon_cpu_pinned_total_gb"] = sum(seg_bytes) / 1e9
        metrics["mooncake/init/daemon_count"] = float(len(daemons))
    return metrics


def aggregate_mooncake_metrics(
    replica_snapshots: list[dict[str, Any] | None],
    *,
    include_init: bool = True,
    include_daemon_init: bool = False,
) -> dict[str, float]:
    """Aggregate per-replica Mooncake telemetry snapshots into flat W&B/console scalars."""
    workers: list[dict[str, Any]] = []
    wakeup_wall_times: list[float] = []

    for snap in replica_snapshots:
        if not snap:
            continue
        wall_s = snap.get("wakeup_kv_cache_wall_s")
        if wall_s is not None:
            wakeup_wall_times.append(float(wall_s))
        for w in snap.get("workers") or []:
            if isinstance(w, dict) and w:
                workers.append(w)

    metrics: dict[str, float] = {}
    if include_daemon_init:
        metrics.update(load_mooncake_daemon_init_metrics())

    if not workers and not wakeup_wall_times:
        return metrics

    if include_init and workers:
        cpu_regs = [float(w["init_cpu_pinned_reg_s"]) for w in workers if w.get("init_cpu_pinned_reg_s", 0) > 0]
        if cpu_regs:
            metrics["mooncake/init/cpu_pinned_reg_s_max"] = max(cpu_regs)
            metrics["mooncake/init/cpu_pinned_reg_s_mean"] = sum(cpu_regs) / len(cpu_regs)
        cpu_bytes = [
            int(w.get("init_cpu_local_buffer_bytes", 0)) + int(w.get("init_cpu_global_segment_bytes", 0))
            for w in workers
        ]
        if any(cpu_bytes):
            metrics["mooncake/init/cpu_pinned_gb_per_worker"] = (sum(cpu_bytes) / len(cpu_bytes)) / 1e9

        gpu_regs = [float(w["init_gpu_kv_reg_s"]) for w in workers if w.get("init_gpu_kv_reg_s", 0) > 0]
        if gpu_regs:
            metrics["mooncake/init/gpu_kv_reg_s_max"] = max(gpu_regs)
            metrics["mooncake/init/gpu_kv_reg_s_mean"] = sum(gpu_regs) / len(gpu_regs)
        gpu_bytes = [int(w.get("init_gpu_kv_reg_bytes", 0)) for w in workers if w.get("init_gpu_kv_reg_bytes", 0) > 0]
        if gpu_bytes:
            metrics["mooncake/init/gpu_kv_reg_gb_per_worker"] = (sum(gpu_bytes) / len(gpu_bytes)) / 1e9

    # Per-step training -> rollout GPU KV re-registration latency
    wakeup_regs = [
        float(w["last_wakeup_gpu_kv_reg_s"])
        for w in workers
        if w.get("wakeup_reg_cycles", 0) > 0 and w.get("last_wakeup_gpu_kv_reg_s", 0) > 0
    ]
    if wakeup_regs:
        metrics["mooncake/step/wakeup_gpu_kv_reg_s_max"] = max(wakeup_regs)
        metrics["mooncake/step/wakeup_gpu_kv_reg_s_mean"] = sum(wakeup_regs) / len(wakeup_regs)
        metrics["mooncake/step/wakeup_gpu_kv_reg_s_min"] = min(wakeup_regs)
    wakeup_bytes = [
        int(w["last_wakeup_gpu_kv_reg_bytes"])
        for w in workers
        if w.get("wakeup_reg_cycles", 0) > 0 and w.get("last_wakeup_gpu_kv_reg_bytes", 0) > 0
    ]
    if wakeup_bytes:
        metrics["mooncake/step/wakeup_gpu_kv_reg_gb_per_worker"] = (sum(wakeup_bytes) / len(wakeup_bytes)) / 1e9

    if wakeup_wall_times:
        metrics["mooncake/step/wakeup_kv_cache_wall_s_max"] = max(wakeup_wall_times)
        metrics["mooncake/step/wakeup_kv_cache_wall_s_mean"] = sum(wakeup_wall_times) / len(wakeup_wall_times)

    sleep_deregs = [float(w["last_sleep_gpu_kv_dereg_s"]) for w in workers if w.get("last_sleep_gpu_kv_dereg_s", 0) > 0]
    if sleep_deregs:
        metrics["mooncake/step/sleep_gpu_kv_dereg_s_max"] = max(sleep_deregs)
        metrics["mooncake/step/sleep_gpu_kv_dereg_s_mean"] = sum(sleep_deregs) / len(sleep_deregs)

    # Per-step Mooncake Store batch_put / batch_get transfer bandwidth (RDMA/TCP)
    for op in ("put", "get"):
        total_calls = sum(int(w.get(f"{op}_calls", 0)) for w in workers)
        total_ok_keys = sum(int(w.get(f"{op}_ok_keys", 0)) for w in workers)
        total_failed_keys = sum(int(w.get(f"{op}_failed_keys", 0)) for w in workers)
        total_bytes = sum(int(w.get(f"{op}_bytes", 0)) for w in workers)
        total_dur_s = sum(float(w.get(f"{op}_duration_s", 0.0)) for w in workers)
        call_gbps_max = max((float(w.get(f"{op}_call_gbps_max", 0.0)) for w in workers), default=0.0)

        worker_bws = [
            (int(w[f"{op}_bytes"]) / 1e9) / float(w[f"{op}_duration_s"])
            for w in workers
            if int(w.get(f"{op}_bytes", 0)) > 0 and float(w.get(f"{op}_duration_s", 0.0)) > 0
        ]

        if total_calls > 0 or total_bytes > 0:
            metrics[f"mooncake/transfer/{op}_calls"] = float(total_calls)
            metrics[f"mooncake/transfer/{op}_ok_keys"] = float(total_ok_keys)
            metrics[f"mooncake/transfer/{op}_failed_keys"] = float(total_failed_keys)
            metrics[f"mooncake/transfer/{op}_total_gb"] = total_bytes / 1e9
            metrics[f"mooncake/transfer/{op}_duration_s_total"] = total_dur_s
            if total_dur_s > 0 and total_bytes > 0:
                metrics[f"mooncake/transfer/{op}_bw_gbps_per_worker_mean"] = (total_bytes / 1e9) / total_dur_s
            if worker_bws:
                metrics[f"mooncake/transfer/{op}_bw_gbps_per_worker_max"] = max(worker_bws)
                metrics[f"mooncake/transfer/{op}_bw_gbps_cluster_agg"] = sum(worker_bws)
            if call_gbps_max > 0:
                metrics[f"mooncake/transfer/{op}_bw_gbps_call_max"] = call_gbps_max

    return metrics
