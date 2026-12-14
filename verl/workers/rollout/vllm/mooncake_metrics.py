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
"""Supplement vLLM MooncakeStoreConnector telemetry with Store API timings.

Use vLLM's ``mooncake_store_operation_*`` for connector operations. The proxy
times setup, KV (un)registration and batch calls. Its rates use successful
payload bytes and API time, not requested bytes or network link throughput.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from ipaddress import ip_address
from pathlib import Path
from statistics import fmean
from typing import Any

from verl.workers.config.rollout import is_mooncake_store_enabled as is_mooncake_store_enabled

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


def _sum_nested_sizes(sizes: Any, index: int) -> int:
    if not isinstance(sizes, list | tuple) or index >= len(sizes):
        return 0
    entry = sizes[index]
    if isinstance(entry, list | tuple):
        return sum(int(x) for x in entry)
    return int(entry)


@dataclass
class _TransferStats:
    calls: int = 0
    ok_keys: int = 0
    failed_keys: int = 0
    bytes: int = 0
    duration_s: float = 0.0
    call_gbps_max: float = 0.0

    def record(self, duration_s: float, ok_keys: int, failed_keys: int, ok_bytes: int) -> None:
        self.calls += 1
        self.ok_keys += ok_keys
        self.failed_keys += failed_keys
        self.bytes += ok_bytes
        self.duration_s += duration_s
        if duration_s > 0:
            self.call_gbps_max = max(self.call_gbps_max, ok_bytes / 1e9 / duration_s)


@dataclass
class _MooncakeStoreTracker:
    lock: threading.Lock = field(default_factory=threading.Lock)

    # Setup and initial registration persist across steps.
    init_store_setup_s: float = 0.0
    init_cpu_local_buffer_bytes: int = 0
    init_cpu_global_segment_bytes: int = 0
    init_gpu_kv_reg_s: float = 0.0
    init_gpu_kv_reg_bytes: int = 0
    init_gpu_kv_reg_segments: int = 0

    # A step boundary may fall between unregister and register.
    _in_sleep_dereg_cycle: bool = False
    wakeup_reg_cycles: int = 0
    last_wakeup_gpu_kv_reg_s: float = 0.0
    last_wakeup_gpu_kv_reg_bytes: int = 0
    last_wakeup_gpu_kv_reg_segments: int = 0
    last_sleep_gpu_kv_dereg_s: float = 0.0

    _put: _TransferStats = field(default_factory=_TransferStats)
    _get: _TransferStats = field(default_factory=_TransferStats)

    def record_setup(self, duration_s: float, global_segment_bytes: int, local_buffer_bytes: int) -> None:
        with self.lock:
            self.init_store_setup_s += duration_s
            self.init_cpu_global_segment_bytes = max(self.init_cpu_global_segment_bytes, int(global_segment_bytes))
            self.init_cpu_local_buffer_bytes = max(self.init_cpu_local_buffer_bytes, int(local_buffer_bytes))

    def _clear_wakeup(self) -> None:
        self.last_wakeup_gpu_kv_reg_s = 0.0
        self.last_wakeup_gpu_kv_reg_bytes = 0
        self.last_wakeup_gpu_kv_reg_segments = 0

    def record_register(self, duration_s: float, nbytes: int, num_segments: int = 1) -> None:
        with self.lock:
            if self._in_sleep_dereg_cycle:
                self._in_sleep_dereg_cycle = False
                self.wakeup_reg_cycles += 1
                self._clear_wakeup()
            if self.wakeup_reg_cycles == 0:
                self.init_gpu_kv_reg_s += duration_s
                self.init_gpu_kv_reg_bytes += int(nbytes)
                self.init_gpu_kv_reg_segments += int(num_segments)
            else:
                self.last_wakeup_gpu_kv_reg_s += duration_s
                self.last_wakeup_gpu_kv_reg_bytes += int(nbytes)
                self.last_wakeup_gpu_kv_reg_segments += int(num_segments)

    def record_unregister(self, duration_s: float) -> None:
        with self.lock:
            if not self._in_sleep_dereg_cycle:
                self._in_sleep_dereg_cycle = True
                self.last_sleep_gpu_kv_dereg_s = 0.0
            self.last_sleep_gpu_kv_dereg_s += duration_s

    def record_put(self, duration_s: float, ok_keys: int, failed_keys: int, ok_bytes: int) -> None:
        with self.lock:
            self._put.record(duration_s, ok_keys, failed_keys, ok_bytes)

    def record_get(self, duration_s: float, ok_keys: int, failed_keys: int, ok_bytes: int) -> None:
        with self.lock:
            self._get.record(duration_s, ok_keys, failed_keys, ok_bytes)

    def snapshot(self, *, reset_step_counters: bool = True) -> dict[str, Any]:
        with self.lock:
            data = {
                "init_store_setup_s": self.init_store_setup_s,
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
            }
            for op, stats in (("put", self._put), ("get", self._get)):
                data.update({f"{op}_{key}": value for key, value in vars(stats).items()})
            if reset_step_counters:
                self._clear_wakeup()
                self.last_sleep_gpu_kv_dereg_s = 0.0
                self._put = _TransferStats()
                self._get = _TransferStats()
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
        if ret == 0:
            self._tracker.record_unregister(time.perf_counter() - t0)
        return ret

    def batch_unregister_buffer(self, buffers: Any, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        ret = self._inner.batch_unregister_buffer(buffers, *args, **kwargs)
        if ret == 0:
            self._tracker.record_unregister(time.perf_counter() - t0)
        return ret

    def _batch(self, method: Callable, args: tuple, kwargs: dict, *, is_get: bool) -> Any:
        record = self._tracker.record_get if is_get else self._tracker.record_put
        keys = kwargs.get("keys", args[0] if args else ())
        num_keys = len(keys) if isinstance(keys, Sequence) else 0
        t0 = time.perf_counter()
        try:
            result = method(*args, **kwargs)
        except Exception:
            record(time.perf_counter() - t0, 0, num_keys, 0)
            raise
        duration_s = time.perf_counter() - t0
        sizes = kwargs.get("sizes", args[2] if len(args) > 2 else ())
        values = (result,) if isinstance(result, int) else result
        ok_keys = ok_bytes = 0
        # vLLM's MooncakeStoreService rejects the whole batch on a length mismatch.
        if isinstance(values, list | tuple) and len(values) == num_keys:
            for idx, value in enumerate(values):
                if value >= 0:
                    ok_keys += 1
                    ok_bytes += value if is_get and value > 0 else _sum_nested_sizes(sizes, idx)
        record(duration_s, ok_keys, num_keys - ok_keys, ok_bytes)
        return result

    def batch_put_from_multi_buffers(self, *args: Any, **kwargs: Any) -> Any:
        return self._batch(self._inner.batch_put_from_multi_buffers, args, kwargs, is_get=False)

    def batch_put_from(self, *args: Any, **kwargs: Any) -> Any:
        return self._batch(self._inner.batch_put_from, args, kwargs, is_get=False)

    def batch_get_into_multi_buffers(self, *args: Any, **kwargs: Any) -> Any:
        return self._batch(self._inner.batch_get_into_multi_buffers, args, kwargs, is_get=True)

    def batch_get_into(self, *args: Any, **kwargs: Any) -> Any:
        return self._batch(self._inner.batch_get_into, args, kwargs, is_get=True)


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
            store = orig_cls(*args, **kwargs)
            tracker = _MooncakeStoreTracker()
            with _HOOK_LOCK:
                _TRACKERS.append(tracker)
            return _InstrumentedMooncakeStore(store, tracker)

        mooncake_store.MooncakeDistributedStore = _factory
        _HOOK_INSTALLED = True
        logger.debug("[MooncakeTelemetry] Installed MooncakeDistributedStore telemetry hooks in worker process.")
        return True


def collect_mooncake_worker_metrics(reset_step_counters: bool = True) -> dict[str, Any]:
    """Collect telemetry from all MooncakeDistributedStore instances in this worker process."""
    with _HOOK_LOCK:
        trackers = list(_TRACKERS)
    merged = {}
    for tracker in trackers:
        snapshot = tracker.snapshot(reset_step_counters=reset_step_counters)
        for key, value in snapshot.items():
            if key == "wakeup_reg_cycles" or key.endswith("_max"):
                merged[key] = max(merged.get(key, 0), value)
            else:
                merged[key] = merged.get(key, 0) + value
    return merged


def _timings(name: str, seconds: list[float]) -> dict[str, float]:
    if not seconds:
        return {}
    return {f"mooncake/{name}_max": max(seconds), f"mooncake/{name}_mean": fmean(seconds)}


def load_mooncake_daemon_init_metrics(path: str | None = None) -> dict[str, float]:
    """Load standalone ``mooncake_client`` time to readiness and configured capacity."""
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

    ready_times = []
    segment_sizes = []
    for daemon in daemons:
        if not isinstance(daemon, dict):
            continue
        # Older launchers named the entire startup interval "reg_s".
        ready_s = daemon.get("ready_s")
        if ready_s is None:
            ready_s = daemon.get("reg_s")
        try:
            segment_sizes.append(int(daemon.get("segment_bytes", 0)))
            if ready_s is not None:
                ready_times.append(float(ready_s))
        except (TypeError, ValueError):
            logger.debug("Invalid daemon metrics in %s", file_path)
    if not segment_sizes:
        return {}
    metrics = _timings("init/daemon_ready_s", ready_times)
    metrics["mooncake/init/daemon_cpu_pinned_total_gb"] = sum(segment_sizes) / 1e9
    metrics["mooncake/init/daemon_count"] = float(len(segment_sizes))
    return metrics


def aggregate_mooncake_metrics(
    replica_snapshots: list[dict[str, Any] | None],
    *,
    include_init: bool = True,
    include_daemon_init: bool = False,
) -> dict[str, float]:
    """Aggregate per-replica Mooncake telemetry snapshots into flat W&B/console scalars."""
    workers: list[Mapping[str, Any]] = []
    worker_slots = 0
    wakeup_wall_times: list[float] = []

    for snap in replica_snapshots:
        if not isinstance(snap, Mapping):
            continue
        wall_s = snap.get("wakeup_kv_cache_wall_s")
        if wall_s is not None:
            wakeup_wall_times.append(float(wall_s))
        results = snap.get("workers") or []
        worker_slots += len(results)
        workers.extend(w for w in results if isinstance(w, Mapping) and w)

    metrics = load_mooncake_daemon_init_metrics() if include_daemon_init else {}
    metrics.update(_timings("step/wakeup_kv_cache_wall_s", wakeup_wall_times))
    if worker_slots:
        metrics["rollout/telemetry/mooncake_worker_coverage"] = len(workers) / worker_slots

    if not workers:
        return metrics

    def positive_values(key: str) -> list[float]:
        return [float(w[key]) for w in workers if w.get(key, 0) > 0]

    if include_init:
        metrics.update(_timings("init/store_setup_s", positive_values("init_store_setup_s")))
        metrics.update(_timings("init/gpu_kv_reg_s", positive_values("init_gpu_kv_reg_s")))
        cpu_bytes = [
            int(w.get("init_cpu_local_buffer_bytes", 0)) + int(w.get("init_cpu_global_segment_bytes", 0))
            for w in workers
        ]
        if any(cpu_bytes):
            metrics["mooncake/init/cpu_pinned_gb_per_worker"] = fmean(cpu_bytes) / 1e9
        gpu_bytes = positive_values("init_gpu_kv_reg_bytes")
        if gpu_bytes:
            metrics["mooncake/init/gpu_kv_reg_gb_per_worker"] = fmean(gpu_bytes) / 1e9

    metrics.update(_timings("step/sleep_gpu_kv_dereg_s", positive_values("last_sleep_gpu_kv_dereg_s")))
    wakeup_regs = positive_values("last_wakeup_gpu_kv_reg_s")
    if wakeup_regs:
        metrics.update(_timings("step/wakeup_gpu_kv_reg_s", wakeup_regs))
        metrics["mooncake/step/wakeup_gpu_kv_reg_s_min"] = min(wakeup_regs)
    wakeup_bytes = positive_values("last_wakeup_gpu_kv_reg_bytes")
    if wakeup_bytes:
        metrics["mooncake/step/wakeup_gpu_kv_reg_gb_per_worker"] = fmean(wakeup_bytes) / 1e9

    # API time includes failed calls and may overlap across threads and workers.
    for op in ("put", "get"):
        total_calls = sum(int(w.get(f"{op}_calls", 0)) for w in workers)
        total_bytes = sum(int(w.get(f"{op}_bytes", 0)) for w in workers)
        if not total_calls and not total_bytes:
            continue
        prefix = f"mooncake/transfer/{op}_api"
        metrics[f"{prefix}_calls"] = float(total_calls)
        for key in ("ok_keys", "failed_keys"):
            metrics[f"{prefix}_{key}"] = float(sum(w.get(f"{op}_{key}", 0) for w in workers))
        metrics[f"{prefix}_ok_gb"] = total_bytes / 1e9
        duration_s = sum(float(w.get(f"{op}_duration_s", 0)) for w in workers)
        metrics[f"{prefix}_duration_s_total"] = duration_s
        if duration_s > 0:
            metrics[f"{prefix}_duration_weighted_GBps"] = total_bytes / 1e9 / duration_s
            metrics[f"{prefix}_worker_max_GBps"] = max(
                w.get(f"{op}_bytes", 0) / 1e9 / w[f"{op}_duration_s"]
                for w in workers
                if w.get(f"{op}_duration_s", 0) > 0
            )
        call_rates = positive_values(f"{op}_call_gbps_max")
        if call_rates:
            metrics[f"{prefix}_call_max_GBps"] = max(call_rates)

    return metrics
