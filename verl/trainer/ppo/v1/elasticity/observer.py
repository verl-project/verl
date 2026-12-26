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

"""Read-only stateless adapters for assembling an ``ElasticitySnapshot``."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import math
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Protocol, runtime_checkable

from verl.trainer.config.config import ElasticityConfig
from verl.trainer.ppo.v1.elasticity.types import (
    AllocationTopology,
    DataloaderMetrics,
    DeviceAssignment,
    DeviceNamespace,
    ElasticitySnapshot,
    MultiTurnMetrics,
    RolloutPoolMetrics,
    TrainerMetrics,
    collect_missing_optional_metrics,
    derive_devices_membership_identity,
    derive_ray_device_namespace_and_ids,
    format_physical_placement_id,
    is_valid_placement_token,
)

DEFAULT_OBSERVE_TIMEOUT_SECONDS = 5.0


def _valid_shard_layout(trainer_gpus: int, shard_size: int, train_replicas: int) -> bool:
    return (
        type(trainer_gpus) is int
        and type(shard_size) is int
        and type(train_replicas) is int
        and trainer_gpus >= 1
        and shard_size >= 1
        and train_replicas >= 1
        and trainer_gpus == train_replicas * shard_size
    )


def _partition_trainer_slots(
    slots: tuple[Any, ...], trainer_gpus: int, shard_size: int, train_replicas: int
) -> tuple[tuple[int, tuple[Any, ...]], ...] | None:
    if not _valid_shard_layout(trainer_gpus, shard_size, train_replicas):
        return None
    if len(slots) != trainer_gpus or len(set(slots)) != trainer_gpus:
        return None
    return tuple((r, slots[r * shard_size : (r + 1) * shard_size]) for r in range(train_replicas))


def _verify_trainer_rank_group_pg_boundaries(
    raw_records: tuple[Any, ...],
    expected_pg_tokens: tuple[tuple[Any, ...], ...],
    expected_pg_counts: dict[str, int | None] | None,
    trainer_gpus: int,
    shard_size: int,
    train_replicas: int,
) -> bool:
    """Verify each rank-major HSDP shard group occupies its declared PG slot slice."""
    if not expected_pg_tokens:
        return True
    if not _valid_shard_layout(trainer_gpus, shard_size, train_replicas):
        return False
    if len(raw_records) != trainer_gpus or len(expected_pg_tokens) != trainer_gpus:
        return False
    for g in range(train_replicas):
        lo, hi = g * shard_size, (g + 1) * shard_size
        exp_slots: set[tuple[str, str, int]] = set()
        for tok in expected_pg_tokens[lo:hi]:
            ok, p = is_valid_placement_token(tok)
            if not ok or p is None or p[0] != "pg_bundle":
                return False
            exp_slots.add((p[1], p[2], p[3]))
        if len(exp_slots) != shard_size:
            return False
        obs_slots: set[tuple[str, str, int]] = set()
        for nid, pg_id, raw_idx, _, _ in raw_records[lo:hi]:
            if not isinstance(nid, str) or not nid or not isinstance(pg_id, str) or not pg_id:
                return False
            if raw_idx is None:
                proven = expected_pg_counts.get(pg_id) if expected_pg_counts else None
                if type(proven) is not int or proven != 1:
                    return False
                slot = (nid, pg_id, 0)
            elif type(raw_idx) is int and raw_idx >= 0:
                slot = (nid, pg_id, raw_idx)
            else:
                return False
            if slot not in exp_slots or slot in obs_slots:
                return False
            obs_slots.add(slot)
        if obs_slots != exp_slots:
            return False
    return True


def _ray_exc(name: str) -> tuple[type[BaseException], ...]:
    try:
        return (getattr(importlib.import_module("ray.exceptions"), name),)
    except Exception:
        return ()


def _is_timeout_error(exc: BaseException) -> bool:
    return isinstance(exc, (TimeoutError, asyncio.TimeoutError, *_ray_exc("GetTimeoutError")))


def _default_ray_get(obj: Any, *, timeout: float | None = None) -> Any:
    import ray

    return ray.get(obj) if timeout is None else ray.get(obj, timeout=timeout)


def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
    raw_sig = getattr(fn, "_signature", None)
    if isinstance(raw_sig, list | tuple):
        return any(
            getattr(p, "name", None) == kwarg or getattr(p, "kind", None) == inspect.Parameter.VAR_KEYWORD
            for p in raw_sig
        )
    target = fn if callable(fn) else getattr(fn, "remote", None)
    try:
        sig = inspect.signature(target) if callable(target) else None
    except (TypeError, ValueError):
        return False
    return sig is not None and (
        kwarg in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    )


def _best_effort_ray_cancel(ref: Any, ray_cancel: Callable[..., Any] | None = None) -> None:
    try:
        fn = importlib.import_module("ray").cancel if ray_cancel is None else ray_cancel
        fn(ref, force=False) if (ray_cancel is None or _accepts_kwarg(fn, "force")) else fn(ref)
    except Exception:
        pass


def _check_and_clear_inflight(box: list[Any], ray_wait: Callable[..., Any] | None = None) -> bool:
    if box[0] is None:
        return True
    try:
        fn = importlib.import_module("ray").wait if ray_wait is None else ray_wait
        ready, _ = fn([box[0]], timeout=0) if (ray_wait is None or _accepts_kwarg(fn, "timeout")) else fn([box[0]])
    except Exception:
        ready = True
    box[0] = None if ready else box[0]
    return bool(ready)


def _rpc_kw(ad: Any, call_kw: Mapping[str, Any]) -> dict[str, Any]:
    g, w, c = ad._ray_get, ad._ray_wait, ad._ray_cancel
    return {
        "ray_get": g,
        "ray_wait": w,
        "ray_cancel": c,
        "inflight_box": ad._inflight,
        "timeout_seconds": ad._timeout,
        "call_kwargs": call_kw,
    }


def _call_ray_get(getter: Callable[..., Any], ref: Any, timeout_s: float | None) -> Any:
    return (
        getter(ref, timeout=timeout_s) if (timeout_s is not None and _accepts_kwarg(getter, "timeout")) else getter(ref)
    )


def _run_awaitable_sync(coro: Any, timeout_s: float | None) -> Any:
    async def _go() -> Any:
        return await (coro if timeout_s is None else asyncio.wait_for(coro, timeout=timeout_s))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_go())
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(lambda: asyncio.run(_go())).result(timeout=timeout_s)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _handle_rpc_exc(exc: Exception, ref: Any, box: list[Any] | None, ray_cancel: Callable[..., Any] | None) -> bool:
    if ref is not None and _is_timeout_error(exc):
        _best_effort_ray_cancel(ref, ray_cancel)
        return True
    if box is not None:
        box[0] = None
    return _is_timeout_error(exc) or isinstance(exc, _ray_exc("RayError"))


def _rpc_submit(
    target: Any, method: str, args: tuple[Any, ...], kw: Mapping[str, Any], box: list[Any] | None, rw: Any
) -> tuple[bool, Any, Any, Any]:
    attr = getattr(target, method, None)
    rem = getattr(attr, "remote", None)
    if callable(rem):
        return (
            (True, rem, None, None) if (box is None or _check_and_clear_inflight(box, rw)) else (True, None, None, None)
        )
    return (False, attr, None, None) if callable(attr) else (False, None, None, None)


def _invoke_maybe_remote(
    target: Any,
    method: str,
    *args: Any,
    ray_get: Any = None,
    ray_wait: Any = None,
    ray_cancel: Any = None,
    inflight_box: list[Any] | None = None,
    timeout_seconds: float | None = DEFAULT_OBSERVE_TIMEOUT_SECONDS,
    call_kwargs: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[bool, Any]:
    fkw, box = {**kwargs, **(call_kwargs or {})}, inflight_box
    is_rem, fn, ref, _ = _rpc_submit(target, method, args, fkw, box, ray_wait)
    if fn is None:
        return is_rem, None
    try:
        res = fn(*args, **fkw)
        if is_rem:
            ref = res
            if box is not None:
                box[0] = ref
            res = _call_ray_get(ray_get or _default_ray_get, ref, timeout_seconds)
            if box is not None:
                box[0] = None
        elif inspect.isawaitable(res):
            res = _run_awaitable_sync(res, timeout_seconds)
        return True, res
    except Exception as exc:
        if _handle_rpc_exc(exc, ref, box if is_rem else None, ray_cancel):
            return True, None
        raise


async def _invoke_maybe_remote_async(
    target: Any,
    method: str,
    *args: Any,
    ray_get: Any = None,
    ray_wait: Any = None,
    ray_cancel: Any = None,
    inflight_box: list[Any] | None = None,
    timeout_seconds: float | None = DEFAULT_OBSERVE_TIMEOUT_SECONDS,
    call_kwargs: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[bool, Any]:
    fkw, box = {**kwargs, **(call_kwargs or {})}, inflight_box
    is_rem, fn, ref, _ = _rpc_submit(target, method, args, fkw, box, ray_wait)
    if fn is None:
        return is_rem, None
    try:
        res = fn(*args, **fkw)
        if is_rem:
            ref = res
            if box is not None:
                box[0] = ref
            res = await asyncio.to_thread(_call_ray_get, ray_get or _default_ray_get, ref, timeout_seconds)
            if box is not None:
                box[0] = None
        elif inspect.isawaitable(res):
            res = await (res if timeout_seconds is None else asyncio.wait_for(res, timeout=timeout_seconds))
        return True, res
    except Exception as exc:
        if _handle_rpc_exc(exc, ref, box if is_rem else None, ray_cancel):
            return True, None
        raise


def _safe_int(val: Any, *, min_val: int = 0) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val >= min_val else None
    if isinstance(val, float) and math.isfinite(val) and val.is_integer() and val >= min_val:
        return int(val)
    return None


def _safe_float(val: Any, *, allow_zero: bool = True) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, int | float):
        return None
    fv = float(val)
    return fv if math.isfinite(fv) and (fv >= 0.0 if allow_zero else fv > 0.0) else None


def _safe_ts(val: Any) -> float | None:
    return None if (val is None or isinstance(val, bool) or not isinstance(val, int | float)) else float(val)


def _safe_int_tuple(raw: Any) -> tuple[int, ...]:
    if not isinstance(raw, list | tuple):
        return ()
    vals = [_safe_int(x) for x in raw]
    return tuple(v for v in vals if v is not None) if all(v is not None for v in vals) else ()


def _parse_rank_pairs(raw: Any, val_fn: Callable[[Any], Any]) -> tuple[tuple[int, Any], ...]:
    if not isinstance(raw, list | tuple):
        return ()
    out: list[tuple[int, Any]] = []
    for item in raw:
        if not isinstance(item, list | tuple) or len(item) != 2:
            return ()
        k, v = _safe_int(item[0]), val_fn(item[1])
        if k is None or v is None:
            return ()
        out.append((k, v))
    return tuple(out)


def _parse_bool_val(v: Any) -> bool | None:
    return v if isinstance(v, bool) else None


def _parse_devs_val(v: Any) -> tuple[int, ...] | None:
    if not isinstance(v, list | tuple):
        return None
    parsed = _safe_int_tuple(v)
    return parsed if len(parsed) == len(v) else None


def _parse_tokens_val(v: Any) -> tuple[tuple[Any, ...], ...] | None:
    if not isinstance(v, list | tuple) or not v:
        return None
    out = []
    for tok in v:
        ok, p = is_valid_placement_token(tok)
        if not ok or p is None:
            return None
        out.append(p)
    return tuple(out)


def _parse_res_val(v: Any) -> tuple[tuple[str, float], ...] | None:
    if not isinstance(v, list | tuple) or not v:
        return None
    out = []
    for kv in v:
        if not isinstance(kv, list | tuple) or len(kv) != 2 or not isinstance(kv[0], str) or not kv[0].strip():
            return None
        fv = _safe_float(kv[1], allow_zero=False)
        if fv is None:
            return None
        out.append((kv[0], fv))
    return tuple(sorted(out))


def _parse_incs_val(v: Any) -> tuple[tuple[str, int, int, int], ...] | None:
    if not isinstance(v, list | tuple) or not v:
        return None
    out = []
    for inc in v:
        if not isinstance(inc, list | tuple) or len(inc) != 4 or not isinstance(inc[0], str) or not inc[0].strip():
            return None
        if type(inc[1]) is not int or inc[1] < 0 or type(inc[2]) is not int or inc[2] <= 0:
            return None
        if type(inc[3]) is not int or inc[3] < 0:
            return None
        out.append((inc[0], inc[1], inc[2], inc[3]))
    return tuple(out)


def _check_unique_ranks_and_seq(raw: Any, parsed: tuple[Any, ...], *, unique_ranks: bool = False) -> bool:
    if raw is None:
        return True
    if not isinstance(raw, list | tuple) or len(parsed) != len(raw):
        return False
    return (len({k for k, _ in parsed}) == len(parsed)) if unique_ranks else True


def _cfg_select(cfg: Any, key: str, default: Any = None) -> Any:
    cur = cfg
    for part in key.split("."):
        if cur is None:
            return default
        if isinstance(cur, Mapping) or hasattr(cur, "get"):
            try:
                cur = cur.get(part, None)
            except Exception:
                return default
        else:
            cur = getattr(cur, part, None)
    return default if cur is None else cur


def _resolve_rollout_replica_size(ro_cfg: Any) -> int:
    tp = _safe_int(_cfg_select(ro_cfg, "tensor_model_parallel_size", 1), min_val=1) or 1
    dp = _safe_int(_cfg_select(ro_cfg, "data_parallel_size", 1), min_val=1) or 1
    pp = _safe_int(_cfg_select(ro_cfg, "pipeline_model_parallel_size", 1), min_val=1) or 1
    if bool(_cfg_select(ro_cfg, "disaggregation.enabled", False)):
        dtp_raw = _cfg_select(ro_cfg, "disaggregation.decode_tensor_model_parallel_size", None)
        dtp = tp if dtp_raw is None else (_safe_int(dtp_raw, min_val=1) or tp)
        pre = _safe_int(_cfg_select(ro_cfg, "disaggregation.prefill_replicas", 1))
        dec = _safe_int(_cfg_select(ro_cfg, "disaggregation.decode_replicas", 1))
        if pre is not None and dec is not None:
            return max(1, (tp * pre + dtp * dec) * dp * pp)
    return max(1, tp * dp * pp)


def _accel_spec(spec: tuple[tuple[str, float], ...]) -> tuple[tuple[str, float], ...]:
    return tuple((k, v) for k, v in spec if k != "CPU")


def _extract_static_ids(items: Any, *, is_pg: bool = False) -> tuple[str, ...]:
    ids: list[str] = []
    if not isinstance(items, list | tuple):
        return ()
    for obj in items:
        raw = inspect.getattr_static(obj, "id", None) if is_pg else getattr(obj, "_actor_id", None)
        hex_fn = None if (raw is None or isinstance(raw, property)) else getattr(raw, "hex", None)
        if callable(hex_fn):
            try:
                val = hex_fn()
            except Exception:
                continue
            if isinstance(val, str) and val.strip():
                ids.append(val)
    return tuple(ids)


def _parse_dataloader_payload(payload: Any) -> DataloaderMetrics:
    if not isinstance(payload, Mapping):
        return DataloaderMetrics()
    raw_ex = payload.get("input_exhausted")
    return DataloaderMetrics(
        sampleable_groups=_safe_int(payload.get("sampleable_groups")),
        outstanding_groups=_safe_int(payload.get("outstanding_groups")),
        unfinished_sessions=_safe_int(payload.get("unfinished_sessions")),
        watermark_sessions=_safe_int(payload.get("watermark_sessions")),
        max_outstanding_groups=_safe_int(payload.get("max_outstanding_groups")),
        completed_groups_in_window=_safe_int(payload.get("completed_groups_in_window")),
        window_duration_seconds=_safe_float(payload.get("window_duration_seconds"), allow_zero=False),
        consumed_groups_total=_safe_int(payload.get("consumed_groups_total")),
        evicted_groups_total=_safe_int(payload.get("evicted_groups_total")),
        consumption_version=_safe_int(payload.get("consumption_version")),
        input_exhausted=raw_ex if isinstance(raw_ex, bool) else None,
        observed_at=_safe_ts(payload.get("observed_at")),
    )


def _parse_rollout_payload(payload: Any) -> RolloutPoolMetrics:
    if not isinstance(payload, Mapping) or payload.get("pool_present") is False:
        return RolloutPoolMetrics()
    invalid = bool(payload.get("placement_invalid", False))
    raw_rids, raw_ws = payload.get("replica_ids"), payload.get("replica_world_sizes")
    rids, ws = _safe_int_tuple(raw_rids), _safe_int_tuple(raw_ws)
    if not _check_unique_ranks_and_seq(raw_rids, rids) or not _check_unique_ranks_and_seq(raw_ws, ws):
        invalid = True
    fields: dict[str, Any] = {}
    for key, fn, uniq in (
        ("inflight_by_replica", _safe_int, False),
        ("replica_active", _parse_bool_val, False),
        ("replica_devices", _parse_devs_val, False),
        ("replica_capacities", _safe_int, False),
        ("replica_health", _parse_bool_val, False),
        ("replica_placements", _parse_tokens_val, True),
        ("replica_bundle_resources", _parse_res_val, True),
        ("replica_actor_incarnations", _parse_incs_val, True),
    ):
        raw_v = payload.get(key)
        parsed = _parse_rank_pairs(raw_v, fn)
        if not _check_unique_ranks_and_seq(raw_v, parsed, unique_ranks=uniq):
            invalid = True
        fields[key] = parsed
    pl = fields["replica_placements"]
    if pl:
        all_t = [t for _, ts in pl for t in ts]
        if len({t[0] for t in all_t}) > 1 or len(set(all_t)) != len(all_t):
            invalid = True
            fields["replica_placements"] = ()
    incs = fields["replica_actor_incarnations"]
    if incs:
        aids = [inc[0] for _, grp in incs for inc in grp]
        if len(set(aids)) != len(aids):
            invalid = True
            fields["replica_actor_incarnations"] = ()
    return RolloutPoolMetrics(
        active_replicas=_safe_int(payload.get("active_replicas")),
        total_replicas=_safe_int(payload.get("total_replicas")),
        total_inflight_requests=_safe_int(payload.get("total_inflight_requests")),
        replica_ids=rids,
        replica_world_sizes=ws,
        placement_invalid=invalid,
        max_concurrent_requests_per_replica=_safe_int(payload.get("max_concurrent_requests_per_replica"), min_val=1),
        rollouter_idle_ratio=_safe_float(payload.get("rollouter_idle_ratio"), allow_zero=True),
        observed_at=_safe_ts(payload.get("observed_at")),
        **fields,
    )


@runtime_checkable
class DataloaderObserverProtocol(Protocol):
    def read_dataloader_metrics(self) -> DataloaderMetrics: ...


@runtime_checkable
class RolloutPoolObserverProtocol(Protocol):
    def read_rollout_metrics(self) -> RolloutPoolMetrics: ...


@runtime_checkable
class TrainerObserverProtocol(Protocol):
    def read_trainer_metrics(self) -> TrainerMetrics: ...
    def read_topology(self, rollout_metrics: RolloutPoolMetrics) -> AllocationTopology: ...
    def read_generation_and_version(self) -> tuple[int, int]: ...


@runtime_checkable
class MultiTurnObserverProtocol(Protocol):
    def read_multiturn_metrics(self) -> MultiTurnMetrics: ...


class StreamingDataloaderObserverAdapter:
    """Strictly passive adapter over ``StreamingDataloaderAsync``."""

    def __init__(
        self,
        dataloader: Any,
        *,
        partition_id: str = "train",
        consumption_version_getter: Callable[[], int] | None = None,
        ray_get: Callable[..., Any] | None = None,
        ray_wait: Callable[..., Any] | None = None,
        ray_cancel: Callable[..., Any] | None = None,
        timeout_seconds: float | None = DEFAULT_OBSERVE_TIMEOUT_SECONDS,
    ) -> None:
        self._dataloader, self._partition_id, self._ver_getter = dataloader, partition_id, consumption_version_getter
        self._ray_get, self._ray_wait, self._ray_cancel = ray_get, ray_wait, ray_cancel
        self._inflight, self._timeout = [None], timeout_seconds

    def _call_kwargs(self) -> dict[str, Any]:
        ver = None if self._ver_getter is None else _safe_int(self._ver_getter())
        attr = getattr(self._dataloader, "get_elasticity_metrics", None)
        if ver is None or attr is None:
            return {}
        ok = callable(getattr(attr, "remote", None)) or _accepts_kwarg(attr, "consumption_version")
        return {"consumption_version": ver} if ok else {}

    def read_dataloader_metrics(self) -> DataloaderMetrics:
        if self._dataloader is None:
            return DataloaderMetrics()
        ok, data = _invoke_maybe_remote(
            self._dataloader, "get_elasticity_metrics", self._partition_id, **_rpc_kw(self, self._call_kwargs())
        )
        return _parse_dataloader_payload(data) if ok else DataloaderMetrics()

    async def read_dataloader_metrics_async(self) -> DataloaderMetrics:
        if self._dataloader is None:
            return DataloaderMetrics()
        ok, data = await _invoke_maybe_remote_async(
            self._dataloader, "get_elasticity_metrics", self._partition_id, **_rpc_kw(self, self._call_kwargs())
        )
        return _parse_dataloader_payload(data) if ok else DataloaderMetrics()


class LLMServerManagerObserverAdapter:
    """Read-only adapter over ``LLMServerManager`` with non-PD ``RolloutPoolTargets`` fallback."""

    def __init__(
        self,
        llm_server_manager: Any,
        *,
        pool_name: str = "standalone",
        disaggregation_enabled: bool | None = None,
        ray_get: Callable[..., Any] | None = None,
        ray_wait: Callable[..., Any] | None = None,
        ray_cancel: Callable[..., Any] | None = None,
        timeout_seconds: float | None = DEFAULT_OBSERVE_TIMEOUT_SECONDS,
    ) -> None:
        self._manager, self._pool_name, self._disagg = llm_server_manager, pool_name, disaggregation_enabled
        self._ray_get, self._ray_wait, self._ray_cancel = ray_get, ray_wait, ray_cancel
        self._inflight, self._timeout = [None], timeout_seconds

    def _metrics_call_kwargs(self) -> dict[str, Any]:
        attr = getattr(self._manager, "get_elasticity_metrics", None)
        return (
            {"timeout_seconds": self._timeout}
            if (self._timeout is not None and attr is not None and _accepts_kwarg(attr, "timeout_seconds"))
            else {}
        )

    def _fallback(self, ok_t: bool, targets: Any) -> RolloutPoolMetrics:
        if self._disagg is not False or not ok_t or targets is None:
            return RolloutPoolMetrics()
        raw_ws = getattr(targets, "replica_world_sizes", None)
        ws = _safe_int_tuple(raw_ws) if isinstance(raw_ws, list | tuple) else ()
        return RolloutPoolMetrics(total_replicas=len(ws), replica_world_sizes=ws) if ws else RolloutPoolMetrics()

    def read_rollout_metrics(self) -> RolloutPoolMetrics:
        if self._manager is None:
            return RolloutPoolMetrics()
        ok, data = _invoke_maybe_remote(
            self._manager, "get_elasticity_metrics", self._pool_name, **_rpc_kw(self, self._metrics_call_kwargs())
        )
        if ok:
            return _parse_rollout_payload(data)
        if self._disagg is not False:
            return RolloutPoolMetrics()
        ok_t, tgts = _invoke_maybe_remote(
            self._manager,
            "get_pool_weight_transfer_targets",
            self._pool_name,
            ray_get=self._ray_get,
            timeout_seconds=self._timeout,
        )
        return self._fallback(ok_t, tgts)

    async def read_rollout_metrics_async(self) -> RolloutPoolMetrics:
        if self._manager is None:
            return RolloutPoolMetrics()
        ok, data = await _invoke_maybe_remote_async(
            self._manager, "get_elasticity_metrics", self._pool_name, **_rpc_kw(self, self._metrics_call_kwargs())
        )
        if ok:
            return _parse_rollout_payload(data)
        if self._disagg is not False:
            return RolloutPoolMetrics()
        ok_t, tgts = await _invoke_maybe_remote_async(
            self._manager,
            "get_pool_weight_transfer_targets",
            self._pool_name,
            ray_get=self._ray_get,
            timeout_seconds=self._timeout,
        )
        return self._fallback(ok_t, tgts)


class SeparateAsyncTrainerObserverAdapter:
    """Stateless read-only adapter over ``PPOTrainerSeparateAsync``."""

    def __init__(
        self,
        trainer: Any,
        elasticity_config: ElasticityConfig,
        *,
        clock: Callable[[], float] = time.time,
        timeout_seconds: float | None = DEFAULT_OBSERVE_TIMEOUT_SECONDS,
    ) -> None:
        self._trainer = trainer
        self._cfg = elasticity_config
        self._clock = clock
        self._timeout = timeout_seconds

    def _passive_metric(self, key: str) -> float | None:
        m = getattr(self._trainer, "_pending_sync_metrics", None)
        return _safe_float(m[key], allow_zero=True) if isinstance(m, Mapping) and key in m else None

    def read_trainer_metrics(self, *, now: float | None = None) -> TrainerMetrics:
        t = self._trainer
        raw = getattr(t, "timing_raw", None)
        timing = raw if isinstance(raw, Mapping) else {}
        if hasattr(t, "_last_step_sample_wait_seconds"):
            wait = t._last_step_sample_wait_seconds
        elif hasattr(t, "_step_sample_wait_seconds"):
            wait = t._step_sample_wait_seconds
        else:
            wait = timing.get("gen")
        ps = _safe_int(getattr(t, "parameter_sync_step", 1), min_val=1) or 1
        upd = _safe_float(timing.get("update_actor"), allow_zero=False)
        gs, total = _safe_int(getattr(t, "global_steps", None)), _safe_int(getattr(t, "total_training_steps", None))
        prep_ov = _safe_float(getattr(t, "_elasticity_prepared_overlap_seconds", 0.0), allow_zero=True) or 0.0
        return TrainerMetrics(
            sample_wait_seconds=_safe_float(wait, allow_zero=True),
            update_duration_seconds=(upd / ps) if upd is not None else None,
            global_step=gs,
            optimizer_update=gs * ps if gs is not None else None,
            remaining_updates=max(0, (total - gs) * ps) if (gs is not None and total is not None) else None,
            weight_sync_seconds=_safe_float(timing.get("update_weights"), allow_zero=True),
            prepared_overlap_seconds=prep_ov,
            trainer_idle_ratio=self._passive_metric("separate_async/trainer/idle_ratio"),
            checkpoint_in_progress=bool(getattr(t, "_elasticity_checkpoint_active", False)),
            validation_in_progress=bool(getattr(t, "_elasticity_validation_active", False)),
            recovery_in_progress=bool(getattr(t, "_elasticity_recovery_active", False)),
            observed_at=float(self._clock()) if now is None else float(now),
        )

    def read_rollouter_idle_ratio(self) -> float | None:
        return self._passive_metric("separate_async/rollouter/idle_ratio")

    def _parse_int_groups(
        self, raw: Any, tr_gpus: int, total: int, shard: int, tr_reps: int
    ) -> tuple[str, tuple[tuple[int, tuple[int, ...]], ...]]:
        if raw is None:
            return "absent", ()
        if not isinstance(raw, list | tuple) or not raw:
            return "invalid", ()
        if all(isinstance(x, list | tuple) and len(x) == 2 for x in raw):
            seen_d, seen_r, groups = set(), set(), []
            for rid_raw, devs_raw in raw:
                rid = _safe_int(rid_raw)
                if rid is None or rid in seen_r or not isinstance(devs_raw, list | tuple) or len(devs_raw) != shard:
                    return "invalid", ()
                seen_r.add(rid)
                grp = _parse_devs_val(devs_raw)
                if grp is None or any(d >= total or d in seen_d for d in grp):
                    return "invalid", ()
                seen_d.update(grp)
                groups.append((rid, grp))
            return ("ok", tuple(groups)) if len(seen_r) == tr_reps else ("invalid", ())
        if tr_reps != 1 or tr_gpus != shard:
            return "invalid", ()
        flat = _parse_devs_val(raw)
        if flat is None or len(flat) != tr_gpus or len(set(flat)) != tr_gpus or any(d >= total for d in flat):
            return "invalid", ()
        return "ok", ((0, flat),)

    def _read_explicit_int(
        self, actor_pool: Any, actor_wg: Any, wg_pool: Any, tr_gpus: int, total: int, shard: int, tr_reps: int
    ) -> tuple[str, tuple[tuple[int, tuple[int, ...]], ...] | None]:
        found = []
        for src in (actor_pool, actor_wg, wg_pool):
            for attr in ("device_ids", "accelerator_ids"):
                st, grp = self._parse_int_groups(
                    getattr(src, attr, None) if src else None, tr_gpus, total, shard, tr_reps
                )
                if st == "invalid":
                    return "invalid", None
                if st == "ok":
                    found.append(grp)
        if not found:
            return "absent", None
        ref = {rid: set(devs) for rid, devs in found[0]}
        return ("ok", found[0]) if all({rid: set(d) for rid, d in g} == ref for g in found[1:]) else ("invalid", None)

    def _snapshot_binding(self, tr_nnodes: int, tr_gpus: int, total: int, shard: int, tr_reps: int) -> tuple[bool, Any]:
        from verl.workers.rollout.llm_server import _extract_pg_handle_bundle_count

        rp_mgr = getattr(self._trainer, "resource_pool_manager", None)
        rp_dict = getattr(rp_mgr, "resource_pool_dict", None) if rp_mgr else None
        if isinstance(rp_dict, Mapping) and (set(rp_dict) - {"global_pool"}):
            return False, None
        ap = rp_dict.get("global_pool") if isinstance(rp_dict, Mapping) else None
        wg = getattr(self._trainer, "actor_rollout_wg", None)
        wp = getattr(wg, "resource_pool", None) if wg else None
        ws = getattr(wg, "workers", None) if wg else None
        w_sig = (ws is None, len(ws) if isinstance(ws, list | tuple) else None, _extract_static_ids(ws))
        p_sigs = []
        for pool in (ap, wp):
            if pool is None:
                p_sigs.append(None)
                continue
            store = getattr(pool, "store", None)
            if store is not None and (
                not isinstance(store, list | tuple)
                or not store
                or any(type(x) is not int or x < 0 for x in store)
                or sum(store) != tr_gpus
            ):
                return False, None
            pgs = getattr(pool, "pgs", None)
            if pgs is not None and store is not None and len(store) != tr_nnodes:
                return False, None
            hc = tuple(_extract_pg_handle_bundle_count(pg) for pg in pgs) if isinstance(pgs, list | tuple) else ()
            p_sigs.append((_extract_static_ids(pgs, is_pg=True), tuple(store) if store is not None else None, hc))
        int_st, int_grp = self._read_explicit_int(ap, wg, wp, tr_gpus, total, shard, tr_reps)
        raw_exp = getattr(self._trainer, "_elasticity_device_assignments", None)
        if raw_exp is not None and (
            not isinstance(raw_exp, list | tuple)
            or not raw_exp
            or not all(isinstance(d, DeviceAssignment) for d in raw_exp)
        ):
            return False, None
        exp_sig = (
            None
            if raw_exp is None
            else tuple((d.device_id, d.owner, d.replica_id, d.healthy, d.protected, d.physical_id) for d in raw_exp)
        )
        return (int_st != "invalid"), (w_sig, tuple(p_sigs), int_st, int_grp, exp_sig)

    def _blocking_exec(self):
        from verl.workers.rollout.llm_server import _BoundedBlockingExecutor

        ex = getattr(self, "_blocking_executor", None)
        if ex is None:
            ex = _BoundedBlockingExecutor(max_workers=2, prefix="elasticity_tr_gcs")
            self._blocking_executor = ex
        return ex

    def _make_deadline(self) -> float | None:
        t = getattr(self, "_timeout", None)
        if t is None:
            return None
        valid = not isinstance(t, bool) and isinstance(t, int | float) and math.isfinite(float(t)) and float(t) > 0.0
        return time.monotonic() + (float(t) if valid else 0.0)

    def _read_pg_binding(
        self, ap: Any, wp: Any, tr_nnodes: int, tr_gpus: int, shard: int, tr_reps: int, *, deadline: float | None = None
    ) -> tuple[str, tuple[tuple[Any, ...], ...], set[str], tuple[tuple[str, float], ...] | None, dict[str, int | None]]:
        from verl.workers.rollout.llm_server import _extract_pg_bundle_placements_detailed

        eff_dl = deadline if deadline is not None else self._make_deadline()
        cache: dict[int, Any] = {}
        groups, pg_ids, pg_counts, spec, seen = [], set(), {}, None, set()
        for src in (ap, wp):
            if src is None or id(src) in seen:
                continue
            seen.add(id(src))
            store = getattr(src, "store", None)
            if store is not None and (
                not isinstance(store, list | tuple)
                or not store
                or any(type(x) is not int or x < 0 for x in store)
                or sum(store) != tr_gpus
            ):
                return "invalid", (), set(), None, {}
            if getattr(src, "pgs", None) is None:
                continue
            try:
                st, toks, pids, sp, cnts = (
                    _extract_pg_bundle_placements_detailed(src, tr_gpus, pg_table_cache=cache)
                    if eff_dl is None
                    else self._blocking_exec().run_sync(
                        lambda _s=src: _extract_pg_bundle_placements_detailed(_s, tr_gpus, pg_table_cache=cache),
                        eff_dl,
                    )
                )
            except TimeoutError:
                return "invalid", (), set(), None, {}
            if st == "invalid":
                return "invalid", (), set(), None, {}
            if st != "ok":
                continue
            if store is not None and len(store) != tr_nnodes:
                return "invalid", (), set(), None, {}
            grp = _partition_trainer_slots(toks, tr_gpus, shard, tr_reps)
            if grp is None or (spec is not None and sp is not None and spec != sp):
                return "invalid", (), set(), None, {}
            spec = sp if sp is not None else spec
            groups.append(grp)
            pg_ids.update(pids)
            for k, v in cnts.items():
                if k in pg_counts and pg_counts[k] is not None and v is not None and pg_counts[k] != v:
                    return "invalid", (), set(), None, {}
                if k not in pg_counts or (pg_counts[k] is None and v is not None):
                    pg_counts[k] = v
        if not groups:
            return "absent", (), set(), None, {}
        ref = {rid: set(toks) for rid, toks in groups[0]}
        if any({rid: set(t) for rid, t in g} != ref for g in groups[1:]):
            return "invalid", (), set(), None, {}
        return "ok", tuple(t for _, ts in groups[0] for t in ts), pg_ids, spec, pg_counts

    def _read_workers(
        self,
        wg: Any,
        tr_gpus: int,
        shard: int,
        tr_reps: int,
        exp_toks: tuple[Any, ...],
        pg_counts: dict[str, int | None],
        *,
        deadline: float | None = None,
    ) -> tuple[str, tuple[tuple[int, tuple[Any, ...]], ...] | None, set[str], tuple[tuple[str, int, int, int], ...]]:
        import ray

        from verl.workers.rollout.llm_server import (
            _get_live_actor_state,
            _parse_worker_placement_rows,
            _read_worker_placement_info,
            _reconcile_workers_with_pg_slots,
        )

        workers = getattr(wg, "workers", None) if wg is not None else None
        if workers is None or (isinstance(workers, list | tuple) and not workers):
            return "absent", None, set(), ()
        if (
            not isinstance(workers, list | tuple)
            or len(workers) != tr_gpus
            or not all(isinstance(w, ray.actor.ActorHandle) for w in workers)
        ):
            return "invalid", None, set(), ()
        eff_dl = deadline if deadline is not None else self._make_deadline()

        def _live() -> list[Any]:
            fn = lambda: [_get_live_actor_state(w) for w in workers]  # noqa: E731
            return fn() if eff_dl is None else self._blocking_exec().run_sync(fn, eff_dl)

        try:
            pre = _live()
        except TimeoutError:
            return "invalid", None, set(), ()
        if any(s[0] != "alive" or s[1] is None or s[2] is None for s in pre) or len({s[1] for s in pre}) != tr_gpus:
            return "invalid", None, set(), ()
        rem = None if eff_dl is None else (eff_dl - time.monotonic())
        if rem is not None and rem <= 0.0:
            return "invalid", None, set(), ()
        refs: list[Any] = []
        try:
            refs = [w.__ray_call__.remote(_read_worker_placement_info) for w in workers]
            infos = _call_ray_get(ray.get, refs, rem)
        except Exception as exc:
            if _is_timeout_error(exc):
                for ref in refs:
                    _best_effort_ray_cancel(ref)
            return "invalid", None, set(), ()
        try:
            post = _live()
        except TimeoutError:
            return "invalid", None, set(), ()
        if any(s[0] != "alive" or s[2] is None for s in post) or tuple(s[2] for s in post) != tuple(s[2] for s in pre):
            return "invalid", None, set(), ()
        ok_rows, rows = _parse_worker_placement_rows(infos, tuple(s[2] for s in post))
        if not ok_rows or not _verify_trainer_rank_group_pg_boundaries(
            rows, exp_toks, pg_counts if exp_toks else None, tr_gpus, shard, tr_reps
        ):
            return "invalid", None, set(), ()
        rec_ok, accels, obs_pgs, incs = _reconcile_workers_with_pg_slots(
            rows, exp_toks, pg_counts if exp_toks else None
        )
        if not rec_ok:
            return "invalid", None, set(), ()
        if accels is not None:
            grp = _partition_trainer_slots(accels, tr_gpus, shard, tr_reps)
            return ("ok_accel", grp, obs_pgs, incs) if grp is not None else ("invalid", None, set(), ())
        return "ok_pg_only", None, obs_pgs, incs

    def _resolve_device_assignments_with_namespace(
        self,
        ro: RolloutPoolMetrics,
        *,
        cfg: Any,
        trainer_nnodes: int,
        rollout_nnodes: int,
        trainer_gpus: int,
        total_devices: int,
        shard_group_size: int,
        rollout_replica_size: int,
        train_replicas: int,
        rollout_replicas: int,
        protected_set: set[int],
    ) -> tuple[tuple[DeviceAssignment, ...], bool, DeviceNamespace | None]:
        """Resolve one canonical job-wide device map and namespace; fail closed on conflict."""
        rp_mgr = getattr(self._trainer, "resource_pool_manager", None)
        rp_dict = getattr(rp_mgr, "resource_pool_dict", None) if rp_mgr else None
        ap = rp_dict.get("global_pool") if isinstance(rp_dict, Mapping) else None
        wg = getattr(self._trainer, "actor_rollout_wg", None)
        wp = getattr(wg, "resource_pool", None) if wg else None
        # Mirror trainer_base.py:1005-1014 extra-pool rejection across all placement paths.
        extra_rp = bool(_cfg_select(cfg, "reward.reward_model.enable_resource_pool", False)) or bool(
            _cfg_select(cfg, "distillation.enable", False)
        )
        if ro.placement_invalid or extra_rp or (isinstance(rp_dict, Mapping) and (set(rp_dict) - {"global_pool"})):
            return (), True, None
        health_map = dict(ro.replica_health)
        if len(health_map) != len(ro.replica_health) or any(
            type(r) is not int or r < 0 or type(h) is not bool for r, h in ro.replica_health
        ):
            return (), True, None
        if ro.replica_ids and (
            len(set(ro.replica_ids)) != rollout_replicas
            or len(ro.replica_ids) != rollout_replicas
            or any(type(r) is not int or r < 0 for r in ro.replica_ids)
        ):
            return (), True, None
        if ro.replica_world_sizes and (
            len(ro.replica_world_sizes) != rollout_replicas
            or any(type(w) is not int or w != rollout_replica_size for w in ro.replica_world_sizes)
        ):
            return (), True, None
        r_tok_map: dict[int, tuple[tuple[Any, ...], ...]] = {}
        if ro.replica_placements:
            all_r_toks: list[tuple[Any, ...]] = []
            for r, ts in ro.replica_placements:
                if (
                    type(r) is not int
                    or r < 0
                    or r in r_tok_map
                    or not isinstance(ts, list | tuple)
                    or len(ts) != rollout_replica_size
                ):
                    return (), True, None
                parsed_ts = []
                for tok in ts:
                    ok_t, p_t = is_valid_placement_token(tok)
                    if not ok_t or p_t is None:
                        return (), True, None
                    parsed_ts.append(p_t)
                r_tok_map[r] = tuple(parsed_ts)
                all_r_toks.extend(parsed_ts)
            if (
                len(r_tok_map) != rollout_replicas
                or len({t[0] for t in all_r_toks}) != 1
                or len(set(all_r_toks)) != len(all_r_toks)
                or (ro.replica_ids and set(r_tok_map) != set(ro.replica_ids))
                or any(r not in r_tok_map for r in health_map)
            ):
                return (), True, None
        ro_spec = None
        if ro.replica_bundle_resources:
            br_map = dict(ro.replica_bundle_resources)
            if len(br_map) != rollout_replicas or len(set(br_map.values())) != 1:
                return (), True, None
            if (r_tok_map and set(br_map) != set(r_tok_map)) or (ro.replica_ids and set(br_map) != set(ro.replica_ids)):
                return (), True, None
            ro_spec = next(iter(br_map.values()))
        ro_aids: set[str] = set()
        if ro.replica_actor_incarnations:
            seen_inc_r: set[int] = set()
            for r, incs in ro.replica_actor_incarnations:
                if (
                    type(r) is not int
                    or r < 0
                    or r in seen_inc_r
                    or not isinstance(incs, list | tuple)
                    or len(incs) != rollout_replica_size
                    or (ro.replica_ids and r not in ro.replica_ids)
                    or (r_tok_map and r not in r_tok_map)
                ):
                    return (), True, None
                seen_inc_r.add(r)
                for inc in incs:
                    if (
                        not isinstance(inc, list | tuple)
                        or len(inc) != 4
                        or not isinstance(inc[0], str)
                        or not inc[0].strip()
                        or type(inc[1]) is not int
                        or inc[1] < 0
                        or type(inc[2]) is not int
                        or inc[2] <= 0
                        or type(inc[3]) is not int
                        or inc[3] < 0
                    ):
                        return (), True, None
                    ro_aids.add(inc[0])
            if len(ro.replica_actor_incarnations) > rollout_replicas or len(ro_aids) != sum(
                len(incs) for _, incs in ro.replica_actor_incarnations
            ):
                return (), True, None

        ok_pre, sig_pre = self._snapshot_binding(
            trainer_nnodes, trainer_gpus, total_devices, shard_group_size, train_replicas
        )
        if not ok_pre:
            return (), True, None
        _, tr_int = self._read_explicit_int(ap, wg, wp, trainer_gpus, total_devices, shard_group_size, train_replicas)
        deadline = self._make_deadline()
        pg_st, exp_pg_toks, tr_pg_ids, tr_spec, tr_pg_cnts = self._read_pg_binding(
            ap, wp, trainer_nnodes, trainer_gpus, shard_group_size, train_replicas, deadline=deadline
        )
        if pg_st == "invalid":
            return (), True, None
        tr_pg_grp = (
            _partition_trainer_slots(exp_pg_toks, trainer_gpus, shard_group_size, train_replicas)
            if exp_pg_toks
            else None
        )
        w_st, w_acc, w_pg_ids, w_incs = self._read_workers(
            wg, trainer_gpus, shard_group_size, train_replicas, exp_pg_toks, tr_pg_cnts, deadline=deadline
        )
        ok_post, sig_post = self._snapshot_binding(
            trainer_nnodes, trainer_gpus, total_devices, shard_group_size, train_replicas
        )
        if w_st == "invalid" or not ok_post or sig_post != sig_pre:
            return (), True, None
        tr_ray = pg_st == "ok" or w_st != "absent"
        if w_st != "absent":
            if (
                len(w_incs) != trainer_gpus
                or (tr_pg_ids and w_pg_ids != tr_pg_ids)
                or not {i[0] for i in w_incs}.isdisjoint(ro_aids)
            ):
                return (), True, None
            if tr_spec is not None and ((w_st == "ok_accel") != any(k != "CPU" for k, _ in tr_spec)):
                return (), True, None

        raw_exp = getattr(self._trainer, "_elasticity_device_assignments", None)
        exp_map, exp_tr, exp_ro, exp_h = (), {}, {}, {}
        if raw_exp is not None:
            seen_e = set()
            for d in raw_exp:
                if (
                    type(d.device_id) is not int
                    or not (0 <= d.device_id < total_devices)
                    or d.device_id in seen_e
                    or d.owner not in ("train", "rollout")
                    or type(d.replica_id) is not int
                    or d.replica_id < 0
                ):
                    return (), True, None
                seen_e.add(d.device_id)
                if d.owner == "train":
                    exp_tr.setdefault(d.replica_id, set()).add(d.device_id)
                else:
                    exp_ro.setdefault(d.replica_id, set()).add(d.device_id)
                    exp_h[d.replica_id] = exp_h.get(d.replica_id, True) and bool(d.healthy)
            if (
                len(raw_exp) != total_devices
                or len(exp_tr) != train_replicas
                or len(exp_ro) != rollout_replicas
                or any(len(s) != shard_group_size for s in exp_tr.values())
            ):
                return (), True, None
            if (ro.replica_ids and set(exp_ro) != set(ro.replica_ids)) or (
                tr_int is not None and {r: set(ds) for r, ds in tr_int} != exp_tr
            ):
                return (), True, None
            if ro.replica_devices and (
                len(ro.replica_devices) != rollout_replicas
                or any(r not in exp_ro or set(ds) != exp_ro[r] for r, ds in ro.replica_devices)
            ):
                return (), True, None
            if any(exp_h.get(r) != h for r, h in health_map.items()):
                return (), True, None
            exp_map = tuple(raw_exp)

        int_st, int_map = self._build_int_map(
            ro,
            tr_int,
            exp_tr,
            bool(exp_map),
            tr_ray,
            health_map,
            trainer_nnodes,
            rollout_nnodes,
            trainer_gpus,
            total_devices,
            shard_group_size,
            rollout_replica_size,
            train_replicas,
            rollout_replicas,
            protected_set,
        )
        if int_st == "invalid":
            return (), True, None
        ray_st, ray_map, ray_ns = self._build_ray_map(
            ro,
            r_tok_map,
            w_st,
            w_acc,
            w_incs,
            tr_pg_grp,
            tr_int,
            tr_spec,
            ro_spec,
            health_map,
            trainer_nnodes,
            rollout_nnodes,
            total_devices,
            shard_group_size,
            train_replicas,
            protected_set,
        )
        if ray_st == "invalid":
            return (), True, None

        def _reconcile_tr(devs: tuple[DeviceAssignment, ...]) -> tuple[bool, tuple[DeviceAssignment, ...]]:
            if not tr_ray:
                return True, devs
            if (
                w_st != "ok_accel"
                or w_acc is None
                or len(w_incs) != trainer_gpus
                or len({t[1] for _, ts in w_acc for t in ts}) != 1
                or not all(t[2][0] == 0 for _, ts in w_acc for t in ts)
            ):
                return False, ()
            live_phys, off = {}, 0
            for rid, ts in w_acc:
                for tok in ts:
                    key = (rid, int(tok[2][1]))
                    if key in live_phys:
                        return False, ()
                    live_phys[key] = format_physical_placement_id(tok, w_incs[off])
                    off += 1
            matched, out = set(), []
            for d in devs:
                if d.owner == "train":
                    exp_p = live_phys.get((d.replica_id, d.device_id)) if d.replica_id is not None else None
                    if exp_p is None or (
                        d.physical_id is not None and (type(d.physical_id) is not str or d.physical_id != exp_p)
                    ):
                        return False, ()
                    matched.add((d.replica_id, d.device_id))
                    out.append(replace(d, physical_id=exp_p))
                else:
                    out.append(d)
            return (True, tuple(out)) if matched == set(live_phys) else (False, ())

        id_set = lambda ds: {(d.owner, d.replica_id, d.device_id, d.healthy) for d in ds}  # noqa: E731
        if exp_map:
            if int_st == "ok" and id_set(exp_map) != id_set(int_map):
                return (), True, None
            if ray_st == "ok":
                if ray_ns != "int_device_id" or id_set(exp_map) != id_set(ray_map):
                    return (), True, None
                by_id = {d.device_id: d for d in exp_map}
                merged = []
                for rd in ray_map:
                    ed = by_id.get(rd.device_id)
                    if ed is None or (
                        ed.physical_id is not None
                        and (type(ed.physical_id) is not str or ed.physical_id != rd.physical_id)
                    ):
                        return (), True, None
                    merged.append(replace(rd, protected=bool(rd.protected or ed.protected)))
                return tuple(merged), False, "int_device_id"
            if r_tok_map:
                return (), True, None
            ok_r, enriched = _reconcile_tr(exp_map)
            return (
                (enriched, False, "int_device_id")
                if (ok_r and trainer_nnodes == 1 and rollout_nnodes == 1)
                else ((), True, None)
            )
        if int_st == "ok" and ray_st == "ok":
            return (
                (ray_map, False, "int_device_id")
                if (ray_ns == "int_device_id" and id_set(int_map) == id_set(ray_map))
                else ((), True, None)
            )
        if ray_st == "ok" and ray_ns is not None:
            if tr_int is not None:
                ray_tr: dict[int, set[int]] = {}
                for d in ray_map:
                    if d.owner == "train" and d.replica_id is not None:
                        ray_tr.setdefault(d.replica_id, set()).add(d.device_id)
                if ray_ns != "int_device_id" or {r: set(ds) for r, ds in tr_int} != ray_tr:
                    return (), True, None
            return ray_map, False, ray_ns
        if int_st == "ok":
            if r_tok_map:
                return (), True, None
            ok_r, enriched = _reconcile_tr(int_map)
            return (
                (enriched, False, "int_device_id")
                if (ok_r and trainer_nnodes == 1 and rollout_nnodes == 1)
                else ((), True, None)
            )
        return (), False, None

    def _build_int_map(
        self,
        ro: RolloutPoolMetrics,
        tr_int: Any,
        exp_tr: dict[int, set[int]],
        has_exp: bool,
        tr_ray: bool,
        health_map: dict[int, bool],
        tr_nnodes: int,
        ro_nnodes: int,
        tr_gpus: int,
        total: int,
        shard: int,
        ro_ws: int,
        tr_reps: int,
        ro_reps: int,
        prot: set[int],
    ) -> tuple[str, tuple[DeviceAssignment, ...]]:
        if not ro.replica_devices:
            return "absent", ()
        r_map = dict(ro.replica_devices)
        if ro_reps <= 0 or len(r_map) != len(ro.replica_devices) or len(r_map) != ro_reps:
            return "invalid", ()
        if (ro.replica_ids and set(r_map) != set(ro.replica_ids)) or any(r not in r_map for r in health_map):
            return "invalid", ()
        ro_out, ro_devs = [], set()
        for rid, devs in r_map.items():
            if len(devs) != ro_ws or len(set(devs)) != ro_ws or any(not (0 <= d < total) or d in ro_devs for d in devs):
                return "invalid", ()
            ro_devs.update(devs)
            ro_out.extend(DeviceAssignment(d, "rollout", rid, health_map.get(rid, True), d in prot) for d in devs)
        if tr_int is not None:
            tr_src = list(tr_int)
        elif has_exp:
            tr_src = list(exp_tr.items())
        elif tr_ray or not (
            tr_nnodes == 1 and ro_nnodes == 1 and tr_reps == 1 and tr_gpus == shard and len(ro_devs) == total - tr_gpus
        ):
            return "absent", ()
        else:
            tr_src = [(0, tuple(sorted(set(range(total)) - ro_devs)))]
        tr_out = []
        for rid, devs in tr_src:
            if any(d in ro_devs for d in devs):
                return "invalid", ()
            tr_out.extend(DeviceAssignment(d, "train", rid, True, d in prot) for d in devs)
        if len(tr_out) + len(ro_out) != total:
            return "invalid", ()
        return "ok", tuple(sorted(tr_out + ro_out, key=lambda d: d.device_id))

    def _build_ray_map(
        self,
        ro: RolloutPoolMetrics,
        r_tok_map: dict[int, tuple[Any, ...]],
        w_st: str,
        w_acc: Any,
        w_incs: tuple[Any, ...],
        tr_pg_grp: Any,
        tr_int: Any,
        tr_spec: Any,
        ro_spec: Any,
        health_map: dict[int, bool],
        tr_nnodes: int,
        ro_nnodes: int,
        total: int,
        shard: int,
        tr_reps: int,
        prot: set[int],
    ) -> tuple[str, tuple[DeviceAssignment, ...], DeviceNamespace | None]:
        if not r_tok_map:
            return "absent", (), None
        ro_kind = next(iter({t[0] for ts in r_tok_map.values() for t in ts}))
        if ro_kind == "accel":
            if w_st == "ok_accel":
                tr_grp = w_acc
            elif w_st == "absent" and tr_pg_grp is None:
                return "absent", (), None
            else:
                return "invalid", (), None
        elif w_st == "ok_accel":
            return "invalid", (), None
        elif tr_pg_grp is not None:
            tr_grp = tr_pg_grp
        elif tr_int is not None or w_st == "absent":
            return "absent", (), None
        else:
            return "invalid", (), None
        if tr_spec is not None and ro_spec is not None:
            ta, ra = _accel_spec(tr_spec), _accel_spec(ro_spec)
            if (ta or ra) and ta != ra or (not (ta or ra) and tr_spec != ro_spec):
                return "invalid", (), None
        tr_toks = [t for _, ts in tr_grp for t in ts]
        ro_toks = [t for ts in r_tok_map.values() for t in ts]
        all_toks = tr_toks + ro_toks
        if (
            len(tr_grp) != tr_reps
            or len({r for r, _ in tr_grp}) != tr_reps
            or any(len(ts) != shard or len(set(ts)) != shard for _, ts in tr_grp)
        ):
            return "invalid", (), None
        if (
            len(all_toks) != total
            or len(set(all_toks)) != total
            or len({t[1] for t in tr_toks}) != tr_nnodes
            or len({t[1] for t in ro_toks}) != ro_nnodes
        ):
            return "invalid", (), None
        ns_ok, ns, tok_to_id = derive_ray_device_namespace_and_ids(all_toks, total)
        if not ns_ok or ns is None:
            return "invalid", (), None
        ro_incs = dict(ro.replica_actor_incarnations)
        out, off = [], 0
        for rid, ts in tr_grp:
            for tok in ts:
                did = tok_to_id[tok]
                inc = w_incs[off] if off < len(w_incs) else None
                off += 1
                out.append(
                    DeviceAssignment(did, "train", rid, True, did in prot, format_physical_placement_id(tok, inc))
                )
        for rid, ts in r_tok_map.items():
            incs = ro_incs.get(rid, ())
            for i, tok in enumerate(ts):
                did = tok_to_id[tok]
                inc = incs[i] if i < len(incs) else None
                out.append(
                    DeviceAssignment(
                        did,
                        "rollout",
                        rid,
                        health_map.get(rid, True),
                        did in prot,
                        format_physical_placement_id(tok, inc),
                    )
                )
        return "ok", tuple(sorted(out, key=lambda d: d.device_id)), ns

    def _resolve_device_assignments_with_status(
        self, ro: RolloutPoolMetrics, **kw: Any
    ) -> tuple[tuple[DeviceAssignment, ...], bool]:
        devs, inv, _ = self._resolve_device_assignments_with_namespace(ro, **kw)
        return devs, inv

    def _resolve_device_assignments(self, ro: RolloutPoolMetrics, **kw: Any) -> tuple[DeviceAssignment, ...]:
        return self._resolve_device_assignments_with_status(ro, **kw)[0]

    def read_topology(
        self,
        rollout_metrics: RolloutPoolMetrics,
        *,
        batch_extra_info: Mapping[str, Any] | None = None,
        dispatch_extra_info: Mapping[str, Any] | None = None,
    ) -> AllocationTopology:
        cfg = getattr(self._trainer, "config", None)
        ro_cfg, act_cfg = _cfg_select(cfg, "actor_rollout_ref.rollout"), _cfg_select(cfg, "actor_rollout_ref.actor")
        tr_nn = _safe_int(_cfg_select(cfg, "trainer.nnodes", 1), min_val=1) or 1
        tr_gpn = _safe_int(_cfg_select(cfg, "trainer.n_gpus_per_node", 1), min_val=1) or 1
        ro_nn = _safe_int(_cfg_select(ro_cfg, "nnodes", 1), min_val=1) or 1
        ro_gpn = _safe_int(_cfg_select(ro_cfg, "n_gpus_per_node", 1), min_val=1) or 1
        tr_gpus, ro_gpus = tr_nn * tr_gpn, ro_nn * ro_gpn
        total, ro_ws = tr_gpus + ro_gpus, _resolve_rollout_replica_size(ro_cfg)
        raw_fsdp = _cfg_select(act_cfg, "fsdp_config.fsdp_size", -1)
        fsdp_inv = False
        if raw_fsdp is None or (type(raw_fsdp) is int and raw_fsdp == -1):
            shard = tr_gpus
        elif type(raw_fsdp) is int and raw_fsdp >= 1:
            shard, fsdp_inv = raw_fsdp, (tr_gpus % raw_fsdp != 0)
        else:
            shard, fsdp_inv = tr_gpus, True
        tr_reps = max(1, tr_gpus // shard)
        ro_reps = (
            rollout_metrics.total_replicas if rollout_metrics.total_replicas is not None else max(0, ro_gpus // ro_ws)
        )
        ps = (
            _safe_int(getattr(self._trainer, "parameter_sync_step", None), min_val=1)
            or _safe_int(_cfg_select(cfg, "trainer.v1.separate_async.parameter_sync_step", 1), min_val=1)
            or 1
        )
        tbs = _safe_int(_cfg_select(cfg, "data.train_batch_size", ps), min_val=1) or ps
        mbs = _safe_int(_cfg_select(act_cfg, "ppo_mini_batch_size", max(1, tbs // ps)), min_val=1) or max(1, tbs // ps)
        # Match trainer_base.py:1725-1726 merged dispatch metadata for force_group_size.
        meta: dict[str, Any] = {}
        for src in (
            getattr(self._trainer, "_elasticity_last_actor_dispatch_metadata", None),
            batch_extra_info,
            dispatch_extra_info,
        ):
            if isinstance(src, Mapping):
                meta.update(src)
        fgs = (
            (meta["force_group_size"] if type(meta["force_group_size"]) is int and meta["force_group_size"] >= 1 else 0)
            if "force_group_size" in meta
            else 1
        )
        hyb = getattr(self._trainer, "hybrid_rollout_config", None)
        hyb_sw = (
            bool(_cfg_select(hyb, "enable_switch", False))
            if hyb is not None
            else bool(_cfg_select(cfg, "trainer.v1.separate_async.hybrid_rollout.enable_switch", False))
        )
        # Match verl/workers/config/actor.py:368-370 SP override and trainer_base.py:1676-1685 VPP divisor.
        sp_leg = _safe_int(_cfg_select(act_cfg, "ulysses_sequence_parallel_size", 1), min_val=1) or 1
        sp_nes = _safe_int(_cfg_select(act_cfg, "fsdp_config.ulysses_sequence_parallel_size", 1), min_val=1) or 1
        vpp, m_cfg = 1, _cfg_select(act_cfg, "megatron")
        if (
            m_cfg
            and not bool(_cfg_select(m_cfg, "dynamic_context_parallel", False))
            and (_safe_int(_cfg_select(m_cfg, "virtual_pipeline_model_parallel_size", 1), min_val=1) or 1) > 1
        ):
            vpp = _safe_int(
                _cfg_select(m_cfg, "override_transformer_config.microbatch_group_size_per_vp_stage"), min_val=1
            ) or (_safe_int(_cfg_select(m_cfg, "pipeline_model_parallel_size", 1), min_val=1) or 1)
        prot = tuple(self._cfg.protected_devices)
        elig = tuple(self._cfg.eligible_devices) if self._cfg.eligible_devices is not None else None
        if fsdp_inv:
            devs, inv, ns = (), True, None
        else:
            devs, inv, ns = self._resolve_device_assignments_with_namespace(
                rollout_metrics,
                cfg=cfg,
                trainer_nnodes=tr_nn,
                rollout_nnodes=ro_nn,
                trainer_gpus=tr_gpus,
                total_devices=total,
                shard_group_size=shard,
                rollout_replica_size=ro_ws,
                train_replicas=tr_reps,
                rollout_replicas=ro_reps,
                protected_set=set(prot),
            )
        return AllocationTopology(
            total_devices=total,
            shard_group_size=shard,
            rollout_replica_size=ro_ws,
            train_replicas=tr_reps,
            rollout_replicas=ro_reps,
            parameter_sync_step=ps,
            train_batch_size=tbs,
            ppo_mini_batch_size=mbs,
            rollout_n=_safe_int(_cfg_select(ro_cfg, "n", 1), min_val=1) or 1,
            mini_batch_mode=str(_cfg_select(cfg, "trainer.v1.mini_batch_mode", "fixed_trajectory")),
            use_dynamic_bsz=bool(_cfg_select(act_cfg, "use_dynamic_bsz", True)),
            micro_batch_size_per_gpu=_safe_int(_cfg_select(act_cfg, "ppo_micro_batch_size_per_gpu"), min_val=1),
            ulysses_sp_size=max(1, sp_leg if sp_leg > 1 else sp_nes),
            vpp_divisor=max(1, vpp),
            force_group_size=fgs,
            actor_strategy=str(_cfg_select(act_cfg, "strategy", "unknown")),
            shuffle=bool(_cfg_select(act_cfg, "shuffle", False)),
            disaggregation_enabled=bool(_cfg_select(ro_cfg, "disaggregation.enabled", False)),
            hybrid_switch_enabled=hyb_sw,
            devices=devs,
            eligible_device_ids=elig,
            protected_device_ids=prot,
            placement_invalid=inv,
            membership_identity=derive_devices_membership_identity(devs),
            device_namespace=ns,
        )

    def read_generation_and_version(self) -> tuple[int, int]:
        return _safe_int(getattr(self._trainer, "_elasticity_generation", 0)) or 0, _safe_int(
            getattr(self._trainer, "global_steps", 0)
        ) or 0


class ElasticityObserver:
    """Composes read-only adapters into timestamped, immutable ``ElasticitySnapshot`` records."""

    def __init__(
        self,
        *,
        dataloader_adapter: DataloaderObserverProtocol,
        rollout_adapter: RolloutPoolObserverProtocol,
        trainer_adapter: TrainerObserverProtocol,
        multiturn_adapter: MultiTurnObserverProtocol | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._dl, self._ro, self._tr, self._mt, self._clock = (
            dataloader_adapter,
            rollout_adapter,
            trainer_adapter,
            multiturn_adapter,
            clock,
        )

    def _finalize(
        self, dl: DataloaderMetrics, ro: RolloutPoolMetrics, tr: TrainerMetrics, mt: MultiTurnMetrics, now: float | None
    ) -> ElasticitySnapshot:
        if ro.rollouter_idle_ratio is None and hasattr(self._tr, "read_rollouter_idle_ratio"):
            idle = self._tr.read_rollouter_idle_ratio()
            if idle is not None:
                ro = replace(ro, rollouter_idle_ratio=idle)
        topo = self._tr.read_topology(ro)
        gen, ver = self._tr.read_generation_and_version()
        missing = collect_missing_optional_metrics(dl, ro, tr, mt)
        return ElasticitySnapshot(
            float(self._clock()) if now is None else float(now), gen, ver, topo, dl, ro, tr, mt, missing
        )

    def _read_tr(self, now: float | None) -> TrainerMetrics:
        fn = self._tr.read_trainer_metrics
        return fn(now=now) if (now is not None and _accepts_kwarg(fn, "now")) else fn()  # type: ignore[call-arg]

    def observe(self, now: float | None = None) -> ElasticitySnapshot:
        dl = self._dl.read_dataloader_metrics()
        ro = self._ro.read_rollout_metrics()
        tr = self._read_tr(now)
        mt = self._mt.read_multiturn_metrics() if self._mt is not None else MultiTurnMetrics()
        return self._finalize(dl, ro, tr, mt, now)

    async def observe_async(self, now: float | None = None) -> ElasticitySnapshot:
        dl = (
            await self._dl.read_dataloader_metrics_async()
            if hasattr(self._dl, "read_dataloader_metrics_async")
            else self._dl.read_dataloader_metrics()
        )
        ro = (
            await self._ro.read_rollout_metrics_async()
            if hasattr(self._ro, "read_rollout_metrics_async")
            else self._ro.read_rollout_metrics()
        )
        tr = self._read_tr(now)
        mt = self._mt.read_multiturn_metrics() if self._mt is not None else MultiTurnMetrics()
        return self._finalize(dl, ro, tr, mt, now)
