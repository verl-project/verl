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
"""
Utility classes for manage and request LLM servers:
- LLMServerManager: rollout control plane as a single Ray actor per training job
  (zero CPUs): every replica pool and the one load balancer that routes to them.
- LLMServerClient: proxy client to request LLM servers, used by AgentLoopWorker.
"""

import asyncio
import inspect
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Any, Optional
from uuid import uuid4

import numpy as np
import ray
from omegaconf import DictConfig, OmegaConf

from verl.single_controller.ray.base import RayResourcePool
from verl.utils import normalize_token_ids
from verl.utils.distributed.ray_utils import auto_await
from verl.utils.logger.logging_utils import update_prometheus_config_async
from verl.utils.logger.rollout_trace import rollout_trace_op
from verl.utils.logger.tracking import RLInsightLogger
from verl.workers.rollout.replica import (
    RolloutPoolTargets,
    RolloutReplica,
    TokenOutput,
    collect_rollout_pool_targets,
    finish_replicas_after_drain,
    get_rollout_replica_class,
)
from verl.workers.rollout.router import GlobalRequestLoadBalancer, load_router_config  # noqa: F401

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _strict_int(val: Any, *, min_val: int = 0, allow_float: bool = False) -> int | None:
    if type(val) is int:
        return val if val >= min_val else None
    if allow_float and isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val) if int(val) >= min_val else None
    return None


def _parse_strict_pg_index_key(raw: Any) -> int | None:
    if type(raw) is int:
        return raw if raw >= 0 else None
    ok = isinstance(raw, str) and raw.isdigit() and (raw == "0" or not raw.startswith("0"))
    return int(raw) if ok else None


def _extract_worker_bundle_index(pg_id: str | None) -> tuple[str, int | None]:
    if not isinstance(pg_id, str) or not pg_id.strip():
        return "unavailable", None
    try:
        cw = ray._private.worker.global_worker.core_worker
        res_ids = cw.resource_ids() if cw is not None else None
    except Exception:
        return "unavailable", None
    if not isinstance(res_ids, dict) or not res_ids:
        return "unavailable", None
    suffix, matched = f"_{pg_id.strip()}", set()
    for key in res_ids:
        if not isinstance(key, str):
            continue
        if key.endswith(suffix):
            prefix = key[: -len(suffix)]
            if prefix.endswith("_group"):
                continue
            rname, sep, raw_idx = prefix.rpartition("_group_")
            if sep and rname:
                idx = _parse_strict_pg_index_key(raw_idx)
                if idx is None:
                    return "invalid", None
                matched.add(idx)
        elif re.fullmatch(r".+_group_.*_[0-9a-fA-F]+", key):
            return "invalid", None
    return (
        ("ok", next(iter(matched))) if len(matched) == 1 else (("invalid", None) if matched else ("unavailable", None))
    )


def _read_worker_placement_info(_self: Any) -> tuple[str, tuple[str, ...], str | None, int | None]:
    from verl.plugin.platform import get_platform

    ctx = ray.get_runtime_context()
    acc = (ctx.get_accelerator_ids() or {}).get(get_platform().ray_resource_name()) or ()
    pg_id = ctx.get_placement_group_id()
    st, idx = _extract_worker_bundle_index(pg_id.strip() if isinstance(pg_id, str) and pg_id.strip() else None)
    return str(ctx.get_node_id()), tuple(str(x) for x in acc), pg_id, (-1 if st == "invalid" else idx)


def _normalize_accel_id(raw: Any) -> tuple[int, int | str]:
    if type(raw) is int and raw >= 0:
        return (0, raw)
    txt = str(raw).strip()
    return (0, int(txt)) if txt.isdigit() else (1, txt)


def _normalize_bundle_resources(raw: Any) -> tuple[tuple[str, float], ...] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None
    items = []
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip() or isinstance(v, bool) or not isinstance(v, int | float):
            return None
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            return None
        if fv > 0.0 and not k.startswith("node:"):
            items.append((k, round(fv, 6)))
    return tuple(sorted(items)) if items else None


def _get_live_actor_state(worker: Any) -> tuple[str, str | None, tuple[str, int, int, int] | None]:
    """Return ``(status, actor_id_hex, incarnation)`` via strict GCS actor-state validation."""
    hex_fn = getattr(getattr(worker, "_actor_id", None), "hex", None)
    try:
        aid = hex_fn() if callable(hex_fn) else None
    except Exception:
        return "invalid", None, None
    if not isinstance(aid, str) or not aid.strip():
        return "invalid", None, None
    try:
        from ray._private.state import actors as ray_actors

        info = ray_actors(aid)
    except Exception:
        return "invalid", aid, None
    if not isinstance(info, dict) or not info:
        return "dead", aid, None
    st = info.get("State")
    if st in ("DEAD", "OUT_OF_SCOPE"):
        return "dead", aid, None
    if st != "ALIVE":
        return "invalid", aid, None
    nr = _strict_int(info.get("NumRestarts"), min_val=0, allow_float=True)
    pid = _strict_int(info.get("Pid"), min_val=1, allow_float=True)
    start = _strict_int(info.get("StartTime"), min_val=0, allow_float=True)
    if nr is None or pid is None or start is None:
        return "invalid", aid, None
    return "alive", aid, (aid, nr, pid, start)


def _extract_pg_handle_bundle_count(pg: Any) -> tuple[str, int | None]:
    """Read an already-populated PG ``bundle_cache`` statically without lazy RPCs or mutation."""
    raw = inspect.getattr_static(pg, "bundle_cache", None)
    if raw is None or isinstance(raw, property):
        return "absent", None
    if not isinstance(raw, list | tuple) or not raw or any(_normalize_bundle_resources(b) is None for b in raw):
        return "invalid", None
    return "ok", len(raw)


def _parse_worker_placement_rows(
    infos: Any, post_incs: tuple[tuple[str, int, int, int], ...]
) -> tuple[bool, tuple[Any, ...]]:
    if not isinstance(infos, list | tuple) or len(infos) != len(post_incs):
        return False, ()
    rows, lens = [], []
    for info, inc in zip(infos, post_incs, strict=True):
        if not isinstance(info, tuple) or len(info) not in (3, 4):
            return False, ()
        nid, acc, pid = info[0], info[1], info[2]
        ridx = info[3] if len(info) == 4 else None
        if (
            not isinstance(nid, str)
            or not nid
            or not isinstance(acc, tuple)
            or (pid is not None and not isinstance(pid, str))
        ):
            return False, ()
        if ridx is not None and _strict_int(ridx) is None:
            return False, ()
        lens.append(len(acc))
        tok = ("accel", nid, _normalize_accel_id(acc[0])) if len(acc) == 1 else None
        rows.append((nid, pid.strip() if isinstance(pid, str) and pid.strip() else None, ridx, tok, inc))
    ok = all(c == 0 for c in lens) or all(c == 1 for c in lens)
    return (ok, tuple(rows)) if ok else (False, ())


def _reconcile_workers_with_pg_slots(
    records: tuple[Any, ...], exp_tokens: tuple[tuple[Any, ...], ...], pg_counts: dict[str, int | None] | None = None
) -> tuple[bool, tuple[tuple[Any, ...], ...] | None, set[str], tuple[tuple[str, int, int, int], ...]]:
    """Reconcile worker records against ordered PG slots by multiplicity and bundle bijection."""
    if not records:
        return False, None, set(), ()
    accs = [r[3] for r in records]
    all_none, all_set = all(a is None for a in accs), all(a is not None for a in accs)
    if not (all_none or all_set) or (all_set and len(set(accs)) != len(accs)):
        return False, None, set(), ()
    obs_pgs = {r[1] for r in records if r[1] is not None}
    if not exp_tokens:
        return (
            True,
            (tuple(a for a in accs if a is not None) if all_set else None),
            obs_pgs,
            tuple(r[4] for r in records),
        )
    if len(exp_tokens) != len(records) or any(r[1] is None for r in records):
        return False, None, set(), ()
    slots = [
        (t[1], t[2], t[3])
        for t in exp_tokens
        if isinstance(t, tuple)
        and len(t) == 4
        and t[0] == "pg_bundle"
        and t[1]
        and t[2]
        and type(t[3]) is int
        and t[3] >= 0
    ]
    if len(slots) != len(exp_tokens) or len(set(slots)) != len(slots):
        return False, None, set(), ()
    req = Counter((n, p) for n, p, _ in slots)
    if Counter((r[0], r[1]) for r in records) != req:
        return False, None, set(), ()
    slot_set, matched, unidx = set(slots), {}, []
    for rec in records:
        if rec[2] is None:
            unidx.append(rec)
            continue
        s = (rec[0], rec[1], rec[2])
        if _strict_int(rec[2]) is None or s not in slot_set or s in matched:
            return False, None, set(), ()
        matched[s] = rec
    for rec in unidx:
        prov = pg_counts.get(rec[1]) if pg_counts else None
        s = (rec[0], rec[1], 0)
        if prov != 1 or req[(rec[0], rec[1])] != 1 or s not in slot_set or s in matched:
            return False, None, set(), ()
        matched[s] = rec
    if set(matched) != slot_set:
        return False, None, set(), ()
    al = [matched[s] for s in slots]
    return True, (tuple(r[3] for r in al if r[3] is not None) if all_set else None), obs_pgs, tuple(r[4] for r in al)


def _extract_pg_bundle_placements_detailed(
    pool: Any,
    expected_ws: int,
    bundle_indices: list[int] | tuple[int, ...] | None = None,
    *,
    pg_table_cache: dict[int, Any] | None = None,
) -> tuple[str, tuple[tuple[Any, ...], ...], set[str], tuple[tuple[str, float], ...] | None, dict[str, int | None]]:
    """Extract canonical PG bundle tokens, spec, and store-proven counts (non-mutating)."""
    from ray.util.placement_group import placement_group_table

    pgs = getattr(pool, "pgs", None) if pool is not None else None
    if pgs is None:
        return "absent", (), set(), None, {}
    if (
        not isinstance(pgs, list | tuple)
        or not pgs
        or expected_ws <= 0
        or (bundle_indices is not None and not isinstance(bundle_indices, list | tuple))
    ):
        return "invalid", (), set(), None, {}
    store = getattr(pool, "store", None)
    if store is not None and (
        not isinstance(store, list | tuple)
        or len(store) != len(pgs)
        or any(_strict_int(x, min_val=1) is None for x in store)
    ):
        return "invalid", (), set(), None, {}
    tables, pg_ids, proven = [], set(), {}
    for pi, pg in enumerate(pgs):
        hs, hc = _extract_pg_handle_bundle_count(pg)
        if hs == "invalid":
            return "invalid", (), set(), None, {}
        if pg_table_cache is not None and id(pg) in pg_table_cache:
            tbl = pg_table_cache[id(pg)]
        else:
            try:
                tbl = placement_group_table(pg)
            except Exception:
                return "invalid", (), set(), None, {}
            if pg_table_cache is not None:
                pg_table_cache[id(pg)] = tbl
        pid = tbl.get("placement_group_id") if isinstance(tbl, dict) and tbl.get("state") == "CREATED" else None
        b2n, bundles = (tbl.get("bundles_to_node_id"), tbl.get("bundles")) if isinstance(tbl, dict) else (None, None)
        if not isinstance(pid, str) or not pid or pid in pg_ids or not isinstance(b2n, dict) or not b2n:
            return "invalid", (), set(), None, {}
        raw_id = inspect.getattr_static(pg, "id", None)
        hex_fn = None if (raw_id is None or isinstance(raw_id, property)) else getattr(raw_id, "hex", None)
        if callable(hex_fn):
            try:
                if hex_fn() != pid:
                    return "invalid", (), set(), None, {}
            except Exception:
                return "invalid", (), set(), None, {}
        pb2n = {_parse_strict_pg_index_key(k): v for k, v in b2n.items()}
        if None in pb2n or len(pb2n) != len(b2n) or any(not isinstance(v, str) or not v for v in pb2n.values()):
            return "invalid", (), set(), None, {}
        if isinstance(bundles, dict) and bundles:
            pspec = {_parse_strict_pg_index_key(k): _normalize_bundle_resources(v) for k, v in bundles.items()}
        elif isinstance(bundles, list | tuple) and bundles:
            pspec = {i: _normalize_bundle_resources(v) for i, v in enumerate(bundles)}
        else:
            return "invalid", (), set(), None, {}
        nb, dom = len(pspec), set(range(len(pspec)))
        if (
            not nb
            or None in pspec
            or None in pspec.values()
            or set(pspec) != dom
            or set(pb2n) != dom
            or len(pspec) != len(bundles)
        ):
            return "invalid", (), set(), None, {}
        if (store is not None and nb != store[pi]) or (hc is not None and nb != hc):
            return "invalid", (), set(), None, {}
        pg_ids.add(pid)
        proven[pid] = nb if store is not None else None
        tables.append((pid, nb, pb2n, pspec))
    if bundle_indices:
        if (
            len(bundle_indices) != expected_ws
            or (len(pgs) > 1 and store is None)
            or any(_strict_int(i) is None for i in bundle_indices)
        ):
            return "invalid", (), set(), None, {}
        lw = store[0] if store is not None else tables[0][1]
        coords = [(i // lw, i % lw) for i in bundle_indices]
    elif hasattr(pool, "start_bundle_index"):
        st_idx = getattr(pool, "start_bundle_index", None)
        sub_ok = (not hasattr(pool, "subgroup_world_size")) or (
            _strict_int(getattr(pool, "subgroup_world_size", None), min_val=1) == expected_ws
        )
        if _strict_int(st_idx) is None or store is None or not sub_ok:
            return "invalid", (), set(), None, {}
        coords = [(i // store[0], i % store[0]) for i in range(st_idx, st_idx + expected_ws)]
    else:
        coords = [(pi, bi) for pi, (_, nb, _, _) in enumerate(tables) for bi in range(nb)]
    toks, used_pgs, used_prov, specs = [], set(), {}, []
    for pi, bi in coords:
        if not (0 <= pi < len(tables)) or bi not in tables[pi][2]:
            return "invalid", (), set(), None, {}
        pid = tables[pi][0]
        toks.append(("pg_bundle", tables[pi][2][bi], pid, int(bi)))
        specs.append(tables[pi][3][bi])
        used_pgs.add(pid)
        used_prov[pid] = proven[pid]
    if len(toks) != expected_ws or len(set(toks)) != expected_ws or len(set(specs)) != 1:
        return "invalid", (), set(), None, {}
    return "ok", tuple(toks), used_pgs, specs[0], used_prov


def _read_explicit_devices_static(rep: Any, pool: Any, ws: int) -> tuple[bool, tuple[tuple[int, ...], ...]]:
    srcs, ok = [], True
    for obj in (rep, pool):
        for attr in ("device_ids", "accelerator_ids"):
            raw = getattr(obj, attr, None) if obj is not None else None
            if raw is None:
                continue
            parsed = [_strict_int(d) for d in raw] if isinstance(raw, list | tuple) and len(raw) == ws else [None]
            if any(d is None for d in parsed) or len(set(parsed)) != ws:
                ok = False
            else:
                srcs.append(tuple(d for d in parsed if d is not None))
    return ok, tuple(srcs)


def _parse_probed_placements(raw: Any, ws: int) -> tuple[str, tuple[tuple[Any, ...], ...] | None, tuple[str, ...]]:
    """Parse #9546 workerless ``RolloutPlacement`` list into canonical accel tokens and node IDs."""
    if raw is None or (isinstance(raw, list | tuple) and not raw):
        return "absent", None, ()
    if not isinstance(raw, list | tuple) or len(raw) != ws:
        return "invalid", None, ()
    nodes, accs, lens = [], [], []
    for item in raw:
        nid, ra = getattr(item, "node_id", None), getattr(item, "accelerator_ids", None)
        if not isinstance(nid, str) or not nid.strip() or not isinstance(ra, list | tuple):
            return "invalid", None, ()
        nodes.append(nid)
        lens.append(len(ra))
        if len(ra) == 1:
            if not ((type(ra[0]) is int and ra[0] >= 0) or (isinstance(ra[0], str) and ra[0].strip())):
                return "invalid", None, ()
            accs.append(("accel", nid, _normalize_accel_id(ra[0])))
    if all(c == 0 for c in lens):
        return "ok", None, tuple(nodes)
    return (
        ("ok", tuple(accs), tuple(nodes))
        if (all(c == 1 for c in lens) and len(set(accs)) == ws)
        else ("invalid", None, ())
    )


def _replica_sig(rep: Any) -> tuple[Any, ...]:
    pool, ws = getattr(rep, "resource_pool", None), getattr(rep, "workers", None)
    pgs = getattr(pool, "pgs", None) if pool is not None else None
    pl, bi, st = getattr(rep, "placements", None), getattr(rep, "bundle_indices", None), getattr(pool, "store", None)
    w_ids = (
        tuple(w._actor_id.hex() if callable(getattr(getattr(w, "_actor_id", None), "hex", None)) else id(w) for w in ws)
        if isinstance(ws, list | tuple)
        else ws
    )
    p_sig = (
        tuple(
            (
                getattr(pg, "id", None).hex()
                if callable(getattr(inspect.getattr_static(pg, "id", None), "hex", None))
                else id(pg),
                _extract_pg_handle_bundle_count(pg),
            )
            for pg in pgs
        )
        if isinstance(pgs, list | tuple)
        else pgs
    )
    pl_sig = (
        tuple((getattr(p, "node_id", None), tuple(getattr(p, "accelerator_ids", ()) or ())) for p in pl)
        if isinstance(pl, list | tuple)
        else pl
    )
    return (
        getattr(rep, "replica_rank", None),
        getattr(rep, "world_size", None),
        w_ids,
        p_sig,
        tuple(st) if isinstance(st, list | tuple) else st,
        getattr(pool, "start_bundle_index", None),
        getattr(pool, "subgroup_world_size", None),
        tuple(bi) if isinstance(bi, list | tuple) else bi,
        pl_sig,
        getattr(rep, "healthy", None) if hasattr(rep, "healthy") else None,
    )


class _BoundedBlockingExecutor:
    """Dedicated executor failing closed while any timed-out PG/GCS read remains unfinished."""

    def __init__(self, max_workers: int = 2, prefix: str = "elasticity_gcs") -> None:
        self._lock, self._max_workers, self._prefix = threading.Lock(), max_workers, prefix
        self._pool: ThreadPoolExecutor | None = None
        self._timed_out: set[Future[Any]] = set()

    def _begin(self, fn: Callable[[], Any], deadline: float) -> tuple[Future[Any], float]:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("blocking placement/GCS read deadline expired")
        with self._lock:
            self._timed_out = {f for f in self._timed_out if not f.done()}
            if self._timed_out:
                raise TimeoutError("previous blocking placement/GCS read still unfinished")
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix=self._prefix)
            return self._pool.submit(fn), rem

    def _track_timeout(self, fut: Future[Any]) -> None:
        with self._lock:
            if not fut.done():
                self._timed_out.add(fut)
        fut.add_done_callback(self._discard)

    def _discard(self, fut: Future[Any]) -> None:
        with self._lock:
            self._timed_out.discard(fut)

    def run_sync(self, fn: Callable[[], Any], deadline: float) -> Any:
        fut, rem = self._begin(fn, deadline)
        try:
            return fut.result(timeout=rem)
        except (TimeoutError, FuturesTimeoutError):
            self._track_timeout(fut)
            raise TimeoutError("blocking placement/GCS read timed out") from None

    async def run_async(self, fn: Callable[[], Any], deadline: float) -> Any:
        fut, rem = self._begin(fn, deadline)
        try:
            return await asyncio.wait_for(asyncio.wrap_future(fut), timeout=rem)
        except (TimeoutError, asyncio.TimeoutError):
            self._track_timeout(fut)
            raise TimeoutError("blocking placement/GCS read timed out") from None
        except asyncio.CancelledError:
            if not fut.done():
                self._track_timeout(fut)
            raise


async def _get_live_actor_states_bounded(
    workers: list[Any] | tuple[Any, ...], deadline: float, executor: _BoundedBlockingExecutor
) -> tuple[bool, list[tuple[str, str | None, tuple[str, int, int, int] | None]]]:
    try:
        return True, await executor.run_async(lambda: [_get_live_actor_state(w) for w in workers], deadline)
    except TimeoutError:
        return False, []


async def _query_replica_workers_fresh(
    workers: Any,
    ws: int,
    pg_st: str,
    pg_toks: tuple[Any, ...],
    pg_ids: set[str],
    pg_spec: Any,
    pg_cnts: dict[str, int | None],
    pr_st: str,
    pr_acc: Any,
    pr_nodes: tuple[str, ...],
    deadline: float,
    executor: _BoundedBlockingExecutor,
) -> tuple[
    bool,
    tuple[tuple[Any, ...], ...] | None,
    tuple[tuple[str, int, int, int], ...],
    tuple[tuple[Any, tuple[str, int, int, int]], ...],
]:
    if (
        not isinstance(workers, list | tuple)
        or len(workers) != ws
        or not all(isinstance(w, ray.actor.ActorHandle) for w in workers)
    ):
        return False, None, (), ()
    ok_pre, pre = await _get_live_actor_states_bounded(workers, deadline, executor)
    if not ok_pre or any(s[0] != "alive" or not s[1] or not s[2] for s in pre) or len({s[1] for s in pre}) != ws:
        return False, None, (), ()
    rem, refs = deadline - time.monotonic(), []
    if rem <= 0.0:
        return False, None, (), ()

    def _cancel_refs() -> None:
        for ref in refs:
            if isinstance(ref, ray.ObjectRef):
                try:
                    ray.cancel(ref, force=False)
                except Exception:
                    pass

    try:
        refs = [w.__ray_call__.remote(_read_worker_placement_info) for w in workers]
        infos = await asyncio.wait_for(asyncio.gather(*refs), timeout=rem)
    except asyncio.CancelledError:
        _cancel_refs()
        raise
    except Exception:
        _cancel_refs()
        return False, None, (), ()
    ok_post, post = await _get_live_actor_states_bounded(workers, deadline, executor)
    if (
        not ok_post
        or any(s[0] != "alive" or not s[2] for s in post)
        or tuple(s[2] for s in post) != tuple(s[2] for s in pre)
    ):
        return False, None, (), ()
    ok_r, rows = _parse_worker_placement_rows(infos, tuple(s[2] for s in post))
    if not ok_r:
        return False, None, (), ()
    ok, accs, obs_pgs, incs = _reconcile_workers_with_pg_slots(
        rows, pg_toks if pg_st == "ok" else (), pg_cnts if pg_st == "ok" else None
    )
    has_acc = any(k != "CPU" for k, _ in (pg_spec or ())) if (pg_st == "ok" and pg_spec) else None
    if (
        not ok
        or (pg_st == "ok" and not obs_pgs.issubset(pg_ids))
        or (has_acc is not None and (accs is not None) != has_acc)
    ):
        return False, None, (), ()
    if pr_st == "ok" and (pr_acc != accs or (pg_st != "ok" and pr_nodes != tuple(r[0] for r in rows))):
        return False, None, (), ()
    return True, accs, incs, tuple((w, s[2]) for w, s in zip(workers, post, strict=True))


def _metrics_payload(
    name: str, present: bool, disagg: bool | None, addrs: tuple[str, ...], inv: bool, **fields: Any
) -> dict[str, Any]:
    out = dict(
        pool_name=name,
        pool_present=present,
        observed_at=(time.time() if present else None),
        total_replicas=None,
        active_replicas=None,
        total_inflight_requests=None,
        replica_ids=(),
        replica_world_sizes=(),
        inflight_by_replica=(),
        replica_active=(),
        replica_devices=(),
        replica_capacities=(),
        replica_health=(),
        replica_placements=(),
        replica_bundle_resources=(),
        replica_actor_incarnations=(),
        placement_invalid=inv,
        server_addresses=addrs,
        disaggregation_enabled=disagg,
    )
    out.update(fields)
    return out


def _as_actor(cls: type["LLMServerManager"]) -> "ray.actor.ActorClass":
    """Wrap a manager class as a zero-CPU Ray actor.

    Nothing in the actor ties it to the caller's node: the router config is read
    by the caller before the actor starts, and every port a replica needs is
    reserved on the node that uses it. Ray's default scheduling decides where
    the actor runs.
    """
    return ray.remote(cls).options(num_cpus=0)


def _setup_rollout_kv_cache_pool(rollout_config) -> None:
    """Start the job-level Mooncake master on the driver before the manager actor exists."""
    if rollout_config is None or not hasattr(rollout_config, "get"):
        return
    pool = rollout_config.get("kv_cache_pool")
    if pool is None or not bool(pool.get("enabled", False)):
        return
    if rollout_config.get("name") != "vllm":
        return
    from verl.workers.rollout.vllm.kv_cache_pool import setup_kv_cache_pool

    setup_kv_cache_pool(rollout_config)


def _apply_kv_cache_pool_address(rollout_config, source_config) -> None:
    """Copy ``mooncake_master.address`` from ``source_config`` onto ``rollout_config``."""
    if rollout_config is None or not hasattr(rollout_config, "get"):
        return
    pool = rollout_config.get("kv_cache_pool")
    if pool is None or not bool(pool.get("enabled", False)):
        return
    if rollout_config.get("name") != "vllm":
        return
    master = pool.get("mooncake_master")
    auto_start = True if master is None else bool(master.get("auto_start", True))
    current = None if master is None else master.get("address")
    if not auto_start or current:
        return
    address = None
    if source_config is not None and hasattr(source_config, "get"):
        source_pool = source_config.get("kv_cache_pool")
        source_master = None
        if source_pool is not None and hasattr(source_pool, "get"):
            source_master = source_pool.get("mooncake_master")
        if source_master is not None and hasattr(source_master, "get"):
            address = source_master.get("address") or None
    if not address:
        raise ValueError(
            "kv_cache_pool.mooncake_master.auto_start=True requires LLMServerManager.create "
            "to start mooncake_master on the driver from actor_rollout_ref.rollout. "
            "Enable kv_cache_pool on that config, or set auto_start=false and provide "
            "mooncake_master.address or mooncake_store.config_path."
        )
    OmegaConf.update(rollout_config, "kv_cache_pool.mooncake_master.address", address, force_add=True)


@dataclass
class RolloutPool:
    """One group of replicas owned by :class:`LLMServerManager`."""

    name: str
    replicas: list[RolloutReplica]
    rollout_config: DictConfig
    """The rollout section the replicas were launched with. Its metrics settings
    (:attr:`disable_log_stats`, ``prometheus``) apply to this pool only."""
    server_addresses: list[str]
    server_handles: list["ray.actor.ActorHandle"]


class LLMServerClient:
    """
    A class to manage multiple OpenAI compatible LLM servers. This class provides
    - Load balance: least in-flight requests load balancing via global coordination
    - Sticky session: send multi-turn chat completions to same server for automatic prefix caching
    """

    def __init__(
        self,
        config: DictConfig,
        load_balancer_handle: ray.actor.ActorHandle = None,
        **kwargs,
    ):
        """Initialize the LLMServerClient.

        Args:
            config (DictConfig): whole config for main entrypoint.
            load_balancer_handle (ray.actor.ActorHandle): the LLMServerManager
                actor handle (hosts the load balancer). Optional; subclasses
                that manage server routing externally can pass None.
        """
        self.config = config
        self._load_balancer = load_balancer_handle
        # Balancer field declarations, queried lazily once.
        self._lb_require_acquire_fields: list[str] | None = None
        self._lb_require_release_fields: list[str] | None = None

    async def _acquire_server(self, request_id: str, **extra) -> tuple[str, ray.actor.ActorHandle]:
        # Atomic acquire: returns (server_id, handle) in one Ray RPC.
        # Only the declared fields are serialized.
        if self._lb_require_acquire_fields is None:
            acquire_fields, release_fields = await asyncio.gather(
                self._load_balancer.require_acquire_fields.remote(),
                self._load_balancer.require_release_fields.remote(),
            )
            self._lb_require_acquire_fields = list(acquire_fields)
            self._lb_require_release_fields = list(release_fields)
        fields = {name: extra[name] for name in self._lb_require_acquire_fields if name in extra}
        return await self._load_balancer.acquire_server.remote(request_id=request_id, **fields)

    def _release_server(self, server_id: str, request_id: str | None = None) -> None:
        # Fire-and-forget: release is just a counter decrement, no need to await.
        # Awaiting here risks blocking the finally clause if the LB actor is unresponsive.
        pool = {"request_id": request_id}
        fields = {name: pool[name] for name in self._lb_require_release_fields if name in pool}
        self._load_balancer.release_server.remote(server_id=server_id, **fields)

    def _vllm_request_id(self, request_id: str) -> str:
        # request_id passed to vLLM. Default: a fresh uuid per turn so each turn
        # is an independent vLLM request. Under full_determinism the caller's
        # request_id is passed straight through so vLLM sees a stable id across runs.
        if getattr(self.config.actor_rollout_ref.rollout, "full_determinism", False):
            return request_id
        return uuid4().hex

    @rollout_trace_op
    async def generate(
        self,
        request_id,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput:
        """Generate tokens from prompt ids.

        Args:
            request_id (str): request id for sticky session.
            prompt_ids (List[int]): List of prompt token ids.
            sampling_params (Dict[str, Any]): Sampling parameters for the chat completion.

        Returns:
            TokenOutput | DiffusionOutput: token or diffusion output
        """
        server_id, server = await self._acquire_server(
            request_id,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
            mm_processor_kwargs=mm_processor_kwargs,
            **kwargs,
        )
        try:
            multimodal_kwargs = {}
            if audio_data is not None:
                multimodal_kwargs["audio_data"] = audio_data
            if mm_processor_kwargs:
                multimodal_kwargs["mm_processor_kwargs"] = mm_processor_kwargs
            # SGLang cannot take raw frames: its video_data accepts only a path/url/base64 or a
            # processor_output dict. Always hand it the pre-computed payload (None when the model's
            # processor produced no pixel_values_videos, e.g. a non-Qwen-VL family) and never the raw
            # frames -- dropping video beats sending SGLang tensors it cannot parse. vLLM keeps the
            # frames and never enters this branch. Neither server signature accepts **kwargs, so pop.
            mm_processor_output = kwargs.pop("mm_processor_output", None)
            if self.config.actor_rollout_ref.rollout.name == "sglang":
                video_data = mm_processor_output
            # priority is only supported by vLLM rollout server.
            priority = kwargs.pop("priority", 0)
            priority_kwargs = (
                {"priority": priority} if priority != 0 and self.config.actor_rollout_ref.rollout.name == "vllm" else {}
            )
            output: TokenOutput = await server.generate.remote(
                request_id=self._vllm_request_id(request_id),  # use new request_id for each turn
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
                **multimodal_kwargs,
                **priority_kwargs,
                session_id=request_id,
                **kwargs,
            )
            global_steps = output.extra_fields.get("global_steps")
            output.extra_fields.setdefault("min_global_steps", global_steps)
            output.extra_fields.setdefault("max_global_steps", global_steps)
            return output
        finally:
            self._release_server(
                server_id,
                request_id=request_id,
            )


class FullyAsyncLLMServerClient(LLMServerClient):
    """FullyLLMServerClient supports resume generation on partial rollout, making rollout interruption
    invisible to the AgentLoop.
    """

    def __init__(
        self,
        config: DictConfig,
        load_balancer_handle: ray.actor.ActorHandle = None,
        only_hybrid: bool = False,
        **kwargs,
    ):
        """Initialize the FullyAsyncLLMServerClient.

        Args:
            config (DictConfig): whole config for main entrypoint.
            load_balancer_handle (ray.actor.ActorHandle): the LLMServerManager
                actor handle (hosts the load balancer).
            only_hybrid (bool): When ``True``, hybrid replicas are the *only* rollout
                resource.  If the load balancer is temporarily empty (e.g. during
                weight synchronisation) :meth:`_acquire_server` will keep retrying
                every 1 second instead of raising immediately.
        """
        super().__init__(config=config, load_balancer_handle=load_balancer_handle, **kwargs)
        self._only_hybrid = only_hybrid

    async def _acquire_server(self, request_id: str, **extra) -> tuple[str, ray.actor.ActorHandle]:
        # Atomic acquire: returns (server_id, handle) in one Ray RPC.
        # When only_hybrid is True, hybrid replicas are the sole rollout resource and
        # the LB may be temporarily empty during weight sync / scaling transitions.
        # In that case keep retrying every 1 s until a server becomes available.
        # Otherwise raise immediately so callers see the error right away.
        while True:
            try:
                return await super()._acquire_server(request_id, **extra)
            except RuntimeError as e:
                if "No available servers in load balancer" in str(e) and self._only_hybrid:
                    await asyncio.sleep(1)
                else:
                    raise

    def _configured_response_length(self) -> Optional[int]:
        """Per-response token budget from the rollout config, or ``None`` when unavailable.

        Tests and lightweight callers may pass a config stub without the rollout section; in that
        case the resume loop keeps its previous behaviour of deferring to the server default.
        """
        rollout_config = getattr(getattr(self.config, "actor_rollout_ref", None), "rollout", None)
        response_length = getattr(rollout_config, "response_length", None)
        if isinstance(response_length, int) and response_length > 0:
            return response_length
        return None

    @rollout_trace_op
    async def generate(
        self,
        request_id,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput:
        """Generate tokens from prompt ids.

        Args:
            request_id (str): request id for sticky session.
            prompt_ids (List[int]): List of prompt token ids.
            sampling_params (Dict[str, Any]): Sampling parameters for the chat completion.
            image_data (Optional[List[Any]]): Image data for the chat completion.
            video_data (Optional[List[Any]]): Video data for the chat completion.
            audio_data (Optional[List[Any]]): Audio data for the chat completion.
            mm_processor_kwargs (Optional[Dict[str, Any]]): Multimodal processor kwargs.

        Returns:
            TokenOutput: token output
        """
        prompt_ids = normalize_token_ids(prompt_ids)

        limit_key = None
        if "max_tokens" in sampling_params:
            limit_key = "max_tokens"
        elif "max_new_tokens" in sampling_params:
            limit_key = "max_new_tokens"
        original_max_tokens = sampling_params.get(limit_key) if limit_key else None

        # The budget below is rewritten on every attempt, and the caller reuses its dict across
        # turns, so never mutate the caller's copy.
        sampling_params = dict(sampling_params)

        if original_max_tokens is None:
            # Without an explicit limit each attempt falls back to the server-side default, which is
            # derived from len(prompt_ids) and is only correct on the first attempt: a resume passes
            # prompt + tokens generated so far, so the default charges generated tokens against the
            # *prompt* budget and re-permits close to a full response_length every time. Pin the
            # cumulative budget here instead, which also makes the bookkeeping in step 3 effective.
            response_length = self._configured_response_length()
            if response_length is not None:
                limit_key = "max_tokens"
                original_max_tokens = response_length
                sampling_params[limit_key] = response_length

        final_output = TokenOutput(
            token_ids=[],
            log_probs=[],
            num_preempted=0,
        )
        min_global_steps, max_global_steps = None, None
        salt_global_steps, last_salt_global_steps = None, None
        saw_salted_tokens = False
        saw_unsalted_tokens = False
        last_attempt_salted = False
        # Prefix-cache hits are reported per prefill. The base client returns the
        # server's TokenOutput directly (so sync mode surfaces num_cached_tokens),
        # but here we rebuild a fresh TokenOutput across resume iterations, so we
        # must carry it forward explicitly or the consumer sees 0. Take the first
        # (initial-prompt) prefill's hit count, matching single-prefill semantics.
        num_cached_tokens = None

        while True:
            # 1. generate tokens
            output = await super().generate(
                request_id=request_id,
                prompt_ids=prompt_ids + final_output.token_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                mm_processor_kwargs=mm_processor_kwargs,
                **kwargs,
            )

            # 2. merge output into final_output
            final_output.token_ids.extend(output.token_ids)
            if output.log_probs is not None:
                final_output.log_probs.extend(output.log_probs)
            # On partial rollout resume the model version may differ, so keep
            # existing routing and only append routing for newly generated tokens.
            if output.routed_experts is not None and len(output.token_ids) > 0:
                if final_output.routed_experts is None:
                    final_output.routed_experts = output.routed_experts
                else:
                    final_output.routed_experts = np.concatenate(
                        [final_output.routed_experts, output.routed_experts[-len(output.token_ids) :]]
                    )
            if output.num_preempted is not None:
                final_output.num_preempted += output.num_preempted
            # sampler top-k heads for score centering, one row per newly generated token
            for key in ("response_topk_ids", "response_topk_log_probs"):
                if key in output.extra_fields:
                    previous = final_output.extra_fields.get(key)
                    final_output.extra_fields[key] = (
                        output.extra_fields[key]
                        if previous is None
                        else np.concatenate([previous, output.extra_fields[key]])
                    )
            if "response_topk_ids" in output.extra_fields:
                current = output.extra_fields.get("response_support_complete")
                if current is None:
                    current = np.zeros(len(output.extra_fields["response_topk_ids"]), dtype=np.bool_)
                previous = final_output.extra_fields.get("response_support_complete")
                if previous is None:
                    previous = np.zeros(len(final_output.token_ids) - len(output.token_ids), dtype=np.bool_)
                final_output.extra_fields["response_support_complete"] = np.concatenate([previous, current])
            final_output.stop_reason = output.stop_reason

            # Each resume is a new backend request. Only aggregate reported
            # counters: some backends omit statistics for aborted segments.
            for key in ("spec_num_draft_tokens", "spec_num_accepted_tokens", "spec_num_verify_steps"):
                value = output.extra_fields.get(key)
                if value is not None:
                    final_output.extra_fields[key] = final_output.extra_fields.get(key, 0) + int(value)

            # carry the initial prefill's prefix-cache hit count forward
            if num_cached_tokens is None:
                num_cached_tokens = output.extra_fields.get("num_cached_tokens")

            # update model weights version (only when this attempt generated tokens,
            # and keep min/max monotonic across retries that may hit an older replica)
            global_steps = output.extra_fields.get("global_steps", None)
            if global_steps is not None and len(output.token_ids) > 0:
                # The version the server admitted this attempt on: a keep-mode weight sync can land
                # mid-request, so ``global_steps`` is the version the attempt *finished* on.
                start = output.extra_fields.get("min_global_steps")
                if start is None:  # a server that does not report it, or reports None
                    start = global_steps
                min_global_steps = start if min_global_steps is None else min(min_global_steps, start)
                max_global_steps = global_steps if max_global_steps is None else max(max_global_steps, global_steps)

            has_salt = "salt_global_steps" in output.extra_fields
            attempt_salt = output.extra_fields.get("salt_global_steps", None)
            last_attempt_salted = has_salt
            last_salt_global_steps = attempt_salt if has_salt else None
            if len(output.token_ids) > 0:
                if has_salt:
                    saw_salted_tokens = True
                    if attempt_salt is not None:
                        salt_global_steps = (
                            attempt_salt if salt_global_steps is None else min(salt_global_steps, attempt_salt)
                        )
                else:
                    saw_unsalted_tokens = True

            # 3. update max_new_tokens
            if original_max_tokens is not None:
                sampling_params[limit_key] = original_max_tokens - len(final_output.token_ids)
                if len(final_output.token_ids) >= original_max_tokens:
                    final_output.stop_reason = "length"
                    break

            # 4. check stop reason
            # Partial rollout is always enabled in V1 async training; retain the prefix and retry.
            if output.stop_reason not in ("aborted", "abort"):
                break

            await asyncio.sleep(1)

        final_output.extra_fields["global_steps"] = global_steps
        if min_global_steps is None and global_steps is not None:
            min_global_steps = global_steps
        if max_global_steps is None and global_steps is not None:
            max_global_steps = global_steps
        final_output.extra_fields["min_global_steps"] = min_global_steps
        final_output.extra_fields["max_global_steps"] = max_global_steps
        final_output.extra_fields["num_cached_tokens"] = num_cached_tokens
        if saw_salted_tokens:
            final_output.extra_fields["salt_global_steps"] = salt_global_steps
        elif not saw_unsalted_tokens and last_attempt_salted:
            final_output.extra_fields["salt_global_steps"] = last_salt_global_steps
        return final_output


class LLMServerManager:
    """Rollout control plane of one training job, run as a zero-CPU Ray actor.

    The actor owns all rollout replicas of the job, grouped into pools, and routes
    requests to them through one load balancer:

    - ``hybrid``: the inference engine runs inside the training workers
      (:meth:`init_hybrid_pool`).
    - ``standalone``: the replicas have workers and GPUs of their own
      (:meth:`init_standalone_pool`).

    A pool receives requests as soon as it is created; :meth:`enable_pool` and
    :meth:`disable_pool` move it in and out of routing afterwards. Callers keep
    the actor handle only. Replicas stay inside the actor, and everything that
    has to reach them (weight synchronization, sleeping and waking engines) goes
    through the actor, so it always acts on the current replicas.

    The actor is launched without a name and is not recreated when it dies. It
    owns every replica, so they die with it, and each pool operation (sleeping,
    waking, aborting and resuming included) has to go through it. A job whose
    manager died has to be restarted.

    Create it with :meth:`create` and call methods via ``handle.method.remote()``.
    The class itself is plain Python, so unit tests can instantiate it directly
    (``__new__``).

    Args:
        config: Config of the trainer entrypoint. It launches the hybrid pool
            and, unless given another config, the standalone pool.
        load_balancer_cls: Optional subclass of the default router strategy's
            load balancer. When given, it takes precedence over
            ``rollout.router_config_path``. Pass a subclass that overrides
            :meth:`acquire_server` to take full control of routing.
        router_config: The router plugin config, already loaded from
            ``rollout.router_config_path`` by the caller. ``None`` selects the
            default strategy.
    """

    STANDALONE_POOL = "standalone"
    HYBRID_POOL = "hybrid"

    def __init__(
        self,
        config: DictConfig,
        load_balancer_cls: type | None = None,
        router_config: dict | None = None,
    ):
        self.config = config
        self.rollout_config = config.actor_rollout_ref.rollout
        self.model_config = config.actor_rollout_ref.model
        self._load_balancer_cls = load_balancer_cls
        self._router_config = router_config
        self._pools: dict[str, RolloutPool] = {}
        self._pool_lock = asyncio.Lock()
        # Reservations are changed only by single statements between awaits: a creation that fails
        # ends its own without the pool lock, which another creation may be holding.
        self._reserved_ranks: dict[str, range] = {}
        self._next_replica_rank = 0
        # Metrics registration rewrites the Prometheus config on every node, and two
        # registrations at once would lose the targets of one of them: they take turns
        # on this lock, which orders the registrations made through this actor. It is
        # not the pool lock, so a pool that finishes while another one is registered
        # is recorded, enabled and disabled right away.
        self._metrics_lock = asyncio.Lock()

        # for recipe to change
        if not hasattr(self, "rollout_replica_class"):
            self.rollout_replica_class = get_rollout_replica_class(
                self.rollout_config.name,
                disaggregation_enabled=self.rollout_config.disaggregation.enabled,
            )

        if self.rollout_config.trace.enable_otel and self.rollout_config.name != "vllm":
            logger.warning(
                "rollout.trace.enable_otel is only supported by the vLLM rollout engine; "
                "engine request traces stay disabled for rollout.name=%s",
                self.rollout_config.name,
            )

    @classmethod
    def _launch_manager_actor(cls, args: tuple, kwargs: dict) -> "ray.actor.ActorHandle":
        """Launch the manager actor (see :func:`_as_actor`)."""
        return _as_actor(cls).remote(*args, **kwargs)

    @classmethod
    @auto_await
    async def create(cls, config: DictConfig, **constructor_kwargs):
        """Create the LLMServerManager actor with an empty load balancer.

        No replica is launched here: add the pools with :meth:`init_hybrid_pool`
        and :meth:`init_standalone_pool`.

        The router config file is read in the calling process, so that a
        relative ``rollout.router_config_path`` resolves against the caller's
        working directory. It is not read when ``load_balancer_cls`` is passed:
        the injected balancer takes precedence over the file.

        Args:
            config: Config for the trainer entrypoint.
            **constructor_kwargs: Forwarded to the actor's constructor, e.g.
                ``load_balancer_cls``. Arguments that are left out keep the
                defaults of the constructor, including those of a subclass.
                ``router_config`` is added when ``rollout.router_config_path``
                names a file, so the constructor of a subclass has to accept
                that keyword too.

        Returns:
            The actor handle.
        """
        rollout_config = getattr(getattr(config, "actor_rollout_ref", None), "rollout", None)
        _setup_rollout_kv_cache_pool(rollout_config)
        if constructor_kwargs.get("load_balancer_cls") is None:
            router_config = load_router_config(getattr(config.actor_rollout_ref.rollout, "router_config_path", None))
            if router_config is not None:
                constructor_kwargs["router_config"] = router_config
        handle = cls._launch_manager_actor((config,), constructor_kwargs)
        try:
            await handle._init_global_load_balancer.remote()
        except BaseException:
            # The caller never receives the handle, so nothing else could clean the actor up.
            ray.kill(handle)
            raise
        return handle

    @classmethod
    def build_client(
        cls,
        manager_handle: "ray.actor.ActorHandle",
        config: DictConfig,
        client_cls: type[LLMServerClient] | None = None,
        **kwargs,
    ) -> LLMServerClient:
        """Build an :class:`LLMServerClient` that routes through a manager actor.

        The client holds the strong actor handle it is given, which keeps the
        actor alive for as long as the client is used.

        Args:
            manager_handle: Handle returned by :meth:`create`.
            config: Whole config for the main entrypoint.
            client_cls: The client class to instantiate. Defaults to
                :class:`LLMServerClient`. Pass a subclass to customize
                request-id handling (e.g. a deterministic client that forwards
                the caller's ``request_id` straight to vLLM), or
                :class:`FullyAsyncLLMServerClient` for abort-resume support.
            **kwargs: Forwarded to the client constructor.
        """
        client_cls = client_cls or LLMServerClient
        return client_cls(config=config, load_balancer_handle=manager_handle, **kwargs)

    async def _init_global_load_balancer(self) -> None:
        """Host the load balancer as a plain object inside this actor."""
        from verl.workers.rollout.router import create_embedded_load_balancer

        self.global_load_balancer = create_embedded_load_balancer(
            servers={},
            router_config=self._router_config,
            full_determinism=getattr(self.rollout_config, "full_determinism", False),
            load_balancer_cls=self._load_balancer_cls,
        )
        self._release_takes_request_id = "request_id" in self.global_load_balancer.require_release_fields()

    # ── pools: replica lifecycle ────────────────────────────────────────────

    @staticmethod
    def replica_world_size(rollout_config) -> int:
        """Number of workers one replica needs under ``rollout_config``.

        Trainers use it to lay out the ranks of the pools they request: the
        replica count of a worker group is its worker count divided by this.
        """
        world_size = (
            rollout_config.tensor_model_parallel_size
            * rollout_config.data_parallel_size
            * rollout_config.pipeline_model_parallel_size
        )
        disagg = getattr(rollout_config, "disaggregation", None)
        if disagg is not None and getattr(disagg, "enabled", False):
            prefill_tp = rollout_config.tensor_model_parallel_size
            # Inline decode_tp default: OmegaConf/Ray serialization drops dataclass methods.
            decode_tp = (
                disagg.decode_tensor_model_parallel_size
                if disagg.decode_tensor_model_parallel_size is not None
                else prefill_tp
            )
            world_size = (
                (prefill_tp * disagg.prefill_replicas + decode_tp * disagg.decode_replicas)
                * rollout_config.data_parallel_size
                * rollout_config.pipeline_model_parallel_size
            )
        return world_size

    def _pool(self, name: str) -> RolloutPool:
        try:
            return self._pools[name]
        except KeyError:
            raise ValueError(f"Unknown rollout pool {name!r}. Created pools: {sorted(self._pools)}.") from None

    def _taken_ranks(self) -> set[int]:
        """Replica ranks that pools use: the recorded pools and the ones being created."""
        ranks = {replica.replica_rank for pool in self._pools.values() for replica in pool.replicas}
        ranks.update(*self._reserved_ranks.values())
        return ranks

    def _check_pool_absent(self, name: str) -> None:
        """Reject the creation of a pool that is recorded or already being created."""
        if name in self._pools:
            raise ValueError(f"The {name} pool already exists.")
        if name in self._reserved_ranks:
            raise ValueError(f"The {name} pool is already being created.")

    def _commit_pool(self, name: str, replicas: list[RolloutReplica], rollout_config) -> None:
        """Record a pool whose replicas have launched; its ranks extend the ones in use.

        The pool lock is held. The reservation itself ends in the creation's
        ``finally``, whether the pool was recorded or not.
        """
        self._register_pool(name, replicas, rollout_config)
        self._next_replica_rank = max(self._next_replica_rank, self._reserved_ranks[name].stop)

    @staticmethod
    def _check_metrics_config(rollout_config) -> None:
        """Reject a pool that asks for server metrics while statistics are disabled.

        Args:
            rollout_config: The rollout section the pool is launched with. Each
                pool is checked against its own settings, not the actor's.
        """
        needs_metrics = rollout_config.prometheus.enable or RLInsightLogger.enabled()
        if rollout_config.disable_log_stats and needs_metrics:
            raise ValueError("Metrics monitoring requires disable_log_stats=False, but it is currently True.")

    def _register_pool(self, name: str, replicas: list[RolloutReplica], rollout_config) -> RolloutPool:
        """Record a launched pool and route requests to its servers.

        The pool is recorded only once the load balancer has taken its servers.
        When it rejects them, nothing stays behind: the servers the attempt had
        already routed are taken back out, and the caller destroys the replicas.

        Args:
            name: Name of the pool.
            replicas: The replicas that were launched.
            rollout_config: The rollout section they were launched with. It is
                kept with the pool for :meth:`_register_pool_metrics`.
        """
        request_endpoints = [endpoint for replica in replicas for endpoint in replica.get_request_server_endpoints()]
        pool = RolloutPool(
            name=name,
            replicas=replicas,
            rollout_config=rollout_config,
            server_addresses=[address for address, _ in request_endpoints],
            server_handles=[handle for _, handle in request_endpoints],
        )
        try:
            self.global_load_balancer.add_servers(dict(zip(pool.server_addresses, pool.server_handles, strict=True)))
        except BaseException:
            # The balancer, typically a plugin, may have routed part of the servers before
            # raising. The balancer's error is the one the caller sees.
            try:
                self.global_load_balancer.remove_servers(pool.server_addresses)
            except Exception as unwind_error:
                logger.warning(
                    "Failed to take the servers of pool %r back out of the load balancer: %s", name, unwind_error
                )
            raise
        self._pools[name] = pool
        print(f"LLMServerManager: {name} pool servers: {pool.server_addresses}")
        return pool

    async def _register_pool_metrics(self, pool: RolloutPool) -> None:
        """Point Prometheus and RL-Insight at the servers of a pool that was just recorded.

        A pool is registered once, when its creation ends, with the settings it
        was launched with: a pool given a config of its own reports under its
        own name and only when its own statistics are enabled. Scrape targets
        may include engines that are not generation entries (PD decode). The
        Prometheus update adds the addresses of this pool to the targets that
        are already configured; RL-Insight has no async API, so its
        synchronous call runs in a thread.

        The pool lock is not held: the update writes the config file on every
        node and reloads Prometheus there, which must not keep another pool
        from being recorded or from being enabled and disabled.

        Prometheus and RL-Insight log their own errors and nothing retries a
        failed update, so a pool is missing from the targets of a node whose
        write failed. An error raised while a replica names its metrics
        endpoints reaches the caller and leaves the pool in place: the callers
        create pools while the job starts, and the job fails on the error.
        """
        async with self._metrics_lock:
            rollout_config = pool.rollout_config
            if rollout_config.disable_log_stats:
                return
            metrics_addresses = []
            metrics_labels = []
            for replica in pool.replicas:
                for address, endpoint_labels in replica.get_metrics_server_endpoints():
                    metrics_addresses.append(address)
                    metrics_labels.append(endpoint_labels)

            if rollout_config.prometheus.enable:
                await update_prometheus_config_async(rollout_config.prometheus, metrics_addresses, rollout_config.name)
            if RLInsightLogger.enabled():
                await asyncio.to_thread(
                    RLInsightLogger.register_rollout_metrics,
                    metrics_addresses,
                    rollout_config.name,
                    labels=metrics_labels,
                )

    @staticmethod
    def _kill_launched_actors(replicas: list[RolloutReplica], *, include_workers: bool) -> None:
        """Kill the inference actors that a failed pool creation already launched.

        Only the servers are killed, plus the workers when ``include_workers`` is
        set. The workers of hybrid replicas are training workers and always stay.
        """
        for replica in replicas:
            actors = list(getattr(replica, "servers", None) or [])
            if include_workers:
                actors.extend(getattr(replica, "workers", None) or [])
            for actor in actors:
                ray.kill(actor)

    @staticmethod
    async def _launch_all(coroutines: list) -> None:
        """Wait for every launch to finish; raise the first failure after they all ended.

        A failed launch must not leave its siblings running: they could still create
        actors after the caller cleaned up. All of them are awaited before the caller
        is told about the failure.
        """
        results = await asyncio.gather(*coroutines, return_exceptions=True)
        failure = next((result for result in results if isinstance(result, BaseException)), None)
        if failure is not None:
            raise failure

    @staticmethod
    def _check_standalone_topology(pool_rollout_config, manager_rollout_config) -> None:
        """Reject a pool config that would launch another kind of replica than the manager's.

        The replica class is chosen once, from the manager's own rollout config,
        while a pool config sizes the replicas. Letting the two disagree sizes a
        replica for one kind of engine and instantiates another.
        """

        def engine_of(rollout_config) -> tuple:
            disaggregation = getattr(rollout_config, "disaggregation", None)
            return rollout_config.name, getattr(disaggregation, "enabled", False)

        pool_engine = engine_of(pool_rollout_config)
        manager_engine = engine_of(manager_rollout_config)
        if pool_engine != manager_engine:
            raise ValueError(
                "The standalone pool config must launch the same kind of replica as its manager: it has "
                f"rollout.name={pool_engine[0]!r}, disaggregation.enabled={pool_engine[1]!r}, but the manager "
                f"launches rollout.name={manager_engine[0]!r}, disaggregation.enabled={manager_engine[1]!r}. "
                "Other rollout settings, such as gpu_memory_utilization, may differ."
            )

    async def init_hybrid_pool(
        self,
        worker_handles: list["ray.actor.ActorHandle"],
        rollout_resource_pool: RayResourcePool = None,
    ) -> int:
        """Create the hybrid pool on training workers and route requests to it.

        Each replica receives its own slice of ``worker_handles`` and starts the
        inference engine inside those workers.

        A training worker finds its engine through a name derived from its own
        rank, so hybrid replica ranks are fixed to ``0 .. N-1``. Create this pool
        before the standalone pool, or leave the leading ranks free for it (see
        the ``start_rank`` argument of :meth:`init_standalone_pool`).

        This pool and the standalone pool can be created at the same time: a
        pool takes its name and ranks when its creation starts, and keeps them
        until it is recorded or the creation fails. Give the standalone pool a
        ``start_rank`` above the hybrid replica count: without it, the
        standalone pool takes the leading ranks whenever it validates first,
        and the hybrid pool is rejected.

        Args:
            worker_handles: The training workers, in rank order. Their count must
                be a multiple of the replica world size.
            rollout_resource_pool: Resource pool of the training workers. Only
                needed by TensorRT-LLM.

        Returns:
            The number of replicas created.

        Raises:
            ValueError: The pool already exists or is being created, the worker
                count does not fit whole replicas, or another pool already uses
                a rank the hybrid pool needs.
            Exception: Whatever the load balancer raises when it rejects the
                servers of the pool. The engines launched for it are destroyed.
        """
        async with self._pool_lock:
            rollout_config = self.rollout_config
            _apply_kv_cache_pool_address(rollout_config, self.rollout_config)
            self._check_pool_absent(self.HYBRID_POOL)
            self._check_metrics_config(rollout_config)
            replica_world_size = self.replica_world_size(rollout_config)
            if not worker_handles:
                raise ValueError("The hybrid pool needs at least one training worker.")
            if len(worker_handles) % replica_world_size != 0:
                raise ValueError(
                    f"Got {len(worker_handles)} training workers, which is not a multiple of the "
                    f"replica world size {replica_world_size}."
                )
            num_replicas = len(worker_handles) // replica_world_size
            taken_ranks = self._taken_ranks() & set(range(num_replicas))
            if taken_ranks:
                raise ValueError(
                    f"Ranks 0..{num_replicas - 1} are reserved for the hybrid pool, because each "
                    "training worker finds its engine by a name derived from its own rank, but "
                    f"another pool already uses {sorted(taken_ranks)}. "
                    "Create the hybrid pool first, or give the standalone pool a start_rank "
                    "above the hybrid replica count."
                )
            replicas = [
                self.rollout_replica_class(
                    replica_rank=index,
                    config=rollout_config,
                    model_config=self.model_config,
                    gpus_per_node=rollout_config.n_gpus_per_node,
                )
                for index in range(num_replicas)
            ]

            def replica_workers(index: int) -> list["ray.actor.ActorHandle"]:
                return worker_handles[index * replica_world_size : (index + 1) * replica_world_size]

            if rollout_config.name == "trtllm":
                # TODO: unify trtllm to init_hybrid
                launches = [
                    replica.init_hybrid_colocated(
                        replica_workers(index), rollout_resource_pool, bundle_offset=index * replica_world_size
                    )
                    for index, replica in enumerate(replicas)
                ]
            else:
                launches = [replica.init_hybrid(replica_workers(index)) for index, replica in enumerate(replicas)]

            self._reserved_ranks[self.HYBRID_POOL] = range(num_replicas)

        try:
            await self._launch_all(launches)
            async with self._pool_lock:
                self._commit_pool(self.HYBRID_POOL, replicas, rollout_config)
        except BaseException:
            self._kill_launched_actors(replicas, include_workers=False)
            raise
        finally:
            self._reserved_ranks.pop(self.HYBRID_POOL, None)
        await self._register_pool_metrics(self._pools[self.HYBRID_POOL])
        return num_replicas

    async def init_standalone_pool(self, config: DictConfig = None, start_rank: int | None = None) -> int:
        """Create the standalone pool: replicas with workers and GPUs of their own.

        The replicas are created and routed to right away. If the hybrid pool was
        created first, this pool's ranks continue after it. A pool takes its
        ranks when its creation starts, so a hybrid pool that is still being
        created counts as created.

        Args:
            config: Config used to launch the replicas. Defaults to this actor's
                own config. Pass a copy to give the pool settings of its own
                (e.g. a different ``gpu_memory_utilization``).
            start_rank: First replica rank of the pool. Defaults to the next
                free rank. Ranks name the server and worker actors and must be
                unique across pools. When this pool is created before the hybrid
                pool, set ``start_rank`` to the number of hybrid replicas that
                will follow, so their fixed ranks (starting at 0) stay free.
                That number is the training worker count divided by
                :meth:`replica_world_size`.

        Returns:
            The number of replicas created.

        Raises:
            ValueError: The pool already exists or is being created,
                ``start_rank`` overlaps a rank already taken, ``config`` changes
                the rollout backend or the PD setting (the manager launches one
                kind of replica), or the pool's config asks for metrics while
                its statistics are off.
            Exception: Whatever the load balancer raises when it rejects the
                servers of the pool. The replicas launched for it are destroyed
                and their placement groups released.
        """
        async with self._pool_lock:
            self._check_pool_absent(self.STANDALONE_POOL)
            rollout_config = self.rollout_config if config is None else config.actor_rollout_ref.rollout
            _apply_kv_cache_pool_address(rollout_config, self.rollout_config)
            model_config = self.model_config if config is None else config.actor_rollout_ref.model
            self._check_metrics_config(rollout_config)
            self._check_standalone_topology(rollout_config, self.rollout_config)
            assert rollout_config.nnodes > 0, "nnodes must be > 0 in standalone mode"
            replica_world_size = self.replica_world_size(rollout_config)
            num_replicas = (rollout_config.n_gpus_per_node * rollout_config.nnodes) // replica_world_size
            if start_rank is None:
                first_rank = max([self._next_replica_rank, *(ranks.stop for ranks in self._reserved_ranks.values())])
            else:
                first_rank = start_rank
            if first_rank < self._next_replica_rank:
                raise ValueError(
                    f"start_rank={start_rank} overlaps ranks already in use. "
                    f"The first free replica rank is {self._next_replica_rank}."
                )
            taken_ranks = self._taken_ranks() & set(range(first_rank, first_rank + num_replicas))
            if taken_ranks:
                raise ValueError(
                    f"start_rank={start_rank} overlaps ranks taken by another pool: {sorted(taken_ranks)}."
                )
            replicas = [
                self.rollout_replica_class(
                    replica_rank=rank,
                    config=rollout_config,
                    model_config=model_config,
                    gpus_per_node=rollout_config.n_gpus_per_node,
                )
                for rank in range(first_rank, first_rank + num_replicas)
            ]
            self._reserved_ranks[self.STANDALONE_POOL] = range(first_rank, first_rank + num_replicas)

        try:
            for replica in replicas:
                await replica.prepare_standalone()
            await self._launch_all([replica.launch_servers() for replica in replicas])
            async with self._pool_lock:
                self._commit_pool(self.STANDALONE_POOL, replicas, rollout_config)
        except BaseException:
            self._kill_launched_actors(replicas, include_workers=True)
            for replica in replicas:
                replica.release_standalone_resources()
            raise
        finally:
            self._reserved_ranks.pop(self.STANDALONE_POOL, None)
        await self._register_pool_metrics(self._pools[self.STANDALONE_POOL])
        return num_replicas

    # ── pools: routing and engine state ─────────────────────────────────────

    async def enable_pool(self, name: str, clear_sticky_cache: bool = False) -> None:
        """Route requests to a pool again after :meth:`disable_pool`.

        Calling it for a pool that is already routed to only adds the servers
        that are missing, so the in-flight count of the others is left as it is.
        The pool's engines are not touched: callers wake them where their own
        ordering requires it. A pool whose creation has not finished is unknown
        here: wait for :meth:`init_hybrid_pool` or :meth:`init_standalone_pool`
        to return first.

        Args:
            name: The pool to enable.
            clear_sticky_cache: Forget which server each request used, so that
                the next turn of a multi-turn request can move to a replica of
                the newly enabled pool.
        """
        async with self._pool_lock:
            pool = self._pool(name)
            routed = set(self.global_load_balancer.get_all_servers())
            missing = {
                address: handle
                for address, handle in zip(pool.server_addresses, pool.server_handles, strict=True)
                if address not in routed
            }
            if missing:
                self.global_load_balancer.add_servers(missing)
            if clear_sticky_cache:
                self.global_load_balancer.clear_sticky_cache()

    async def disable_pool(self, name: str) -> None:
        """Stop routing to a pool and release the memory its engines hold.

        The three steps run in this order: the pool's servers leave the load
        balancer, its in-flight requests are aborted and late arrivals are
        rejected instead of parked, and its engines go to sleep. A pool whose
        creation has not finished is unknown here: wait for it to be recorded.
        The pool lock is held for all three steps, so that the pool is not
        enabled again while its engines are being put to sleep.
        """
        async with self._pool_lock:
            pool = self._pool(name)
            self.global_load_balancer.remove_servers(pool.server_addresses)
            await asyncio.gather(*[replica.abort_all_requests(reject_request=True) for replica in pool.replicas])
            await finish_replicas_after_drain(pool.replicas, "sleep_engines")

    async def _call_pool(self, name: str, method: str, **kwargs) -> None:
        """Run an async replica method on every replica of a pool."""
        await asyncio.gather(*[getattr(replica, method)(**kwargs) for replica in self._pool(name).replicas])

    async def sleep_pool(self, name: str) -> None:
        """Sleep the engines of a pool: free weight and KV cache device memory."""
        await finish_replicas_after_drain(self._pool(name).replicas, "sleep_engines")

    async def wake_up_pool(self, name: str) -> None:
        """Wake the engines of a pool: recover KV cache and weights device memory."""
        await self._call_pool(name, "wake_up")

    async def abort_pool(self, name: str, reject_request: bool = False) -> None:
        """Abort the in-flight requests of a pool.

        Args:
            reject_request: Fail requests that arrive while generation is blocked
                instead of holding them until the next resume.
        """
        await self._call_pool(name, "abort_all_requests", reject_request=reject_request)

    async def resume_generation_pool(self, name: str) -> None:
        """Resume generation on the engines of a pool after :meth:`abort_pool`."""
        await self._call_pool(name, "resume_generation")

    async def release_kv_cache_pool(self, name: str) -> None:
        """Release only the KV cache memory of a pool, keeping its model weights in place."""
        await finish_replicas_after_drain(self._pool(name).replicas, "release_kv_cache_engines")

    async def resume_kv_cache_pool(self, name: str) -> None:
        """Restore the KV cache memory of a pool after a weight sync."""
        await self._call_pool(name, "resume_kv_cache")

    async def get_pool_weight_transfer_targets(self, name: str) -> RolloutPoolTargets:
        """Return the rollout-side actors a weight update of a pool has to reach.

        The trainer asks for this before every weight update, so it always
        reaches the replicas the pool holds at that moment.
        """
        return collect_rollout_pool_targets(self._pool(name).replicas)

    async def get_elasticity_metrics(
        self, name: str = STANDALONE_POOL, timeout_seconds: float | None = None
    ) -> dict[str, Any]:
        """Return a stateless, fail-closed membership, placement, and load snapshot for one pool."""
        pool = self._pools.get(name)
        if pool is None:
            return _metrics_payload(name, False, None, (), False)
        valid_t = (
            not isinstance(timeout_seconds, bool)
            and isinstance(timeout_seconds, int | float)
            and math.isfinite(float(timeout_seconds))
            and float(timeout_seconds) > 0.0
        )
        budget = 5.0 if timeout_seconds is None else (float(timeout_seconds) if valid_t else 0.0)
        deadline, timed_out = time.monotonic() + budget, False
        exec_ = getattr(self, "_elasticity_blocking_executor", None)
        if exec_ is None:
            exec_ = _BoundedBlockingExecutor(max_workers=2, prefix="elasticity_ro_gcs")
            self._elasticity_blocking_executor = exec_
        disagg = bool(getattr(getattr(getattr(pool, "rollout_config", None), "disaggregation", None), "enabled", False))
        addrs = tuple(getattr(pool, "server_addresses", ()) or ())
        status = self.global_load_balancer.get_status() if hasattr(self, "global_load_balancer") else None
        srv_map = status.get("servers") if isinstance(status, dict) else None
        has_srv = isinstance(srv_map, dict)
        replicas, pg_cache = list(pool.replicas), {}
        pre_sigs = [_replica_sig(r) for r in replicas]
        rids, wss, inf_by_r, act_by_r, devs, caps, health, pls, brs, incs = [], [], [], [], [], [], [], [], [], []
        rep_pl_fallback: list[tuple[int, Any]] = []
        worker_jobs: list[tuple[Any, ...]] = []
        collected_workers: list[tuple[Any, tuple[str, int, int, int]]] = []
        seen_r, seen_a, seen_pg, active_n, total_inf = set(), set(), set(), 0, 0
        mem_ok, pl_inv, inf_ok = True, False, has_srv
        for rep in replicas:
            rid, ws = (
                _strict_int(getattr(rep, "replica_rank", None)),
                _strict_int(getattr(rep, "world_size", None), min_val=1),
            )
            if (
                rid is None
                or rid in seen_r
                or ws is None
                or (hasattr(rep, "healthy") and rep.healthy is not None and type(rep.healthy) is not bool)
            ):
                mem_ok, pl_inv = False, True
                break
            seen_r.add(rid)
            rids.append(rid)
            wss.append(ws)
            if hasattr(rep, "healthy") and rep.healthy is not None:
                health.append((rid, rep.healthy))
            rp = getattr(rep, "resource_pool", None)
            d_ok, d_srcs = _read_explicit_devices_static(rep, rp, ws)
            if not d_ok or (d_srcs and any(set(s) != set(d_srcs[0]) for s in d_srcs[1:])):
                pl_inv = True
            elif d_srcs:
                devs.append((rid, d_srcs[0]))
            if rp is None or getattr(rp, "pgs", None) is None:
                pg_st, pg_toks, pg_ids, pg_spec, pg_cnts = "absent", (), set(), None, {}
            elif timed_out:
                pl_inv, (pg_st, pg_toks, pg_ids, pg_spec, pg_cnts) = True, ("invalid", (), set(), None, {})
            else:
                try:
                    bi = getattr(rep, "bundle_indices", None)
                    pg_st, pg_toks, pg_ids, pg_spec, pg_cnts = await exec_.run_async(
                        lambda _rp=rp, _ws=ws, _bi=bi: _extract_pg_bundle_placements_detailed(
                            _rp, _ws, _bi, pg_table_cache=pg_cache
                        ),
                        deadline,
                    )
                except TimeoutError:
                    timed_out, pl_inv = True, True
                    pg_st, pg_toks, pg_ids, pg_spec, pg_cnts = "invalid", (), set(), None, {}
            if pg_st == "invalid" or (pg_st == "ok" and any(t in seen_pg for t in pg_toks)):
                pl_inv = True
            elif pg_st == "ok":
                seen_pg.update(pg_toks)
                if pg_spec is not None:
                    brs.append((rid, pg_spec))
            pr_st, pr_acc, pr_nodes = _parse_probed_placements(getattr(rep, "placements", None), ws)
            if pr_st == "invalid" or (
                pr_st == "ok"
                and pg_st == "ok"
                and (
                    pr_nodes != tuple(t[1] for t in pg_toks)
                    or ((pr_acc is not None) != any(k != "CPU" for k, _ in (pg_spec or ())))
                )
            ):
                pl_inv = True
            workers = getattr(rep, "workers", None)
            if workers is not None and not (isinstance(workers, list | tuple) and not workers):
                worker_jobs.append(
                    (rid, workers, ws, pg_st, pg_toks, pg_ids, pg_spec, pg_cnts, pr_st, pr_acc, pr_nodes)
                )
            rep_pl_fallback.append(
                (rid, pr_acc if (pr_st == "ok" and pr_acc is not None) else (pg_toks if pg_st == "ok" else None))
            )
            cap = _strict_int(getattr(rep, "max_concurrent_requests", None), min_val=1)
            if cap is not None:
                caps.append((rid, cap))
            if has_srv:
                eps = [a for a, _ in rep.get_request_server_endpoints()]
                is_act = bool(eps) and any(a in srv_map for a in eps)
                act_by_r.append((rid, is_act))
                active_n += int(is_act)
                r_inf, r_ok = 0, True
                for a in eps:
                    if a in srv_map:
                        c = _strict_int(srv_map[a])
                        if c is None:
                            r_ok = inf_ok = False
                            break
                        r_inf += c
                if r_ok:
                    inf_by_r.append((rid, r_inf))
                    total_inf += r_inf
        w_toks_by_rid: dict[int, tuple[tuple[Any, ...], ...]] = {}
        if mem_ok and worker_jobs:
            if timed_out or deadline - time.monotonic() <= 0.0:
                timed_out = pl_inv = True
            else:
                w_results = await asyncio.gather(
                    *[_query_replica_workers_fresh(*job[1:], deadline, exec_) for job in worker_jobs]
                )
                for job, (w_ok, w_toks, w_incs, w_pairs) in zip(worker_jobs, w_results, strict=True):
                    if not w_ok or any(i[0] in seen_a for i in w_incs):
                        pl_inv = True
                        timed_out = timed_out or time.monotonic() >= deadline
                    else:
                        seen_a.update(i[0] for i in w_incs)
                        incs.append((job[0], w_incs))
                        collected_workers.extend(w_pairs)
                        if w_toks is not None:
                            w_toks_by_rid[job[0]] = w_toks
        for rid, fb in rep_pl_fallback:
            emitted = w_toks_by_rid.get(rid, fb)
            if emitted is not None:
                pls.append((rid, emitted))
        if not pl_inv and collected_workers:
            ok_re, re_states = await _get_live_actor_states_bounded([w for w, _ in collected_workers], deadline, exec_)
            if (
                not ok_re
                or len(re_states) != len(collected_workers)
                or any(
                    st[0] != "alive" or st[2] != exp_inc
                    for st, (_, exp_inc) in zip(re_states, collected_workers, strict=True)
                )
            ):
                pl_inv = True
        live = self._pools.get(name)
        if (
            live is not pool
            or len(live.replicas) != len(replicas)
            or [_replica_sig(r) for r in live.replicas] != pre_sigs
        ):
            pl_inv = True
        if mem_ok and pls:
            all_t = [t for _, ts in pls for t in ts]
            if len(pls) != len(replicas) or len({t[0] for t in all_t}) != 1 or len(set(all_t)) != len(all_t):
                pl_inv = True
        if mem_ok and brs and (len(brs) != len(replicas) or len({s for _, s in brs}) != 1):
            pl_inv = True
        return _metrics_payload(
            name,
            True,
            disagg,
            addrs,
            pl_inv,
            total_replicas=(len(replicas) if mem_ok else None),
            active_replicas=(active_n if (mem_ok and has_srv) else None),
            total_inflight_requests=(total_inf if (mem_ok and inf_ok) else None),
            replica_ids=(tuple(rids) if mem_ok else ()),
            replica_world_sizes=(tuple(wss) if mem_ok else ()),
            inflight_by_replica=(tuple(inf_by_r) if (mem_ok and inf_ok) else ()),
            replica_active=(tuple(act_by_r) if (mem_ok and has_srv) else ()),
            replica_devices=(() if pl_inv else tuple(devs)),
            replica_capacities=(tuple(caps) if mem_ok else ()),
            replica_health=(tuple(health) if mem_ok else ()),
            replica_placements=(() if pl_inv else tuple(pls)),
            replica_bundle_resources=(() if pl_inv else tuple(brs)),
            replica_actor_incarnations=(() if pl_inv else tuple(incs)),
        )

    # ── load-balancing plane: the embedded balancer's surface, exposed as
    # this actor's RPC methods ─────────────────────────────────────────────

    async def acquire_server(self, request_id: str, **extra) -> tuple[str, "ray.actor.ActorHandle"]:
        """Sticky-session + least-inflight acquire: returns ``(server_id, handle)``."""
        return self.global_load_balancer.acquire_server(request_id, **extra)

    async def release_server(self, server_id: str, request_id: str | None = None) -> None:
        """Release a server after a request completes."""
        # Forward request_id only when the strategy declares it: legacy
        # release_server(self, server_id) signatures must keep working.
        if self._release_takes_request_id:
            return self.global_load_balancer.release_server(server_id, request_id=request_id)
        return self.global_load_balancer.release_server(server_id)

    async def require_acquire_fields(self) -> list[str]:
        """Acquire-time ``generate()`` kwargs this router consumes."""
        return self.global_load_balancer.require_acquire_fields()

    async def require_release_fields(self) -> list[str]:
        """Release-time identity fields this router consumes."""
        return self.global_load_balancer.require_release_fields()

    async def add_servers(self, servers: dict[str, "ray.actor.ActorHandle"]) -> None:
        """Bulk-add servers to the embedded load balancer pool."""
        return self.global_load_balancer.add_servers(servers)

    async def remove_servers(self, server_ids: list[str]) -> None:
        """Bulk-remove servers from the embedded load balancer pool."""
        return self.global_load_balancer.remove_servers(server_ids)

    async def clear_sticky_cache(self) -> dict:
        """Clear sticky-session state to force request redistribution."""
        return self.global_load_balancer.clear_sticky_cache()

    async def get_total_inflight(self) -> int:
        """Total in-flight requests across registered servers."""
        return self.global_load_balancer.get_total_inflight()

    async def get_all_servers(self) -> list[str]:
        """List all active server IDs."""
        return self.global_load_balancer.get_all_servers()

    async def get_status(self) -> dict:
        """Current load balancer state for debugging."""
        return self.global_load_balancer.get_status()

    async def get_addresses(self) -> list[str]:
        """Get the OpenAI chat completion API http addresses of the servers of every pool."""
        return [address for pool in self._pools.values() for address in pool.server_addresses]

    async def get_server_registry(self) -> dict[str, "ray.actor.ActorHandle"]:
        """Get the ``{server_address: server actor handle}`` mapping over every pool."""
        return {
            address: handle
            for pool in self._pools.values()
            for address, handle in zip(pool.server_addresses, pool.server_handles, strict=True)
        }

    async def start_profile(self, **kwargs):
        """Start profiling on the rollout replicas of every pool."""
        await asyncio.gather(
            *[replica.start_profile(**kwargs) for pool in self._pools.values() for replica in pool.replicas]
        )

    async def stop_profile(self):
        """Stop profiling on the rollout replicas of every pool."""
        await asyncio.gather(*[replica.stop_profile() for pool in self._pools.values() for replica in pool.replicas])
