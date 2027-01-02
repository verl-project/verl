# Copyright 2026 Individual Contributor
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
"""CPU unit tests for PDGlobalLoadBalancer, replica descriptors, and LLMServerManager hooks."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import inspect
import random
import sys
import time
import types
from collections import OrderedDict
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


class _LRUCache(OrderedDict):
    def __init__(self, maxsize: int = 10000):
        super().__init__()
        self.maxsize = maxsize

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        while len(self) > self.maxsize:
            self.popitem(last=False)


def _install_stub(name: str, attrs: dict, saved: dict[str, types.ModuleType | None]):
    saved.setdefault(name, sys.modules.get(name))
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


def _load_mod(name: str, rel: str, saved: dict[str, types.ModuleType | None]):
    saved.setdefault(name, sys.modules.get(name))
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def rollout_mods():
    """Import real rollout modules in CI, or load real source files isolated in minimal venvs."""
    before = set(sys.modules)
    try:
        from verl.workers.rollout import llm_server, router, service_contracts

        yield SimpleNamespace(sc=service_contracts, router=router, llm_server=llm_server)
        return
    except ModuleNotFoundError:
        for key in set(sys.modules) - before:
            if key == "verl" or key.startswith("verl."):
                sys.modules.pop(key, None)

    saved: dict[str, types.ModuleType | None] = {}
    try:
        for pkg, rel in (
            ("verl", "verl"),
            ("verl.utils", "verl/utils"),
            ("verl.utils.misc", "verl/utils/misc"),
            ("verl.workers", "verl/workers"),
            ("verl.workers.rollout", "verl/workers/rollout"),
        ):
            saved.setdefault(pkg, sys.modules.get(pkg))
            ns = types.ModuleType(pkg)
            ns.__path__ = [str(ROOT / rel)]
            sys.modules[pkg] = ns
        sys.modules["verl.utils"].normalize_token_ids = lambda ids: list(ids)
        if importlib.util.find_spec("cachetools") is None:
            _install_stub("cachetools", {"LRUCache": _LRUCache}, saved)
        for mod_name, attrs in (
            ("verl.single_controller", {}),
            ("verl.single_controller.ray", {}),
            ("verl.single_controller.ray.base", {"RayResourcePool": object}),
            ("verl.utils.distributed", {}),
            ("verl.utils.distributed.ray_utils", {"auto_await": lambda fn: fn}),
            ("verl.utils.logger", {}),
            ("verl.utils.logger.logging_utils", {"update_prometheus_config_async": None}),
            ("verl.utils.logger.rollout_trace", {"rollout_trace_op": lambda fn: fn}),
            ("verl.utils.logger.tracking", {"RLInsightLogger": SimpleNamespace(enabled=lambda: False)}),
            (
                "verl.workers.rollout.replica",
                {
                    "RolloutPoolTargets": object,
                    "RolloutReplica": object,
                    "TokenOutput": object,
                    "collect_rollout_pool_targets": lambda replicas: None,
                    "finish_replicas_after_drain": None,
                    "get_rollout_replica_class": lambda *a, **kw: object,
                },
            ),
        ):
            _install_stub(mod_name, attrs, saved)
        _load_mod("verl.utils.misc.import_utils", "verl/utils/misc/import_utils.py", saved)
        sc = _load_mod("verl.workers.rollout.service_contracts", "verl/workers/rollout/service_contracts.py", saved)
        r = _load_mod("verl.workers.rollout.router", "verl/workers/rollout/router.py", saved)
        ls = _load_mod("verl.workers.rollout.llm_server", "verl/workers/rollout/llm_server.py", saved)
        yield SimpleNamespace(sc=sc, router=r, llm_server=ls)
    finally:
        for key, prev in saved.items():
            sys.modules.pop(key, None) if prev is None else sys.modules.__setitem__(key, prev)
        for key in set(sys.modules) - before:
            if key == "verl" or key.startswith("verl.") or key == "cachetools":
                sys.modules.pop(key, None)


def _extract_method(rel_path: str, class_name: str, method_name: str):
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    mod = ast.Module(body=[*ast.parse("from __future__ import annotations").body, fn], type_ignores=[])
    scope: dict = {}
    exec(compile(ast.fix_missing_locations(mod), str(ROOT / rel_path), "exec"), scope)
    return scope[method_name]


def _ep(sc, sid, role, pool="pd", rank=0, state=None, pv=1, http=None):
    return sc.EndpointDescriptor(sid, role, pool, rank, state or sc.EndpointState.READY, pv, http)


def _req(sc, rid, **kw):
    return sc.RoutingRequest(rid, **kw)


def _pd_snap(sc, n_p=2, n_d=4, pv=1, ver=1):
    P, D = sc.ServerRole.PREFILL, sc.ServerRole.DECODE
    eps = [_ep(sc, f"p{i}", P, "pd_pool", i, pv=pv, http=f"10.0.0.1:800{i}") for i in range(n_p)]
    eps += [_ep(sc, f"d{i}", D, "pd_pool", i, pv=pv, http=f"10.0.0.2:900{i}") for i in range(n_d)]
    return sc.PoolSnapshot(snapshot_version=ver, endpoints=tuple(eps))


def _make_mgr(ls, lb):
    mgr = ls.LLMServerManager.__new__(ls.LLMServerManager)
    mgr._pools, mgr._pool_lock, mgr.global_load_balancer = {}, asyncio.Lock(), lb
    if hasattr(lb, "require_release_fields"):
        mgr._release_takes_request_id = "request_id" in lb.require_release_fields()
    return mgr


def _gmgr(r, ls):
    return _make_mgr(ls, r.GlobalRequestLoadBalancer(servers={}))


def _pmgr(r, ls):
    return _make_mgr(ls, r.PDGlobalLoadBalancer(servers={}))


def _u(addr: str, h=None):
    return _UnifiedReplica(addr, h)


async def _noop_finish(replicas, method):
    for r in replicas:
        await getattr(r, method)()


class _UnifiedReplica:
    def __init__(self, addr: str, handle=None):
        self.replica_rank = 0
        self._server_address = addr
        self._server_handle = SimpleNamespace(role="unified", id=addr) if handle is None else handle

    def get_request_server_endpoints(self):
        return [(self._server_address, self._server_handle)]

    async def abort_all_requests(self, reject_request=False):
        return None

    async def drain_requests(self):
        return None

    async def sleep_engines(self):
        return None


class _PDReplica:
    def __init__(self, sc, rank: int, n_p: int = 1, n_d: int = 2):
        self._sc, self.replica_rank = sc, rank
        self._prefill_server_addresses = [f"10.0.{rank}.1:800{i}" for i in range(n_p)]
        self._prefill_servers = [SimpleNamespace(role="prefill", rank=rank, idx=i) for i in range(n_p)]
        self._decode_server_addresses = [f"10.0.{rank}.2:900{i}" for i in range(n_d)]
        self._decode_servers = [SimpleNamespace(role="decode", rank=rank, idx=i) for i in range(n_d)]
        self.calls: list[str] = []

    def get_request_server_endpoints(self):
        return list(zip(self._prefill_server_addresses, self._prefill_servers, strict=True))

    def get_endpoint_descriptors(self, pool_name: str = "default"):
        sc, R = self._sc, self._sc.ServerRole
        return [_ep(sc, a, R.PREFILL, pool_name, self.replica_rank, http=a) for a in self._prefill_server_addresses] + [
            _ep(sc, a, R.DECODE, pool_name, self.replica_rank, http=a) for a in self._decode_server_addresses
        ]

    async def abort_all_requests(self, reject_request=False):
        self.calls.append("abort")

    async def drain_requests(self):
        self.calls.append("drain")

    async def sleep_engines(self):
        self.calls.append("sleep")


class _BaseWrapper:
    def __init__(self, lb, *, req_prompt=False, req_release_id=False, status_mode="default"):
        self.lb = lb
        if status_mode in ("inflight_dict", "opaque_dict"):
            self.servers = lb._servers
        self.req_prompt, self.req_release_id, self.status_mode = req_prompt, req_release_id, status_mode
        self.fail_add_before = self.fail_add_after = self.fail_remove = self.fail_after_dec = False
        self.fail_remove_only: set[str] = set()
        self.reinstall_only = self.fail_next_release_server = self.force_next_acquire = None
        self.acquired_ids: list[str] = []

    def acquire_server(self, rid, **extra):
        if self.req_prompt and "prompt_ids" not in extra:
            raise TypeError("missing required prompt_ids")
        self.acquired_ids.append(rid)
        if self.force_next_acquire is not None:
            sid, self.force_next_acquire = self.force_next_acquire, None
            self.lb._inflight_requests[sid] += 1
            self.lb._request_id_to_server[rid] = sid
            return sid, self.lb._servers[sid]
        return self.lb.acquire_server(rid)

    def release_server(self, sid, request_id=None):
        if self.fail_next_release_server == sid:
            self.fail_next_release_server = None
            raise RuntimeError("pre-debit release boom")
        res = self.lb.release_server(sid, request_id=request_id)
        if self.fail_after_dec:
            self.fail_after_dec = False
            raise RuntimeError("post debit boom")
        return res

    def require_acquire_fields(self):
        return ["prompt_ids"] if self.req_prompt else []

    def require_release_fields(self):
        return ["request_id"] if self.req_release_id else []

    def add_servers(self, servers):
        if self.fail_add_before:
            self.fail_add_before = False
            raise RuntimeError("pre-mutation boom")
        if self.reinstall_only is not None:
            sid, self.reinstall_only = self.reinstall_only, None
            self.lb.add_servers({sid: servers[sid]})
            raise RuntimeError("single-id partial reset")
        self.lb.add_servers(servers)
        if self.fail_add_after:
            self.fail_add_after = False
            raise RuntimeError("post-mutation boom")

    def remove_servers(self, sids):
        if self.fail_remove:
            raise RuntimeError("remove boom")
        rem = [s for s in sids if s not in self.fail_remove_only]
        blk = [s for s in sids if s in self.fail_remove_only]
        if rem:
            self.lb.remove_servers(rem)
        if blk:
            raise RuntimeError(f"partial remove boom: {blk}")

    def get_all_servers(self):
        return self.lb.get_all_servers()

    def clear_sticky_cache(self):
        return self.lb.clear_sticky_cache()

    def get_total_inflight(self):
        return self.lb.get_total_inflight()

    def get_status(self):
        raw = self.lb.get_status()
        if self.status_mode == "inflight_dict":
            raw["servers"] = {s: {"inflight": c} for s, c in raw["servers"].items()}
        elif self.status_mode == "opaque_dict":
            raw["servers"] = {s: {"port": 8080} for s in raw["servers"]}
        elif self.status_mode == "port_int":
            raw["servers"] = {s: 8080 for s in raw["servers"]}
        return raw


class _OptInWrapper(_BaseWrapper):
    def set_excluded_servers(self, sids):
        return self.lb.set_excluded_servers(sids)


def test_pd_global_load_balancer_pairing_and_lease_lifecycle(rollout_mods):
    sc, router = rollout_mods.sc, rollout_mods.router
    R, S = sc.ServerRole, sc.EndpointState

    # 2P/4D decode skew elimination + sticky prefill + freeing d2.
    lb = router.PDGlobalLoadBalancer(servers={"p0": object(), "p1": object()})
    lb.sync_pool_snapshot(_pd_snap(sc, 2, 4))
    decs = [lb.select_decision(_req(sc, f"r-{i}", session_id="sticky-p0", require_pd_pair=True)) for i in range(4)]
    assert [d.decode_id for d in decs] == ["d0", "d1", "d2", "d3"]
    assert [lb.get_inflight_count(f"d{i}") for i in range(4)] == [1, 1, 1, 1]

    lb2 = router.PDGlobalLoadBalancer(servers={"p0": object(), "p1": object()})
    lb2.sync_pool_snapshot(_pd_snap(sc, 2, 4))
    leases = [lb2.select_decision(_req(sc, f"q-{i}", require_pd_pair=True)) for i in range(4)]
    assert sorted(d.target_id for d in leases) == ["p0", "p0", "p1", "p1"]
    lb2.release_decode(leases[2].lease.lease_id)
    assert lb2.select_decision(_req(sc, "q-4", require_pd_pair=True)).decode_id == "d2"

    # Split release + double-release idempotency + nonexistent lease.
    lb_sp = router.PDGlobalLoadBalancer(servers={"p0": object(), "p1": object()})
    lb_sp.sync_pool_snapshot(_pd_snap(sc, 2, 2))
    dec = lb_sp.select_decision(_req(sc, "r1", require_pd_pair=True))
    lid = dec.lease.lease_id
    assert (lb_sp.get_inflight_count(dec.target_id), lb_sp.get_inflight_count(dec.decode_id)) == (1, 1)
    assert lb_sp.get_total_inflight() == 2
    lb_sp.release_prefill(lid)
    lb_sp.release_prefill(lid)
    assert (lb_sp.get_inflight_count(dec.target_id), lb_sp.get_inflight_count(dec.decode_id)) == (0, 1)
    assert lb_sp.get_status()["active_leases"] == 1
    lb_sp.release_decode(lid)
    lb_sp.release_decode(lid)
    lb_sp.release_lease(lid)
    lb_sp.release_lease("nonexistent-lease")
    assert (lb_sp.get_total_inflight(), lb_sp.get_status()["active_leases"]) == (0, 0)

    # remove_servers preserves active inflight; add_servers preserves active lease counts.
    lb_rm = router.PDGlobalLoadBalancer(servers={"p0": object()})
    lb_rm.sync_pool_snapshot(_pd_snap(sc, 1, 1, pv=0))
    assert lb_rm.acquire_server("legacy-1")[0] == "p0"
    lb_rm.remove_servers(["p0", "p0"])
    assert lb_rm.get_inflight_count("p0") == 1 and lb_rm.get_total_inflight() == 1
    lb_rm.release_server("p0")
    assert lb_rm.get_total_inflight() == 0
    lb_rm.add_servers({"p0": object()})
    dec0 = lb_rm.select_decision(_req(sc, "lease-1", require_pd_pair=True, required_policy_version=0))
    assert dec0.lease.policy_version == 0
    lb_rm.remove_servers(["p0"])
    lb_rm.add_servers({"p0": object()})
    assert lb_rm.get_inflight_count("p0") == 1 and lb_rm.get_total_inflight() == 2
    lb_rm.release_lease(dec0.lease.lease_id)
    assert lb_rm.get_total_inflight() == 0

    # State/policy filtering, stale snapshot ignore, falsy-zero version, and sticky rebind.
    lb_f = router.PDGlobalLoadBalancer(servers={})
    eps1 = (
        _ep(sc, "p0", R.PREFILL, rank=0, pv=0),
        _ep(sc, "p1", R.PREFILL, rank=1, state=S.DRAINING, pv=0),
        _ep(sc, "p2", R.PREFILL, rank=2, state=S.PAUSED, pv=2),
        _ep(sc, "p3", R.PREFILL, rank=3, state=S.UNHEALTHY, pv=2),
        _ep(sc, "p4", R.PREFILL, rank=4, pv=2),
        _ep(sc, "d0", R.DECODE, rank=0, pv=0),
        _ep(sc, "d1", R.DECODE, rank=1, pv=2),
    )
    lb_f.sync_pool_snapshot(sc.PoolSnapshot(2, eps1))
    lb_f.sync_pool_snapshot(sc.PoolSnapshot(1, (_ep(sc, "stale", R.UNIFIED, "old", pv=9),)))
    assert lb_f.get_status()["snapshot_version"] == 2
    assert (
        lb_f.select_decision(_req(sc, "r1", session_id="s1", require_pd_pair=True, required_policy_version=0)).target_id
        == "p0"
    )
    assert (
        lb_f.select_decision(_req(sc, "r2", session_id="s1", require_pd_pair=True, required_policy_version=2)).target_id
        == "p4"
    )
    eps2 = (
        _ep(sc, "p0", R.PREFILL, pv=2),
        _ep(sc, "p4", R.PREFILL, rank=4, state=S.DRAINING, pv=2),
        _ep(sc, "d1", R.DECODE, rank=1, pv=2),
    )
    lb_f.sync_pool_snapshot(sc.PoolSnapshot(3, eps2))
    assert (
        lb_f.select_decision(_req(sc, "r3", session_id="s1", require_pd_pair=True, required_policy_version=2)).target_id
        == "p0"
    )
    with pytest.raises(RuntimeError, match="No eligible READY prefill"):
        lb_f.select_decision(_req(sc, "r4", require_pd_pair=True, required_policy_version=99))

    # Pairing guards: required_policy_version without snapshot, self-pair, (UNIFIED, DECODE), mixed roles.
    lb_ns = router.PDGlobalLoadBalancer(servers={"u0": object()})
    for fn in (
        lambda: lb_ns.select_decision(_req(sc, "r-ver", required_policy_version=3)),
        lambda: lb_ns.reserve_decision(_req(sc, "r-ver2", required_policy_version=3), target_id="u0"),
    ):
        with pytest.raises(RuntimeError, match="required_policy_version"):
            fn()
    lb_m = router.PDGlobalLoadBalancer(servers={})
    lb_m.sync_pool_snapshot(
        sc.PoolSnapshot(
            1, (_ep(sc, "u_ready", R.UNIFIED, "mix"), _ep(sc, "p0", R.PREFILL, "mix"), _ep(sc, "d0", R.DECODE, "mix"))
        )
    )
    with pytest.raises(ValueError, match="must differ"):
        lb_m.reserve_decision(_req(sc, "self"), target_id="p0", decode_id="p0")
    with pytest.raises(ValueError, match="role="):
        lb_m.reserve_decision(_req(sc, "bad-pair"), target_id="u_ready", decode_id="d0")
    lb_m.sync_pool_snapshot(
        sc.PoolSnapshot(
            2,
            (
                _ep(sc, "u0", R.UNIFIED, "mix", state=S.PAUSED),
                _ep(sc, "p0", R.PREFILL, "mix"),
                _ep(sc, "d0", R.DECODE, "mix"),
            ),
        )
    )
    dm = lb_m.select_decision(_req(sc, "mixed-ok", require_pd_pair=False))
    assert (dm.target_id, dm.decode_id) == ("p0", None)
    lb_m.sync_pool_snapshot(
        sc.PoolSnapshot(3, (_ep(sc, "u1", R.UNIFIED, "mix", pv=1), _ep(sc, "p2", R.PREFILL, "mix", pv=2)))
    )
    dv2 = lb_m.select_decision(_req(sc, "mixed-v2", require_pd_pair=False, required_policy_version=2))
    assert (dv2.target_id, dv2.decode_id) == ("p2", None)

    # reserve_decision preserves sticky binding when prior_id is excluded; unexcluding restores it.
    lb_st = router.PDGlobalLoadBalancer(servers={})
    lb_st.sync_pool_snapshot(sc.PoolSnapshot(1, (_ep(sc, "u0", R.UNIFIED, "p", 0), _ep(sc, "u1", R.UNIFIED, "p", 1))))
    lb_st.release_lease(lb_st.reserve_decision(_req(sc, "b0", session_id="sess-ex"), target_id="u0").lease.lease_id)
    lb_st.set_excluded_servers(["u0"])
    lb_st.release_lease(lb_st.reserve_decision(_req(sc, "b1", session_id="sess-ex"), target_id="u1").lease.lease_id)
    assert lb_st._session_bindings["sess-ex"] == "u0"
    lb_st.set_excluded_servers([])
    d_restored = lb_st.select_decision(_req(sc, "b2", session_id="sess-ex"))
    assert d_restored.target_id == "u0"
    lb_st.release_lease(d_restored.lease.lease_id)

    # Repeated raw requests for excluded sticky ID pin to one fallback until unexcluded; clear resets cache.
    for cls in (router.GlobalRequestLoadBalancer, router.PDGlobalLoadBalancer):
        random.seed(77)
        lb_ex = cls(servers={"u": object()})
        assert lb_ex.acquire_server("same")[0] == "u"
        lb_ex.release_server("u", request_id="same")
        lb_ex.add_servers({"v": object(), "w": object()})
        lb_ex.set_excluded_servers(["u"])
        seen = []
        for _ in range(10):
            sid, _ = lb_ex.acquire_server("same")
            seen.append(sid)
            lb_ex.release_server(sid, request_id="same")
        assert seen[0] in ("v", "w") and len(set(seen)) == 1 and lb_ex._request_id_to_server["same"] == "u"
        lb_ex.set_excluded_servers([])
        assert lb_ex.acquire_server("same")[0] == "u"
        lb_ex.release_server("u", request_id="same")
        lb_ex.set_excluded_servers(["u"])
        lb_ex.acquire_server("same")
        lb_ex.clear_sticky_cache()
        assert lb_ex._excluded_fallback_cache == {}

    # Reapplying unchanged exclusions preserves LRUCache order and stays O(1) at 2,000 entries.
    random.seed(77)
    lb_lru = router.GlobalRequestLoadBalancer(servers={"u": object()}, max_cache_size=2)
    assert lb_lru.acquire_server("cold")[0] == "u"
    lb_lru.release_server("u", request_id="cold")
    lb_lru.add_servers({"v": object(), "w": object()})
    lb_lru.set_excluded_servers(["u"])
    cold_fb, _ = lb_lru.acquire_server("cold")
    hot_sid, _ = lb_lru.acquire_server("hot")
    lb_lru.release_server(cold_fb, request_id="cold")
    lb_lru.set_excluded_servers(["u"])
    new_sid, _ = lb_lru.acquire_server("new")
    lb_lru.release_server(new_sid, request_id="new")
    assert lb_lru.acquire_server("hot")[0] == hot_sid

    lb_sc = router.GlobalRequestLoadBalancer(servers={"u": object()}, max_cache_size=4096)
    for i in range(2000):
        lb_sc.acquire_server(f"s-{i}")
        lb_sc.release_server("u", request_id=f"s-{i}")
    lb_sc.add_servers({"v": object(), "w": object()})
    lb_sc.set_excluded_servers(["u"])
    t0 = time.monotonic()
    for i in range(2000):
        sid, _ = lb_sc.acquire_server(f"s-{i}")
        lb_sc.release_server(sid, request_id=f"s-{i}")
    assert time.monotonic() - t0 < 0.15

    # Legacy GlobalRequestLoadBalancer backward compatibility.
    lb_leg = router.PDGlobalLoadBalancer(servers={"s0": "h0"})
    lb_leg.add_servers({"s1": "h1"})
    assert sorted(lb_leg.get_all_servers()) == ["s0", "s1"]
    sid, h = lb_leg.acquire_server("legacy-req")
    assert h in ("h0", "h1") and lb_leg.get_total_inflight() == 1
    assert lb_leg.get_status()["active_servers"] == 2 and lb_leg.get_status()["total_inflight"] == 1
    assert lb_leg.clear_sticky_cache()["cleared_entries"] == 1
    lb_leg.release_server(sid, request_id="legacy-req")
    assert lb_leg.get_total_inflight() == 0
    lb_leg.remove_servers(["s0"])
    assert lb_leg.get_all_servers() == ["s1"]


def test_replica_get_endpoint_descriptors_contracts(rollout_mods):
    R = rollout_mods.sc.ServerRole
    base_fn = _extract_method("verl/workers/rollout/replica.py", "RolloutReplica", "get_endpoint_descriptors")
    assert base_fn(SimpleNamespace(_server_address=None, replica_rank=0), "default") == []
    descs = base_fn(SimpleNamespace(_server_address="10.0.0.1:8000", replica_rank=2), "hybrid")
    assert len(descs) == 1 and (descs[0].role, descs[0].pool_name, descs[0].replica_rank) == (R.UNIFIED, "hybrid", 2)

    vllm_req = _extract_method(
        "verl/workers/rollout/vllm/vllm_pd_replica.py", "vLLMPDReplica", "get_request_server_endpoints"
    )
    vllm_desc = _extract_method(
        "verl/workers/rollout/vllm/vllm_pd_replica.py", "vLLMPDReplica", "get_endpoint_descriptors"
    )
    ph, dh0, dh1 = object(), object(), object()
    vpd = SimpleNamespace(
        replica_rank=1,
        _prefill_server_addresses=["10.0.0.1:8000"],
        _prefill_servers=[ph],
        _decode_server_addresses=["10.0.0.2:9000", "10.0.0.2:9001"],
        _decode_servers=[dh0, dh1],
    )
    assert vllm_req(vpd) == [("10.0.0.1:8000", ph)]
    vdescs = vllm_desc(vpd, "pd_vllm")
    assert [(d.server_id, d.role) for d in vdescs] == [
        ("10.0.0.1:8000", R.PREFILL),
        ("10.0.0.2:9000", R.DECODE),
        ("10.0.0.2:9001", R.DECODE),
    ]
    assert all(d.metadata["backend"] == "vllm" for d in vdescs)

    sgl_desc = _extract_method(
        "verl/workers/rollout/sglang/sglang_pd_replica.py", "SGLangPDReplica", "get_endpoint_descriptors"
    )
    spd = SimpleNamespace(
        replica_rank=0,
        _prefill_server_address="[::1]:8100",
        _prefill_servers=[object()],
        _decode_server_addresses=["[::1]:9100"],
        _decode_servers=[object()],
        _bootstrap_port=39001,
    )
    sdescs = sgl_desc(spd, "pd_sglang")
    assert [(d.server_id, d.role, d.kv_endpoint) for d in sdescs] == [
        ("[::1]:8100", R.PREFILL, "[::1]:39001"),
        ("[::1]:9100", R.DECODE, None),
    ]
    assert sdescs[1].metadata["bootstrap_endpoint"] == "[::1]:39001" and all(
        d.metadata["backend"] == "sglang" for d in sdescs
    )


def test_manager_snapshot_lifecycle_and_pool_registration(rollout_mods, monkeypatch):
    sc, router, ls = rollout_mods.sc, rollout_mods.router, rollout_mods.llm_server
    R, S = sc.ServerRole, sc.EndpointState
    monkeypatch.setattr(ls, "finish_replicas_after_drain", _noop_finish)
    for m in (
        "get_pool_snapshot",
        "set_pool_policy_version",
        "set_endpoint_state",
        "acquire_decision",
        "release_lease",
        "retry_exhausted_cleanups",
    ):
        assert inspect.iscoroutinefunction(getattr(ls.LLMServerManager, m))

    class _Step(IntEnum):
        DONE = 9

    class _FailSyncPD(router.PDGlobalLoadBalancer):
        def __init__(self, install_first_ver: int | None = None):
            super().__init__(servers={})
            self.fail_next, self.install_first_ver = False, install_first_ver

        def sync_pool_snapshot(self, snapshot):
            if self.install_first_ver is not None and snapshot.snapshot_version == self.install_first_ver:
                self.install_first_ver = None
                super().sync_pool_snapshot(snapshot)
                raise RuntimeError("downstream sync failed")
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("sync boom")
            super().sync_pool_snapshot(snapshot)

    async def _run():
        mgr = _pmgr(router, ls)
        mgr._register_pool("pd", [_PDReplica(sc, 0, 1, 2), _PDReplica(sc, 1, 1, 2)], SimpleNamespace())
        s1 = await mgr.get_pool_snapshot()
        assert s1.snapshot_version == 1 and s1.has_pd_topology()
        assert (len(s1.ready_by_role(R.PREFILL)), len(s1.ready_by_role(R.DECODE))) == (2, 4)
        assert (await mgr.get_pool_snapshot()).snapshot_version == 1
        s2 = await mgr.set_pool_policy_version("pd", global_steps=7)
        assert s2.snapshot_version == 2 and all(ep.policy_version == 7 for ep in s2.endpoints)
        s3 = await mgr.set_endpoint_state("10.0.1.2:9001", S.DRAINING)
        assert s3.snapshot_version == 3 and len(s3.ready_by_role(R.DECODE)) == 3
        await mgr.set_endpoint_state("10.0.0.2:9001", S.UNHEALTHY)
        dec, ph, dh = await mgr.acquire_decision(_req(sc, "req-pd-1", require_pd_pair=True, required_policy_version=7))
        assert ph is mgr._endpoint_handles[dec.target_id] and dh is mgr._endpoint_handles[dec.decode_id]
        assert (ph.role, dh.role) == ("prefill", "decode")
        await mgr.release_lease(dec.lease.lease_id, leg="prefill")
        assert (
            mgr.global_load_balancer.get_inflight_count(dec.target_id),
            mgr.global_load_balancer.get_inflight_count(dec.decode_id),
        ) == (0, 1)
        await mgr.release_lease(dec.lease.lease_id, leg="decode")
        await mgr.release_lease(dec.lease.lease_id, leg="all")
        assert mgr.global_load_balancer.get_total_inflight() == 0

        await mgr.disable_pool("pd")
        ds = await mgr.get_pool_snapshot()
        assert (ds.get("10.0.1.2:9001").state, ds.get("10.0.0.2:9001").state, ds.get("10.0.0.1:8000").state) == (
            S.DRAINING,
            S.UNHEALTHY,
            S.PAUSED,
        )
        assert (await mgr.set_endpoint_state("10.0.1.2:9001", S.READY)).get("10.0.1.2:9001").state is S.PAUSED
        sp = await mgr.set_pool_policy_version("pd", global_steps=11, state=S.READY)
        assert sp.get("10.0.0.2:9001").policy_version == 11 and sp.get("10.0.0.2:9001").state is S.PAUSED
        await mgr.enable_pool("pd")
        es = await mgr.get_pool_snapshot()
        assert (es.get("10.0.1.2:9001").state, es.get("10.0.0.2:9001").state, es.get("10.0.0.1:8000").state) == (
            S.READY,
            S.READY,
            S.READY,
        )

        # Rogue self-pair rejected while endpoints are READY; IntEnum rejected atomically without clearing UNHEALTHY.
        orig_lb = mgr.global_load_balancer
        mgr.global_load_balancer = SimpleNamespace(
            select_decision=lambda r: sc.RoutingDecision("10.0.0.2:9000", "10.0.0.2:9000")
        )
        with pytest.raises(RuntimeError, match="must differ"):
            await mgr.acquire_decision(_req(sc, "bad-self"))
        mgr.global_load_balancer = orig_lb

        await mgr.set_pool_policy_version("pd", 7, S.UNHEALTHY)
        before_bad = await mgr.get_pool_snapshot()
        with pytest.raises(TypeError, match="exact int"):
            await mgr.set_pool_policy_version("pd", _Step.DONE, "ready")
        assert await mgr.get_pool_snapshot() == before_bad and mgr._snapshot_sync_dirty is False

        # Atomic unwind on descriptor error, sync error, and install-then-raise rollback.
        class _BrokenDesc:
            replica_rank = 0

            def get_request_server_endpoints(self):
                return [("bad-0", SimpleNamespace(id="h-bad"))]

            def get_endpoint_descriptors(self, pool_name="default"):
                raise RuntimeError("descriptor boom")

        m2 = _make_mgr(ls, _FailSyncPD())
        with pytest.raises(RuntimeError, match="descriptor boom"):
            m2._register_pool("broken", [_BrokenDesc()], SimpleNamespace())
        assert m2._pools == {} and "broken" not in m2._pool_descriptors and "bad-0" not in m2._endpoint_handles
        m2.global_load_balancer.fail_next = True
        with pytest.raises(RuntimeError, match="sync boom"):
            m2._register_pool("pd_fail", [_PDReplica(sc, 0, 1, 1)], SimpleNamespace())
        assert (
            m2._pools == {} and m2._pool_descriptors == {} and m2._endpoint_handles == {} and m2._snapshot_version == 2
        )
        dyn_h = SimpleNamespace(id="dyn-0")
        await m2.add_servers({"dyn-addr": dyn_h})
        d_dyn, r_h, dec_h = await m2.acquire_decision(_req(sc, "dyn-req"))
        assert (d_dyn.target_id, r_h, dec_h) == ("dyn-addr", dyn_h, None)
        await m2.release_lease(d_dyn.lease.lease_id)
        await m2.remove_servers(["dyn-addr"])
        assert "dyn-addr" not in m2._endpoint_handles

        # Failed first pool sync keeps has_registered_pools=False so dynamic fallback stays usable.
        m_first = _make_mgr(ls, _FailSyncPD())
        hv = SimpleNamespace(id="hv")
        await m_first.add_servers({"v": hv})
        m_first.global_load_balancer.fail_next = True
        with pytest.raises(RuntimeError, match="sync boom"):
            m_first._register_pool("first_pool", [_u("u")], SimpleNamespace())
        snap_f = m_first.global_load_balancer._snapshot
        assert snap_f.endpoints == () and snap_f.has_registered_pools is False
        da, ha, _ = await m_first.acquire_decision(_req(sc, "dyn-after"))
        assert (da.target_id, ha) == ("v", hv)
        await m_first.release_lease(da.lease.lease_id)
        m_first.global_load_balancer.sync_pool_snapshot(sc.PoolSnapshot(snap_f.snapshot_version + 1, ()))
        with pytest.raises(RuntimeError, match="No eligible READY"):
            m_first.global_load_balancer.select_decision(_req(sc, "explicit-empty"))

        # Install-then-raise publishes monotonic v3 restoring p1 only.
        m_ir = _make_mgr(ls, _FailSyncPD(install_first_ver=2))
        m_ir._register_pool("p1", [_u("s1")], SimpleNamespace())
        with pytest.raises(RuntimeError, match="downstream sync failed"):
            m_ir._register_pool("p2", [_u("s2")], SimpleNamespace())
        assert list(m_ir._pools) == ["p1"] and m_ir._snapshot_version == 3
        assert [e.server_id for e in m_ir.global_load_balancer._snapshot.endpoints] == ["s1"]

        # Collisions: cross-pool dup, dynamic owner dup, foreign service key, sibling conflict, 1000 failed/ghost churn.
        h1, h2 = SimpleNamespace(ver=1), SimpleNamespace(ver=2)
        m_dup = _gmgr(router, ls)
        m_dup._register_pool("a", [_u("u", h1)], SimpleNamespace())
        da_live, _, _ = await m_dup.acquire_decision(_req(sc, "a-live"))
        with pytest.raises(ValueError, match="duplicates existing"):
            m_dup._register_pool("b", [_u("u", h2)], SimpleNamespace())
        assert m_dup.global_load_balancer.get_all_servers() == ["u"] and (await m_dup.get_server_registry())["u"] is h1
        await m_dup.release_lease(da_live.lease.lease_id)

        m_own = _pmgr(router, ls)
        await m_own.add_servers({"u": h1})
        with pytest.raises(ValueError, match="duplicates existing"):
            m_own._register_pool("p1", [_u("u", h2)], SimpleNamespace())
        assert m_own._endpoint_handles["u"] is h1

        class _Foreign(_UnifiedReplica):
            def get_service_endpoint_handles(self):
                return {"u": "wrong", "v": self._server_handle}

        m_for = _pmgr(router, ls)
        m_for._register_pool("a", [_u("u", h1)], SimpleNamespace())
        with pytest.raises(ValueError, match="foreign handle key"):
            m_for._register_pool("b", [_Foreign("v", h2)], SimpleNamespace())
        assert m_for._endpoint_handles["u"] is h1 and "b" not in m_for._pools

        class _EmptyDesc:
            replica_rank = 0

            def __init__(self, a, h):
                self._a, self._h = a, h

            def get_request_server_endpoints(self):
                return [(self._a, self._h)]

            def get_endpoint_descriptors(self, pool_name):
                return []

        class _StealSibling:
            replica_rank = 1

            def __init__(self, a, h, sa, sh):
                self._a, self._h, self._sa, self._sh = a, h, sa, sh

            def get_request_server_endpoints(self):
                return [(self._a, self._h)]

            def get_endpoint_descriptors(self, pool_name):
                return [_ep(sc, self._sa, R.UNIFIED, pool_name, 1)]

            def get_service_endpoint_handles(self):
                return {self._sa: self._sh}

        m_sib = _pmgr(router, ls)
        with pytest.raises(ValueError, match="conflicting ownership"):
            m_sib._register_pool(
                "pd", [_EmptyDesc("u", h1), _StealSibling("v", h2, "u", SimpleNamespace(id="wrong"))], SimpleNamespace()
            )
        assert "pd" not in m_sib._pools and m_sib._endpoint_handles == {}

        class _FailAdd(router.GlobalRequestLoadBalancer):
            def add_servers(self, servers):
                super().add_servers(servers)
                raise RuntimeError("add boom")

        m_prune = _make_mgr(ls, _FailAdd(servers={}))
        for i in range(1000):
            with pytest.raises(RuntimeError, match="add boom"):
                m_prune._register_pool(f"p{i}", [_u(f"u{i}")], SimpleNamespace())
        assert m_prune._legacy_server_generation == {} and m_prune.global_load_balancer.get_all_servers() == []

        m_ghost = _pmgr(router, ls)
        await m_ghost.remove_servers([f"ghost-{i}" for i in range(1000)])
        assert m_ghost._legacy_server_generation == {}
        await m_ghost.add_servers({"dyn-1": SimpleNamespace(id=1)})
        await m_ghost.remove_servers(["dyn-1"])
        assert m_ghost._legacy_server_generation == {}

        # Failed sync on remove_servers/add_servers marks dirty and republishes on retry.
        m_dir = _make_mgr(ls, _FailSyncPD())
        u = _u("u")
        m_dir._register_pool("p", [u], SimpleNamespace())
        m_dir.global_load_balancer.fail_next = True
        with pytest.raises(RuntimeError, match="sync boom"):
            await m_dir.remove_servers(["u"])
        assert m_dir._snapshot_sync_dirty is True
        await m_dir.remove_servers(["u"])
        assert not m_dir._snapshot_sync_dirty and m_dir.global_load_balancer._snapshot.get("u").state is S.PAUSED
        m_dir.global_load_balancer.fail_next = True
        with pytest.raises(RuntimeError, match="sync boom"):
            await m_dir.add_servers({"u": u._server_handle})
        assert m_dir._snapshot_sync_dirty is True
        await m_dir.add_servers({"u": u._server_handle})
        assert not m_dir._snapshot_sync_dirty and m_dir.global_load_balancer._snapshot.get("u").state is S.READY

        # enable_pool restores removed+quarantined endpoints, syncs exclusions, preserves overrides, rolls back on fail.
        class _TrackAddPD(router.PDGlobalLoadBalancer):
            def __init__(self):
                super().__init__(servers={})
                self.fail_add = False
                self.excluded_history: list[set[str]] = []

            def add_servers(self, servers):
                if self.fail_add:
                    self.fail_add = False
                    raise RuntimeError("enable add boom")
                super().add_servers(servers)

            def set_excluded_servers(self, server_ids):
                self.excluded_history.append(set(server_ids))
                super().set_excluded_servers(server_ids)

        lb_en = _TrackAddPD()
        m_en = _make_mgr(ls, lb_en)
        u_ok = _u("u_ok", SimpleNamespace(id="ok"))
        u_bad = _u("u_bad", SimpleNamespace(id="bad"))
        u_drain = _u("u_drain", SimpleNamespace(id="drain"))
        m_en._register_pool("p", [u_ok, u_bad, u_drain], SimpleNamespace())
        await m_en.set_endpoint_state("u_bad", S.UNHEALTHY)
        await m_en.set_endpoint_state("u_drain", S.DRAINING)
        await m_en.disable_pool("p")
        await m_en.remove_servers(["u_ok", "u_bad", "u_drain"])
        m_en._quarantined_dynamic_endpoints.update({"u_ok", "u_bad", "u_drain"})
        m_en._endpoint_handles.pop("u_ok", None)
        lb_en.fail_add = True
        with pytest.raises(RuntimeError, match="enable add boom"):
            await m_en.enable_pool("p")
        assert "u_ok" in m_en._quarantined_dynamic_endpoints and "u_ok" in m_en._removed_endpoints
        assert "u_ok" not in m_en._endpoint_handles
        lb_en.excluded_history.clear()
        await m_en.enable_pool("p")
        assert m_en._quarantined_dynamic_endpoints == set() and m_en._removed_endpoints == set()
        assert m_en._endpoint_handles["u_ok"] is u_ok._server_handle
        assert lb_en.excluded_history and lb_en.excluded_history[-1] == set()
        snap_en = await m_en.get_pool_snapshot()
        assert (
            snap_en.get("u_ok").state is S.READY
            and snap_en.get("u_bad").state is S.UNHEALTHY
            and snap_en.get("u_drain").state is S.DRAINING
        )

        # enable_pool reconciles removed DECODE endpoint without adding it to legacy balancer,
        # and reconciles endpoints already installed during an earlier partial add_servers failure.
        pd_rep = _PDReplica(sc, 0, 1, 1)
        m_pd_en = _pmgr(router, ls)
        m_pd_en._register_pool("pd", [pd_rep], SimpleNamespace())
        pid, did = "10.0.0.1:8000", "10.0.0.2:9000"
        await m_pd_en.remove_servers([did])
        assert (await m_pd_en.get_pool_snapshot()).get(did).state is S.PAUSED
        await m_pd_en.enable_pool("pd")
        assert (await m_pd_en.get_pool_snapshot()).get(did).state is S.READY
        assert did not in m_pd_en.global_load_balancer.get_all_servers()
        d_pd, h_p, h_d = await m_pd_en.acquire_decision(_req(sc, "pd-restored", require_pd_pair=True))
        assert (d_pd.target_id, d_pd.decode_id) == (pid, did)
        assert h_p is pd_rep._prefill_servers[0] and h_d is pd_rep._decode_servers[0]
        await m_pd_en.release_lease(d_pd.lease.lease_id)

        class _PartialEnablePD(router.PDGlobalLoadBalancer):
            fail_after_first = False

            def add_servers(self, servers):
                if self.fail_after_first:
                    self.fail_after_first = False
                    super().add_servers(servers)
                    raise RuntimeError("partial enable boom")
                super().add_servers(servers)

        lb_part = _PartialEnablePD(servers={})
        m_part = _make_mgr(ls, lb_part)
        u_part = _u("u_part", SimpleNamespace(id="part"))
        m_part._register_pool("p", [u_part], SimpleNamespace())
        await m_part.remove_servers(["u_part"])
        m_part._quarantined_dynamic_endpoints.add("u_part")
        m_part._endpoint_handles.pop("u_part", None)
        lb_part.fail_after_first = True
        with pytest.raises(RuntimeError, match="partial enable boom"):
            await m_part.enable_pool("p")
        assert (
            "u_part" in lb_part.get_all_servers() and (await m_part.get_pool_snapshot()).get("u_part").state is S.PAUSED
        )
        await m_part.enable_pool("p")
        assert m_part._removed_endpoints == set() and m_part._quarantined_dynamic_endpoints == set()
        assert m_part._endpoint_handles["u_part"] is u_part._server_handle
        assert (await m_part.get_pool_snapshot()).get("u_part").state is S.READY

    asyncio.run(_run())


def test_manager_descriptor_attestation_and_release_fields(rollout_mods, monkeypatch):
    sc, router, ls = rollout_mods.sc, rollout_mods.router, rollout_mods.llm_server
    R, S = sc.ServerRole, sc.EndpointState
    monkeypatch.setattr(ls, "finish_replicas_after_drain", _noop_finish)

    async def _run():
        h1, h2 = SimpleNamespace(ver=1), SimpleNamespace(ver=2)
        m = _pmgr(router, ls)
        m._register_pool("p", [_u("u0", h1)], SimpleNamespace())
        await m.remove_servers(["u0"])

        # Raw 1-arg replacement keeps legacy acquire_server working, stays PAUSED, and blocks typed admission.
        await m.add_servers({"u0": h2})
        assert await m.acquire_server("legacy-req") == ("u0", h2)
        await m.release_server("u0", request_id="legacy-req")
        assert (await m.get_pool_snapshot()).get("u0").state is S.PAUSED
        with pytest.raises(RuntimeError, match="No eligible READY"):
            await m.acquire_decision(_req(sc, "typed-blocked"))
        await m.set_endpoint_state("u0", S.READY)
        assert (await m.get_pool_snapshot()).get("u0").state is S.PAUSED
        await m.set_pool_policy_version("p", 1, state=S.READY)
        assert (await m.get_pool_snapshot()).get("u0").state is S.PAUSED
        await m.enable_pool("p")
        assert (await m.get_pool_snapshot()).get("u0").state is S.PAUSED
        assert m._endpoint_handles["u0"] is h2

        # Mismatched descriptor server_id, pool_name, and non-pool target fail closed.
        for sid, desc in (
            ("u0", _ep(sc, "wrong-id", R.PREFILL, "p", 0, pv=2)),
            ("u0", _ep(sc, "u0", R.PREFILL, "other-pool", 0, pv=2)),
            ("dyn", _ep(sc, "dyn", R.UNIFIED, "p", 0, pv=2)),
        ):
            with pytest.raises(ValueError):
                await m.add_servers({sid: h2}, descriptors={sid: desc})
        assert (await m.get_pool_snapshot()).get("u0").state is S.PAUSED

        # Attested replacement admits H2 with the new descriptor's role and policy_version.
        new_desc = _ep(sc, "u0", R.PREFILL, "p", 0, pv=2)
        await m.add_servers({"u0": h2}, descriptors={"u0": new_desc})
        snap = await m.get_pool_snapshot()
        assert (snap.get("u0").state, snap.get("u0").role, snap.get("u0").policy_version) == (S.READY, R.PREFILL, 2)
        dec, handle, _ = await m.acquire_decision(_req(sc, "typed-ok", required_policy_version=2))
        assert (dec.target_id, handle) == ("u0", h2)
        await m.release_lease(dec.lease.lease_id)

        # LLMServerManager.require_release_fields advertises request_id while keeping 1-arg balancers working.
        class _LegacyOneArgLB(router.GlobalRequestLoadBalancer):
            def release_server(self, server_id):
                super().release_server(server_id)

        m_rel = _make_mgr(ls, _LegacyOneArgLB(servers={}))
        assert await m_rel.require_release_fields() == ["request_id"]
        await m_rel.add_servers({"u": h1})
        sid, _ = await m_rel.acquire_server("r1")
        await m_rel.release_server(sid, request_id="r1")
        assert await m_rel.get_total_inflight() == 0

        # Descriptor subclass fails pre-mutation without breaking get_pool_snapshot().
        class _DerivedDesc(sc.EndpointDescriptor):
            pass

        derived = _DerivedDesc("u0", R.PREFILL, "p", 0, S.READY, 3)
        with pytest.raises(TypeError):
            await m.add_servers({"u0": SimpleNamespace(ver=3)}, descriptors={"u0": derived})
        snap_after_sub = await m.get_pool_snapshot()
        assert (snap_after_sub.get("u0").policy_version, m._endpoint_handles["u0"]) == (2, h2)

        # Failed 1-arg replacement stays unattested/PAUSED across enable_pool until attested or restored.
        class _FailAfterAddGlobal(router.GlobalRequestLoadBalancer):
            fail_next = False

            def add_servers(self, servers):
                super().add_servers(servers)
                if self.fail_next:
                    self.fail_next = False
                    raise RuntimeError("post-install boom")

        u1, u2 = SimpleNamespace(ver=1), SimpleNamespace(ver=2)
        lb_fa = _FailAfterAddGlobal(servers={})
        m_fa = _make_mgr(ls, lb_fa)
        m_fa._register_pool("p", [_u("u", u1)], SimpleNamespace())
        lb_fa.fail_next = True
        with pytest.raises(RuntimeError, match="post-install boom"):
            await m_fa.add_servers({"u": u2})
        assert "u" in m_fa._unattested_endpoints
        await m_fa.enable_pool("p")
        assert (await m_fa.get_pool_snapshot()).get("u").state is S.PAUSED
        with pytest.raises(RuntimeError, match="not READY"):
            await m_fa.acquire_decision(_req(sc, "blocked-failed-replace"))
        await m_fa.add_servers({"u": u1})
        d_rec, h_rec, _ = await m_fa.acquire_decision(_req(sc, "restored-orig"))
        assert (d_rec.target_id, h_rec) == ("u", u1)
        await m_fa.release_lease(d_rec.lease.lease_id)

        # Role transitions keep pool.server_addresses/server_handles and DECODE attestation aligned across cycles.
        p1, p2, d2 = SimpleNamespace(id="p1"), SimpleNamespace(id="p2"), SimpleNamespace(id="d2")
        m_role = _pmgr(router, ls)
        m_role._register_pool("p", [_u("u", u1), _u("p", p1)], SimpleNamespace())
        await m_role.add_servers(
            {"u": d2, "p": p2},
            descriptors={
                "u": _ep(sc, "u", R.DECODE, "p", 0, pv=2),
                "p": _ep(sc, "p", R.PREFILL, "p", 1, pv=2),
            },
        )
        assert m_role._pools["p"].server_addresses == ["p"] and "u" not in m_role.global_load_balancer.get_all_servers()
        for phase in ("initial", "re_enable", "cycle"):
            if phase == "re_enable":
                await m_role.enable_pool("p")
            elif phase == "cycle":
                await m_role.disable_pool("p")
                await m_role.enable_pool("p")
            d_pair, hp, hd = await m_role.acquire_decision(_req(sc, f"pair-{phase}", require_pd_pair=True))
            assert (d_pair.target_id, d_pair.decode_id, hp, hd) == ("p", "u", p2, d2)
            await m_role.release_lease(d_pair.lease.lease_id)

        pd_rep = _PDReplica(sc, 0, 1, 1)
        did = "10.0.0.2:9000"
        m_prom = _pmgr(router, ls)
        m_prom._register_pool("pd", [pd_rep], SimpleNamespace())
        await m_prom.add_servers({did: p2}, descriptors={did: _ep(sc, did, R.PREFILL, "pd", 0, pv=2)})
        assert did in m_prom._pools["pd"].server_addresses and did in m_prom.global_load_balancer.get_all_servers()
        await m_prom.disable_pool("pd")
        assert did not in m_prom.global_load_balancer.get_all_servers()
        with pytest.raises(RuntimeError):
            await m_prom.acquire_server("raw-disabled")
        await m_prom.enable_pool("pd")
        await m_prom.remove_servers([did])
        await m_prom.enable_pool("pd")
        assert (await m_prom.get_pool_snapshot()).get(did).state is S.READY
        assert did in m_prom.global_load_balancer.get_all_servers()

        # Failed mixed-role batches never expose an unattested replacement under its old descriptor.
        class _FailRemoveGlobal(router.GlobalRequestLoadBalancer):
            fail_rm = False
            fail_add_after = False

            def remove_servers(self, server_ids):
                if self.fail_rm:
                    self.fail_rm = False
                    raise RuntimeError("remove boom")
                super().remove_servers(server_ids)

            def add_servers(self, servers):
                super().add_servers(servers)
                if self.fail_add_after:
                    self.fail_add_after = False
                    raise RuntimeError("add after remove boom")

        v1, v2 = SimpleNamespace(id="v1"), SimpleNamespace(id="v2")
        lb_mix1 = _FailRemoveGlobal(servers={})
        m_mix1 = _make_mgr(ls, lb_mix1)
        m_mix1._register_pool("p", [_u("u", u1), _u("v", v1)], SimpleNamespace())
        lb_mix1.fail_rm = True
        with pytest.raises(RuntimeError, match="remove boom"):
            await m_mix1.add_servers({"u": d2, "v": v2}, descriptors={"u": _ep(sc, "u", R.DECODE, "p", 0)})
        d_m1, h_m1, _ = await m_mix1.acquire_decision(_req(sc, "m1-a"))
        d_m2, h_m2, _ = await m_mix1.acquire_decision(_req(sc, "m1-b"))
        assert {d_m1.target_id: h_m1, d_m2.target_id: h_m2} == {"u": u1, "v": v1}
        await m_mix1.release_lease(d_m1.lease.lease_id)
        await m_mix1.release_lease(d_m2.lease.lease_id)

        lb_mix2 = _FailRemoveGlobal(servers={})
        m_mix2 = _make_mgr(ls, lb_mix2)
        m_mix2._register_pool("p", [_u("u", u1), _u("v", v1)], SimpleNamespace())
        lb_mix2.fail_add_after = True
        with pytest.raises(RuntimeError, match="add after remove boom"):
            await m_mix2.add_servers({"u": d2, "v": v2}, descriptors={"u": _ep(sc, "u", R.DECODE, "p", 0)})
        assert "v" in m_mix2._unattested_endpoints
        await m_mix2.enable_pool("p")
        snap_mix2 = await m_mix2.get_pool_snapshot()
        assert snap_mix2.get("v").state is S.PAUSED and snap_mix2.get("u").state is S.READY
        assert lb_mix2._servers["u"] is u1
        for i in range(6):
            try:
                d_ok, h_ok, _ = await m_mix2.acquire_decision(_req(sc, f"m2-try-{i}"))
            except RuntimeError as exc:
                assert "not READY" in str(exc)
            else:
                assert (d_ok.target_id, h_ok) == ("u", u1)
                await m_mix2.release_lease(d_ok.lease.lease_id)

        class _FailAddAfterPD(router.PDGlobalLoadBalancer):
            fail_add_after = False

            def add_servers(self, servers):
                super().add_servers(servers)
                if self.fail_add_after:
                    self.fail_add_after = False
                    raise RuntimeError("pd add after remove boom")

        lb_mix_pd = _FailAddAfterPD(servers={})
        m_mix_pd = _make_mgr(ls, lb_mix_pd)
        m_mix_pd._register_pool("p", [_u("u", u1), _u("v", v1)], SimpleNamespace())
        lb_mix_pd.fail_add_after = True
        with pytest.raises(RuntimeError, match="pd add after remove boom"):
            await m_mix_pd.add_servers({"u": d2, "v": v2}, descriptors={"u": _ep(sc, "u", R.DECODE, "p", 0)})
        assert "v" in m_mix_pd._unattested_endpoints
        await m_mix_pd.enable_pool("p")
        assert (await m_mix_pd.get_pool_snapshot()).get("v").state is S.PAUSED
        d_pd_ok, h_pd_ok, _ = await m_mix_pd.acquire_decision(_req(sc, "m2-pd-only-u"))
        assert (d_pd_ok.target_id, h_pd_ok) == ("u", u1)
        await m_mix_pd.release_lease(d_pd_ok.lease.lease_id)

        # Live raw request on PDGlobalLoadBalancer drains cleanly after UNIFIED -> DECODE conversion.
        lb_dr = router.PDGlobalLoadBalancer(servers={})
        m_dr = _make_mgr(ls, lb_dr)
        m_dr._register_pool("p", [_u("u", u1)], SimpleNamespace())
        assert await m_dr.acquire_server("raw-live") == ("u", u1)
        await m_dr.add_servers({"u": d2}, descriptors={"u": _ep(sc, "u", R.DECODE, "p", 0, pv=2)})
        await m_dr.release_server("u", request_id="raw-live")
        assert lb_dr.get_total_inflight() == 0 and lb_dr._orphaned_legacy_inflight == {}

        # Externally replaced endpoints stay excluded from set_pool_policy_version until replica handle returns.
        h_other = SimpleNamespace(id="other")
        m_ver = _pmgr(router, ls)
        m_ver._register_pool("p_ver", [_u("u0", h1), _u("u1", h_other)], SimpleNamespace())
        await m_ver.add_servers({"u0": h2}, descriptors={"u0": _ep(sc, "u0", R.UNIFIED, "p_ver", 0, pv=5)})
        snap_v6 = await m_ver.set_pool_policy_version("p_ver", global_steps=6)
        assert snap_v6.get("u1").policy_version == 6 and snap_v6.get("u0").policy_version == 5
        for i in range(4):
            dv6, hv6, _ = await m_ver.acquire_decision(_req(sc, f"v6-{i}", required_policy_version=6))
            assert (dv6.target_id, hv6) == ("u1", h_other)
            await m_ver.release_lease(dv6.lease.lease_id)
        await m_ver.add_servers({"u0": h1}, descriptors={"u0": _ep(sc, "u0", R.UNIFIED, "p_ver", 0, pv=6)})
        snap_v7 = await m_ver.set_pool_policy_version("p_ver", global_steps=7)
        assert snap_v7.get("u0").policy_version == 7 and snap_v7.get("u1").policy_version == 7

        # Distinct Ray ActorHandle wrappers for the same actor ID restore ownership; spoofed objects do not.
        class _TestActorHandle(ls.ray.actor.ActorHandle):
            def __init__(self, raw_id: bytes):
                self._ray_actor_id = SimpleNamespace(binary=lambda: raw_id)

            def __del__(self):
                pass

        a_w1 = _TestActorHandle(b"\x01" * 16)
        b_w1 = _TestActorHandle(b"\x02" * 16)
        a_w2 = _TestActorHandle(b"\x01" * 16)
        assert a_w2 is not a_w1
        spoof = SimpleNamespace(_ray_actor_id=SimpleNamespace(binary=lambda: b"\x01" * 16))
        assert not ls._same_endpoint_handle(a_w1, spoof)
        assert ls._same_endpoint_handle(a_w1, a_w2)
        assert not ls._same_endpoint_handle(a_w1, b_w1)

        m_ray = _pmgr(router, ls)
        m_ray._register_pool("p_ray", [_u("u", a_w1)], SimpleNamespace())
        await m_ray.add_servers({"u": b_w1}, descriptors={"u": _ep(sc, "u", R.UNIFIED, "p_ray", 0, pv=5)})
        snap_r6 = await m_ray.set_pool_policy_version("p_ray", global_steps=6)
        assert snap_r6.get("u").policy_version == 5 and "u" in m_ray._externally_replaced_endpoints
        await m_ray.add_servers({"u": spoof}, descriptors={"u": _ep(sc, "u", R.UNIFIED, "p_ray", 0, pv=6)})
        assert "u" in m_ray._externally_replaced_endpoints
        await m_ray.add_servers({"u": a_w2}, descriptors={"u": _ep(sc, "u", R.UNIFIED, "p_ray", 0, pv=6)})
        assert "u" not in m_ray._externally_replaced_endpoints
        snap_r7 = await m_ray.set_pool_policy_version("p_ray", global_steps=7)
        assert snap_r7.get("u").policy_version == 7
        dr7, hr7, _ = await m_ray.acquire_decision(_req(sc, "r7-ok", required_policy_version=7))
        assert (dr7.target_id, hr7) == ("u", a_w2)
        await m_ray.release_lease(dr7.lease.lease_id)
        with pytest.raises(RuntimeError, match="policy_version"):
            await m_ray.acquire_decision(_req(sc, "r6-reject", required_policy_version=6))
        assert await m_ray.get_total_inflight() == 0

    asyncio.run(_run())


def test_manager_legacy_fallback_and_cleanup_queues(rollout_mods, monkeypatch):
    sc, router, ls, S = rollout_mods.sc, rollout_mods.router, rollout_mods.llm_server, rollout_mods.sc.EndpointState
    monkeypatch.setattr(ls, "finish_replicas_after_drain", _noop_finish)

    async def _run():
        # Legacy plugin fallback: decode leg ignored, all idempotent, PD/version rejected.
        m_leg = _gmgr(router, ls)
        m_leg._register_pool("hybrid", [_u("10.0.0.9:8000", SimpleNamespace(role="unified"))], SimpleNamespace())
        dec, h, dh = await m_leg.acquire_decision(_req(sc, "leg-1"))
        assert (dec.target_id, dec.decode_id, dh, dec.lease.policy_version, h.role) == (
            "10.0.0.9:8000",
            None,
            None,
            None,
            "unified",
        )
        await m_leg.release_lease(dec.lease.lease_id, leg="decode")
        assert m_leg.global_load_balancer.get_total_inflight() == 1
        await m_leg.release_lease(dec.lease.lease_id, leg="all")
        await m_leg.release_lease(dec.lease.lease_id, leg="all")
        assert m_leg.global_load_balancer.get_total_inflight() == 0
        with pytest.raises(RuntimeError, match="ServiceAwareRouter"):
            await m_leg.acquire_decision(_req(sc, "pd-fail", require_pd_pair=True))
        with pytest.raises(RuntimeError, match="required_policy_version"):
            await m_leg.acquire_decision(_req(sc, "ver-fail", required_policy_version=2))
        await m_leg.set_endpoint_state("10.0.0.9:8000", S.UNHEALTHY)
        with pytest.raises(RuntimeError, match="not READY"):
            await m_leg.acquire_decision(_req(sc, "leg-unhealthy"))
        assert m_leg.global_load_balancer.get_total_inflight() == 0

        # DECODE stays out of legacy balancer & rejected if injected; replacement handle H2 preserved.
        pd_rep = _PDReplica(sc, 0, 1, 1)
        m_dec = _gmgr(router, ls)
        m_dec._register_pool("pd", [pd_rep], SimpleNamespace())
        pid, did, dhand = "10.0.0.1:8000", "10.0.0.2:9000", pd_rep._decode_servers[0]
        await m_dec.remove_servers([did])
        await m_dec.add_servers({did: dhand})
        assert did not in m_dec.global_load_balancer.get_all_servers()
        await m_dec.remove_servers([pid])
        with pytest.raises(RuntimeError, match="No available servers"):
            await m_dec.acquire_decision(_req(sc, "no-prefill"))
        m_dec.global_load_balancer.add_servers({did: dhand})
        with pytest.raises(RuntimeError, match="invalid role='decode'"):
            await m_dec.acquire_decision(_req(sc, "decode-rejected"))
        assert m_dec.global_load_balancer.get_total_inflight() == 0

        h1, h2 = SimpleNamespace(ver=1), SimpleNamespace(ver=2)
        m_h2 = _gmgr(router, ls)
        m_h2._register_pool("p", [_u("u", h1)], SimpleNamespace())
        await m_h2.remove_servers(["u"])
        await m_h2.add_servers({"u": h2})
        await m_h2.disable_pool("p")
        await m_h2.enable_pool("p")
        assert (await m_h2.get_server_registry())["u"] is h2

        # Empty _pool_descriptors rejects PD decision missing decode_id and releases lease.
        released: list[str] = []
        m_emp = _make_mgr(
            ls,
            SimpleNamespace(
                select_decision=lambda r: sc.RoutingDecision(
                    "p0", None, sc.ReservationLease("lease-md", r.request_id, "p0")
                ),
                release_lease=lambda lid: released.append(lid),
            ),
        )
        m_emp._endpoint_handles = {"p0": object()}
        with pytest.raises(RuntimeError, match="decode_id"):
            await m_emp.acquire_decision(_req(sc, "pd-no-decode", require_pd_pair=True))
        assert released == ["lease-md"]

        # Transient release_server error stays retryable.
        class _FlakyRel(router.GlobalRequestLoadBalancer):
            fail_once = True

            def release_server(self, sid, request_id=None):
                if self.fail_once:
                    self.fail_once = False
                    raise RuntimeError("transient release error")
                super().release_server(sid, request_id=request_id)

        m_flk = _make_mgr(ls, _FlakyRel(servers={}))
        m_flk._register_pool("fp", [_u("u")], SimpleNamespace())
        d_flk, _, _ = await m_flk.acquire_decision(_req(sc, "retry-1"))
        with pytest.raises(RuntimeError, match="transient release error"):
            await m_flk.release_lease(d_flk.lease.lease_id)
        assert d_flk.lease.lease_id in m_flk._legacy_leases and m_flk.global_load_balancer.get_total_inflight() == 1
        await m_flk.release_lease(d_flk.lease.lease_id)
        assert d_flk.lease.lease_id not in m_flk._legacy_leases and m_flk.global_load_balancer.get_total_inflight() == 0

        # Post-decrement exception (request_id False/True & port-int status) never queues double-debit.
        for req_id_flag, status_mode in ((False, "default"), (True, "default"), (False, "port_int")):
            lb_pd = _BaseWrapper(
                router.GlobalRequestLoadBalancer(servers={}), req_release_id=req_id_flag, status_mode=status_mode
            )
            m_pd = _make_mgr(ls, lb_pd)
            m_pd._register_pool("p", [_u("u")], SimpleNamespace())
            da, _, _ = await m_pd.acquire_decision(_req(sc, "a"))
            await m_pd.set_endpoint_state("u", S.UNHEALTHY)
            lb_pd.fail_after_dec = True
            with pytest.raises(RuntimeError, match="not READY"):
                await m_pd.acquire_decision(_req(sc, "b-rej"))
            assert m_pd._pending_legacy_releases == [] and lb_pd.get_total_inflight() == 1
            await m_pd.release_lease("missing")
            assert lb_pd.get_total_inflight() == 1
            await m_pd.set_endpoint_state("u", S.READY)
            db, _, _ = await m_pd.acquire_decision(_req(sc, "b-direct"))
            lb_pd.fail_after_dec = True
            with pytest.raises(RuntimeError, match="post debit boom"):
                await m_pd.release_lease(db.lease.lease_id)
            assert lb_pd.get_total_inflight() == 1
            await m_pd.release_lease(db.lease.lease_id)
            assert lb_pd.get_total_inflight() == 1
            await m_pd.release_lease(da.lease.lease_id)
            assert lb_pd.get_total_inflight() == 0

        # Poison legacy release moves to _exhausted_legacy_releases after 5 retries, transient recovers in 2,
        # exhausted entries keep live-gen checks True, and retry_exhausted_cleanups recovers it.
        class _IdentityLB(router.GlobalRequestLoadBalancer):
            def __init__(self):
                super().__init__(servers={})
                self.records: dict[str, str] = {}
                self.fail_transient = self.poison_fail = True
                self.poison_attempts = self.transient_attempts = 0

            def require_release_fields(self):
                return ["request_id"]

            def acquire_server(self, rid, **kw):
                s, h = super().acquire_server(rid)
                self.records[rid] = s
                return s, h

            def release_server(self, sid, request_id=None):
                if request_id == "poison" and self.poison_fail:
                    self.poison_attempts += 1
                    raise RuntimeError("poison fail")
                if request_id == "transient":
                    self.transient_attempts += 1
                    if self.fail_transient:
                        self.fail_transient = False
                        raise RuntimeError("transient fail")
                self.records.pop(request_id, None)
                super().release_server(sid, request_id=request_id)

        lb_id = _IdentityLB()
        m_id = _make_mgr(ls, lb_id)
        m_id._register_pool("p", [_u("u", h1)], SimpleNamespace())
        await m_id.set_endpoint_state("u", S.UNHEALTHY)
        with pytest.raises(RuntimeError, match="not READY"):
            await m_id.acquire_decision(_req(sc, "poison"))
        with pytest.raises(RuntimeError, match="not READY"):
            await m_id.acquire_decision(_req(sc, "transient"))
        for _ in range(5):
            await m_id.release_lease("missing")
        assert lb_id.transient_attempts == 2 and "transient" not in lb_id.records
        assert lb_id.poison_attempts == 6 and m_id._pending_legacy_releases == []
        assert len(m_id._exhausted_legacy_releases) == 1
        assert "u" in m_id._known_server_ids() and m_id._has_live_legacy_lease("u")
        assert m_id._has_live_generation_records("u", m_id._exhausted_legacy_releases[0][2])
        lb_id.poison_fail = False
        rec = await m_id.retry_exhausted_cleanups()
        assert rec["recovered_legacy"] == 1 and rec["remaining_legacy"] == 0 and m_id._exhausted_legacy_releases == []
        assert lb_id.get_total_inflight() == 0 and "poison" not in lb_id.records

        # Service-lease cleanup: drained by release_lease/get_total_inflight/get_status; 6 failures retain in
        # _exhausted_service_lease_releases; recoverable via retry_exhausted_cleanups OR direct release_lease.
        class _FailSvcPD(router.PDGlobalLoadBalancer):
            def __init__(self, fail_count: int):
                super().__init__(servers={})
                self.fail_count = fail_count

            def select_decision(self, req):
                return sc.RoutingDecision("missing-target", None, super().select_decision(req).lease)

            def release_lease(self, lid):
                if self.fail_count > 0:
                    self.fail_count -= 1
                    raise RuntimeError("svc cleanup boom")
                super().release_lease(lid)

        for op in ("release", "total", "status"):
            lb_s = _FailSvcPD(1)
            m_s = _make_mgr(ls, lb_s)
            m_s._register_pool("p", [_u("u")], SimpleNamespace())
            with pytest.raises(RuntimeError, match="not in PoolSnapshot"):
                await m_s.acquire_decision(_req(sc, f"svc-{op}"))
            assert len(m_s._pending_service_lease_releases) == 1
            if op == "release":
                await m_s.release_lease(m_s._pending_service_lease_releases[0][0])
            elif op == "total":
                assert await m_s.get_total_inflight() == 0
            else:
                assert (await m_s.get_status())["total_inflight"] == 0
            assert m_s._pending_service_lease_releases == [] and lb_s.get_total_inflight() == 0

        for recovery in ("rpc", "direct_release"):
            lb_ex = _FailSvcPD(6)
            m_ex = _make_mgr(ls, lb_ex)
            m_ex._register_pool("p", [_u("u")], SimpleNamespace())
            with pytest.raises(RuntimeError, match="not in PoolSnapshot"):
                await m_ex.acquire_decision(_req(sc, f"svc-ex-{recovery}"))
            ex_lid = m_ex._pending_service_lease_releases[0][0]
            for _ in range(5):
                await m_ex.release_lease("missing")
            assert m_ex._pending_service_lease_releases == [] and m_ex._exhausted_service_lease_releases == [ex_lid]
            assert lb_ex.get_total_inflight() == 1
            if recovery == "rpc":
                res = await m_ex.retry_exhausted_cleanups()
                assert res["recovered_service_leases"] == 1 and res["remaining_service_leases"] == 0
            else:
                await m_ex.release_lease(ex_lid)
            assert m_ex._exhausted_service_lease_releases == [] and lb_ex.get_total_inflight() == 0

        # Queue overflow retains oldest evicted entries in _exhausted_* for both queues.
        m_ov = _pmgr(router, ls)
        m_ov._ensure_service_state()
        for i in range(ls._MAX_PENDING_RELEASE_QUEUE + 1):
            m_ov._enqueue_pending_legacy_release("u", f"r-{i}", 0)
            m_ov._enqueue_pending_service_lease_release(f"l-{i}")
        assert m_ov._cleanup_queue_overflows == 2
        assert m_ov._exhausted_legacy_releases == [("u", "r-0", 0)]
        assert m_ov._exhausted_service_lease_releases == ["l-0"]

    asyncio.run(_run())


def test_manager_partial_add_remove_and_quarantine_isolation(rollout_mods):
    sc, router, ls, S = rollout_mods.sc, rollout_mods.router, rollout_mods.llm_server, rollout_mods.sc.EndpointState

    class _RetireLB(router.GlobalRequestLoadBalancer):
        def __init__(self):
            super().__init__(servers={})
            self.records: dict[str, str] = {}

        def require_release_fields(self):
            return ["request_id"]

        def acquire_server(self, rid, **kw):
            s, h = super().acquire_server(rid)
            self.records[rid] = s
            return s, h

        def release_server(self, sid, request_id=None):
            self.records.pop(request_id, None)
            super().release_server(sid, request_id=request_id)

        def retire_stale_request(self, sid, request_id=None):
            self.records.pop(request_id, None)

    class _PreFailGlobal(router.GlobalRequestLoadBalancer):
        fail_before = False

        def add_servers(self, servers):
            if self.fail_before:
                self.fail_before = False
                raise RuntimeError("pre-mutation boom")
            super().add_servers(servers)

    async def _run():
        h1, h2, hv1, hv2 = SimpleNamespace(v=1), SimpleNamespace(v=2), SimpleNamespace(v=3), SimpleNamespace(v=4)

        # Remove/re-add pool endpoint pauses, keeps lease releasable, re-add restores READY.
        m_rr = _pmgr(router, ls)
        m_rr._register_pool("single", [_u("u0", h1)], SimpleNamespace())
        d1, hh1, _ = await m_rr.acquire_decision(_req(sc, "u-req-1"))
        assert hh1 is h1
        await m_rr.remove_servers(["u0"])
        assert (await m_rr.get_pool_snapshot()).get("u0").state is S.PAUSED
        with pytest.raises(RuntimeError, match="No eligible READY"):
            await m_rr.acquire_decision(_req(sc, "blocked"))
        await m_rr.release_lease(d1.lease.lease_id)
        await m_rr.add_servers({"u0": h1})
        d2, _, _ = await m_rr.acquire_decision(_req(sc, "u-req-2"))
        await m_rr.release_lease(d2.lease.lease_id)

        # Generation fencing + retire_stale_request on remove/re-add and direct replace (raw and typed).
        m_f = _gmgr(router, ls)
        m_f._register_pool("p", [_u("u", h1)], SimpleNamespace())
        da, _, _ = await m_f.acquire_decision(_req(sc, "a"))
        await m_f.remove_servers(["u"])
        await m_f.add_servers({"u": h2}, descriptors={"u": _ep(sc, "u", sc.ServerRole.UNIFIED, "p", 0)})
        db, hb, _ = await m_f.acquire_decision(_req(sc, "b"))
        assert hb is h2
        await m_f.release_lease(da.lease.lease_id)
        assert m_f.global_load_balancer.get_total_inflight() == 1
        await m_f.release_lease(db.lease.lease_id)
        assert m_f.global_load_balancer.get_total_inflight() == 0

        for direct_replace in (False, True):
            for use_typed in (False, True):
                lb_r = _RetireLB()
                m_r = _make_mgr(ls, lb_r)
                await m_r.add_servers({"u": h1})
                old_d = (await m_r.acquire_decision(_req(sc, "A")))[0] if use_typed else None
                if not use_typed:
                    await m_r.acquire_server("A")
                if not direct_replace:
                    await m_r.remove_servers(["u"])
                await m_r.add_servers({"u": h2})
                await m_r.acquire_server("B")
                await (
                    m_r.release_lease(old_d.lease.lease_id) if use_typed else m_r.release_server("u", request_id="A")
                )
                assert "A" not in lb_r.records and lb_r.get_total_inflight() == 1
                await m_r.release_server("u", request_id="B")
                assert lb_r.records == {} and lb_r.get_total_inflight() == 0

        # Same-handle partial reinstall resets counter 1 -> 0 and fences old lease A.
        lb_sh = _BaseWrapper(router.GlobalRequestLoadBalancer(servers={}))
        m_sh = _make_mgr(ls, lb_sh)
        m_sh._register_pool("p", [_u("u", h1)], SimpleNamespace())
        da_sh, _, _ = await m_sh.acquire_decision(_req(sc, "req-a"))
        lb_sh.fail_add_after = True
        with pytest.raises(RuntimeError, match="post-mutation boom"):
            await m_sh.add_servers({"u": h1})
        assert lb_sh.get_total_inflight() == 0 and (await m_sh.get_pool_snapshot()).get("u").state is S.PAUSED
        await m_sh.add_servers({"u": h1})
        db_sh, _, _ = await m_sh.acquire_decision(_req(sc, "req-b"))
        await m_sh.release_lease(da_sh.lease.lease_id)
        assert lb_sh.get_total_inflight() == 1
        await m_sh.release_lease(db_sh.lease.lease_id)
        assert lb_sh.get_total_inflight() == 0

        # Pre-super failure on _servers-exposing balancer keeps u READY; single-ID partial reset keeps v READY.
        lb_pre = _PreFailGlobal(servers={})
        m_pre = _make_mgr(ls, lb_pre)
        m_pre._register_pool("p", [_u("u", h1)], SimpleNamespace())
        dp, _, _ = await m_pre.acquire_decision(_req(sc, "a"))
        lb_pre.fail_before = True
        with pytest.raises(RuntimeError, match="pre-mutation boom"):
            await m_pre.add_servers({"u": h2})
        assert (await m_pre.get_pool_snapshot()).get("u").state is S.READY
        await m_pre.release_lease(dp.lease.lease_id)

        for status_mode in ("inflight_dict", "opaque_dict"):
            lb_b = _BaseWrapper(router.GlobalRequestLoadBalancer(servers={}), status_mode=status_mode)
            m_b = _make_mgr(ls, lb_b)
            m_b._register_pool("pv", [_u("v", hv1)], SimpleNamespace())
            dv, _, _ = await m_b.acquire_decision(_req(sc, "v-req"))
            assert dv.target_id == "v" and lb_b.lb.get_inflight_count("v") == 1
            m_b._register_pool("pu", [_u("u", h1)], SimpleNamespace())
            du, _, _ = await m_b.acquire_decision(_req(sc, "u-req"))
            lb_b.reinstall_only = "u"
            with pytest.raises(RuntimeError, match="single-id partial reset"):
                await m_b.add_servers({"u": h2, "v": hv2})
            snap = await m_b.get_pool_snapshot()
            assert snap.get("u").state is S.PAUSED and snap.get("v").state is S.READY
            assert lb_b.lb.get_inflight_count("v") == 1
            await m_b.release_lease(du.lease.lease_id)
            await m_b.release_lease(dv.lease.lease_id)
            assert lb_b.lb.get_inflight_count("v") == 0 and lb_b.get_total_inflight() == 0

        # Dynamic non-pool partial add removes mutated IDs on PD subclass.
        lb_dp = _BaseWrapper(router.PDGlobalLoadBalancer(servers={}))
        m_dp = _make_mgr(ls, lb_dp)
        await m_dp.add_servers({"u": h1})
        lb_dp.fail_add_after = True
        with pytest.raises(RuntimeError, match="post-mutation boom"):
            await m_dp.add_servers({"u": h2})
        assert "u" not in lb_dp.get_all_servers() and "u" not in m_dp._endpoint_handles
        await m_dp.add_servers({"u": h2})
        d_ok, h_ok, _ = await m_dp.acquire_decision(_req(sc, "ok"))
        assert (d_ok.target_id, h_ok) == ("u", h2)
        await m_dp.release_lease(d_ok.lease.lease_id)

        # Protocol-only wrapper: pool pre-mut, dynamic pre-mut quarantine, idle detach, unremovable route-around,
        # failed rollback quarantine, and partial remove clearing only resolved ID.
        lb_pw = _OptInWrapper(router.GlobalRequestLoadBalancer(servers={}))
        m_pw = _make_mgr(ls, lb_pw)
        m_pw._register_pool("p", [_u("u", h1)], SimpleNamespace())
        da_pw, _, _ = await m_pw.acquire_decision(_req(sc, "a-pool"))
        lb_pw.fail_add_before = True
        with pytest.raises(RuntimeError, match="pre-mutation boom"):
            await m_pw.add_servers({"u": h2})
        assert (await m_pw.get_pool_snapshot()).get("u").state is S.PAUSED
        await m_pw.release_lease(da_pw.lease.lease_id)

        lb_dq = _OptInWrapper(router.GlobalRequestLoadBalancer(servers={}))
        m_dq = _make_mgr(ls, lb_dq)
        await m_dq.add_servers({"u": h1})
        da_dq, _, _ = await m_dq.acquire_decision(_req(sc, "a-dyn"))
        lb_dq.fail_add_before = True
        with pytest.raises(RuntimeError, match="pre-mutation boom"):
            await m_dq.add_servers({"u": h2})
        for fn in (lambda: m_dq.acquire_decision(_req(sc, "b1")), lambda: m_dq.acquire_server("b2")):
            with pytest.raises(RuntimeError, match="quarantined"):
                await fn()
        await m_dq.release_lease(da_dq.lease.lease_id)
        await m_dq.add_servers({"u": h2})
        db_dq, _, _ = await m_dq.acquire_decision(_req(sc, "b-ok"))
        await m_dq.release_lease(db_dq.lease.lease_id)

        for unremovable, iters in ((False, 30), (True, 10)):
            lb_q = _OptInWrapper(router.GlobalRequestLoadBalancer(servers={}))
            m_q = _make_mgr(ls, lb_q)
            await m_q.add_servers({"v": hv1})
            dv_q, _, _ = await m_q.acquire_decision(_req(sc, "busy-v"))
            await m_q.add_servers({"u": h1})
            lb_q.fail_add_before, lb_q.fail_remove = True, unremovable
            with pytest.raises(RuntimeError, match="pre-mutation boom"):
                await m_q.add_servers({"u": h2})
            assert ("u" in m_q._quarantined_dynamic_endpoints) is unremovable
            for i in range(iters):
                d, h, _ = await m_q.acquire_decision(_req(sc, f"t-{i}"))
                assert (d.target_id, h) == ("v", hv1)
                await m_q.release_lease(d.lease.lease_id)
                s, h = await m_q.acquire_server(f"r-{i}")
                assert (s, h) == ("v", hv1)
                await m_q.release_server(s, request_id=f"r-{i}")
            await m_q.release_lease(dv_q.lease.lease_id)
            assert lb_q.get_total_inflight() == 0

        lb_rb = _OptInWrapper(router.GlobalRequestLoadBalancer(servers={}))
        m_rb = _make_mgr(ls, lb_rb)
        await m_rb.add_servers({"u": h1})
        await m_rb.acquire_decision(_req(sc, "live"))
        lb_rb.fail_add_after = lb_rb.fail_remove = True
        with pytest.raises(RuntimeError, match="post-mutation boom"):
            await m_rb.add_servers({"u": h2})
        assert "u" in m_rb._quarantined_dynamic_endpoints and "u" not in m_rb._endpoint_handles
        for fn in (lambda: m_rb.acquire_server("raw"), lambda: m_rb.acquire_decision(_req(sc, "typ"))):
            with pytest.raises(RuntimeError, match="quarantined"):
                await fn()

        lb_pr = _OptInWrapper(router.GlobalRequestLoadBalancer(servers={}))
        m_pr = _make_mgr(ls, lb_pr)
        await m_pr.add_servers({"a": h1, "b": hv1})
        lb_pr.fail_add_after, lb_pr.fail_remove_only = True, {"b"}
        with pytest.raises(RuntimeError, match="post-mutation boom"):
            await m_pr.add_servers({"a": h2, "b": hv1})
        assert "a" not in m_pr._quarantined_dynamic_endpoints and "b" in m_pr._quarantined_dynamic_endpoints

    asyncio.run(_run())


def test_manager_quarantine_exclusion_routing_without_probes(rollout_mods):
    sc, router, ls, R = rollout_mods.sc, rollout_mods.router, rollout_mods.llm_server, rollout_mods.sc.ServerRole
    ext_mod = importlib.import_module("verl.workers.rollout.external_router_adapter")

    async def _run():
        hv, hw, h1, h2, h3 = (SimpleNamespace(id=x) for x in ("V", "W", "U1", "U2", "U3"))

        # Non-opt-in wrapper returning quarantined u queues pre-debit failure & drains with zero probes.
        lb_no = _BaseWrapper(router.GlobalRequestLoadBalancer(servers={}), req_release_id=True)
        m_no = _make_mgr(ls, lb_no)
        await m_no.add_servers({"v": hv})
        dv, _, _ = await m_no.acquire_decision(_req(sc, "real-v"))
        await m_no.add_servers({"u": h1})
        lb_no.fail_add_before = lb_no.fail_remove = True
        with pytest.raises(RuntimeError, match="pre-mutation boom"):
            await m_no.add_servers({"u": h2})
        lb_no.force_next_acquire = lb_no.fail_next_release_server = "u"
        with pytest.raises(RuntimeError, match="quarantined"):
            await m_no.acquire_server("raw-hit-u")
        assert len(m_no._pending_legacy_releases) == 1 and lb_no.lb.get_inflight_count("u") == 1
        assert await m_no.get_total_inflight() == 1 and m_no._pending_legacy_releases == []
        await m_no.release_lease(dv.lease.lease_id)
        assert await m_no.get_total_inflight() == 0 and not any(
            r.startswith("__quarantine_probe__") for r in lb_no.acquired_ids
        )

        # Async select_decision blocked across re-add creates zero cross-await probes.
        gate, entered = asyncio.Event(), asyncio.Event()

        class _AsyncPD(_OptInWrapper):
            async def select_decision(self, req):
                entered.set()
                await gate.wait()
                return self.lb.select_decision(req)

            def release_prefill(self, lid):
                return self.lb.release_prefill(lid)

            def release_decode(self, lid):
                return self.lb.release_decode(lid)

            def release_lease(self, lid):
                return self.lb.release_lease(lid)

            def get_inflight_count(self, sid):
                return self.lb.get_inflight_count(sid)

        lb_ap = _AsyncPD(router.PDGlobalLoadBalancer(servers={}))
        m_ap = _make_mgr(ls, lb_ap)
        await m_ap.add_servers({"v": hv, "u": h1})
        sv, _ = await m_ap.acquire_server("raw-v")
        other = "u" if sv == "v" else "v"
        lb_ap.fail_add_before = lb_ap.fail_remove = True
        with pytest.raises(RuntimeError, match="pre-mutation boom"):
            await m_ap.add_servers({other: h2})
        dt = asyncio.create_task(m_ap.acquire_decision(_req(sc, "typed-wait")))
        await entered.wait()
        await m_ap.add_servers({other: h3})
        ns, _ = await m_ap.acquire_server("raw-u3")
        before = lb_ap.lb.get_inflight_count(other)
        gate.set()
        dw, _, _ = await dt
        await m_ap.release_lease(dw.lease.lease_id)
        await m_ap.release_server(sv, request_id="raw-v")
        assert lb_ap.lb.get_inflight_count(other) == before
        await m_ap.release_server(ns, request_id="raw-u3")
        assert lb_ap.get_total_inflight() == 0

        # Stale raw release after post-install reset + re-add cannot debit replacement (typed or raw).
        for mode in ("typed", "raw"):
            lb_sr = _OptInWrapper(router.GlobalRequestLoadBalancer(servers={}))
            m_sr = _make_mgr(ls, lb_sr)
            await m_sr.add_servers({"u": h1})
            await m_sr.acquire_server("old-raw")
            lb_sr.fail_add_after = lb_sr.fail_remove = True
            with pytest.raises(RuntimeError, match="post-mutation boom"):
                await m_sr.add_servers({"u": h2})
            await m_sr.add_servers({"u": h3})
            dn = (await m_sr.acquire_decision(_req(sc, "new-req")))[0] if mode == "typed" else None
            if mode == "raw":
                await m_sr.acquire_server("new-req")
            await m_sr.release_server("u", request_id="old-raw")
            assert lb_sr.lb.get_inflight_count("u") == 1
            await (
                m_sr.release_lease(dn.lease.lease_id)
                if mode == "typed"
                else m_sr.release_server("u", request_id="new-req")
            )
            assert lb_sr.lb.get_inflight_count("u") == 0

        # 65 live requests + quarantined u, sticky+full_determinism, PD live leases, prompt_ids requirement.
        lb_65 = _OptInWrapper(router.GlobalRequestLoadBalancer(servers={}))
        m_65 = _make_mgr(ls, lb_65)
        await m_65.add_servers({"v": hv})
        live65 = [(await m_65.acquire_decision(_req(sc, f"live-{i}")))[0].lease.lease_id for i in range(65)]
        await m_65.add_servers({"u": h1})
        lb_65.fail_add_before = lb_65.fail_remove = True
        with pytest.raises(RuntimeError, match="pre-mutation boom"):
            await m_65.add_servers({"u": h2})
        for i in range(30):
            s, h = await m_65.acquire_server(f"raw65-{i}")
            assert (s, h) == ("v", hv)
            await m_65.release_server(s, request_id=f"raw65-{i}")
            d, h, _ = await m_65.acquire_decision(_req(sc, f"typed65-{i}"))
            assert (d.target_id, h) == ("v", hv)
            await m_65.release_lease(d.lease.lease_id)
        assert not any(r.startswith("__quarantine_probe__") for r in lb_65.acquired_ids)
        assert len(lb_65.lb._request_id_to_server) == 125
        for lid in live65:
            await m_65.release_lease(lid)
        assert lb_65.get_total_inflight() == 0

        lb_det = _OptInWrapper(router.GlobalRequestLoadBalancer(servers={}, full_determinism=True))
        m_det = _make_mgr(ls, lb_det)
        await m_det.add_servers({"v": hv, "w": hw, "u": h1})
        lb_det.lb._request_id_to_server["sticky-u"] = "u"
        lb_det.fail_add_before = lb_det.fail_remove = True
        with pytest.raises(RuntimeError, match="pre-mutation boom"):
            await m_det.add_servers({"u": h2})
        ss, _ = await m_det.acquire_server("sticky-u")
        assert (
            ss in ("v", "w")
            and lb_det.lb._request_id_to_server["sticky-u"] == "u"
            and lb_det.lb.get_inflight_count("u") == 0
        )
        await m_det.release_server(ss, request_id="sticky-u")
        for i in range(30):
            s, _ = await m_det.acquire_server(f"det-{i}")
            assert s in ("v", "w")
            await m_det.release_server(s, request_id=f"det-{i}")
            d, _, _ = await m_det.acquire_decision(_req(sc, f"tdet-{i}"))
            assert d.target_id in ("v", "w")
            await m_det.release_lease(d.lease.lease_id)

        pd_lb = router.PDGlobalLoadBalancer(servers={})
        m_pd = _make_mgr(ls, pd_lb)
        await m_pd.add_servers({"v": hv})
        pd_live = [(await m_pd.acquire_decision(_req(sc, f"pl-{i}")))[0].lease.lease_id for i in range(3)]
        await m_pd.add_servers({"u": h1})
        m_pd._quarantined_dynamic_endpoints.add("u")
        m_pd._endpoint_handles.pop("u", None)
        m_pd._sync_excluded_servers()
        for i in range(30):
            s, h = await m_pd.acquire_server(f"pr-{i}")
            assert (s, h) == ("v", hv)
            await m_pd.release_server(s, request_id=f"pr-{i}")
            d, h, _ = await m_pd.acquire_decision(_req(sc, f"pt-{i}"))
            assert (d.target_id, h) == ("v", hv)
            await m_pd.release_lease(d.lease.lease_id)
        for lid in pd_live:
            await m_pd.release_lease(lid)
        assert pd_lb.get_total_inflight() == 0

        lb_req = _OptInWrapper(router.GlobalRequestLoadBalancer(servers={}), req_prompt=True)
        m_req = _make_mgr(ls, lb_req)
        await m_req.add_servers({"v": hv, "u": h1})
        lb_req.fail_add_before = lb_req.fail_remove = True
        with pytest.raises(RuntimeError, match="pre-mutation boom"):
            await m_req.add_servers({"u": h2})
        dr, hr, _ = await m_req.acquire_decision(_req(sc, "req-p", extra={"prompt_ids": [1, 2, 3]}))
        assert (dr.target_id, hr) == ("v", hv)
        await m_req.release_lease(dr.lease.lease_id)

        seen_cands: list[list[str]] = []

        async def _cap(url, payload, timeout_s, headers):
            seen_cands.append([c["server_id"] for c in payload["candidates"]])
            return {"target_id": "v"}

        ext = ext_mod.ExternalDecisionRouterAdapter(decision_url="http://127.0.0.1:8080/decide", transport=_cap)
        ext.sync_pool_snapshot(
            sc.PoolSnapshot(1, (_ep(sc, "u", R.UNIFIED, "default", 0), _ep(sc, "v", R.UNIFIED, "default", 1)))
        )
        ext.set_excluded_servers(["u"])
        de = await ext.select_decision(_req(sc, "ext-1"))
        assert de.target_id == "v" and seen_cands == [["v"]]
        with pytest.raises(ValueError, match="excluded"):
            ext._local_router.reserve_decision(_req(sc, "ext-bad"), target_id="u")
        ext.release_lease(de.lease.lease_id)
        await ext.aclose()

    asyncio.run(_run())


def test_manager_generation_scoping_and_raw_tracking_bounds(rollout_mods, monkeypatch):
    sc, router, ls, S = rollout_mods.sc, rollout_mods.router, rollout_mods.llm_server, rollout_mods.sc.EndpointState
    ext_mod = importlib.import_module("verl.workers.rollout.external_router_adapter")
    monkeypatch.setattr(ls, "finish_replicas_after_drain", _noop_finish)

    def _factories():
        return (
            (True, lambda: router.GlobalRequestLoadBalancer(servers={})),
            (False, lambda: router.PDGlobalLoadBalancer(servers={})),
            (False, lambda: ext_mod.ExternalDecisionRouterAdapter(decision_url="http://127.0.0.1:8080/decide")),
        )

    async def _run():
        h1, h2, h3, hv1 = (SimpleNamespace(id=x) for x in ("U1", "U2", "U3", "V1"))

        # Orphan retirement across all 8 combos + 5 disable/enable cycles.
        for mode in ("pool", "dynamic"):
            for readd in (False, True):
                for pass_id in (False, True):
                    lb = router.PDGlobalLoadBalancer(servers={})
                    m = _make_mgr(ls, lb)
                    m._register_pool("p", [_u("u", h1)], SimpleNamespace()) if mode == "pool" else await m.add_servers(
                        {"u": h1}
                    )
                    assert (await m.acquire_server("old-req"))[0] == "u"
                    await (m.disable_pool("p") if mode == "pool" else m.remove_servers(["u"]))
                    if readd:
                        await (m.enable_pool("p") if mode == "pool" else m.add_servers({"u": h2}))
                        await m.acquire_server("new-req")
                        assert lb.get_total_inflight() == 2
                    await m.release_server("u", request_id="old-req" if pass_id else None)
                    if readd:
                        assert lb.get_total_inflight() == 1
                        await m.release_server("u", request_id="new-req" if pass_id else None)
                    assert lb.get_total_inflight() == 0 and lb._orphaned_legacy_inflight == {}

        m_cyc = _pmgr(router, ls)
        m_cyc._register_pool("p", [_u("u", h1)], SimpleNamespace())
        for i in range(5):
            await m_cyc.acquire_server(f"cyc-{i}")
            await m_cyc.disable_pool("p")
            await m_cyc.release_server("u", request_id=f"cyc-{i}")
            assert m_cyc.global_load_balancer.get_total_inflight() == 0
            await m_cyc.enable_pool("p")

        # Post-debit anon raw release + flaky get_all_servers + double stale ID.
        lb_f = _BaseWrapper(router.GlobalRequestLoadBalancer(servers={}))
        m_f = _make_mgr(ls, lb_f)
        await m_f.add_servers({"u": h1})
        await m_f.acquire_server("old")
        lb_f.fail_after_dec = True
        with pytest.raises(RuntimeError, match="post debit boom"):
            await m_f.release_server("u", request_id=None)
        await m_f.add_servers({"u": h2})
        await m_f.acquire_server("new")
        await m_f.release_server("u", request_id=None)
        assert await m_f.get_total_inflight() == 0

        class _FlakyGA(router.GlobalRequestLoadBalancer):
            fail_ga = False

            def get_all_servers(self):
                if self.fail_ga:
                    self.fail_ga = False
                    raise RuntimeError("status unavailable")
                return super().get_all_servers()

        lb_ga = _FlakyGA(servers={})
        m_ga = _make_mgr(ls, lb_ga)
        await m_ga.add_servers({"u": h1})
        await m_ga.acquire_server("a")
        await m_ga.acquire_server("b")
        lb_ga.fail_ga = True
        await m_ga.release_server("u", request_id="b")
        await m_ga.release_server("u", request_id="b")
        assert lb_ga.get_total_inflight() == 1
        await m_ga.release_server("u", request_id="a")
        assert lb_ga.get_total_inflight() == 0

        # Like-scoped per-server inflight read failure (pre-debit retryable & post-debit idempotent).
        class _MetricLB(_BaseWrapper):
            fail_read_at = reads = 0
            skip_debit = False

            def get_inflight_count(self, sid):
                self.reads += 1
                if self.reads == self.fail_read_at:
                    raise RuntimeError("metric read failed")
                return self.lb.get_inflight_count(sid)

            def release_server(self, sid, request_id=None):
                if self.skip_debit:
                    self.skip_debit = False
                    raise RuntimeError("pre-debit boom")
                return super().release_server(sid, request_id=request_id)

        lb_m1 = _MetricLB(router.GlobalRequestLoadBalancer(servers={}))
        m_m1 = _make_mgr(ls, lb_m1)
        await m_m1.add_servers({"u": h1})
        await m_m1.acquire_server("A")
        await m_m1.add_servers({"v": hv1})
        await m_m1.acquire_server("B")
        lb_m1.fail_read_at, lb_m1.skip_debit = 1, True
        with pytest.raises(RuntimeError, match="pre-debit boom"):
            await m_m1.release_server("u", request_id="A")
        await m_m1.release_server("u", request_id="A")
        await m_m1.release_server("v", request_id="B")
        assert lb_m1.get_total_inflight() == 0

        lb_m2 = _MetricLB(router.GlobalRequestLoadBalancer(servers={}))
        m_m2 = _make_mgr(ls, lb_m2)
        await m_m2.add_servers({"u": h1})
        await m_m2.acquire_server("A")
        lb_m2.fail_read_at, lb_m2.fail_after_dec = 2, True
        with pytest.raises(RuntimeError, match="post debit boom"):
            await m_m2.release_server("u", request_id="A")
        await m_m2.acquire_server("C")
        await m_m2.release_server("u", request_id="A")
        assert lb_m2.lb.get_inflight_count("u") == 1
        await m_m2.release_server("u", request_id="C")
        assert lb_m2.get_total_inflight() == 0

        # Cross-gen reverse-order named, anon prefers oldest, mixed anon+named drain, orphan scoping (both orders).
        for is_g, fac in _factories():
            lb = fac()
            m = _make_mgr(ls, lb)
            await m.add_servers({"u": h1})
            await m.acquire_server("old")
            await m.remove_servers(["u"])
            await m.add_servers({"u": h2})
            await m.acquire_server("new")
            await m.release_server("u", request_id="new")
            assert await m.get_total_inflight() == (0 if is_g else 1)
            await m.release_server("u", request_id="old")
            assert await m.get_total_inflight() == 0
            if hasattr(lb, "aclose"):
                await lb.aclose()

            lb_a = fac()
            m_a = _make_mgr(ls, lb_a)
            await m_a.add_servers({"u": h1})
            await m_a.acquire_server("old")
            await m_a.remove_servers(["u"])
            await m_a.add_servers({"u": h2})
            await m_a.acquire_server("new")
            await m_a.release_server("u", request_id=None)
            assert await m_a.get_total_inflight() == 1
            await m_a.release_server("u", request_id="old")
            assert await m_a.get_total_inflight() == 1
            await m_a.release_server("u", request_id="new")
            assert await m_a.get_total_inflight() == 0
            if hasattr(lb_a, "aclose"):
                await lb_a.aclose()

        # Two anonymous releases follow 1 -> 1 -> 0 after failed post-install, direct replacement, and remove/re-add.
        class _FailAfterInstall(router.GlobalRequestLoadBalancer):
            fail_after_super = False

            def add_servers(self, servers):
                super().add_servers(servers)
                if self.fail_after_super:
                    self.fail_after_super = False
                    raise RuntimeError("post-install boom")

        lb_fi = _FailAfterInstall(servers={})
        m_fi = _make_mgr(ls, lb_fi)
        await m_fi.add_servers({"u": h1})
        await m_fi.acquire_server("old")
        lb_fi.fail_after_super = True
        with pytest.raises(RuntimeError, match="post-install boom"):
            await m_fi.add_servers({"u": h2})
        await m_fi.add_servers({"u": h3})
        await m_fi.acquire_server("new")
        assert lb_fi.get_total_inflight() == 1
        await m_fi.release_server("u")
        assert lb_fi.get_total_inflight() == 1
        await m_fi.release_server("u")
        assert lb_fi.get_total_inflight() == 0

        for lb_cls in (router.GlobalRequestLoadBalancer, router.PDGlobalLoadBalancer):
            for do_remove in (False, True):
                lb_two = lb_cls(servers={})
                m_two = _make_mgr(ls, lb_two)
                await m_two.add_servers({"u": h1})
                await m_two.acquire_server("old")
                if do_remove:
                    await m_two.remove_servers(["u"])
                await m_two.add_servers({"u": h2})
                await m_two.acquire_server("new")
                if not do_remove:
                    assert lb_two.get_total_inflight() == 1
                await m_two.release_server("u")
                assert lb_two.get_total_inflight() == 1
                await m_two.release_server("u")
                assert lb_two.get_total_inflight() == 0

        for is_g, fac in _factories():
            for second in ("b", "a"):
                lb_mx = fac()
                m_mx = _make_mgr(ls, lb_mx)
                await m_mx.add_servers({"u": h1})
                await m_mx.acquire_server("a")
                await m_mx.acquire_server("b")
                await m_mx.release_server("u", request_id=None)
                assert await m_mx.get_total_inflight() == 1
                await m_mx.release_server("u", request_id=second)
                assert (
                    await m_mx.get_total_inflight() == 0
                    and m_mx._raw_tracked_requests == {}
                    and m_mx._raw_named_total == {}
                )
                await m_mx.acquire_server("c")
                await m_mx.release_server("u", request_id="a")
                assert await m_mx.get_total_inflight() == 1
                await m_mx.release_server("u", request_id="c")
                assert await m_mx.get_total_inflight() == 0
                if hasattr(lb_mx, "aclose"):
                    await lb_mx.aclose()

            if not is_g:
                for order in ("rm_add_reset", "reset_rm"):
                    lbo = fac()
                    mo = _make_mgr(ls, lbo)
                    await mo.add_servers({"u": h1})
                    await mo.acquire_server("A")
                    if order == "rm_add_reset":
                        await mo.remove_servers(["u"])
                        await mo.add_servers({"u": h2})
                        await mo.acquire_server("B")
                        await mo.add_servers({"u": h3})
                        await mo.release_server("u", request_id="B")
                    else:
                        await mo.add_servers({"u": h2})
                        await mo.acquire_server("B")
                        await mo.remove_servers(["u"])
                        await mo.release_server("u", request_id="A")
                    assert lbo.get_total_inflight() == 1
                    await mo.release_server("u", request_id="A" if order == "rm_add_reset" else "B")
                    assert lbo.get_total_inflight() == 0
                    if hasattr(lbo, "aclose"):
                        await lbo.aclose()

        # Anchor + 64/65/70,000 short anon completions stay <= 65 tracked & anchor releasable (named or anon).
        for short_n in (64, 65, 70_000):
            for final_named in (True, False):
                for _, fac in _factories():
                    lb = fac()
                    m = _make_mgr(ls, lb)
                    await m.add_servers({"u": h1})
                    await m.acquire_server("anchor")
                    for i in range(short_n):
                        await m.acquire_server(f"s-{i}")
                        await m.release_server("u", request_id=None)
                    assert await m.get_total_inflight() == 1 and len(m._raw_tracked_requests) <= 65
                    if final_named:
                        assert ("u", "anchor") in m._raw_tracked_requests
                    await m.release_server("u", request_id="anchor" if final_named else None)
                    assert await m.get_total_inflight() == 0 and m._raw_tracked_requests == {} and m._raw_gen_live == {}
                    if hasattr(lb, "aclose"):
                        await lb.aclose()

        # 4,000 distinct-ID anon releases stay O(1) (< 0.2s) & 65,536 completions preserve typed-lease ownership.
        m_p = _gmgr(router, ls)
        await m_p.add_servers({"u": h1})
        for i in range(4000):
            await m_p.acquire_server(f"p-{i}")
        t0 = time.monotonic()
        for _ in range(4000):
            await m_p.release_server("u", request_id=None)
        assert time.monotonic() - t0 < 0.2 and m_p.global_load_balancer.get_total_inflight() == 0

        m_own = _gmgr(router, ls)
        await m_own.add_servers({"u": h1})
        await m_own.acquire_server("a")
        await m_own.release_server("u", request_id="a")
        for i in range(65_536):
            await m_own.acquire_server(f"o-{i}")
            await m_own.release_server("u", request_id=f"o-{i}")
        dt, _, _ = await m_own.acquire_decision(_req(sc, "typed-live"))
        await m_own.release_server("u", request_id="a")
        assert m_own.global_load_balancer.get_total_inflight() == 1 and len(m_own._active_leases) == 1
        await m_own.release_lease(dt.lease.lease_id)
        assert m_own.global_load_balancer.get_total_inflight() == 0

        # Dynamic ID churn retains zero history; typed-only ignores spurious unmatched raw releases.
        m_ch = _gmgr(router, ls)
        for i in range(10_000):
            sid = f"dyn-{i}"
            await m_ch.add_servers({sid: SimpleNamespace(idx=i)})
            await m_ch.acquire_server(f"req-{i}")
            await m_ch.release_server(sid, request_id=f"req-{i}")
            await m_ch.remove_servers([sid])
        await m_ch.clear_sticky_cache()
        assert (
            m_ch._manager_acquisition_seen is True
            and m_ch._raw_tracked_requests == {}
            and m_ch._legacy_server_generation == {}
        )
        m_to = _gmgr(router, ls)
        await m_to.add_servers({"u": h1})
        d_to, _, _ = await m_to.acquire_decision(_req(sc, "typed-only"))
        await m_to.release_server("u")
        await m_to.release_server("u", request_id="bogus")
        assert m_to.global_load_balancer.get_total_inflight() == 1
        await m_to.release_lease(d_to.lease.lease_id)
        assert m_to.global_load_balancer.get_total_inflight() == 0

        # Like-scoped debit observation on retire_orphaned_legacy (post-debit 2->1->1->0, pre-debit 2->2->1->0).
        class _OrphPD(router.PDGlobalLoadBalancer):
            fail_before = fail_after = False

            def retire_orphaned_legacy(self, sid: str) -> bool:
                if self.fail_before:
                    self.fail_before = False
                    raise RuntimeError("pre-debit orphan boom")
                res = super().retire_orphaned_legacy(sid)
                if self.fail_after:
                    self.fail_after = False
                    raise RuntimeError("post-debit orphan boom")
                return res

        for wrap in (False, True):
            inner = _OrphPD(servers={})
            lb = (
                ext_mod.ExternalDecisionRouterAdapter(decision_url="http://127.0.0.1:8080/decide", local_router=inner)
                if wrap
                else inner
            )
            m = _make_mgr(ls, lb)
            await m.add_servers({"u": h1})
            await m.acquire_server("A")
            await m.acquire_server("B")
            await m.remove_servers(["u"])
            inner.fail_after = True
            with pytest.raises(RuntimeError, match="post-debit orphan boom"):
                await m.release_server("u", request_id="A")
            await m.release_server("u", request_id="A")
            assert lb.get_total_inflight() == 1
            await m.release_server("u", request_id="B")
            assert lb.get_total_inflight() == 0 and inner._orphaned_legacy_inflight == {}
            if hasattr(lb, "aclose"):
                await lb.aclose()

        po = _OrphPD(servers={})
        m_po = _make_mgr(ls, po)
        await m_po.add_servers({"u": h1})
        await m_po.acquire_server("A")
        await m_po.acquire_server("B")
        await m_po.remove_servers(["u"])
        po.fail_before = True
        with pytest.raises(RuntimeError, match="pre-debit orphan boom"):
            await m_po.release_server("u", request_id="A")
        assert po.get_total_inflight() == 2
        await m_po.release_server("u", request_id="A")
        await m_po.release_server("u", request_id="B")
        assert po.get_total_inflight() == 0

        # Committing remove_servers/disable_pool before raising reconciles orphan gens & flaky get_all_servers.
        class _FlakyRmPD(router.PDGlobalLoadBalancer):
            fail_before = fail_after = False
            remove_only: str | None = None
            fail_ga_after = ga_cnt = 0

            def remove_servers(self, server_ids):
                if self.fail_before:
                    self.fail_before = False
                    self.ga_cnt, self.fail_ga_after = self.fail_ga_after, 0
                    raise RuntimeError("pre-remove boom")
                if self.remove_only is not None:
                    t, self.remove_only = self.remove_only, None
                    super().remove_servers([t])
                    raise RuntimeError("partial remove boom")
                super().remove_servers(server_ids)
                if self.fail_after:
                    self.fail_after = False
                    self.ga_cnt, self.fail_ga_after = self.fail_ga_after, 0
                    raise RuntimeError("post-remove boom")

            def get_all_servers(self):
                if self.ga_cnt > 0:
                    self.ga_cnt -= 1
                    raise RuntimeError("inspect boom")
                return super().get_all_servers()

        lb_fr = _FlakyRmPD(servers={})
        m_fr = _make_mgr(ls, lb_fr)
        m_fr._register_pool("p", [_u("u", h1)], SimpleNamespace())
        await m_fr.acquire_server("A")
        lb_fr.fail_after = True
        with pytest.raises(RuntimeError, match="post-remove boom"):
            await m_fr.disable_pool("p")
        assert m_fr._removed_endpoints == set() and (await m_fr.get_pool_snapshot()).get("u").state is S.PAUSED
        await m_fr.enable_pool("p")
        await m_fr.acquire_server("B")
        await m_fr.release_server("u", request_id="A")
        await m_fr.release_server("u", request_id="B")
        assert lb_fr.get_total_inflight() == 0

        lb_pr = _FlakyRmPD(servers={})
        m_pr = _make_mgr(ls, lb_pr)
        await m_pr.add_servers({"u": h1, "v": hv1})
        su, _ = await m_pr.acquire_server("ru")
        sv, _ = await m_pr.acquire_server("rv")
        rmap = {su: "ru", sv: "rv"}
        lb_pr.remove_only = "u"
        with pytest.raises(RuntimeError, match="partial remove boom"):
            await m_pr.remove_servers(["u", "v"])
        assert "v" in lb_pr.get_all_servers() and "u" not in lb_pr.get_all_servers()
        await m_pr.add_servers({"u": h2})
        await m_pr.release_server("u", request_id=rmap["u"])
        assert lb_pr.get_inflight_count("v") == 1
        await m_pr.release_server("v", request_id=rmap["v"])
        assert lb_pr.get_total_inflight() == 0

        for commit_first in (True, False):
            lb_c = _FlakyRmPD(servers={})
            m_c = _make_mgr(ls, lb_c)
            await m_c.add_servers({"u": h1})
            await m_c.acquire_server("A")
            lb_c.fail_after, lb_c.fail_before, lb_c.fail_ga_after = commit_first, not commit_first, 1
            with pytest.raises(RuntimeError, match="remove boom"):
                await m_c.remove_servers(["u"])
            assert "u" in m_c._unresolved_removal_candidates
            if commit_first:
                await m_c.add_servers({"u": h2})
                await m_c.acquire_server("B")
                await m_c.release_server("u", request_id="A")
                assert lb_c.get_total_inflight() == 1
                await m_c.release_server("u", request_id="B")
            else:
                await m_c.release_server("u", request_id="A")
            assert m_c._unresolved_removal_candidates == {} and lb_c.get_total_inflight() == 0
            assert lb_c._orphaned_legacy_inflight == {}

        # Synchronous snapshot-publication failure in disable_pool still aborts/sleeps replicas and allows retry.
        class _FlakySyncPD(router.PDGlobalLoadBalancer):
            fail_sync = False
            fail_cancel = False

            def sync_pool_snapshot(self, snapshot):
                if self.fail_sync:
                    raise RuntimeError("sync boom")
                if self.fail_cancel:
                    fut = asyncio.get_running_loop().create_future()
                    fut.cancel()
                    fut.result()
                super().sync_pool_snapshot(snapshot)

        class _TrackedReplica(_UnifiedReplica):
            def __init__(self, addr: str, handle=None):
                super().__init__(addr, handle)
                self.calls: list[str] = []
                self.fail_abort = False

            async def abort_all_requests(self, reject_request=False):
                self.calls.append(f"abort:{reject_request}")
                if self.fail_abort:
                    self.fail_abort = False
                    raise RuntimeError("abort boom")

            async def sleep_engines(self):
                self.calls.append("sleep")

        lb_fs = _FlakySyncPD(servers={})
        m_fs = _make_mgr(ls, lb_fs)
        rep_fs = _TrackedReplica("u", h1)
        m_fs._register_pool("p", [rep_fs], SimpleNamespace())
        lb_fs.fail_sync = True
        with pytest.raises(RuntimeError, match="sync boom"):
            await m_fs.disable_pool("p")
        assert rep_fs.calls == ["abort:True", "sleep"]
        assert "u" not in lb_fs.get_all_servers() and m_fs._snapshot_sync_dirty is True
        assert (await m_fs.get_pool_snapshot()).get("u").state is S.PAUSED
        with pytest.raises(RuntimeError, match="not READY"):
            await m_fs.acquire_decision(_req(sc, "stale-plugin"))
        assert lb_fs.get_total_inflight() == 0

        rep_fs.calls.clear()
        rep_fs.fail_abort = True
        with pytest.raises(RuntimeError, match="abort boom"):
            await m_fs.disable_pool("p")
        assert rep_fs.calls == ["abort:True"]
        rep_fs.calls.clear()
        with pytest.raises(RuntimeError, match="sync boom"):
            await m_fs.disable_pool("p")
        assert rep_fs.calls == ["abort:True", "sleep"]
        rep_fs.calls.clear()
        lb_fs.fail_sync = False
        await m_fs.disable_pool("p")
        assert rep_fs.calls == ["abort:True", "sleep"]
        assert m_fs._snapshot_sync_dirty is False and lb_fs._snapshot.get("u").state is S.PAUSED

        # Synchronous CancelledError from a cancelled Future inside sync_pool_snapshot still drains replicas.
        lb_fc = _FlakySyncPD(servers={})
        m_fc = _make_mgr(ls, lb_fc)
        rep_fc = _TrackedReplica("u", h1)
        m_fc._register_pool("p", [rep_fc], SimpleNamespace())
        lb_fc.fail_cancel = True
        with pytest.raises(asyncio.CancelledError):
            await m_fc.disable_pool("p")
        assert rep_fc.calls == ["abort:True", "sleep"]
        assert "u" not in lb_fc.get_all_servers() and m_fc._snapshot_sync_dirty is True
        assert (await m_fc.get_pool_snapshot()).get("u").state is S.PAUSED
        with pytest.raises(RuntimeError, match="not READY"):
            await m_fc.acquire_decision(_req(sc, "stale-cancel"))
        assert lb_fc.get_total_inflight() == 0
        lb_fc.fail_cancel = False
        rep_fc.calls.clear()
        await m_fc.disable_pool("p")
        assert rep_fc.calls == ["abort:True", "sleep"]
        assert m_fc._snapshot_sync_dirty is False and lb_fc._snapshot.get("u").state is S.PAUSED

    asyncio.run(_run())
