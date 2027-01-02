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
"""CPU unit tests for ExternalDecisionRouterAdapter over real loopback HTTP JSON."""

from __future__ import annotations

import ast
import asyncio
import concurrent.futures
import gc
import http.client
import importlib.util
import inspect
import json
import logging
import signal
import socket
import ssl
import subprocess
import sys
import textwrap
import threading
import time
import traceback
import types
import urllib.parse
import weakref
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
URL_DEC = "http://127.0.0.1:8080/decide"
URL_SYNC = "http://127.0.0.1:8080/sync"


class _LRUCache(OrderedDict):
    def __init__(self, maxsize: int = 10000):
        super().__init__()
        self.maxsize = maxsize

    def __getitem__(self, key):
        v = super().__getitem__(key)
        self.move_to_end(key)
        return v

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
def mods():
    """Import real rollout modules in CI, or load real source files isolated in minimal venvs."""
    before = set(sys.modules)
    try:
        from verl.workers.rollout import external_router_adapter, llm_server, router, service_contracts

        yield SimpleNamespace(
            sc=service_contracts, router=router, adapter=external_router_adapter, llm_server=llm_server
        )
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
        ad = _load_mod(
            "verl.workers.rollout.external_router_adapter", "verl/workers/rollout/external_router_adapter.py", saved
        )
        ls = _load_mod("verl.workers.rollout.llm_server", "verl/workers/rollout/llm_server.py", saved)
        yield SimpleNamespace(sc=sc, router=r, adapter=ad, llm_server=ls)
    finally:
        for key, prev in saved.items():
            sys.modules.pop(key, None) if prev is None else sys.modules.__setitem__(key, prev)
        for key in set(sys.modules) - before:
            if key == "verl" or key.startswith("verl.") or key == "cachetools":
                sys.modules.pop(key, None)


def _ext(ad, url=URL_DEC, sync=None, **kw):
    if sync is True:
        kw["sync_endpoints_url"] = URL_SYNC
    elif isinstance(sync, str):
        kw["sync_endpoints_url"] = sync
    return ad.ExternalDecisionRouterAdapter(decision_url=url, **kw)


def _req(sc, rid, **kw):
    return sc.RoutingRequest(rid, **kw)


def _snap(sc, ver: int, *ids_roles):
    if not ids_roles:
        return sc.PoolSnapshot(snapshot_version=ver)
    eps = tuple(
        sc.EndpointDescriptor(sid, role, "pd", i, sc.EndpointState.READY, pv)
        for i, (sid, role, pv) in enumerate(ids_roles)
    )
    return sc.PoolSnapshot(ver, eps)


def _snap_u(sc, ver=1, sid="u"):
    return _snap(sc, ver, (sid, sc.ServerRole.UNIFIED, 1))


def _ok_tx(sent: list[int]):
    async def _tx(url, payload, t, h):
        sent.append(payload["snapshot_version"])
        return {}

    return _tx


def _ignore_exc(fn):
    try:
        fn()
    except Exception:
        pass


async def _flush_and_close(ext):
    fl = await ext.flush_pool_snapshot()
    await ext.aclose()
    return fl


async def _sel_rel(ext, req, *, detach=False, close=False):
    d = await ext.select_decision(req)
    ext.release_lease(d.lease.lease_id)
    if detach:
        await ext.detach_loop()
    if close:
        await ext.aclose()


def _read_http_req(conn: socket.socket) -> tuple[bytes, bytes]:
    conn.settimeout(2.0)
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(1024)
        if not chunk:
            break
        data += chunk
    hdr, _, rest = data.partition(b"\r\n\r\n")
    cl = 0
    for line in hdr.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            cl = int(line.split(b":", 1)[1].strip())
    while len(rest) < cl:
        chunk = conn.recv(1024)
        if not chunk:
            break
        rest += chunk
    return hdr, rest[:cl]


def _make_raw_server(handler):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(4)
    sock.settimeout(2.0)
    thread = threading.Thread(target=handler, args=(sock,), daemon=True)
    thread.start()
    return sock, thread, f"http://127.0.0.1:{sock.getsockname()[1]}/decide"


def _make_aiohttp_stub(post_factory=None, *, include_abc=False, on_close=None):
    sessions, connectors = [], []

    class _AbstractResolver:
        async def resolve(self, host, port=0, family=socket.AF_UNSPEC):
            raise NotImplementedError

        async def close(self):
            return None

    class _TCPConnector:
        def __init__(self, resolver=None, use_dns_cache=True):
            self.resolver, self.use_dns_cache = resolver, use_dns_cache
            connectors.append(self)

    class _Resp:
        status = 200

        def __init__(self, body: bytes):
            self.content, self._body, self._off = self, body, 0

        async def read(self, n):
            if self._off >= len(self._body):
                return b""
            chunk = self._body[self._off : self._off + n]
            self._off += len(chunk)
            return chunk

    class _Ctx:
        def __init__(self, session, url, kw):
            self._session, self._url, self._kw = session, url, kw

        async def __aenter__(self):
            if post_factory:
                return await post_factory(self._session, self._url, self._kw, _Resp)
            return _Resp(b'{"target_id":"u"}' if self._url.endswith("/decide") else b"{}")

        async def __aexit__(self, *a):
            return False

    class _DummyCookieJar:
        pass

    class _Session:
        def __init__(self, connector=None, cookie_jar=None):
            self.connector, self.cookie_jar, self.closed, self.post_calls = connector, cookie_jar, False, []
            sessions.append(self)

        def post(self, url, **kw):
            self.post_calls.append({"url": url, **kw})
            return _Ctx(self, url, kw)

        async def close(self):
            if on_close:
                await on_close(self)
            self.closed = True

    ns = SimpleNamespace(
        ClientTimeout=lambda total=None: SimpleNamespace(total=total),
        ClientSession=_Session,
        DummyCookieJar=_DummyCookieJar,
    )
    if include_abc:
        ns.abc = SimpleNamespace(AbstractResolver=_AbstractResolver)
        ns.TCPConnector = _TCPConnector
    return ns, sessions, connectors


class _AsyncioLogCapture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


class _FakeActorHandle:
    _ray_actor_id = "actor-xyz"


def _run_manual_loop(coro_fn, *, finalizer=None):
    lp = asyncio.new_event_loop()
    asyncio.set_event_loop(lp)
    try:
        res = lp.run_until_complete(coro_fn(lp))
        pending = list(asyncio.all_tasks(lp))
        for t in pending:
            t.cancel()
        lp.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        if finalizer is not None:
            lp.run_until_complete(finalizer(lp))
        lp.run_until_complete(lp.shutdown_asyncgens())
        lp.run_until_complete(lp.shutdown_default_executor())
        return res
    finally:
        asyncio.set_event_loop(None)
        lp.close()


class _MockRouterServer:
    def __init__(self):
        self.lock, self.decide_payloads, self.sync_payloads = threading.Lock(), [], []
        self.mode, self.delay_s, self.custom_response = "ok", 0.0, None
        owner = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                return

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8") if n else "{}")
                with owner.lock:
                    mode, delay = owner.mode, owner.delay_s
                    custom = dict(owner.custom_response) if owner.custom_response is not None else None
                    dest = (
                        owner.decide_payloads
                        if self.path == "/decide"
                        else owner.sync_payloads
                        if self.path == "/sync"
                        else []
                    )
                    dest.append(payload)
                hdrs = []
                if self.path == "/sync":
                    status, body = 200, b'{"ok": true}'
                elif self.path == "/redirect":
                    status, body, hdrs = 302, b"", [("Location", f"{owner.base_url}/decide")]
                elif self.path == "/decide":
                    if delay > 0:
                        time.sleep(delay)
                    if mode == "http_500":
                        status, body = 500, b'{"error": "boom"}'
                    elif mode == "bad_json":
                        status, body = 200, b"{not-valid-json"
                    elif mode == "custom" and custom is not None:
                        status, body = 200, json.dumps(custom).encode("utf-8")
                    else:
                        status = 200
                        body = b'{"target_id":"p1","decode_id":"d1","routing_metadata":{"reason":"prefix_hit"}}'
                else:
                    status, body = 404, b"{}"
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    for hk, hv in hdrs:
                        self.send_header(hk, hv)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    if body:
                        self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self):
        return f"http://{self.server.server_address[0]}:{self.server.server_address[1]}"

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture
def mock_srv():
    srv = _MockRouterServer().start()
    try:
        yield srv
    finally:
        srv.stop()


def _make_pd_mgr(mods, ext):
    sc, ls = mods.sc, mods.llm_server
    mgr = ls.LLMServerManager.__new__(ls.LLMServerManager)
    mgr._pools, mgr._pool_lock, mgr.global_load_balancer = {}, asyncio.Lock(), ext

    class _Rep:
        replica_rank = 0
        _prefill_server_addresses = ["p0", "p1"]
        _prefill_servers = [SimpleNamespace(id="handle-p0"), SimpleNamespace(id="handle-p1")]
        _decode_server_addresses = ["d0", "d1"]
        _decode_servers = [SimpleNamespace(id="handle-d0"), SimpleNamespace(id="handle-d1")]

        def get_request_server_endpoints(self):
            return list(zip(self._prefill_server_addresses, self._prefill_servers, strict=True))

        def get_endpoint_descriptors(self, pool_name="default"):
            roles = [
                ("p0", sc.ServerRole.PREFILL),
                ("p1", sc.ServerRole.PREFILL),
                ("d0", sc.ServerRole.DECODE),
                ("d1", sc.ServerRole.DECODE),
            ]
            return [
                sc.EndpointDescriptor(s, r, pool_name, i % 2, sc.EndpointState.READY, 3)
                for i, (s, r) in enumerate(roles)
            ]

    mgr._register_pool("pd", [_Rep()], SimpleNamespace())
    return mgr


def test_exports_validation_redirects_and_wire_allowlist(mods, mock_srv, monkeypatch, tmp_path):
    sc, ad = mods.sc, mods.adapter
    cls = ad.ExternalDecisionRouterAdapter
    assert "ServerRole" not in ad.__all__ and not hasattr(ad, "ServerRole")
    bad_urls = (
        "file:///etc/passwd",
        "ftp://example.com/decide",
        "data:text/plain,hi",
        "http:///no-host",
        "http://127.0.0.1:8080/d\r\nX: y",
        "http://127.0.0.1:8080/a b",
        "http://127.0.0.1:99999/d",
        "   ",
        "",
    )
    for bad in bad_urls:
        with pytest.raises(ValueError):
            _ext(ad, bad)
    for bad in ("file:///etc/passwd", "ftp://example.com/sync", "   ", ""):
        with pytest.raises(ValueError):
            _ext(ad, sync=bad)
    for bad in (float("nan"), float("inf"), float("-inf"), True, False, 0, -1):
        with pytest.raises(ValueError):
            _ext(ad, timeout_ms=bad)
        with pytest.raises(ValueError):
            _ext(ad, sync_timeout_ms=bad)
    for bad in (float("nan"), float("inf"), True, -0.1):
        with pytest.raises(ValueError):
            _ext(ad, circuit_breaker_cooldown_s=bad)
    for bad in (True, False, 0, -2, 1.5):
        with pytest.raises(ValueError):
            _ext(ad, circuit_breaker_threshold=bad)

    # 302 redirect rejected; HTTP 503 closes both response and connection.
    with pytest.raises(RuntimeError, match="HTTP 302"):
        ad._urllib_post_json(f"{mock_srv.base_url}/redirect", {"r": 1}, 1.0, {"Authorization": "Bearer secret"})
    assert mock_srv.decide_payloads == []
    ev: list[str] = []

    class _FR:
        status, chunked, length = 503, False, 0

        def close(self):
            ev.append("resp_closed")

    class _FC:
        def __init__(self, *a, **kw):
            pass

        def request(self, *a, **kw):
            return None

        def getresponse(self):
            return _FR()

        def close(self):
            ev.append("conn_closed")

    with monkeypatch.context() as mp:
        mp.setattr(ad, "_BoundedHTTPConnection", _FC)
        with pytest.raises(RuntimeError, match="HTTP 503"):
            ad._urllib_post_json("http://127.0.0.1:9/decide", {}, 1.0, {})
    assert ev == ["resp_closed", "conn_closed"]

    # Mocked aiohttp disables redirects, enforces _MAX_RESPONSE_BYTES, recreates cross-loop session.
    body_ref = [b'{"target_id": "p0", "decode_id": "d0"}']

    async def _post(sess, url, kw, Resp):
        return Resp(body_ref[0])

    stub, sessions, _ = _make_aiohttp_stub(_post)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "aiohttp", stub)
        ext = _ext(ad, timeout_ms=250)
        assert asyncio.run(ext._post_json(URL_DEC, {"a": 1}, 0.25)) == {"target_id": "p0", "decode_id": "d0"}
        assert len(sessions) == 1 and sessions[0].post_calls[0]["allow_redirects"] is False

        async def _l2():
            await ext._post_json(URL_DEC, {"a": 2}, 0.25)
            assert len(sessions) == 2
            mp.setattr(ad, "_MAX_RESPONSE_BYTES", 16)
            with pytest.raises(RuntimeError, match="exceeded 16 bytes"):
                await ext._post_json(URL_DEC, {"a": 3}, 0.25)
            await ext.aclose()
            assert sessions[1].closed is True

        asyncio.run(_l2())

    # Wire allowlist + manager handle resolution + split release.
    ext_w = _ext(ad, f"{mock_srv.base_url}/decide", f"{mock_srv.base_url}/sync", timeout_ms=1000)
    mgr = _make_pd_mgr(mods, ext_w)

    async def _rw():
        try:
            extra = {
                "prompt_ids": [1, 2],
                "token_ids": [3],
                "tensors": object(),
                "images": [b"img"],
                "handle": _FakeActorHandle(),
            }
            req = _req(
                sc,
                "req-99",
                session_id="sess-1",
                prompt_len=512,
                prompt_prefix_hashes=("aa", "bb"),
                require_pd_pair=True,
                required_policy_version=3,
                extra=extra,
            )
            dec, ph, dh = await mgr.acquire_decision(req)
            assert (dec.target_id, dec.decode_id, ph.id, dh.id, ext_w.remote_decisions) == (
                "p1",
                "d1",
                "handle-p1",
                "handle-d1",
                1,
            )
            assert dec.routing_metadata == {"reason": "prefix_hit"}
            await mgr.release_lease(dec.lease.lease_id, leg="prefill")
            assert (ext_w.get_inflight_count("p1"), ext_w.get_inflight_count("d1")) == (0, 1)
            await mgr.release_lease(dec.lease.lease_id, leg="decode")
            assert ext_w.get_total_inflight() == 0
        finally:
            await ext_w.aclose()

    asyncio.run(_rw())
    sent = mock_srv.decide_payloads[0]
    assert set(sent) == {
        "request_id",
        "session_id",
        "prompt_len",
        "prompt_prefix_hashes",
        "require_pd_pair",
        "required_policy_version",
        "snapshot_version",
        "candidates",
    }
    for forbidden in ("prompt_ids", "token_ids", "tensors", "images", "handle"):
        assert forbidden not in json.dumps(sent)

    # YAML plugin loading + non-blocking concurrent calls + snapshot sync coalescing + stale ignore.
    yp = tmp_path / "ext.yaml"
    cfg_data = {
        "router_class": "verl.workers.rollout.external_router_adapter.ExternalDecisionRouterAdapter",
        "decision_url": f"{mock_srv.base_url}/decide",
        "sync_endpoints_url": f"{mock_srv.base_url}/sync",
        "timeout_ms": 500,
        "fallback_policy": "local",
    }
    yp.write_text(yaml.dump(cfg_data))
    lb = mods.router.create_embedded_load_balancer(
        {"p0": object()}, router_config=mods.router.load_router_config(str(yp))
    )
    assert isinstance(lb, cls) and lb.get_status()["external_router"]["decision_url"] == f"{mock_srv.base_url}/decide"
    asyncio.run(lb.aclose())

    mock_srv.mode, mock_srv.delay_s = "ok", 0.15
    ext_nb = _ext(ad, f"{mock_srv.base_url}/decide", f"{mock_srv.base_url}/sync", timeout_ms=1000)
    mgr_nb = _make_pd_mgr(mods, ext_nb)

    async def _rnb():
        ticks, stop = 0, asyncio.Event()

        async def _hb():
            nonlocal ticks
            while not stop.is_set():
                ticks += 1
                await asyncio.sleep(0.015)

        hb = asyncio.create_task(_hb())
        try:
            res = await asyncio.gather(
                mgr_nb.acquire_decision(_req(sc, "c1", require_pd_pair=True)),
                mgr_nb.acquire_decision(_req(sc, "c2", require_pd_pair=True)),
            )
            assert len(res) == 2 and ticks >= 4
            await ext_nb.flush_pool_snapshot()
            before_syncs = len(mock_srv.sync_payloads)
            before_sent = ext_nb.snapshot_syncs_sent
            for v in (10, 11, 12, 11):
                ext_nb.sync_pool_snapshot(_snap(sc, v, ("p0", sc.ServerRole.PREFILL, 1)))
            assert await ext_nb.flush_pool_snapshot() is True and await ext_nb.flush_pool_snapshot() is False
            assert ext_nb.snapshot_syncs_sent - before_sent == 1
            assert [p["snapshot_version"] for p in mock_srv.sync_payloads[before_syncs:]] == [12]
        finally:
            stop.set()
            await hb
            await ext_nb.aclose()

    asyncio.run(_rnb())

    # aclose() avoids Python 3.10-incompatible Task.cancelling() and asyncio.shield().
    attrs = {
        n.attr
        for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(cls.aclose))))
        if isinstance(n, ast.Attribute)
    }
    assert "cancelling" not in attrs and "shield" not in attrs


@pytest.mark.parametrize(
    "mode,delay_s,custom",
    [
        ("custom", 0.3, {"target_id": "p0", "decode_id": "d0"}),
        ("http_500", 0.0, None),
        ("bad_json", 0.0, None),
        ("custom", 0.0, {"target_id": "unknown", "decode_id": "d0"}),
        ("custom", 0.0, {"target_id": "p_paused", "decode_id": "d0"}),
        ("custom", 0.0, {"target_id": "d0", "decode_id": "d1"}),
        ("custom", 0.0, {"target_id": "p0", "decode_id": "p1"}),
        ("custom", 0.0, {"target_id": "p_old_ver", "decode_id": "d0"}),
    ],
)
@pytest.mark.parametrize("fallback_policy", ["local", "fail"])
def test_resilience_matrix_fallback_and_fail_policies(mods, mock_srv, mode, delay_s, custom, fallback_policy):
    sc, ad = mods.sc, mods.adapter
    mock_srv.mode, mock_srv.delay_s, mock_srv.custom_response = mode, delay_s, custom
    ext = _ext(
        ad, f"{mock_srv.base_url}/decide", timeout_ms=60, fallback_policy=fallback_policy, circuit_breaker_threshold=10
    )
    R, S = sc.ServerRole, sc.EndpointState
    eps = (
        sc.EndpointDescriptor("p0", R.PREFILL, "pd", 0, S.READY, 2),
        sc.EndpointDescriptor("p_paused", R.PREFILL, "pd", 1, S.PAUSED, 2),
        sc.EndpointDescriptor("p_old_ver", R.PREFILL, "pd", 2, S.READY, 1),
        sc.EndpointDescriptor("d0", R.DECODE, "pd", 0, S.READY, 2),
        sc.EndpointDescriptor("d1", R.DECODE, "pd", 1, S.READY, 2),
    )
    ext.sync_pool_snapshot(sc.PoolSnapshot(1, eps))

    async def _run():
        t0 = time.monotonic()
        try:
            if fallback_policy == "local":
                dec = await ext.select_decision(_req(sc, "r-err", require_pd_pair=True, required_policy_version=2))
                assert (
                    dec.target_id == "p0"
                    and dec.decode_id in ("d0", "d1")
                    and (ext.remote_errors, ext.fallback_decisions) == (1, 1)
                )
            else:
                with pytest.raises(RuntimeError, match="External router decision failed"):
                    await ext.select_decision(_req(sc, "r-err", require_pd_pair=True, required_policy_version=2))
                assert (ext.remote_errors, ext.fallback_decisions) == (1, 0)
            if delay_s > 0:
                assert time.monotonic() - t0 < 0.25
        finally:
            await ext.aclose()

    asyncio.run(_run())


def test_circuit_breaker_timeout_cancellation_and_decision_semantics(mods, mock_srv, monkeypatch):
    sc, ad = mods.sc, mods.adapter
    R = sc.ServerRole
    snap = _snap(sc, 1, ("p0", R.PREFILL, 1), ("p1", R.PREFILL, 1), ("d0", R.DECODE, 1), ("d1", R.DECODE, 1))
    req = _req(sc, "cb", require_pd_pair=True, required_policy_version=1)

    async def _boom_tx(*a):
        raise RuntimeError("boom")

    ext_e = _ext(ad, timeout_ms=100, fallback_policy="local", transport=_boom_tx)
    with pytest.raises(RuntimeError, match="No available servers"):
        asyncio.run(ext_e.select_decision(_req(sc, "r-empty")))
    assert (ext_e.remote_errors, ext_e.fallback_decisions) == (1, 0)

    # Decision timeout raises TimeoutError even if transport suppresses CancelledError and returns a dict;
    # preserve_completed_on_cancel=True still preserves completed results (for flush/detach paths).
    async def _suppress_cancel(*a):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return {"target_id": "p0", "decode_id": "d0"}
        return {"target_id": "p0", "decode_id": "d0"}

    async def _run_timeout_suppression():
        with pytest.raises(TimeoutError):
            await ad._await_with_timeout(_suppress_cancel(), 0.02, preserve_completed_on_cancel=False)
        res = await ad._await_with_timeout(_suppress_cancel(), 0.02, preserve_completed_on_cancel=True)
        assert res == {"target_id": "p0", "decode_id": "d0"}
        ext_sc = _ext(ad, timeout_ms=20, fallback_policy="fail", transport=_suppress_cancel)
        ext_sc.sync_pool_snapshot(snap)
        with pytest.raises(RuntimeError, match="External router decision failed"):
            await ext_sc.select_decision(req)
        assert (ext_sc.remote_decisions, ext_sc.remote_errors) == (0, 1)
        await ext_sc.aclose()

    asyncio.run(_run_timeout_suppression())

    # Open/half-open circuit breaker + single probe + stale completion fence + pre-try exception unwind.
    mock_srv.mode = "http_500"
    ext = _ext(
        ad,
        f"{mock_srv.base_url}/decide",
        timeout_ms=500,
        fallback_policy="local",
        circuit_breaker_threshold=2,
        circuit_breaker_cooldown_s=0.15,
    )
    ext.sync_pool_snapshot(snap)

    async def _run_cb():
        try:
            await ext.select_decision(req)
            await ext.select_decision(req)
            assert ext.get_status()["external_router"]["circuit_open"] is True and len(mock_srv.decide_payloads) == 2
            await ext.select_decision(req)
            assert ext.circuit_open_skips == 1 and len(mock_srv.decide_payloads) == 2
            await asyncio.sleep(0.2)
            mock_srv.mode = "ok"
            dec = await ext.select_decision(req)
            assert (dec.target_id, dec.decode_id) == ("p1", "d1") and ext.get_status()["external_router"][
                "circuit_open"
            ] is False
        finally:
            await ext.aclose()

    asyncio.run(_run_cb())

    async def _run_fences():
        now = [100.0]
        with monkeypatch.context() as mp:
            mp.setattr(ad, "time", SimpleNamespace(monotonic=lambda: now[0]))
            entered, release, calls = asyncio.Event(), asyncio.Event(), [0]

            async def _gated(url, payload, t, h):
                calls[0] += 1
                rid = payload["request_id"]
                if rid == "stale-slow":
                    await release.wait()
                elif rid == "fail-fast":
                    raise RuntimeError("boom")
                elif rid == "probe-1":
                    entered.set()
                    await release.wait()
                return {"target_id": "p1", "decode_id": "d1"}

            cb = _ext(
                ad,
                timeout_ms=1000,
                fallback_policy="local",
                circuit_breaker_threshold=1,
                circuit_breaker_cooldown_s=0.05,
                transport=_gated,
            )
            cb.sync_pool_snapshot(snap)
            stale = asyncio.create_task(
                cb.select_decision(_req(sc, "stale-slow", require_pd_pair=True, required_policy_version=1))
            )
            await asyncio.sleep(0)
            await cb.select_decision(_req(sc, "fail-fast", require_pd_pair=True, required_policy_version=1))
            release.set()
            await stale
            assert cb.get_status()["external_router"]["circuit_open"] is True
            now[0] += 0.08
            release.clear()
            before = calls[0]
            p1 = asyncio.create_task(
                cb.select_decision(_req(sc, "probe-1", require_pd_pair=True, required_policy_version=1))
            )
            await entered.wait()
            await cb.select_decision(_req(sc, "probe-2", require_pd_pair=True, required_policy_version=1))
            assert cb.circuit_open_skips == 1 and calls[0] == before + 1
            release.set()
            assert ((await p1).target_id, cb.get_status()["external_router"]["circuit_open"]) == ("p1", False)
            await cb.aclose()

            c2 = [0]

            async def _flaky(url, payload, t, h):
                c2[0] += 1
                if c2[0] == 1:
                    raise RuntimeError("boom")
                return {"target_id": "p1", "decode_id": "d1"}

            cb2 = _ext(
                ad,
                timeout_ms=1000,
                fallback_policy="local",
                circuit_breaker_threshold=1,
                circuit_breaker_cooldown_s=0.05,
                transport=_flaky,
            )
            cb2.sync_pool_snapshot(snap)
            await cb2.select_decision(_req(sc, "open", require_pd_pair=True, required_policy_version=1))
            now[0] += 0.08
            orig_b = cb2._build_candidates

            def _wire_boom():
                raise RuntimeError("wire boom")

            cb2._build_candidates = _wire_boom
            with pytest.raises(RuntimeError, match="wire boom"):
                await cb2.select_decision(_req(sc, "bad-wire", require_pd_pair=True, required_policy_version=1))
            assert cb2._half_open_in_flight is False
            cb2._build_candidates = orig_b
            assert (
                await cb2.select_decision(_req(sc, "recover", require_pd_pair=True, required_policy_version=1))
            ).target_id == "p1"
            await cb2.aclose()

    asyncio.run(_run_fences())

    # Future/Task/coroutine transports succeed; outer cancel during cleanup or completion race propagates cleanly.
    snap_u = _snap_u(sc)
    for kind in ("future", "task", "coro"):

        async def _run_kind(_k=kind):
            lp = asyncio.get_running_loop()

            def _tx(url, payload, t, h):
                r = {"target_id": "u"} if url.endswith("/decide") else {}
                if _k == "future":
                    f = lp.create_future()
                    f.set_result(r)
                    return f

                async def _go():
                    return r

                return lp.create_task(_go()) if _k == "task" else _go()

            ext_k = _ext(ad, sync=True, transport=_tx)
            ext_k.sync_pool_snapshot(snap_u)
            assert await ext_k.flush_pool_snapshot() is True
            dk = await ext_k.select_decision(_req(sc, f"k-{_k}"))
            assert dk.target_id == "u" and ext_k.remote_decisions == 1 and ext_k.snapshot_syncs_sent == 1
            ext_k.release_lease(dk.lease.lease_id)
            await ext_k.aclose()

        asyncio.run(_run_kind())

    async def _run_cancel():
        in_cl, rel_cl = asyncio.Event(), asyncio.Event()

        async def _cl_tx(*a):
            try:
                await asyncio.sleep(10)
            finally:
                in_cl.set()
                await rel_cl.wait()

        ec = _ext(ad, timeout_ms=20, fallback_policy="local", transport=_cl_tx)
        ec.sync_pool_snapshot(snap_u)
        tk = asyncio.create_task(ec.select_decision(_req(sc, "cl")))
        await asyncio.wait_for(in_cl.wait(), timeout=1.0)
        tk.cancel()
        await asyncio.sleep(0)
        rel_cl.set()
        with pytest.raises(asyncio.CancelledError):
            await tk
        assert (ec.remote_errors, ec.fallback_decisions, ec.get_total_inflight()) == (0, 0, 0)
        await ec.aclose()

        async def _race_tx(*a):
            await asyncio.sleep(0)
            return {"target_id": "u"}

        er = _ext(ad, timeout_ms=500, fallback_policy="local", transport=_race_tx)
        er.sync_pool_snapshot(snap_u)
        tr = asyncio.create_task(er.select_decision(_req(sc, "race")))
        await asyncio.sleep(0)
        tr.cancel()
        with pytest.raises(asyncio.CancelledError):
            await tr
        assert (er.remote_errors, er.fallback_decisions, er.get_total_inflight()) == (0, 0, 0)
        await er.aclose()

    asyncio.run(_run_cancel())


def test_http_deadlines_truncation_ipv6_and_fragmented_chunking(mods, monkeypatch):
    sc, ad = mods.sc, mods.adapter
    snap_pd = _snap(sc, 1, ("p0", sc.ServerRole.PREFILL, 1), ("d0", sc.ServerRole.DECODE, 1))
    snap_u = _snap_u(sc)

    # Slow body trickle + size cap.
    payload = b'{"target_id": "p0", "decode_id": "d0"}'
    done_ev, elapsed_list = threading.Event(), []

    def _serve_trickle(sock):
        for _ in range(3):
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            t0 = time.monotonic()
            try:
                _, body_in = _read_http_req(conn)
                conn.sendall(f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\n\r\n".encode())
                if b'"big"' in body_in:
                    conn.sendall(payload)
                else:
                    for i in range(len(payload)):
                        conn.sendall(payload[i : i + 1])
                        time.sleep(0.015)
            except OSError:
                pass
            finally:
                elapsed_list.append(time.monotonic() - t0)
                done_ev.set()
                conn.close()

    s, th, url = _make_raw_server(_serve_trickle)
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            ad._urllib_post_json(url, {"r": "t1"}, 0.06, {})
        assert time.monotonic() - t0 < 0.20 and done_ev.wait(timeout=0.25) and elapsed_list[-1] < 0.25
        done_ev.clear()
        ext = _ext(ad, url, timeout_ms=60, fallback_policy="local")
        ext.sync_pool_snapshot(snap_pd)

        async def _rt():
            try:
                t1 = time.monotonic()
                d = await ext.select_decision(_req(sc, "t2", require_pd_pair=True))
                assert (d.target_id, d.decode_id, ext.remote_errors, ext.fallback_decisions) == ("p0", "d0", 1, 1)
                assert time.monotonic() - t1 < 0.20 and await asyncio.to_thread(done_ev.wait, 0.25)
            finally:
                await ext.aclose()

        asyncio.run(_rt())
        with monkeypatch.context() as mp:
            mp.setattr(ad, "_MAX_RESPONSE_BYTES", 16)
            with pytest.raises(RuntimeError, match="exceeded 16 bytes"):
                ad._urllib_post_json(url, {"r": "big"}, 1.0, {})
    finally:
        s.close()
        th.join(timeout=1.0)

    # Framing & trailer drips.
    drip_cases = (
        ("slow_status", b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"),
        (
            "slow_header",
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            b"X-Slow: 01234567890123456789\r\nContent-Length: 2\r\n\r\n{}",
        ),
        (
            "slow_chunk_size",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n26;ext=01234567890123456789\r\n"
            b'{"target_id": "p0", "decode_id": "d0"}\r\n0\r\n\r\n',
        ),
        (
            "slow_chunk_trailer",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n26\r\n"
            b'{"target_id": "p0", "decode_id": "d0"}\r\n0\r\nX-Trailer: 01234567890123456789\r\n\r\n',
        ),
    )
    for case, raw in drip_cases:
        ev = threading.Event()

        def _serve_drip(sock, _case=case, _raw=raw, _ev=ev):
            for _ in range(2):
                try:
                    conn, _ = sock.accept()
                except OSError:
                    return
                try:
                    _read_http_req(conn)
                    if _case == "slow_header":
                        split = len(b"HTTP/1.1 200 OK\r\n")
                    elif _case == "slow_chunk_size":
                        split = _raw.index(b"\r\n\r\n") + 4
                    elif _case == "slow_chunk_trailer":
                        split = _raw.index(b"0\r\n") + 3
                    else:
                        split = 0
                    if split:
                        conn.sendall(_raw[:split])
                    for i in range(split, len(_raw)):
                        conn.sendall(_raw[i : i + 1])
                        time.sleep(0.012)
                except OSError:
                    pass
                finally:
                    _ev.set()
                    conn.close()

        sd, td, ud = _make_raw_server(_serve_drip)
        try:
            with pytest.raises(TimeoutError):
                ad._urllib_post_json(ud, {"r": case}, 0.06, {})
            assert ev.wait(timeout=0.25)
            ev.clear()
            ed = _ext(ad, ud, timeout_ms=60, fallback_policy="local")
            ed.sync_pool_snapshot(snap_pd)
            t1 = time.monotonic()

            async def _rd(_e=ed, _c=case):
                try:
                    d = await _e.select_decision(_req(sc, f"a-{_c}", require_pd_pair=True))
                    assert (d.target_id, d.decode_id, _e.fallback_decisions) == ("p0", "d0", 1)
                finally:
                    await _e.aclose()

            asyncio.run(_rd())
            assert time.monotonic() - t1 < 0.25 and ev.wait(timeout=0.25)
        finally:
            sd.close()
            td.join(timeout=1.0)

    # Truncated Content-Length body & unfinished chunked trailer both raise IncompleteRead.
    for raw in (
        b'HTTP/1.1 200 OK\r\nContent-Length: 90\r\nConnection: close\r\n\r\n{"target_id":"u"}',
        b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n11\r\n{"target_id":"u"}\r\n0\r\nX-T: abc',
    ):

        def _serve_inc(sock, _raw=raw):
            for _ in range(2):
                try:
                    conn, _ = sock.accept()
                except OSError:
                    return
                try:
                    _read_http_req(conn)
                    conn.sendall(_raw)
                    try:
                        conn.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                finally:
                    conn.close()

        si, ti, ui = _make_raw_server(_serve_inc)
        try:
            with pytest.raises(http.client.IncompleteRead):
                ad._urllib_post_json(ui, {"r": 1}, 1.0, {})
            ei = _ext(ad, ui, timeout_ms=1000, fallback_policy="fail")
            ei.sync_pool_snapshot(snap_u)

            async def _ri(_e=ei):
                try:
                    with pytest.raises(RuntimeError, match="External router decision failed"):
                        await _e.select_decision(_req(sc, "inc"))
                    assert (_e.remote_decisions, _e.remote_errors) == (0, 1)
                finally:
                    await _e.aclose()

            asyncio.run(_ri())
        finally:
            si.close()
            ti.join(timeout=1.0)

    # Portless IPv6 literals resolve with default ports 80/443 and unbracketed host.
    guard, dl = ad._DeadlineSocketGuard(), time.monotonic() + 1.0
    assert ad._resolve_host_with_deadline("::1", 80, dl, guard)[0][4][:2] == ("::1", 80)
    assert ad._resolve_host_with_deadline("2001:db8::ab", 443, dl, guard)[0][4][:2] == ("2001:db8::ab", 443)
    cap_conn: list[tuple[str, int | None]] = []

    class _CapH:
        def __init__(self, host, port, *a, **kw):
            cap_conn.append((host, port))

        def request(self, *a, **kw):
            raise RuntimeError("stop")

        def close(self):
            return None

    with monkeypatch.context() as mp:
        mp.setattr(ad, "_BoundedHTTPConnection", _CapH)
        mp.setattr(ad, "_BoundedHTTPSConnection", _CapH)
        for u in ("http://[::1]/decide", "https://[2001:db8::ab]/s"):
            with pytest.raises(RuntimeError, match="stop"):
                ad._urllib_post_json(u, {}, 1.0, {})
    assert cap_conn == [("::1", 80), ("2001:db8::ab", 443)]

    # 1 MiB valid JSON split into 8,192 x 128-byte chunks reuses the exact same bytearray buffer.
    big = b'{"target_id":"u"}' + (b" " * (1024 * 1024 - 17))
    chunks = [f"{len(big[i : i + 128]):x}\r\n".encode() + big[i : i + 128] + b"\r\n" for i in range(0, len(big), 128)]
    wire = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + b"".join(chunks) + b"0\r\n\r\n"

    def _serve_big(sock):
        try:
            conn, _ = sock.accept()
        except OSError:
            return
        try:
            _read_http_req(conn)
            conn.sendall(wire)
        finally:
            conn.close()

    sb, tb, ub = _make_raw_server(_serve_big)
    seen_bufs: list[tuple[type, int]] = []
    orig_rbl = ad._read_bounded_line

    def _spy(*a):
        seen_bufs.append((type(a[7]), id(a[7])))
        return orig_rbl(*a)

    with monkeypatch.context() as mp:
        mp.setattr(ad, "_read_bounded_line", _spy)
        try:
            t0 = time.monotonic()
            assert (
                ad._urllib_post_json(ub, {"r": "big"}, 0.5, {}) == {"target_id": "u"} and time.monotonic() - t0 < 0.35
            )
            assert (
                len(seen_bufs) == 8194
                and all(t is bytearray for t, _ in seen_bufs)
                and len({i for _, i in seen_bufs}) == 1
            )
        finally:
            sb.close()
            tb.join(timeout=1.0)

    # Stdlib select_decision propagates caller CancelledError during completion race with zero lease/counter leak.
    rel_h, ent_ref = threading.Event(), {"val": None}

    class _HeldH(BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            if n:
                self.rfile.read(n)
            if ent_ref["val"] is not None:
                ent_ref["val"][0].call_soon_threadsafe(ent_ref["val"][1].set)
            rel_h.wait(timeout=2.0)
            self.send_response(200)
            self.send_header("Content-Length", "17")
            self.end_headers()
            self.wfile.write(b'{"target_id":"u"}')

    hsrv = ThreadingHTTPServer(("127.0.0.1", 0), _HeldH)
    hthr = threading.Thread(target=hsrv.serve_forever, daemon=True)
    hthr.start()
    try:
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "aiohttp", None)

            async def _r_race():
                lp, ent = asyncio.get_running_loop(), asyncio.Event()
                ent_ref["val"] = (lp, ent)
                er = _ext(
                    ad, f"http://127.0.0.1:{hsrv.server_address[1]}/decide", timeout_ms=2000, fallback_policy="local"
                )
                er._local_router.sync_pool_snapshot(snap_u)
                er._latest_snapshot = snap_u
                dt = asyncio.create_task(er.select_decision(_req(sc, "race-stdlib")))
                await asyncio.wait_for(ent.wait(), timeout=2.0)
                inner = [
                    t
                    for t in asyncio.all_tasks(lp)
                    if t is not asyncio.current_task(lp) and t is not dt and "_run_awaitable" in repr(t.get_coro())
                ]
                assert len(inner) == 1
                inner[0].add_done_callback(lambda _t: dt.cancel())
                rel_h.set()
                with pytest.raises(asyncio.CancelledError):
                    await dt
                assert (er.remote_decisions, er.remote_errors, er.fallback_decisions, er.get_total_inflight()) == (
                    0,
                    0,
                    0,
                    0,
                )
                await er.aclose()

            asyncio.run(_r_race())
    finally:
        rel_h.set()
        hsrv.shutdown()
        hsrv.server_close()
        hthr.join(timeout=2.0)


def test_dns_pool_deadlines_singleflight_bounds_and_fork_reset(mods, monkeypatch):
    sc, ad = mods.sc, mods.adapter
    orig_ga = socket.getaddrinfo
    snap_u = _snap_u(sc, 1, "u0")

    # Single idle DNS worker must not starve a concurrent fast host lookup queued after a slow host.
    async def _run_single_worker_no_starve():
        enqueued: list[str] = []
        orig_enqueue = ad._get_or_enqueue_dns_lookup

        def _spy_enqueue(key, host, *a, **k):
            enqueued.append(host)
            return orig_enqueue(key, host, *a, **k)

        def _stagger_host(h, p, *a, **k):
            if h == "slow-host.local":
                time.sleep(0.08)
            return orig_ga("127.0.0.1", p, *a, **k)

        with monkeypatch.context() as mp:
            mp.setattr(ad, "_get_or_enqueue_dns_lookup", _spy_enqueue)
            mp.setattr(socket, "getaddrinfo", _stagger_host)
            await ad._resolve_host_with_deadline_async("warm.local", 8080, time.monotonic() + 1.0, socket.AF_UNSPEC)
            assert len(ad._dns_worker_threads) == 1
            idle_deadline = time.monotonic() + 0.2
            while ad._dns_idle_workers < 1 and time.monotonic() < idle_deadline:
                await asyncio.sleep(0.001)
            assert ad._dns_idle_workers == 1
            slow_task = asyncio.create_task(
                ad._resolve_host_with_deadline_async("slow-host.local", 8080, time.monotonic() + 0.5, socket.AF_UNSPEC)
            )
            fast_t0 = time.monotonic()
            fast_task = asyncio.create_task(
                ad._resolve_host_with_deadline_async("fast-host.local", 8080, time.monotonic() + 0.04, socket.AF_UNSPEC)
            )
            fast_res = await fast_task
            assert fast_res
            assert time.monotonic() - fast_t0 < 0.04
            await slow_task
            assert enqueued == ["warm.local", "slow-host.local", "fast-host.local"]

    asyncio.run(_run_single_worker_no_starve())

    # Stdlib slow DNS bounded even when aiohttp is absent.
    rel = threading.Event()
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "aiohttp", None)

        def _slow_stdlib(h, p, *a, **k):
            rel.wait(0.35)
            return orig_ga("127.0.0.1", p, *a, **k)

        mp.setattr(socket, "getaddrinfo", _slow_stdlib)
        try:
            t0 = time.monotonic()
            with pytest.raises(TimeoutError, match="DNS"):
                ad._urllib_post_json("http://slow.local:8080/decide", {"r": 1}, 0.06, {})
            assert time.monotonic() - t0 < 0.20
            ed = _ext(ad, "http://slow.local:8080/decide", timeout_ms=60, fallback_policy="local")
            ed.sync_pool_snapshot(snap_u)

            async def _rd():
                try:
                    assert (await ed.select_decision(_req(sc, "dns-fb"))).target_id == "u0"
                finally:
                    await ed.aclose()

            t1 = time.monotonic()
            asyncio.run(_rd())
            assert time.monotonic() - t1 < 0.22
        finally:
            rel.set()

    async def _run_all():
        # Concurrent & staggered singleflight + numeric IPv6 + default executor isolation.
        for stagger_s, dec_ms, sync_ms in ((0.0, 60, 600), (0.07, 100, 100)):
            dns_calls, dns_ent, lp = [], asyncio.Event(), asyncio.get_running_loop()

            async def _post(sess, url, kw, Resp):
                p = urllib.parse.urlsplit(url)
                await asyncio.wait_for(
                    sess.connector.resolver.resolve(p.hostname, p.port or 80, socket.AF_UNSPEC),
                    timeout=kw["timeout"].total,
                )
                return Resp(b'{"target_id":"u0"}' if p.path == "/decide" else b"{}")

            def _sf_dns(h, p, *a, _dc=dns_calls, _lp=lp, _ev=dns_ent, **k):
                _dc.append(h)
                _lp.call_soon_threadsafe(_ev.set)
                time.sleep(0.14)
                return orig_ga("127.0.0.1", p, *a, **k)

            stub, _, conns = _make_aiohttp_stub(_post, include_abc=True)
            with monkeypatch.context() as mp:
                mp.setitem(sys.modules, "aiohttp", stub)
                mp.setattr(socket, "getaddrinfo", _sf_dns)
                ext = _ext(
                    ad,
                    "http://shared.local:8080/decide",
                    "http://shared.local:8080/sync",
                    timeout_ms=dec_ms,
                    sync_timeout_ms=sync_ms,
                    fallback_policy="local",
                )
                ext._local_router.sync_pool_snapshot(snap_u)
                if stagger_s == 0.0:
                    ext._latest_snapshot = snap_u
                t0 = time.monotonic()
                dt = asyncio.create_task(ext.select_decision(_req(sc, "sf-d")))
                await dns_ent.wait()
                if stagger_s:
                    await asyncio.sleep(stagger_s)
                    ext._latest_snapshot = snap_u
                st = asyncio.create_task(ext.flush_pool_snapshot())
                assert (await dt).target_id == "u0" and time.monotonic() - t0 < 0.135
                assert await st is True and len(dns_calls) == 1 and conns[0].use_dns_cache is False
                assert isinstance(conns[0].resolver, stub.abc.AbstractResolver)
                num = await conns[0].resolver.resolve("::1", 443, socket.AF_UNSPEC)
                assert num[0]["host"] == "::1" and num[0]["flags"] == socket.AI_NUMERICHOST

                if stagger_s == 0.0:
                    prev_ex = lp._default_executor
                    one_w = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                    ent_d, rel_d = asyncio.Event(), threading.Event()
                    lp.set_default_executor(one_w)

                    def _held_dns(h, p, *a, _lp=lp, _ed=ent_d, _rd=rel_d, **k):
                        _lp.call_soon_threadsafe(_ed.set)
                        _rd.wait(0.35)
                        return orig_ga("127.0.0.1", p, *a, **k)

                    mp.setattr(socket, "getaddrinfo", _held_dns)
                    try:
                        tok = ad._AIOHTTP_REQUEST_DEADLINE.set(time.monotonic() + 0.6)
                        rt = asyncio.create_task(conns[0].resolver.resolve("held.local", 8080, socket.AF_UNSPEC))
                        ad._AIOHTTP_REQUEST_DEADLINE.reset(tok)
                        await ent_d.wait()
                        tn = time.monotonic()
                        await lp.run_in_executor(None, lambda: None)
                        assert time.monotonic() - tn < 0.05
                        rel_d.set()
                        await rt
                    finally:
                        rel_d.set()
                        lp._default_executor = prev_ex
                        one_w.shutdown(wait=True)

                    dns_gate = threading.Event()

                    def _gated_dns(h, p, *a, _gate=dns_gate, **k):
                        _gate.wait(timeout=0.35)
                        return orig_ga("127.0.0.1", p, *a, **k)

                    mp.setattr(socket, "getaddrinfo", _gated_dns)
                    tok = ad._AIOHTTP_REQUEST_DEADLINE.set(time.monotonic() + 0.05)
                    t_dl = time.monotonic()
                    try:
                        with pytest.raises(TimeoutError, match="DNS"):
                            await conns[0].resolver.resolve("slow-router.local", 8080, socket.AF_UNSPEC)
                    finally:
                        ad._AIOHTTP_REQUEST_DEADLINE.reset(tok)
                        dns_gate.set()
                    assert time.monotonic() - t_dl < 0.20
                await ext.aclose()

        # 96 mixed callers (25% cancelled + closed-loop waiter) keep active <= 16 & threads <= 16.
        act, peak_a, peak_t = 0, 0, 0
        lk, rel_all, stop_s = threading.Lock(), threading.Event(), threading.Event()

        def _samp():
            nonlocal peak_t
            while not stop_s.is_set():
                c = sum(1 for t in threading.enumerate() if t.name.startswith("verl-router-dns") and t.is_alive())
                with lk:
                    peak_t = max(peak_t, c)
                time.sleep(0.0005)

        sthr = threading.Thread(target=_samp, daemon=True)
        sthr.start()

        def _cnt(h, p, *a, **k):
            nonlocal act, peak_a, peak_t
            lc = sum(1 for t in threading.enumerate() if t.name.startswith("verl-router-dns") and t.is_alive())
            with lk:
                act += 1
                peak_a = max(peak_a, act)
                peak_t = max(peak_t, lc)
            try:
                rel_all.wait(0.12)
                return orig_ga("127.0.0.1", p, *a, **k)
            finally:
                with lk:
                    act -= 1

        with monkeypatch.context() as mp:
            mp.setattr(socket, "getaddrinfo", _cnt)
            try:
                ats = [
                    asyncio.create_task(
                        ad._resolve_host_with_deadline_async(
                            f"a-{i}.local", 8080, time.monotonic() + 0.05, socket.AF_UNSPEC
                        )
                    )
                    for i in range(48)
                ]

                def _sync_worker(idx):
                    _ignore_exc(
                        lambda: ad._resolve_host_with_deadline(
                            f"s-{idx}.local", 8080, time.monotonic() + 0.05, ad._DeadlineSocketGuard()
                        )
                    )

                sts = [threading.Thread(target=_sync_worker, args=(i,), daemon=True) for i in range(48)]
                for t in sts:
                    t.start()
                dl = asyncio.new_event_loop()
                dw = ad._AsyncLookupWaiter(dl, dl.create_future())
                dlk = ad._get_or_enqueue_dns_lookup(
                    (object(), "dead.local", 8080, socket.AF_UNSPEC),
                    "dead.local",
                    8080,
                    socket.AF_UNSPEC,
                    async_waiter=dw,
                )
                dl.close()
                await asyncio.sleep(0.01)
                for i, t in enumerate(ats):
                    if i % 4 == 0:
                        t.cancel()
                await asyncio.gather(*ats, return_exceptions=True)
                for t in sts:
                    t.join(timeout=0.5)
                rel_all.set()
                end = time.monotonic() + 0.8
                while (ad._dns_active_lookups > 0 or ad._DNS_INFLIGHT) and time.monotonic() < end:
                    await asyncio.sleep(0.01)
                stop_s.set()
                sthr.join(timeout=0.5)
                ad._detach_dns_waiter(dlk, async_waiter=dw)
                assert peak_a <= 16 and peak_t <= 16 and ad._dns_active_lookups == 0 and ad._DNS_INFLIGHT == {}
            finally:
                stop_s.set()
                rel_all.set()

        # gaierror tiny budgets emit zero "never retrieved" errors; idle worker does not starve fast host.
        lp, lerrs = asyncio.get_running_loop(), []
        prev_h = lp.get_exception_handler()
        lp.set_exception_handler(lambda _l, c: lerrs.append(c))

        def _nx(*a, **k):
            raise socket.gaierror(socket.EAI_NONAME, "nx")

        with monkeypatch.context() as mp:
            mp.setattr(socket, "getaddrinfo", _nx)
            try:
                for ms in (0.05, 0.1, 0.2):
                    for i in range(30):
                        with pytest.raises((TimeoutError, socket.gaierror)):
                            await ad._resolve_host_with_deadline_async(
                                f"b-{ms}-{i}.local", 8080, time.monotonic() + ms / 1000.0, socket.AF_UNSPEC
                            )
                await asyncio.sleep(0.02)
                gc.collect()
                assert not any("never retrieved" in str(c.get("message", "")) for c in lerrs) and ad._DNS_INFLIGHT == {}
            finally:
                lp.set_exception_handler(prev_h)

        # 16 saturated workers unlink 40 timed-out queued jobs immediately; waiterless started lookup evicted on retry.
        rel_s, ec, elk, all_sat = threading.Event(), [0], threading.Lock(), threading.Event()

        def _sat(h, p, *a, **k):
            with elk:
                ec[0] += 1
                if ec[0] >= 16:
                    all_sat.set()
            rel_s.wait(1.0)
            return orig_ga("127.0.0.1", p, *a, **k)

        with monkeypatch.context() as mp:
            mp.setattr(socket, "getaddrinfo", _sat)
            try:
                sats = [
                    asyncio.create_task(
                        ad._resolve_host_with_deadline_async(
                            f"sat-{i}.local", 8080, time.monotonic() + 1.0, socket.AF_UNSPEC
                        )
                    )
                    for i in range(16)
                ]
                assert await asyncio.to_thread(all_sat.wait, 1.0)
                for i in range(40):
                    with pytest.raises(TimeoutError):
                        await ad._resolve_host_with_deadline_async(
                            f"qd-{i}.local", 8080, time.monotonic() + 0.005, socket.AF_UNSPEC
                        )
                assert len(ad._DNS_JOB_QUEUE) == 0 and len(ad._DNS_INFLIGHT) == 16
                rel_s.set()
                await asyncio.gather(*sats)
                assert ad._DNS_JOB_QUEUE == {} and ad._DNS_INFLIGHT == {} and ad._dns_active_lookups == 0
            finally:
                rel_s.set()

        calls_ev, rel_ev = [0], threading.Event()

        def _ev(h, p, *a, **k):
            calls_ev[0] += 1
            if calls_ev[0] == 1:
                rel_ev.wait(0.5)
            return orig_ga("127.0.0.1", p, *a, **k)

        with monkeypatch.context() as mp:
            mp.setattr(socket, "getaddrinfo", _ev)
            own = object()
            try:
                with pytest.raises(TimeoutError):
                    await ad._resolve_host_with_deadline_async(
                        "ev.local", 8080, time.monotonic() + 0.025, socket.AF_UNSPEC, owner_key=own
                    )
                assert ad._DNS_INFLIGHT == {}
                for _ in range(3):
                    assert await ad._resolve_host_with_deadline_async(
                        "ev.local", 8080, time.monotonic() + 0.05, socket.AF_UNSPEC, owner_key=own
                    )
                assert calls_ev[0] == 4
            finally:
                rel_ev.set()
                end = time.monotonic() + 0.5
                while ad._dns_active_lookups > 0 and time.monotonic() < end:
                    await asyncio.sleep(0.01)

    asyncio.run(_run_all())

    # Idle DNS worker retains no weakref to adapter, caller token, or loop.
    class _Tok:
        pass

    def _sleep_nx(*a, **k):
        time.sleep(0.02)
        raise socket.gaierror(socket.EAI_NONAME, "nx")

    with monkeypatch.context() as mp:
        mp.setattr(socket, "getaddrinfo", _sleep_nx)
        lp, tok, ext = asyncio.new_event_loop(), _Tok(), _ext(ad)
        lr, tr, er = weakref.ref(lp), weakref.ref(tok), weakref.ref(ext)

        async def _do(target_ext, target_tok):
            with pytest.raises((TimeoutError, socket.gaierror)):
                await ad._resolve_host_with_deadline_async(
                    "ret.local", 8080, time.monotonic() + 0.5, socket.AF_UNSPEC, owner_key=(target_ext, target_tok)
                )
            await target_ext.aclose()

        lp.run_until_complete(_do(ext, tok))
        lp.close()
        del ext, tok, lp
        gc.collect()
        end = time.monotonic() + 0.3
        while (er() is not None or tr() is not None or lr() is not None) and time.monotonic() < end:
            time.sleep(0.01)
            gc.collect()
        assert er() is None and tr() is None and lr() is None

    # Fork reset clears stale inherited state and allows fresh lookups.
    saved = (
        ad._DNS_LOCK,
        ad._DNS_COND,
        ad._DNS_JOB_QUEUE,
        ad._DNS_INFLIGHT,
        ad._dns_worker_threads,
        ad._dns_idle_workers,
        ad._dns_active_lookups,
    )
    try:
        sl = ad._SharedDnsLookup((object(), "st.local", 80, 0), "st.local", 80, 0)
        ad._DNS_JOB_QUEUE, ad._DNS_INFLIGHT = {sl: None}, {sl.key: sl}
        ad._dns_worker_threads, ad._dns_idle_workers, ad._dns_active_lookups = (
            [threading.Thread(target=lambda: None)],
            1,
            2,
        )
        ad._reset_dns_pool_after_fork()
        assert ad._DNS_JOB_QUEUE == {} and ad._DNS_INFLIGHT == {} and ad._dns_worker_threads == []
        assert ad._dns_idle_workers == 0 and ad._dns_active_lookups == 0
        assert ad._DNS_LOCK is not saved[0] and ad._DNS_COND is not saved[1]
        with monkeypatch.context() as mp:
            mp.setattr(socket, "getaddrinfo", lambda h, p, *a, **k: orig_ga("127.0.0.1", p, *a, **k))
            assert asyncio.run(
                ad._resolve_host_with_deadline_async("fk.local", 8080, time.monotonic() + 0.5, socket.AF_UNSPEC)
            )
        assert len(ad._dns_worker_threads) == 1 and ad._DNS_INFLIGHT == {}
    finally:
        (
            ad._DNS_LOCK,
            ad._DNS_COND,
            ad._DNS_JOB_QUEUE,
            ad._DNS_INFLIGHT,
            ad._dns_worker_threads,
            ad._dns_idle_workers,
            ad._dns_active_lookups,
        ) = saved


def test_snapshot_sync_single_sender_cancellation_and_aclose(mods, monkeypatch):
    sc, ad = mods.sc, mods.adapter

    def _s(v):
        return _snap(sc, v)

    # Foreign-loop sync task skipped by aclose(); closed adapter skips remote calls & keeps session None.
    ef = _ext(ad, sync=True)
    ft = SimpleNamespace(get_loop=lambda: object())
    ef._sync_task, ef._sync_task_loop = ft, ft.get_loop()
    asyncio.run(ef.aclose())
    assert ef._sync_task is ft

    async def _closed_paths():
        calls = [0]

        async def _count_tx(*a):
            calls[0] += 1
            return {"target_id": "u0"}

        el = _ext(ad, fallback_policy="local", transport=_count_tx)
        el.sync_pool_snapshot(_snap_u(sc, 1, "u0"))
        await el.aclose()
        assert (await el.select_decision(_req(sc, "ac-l"))).target_id == "u0" and calls[0] == 0
        assert el.fallback_decisions == 1 and el._aiohttp_session is None
        ef2 = _ext(ad, fallback_policy="fail", transport=_count_tx)
        await ef2.aclose()
        with pytest.raises(RuntimeError, match="closed"):
            await ef2.select_decision(_req(sc, "ac-f"))
        assert calls[0] == 0

    asyncio.run(_closed_paths())

    # Newer version attempted after failure without infinite retry.
    async def _retry_newer():
        att, v1s, rel = [], asyncio.Event(), asyncio.Event()

        async def _tx(url, payload, t, h):
            v = payload["snapshot_version"]
            att.append(v)
            if v == 1:
                v1s.set()
                await rel.wait()
                raise RuntimeError("v1")
            if v == 2:
                raise RuntimeError("v2")
            return {}

        e = _ext(ad, sync=True, transport=_tx)
        e.sync_pool_snapshot(_s(1))
        await v1s.wait()
        e.sync_pool_snapshot(_s(2))
        rel.set()
        assert await e.flush_pool_snapshot() is False
        await asyncio.sleep(0.02)
        assert att == [1, 2] and (e.snapshot_sync_errors, e.snapshot_syncs_sent, e._last_synced_version) == (2, 0, -1)
        assert await e.flush_pool_snapshot() is False
        e.sync_pool_snapshot(_s(3))
        assert await e.flush_pool_snapshot() is True and att == [1, 2, 3] and e._last_synced_version == 3
        await e.aclose()

    asyncio.run(_retry_newer())

    # Done-task watchdog reaper + strict single-sender serialization + call_soon drain on aclose (active & idle).
    async def _lifecycle():
        lp = asyncio.get_running_loop()
        e = _ext(ad, sync=True, transport=_ok_tx([]))
        done_t = lp.create_task(asyncio.sleep(0))
        await done_t
        e._latest_snapshot, e._last_attempted_sync_version, e._last_synced_version, e.snapshot_syncs_sent = (
            _s(1),
            1,
            1,
            1,
        )
        e._sync_task, e._sync_task_loop = done_t, lp

        def _alarm(*a):
            raise TimeoutError("watchdog")

        prev = signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, 0.25)
        try:
            assert await e.flush_pool_snapshot() is False and e._sync_task is None
            e.sync_pool_snapshot(_s(2))
            assert await e.flush_pool_snapshot() is True and e._last_synced_version == 2
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, prev)
            await e.aclose()

        tr, v1s, rel = [], asyncio.Event(), asyncio.Event()

        async def _ord(url, p, t, h):
            v = p["snapshot_version"]
            tr.append(("start", v))
            if v == 1:
                v1s.set()
                await rel.wait()
            tr.append(("finish", v))
            return {}

        es = _ext(ad, sync=True, transport=_ord)
        es._latest_snapshot = _s(1)
        f1 = asyncio.create_task(es.flush_pool_snapshot())
        await v1s.wait()
        f2 = asyncio.create_task(es.flush_pool_snapshot())
        es.sync_pool_snapshot(_s(2))
        f3 = asyncio.create_task(es.flush_pool_snapshot())
        ct = asyncio.create_task(es.aclose())
        await asyncio.sleep(0.01)
        assert not ct.done() and tr == [("start", 1)]
        rel.set()
        assert (await asyncio.gather(f1, f2, f3, ct))[0] is True
        assert tr == [("start", 1), ("finish", 1), ("start", 2), ("finish", 2)]

        for yield_before in (False, True):
            sent: list[int] = []
            box: list = []

            async def _qv2(url, p, t, h, _s=sent, _b=box):
                v = p["snapshot_version"]
                _s.append(v)
                if v == 1:
                    asyncio.get_running_loop().call_soon(_b[0].sync_pool_snapshot, _snap(sc, 2))
                return {}

            eq = _ext(ad, sync=True, transport=_qv2)
            box.append(eq)
            eq.sync_pool_snapshot(_s(1))
            if yield_before:
                await asyncio.sleep(0)
            await eq.aclose()
            assert sent == [1, 2] and eq._closed is True and eq._last_synced_version == 2
            eq.sync_pool_snapshot(_s(3))
            assert await eq.flush_pool_snapshot() is False and sent == [1, 2]

        # Waiter cancel preserves upload; sender cancel restores retryability; always-cancelled tried once.
        st, rl, att, co = asyncio.Event(), asyncio.Event(), [0], [False]

        async def _gt(url, p, t, h):
            att[0] += 1
            st.set()
            try:
                await rl.wait()
            except asyncio.CancelledError:
                co[0] = True
                raise
            return {}

        eg = _ext(ad, sync=True, transport=_gt)
        eg.sync_pool_snapshot(_s(1))
        await st.wait()
        wt = asyncio.create_task(eg.flush_pool_snapshot())
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(eg.flush_pool_snapshot(), timeout=0.01)
        assert co[0] is False
        rl.set()
        assert await wt is True and att[0] == 1
        st.clear()
        rl.clear()
        eg.sync_pool_snapshot(_s(2))
        await st.wait()
        sd = eg._sync_task
        sd.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sd
        assert co[0] is True and eg._last_attempted_sync_version == 1
        rl.set()
        assert await eg.flush_pool_snapshot() is True and eg._last_synced_version == 2
        await eg.aclose()

        a_cnt = [0]
        gf = lp.create_future()
        gf.cancel()

        async def _ac(*a):
            a_cnt[0] += 1
            await gf
            return {}

        eac = _ext(ad, sync=True, transport=_ac)
        eac.sync_pool_snapshot(_s(1))
        await asyncio.wait_for(eac.aclose(), timeout=0.5)
        assert a_cnt[0] == 1 and eac._closed is True

        # Cancelling aclose() after v2 resets _closing and delivers v2.
        sent_c: list[int] = []
        ecc = _ext(ad, sync=True, transport=_ok_tx(sent_c))
        ecc.sync_pool_snapshot(_s(1))
        cl = asyncio.create_task(ecc.aclose())
        await asyncio.sleep(0)
        ecc.sync_pool_snapshot(_s(2))
        cl.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cl
        for _ in range(20):
            await asyncio.sleep(0)
        assert sent_c == [1, 2] and ecc._closing is False and ecc._closed is False
        await ecc.aclose()

        # Pre-start cancels (single, batch, double independent), stale callback fence, and call_soon dedupe.
        for vers, expected in (((1,), []), ((1, 2), [2])):
            sp: list[int] = []
            ep = _ext(ad, sync=True, transport=_ok_tx(sp))
            for v in vers:
                ep.sync_pool_snapshot(_s(v))
            ep._sync_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await ep._sync_task
            for _ in range(20):
                await asyncio.sleep(0)
            assert sp == expected
            await ep.aclose()

        sd_sp: list[int] = []
        e2c = _ext(ad, sync=True, transport=_ok_tx(sd_sp))
        for v in (1, 2):
            e2c.sync_pool_snapshot(_s(v))
            e2c._sync_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await e2c._sync_task
            for _ in range(10):
                await asyncio.sleep(0)
        assert sd_sp == []
        await e2c.aclose()

        tr_cb, s1 = [], asyncio.Event()

        async def _cb(url, p, t, h):
            v = p["snapshot_version"]
            tr_cb.append(v)
            if v == 1:
                s1.set()
                ecb.sync_pool_snapshot(_s(2))
            raise asyncio.CancelledError

        ecb = _ext(ad, sync=True, transport=_cb)
        ecb.sync_pool_snapshot(_s(1))
        await s1.wait()
        await ecb.flush_pool_snapshot()
        await asyncio.sleep(0.015)
        assert tr_cb == [1, 2]
        await ecb.aclose()

        for _ in range(10):
            tc, box = [], []

            async def _cs(url, p, t, h, _tc=tc, _b=box):
                v = p["snapshot_version"]
                _tc.append(v)
                if v == 1:
                    asyncio.get_running_loop().call_soon(_b[0].sync_pool_snapshot, _snap(sc, 2))
                raise asyncio.CancelledError

            ex = _ext(ad, sync=True, transport=_cs)
            box.append(ex)
            ex.sync_pool_snapshot(_s(1))
            await ex.flush_pool_snapshot()
            await asyncio.sleep(0)
            assert tc == [1, 2]
            await ex.aclose()

        # Secondary closed loop error counted once; finished publisher + call_soon/call_later barriers + coalescing.
        dead = asyncio.new_event_loop()
        dead.close()
        at_sec = [0]

        async def _sec(*a):
            at_sec[0] += 1
            dead.call_soon(lambda: None)
            return {}

        esec = _ext(ad, sync=True, transport=_sec)
        esec.sync_pool_snapshot(_s(1))
        await asyncio.sleep(0.04)
        assert (at_sec[0], esec.snapshot_sync_errors) == (1, 1)
        await esec.aclose()

        for with_flush in (False, True):
            sg, v2e, v3d = [], asyncio.Event(), asyncio.Event()

            async def _cb_tx(url, p, t, h, _sg=sg, _e=v2e, _d=v3d):
                v = p["snapshot_version"]
                _sg.append(v)
                if v == 2:
                    _e.set()
                elif v == 3:
                    _d.set()
                return {}

            cb_ext = _ext(ad, sync=True, transport=_cb_tx)

            async def _p1(_e=cb_ext, _f=with_flush):
                _e.sync_pool_snapshot(_s(1))
                if _f:
                    assert await _e.flush_pool_snapshot() is True

            await asyncio.create_task(_p1())
            lp.call_soon(cb_ext.sync_pool_snapshot, _s(2))
            await asyncio.wait_for(v2e.wait(), timeout=1.0)
            lp.call_later(0.001, cb_ext.sync_pool_snapshot, _s(3))
            await asyncio.wait_for(v3d.wait(), timeout=1.0)
            await cb_ext.flush_pool_snapshot()
            assert sg == [1, 2, 3] and cb_ext._last_synced_version == 3
            await cb_ext.aclose()

        sc_l: list[int] = []
        eco = _ext(ad, sync=True, transport=_ok_tx(sc_l))
        eco.sync_pool_snapshot(_s(1))
        await eco.flush_pool_snapshot()
        lp.call_soon(eco.sync_pool_snapshot, _s(2))
        lp.call_soon(eco.sync_pool_snapshot, _s(3))
        await asyncio.sleep(0)
        await eco.flush_pool_snapshot()
        assert sc_l[0] == 1 and sc_l[-1] == 3 and eco._last_synced_version == 3
        await eco.aclose()

        # Cancelled child publish+aclose in finally and short-lived publisher cancel+v3.
        s_ch: list[int] = []
        ech = _ext(ad, sync=True, transport=_ok_tx(s_ch))

        async def _child():
            try:
                ech.sync_pool_snapshot(_s(1))
                assert await ech.flush_pool_snapshot() is True
                await asyncio.Event().wait()
            finally:
                ech.sync_pool_snapshot(_s(2))
                await ech.aclose()

        ct = asyncio.create_task(_child())
        await asyncio.sleep(0.01)
        ct.cancel()
        await asyncio.gather(ct, return_exceptions=True)
        assert s_ch == [1, 2] and ech._last_synced_version == 2

        sb3, v1e, v2e3, v1r = [], asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def _tx3(url, p, t, h):
            v = p["snapshot_version"]
            sb3.append(v)
            if v == 1:
                v1e.set()
                await v1r.wait()
            elif v == 2:
                v2e3.set()
            return {}

        e3 = _ext(ad, sync=True, transport=_tx3)

        async def _pub():
            e3.sync_pool_snapshot(_s(1))

        await asyncio.create_task(_pub())
        await asyncio.wait_for(v1e.wait(), timeout=1.0)
        e3.sync_pool_snapshot(_s(2))
        e3._sync_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await e3._sync_task
        await asyncio.wait_for(v2e3.wait(), timeout=1.0)
        e3.sync_pool_snapshot(_s(3))
        v1r.set()
        assert await e3.flush_pool_snapshot() is True and sb3 == [1, 2, 3]
        await e3.aclose()

    asyncio.run(_lifecycle())

    # Eager task factory: reentrant serialization, immediate cancel delivers v2, and 100 detach_loop calls leak 0 loops.
    if hasattr(asyncio, "eager_task_factory"):

        async def _eager():
            lp = asyncio.get_running_loop()
            prev = lp.get_task_factory()
            lp.set_task_factory(asyncio.eager_task_factory)
            try:
                tr, gate = [], asyncio.Event()

                async def _re(url, p, t, h):
                    v = p["snapshot_version"]
                    tr.append(("start", v))
                    if v == 1:
                        ee.sync_pool_snapshot(_s(2))
                        await gate.wait()
                    tr.append(("finish", v))
                    return {}

                ee = _ext(ad, sync=True, transport=_re)
                ee.sync_pool_snapshot(_s(1))
                gate.set()
                assert await ee.flush_pool_snapshot() is True
                assert tr == [("start", 1), ("finish", 1), ("start", 2), ("finish", 2)]
                await ee.aclose()

                se: list[int] = []

                async def _ec(url, p, t, h):
                    v = p["snapshot_version"]
                    se.append(v)
                    if v == 1:
                        ec2.sync_pool_snapshot(_s(2))
                        f = lp.create_future()
                        f.cancel()
                        await f
                    return {}

                ec2 = _ext(ad, sync=True, transport=_ec)
                ec2.sync_pool_snapshot(_s(1))
                for _ in range(20):
                    await asyncio.sleep(0)
                assert se == [1, 2]
                await ec2.aclose()
            finally:
                lp.set_task_factory(prev)

        asyncio.run(_eager())

        el = _ext(ad, fallback_policy="fail")
        refs = []

        def _mk():
            lp = asyncio.new_event_loop()
            lp.set_task_factory(asyncio.eager_task_factory)
            refs.append(weakref.ref(lp))
            return lp

        for _ in range(100):
            with asyncio.Runner(loop_factory=_mk) as rn:
                rn.run(el.detach_loop())
        gc.collect()
        assert sum(1 for r in refs if r() is not None) == 0 and len(el._active_detaches) == 0

        # Idle detach -> decision -> second detach under eager task factory closes the live session.
        stub_eager, eager_sessions, _ = _make_aiohttp_stub()
        snap_eager = _snap_u(sc)

        def _make_single_eager_loop():
            lp = asyncio.new_event_loop()
            lp.set_task_factory(asyncio.eager_task_factory)
            return lp

        async def _run_eager_session_reuse():
            ext_r = _ext(ad, timeout_ms=500, fallback_policy="fail")
            ext_r._local_router.sync_pool_snapshot(snap_eager)
            ext_r._latest_snapshot = snap_eager
            await ext_r.detach_loop()
            dec = await ext_r.select_decision(_req(sc, "eager-dec"))
            assert dec.target_id == "u"
            ext_r.release_lease(dec.lease.lease_id)
            assert len(eager_sessions) == 1 and eager_sessions[0].closed is False
            await ext_r.detach_loop()
            assert eager_sessions[0].closed is True

        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "aiohttp", stub_eager)
            with asyncio.Runner(loop_factory=_make_single_eager_loop) as rn:
                rn.run(_run_eager_session_reuse())

    # Ordinary RuntimeError during cancel cleanup inside asyncio.run() shutdown is observed once without unhandled log.
    cap, le, tr_h = _AsyncioLogCapture(), [], []
    logging.getLogger("asyncio").addHandler(cap)
    try:

        async def _cl_boom(url, p, t, h):
            tr_h.append(p["snapshot_version"])
            try:
                await asyncio.sleep(10)
            finally:
                raise RuntimeError("shutdown cleanup boom")

        eh = _ext(ad, sync=True, transport=_cl_boom)

        async def _r_sh():
            asyncio.get_running_loop().set_exception_handler(lambda _l, c: le.append(str(c)))
            eh.sync_pool_snapshot(_s(1))
            await asyncio.sleep(0)
            await asyncio.sleep(0)

        asyncio.run(_r_sh())
        assert tr_h == [1] and eh.snapshot_sync_errors == 1
        assert not any("unhandled exception" in m or "never retrieved" in m for m in cap.messages + le)
    finally:
        logging.getLogger("asyncio").removeHandler(cap)

    # run_forever + gather + direct aclose cancel (with/without waiter) propagate CancelledError without TypeError.
    for mode in ("run_forever", "gather"):
        lp = asyncio.new_event_loop()
        asyncio.set_event_loop(lp)
        sent_b, errs_b, eb_box = [], [], []

        def _on_exc(_l, c, _errs=errs_b):
            _errs.append(c.get("exception") or RuntimeError(c["message"]))

        lp.set_exception_handler(_on_exc)
        try:

            async def _btx(url, p, t, h, _sb=sent_b, _box=eb_box):
                v = p["snapshot_version"]
                _sb.append(v)
                if v == 1:
                    _box[0].sync_pool_snapshot(_s(2))
                    raise asyncio.CancelledError
                return {}

            eb = _ext(ad, sync=True, transport=_btx)
            eb_box.append(eb)
            wt = lp.create_task(asyncio.Event().wait())
            if mode == "run_forever":
                lp.call_soon(eb.sync_pool_snapshot, _s(1))
                lp.call_later(0.015, lp.stop)
                lp.run_forever()
            else:

                async def _lc(_e=eb):
                    _e.sync_pool_snapshot(_s(1))

                lp.run_until_complete(asyncio.gather(_lc(), asyncio.sleep(0.015)))
            assert (
                sent_b == [1, 2] and eb._last_synced_version == 2 and not any(isinstance(e, TypeError) for e in errs_b)
            )
            wt.cancel()
            lp.run_until_complete(asyncio.gather(wt, eb.aclose(), return_exceptions=True))
        finally:
            asyncio.set_event_loop(None)
            lp.close()

    for with_w in (False, True):

        async def _dc(_w=with_w):
            sent_d: list[int] = []
            ed = _ext(ad, sync=True, transport=_ok_tx(sent_d))
            wt = asyncio.create_task(asyncio.Event().wait()) if _w else None
            try:
                ed.sync_pool_snapshot(_s(1))
                assert await ed.flush_pool_snapshot() is True
                lp, cur = asyncio.get_running_loop(), asyncio.current_task()
                lp.call_soon(ed.sync_pool_snapshot, _s(2))
                lp.call_soon(cur.cancel)
                with pytest.raises(asyncio.CancelledError):
                    await ed.aclose()
                assert ed._closed is False
                await asyncio.sleep(0.01)
                assert sent_d == [1, 2]
                await ed.aclose()
            finally:
                if wt is not None:
                    wt.cancel()
                    await asyncio.gather(wt, return_exceptions=True)

        asyncio.run(_dc())


def test_cross_loop_teardown_detach_and_session_lifetime(mods, monkeypatch):
    sc, ad = mods.sc, mods.adapter
    snap_u = _snap_u(sc, 1, "u0")
    aio_log = logging.getLogger("asyncio")

    def _s(v):
        return _snap(sc, v)

    # Sequential asyncio.run() reuse (real stdlib 40ms loopback sync) + closed-loop reaper guard.
    rec_v, v1s, stop = [], threading.Event(), threading.Event()

    def _srv_sync(sock):
        while not stop.is_set():
            try:
                conn, _ = sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            try:
                _, b = _read_http_req(conn)
                v = int(json.loads(b)["snapshot_version"])
                rec_v.append(v)
                if v == 1:
                    v1s.set()
                time.sleep(0.04)
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
            finally:
                conn.close()

    ss, ts, us = _make_raw_server(_srv_sync)
    ss.settimeout(0.05)
    try:
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "aiohttp", None)
            er = _ext(ad, us, us.replace("/decide", "/sync"), timeout_ms=2500, sync_timeout_ms=2500)

            async def _r1():
                er.sync_pool_snapshot(_s(1))
                while not v1s.is_set():
                    await asyncio.sleep(0.002)
                er.sync_pool_snapshot(_s(2))

            asyncio.run(_r1())
            asyncio.run(_flush_and_close(er))
            assert (
                rec_v == [1, 2]
                and er._last_synced_version == 2
                and er.snapshot_syncs_sent == 1
                and er.snapshot_sync_errors == 0
            )
    finally:
        stop.set()
        ss.close()
        ts.join(timeout=1.0)

    dead = asyncio.new_event_loop()
    dead.close()
    er._sync_task, er._sync_task_loop, er._last_attempted_sync_version, er._last_synced_version = (
        SimpleNamespace(done=lambda: False),
        dead,
        4,
        3,
    )
    er._reap_done_sync_task()
    assert er._sync_task is None and er._last_attempted_sync_version == 3

    # Pre-resolved/pre-failed Future, independent Task raising in cleanup, immediate coro ok/err -> reconciled once.
    for case in ("future_ok", "future_err", "task_cleanup_err", "coro_ok", "coro_err"):
        sent: list[int] = []

        def _tx(url, p, t, h, _c=case, _s=sent):
            _s.append(p["snapshot_version"])
            lp = asyncio.get_running_loop()
            if _c == "future_ok":
                f = lp.create_future()
                f.set_result({})
                return f
            if _c == "future_err":
                f = lp.create_future()
                f.set_exception(RuntimeError("pf"))
                return f
            if _c == "coro_ok":

                async def _ok():
                    return {}

                return _ok()
            if _c == "coro_err":

                async def _boom():
                    raise RuntimeError("ce")

                return _boom()

            async def _cb():
                try:
                    await asyncio.sleep(10)
                finally:
                    raise RuntimeError("tcb")

            return lp.create_task(_cb())

        ec = _ext(ad, sync=True, transport=_tx)
        cap = _AsyncioLogCapture()
        aio_log.addHandler(cap)
        try:

            async def _l1(_c=case, _e=ec):
                _e.sync_pool_snapshot(_s(1))
                yields = 1 if _c in ("future_ok", "future_err") else (3 if _c == "task_cleanup_err" else 2)
                for _ in range(yields):
                    await asyncio.sleep(0)

            asyncio.run(_l1())
            fl = asyncio.run(_flush_and_close(ec))
            gc.collect()
            assert sent == [1] and fl is False
            if case.endswith("_ok"):
                assert ec._last_synced_version == 1 and ec.snapshot_syncs_sent == 1 and ec.snapshot_sync_errors == 0
            else:
                assert ec.snapshot_sync_errors == 1 and ec.snapshot_syncs_sent == 0
            if case != "task_cleanup_err":
                assert not any("never retrieved" in m or "unhandled exception" in m for m in cap.messages)
        finally:
            aio_log.removeHandler(cap)

    # Executor/finalizer/nested-finalizer variants & manual-loop teardown.
    for variant in ("executor", "finalizer", "nested_finalizer"):
        cap = _AsyncioLogCapture()
        aio_log.addHandler(cap)
        try:
            sv, blk, ent = [], asyncio.Event(), asyncio.Event()

            async def _vt(url, p, t, h, _sv=sv, _b=blk, _e=ent):
                v = p["snapshot_version"]
                _sv.append(v)
                if v == 1:
                    _e.set()
                if v < 3:
                    await _b.wait()
                return {}

            ev = _ext(ad, sync=True, transport=_vt)

            async def _vr1(_v=variant, _e=ev, _en=ent):
                _e.sync_pool_snapshot(_s(1))
                await asyncio.wait_for(_en.wait(), timeout=1.0)
                _e.sync_pool_snapshot(_s(2))
                if _v == "executor":
                    asyncio.get_running_loop().run_in_executor(None, time.sleep, 0.015)
                else:

                    async def _sf():
                        try:
                            await asyncio.Event().wait()
                        finally:
                            await (
                                asyncio.create_task(asyncio.sleep(0.01))
                                if _v == "nested_finalizer"
                                else asyncio.sleep(0.01)
                            )

                    asyncio.create_task(_sf())
                    await asyncio.sleep(0)

            asyncio.run(_vr1())
            gc.collect()
            assert ev._sync_task is None and not any("Task was destroyed" in m for m in cap.messages)

            async def _vr2(_e=ev):
                _e.sync_pool_snapshot(_s(3))
                assert await _e.flush_pool_snapshot() is True
                await _e.aclose()

            asyncio.run(_vr2())
            assert sv == [1, 3]
        finally:
            aio_log.removeHandler(cap)

    manual_matrix = (
        (25, False, False, False),
        (2500, False, False, False),
        (25, True, True, False),
        (2500, True, False, False),
        (25, False, True, True),
        (2500, False, True, True),
    )
    for bud, use_detach, use_cs, busy in manual_matrix:
        cap = _AsyncioLogCapture()
        aio_log.addHandler(cap)
        try:
            sm, lid, v1e = [], [1], [None]

            async def _mt(url, p, t, h, _sm=sm, _l=lid, _v1e=v1e, _b=busy):
                v = p["snapshot_version"]
                _sm.append((_l[0], v))
                if _l[0] == 1 and v == 1 and _b:
                    _v1e[0].set()
                    try:
                        await asyncio.sleep(10)
                    finally:
                        await asyncio.sleep(0.003)
                if _l[0] == 1 and v == 2:
                    await asyncio.sleep(0.06)
                return {}

            em = _ext(ad, sync=True, sync_timeout_ms=bud, transport=_mt)

            async def _m1(lp, _e=em, _d=use_detach, _cs=use_cs, _b=busy, _v1e=v1e):
                if _b:
                    _v1e[0] = asyncio.Event()
                    _e.sync_pool_snapshot(_s(1))
                    await asyncio.wait_for(_v1e[0].wait(), timeout=1.0)
                    return
                _e.sync_pool_snapshot(_s(1))
                if _d:
                    assert await _e.flush_pool_snapshot() is True
                    await _e.detach_loop()
                else:
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    _e.sync_pool_snapshot(_s(2))

                async def _bg():
                    try:
                        await asyncio.Event().wait()
                    finally:
                        if _d:
                            lp.call_soon(_e.sync_pool_snapshot, _s(2)) if _cs else _e.sync_pool_snapshot(_s(2))
                        await asyncio.sleep(0.035)

                asyncio.create_task(_bg())
                await asyncio.sleep(0)

            async def _fin(lp, _e=em):
                lp.call_soon(_e.sync_pool_snapshot, _s(2))
                await asyncio.create_task(asyncio.sleep(0.035))

            _run_manual_loop(_m1, finalizer=_fin if busy else None)
            lid[0] = 2
            assert asyncio.run(_flush_and_close(em)) is True and sm == [(1, 1), (2, 2)]
            assert not any("destroyed" in m for m in cap.messages)
        finally:
            aio_log.removeHandler(cap)

    # Explicit detach_loop modes + overlapping detach_loop(cancel_inflight=True).
    for mode in ("idle", "busy_cancel", "busy_join"):
        sd_m, lid, ent = [], [1], [None]

        async def _dtx(url, p, t, h, _s=sd_m, _l=lid, _m=mode, _e=ent):
            v = p["snapshot_version"]
            _s.append((_l[0], v))
            if _l[0] == 1 and v == 1 and _m != "idle":
                _e[0].set()
                await (asyncio.Event().wait() if _m == "busy_cancel" else asyncio.sleep(0.02))
            return {}

        ed_m = _ext(ad, sync=True, transport=_dtx)

        async def _dl1(_e=ed_m, _m=mode, _en=ent):
            _en[0] = asyncio.Event()
            _e.sync_pool_snapshot(_s(1))
            if _m == "idle":
                assert await _e.flush_pool_snapshot() is True
                await _e.detach_loop()
            else:
                await asyncio.wait_for(_en[0].wait(), timeout=1.0)
                await _e.detach_loop(cancel_inflight=(_m == "busy_cancel"))
            _e.sync_pool_snapshot(_s(2))
            await asyncio.sleep(0.01)

        asyncio.run(_dl1())
        assert not ed_m._closed and not any(loop_id == 1 and v == 2 for loop_id, v in sd_m)
        lid[0] = 2
        assert asyncio.run(_flush_and_close(ed_m)) is True and (2, 2) in sd_m

    for raise_cc in (False, True):
        cap, le, sg, ent, cseen = _AsyncioLogCapture(), [], [], [None], [None]
        aio_log.addHandler(cap)
        try:

            async def _overlap_tx(url, p, t, h, _sg=sg, _e=ent, _c=cseen, _r=raise_cc):
                _sg.append(p["snapshot_version"])
                _e[0].set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    _c[0].set()
                    if _r:
                        raise RuntimeError("cleanup boom") from None
                    return {}

            ov_ext = _ext(ad, sync=True, transport=_overlap_tx)

            async def _ov_l1(_e=ov_ext, _en=ent, _cs=cseen, _le=le):
                asyncio.get_running_loop().set_exception_handler(lambda _l, c: _le.append(str(c)))
                _en[0], _cs[0] = asyncio.Event(), asyncio.Event()
                _e.sync_pool_snapshot(_s(1))
                await asyncio.wait_for(_en[0].wait(), timeout=1.0)
                d1 = asyncio.create_task(_e.detach_loop(cancel_inflight=True))
                await asyncio.wait_for(_cs[0].wait(), timeout=1.0)
                await asyncio.gather(d1, asyncio.create_task(_e.detach_loop(cancel_inflight=True)))

            asyncio.run(_ov_l1())
            asyncio.run(_flush_and_close(ov_ext))
            gc.collect()
            assert sg == [1] and ov_ext.snapshot_sync_errors == (1 if raise_cc else 0)
            assert not any("never retrieved" in m or "unhandled exception" in m for m in cap.messages + le)
        finally:
            aio_log.removeHandler(cap)

    # aiohttp session lifetime checks.
    async def _run_sessions():
        ent, rel = asyncio.Event(), asyncio.Event()

        async def _p1(sess, url, kw, Resp):
            ent.set()
            await rel.wait()
            if sess.closed:
                raise RuntimeError("session closed under live sender")
            return Resp(b"{}")

        stub, sess1, _ = _make_aiohttp_stub(_p1)
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "aiohttp", stub)
            ext = _ext(ad, sync=True, timeout_ms=1000)
            ext.sync_pool_snapshot(_s(1))
            await ent.wait()
            cl = asyncio.create_task(ext.aclose())
            await asyncio.sleep(0)
            cl.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cl
            assert len(sess1) == 1 and not sess1[0].closed and ext._aiohttp_session is sess1[0]
            rel.set()
            await ext.flush_pool_snapshot()
            assert ext._aiohttp_session is sess1[0] and not sess1[0].closed
            await ext.aclose()
            assert sess1[0].closed is True

        for method in ("flush_pool_snapshot", "detach_loop"):
            ce, cr = asyncio.Event(), asyncio.Event()

            async def _on_cl(sess, _e=ce, _r=cr):
                _e.set()
                await _r.wait()

            stub_c, sc_s, _ = _make_aiohttp_stub(on_close=_on_cl)
            with monkeypatch.context() as mp:
                mp.setitem(sys.modules, "aiohttp", stub_c)
                ex = _ext(ad, sync=True, sync_timeout_ms=500)
                ex.sync_pool_snapshot(_s(1))
                await asyncio.sleep(0.01)
                op = asyncio.create_task(getattr(ex, method)())
                await asyncio.wait_for(ce.wait(), timeout=1.0)
                op.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await op
                cr.set()
                await asyncio.sleep(0.01)
                assert sc_s[0].closed is True
                if method == "flush_pool_snapshot":
                    ex.sync_pool_snapshot(_s(2))
                    await asyncio.sleep(0.01)
                    assert ex._last_synced_version == 2
                    await ex.aclose()

        for scen in ("sender_cancel", "detach_cancel", "flush_idle", "detach_idle", "dead_owner_cancel"):
            de, dr, se, sr, sn = asyncio.Event(), asyncio.Event(), asyncio.Event(), asyncio.Event(), [0]

            async def _pg(sess, url, kw, Resp, _sc=scen, _de=de, _dr=dr, _se=se, _sr=sr, _sn=sn):
                if url.endswith("/decide"):
                    _de.set()
                    await _dr.wait()
                    if sess.closed:
                        raise RuntimeError("Server disconnected")
                    return Resp(b'{"target_id":"u0"}')
                _sn[0] += 1
                _se.set()
                if _sc in ("sender_cancel", "detach_cancel", "dead_owner_cancel") and _sn[0] == 1:
                    await asyncio.Event().wait()
                elif _sc in ("flush_idle", "detach_idle") and _sn[0] == 1:
                    await _sr.wait()
                return Resp(b"{}")

            stub_g, sg_s, _ = _make_aiohttp_stub(_pg)
            with monkeypatch.context() as mp:
                mp.setitem(sys.modules, "aiohttp", stub_g)
                eg = _ext(ad, sync=True, timeout_ms=1000, sync_timeout_ms=1000, fallback_policy="fail")
                eg._local_router.sync_pool_snapshot(snap_u)
                eg._latest_snapshot = snap_u
                dt = asyncio.create_task(eg.select_decision(_req(sc, f"g-{scen}")))
                await asyncio.wait_for(de.wait(), timeout=1.0)

                async def _ps(_e=eg):
                    _e._ensure_sync_task()

                await asyncio.create_task(_ps())
                await asyncio.wait_for(se.wait(), timeout=1.0)
                if scen in ("sender_cancel", "dead_owner_cancel"):
                    eg._sync_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await eg._sync_task
                    assert not sg_s[0].closed
                elif scen == "detach_cancel":
                    await eg.detach_loop(cancel_inflight=True)
                    assert not sg_s[0].closed
                else:
                    ot = asyncio.create_task(eg.flush_pool_snapshot() if scen == "flush_idle" else eg.detach_loop())
                    await asyncio.sleep(0)
                    sr.set()
                    await ot
                    assert eg._last_synced_version == 1 and not sg_s[0].closed
                dr.set()
                assert (await dt).target_id == "u0"
                if scen == "sender_cancel":
                    await eg.aclose()
                assert sg_s[0].closed is True

    asyncio.run(_run_sessions())

    # Cross-loop session retirement + recovery flush retiring after v2 + idle holder detach_loop/aclose.
    sent_h, ev_h = [], {"e": None, "r": None}

    async def _ph(sess, url, kw, Resp):
        v = (kw.get("json") or {}).get("snapshot_version", 0)
        sent_h.append(v)
        if v == 1 and ev_h["e"] is not None:
            ev_h["e"].set()
            await ev_h["r"].wait()
        return Resp(b'{"target_id":"u0"}' if url.endswith("/decide") else b"{}")

    stub_h, sh_s, _ = _make_aiohttp_stub(_ph)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "aiohttp", stub_h)
        eh = _ext(ad, sync=True, timeout_ms=1000, sync_timeout_ms=1000, fallback_policy="fail")

        async def _hl1():
            ev_h["e"], ev_h["r"] = asyncio.Event(), asyncio.Event()
            eh.sync_pool_snapshot(_s(1))
            await asyncio.wait_for(ev_h["e"].wait(), timeout=1.0)
            ct = asyncio.create_task(eh.aclose())
            await asyncio.sleep(0)
            ct.cancel()
            with pytest.raises(asyncio.CancelledError):
                await ct
            ev_h["r"].set()
            await eh.flush_pool_snapshot()
            assert not sh_s[0].closed
            eh.sync_pool_snapshot(_s(2))
            await eh.flush_pool_snapshot()
            assert sh_s[0].closed is True

        asyncio.run(_hl1())
        ev_h["e"] = ev_h["r"] = None

        async def _hl2():
            eh.sync_pool_snapshot(_s(3))
            await eh.flush_pool_snapshot()
            await eh.aclose()

        asyncio.run(_hl2())
        assert sent_h == [1, 2, 3] and len(sh_s) == 2 and all(x.closed for x in sh_s)

        ei = _ext(ad, timeout_ms=500, fallback_policy="fail")
        ei._local_router.sync_pool_snapshot(snap_u)
        ei._latest_snapshot = snap_u
        asyncio.run(_sel_rel(ei, _req(sc, "h1")))
        asyncio.run(ei.aclose())
        assert ei._aiohttp_session_holder is None and ei._aiohttp_session is None

        sh_s.clear()
        eb = _ext(ad, timeout_ms=500, fallback_policy="fail")
        eb._local_router.sync_pool_snapshot(snap_u)
        eb._latest_snapshot = snap_u
        asyncio.run(_sel_rel(eb, _req(sc, "h2"), detach=True))
        assert sh_s[0].closed is True
        asyncio.run(_sel_rel(eb, _req(sc, "h3"), close=True))
        assert len(sh_s) == 2 and sh_s[1].closed is True

        for active_delay in (0.04, 0.0):
            sr_ref: list = [[]]

            async def _p_ret(sess, url, kw, Resp, _d=active_delay, _r=sr_ref):
                if _d and len(_r[0]) == 1:
                    await asyncio.sleep(_d)
                return Resp(b"{}")

            stub_r, sr_s, _ = _make_aiohttp_stub(_p_ret)
            sr_ref[0] = sr_s
            mp.setitem(sys.modules, "aiohttp", stub_r)
            er_s = _ext(ad, sync=True, sync_timeout_ms=500)

            async def _rl1(_e=er_s, _d=active_delay):
                _e.sync_pool_snapshot(_s(1))
                await (asyncio.sleep(0.005) if _d else _e.flush_pool_snapshot())

            asyncio.run(_rl1())
            assert len(sr_s) == 1 and sr_s[0].closed is True

            async def _rl2(_e=er_s):
                _e.sync_pool_snapshot(_s(2))
                assert await _e.flush_pool_snapshot() is True
                await _e.aclose()

            asyncio.run(_rl2())
            assert len(sr_s) == 2 and sr_s[1].closed is True


def test_adapter_delegates_release_fields_and_retire_stale_request(mods):
    router, ls, ad = mods.router, mods.llm_server, mods.adapter

    class _TrackingPD(router.PDGlobalLoadBalancer):
        def __init__(self):
            super().__init__(servers={})
            self.records, self.retired = {}, []

        def require_release_fields(self):
            return ["request_id"]

        def acquire_server(self, rid):
            s, h = super().acquire_server(rid)
            self.records[rid] = s
            return s, h

        def release_server(self, sid, request_id=None):
            self.records.pop(request_id, None)
            super().release_server(sid, request_id=request_id)

        def retire_stale_request(self, sid, request_id=None):
            self.retired.append(request_id)
            self.records.pop(request_id, None)
            return True

    async def _run():
        h1, h2 = SimpleNamespace(id="U1"), SimpleNamespace(id="U2")
        for do_rm in (True, False):
            inner = _TrackingPD()
            ext = _ext(ad, local_router=inner)
            assert ext.require_release_fields() == ["request_id"]
            mgr = ls.LLMServerManager.__new__(ls.LLMServerManager)
            mgr._pools, mgr._pool_lock, mgr.global_load_balancer, mgr._release_takes_request_id = (
                {},
                asyncio.Lock(),
                ext,
                True,
            )
            await mgr.add_servers({"u": h1})
            await mgr.acquire_server("A")
            if do_rm:
                await mgr.remove_servers(["u"])
            await mgr.add_servers({"u": h2})
            await mgr.acquire_server("B")
            await mgr.release_server("u", request_id="A")
            await mgr.release_server("u", request_id="B")
            assert inner.records == {} and inner.retired == ["A"] and ext.get_total_inflight() == 0
            await ext.aclose()

    asyncio.run(_run())


def test_router_yaml_log_redaction_and_credential_scoping(mods, tmp_path, caplog):
    sc, ad, router = mods.sc, mods.adapter, mods.router
    fqn = "verl.workers.rollout.external_router_adapter.ExternalDecisionRouterAdapter"
    secret_dec = "Bearer top-secret"
    secret_sync = "sync-secret"
    nested_secret = "nested-token-value"
    hyphen_secrets = (
        "hyphen-api-key-val",
        "hyphen-x-api-key-val",
        "hyphen-access-key-val",
        "hyphen-private-key-val",
    )

    # YAML plugin INFO log redacts header maps and credential-bearing keys while keeping non-secret fields.
    yp = tmp_path / "ext_auth.yaml"
    yp.write_text(
        yaml.dump(
            {
                "router_class": fqn,
                "decision_url": "http://127.0.0.1:8080/decide",
                "sync_endpoints_url": "http://127.0.0.1:9090/sync",
                "timeout_ms": 250,
                "headers": {"Authorization": secret_dec},
                "snapshot_sync_headers": {"X-Sync-Key": secret_sync},
                "nested": {"api_key": nested_secret, "mode": "safe"},
                "extras": [
                    {
                        "api-key": hyphen_secrets[0],
                        "X-API-Key": hyphen_secrets[1],
                        "access-key": hyphen_secrets[2],
                        "private-key": hyphen_secrets[3],
                        "label": "keep",
                    },
                    {"callback": "https://user:pass@router.example.com/hook?api_key=url-secret#frag"},
                ],
            }
        )
    )
    raw_yaml_cfg = router.load_router_config(str(yp))
    with caplog.at_level(logging.INFO, logger=router.logger.name):
        lb = router.create_embedded_load_balancer({"p0": object()}, router_config=raw_yaml_cfg)
    assert "Creating plugin load balancer from YAML" in caplog.text
    assert "'timeout_ms': 250" in caplog.text and "'mode': 'safe'" in caplog.text and "'label': 'keep'" in caplog.text
    assert "https://router.example.com/hook?<redacted>" in caplog.text
    assert "<redacted>" in caplog.text
    assert raw_yaml_cfg["extras"][1]["callback"] == "https://user:pass@router.example.com/hook?api_key=url-secret#frag"
    serialized = caplog.text + repr(lb) + json.dumps(lb.get_status())
    for leaked in (secret_dec, secret_sync, nested_secret, *hyphen_secrets, "user:pass", "url-secret", "#frag"):
        assert leaked not in serialized
    assert lb._headers == {"Authorization": secret_dec}
    assert lb._sync_headers == {"X-Sync-Key": secret_sync}
    asyncio.run(lb.aclose())

    # Credential scoping: same-origin (incl. default ports) reuses headers, cross-origin omits, explicit overrides.
    async def _run():
        captured: list[tuple[str, dict[str, str]]] = []

        async def _tr(url, payload, timeout_s, headers):
            captured.append((url, dict(headers)))
            return {"target_id": "p0"}

        snap = _snap(sc, 1, ("p0", sc.ServerRole.UNIFIED, 1))
        cases = (
            (
                "http://localhost/decide",
                "http://localhost:80/sync",
                None,
                {"Authorization": "dec"},
                {"Authorization": "dec"},
            ),
            (
                "https://example.com:443/decide",
                "https://example.com/sync",
                None,
                {"Authorization": "dec"},
                {"Authorization": "dec"},
            ),
            ("http://127.0.0.1:8080/decide", "http://127.0.0.1:8081/sync", None, {"Authorization": "dec"}, {}),
            ("http://127.0.0.1:8080/decide", "http://other.local:8080/sync", None, {"Authorization": "dec"}, {}),
            ("http://127.0.0.1:8080/decide", "https://127.0.0.1:8080/sync", None, {"Authorization": "dec"}, {}),
            (
                "http://127.0.0.1:8080/decide",
                "http://127.0.0.1:8081/sync",
                {"X-Sync-Key": "sync"},
                {"Authorization": "dec"},
                {"X-Sync-Key": "sync"},
            ),
            ("https://example.com/decide", "https://example.com/sync", {}, {"Authorization": "dec"}, {}),
        )
        for dec_url, sync_url, sync_hdrs, dec_hdrs, expected_sync in cases:
            captured.clear()
            ext = ad.ExternalDecisionRouterAdapter(
                {"p0": object()},
                {
                    "decision_url": dec_url,
                    "sync_endpoints_url": sync_url,
                    "snapshot_sync_headers": {"X-Sync-Key": "yaml-ignored"},
                }
                if sync_hdrs is not None
                else {"decision_url": dec_url, "sync_endpoints_url": sync_url},
                headers=dec_hdrs,
                snapshot_sync_headers=sync_hdrs,
                transport=_tr,
            )
            ext.sync_pool_snapshot(snap)
            assert await ext.flush_pool_snapshot() is True
            await ext.select_decision(_req(sc, "r1"))
            await ext.aclose()
            assert (sync_url, expected_sync) in captured
            assert (dec_url, dec_hdrs) in captured

        for bad_hdrs in ("not-a-mapping", {"X-Bad": 123}, {"X-Bad": "secret\r\ninject"}):
            with pytest.raises(ValueError) as exc_info:
                ad.ExternalDecisionRouterAdapter(decision_url=URL_DEC, headers=bad_hdrs)
            assert "secret" not in str(exc_info.value)

        # Plaintext non-loopback HTTP headers rejected unless explicitly opted in.
        with pytest.raises(ValueError) as exc_dec:
            ad.ExternalDecisionRouterAdapter(
                decision_url="http://router.example.com/decide", headers={"Authorization": "Bearer plain-secret"}
            )
        assert "plain-secret" not in str(exc_dec.value)
        with pytest.raises(ValueError) as exc_sync:
            ad.ExternalDecisionRouterAdapter(
                decision_url="https://router.example.com/decide",
                sync_endpoints_url="http://router.example.com/sync",
                snapshot_sync_headers={"X-Sync-Key": "sync-plain-secret"},
            )
        assert "sync-plain-secret" not in str(exc_sync.value)
        with pytest.raises(ValueError):
            ad.ExternalDecisionRouterAdapter(
                {"p0": object()},
                {"decision_url": "http://router.example.com/decide", "allow_insecure_http_headers": True},
                headers={"Authorization": "Bearer plain-secret"},
                allow_insecure_http_headers=False,
            )
        with pytest.raises(ValueError):
            ad.ExternalDecisionRouterAdapter(decision_url=URL_DEC, allow_insecure_http_headers="yes")
        for ok_url in (
            "http://127.0.0.1:8080/decide",
            "http://localhost:8080/decide",
            "http://[::1]:8080/decide",
            "https://router.example.com/decide",
        ):
            ok_ext = ad.ExternalDecisionRouterAdapter(decision_url=ok_url, headers={"Authorization": "Bearer ok"})
            await ok_ext.aclose()
        opt_in = ad.ExternalDecisionRouterAdapter(
            decision_url="http://router.example.com/decide",
            sync_endpoints_url="http://router.example.com/sync",
            headers={"Authorization": "Bearer ok"},
            allow_insecure_http_headers=True,
        )
        await opt_in.aclose()

        # Embedded URL userinfo rejected without echoing credentials; query/fragment redacted in repr/status.
        with pytest.raises(ValueError) as exc_cred:
            ad.ExternalDecisionRouterAdapter(decision_url="https://alice:pw-secret@router.example.com/decide")
        assert "alice" not in str(exc_cred.value) and "pw-secret" not in str(exc_cred.value)
        q_ext = ad.ExternalDecisionRouterAdapter(
            decision_url="https://router.example.com/decide?api_key=q-secret#frag",
            sync_endpoints_url="https://router.example.com/sync?api_key=s-secret#sfrag",
        )
        q_status = q_ext.get_status()["external_router"]
        assert q_status["decision_url"] == "https://router.example.com/decide?<redacted>"
        assert q_status["sync_endpoints_url"] == "https://router.example.com/sync?<redacted>"
        q_text = repr(q_ext) + json.dumps(q_status)
        assert "q-secret" not in q_text and "s-secret" not in q_text and "#frag" not in q_text
        await q_ext.aclose()

        # Plaintext non-loopback HTTP query params rejected unless opted in.
        with pytest.raises(ValueError) as exc_qd:
            ad.ExternalDecisionRouterAdapter(decision_url="http://router.example/decide?api_key=q-plain-secret")
        assert "q-plain-secret" not in str(exc_qd.value)
        with pytest.raises(ValueError) as exc_qs:
            ad.ExternalDecisionRouterAdapter(
                decision_url="https://router.example/decide",
                sync_endpoints_url="http://sync.example/sync?token=s-plain-secret",
            )
        assert "s-plain-secret" not in str(exc_qs.value)
        for ok_q_url in (
            "http://127.0.0.1:8080/decide?api_key=secret",
            "https://router.example/decide?api_key=secret",
        ):
            ok_q = ad.ExternalDecisionRouterAdapter(decision_url=ok_q_url)
            await ok_q.aclose()
        ok_q_opt = ad.ExternalDecisionRouterAdapter(
            decision_url="http://router.example/decide?api_key=secret",
            allow_insecure_http_headers=True,
        )
        await ok_q_opt.aclose()

        # Raw transport exception text is omitted from all warning/debug logs and fail-policy errors;
        # only the exception class name and urlsplit-redacted endpoint URL are emitted.
        assert not hasattr(ad, "_redact_urls_in_text")
        assert (
            ad._redact_url_for_log("https://router.example/decide?api_key=))))))))")
            == "https://router.example/decide?<redacted>"
        )

        async def _boom_tr(url, payload, timeout_s, headers):
            raise RuntimeError(f"failed calling {url} secret-body-token")

        for req_tag, dec_url, sync_url, expected_dec, expected_sync, leaked_terms in (
            (
                "mixed",
                "HTTPS://router.example.com/decide?api_key=q-secret#frag",
                "HtTpS://sync.example.com/sync?api_key=s-secret#sfrag",
                "https://router.example.com/decide?<redacted>",
                "https://sync.example.com/sync?<redacted>",
                ("q-secret", "#frag", "s-secret", "#sfrag", "secret-body-token"),
            ),
            (
                "parens",
                "https://router.example/decide?api_key=))))))))",
                "https://sync.example/sync?token=))))))))",
                "https://router.example/decide?<redacted>",
                "https://sync.example/sync?<redacted>",
                ("))))))))", "secret-body-token"),
            ),
            (
                "punct",
                "https://router.example/decide?api_key=prefix<']private-suffix",
                "https://sync.example/sync?token=sync<']private-sync",
                "https://router.example/decide?<redacted>",
                "https://sync.example/sync?<redacted>",
                (
                    "prefix",
                    "<']private-suffix",
                    "private-suffix",
                    "sync<']private-sync",
                    "private-sync",
                    "secret-body-token",
                ),
            ),
        ):
            for fb_policy in ("local", "fail"):
                err_ext = ad.ExternalDecisionRouterAdapter(
                    {"p0": object()},
                    decision_url=dec_url,
                    sync_endpoints_url=sync_url,
                    fallback_policy=fb_policy,
                    circuit_breaker_threshold=1,
                    circuit_breaker_cooldown_s=0.0,
                    transport=_boom_tr,
                )
                caplog.clear()
                with caplog.at_level(logging.DEBUG, logger=ad.logger.name):
                    err_ext.sync_pool_snapshot(snap)
                    await err_ext.flush_pool_snapshot()
                    for call_idx in (1, 2):
                        req_id = f"{req_tag}-{fb_policy}-{call_idx}"
                        if fb_policy == "local":
                            dec = await err_ext.select_decision(_req(sc, req_id))
                            assert dec.target_id == "p0"
                        else:
                            with pytest.raises(RuntimeError) as exc_info:
                                await err_ext.select_decision(_req(sc, req_id))
                            exc = exc_info.value
                            tb = "".join(traceback.format_exception(exc))
                            assert exc.__cause__ is None and exc.__suppress_context__ is True
                            assert str(exc) == f"External router decision failed (RuntimeError calling {expected_dec})"
                            for leaked in leaked_terms:
                                assert leaked not in str(exc) and leaked not in tb
                    await err_ext.aclose()
                warn_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
                assert (
                    f"External router snapshot sync failed for version=1: RuntimeError calling {expected_sync}"
                    in warn_msgs
                )
                assert (
                    f"External router decision failed (consecutive=1/1): RuntimeError calling {expected_dec}"
                    in warn_msgs
                )
                assert (
                    f"External router half-open probe failed (consecutive=2/1): RuntimeError calling {expected_dec}"
                    in warn_msgs
                )
                repr_dump = repr(err_ext)
                status_dump = json.dumps(err_ext.get_status())
                assert expected_dec in repr_dump and expected_sync in repr_dump
                assert expected_dec in status_dump and expected_sync in status_dump
                for leaked in leaked_terms:
                    assert leaked not in caplog.text and leaked not in repr_dump and leaked not in status_dump

    asyncio.run(_run())


def test_decision_timeout_bounds_slow_and_stuck_cleanup(mods):
    sc, ad = mods.sc, mods.adapter
    snap = _snap(sc, 1, ("p0", sc.ServerRole.UNIFIED, 1))

    async def _run():
        # Slow ordinary finally cleanup does not block timeout fallback and finishes without a second cancel.
        lock = asyncio.Lock()
        cleanup_done = asyncio.Event()

        async def _slow_cleanup_tr(url, payload, timeout_s, headers):
            await lock.acquire()
            try:
                await asyncio.sleep(1.0)
            finally:
                await asyncio.sleep(0.12)
                lock.release()
                cleanup_done.set()

        ext_slow = _ext(ad, timeout_ms=10, fallback_policy="local", transport=_slow_cleanup_tr)
        ext_slow.sync_pool_snapshot(snap)
        t0 = time.monotonic()
        dec = await ext_slow.select_decision(_req(sc, "slow-cleanup"))
        assert dec.target_id == "p0" and (time.monotonic() - t0) < 0.06
        assert ext_slow.remote_errors == 1 and ext_slow.fallback_decisions == 1
        assert len(ext_slow._unfinished_decision_tasks) == 1
        await asyncio.wait_for(cleanup_done.wait(), timeout=0.5)
        assert not lock.locked() and cleanup_done.is_set()
        await asyncio.sleep(0.01)
        assert ext_slow._unfinished_decision_tasks == set()
        await ext_slow.aclose()

        # Immediate aclose() and detach_loop() after timeout fallback stay bounded without a second cancel.
        for teardown_method in ("aclose", "detach_loop"):
            imm_lock = asyncio.Lock()
            imm_done = asyncio.Event()

            async def _imm_cleanup_tr(url, payload, timeout_s, headers, _lock=imm_lock, _done=imm_done):
                await _lock.acquire()
                try:
                    await asyncio.sleep(1.0)
                finally:
                    await asyncio.sleep(0.12)
                    _lock.release()
                    _done.set()

            ext_imm = _ext(ad, timeout_ms=10, fallback_policy="local", transport=_imm_cleanup_tr)
            ext_imm.sync_pool_snapshot(snap)
            t0 = time.monotonic()
            dec_imm = await ext_imm.select_decision(_req(sc, f"imm-{teardown_method}"))
            assert dec_imm.target_id == "p0" and (time.monotonic() - t0) < 0.06
            assert len(ext_imm._unfinished_decision_tasks) == 1
            t_td = time.monotonic()
            await getattr(ext_imm, teardown_method)()
            assert (time.monotonic() - t_td) < 0.08
            assert len(ext_imm._unfinished_decision_tasks) == 1
            await asyncio.wait_for(imm_done.wait(), timeout=0.5)
            assert not imm_lock.locked() and imm_done.is_set()
            await asyncio.sleep(0.01)
            assert ext_imm._unfinished_decision_tasks == set()
            if teardown_method == "detach_loop":
                await ext_imm.aclose()

        # Caller cancellation during timeout grace does not send a second cancel to inner cleanup.
        grace_lock = asyncio.Lock()
        grace_entered_finally = asyncio.Event()
        grace_cleanup_done = asyncio.Event()

        async def _grace_cleanup_tr(url, payload, timeout_s, headers):
            await grace_lock.acquire()
            try:
                await asyncio.sleep(1.0)
            finally:
                grace_entered_finally.set()
                await asyncio.sleep(0.12)
                grace_lock.release()
                grace_cleanup_done.set()

        ext_grace = _ext(ad, timeout_ms=20, fallback_policy="local", transport=_grace_cleanup_tr)
        ext_grace.sync_pool_snapshot(snap)
        grace_task = asyncio.create_task(ext_grace.select_decision(_req(sc, "grace-cancel")))
        await asyncio.wait_for(grace_entered_finally.wait(), timeout=0.5)
        t_gc = time.monotonic()
        grace_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await grace_task
        assert (time.monotonic() - t_gc) < 0.08
        assert len(ext_grace._unfinished_decision_tasks) == 1
        await asyncio.wait_for(grace_cleanup_done.wait(), timeout=0.5)
        assert not grace_lock.locked() and grace_cleanup_done.is_set()
        await asyncio.sleep(0.01)
        assert ext_grace._unfinished_decision_tasks == set()
        await ext_grace.aclose()

        # Outer cancellation (no timeout) cancels inner once, bounds grace wait, and releases its lock.
        cancel_lock = asyncio.Lock()
        cancel_entered = asyncio.Event()
        cancel_cleanup_done = asyncio.Event()
        cancel_count = 0

        async def _cancel_cleanup_tr(url, payload, timeout_s, headers):
            nonlocal cancel_count
            await cancel_lock.acquire()
            cancel_entered.set()
            try:
                try:
                    await asyncio.sleep(1.0)
                except asyncio.CancelledError:
                    cancel_count += 1
                    raise
            finally:
                await asyncio.sleep(0.12)
                cancel_lock.release()
                cancel_cleanup_done.set()

        ext_cancel = _ext(ad, timeout_ms=1000, fallback_policy="local", transport=_cancel_cleanup_tr)
        ext_cancel.sync_pool_snapshot(snap)
        req_task = asyncio.create_task(ext_cancel.select_decision(_req(sc, "cancel-cleanup")))
        await asyncio.wait_for(cancel_entered.wait(), timeout=0.5)
        t_cancel = time.monotonic()
        req_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await req_task
        assert (time.monotonic() - t_cancel) < 0.06
        assert len(ext_cancel._unfinished_decision_tasks) == 1
        await asyncio.wait_for(cancel_cleanup_done.wait(), timeout=0.5)
        assert cancel_count == 1 and not cancel_lock.locked() and cancel_cleanup_done.is_set()
        await asyncio.sleep(0.01)
        assert ext_cancel._unfinished_decision_tasks == set()
        await ext_cancel.aclose()

        # Unresolved Event().wait() in finally does not hang select_decision() or aclose().
        release_stuck = asyncio.Event()
        entered_stuck = asyncio.Event()

        async def _stuck_tr(url, payload, timeout_s, headers):
            try:
                await asyncio.sleep(1.0)
            finally:
                entered_stuck.set()
                while not release_stuck.is_set():
                    try:
                        await release_stuck.wait()
                    except asyncio.CancelledError:
                        continue

        ext_stuck = _ext(ad, timeout_ms=10, fallback_policy="local", transport=_stuck_tr)
        ext_stuck.sync_pool_snapshot(snap)
        t0 = time.monotonic()
        dec_s = await ext_stuck.select_decision(_req(sc, "stuck-cleanup"))
        assert dec_s.target_id == "p0" and (time.monotonic() - t0) < 0.06 and entered_stuck.is_set()
        assert len(ext_stuck._unfinished_decision_tasks) == 1
        t1 = time.monotonic()
        await ext_stuck.aclose()
        assert (time.monotonic() - t1) < 0.12
        release_stuck.set()
        await asyncio.sleep(0.02)
        assert ext_stuck._unfinished_decision_tasks == set()

        # Snapshot preserve_completed_on_cancel=True still returns completed outcome on timeout.
        fut = asyncio.get_running_loop().create_future()

        def _complete_on_cancel(*args, **kwargs):
            if not fut.done():
                fut.set_result({"ok": True})
            return False

        fut.cancel = _complete_on_cancel
        assert await ad._await_with_timeout(fut, 0.005, preserve_completed_on_cancel=True) == {"ok": True}

    asyncio.run(_run())


def test_aiohttp_session_disables_cookie_jar_isolation(mods, monkeypatch, tmp_path):
    sc, ad = mods.sc, mods.adapter

    async def _post_ok(sess, url, kw, Resp):
        return Resp(b'{"target_id": "p0"}')

    # Both ClientSession constructor branches always pass an aiohttp.DummyCookieJar instance.
    async def _run_stub(ext, sessions, stub, include_abc):
        assert await ext._post_json(URL_DEC, {"a": 1}, 0.25) == {"target_id": "p0"}
        assert len(sessions) == 1
        assert isinstance(sessions[0].cookie_jar, stub.DummyCookieJar)
        assert (sessions[0].connector is not None) is include_abc
        await ext.aclose()

    for include_abc in (False, True):
        stub, sessions, _ = _make_aiohttp_stub(_post_ok, include_abc=include_abc)
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "aiohttp", stub)
            ext = _ext(ad, timeout_ms=250)
            asyncio.run(_run_stub(ext, sessions, stub, include_abc))

    try:
        import aiohttp
        import aiohttp.connector as aiohttp_connector
    except ImportError:
        return

    sync_headers_seen: list[dict[str, str]] = []

    def _make_dec_handler(cookie_val: str):
        class _DecHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                body = b'{"target_id": "p0"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Set-Cookie", f"decision_sid={cookie_val}; Path=/")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args, **kwargs):
                return None

        return _DecHandler

    class _SyncHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            sync_headers_seen.append({k.lower(): v for k, v in self.headers.items()})
            body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args, **kwargs):
            return None

    def _start_localhost_server(handler_cls, ssl_ctx=None):
        last_err = None
        for af, _, _, _, sockaddr in socket.getaddrinfo("localhost", 0, type=socket.SOCK_STREAM):
            if af not in (socket.AF_INET, socket.AF_INET6):
                continue

            class _Server(ThreadingHTTPServer):
                address_family = af
                allow_reuse_address = True

            try:
                srv = _Server((sockaddr[0], 0), handler_cls)
            except OSError as exc:
                last_err = exc
                continue
            if ssl_ctx is not None:
                srv.socket = ssl_ctx.wrap_socket(srv.socket, server_side=True)
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            return srv, thread, srv.server_address[1]
        assert last_err is not None
        raise last_err

    cert_path = tmp_path / "localhost.crt"
    key_path = tmp_path / "localhost.key"
    cnf_path = tmp_path / "openssl.cnf"
    cnf_path.write_text(
        "[req]\n"
        "distinguished_name = dn\n"
        "x509_extensions = ext\n"
        "prompt = no\n"
        "\n"
        "[dn]\n"
        "CN = localhost\n"
        "\n"
        "[ext]\n"
        "subjectAltName = DNS:localhost\n"
        "basicConstraints = CA:TRUE\n"
        "keyUsage = digitalSignature, keyCertSign, keyEncipherment\n"
        "extendedKeyUsage = serverAuth\n"
    )
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-config",
            str(cnf_path),
        ],
        check=True,
        capture_output=True,
    )
    server_ssl = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ssl.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    orig_create_default_context = ssl.create_default_context
    client_ssl = orig_create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(cert_path))
    assert client_ssl.check_hostname is True and client_ssl.verify_mode is ssl.CERT_REQUIRED

    def _patched_default_context(purpose=ssl.Purpose.SERVER_AUTH, *, cafile=None, capath=None, cadata=None):
        if purpose is ssl.Purpose.SERVER_AUTH and cafile is None and capath is None and cadata is None:
            return client_ssl
        return orig_create_default_context(purpose, cafile=cafile, capath=capath, cadata=cadata)

    http_dec_srv, t_http_dec, p1 = _start_localhost_server(_make_dec_handler("secret"))
    tls_dec_srv, t_tls_dec, tls_p1 = _start_localhost_server(_make_dec_handler("https-secret"), ssl_ctx=server_ssl)
    sync_srv, t_sync, p2 = _start_localhost_server(_SyncHandler)
    snap1 = _snap(sc, 1, ("p0", sc.ServerRole.UNIFIED, 1))
    snap2 = _snap(sc, 2, ("p0", sc.ServerRole.UNIFIED, 2))

    async def _run_negative_controls():
        # Default aiohttp CookieJar leaks localhost cookies across ports and from HTTPS to HTTP.
        sync_headers_seen.clear()
        async with aiohttp.ClientSession() as default_sess:
            async with default_sess.post(f"http://localhost:{p1}/decide", json={}) as resp:
                assert resp.status == 200
            async with default_sess.post(f"http://localhost:{p2}/sync", json={}) as resp:
                assert resp.status == 200
        assert len(sync_headers_seen) == 1
        assert "decision_sid=secret" in sync_headers_seen[0].get("cookie", "")

        sync_headers_seen.clear()
        async with aiohttp.ClientSession() as default_tls_sess:
            async with default_tls_sess.post(f"https://localhost:{tls_p1}/decide", json={}) as resp:
                assert resp.status == 200
            async with default_tls_sess.post(f"http://localhost:{p2}/sync", json={}) as resp:
                assert resp.status == 200
        assert len(sync_headers_seen) == 1
        assert "decision_sid=https-secret" in sync_headers_seen[0].get("cookie", "")

    async def _run_real(use_connector: bool):
        # Cross-port HTTP->HTTP isolation: localhost decision Set-Cookie must never reach sync endpoint.
        ext_x = ad.ExternalDecisionRouterAdapter(
            {"p0": object()},
            decision_url=f"http://localhost:{p1}/decide",
            sync_endpoints_url=f"http://localhost:{p2}/sync",
            timeout_ms=1000,
        )
        try:
            ext_x.sync_pool_snapshot(snap1)
            assert await ext_x.flush_pool_snapshot() is True
            dec = await ext_x.select_decision(_req(sc, f"xport-{use_connector}"))
            assert dec.target_id == "p0" and ext_x.remote_decisions == 1
            assert isinstance(ext_x._aiohttp_session.cookie_jar, aiohttp.DummyCookieJar)
            sync_headers_seen.clear()
            ext_x.sync_pool_snapshot(snap2)
            assert await ext_x.flush_pool_snapshot() is True
            assert len(sync_headers_seen) == 1
            assert "cookie" not in sync_headers_seen[0]
            assert all("secret" not in v for v in sync_headers_seen[0].values())
        finally:
            await ext_x.aclose()

        # Real TLS HTTPS->HTTP isolation: real HTTPS decision Set-Cookie must never reach HTTP sync endpoint.
        ext_s = ad.ExternalDecisionRouterAdapter(
            {"p0": object()},
            decision_url=f"https://localhost:{tls_p1}/decide",
            sync_endpoints_url=f"http://localhost:{p2}/sync",
            timeout_ms=1000,
        )
        try:
            ext_s.sync_pool_snapshot(snap1)
            assert await ext_s.flush_pool_snapshot() is True
            dec_s = await ext_s.select_decision(_req(sc, f"tls-{use_connector}"))
            assert dec_s.target_id == "p0" and ext_s.remote_decisions == 1
            assert isinstance(ext_s._aiohttp_session.cookie_jar, aiohttp.DummyCookieJar)
            sync_headers_seen.clear()
            ext_s.sync_pool_snapshot(snap2)
            assert await ext_s.flush_pool_snapshot() is True
            assert len(sync_headers_seen) == 1
            assert "cookie" not in sync_headers_seen[0]
            assert all("https-secret" not in v for v in sync_headers_seen[0].values())
        finally:
            await ext_s.aclose()

    try:
        with monkeypatch.context() as mp_tls:
            mp_tls.setattr(ssl, "create_default_context", _patched_default_context)
            if hasattr(aiohttp_connector, "_SSL_CONTEXT_VERIFIED"):
                mp_tls.setattr(aiohttp_connector, "_SSL_CONTEXT_VERIFIED", client_ssl)
            asyncio.run(_run_negative_controls())
            for use_connector in (True, False):
                with monkeypatch.context() as mp:
                    if not use_connector:
                        mp.setattr(aiohttp, "TCPConnector", None)
                    asyncio.run(_run_real(use_connector))
    finally:
        for srv, thread in ((http_dec_srv, t_http_dec), (tls_dec_srv, t_tls_dec), (sync_srv, t_sync)):
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2.0)
