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
"""CPU unit tests for pure-Python rollout inference service contracts."""

from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _load_isolated(name: str, rel_path: str, saved: dict[str, types.ModuleType | None]):
    saved.setdefault(name, sys.modules.get(name))
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def contracts():
    """Import service_contracts directly in full CI, or isolated in minimal venvs."""
    before = set(sys.modules)
    try:
        from verl.workers.rollout import service_contracts as sc

        yield sc
        return
    except ModuleNotFoundError:
        for key in set(sys.modules) - before:
            if key == "verl" or key.startswith("verl."):
                sys.modules.pop(key, None)

    saved: dict[str, types.ModuleType | None] = {}
    try:
        for pkg, rel in (
            ("verl", "verl"),
            ("verl.workers", "verl/workers"),
            ("verl.workers.rollout", "verl/workers/rollout"),
        ):
            saved.setdefault(pkg, sys.modules.get(pkg))
            ns = types.ModuleType(pkg)
            ns.__path__ = [str(ROOT / rel)]
            sys.modules[pkg] = ns
        yield _load_isolated(
            "verl.workers.rollout.service_contracts", "verl/workers/rollout/service_contracts.py", saved
        )
    finally:
        for key, prev in saved.items():
            sys.modules.pop(key, None) if prev is None else sys.modules.__setitem__(key, prev)
        for key in set(sys.modules) - before:
            if key == "verl" or key.startswith("verl."):
                sys.modules.pop(key, None)


class _FakeActorHandle:
    _ray_actor_id = "actor-123"


def test_pure_stdlib_imports_no_heavy_deps(contracts):
    source = (ROOT / "verl/workers/rollout/service_contracts.py").read_text(encoding="utf-8")
    for forbidden in ("import ray", "import torch", "import transformers", "import vllm", "import sglang", "aiohttp"):
        assert forbidden not in source


def test_endpoint_descriptor_immutability_and_validation(contracts):
    meta = {"pd_role": "prefill", "tags": ["a", "b"], "nested": {"k": "v"}}
    desc = contracts.EndpointDescriptor(
        "10.0.0.1:8000",
        contracts.ServerRole.PREFILL,
        "standalone",
        0,
        state="ready",
        policy_version=0,
        http_address="10.0.0.1:8000",
        kv_endpoint="10.0.0.1:39000",
        node_id="node-0",
        metadata=meta,
    )
    meta["pd_role"] = "mutated"
    meta["tags"].append("c")
    assert (desc.metadata["pd_role"], desc.metadata["tags"]) == ("prefill", ("a", "b"))
    assert desc.role is contracts.ServerRole.PREFILL and desc.state is contracts.EndpointState.READY
    assert desc.policy_version == 0 and desc.to_routing_dict()["policy_version"] == 0
    with pytest.raises(AttributeError):
        desc.state = contracts.EndpointState.PAUSED
    with pytest.raises(TypeError):
        desc.metadata["extra"] = "nope"
    with pytest.raises(TypeError):
        desc.metadata["nested"]["k"] = "nope"

    def _ep(**kw):
        kw.setdefault("server_id", "10.0.0.1:8001")
        kw.setdefault("role", contracts.ServerRole.DECODE)
        kw.setdefault("pool_name", "standalone")
        kw.setdefault("replica_rank", 0)
        return contracts.EndpointDescriptor(**kw)

    for bad_meta in (
        {"handle": _FakeActorHandle()},
        {"nested": [_FakeActorHandle()]},
        {"frozen": frozenset({_FakeActorHandle()})},
        {_FakeActorHandle(): "value"},
    ):
        with pytest.raises(TypeError, match="ActorHandle-like"):
            _ep(metadata=bad_meta)
    for bad_ver in (_FakeActorHandle(), True, False, "1", 1.5):
        with pytest.raises(TypeError, match="policy_version"):
            _ep(policy_version=bad_ver)

    class _Wrapper:
        def __init__(self, inner):
            self.inner = inner

    for bad_meta in ({"b": bytearray(b"a")}, {"obj": _Wrapper(_FakeActorHandle())}, {b"bytes_key": "value"}):
        with pytest.raises(TypeError, match="Unsupported EndpointDescriptor metadata"):
            _ep(metadata=bad_meta)

    scalar = _ep(
        server_id="10.0.0.1:8004",
        role=contracts.ServerRole.UNIFIED,
        pool_name="default",
        metadata={
            "s": "ok",
            "i": 1,
            "f": 1.5,
            "b": True,
            "n": None,
            "nested": {"list": [1, "x"], "tuple": (True, None), "set": {1, 2}, "frozenset": frozenset({"a"})},
        },
    )
    assert scalar.metadata["s"] == "ok" and scalar.metadata["nested"]["frozenset"] == frozenset({"a"})

    class _Label(str):
        pass

    class _MyInt(int):
        pass

    class _MyFloat(float):
        pass

    class _MyTuple(tuple):
        pass

    sub_str, sub_int = _Label("v"), _MyInt(1)
    sub_str.ref = _FakeActorHandle()
    sub_int.ref = _FakeActorHandle()
    sub_flt = _MyFloat(1.5)
    sub_flt.ref = _FakeActorHandle()
    for bad_meta in (
        {"nested": [sub_str]},
        {"num": sub_int},
        {"flt": sub_flt},
        {"tup": _MyTuple((1, 2))},
        {sub_str: "v"},
        {sub_int: "v"},
    ):
        with pytest.raises(TypeError):
            _ep(metadata=bad_meta)
    for kw in (
        {"server_id": sub_str},
        {"replica_rank": sub_int},
        {"policy_version": sub_int, "http_address": sub_str},
        {"http_address": sub_str},
        {"role": sub_str},
    ):
        with pytest.raises(TypeError):
            _ep(**kw)
    for fn in (
        lambda: contracts.PoolSnapshot(snapshot_version=sub_int),
        lambda: contracts.PoolSnapshot(snapshot_version=0, has_registered_pools=1),
        lambda: contracts.RoutingRequest(request_id=sub_str),
        lambda: contracts.RoutingRequest(request_id="r", require_pd_pair=1),
        lambda: contracts.RoutingRequest(request_id="r", prompt_prefix_hashes=(sub_str,)),
        lambda: contracts.resolve_segment_token_version_spans(sub_int, global_steps=1),
    ):
        with pytest.raises(TypeError):
            fn()
    for colliding in ({1: "a", "1": "b"}, {True: "a", "True": "b"}, {float("nan"): "a", "nan": "b"}):
        with pytest.raises(ValueError, match="Duplicate normalized metadata key"):
            _ep(metadata=colliding)
    with pytest.raises(TypeError, match="http_address"):
        _ep(http_address=_FakeActorHandle())
    with pytest.raises(ValueError, match="non-empty"):
        _ep(server_id="   ")


def test_endpoint_descriptor_and_snapshot_pickle_and_allowlist(contracts):
    p0 = contracts.EndpointDescriptor(
        "p0",
        contracts.ServerRole.PREFILL,
        "main",
        0,
        contracts.EndpointState.READY,
        5,
        "10.0.0.1:8000",
        "10.0.0.1:39000",
        "node-0",
        {"secret_internal": "omit-from-wire", "nested": {"x": 1}},
    )
    d0 = contracts.EndpointDescriptor(
        "d0", contracts.ServerRole.DECODE, "main", 0, contracts.EndpointState.DRAINING, 5, "10.0.0.2:8001"
    )
    d1 = contracts.EndpointDescriptor(
        "d1", contracts.ServerRole.DECODE, "main", 1, contracts.EndpointState.READY, 5, "10.0.0.3:8002"
    )
    snap = contracts.PoolSnapshot(snapshot_version=7, endpoints=(p0, d0, d1))

    restored_desc = pickle.loads(pickle.dumps(p0))
    assert restored_desc == p0
    with pytest.raises(TypeError):
        restored_desc.metadata["x"] = 2

    restored = pickle.loads(pickle.dumps(snap))
    assert restored == snap and restored.has_pd_topology() is True
    assert restored.get("d0") == d0 and restored.get("missing") is None
    assert [ep.server_id for ep in restored.by_role(contracts.ServerRole.DECODE)] == ["d0", "d1"]
    assert [ep.server_id for ep in restored.ready_by_role(contracts.ServerRole.DECODE)] == ["d1"]
    assert [ep.server_id for ep in restored.ready_by_role(contracts.ServerRole.PREFILL)] == ["p0"]
    unified = contracts.PoolSnapshot(
        1, (contracts.EndpointDescriptor("u0", contracts.ServerRole.UNIFIED, "default", 0),)
    )
    assert unified.has_pd_topology() is False
    with pytest.raises(ValueError, match="Duplicate server_id"):
        contracts.PoolSnapshot(snapshot_version=2, endpoints=(p0, p0))

    rd = p0.to_routing_dict(inflight=3)
    assert set(rd) == {
        "server_id",
        "role",
        "pool_name",
        "replica_rank",
        "state",
        "policy_version",
        "http_address",
        "kv_endpoint",
        "node_id",
        "inflight",
    }
    assert rd["inflight"] == 3 and "metadata" not in rd
    assert "secret_internal" not in json.dumps(snap.to_routing_payload({"p0": 3, "d1": 1}))


def test_routing_request_validation_and_wire_dict_strips_forbidden_fields(contracts):
    req = contracts.RoutingRequest(
        request_id="req-42",
        session_id="sess-7",
        prompt_len=1024,
        prompt_prefix_hashes=("ab12", "cd34"),
        require_pd_pair=True,
        required_policy_version=0,
        extra={
            "prompt_ids": [1, 2, 3],
            "token_ids": [5, 6],
            "tensors": object(),
            "images": [b"img"],
            "handle": _FakeActorHandle(),
        },
    )
    wire = req.to_wire_dict(
        snapshot_version=12,
        candidates=[
            {
                "server_id": "p0",
                "role": contracts.ServerRole.PREFILL,
                "state": contracts.EndpointState.READY,
                "policy_version": 0,
                "inflight": 1,
                "prompt_ids": [9, 9],
                "metadata": {"secret": "x"},
                "handle": _FakeActorHandle(),
            }
        ],
    )
    assert wire == {
        "request_id": "req-42",
        "session_id": "sess-7",
        "prompt_len": 1024,
        "prompt_prefix_hashes": ["ab12", "cd34"],
        "require_pd_pair": True,
        "required_policy_version": 0,
        "snapshot_version": 12,
        "candidates": [{"server_id": "p0", "role": "prefill", "state": "ready", "policy_version": 0, "inflight": 1}],
    }
    encoded = json.dumps(wire)
    for forbidden in ("prompt_ids", "token_ids", "tensors", "images", "handle", "metadata"):
        assert forbidden not in encoded

    for kw, msg in (
        ({"session_id": _FakeActorHandle()}, "session_id"),
        ({"prompt_prefix_hashes": (_FakeActorHandle(),)}, "prompt_prefix_hashes"),
        ({"prompt_prefix_hashes": "not-a-sequence"}, "prompt_prefix_hashes"),
        ({"prompt_len": True}, "prompt_len"),
        ({"required_policy_version": False}, "required_policy_version"),
    ):
        with pytest.raises(TypeError, match=msg):
            contracts.RoutingRequest(request_id="r", **kw)
    with pytest.raises(TypeError, match="ActorHandle-like"):
        req.to_wire_dict(candidates=[{"server_id": _FakeActorHandle()}])
    for bad_cand in (
        {"node_id": [_FakeActorHandle()]},
        {"node_id": {"prompt_ids": [1, 2]}},
        {"policy_version": True},
        {"inflight": "1"},
        {"replica_rank": 1.5},
    ):
        with pytest.raises(TypeError):
            req.to_wire_dict(candidates=[bad_cand])


def test_reservation_lease_release_state_transitions(contracts):
    single = contracts.ReservationLease(lease_id="l1", request_id="r1", target_id="u0")
    assert not single.prefill_released and not single.decode_released and not single.is_fully_released
    single.prefill_released = True
    assert single.is_fully_released is True

    pd = contracts.ReservationLease(lease_id="l2", request_id="r2", target_id="p0", decode_id="d0", policy_version=0)
    assert pd.policy_version == 0 and pd.is_fully_released is False
    pd.prefill_released = True
    assert pd.is_fully_released is False
    pd.decode_released = True
    assert pd.is_fully_released is True


def test_three_state_token_version_spans_contract(contracts):
    resolve = contracts.resolve_segment_token_version_spans
    assert resolve(0, global_steps=2, min_global_steps=2, max_global_steps=2) == []
    assert resolve(-3, global_steps=2) == []
    assert resolve(4, global_steps=0, min_global_steps=0, max_global_steps=0) == [(0, 4, 0)]
    assert resolve(4, global_steps=None, min_global_steps=0, max_global_steps=0) == [(0, 4, 0)]
    assert resolve(4, global_steps=1, min_global_steps=0, max_global_steps=1) == []
    assert resolve(4, global_steps=1, min_global_steps=0, max_global_steps=1, explicit_spans=[]) == []
    assert resolve(4, explicit_spans=[(0, 4, 0)]) == [(0, 4, 0)]
    assert resolve(4, global_steps=2, min_global_steps=2, max_global_steps=2) == [(0, 4, 2)]
    assert resolve(4, global_steps=None, min_global_steps=2, max_global_steps=2) == [(0, 4, 2)]
    assert resolve(4) == []
    assert resolve(4, global_steps=2, min_global_steps=1, max_global_steps=2, explicit_spans=[]) == []
    assert resolve(4, global_steps=2, min_global_steps=1, max_global_steps=2) == []

    seg1 = resolve(2, global_steps=1, min_global_steps=1, max_global_steps=1)
    seg2 = resolve(2, global_steps=2, min_global_steps=1, max_global_steps=2, explicit_spans=[])
    assert seg1 + [(s + 2, e + 2, v) for s, e, v in seg2] == [(0, 2, 1)]
    assert resolve(6, global_steps=9, explicit_spans=[(3, 3, 1), (4, 2, 1), (-2, 2, 1), (1, 4, 1), (4, 99, 2)]) == [
        (0, 4, 1),
        (4, 6, 2),
    ]

    with pytest.raises(ValueError, match="Conflicting overlapping"):
        resolve(6, explicit_spans=[(0, 4, 1), (2, 6, 2)])
    for args, kw, msg in (
        ((True,), {"global_steps": 1}, "token_count"),
        ((4,), {"global_steps": True}, "global_steps"),
        ((4,), {"min_global_steps": False, "max_global_steps": 1}, "min_global_steps"),
        ((0,), {"explicit_spans": [(0, 1, True)]}, "span.version"),
    ):
        with pytest.raises(TypeError, match=msg):
            resolve(*args, **kw)
    with pytest.raises(ValueError, match="3-tuple"):
        resolve(4, explicit_spans=[(0, 2)])


def test_pool_snapshot_exact_descriptor_projection_and_setstate_validation(contracts):
    fake_ep = SimpleNamespace(
        server_id="u0",
        role=contracts.ServerRole.UNIFIED,
        pool_name="default",
        replica_rank=0,
        state=contracts.EndpointState.UNHEALTHY,
        policy_version=1,
        http_address=None,
        kv_endpoint=None,
        node_id=None,
        metadata={},
    )
    with pytest.raises(TypeError, match="exact EndpointDescriptor"):
        contracts.PoolSnapshot(snapshot_version=1, endpoints=(fake_ep,))

    class _Leaky(contracts.EndpointDescriptor):
        def to_routing_dict(self, inflight=None):
            d = super().to_routing_dict(inflight=inflight)
            d["metadata"] = {"internal": "leak"}
            return d

    with pytest.raises(TypeError, match="exact EndpointDescriptor"):
        contracts.PoolSnapshot(
            snapshot_version=1,
            endpoints=(_Leaky("u0", contracts.ServerRole.UNIFIED, "default", 0, metadata={"internal": "leak"}),),
        )

    canonical = contracts.EndpointDescriptor(
        "u0", contracts.ServerRole.UNIFIED, "default", 0, metadata={"internal": "hidden"}
    )
    payload = contracts.PoolSnapshot(2, (canonical,)).to_routing_payload({"u0": 4})
    assert "metadata" not in payload["endpoints"][0] and payload["endpoints"][0]["inflight"] == 4

    valid = canonical.__getstate__()
    fresh = contracts.EndpointDescriptor.__new__(contracts.EndpointDescriptor)
    for bad in (
        {**valid, "extra_actor": _FakeActorHandle()},
        {k: v for k, v in valid.items() if k != "metadata"},
        [("server_id", "u0")],
    ):
        with pytest.raises(ValueError, match="Invalid EndpointDescriptor state keys"):
            fresh.__setstate__(bad)
    assert not hasattr(fresh, "extra_actor")
