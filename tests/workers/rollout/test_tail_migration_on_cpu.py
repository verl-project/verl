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
"""Mid-generation migration: the client's continuation of a ``"migrated"`` request and the
TailMigrationLoadBalancer's decisions and in-flight bookkeeping."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from omegaconf import OmegaConf

from verl.workers.rollout import llm_server
from verl.workers.rollout.llm_server import MIGRATED, LLMServerClient
from verl.workers.rollout.replica import TokenOutput
from verl.workers.rollout.tail_migration_router import TailMigrationLoadBalancer

RESPONSE_LENGTH = 1000


def _config() -> Any:
    return OmegaConf.create({"actor_rollout_ref": {"rollout": {"response_length": RESPONSE_LENGTH, "name": "vllm"}}})


class FakeServer:
    """Generates token i at position i; aborts (migrates) after each length in ``migrate_after``."""

    def __init__(self, migrate_after: list[int], finish_at: int | None = None):
        self.migrate_after = list(migrate_after)
        self.finish_at = finish_at
        self.calls: list[tuple[int, dict]] = []

    async def generate_once(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        self.calls.append((len(prompt_ids), dict(sampling_params)))
        start = len(prompt_ids) - 10  # the prompt is 10 tokens; the rest is earlier output
        budget = sampling_params.get("max_tokens", RESPONSE_LENGTH)
        end = start + budget
        stop = "length"
        if self.finish_at is not None and self.finish_at < end:
            end, stop = self.finish_at, "completed"
        if self.migrate_after and self.migrate_after[0] < end:
            end, stop = self.migrate_after.pop(0), MIGRATED
        toks = list(range(start, end))
        return TokenOutput(
            token_ids=toks,
            log_probs=[-float(t) for t in toks],
            stop_reason=stop,
            num_preempted=0,
            extra_fields={"global_steps": 3, "num_cached_tokens": 5 if start == 0 else 0},
        )


@pytest.fixture
def patch_server(monkeypatch):
    def _install(server: FakeServer):
        monkeypatch.setattr(llm_server.LLMServerClient, "_generate_once", server.generate_once)
        return server

    return _install


async def _gen(sampling_params):
    client = LLMServerClient(config=_config(), load_balancer_handle=None)
    return await client.generate("s0", prompt_ids=list(range(10)), sampling_params=sampling_params)


@pytest.mark.asyncio
async def test_unmigrated_output_is_returned_unchanged(patch_server):
    server = patch_server(FakeServer([], finish_at=300))
    out = await _gen({"temperature": 1.0})
    assert out.token_ids == list(range(300)) and out.stop_reason == "completed"
    assert len(server.calls) == 1


@pytest.mark.asyncio
async def test_migrated_request_continues_with_prompt_plus_generated(patch_server):
    server = patch_server(FakeServer([200, 650], finish_at=900))
    sampling_params = {"temperature": 1.0, "max_tokens": 800}
    out = await _gen(sampling_params)
    # tokens are contiguous across the two moves, log-probs follow them, the first prefill's cache hit is kept
    assert out.token_ids == list(range(800)) and out.log_probs == [-float(t) for t in range(800)]
    assert out.stop_reason == "length"
    assert out.extra_fields["num_cached_tokens"] == 5
    # each continuation re-sends prompt + generated tokens and only the remaining budget
    assert [(n, p["max_tokens"]) for n, p in server.calls] == [(10, 800), (210, 600), (660, 150)]
    assert sampling_params == {"temperature": 1.0, "max_tokens": 800}


@pytest.mark.asyncio
async def test_migrated_without_explicit_budget_uses_response_length(patch_server):
    server = patch_server(FakeServer([400], finish_at=5000))
    out = await _gen({"temperature": 1.0})
    assert len(out.token_ids) == RESPONSE_LENGTH and out.stop_reason == "length"
    assert server.calls[1][1]["max_tokens"] == RESPONSE_LENGTH - 400


@pytest.mark.asyncio
async def test_migrated_default_budget_matches_server_default_for_long_prompts(patch_server, monkeypatch):
    """Without max_tokens the server grants min(response_length, prompt_length + response_length - len(prompt));
    the continuation must not exceed what the first attempt was granted."""
    server = patch_server(FakeServer([100], finish_at=5000))
    config = OmegaConf.create(
        {"actor_rollout_ref": {"rollout": {"response_length": RESPONSE_LENGTH, "prompt_length": 4, "name": "vllm"}}}
    )
    client = LLMServerClient(config=config, load_balancer_handle=None)
    out = await client.generate("s0", prompt_ids=list(range(10)), sampling_params={"temperature": 1.0})
    assert len(out.token_ids) == RESPONSE_LENGTH - 6
    assert server.calls[1][1]["max_tokens"] == RESPONSE_LENGTH - 6 - 100


@pytest.mark.asyncio
async def test_migration_after_natural_finish_point(patch_server):
    patch_server(FakeServer([100], finish_at=250))
    out = await _gen({"temperature": 1.0, "max_tokens": 800})
    assert out.token_ids == list(range(250)) and out.stop_reason == "completed"


# ---------------------------------------------------------------- load balancer


class _Remote:
    def __init__(self, fn):
        self._fn = fn

    def remote(self, *args, **kwargs):
        async def call():
            return self._fn(*args, **kwargs)

        return call()


class FakeHandle:
    """Server handle exposing get_migration_candidates / migrate_request like vLLMHttpServer."""

    def __init__(self, name: str):
        self.name = name
        self.running: dict[str, tuple[str, int]] = {}  # request_id -> (session_id, generated)
        self.migrated: list[str] = []
        self.get_migration_candidates = _Remote(self._cands)
        self.migrate_request = _Remote(self._migrate)

    def _cands(self, min_tokens, limit=4):
        c = [(rid, s, n) for rid, (s, n) in self.running.items() if n >= min_tokens]
        return sorted(c, key=lambda x: -x[2])[:limit]

    def _migrate(self, request_id):
        if request_id not in self.running:
            return False
        del self.running[request_id]
        self.migrated.append(request_id)
        return True


def _lb(n=3, **cfg):
    handles = {f"s{i}": FakeHandle(f"s{i}") for i in range(n)}
    lb = TailMigrationLoadBalancer(handles, {"load_cap": 4, "min_generated_tokens": 100, **cfg})
    return lb, handles


def _fill(lb, handles, server, sessions):
    """Pin and start ``sessions`` = [(session_id, generated)] on ``server``."""
    for sid, n in sessions:
        lb._request_id_to_server[sid] = server
        lb._inflight_requests[server] += 1
        handles[server].running["r-" + sid] = (sid, n)


@pytest.mark.asyncio
async def test_lb_moves_longest_request_from_busiest_to_idlest():
    lb, h = _lb()
    _fill(lb, h, "s0", [(f"a{i}", 50 * i) for i in range(7)])  # 7 in flight, longest a6=300
    _fill(lb, h, "s1", [("b0", 10), ("b1", 10), ("b2", 10), ("b3", 10)])  # at cap
    _fill(lb, h, "s2", [("c0", 10)])
    moves = await lb.rebalance_once()
    # s0/s2: 7/1 -> 6/2 -> 5/3 -> 4/4, longest first; then s0 is no longer above the cap
    assert h["s0"].migrated == ["r-a6", "r-a5", "r-a4"] and moves == 3
    assert lb._request_id_to_server["a6"] == "s2"
    loads = lb._effective_loads()
    assert loads == {"s0": 4, "s1": 4, "s2": 4}
    assert all(sid in lb._pending for sid in ("a6", "a5"))


@pytest.mark.asyncio
async def test_lb_respects_cap_gap_and_min_tokens():
    lb, h = _lb()
    _fill(lb, h, "s0", [(f"a{i}", 50) for i in range(6)])  # nobody has 100 tokens yet
    assert await lb.rebalance_once() == 0
    lb2, h2 = _lb()
    _fill(lb2, h2, "s0", [(f"a{i}", 500) for i in range(4)])  # at cap, not above
    assert await lb2.rebalance_once() == 0
    lb3, h3 = _lb(n=2)
    _fill(lb3, h3, "s0", [(f"a{i}", 500) for i in range(5)])
    _fill(lb3, h3, "s1", [(f"b{i}", 500) for i in range(4)])  # target not below cap
    assert await lb3.rebalance_once() == 0


@pytest.mark.asyncio
async def test_lb_pending_bookkeeping_through_release_and_reacquire():
    lb, h = _lb(n=2)
    _fill(lb, h, "s0", [(f"a{i}", 100 + i) for i in range(6)])
    assert await lb.rebalance_once() >= 1
    sid = "a5"
    p = lb._pending[sid]
    assert (p["src"], p["dst"]) == ("s0", "s1")
    before = lb._effective_loads()
    lb.release_server("s0", request_id=sid)  # the aborted generate returns
    assert lb._effective_loads() == before
    server_id, _ = lb.acquire_server(sid)  # the client continues
    assert server_id == "s1" and sid not in lb._pending
    assert lb._effective_loads() == before
    lb._task.cancel()


@pytest.mark.asyncio
async def test_lb_undoes_pin_when_request_already_finished():
    lb, h = _lb(n=2)
    _fill(lb, h, "s0", [(f"a{i}", 200) for i in range(6)])
    h["s0"].migrate_request = _Remote(lambda rid: False)
    assert await lb.rebalance_once() == 0
    assert lb._pending == {} and all(lb._request_id_to_server[f"a{i}"] == "s0" for i in range(6))


def test_lb_rejects_bouncing_config():
    with pytest.raises(ValueError):
        _lb(min_load_gap=1)


@pytest.mark.asyncio
async def test_lb_embeds_as_router_plugin():
    """Loaded from a router config, the balancer is a plain object inside the LLMServerManager actor: acquire,
    release and status are in-process calls, and the first acquire starts the rebalancing task on the loop."""
    from verl.workers.rollout.router import create_embedded_load_balancer

    lb = create_embedded_load_balancer(
        servers={"s0": "h0", "s1": "h1"},
        router_config={
            "router_class": "verl.workers.rollout.tail_migration_router.TailMigrationLoadBalancer",
            "load_cap": 4,
            "interval_s": 0.05,
        },
    )
    assert isinstance(lb, TailMigrationLoadBalancer) and lb.require_release_fields() == ["request_id"]
    sid0, h0 = lb.acquire_server("a")
    sid1, _ = lb.acquire_server("b")
    assert {sid0, sid1} == {"s0", "s1"} and h0 == {"s0": "h0", "s1": "h1"}[sid0]
    assert lb.acquire_server("a")[0] == sid0  # sticky
    lb.release_server(sid0, request_id="a")
    status = lb.get_status()
    assert status["total_inflight"] == 2 and status["num_migrations"] == 0
    assert lb._task is not None and not lb._task.done()
    lb._task.cancel()


@pytest.mark.asyncio
async def test_lb_skips_exhausted_source_and_still_targets_it():
    """A busy server without eligible requests is skipped as a source; the next busiest one is used, and a
    skipped server can still be a target."""
    lb, h = _lb(n=3)
    _fill(lb, h, "s0", [(f"a{i}", 10) for i in range(8)])  # busiest, nothing long enough
    _fill(lb, h, "s1", [(f"b{i}", 500) for i in range(6)])
    _fill(lb, h, "s2", [("c0", 10)])
    assert await lb.rebalance_once() == 2
    assert h["s1"].migrated == ["r-b0", "r-b1"] and h["s0"].migrated == []
    assert lb._effective_loads() == {"s0": 8, "s1": 4, "s2": 3}


@pytest.mark.asyncio
async def test_lb_migration_can_be_switched_off():
    lb, h = _lb(n=2)
    _fill(lb, h, "s0", [(f"a{i}", 500) for i in range(6)])
    lb.set_enabled(False)
    assert await lb.rebalance_once() == 0 and lb.get_status()["migration_enabled"] is False
    lb.set_enabled(True)
    assert await lb.rebalance_once() == 2


# ---------------------------------------------------------------- server side


def _server_stub(full_determinism: bool):
    from test_pd_contracts_on_cpu import SERVER, _load_functions

    methods = _load_functions(SERVER, ["get_migration_candidates", "migrate_request"], "vLLMHttpServer")
    stub = SimpleNamespace(
        config=SimpleNamespace(full_determinism=full_determinism),
        node_rank=0,
        # request_id -> [session_id, generated tokens, vLLM-internal request id]
        _migration_progress={"r0": ["s0", 50, "i0"], "r1": ["s1", 300, "i1"], "r2": ["s2", 200, None]},
        _migrating=set(),
    )
    return methods, stub


def test_server_lists_running_candidates_longest_first():
    methods, stub = _server_stub(full_determinism=False)
    # r0 is below min_tokens, r2 has not reached the engine yet
    assert methods.get_migration_candidates(stub, min_tokens=100) == [("r1", "s1", 300)]
    stub._migrating.add("r1")
    assert methods.get_migration_candidates(stub, min_tokens=10) == [("r0", "s0", 50)]


@pytest.mark.asyncio
async def test_server_never_migrates_under_full_determinism():
    methods, stub = _server_stub(full_determinism=True)
    assert methods.get_migration_candidates(stub, min_tokens=0) == []
    assert await methods.migrate_request(stub, "r1") is False
    assert stub._migrating == set()
