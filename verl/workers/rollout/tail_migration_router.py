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
"""Load balancer that moves long-running requests off crowded replicas mid-generation.

In the tail of a synchronous rollout step most replicas have drained while a few still decode many requests,
and a request's per-step decode time grows with the number of requests batched with it. Every ``interval_s``
this balancer compares in-flight counts. While the busiest server has more than ``load_cap`` requests, the
least busy has fewer than ``load_cap`` and they differ by at least ``min_load_gap``, it migrates the request on
the busiest server that has generated the most tokens (at least ``min_generated_tokens``):

1. the session is re-pinned to the least busy server,
2. the busiest server aborts the request (``migrate_request``) and its ``generate`` returns the tokens generated
   so far with ``stop_reason="migrated"``,
3. the client re-submits prompt + generated tokens (``LLMServerClient._continue_migrated``), which lands on the
   new server; that server re-prefills the context and continues within the remaining token budget.

The KV cache is not transferred: the move costs one prefill of the request's current context on the target.
Sampling continues with a new vLLM request, so output-only penalties (presence / frequency) restart from the
migration point. Only the vLLM rollout server implements ``migrate_request``.

Enable with ``actor_rollout_ref.rollout.router_config_path`` pointing at a YAML file such as::

    router_class: verl.workers.rollout.tail_migration_router.TailMigrationLoadBalancer
    load_cap: 4               # e.g. the batch size below which the decode kernel stays on its fast path
    min_generated_tokens: 1024
    min_load_gap: 2
    interval_s: 0.5
    status_log_path: null     # optional JSONL file: per-server in-flight counts and migrations, every 10 s
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any

from verl.workers.rollout.router import DEFAULT_ROUTING_CACHE_SIZE, GlobalRequestLoadBalancer

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# A migration whose client has not re-acquired after this long is forgotten (e.g. its budget ran out).
_PENDING_TTL_S = 60.0


class TailMigrationLoadBalancer(GlobalRequestLoadBalancer):
    """Sticky-session + least-inflight routing, plus mid-generation migration of the longest-running request
    from overloaded to underloaded servers. Embedded in the LLMServerManager actor, whose event loop runs the
    rebalancing task; see the module docstring."""

    def __init__(self, servers: dict[str, Any], router_config: dict | None = None):
        super().__init__(servers=servers, max_cache_size=DEFAULT_ROUTING_CACHE_SIZE)
        cfg = dict(router_config or {})
        self._load_cap = int(cfg.get("load_cap", 4))
        self._min_generated_tokens = int(cfg.get("min_generated_tokens", 1024))
        self._min_load_gap = int(cfg.get("min_load_gap", 2))
        self._interval_s = float(cfg.get("interval_s", 0.5))
        self._max_moves_per_tick = int(cfg.get("max_moves_per_tick", 8))
        self._status_log_path = cfg.get("status_log_path")
        self._status_log_s = float(cfg.get("status_log_seconds", 10.0))
        self._last_status_log = 0.0
        if self._min_load_gap < 2:
            raise ValueError("min_load_gap must be >= 2, otherwise a migration can bounce back")
        # session_id -> {"src", "dst", "released", "t"}: migrations whose client has not re-acquired yet
        self._pending: dict[str, dict[str, Any]] = {}
        self._task: asyncio.Task | None = None
        self.num_migrations = 0
        self._enabled = bool(cfg.get("enabled", True))

    # ------------------------------------------------------------------ routing
    def acquire_server(self, request_id: str, **extra) -> tuple[str, Any]:
        if self._task is None:
            # the host actor calls this from its event loop; the first request starts the rebalancing task
            self._task = asyncio.get_running_loop().create_task(self._rebalance_loop())
        # The client of a migrated request re-acquires here; sticky routing sends it to the new server.
        self._pending.pop(request_id, None)
        return super().acquire_server(request_id)

    def release_server(self, server_id: str, request_id: str | None = None) -> None:
        pending = self._pending.get(request_id) if request_id is not None else None
        if pending is not None and pending["src"] == server_id:
            pending["released"] = True
        super().release_server(server_id, request_id)

    def require_release_fields(self) -> list[str]:
        return ["request_id"]

    def get_status(self) -> dict:
        status = super().get_status()
        status["num_migrations"] = self.num_migrations
        status["migration_enabled"] = self._enabled
        return status

    def set_enabled(self, enabled: bool) -> None:
        """Turn migration on or off at runtime (off: plain sticky + least-inflight routing), e.g. for A/B runs."""
        self._enabled = bool(enabled)

    # ------------------------------------------------------------------ migration
    def _effective_loads(self) -> dict[str, int]:
        """In-flight counts with pending migrations already applied."""
        loads = dict(self._inflight_requests)
        now = time.monotonic()
        for sid, p in list(self._pending.items()):
            if now - p["t"] > _PENDING_TTL_S:
                del self._pending[sid]
                continue
            if not p["released"] and p["src"] in loads:
                loads[p["src"]] -= 1
            if p["dst"] in loads:
                loads[p["dst"]] += 1
        return loads

    async def _rebalance_loop(self) -> None:
        while True:
            await asyncio.sleep(self._interval_s)
            try:
                await self.rebalance_once()
            except Exception:
                logger.warning("tail migration tick failed", exc_info=True)
            if self._status_log_path and time.monotonic() - self._last_status_log >= self._status_log_s:
                self._last_status_log = time.monotonic()
                record = {
                    "time": time.time(),
                    "inflight": dict(self._inflight_requests),
                    "num_migrations": self.num_migrations,
                    "pending": len(self._pending),
                }
                try:
                    with open(self._status_log_path, "a") as f:
                        f.write(json.dumps(record) + "\n")
                except OSError:
                    logger.warning("cannot write %s", self._status_log_path, exc_info=True)

    async def rebalance_once(self) -> int:
        """Run one rebalancing tick; returns the number of migrations started."""
        if not self._enabled:
            return 0
        moves = 0
        exhausted: set[str] = set()
        while moves < self._max_moves_per_tick:
            loads = self._effective_loads()
            sources = [sid for sid in loads if sid not in exhausted]
            if len(loads) < 2 or not sources:
                break
            hi = max(sources, key=loads.get)
            lo = min(loads, key=loads.get)
            if not (
                loads[hi] > self._load_cap
                and loads[lo] < self._load_cap
                and loads[hi] - loads[lo] >= self._min_load_gap
            ):
                break
            candidates = await self._servers[hi].get_migration_candidates.remote(self._min_generated_tokens)
            moved = False
            for request_id, session_id, generated in candidates:
                if session_id is None or session_id in self._pending:
                    continue
                if self._request_id_to_server.get(session_id) != hi:
                    continue
                # re-pin first so the client's re-acquire cannot race back to the busy server
                self._request_id_to_server[session_id] = lo
                self._pending[session_id] = {"src": hi, "dst": lo, "released": False, "t": time.monotonic()}
                if await self._servers[hi].migrate_request.remote(request_id):
                    self.num_migrations += 1
                    logger.info(
                        "tail migration #%d: %s -> %s after %d tokens (loads %d -> %d)",
                        self.num_migrations,
                        hi,
                        lo,
                        generated,
                        loads[hi],
                        loads[lo],
                    )
                    moves += 1
                    moved = True
                    break
                # the request finished in the meantime: undo
                self._pending.pop(session_id, None)
                self._request_id_to_server[session_id] = hi
            if not moved:
                exhausted.add(hi)
        return moves
