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
"""Thin control-plane base class for rollout HTTP server actors.

Intentionally pure Python (zero inference-engine imports, no ``@ray.remote``
decorator on the base class): concrete backends wrap their subclass with
``ray.remote(...)`` in their ``RolloutReplica`` while inheriting a single
control-plane contract for ``CheckpointEngineManager``.

Engine-specific launch, generation, metrics, and transport internals stay on
the concrete server subclasses; cross-engine pool lifecycle ordering stays on
``RolloutReplica`` / ``LLMServerManager``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

_SHARDED_P2P_OPS = frozenset({"prepare", "init", "apply", "finalize", "close"})


class BaseRolloutHttpServer(ABC):
    """Shared control-plane contract for rollout HTTP servers."""

    # Class-level immutable defaults keep ``object.__new__(SubServer)`` unit tests safe.
    node_rank: int = 0
    global_steps: Optional[int] = None

    def __init__(self, *, node_rank: int = 0) -> None:
        self.node_rank = node_rank
        self.global_steps = None

    async def set_global_steps(self, global_steps: int) -> None:
        """Record the global training step corresponding to the loaded model weights."""
        self.global_steps = global_steps

    async def get_telemetry_snapshot(self) -> Optional[dict[str, Any]]:
        """Return live KV-cache and scheduler queue metrics, or ``None`` if unsupported/unavailable.

        Backends with live engine gauges override this hook to return a handle-free scalar
        mapping (``kv_cache_usage``, ``num_waiting_requests``, ``num_running_requests``, plus
        optional token-load / cache-hit fields). Backends without live telemetry or actors
        running with stats disabled return ``None`` cleanly.
        """
        return None

    async def sharded_p2p_rpc(
        self,
        op: str,
        payload: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any] | None]:
        """Validate op and dispatch a direct sharded_p2p RPC to model-owning workers."""
        if self.node_rank != 0:
            return []
        if op not in _SHARDED_P2P_OPS:
            raise ValueError(f"Unsupported sharded_p2p_rpc op={op!r}; expected one of {sorted(_SHARDED_P2P_OPS)}")
        return await self._dispatch_sharded_p2p(op, dict(payload or {}))

    async def _dispatch_sharded_p2p(
        self,
        op: str,
        payload: dict[str, Any],
    ) -> list[dict[str, Any] | None]:
        """Backend-specific fan-out to every model-owning worker of this replica."""
        raise NotImplementedError(f"{type(self).__name__} does not implement _dispatch_sharded_p2p")

    @abstractmethod
    async def resume_weights(self) -> None:
        """Colocate Phase-1 wake-up: restore model weight buffers while keeping KV cache asleep."""

    @abstractmethod
    async def clear_kv_cache(self) -> None:
        """Invalidate prefix/KV caches after weights change; raise on backend failure."""

    @abstractmethod
    async def release_kv_cache(self) -> None:
        """Release KV cache GPU memory before a standalone weight sync."""

    @abstractmethod
    async def resume_kv_cache(self) -> None:
        """Restore KV cache GPU memory after a weight sync."""

    @abstractmethod
    async def abort_all_requests(self, *, reject_request: bool = False) -> Any:
        """Abort in-flight requests and close request admission."""

    @abstractmethod
    async def resume_generation(self) -> None:
        """Resume generation after abort_all_requests."""
