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
"""Framework-agnostic in-worker receiver for direct ShardedP2P weight sync.

Keeps zero dependency on rollout frameworks (vLLM / SGLang) so it runs inside
any model-owning GPU worker process and unit-tests cleanly on CPU.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any, Optional

import torch

from verl.checkpoint_engine.sharded_p2p_checkpoint_engine import (
    ShardedP2PCheckpointEngine,
    ShardedP2PWorkerMeta,
)

__all__ = ["ShardedP2PWeightReceiver"]


class ShardedP2PWeightReceiver:
    """In-worker persistent receiver driving ``ShardedP2PCheckpointEngine`` across sync steps.

    Owns the persistent ``ShardedP2PCheckpointEngine(is_master=False)`` instance, config key,
    self-addressed ``peer_id``, layout binding flag, and event loop. Rollout adapters delegate
    their control ops to this class and supply model-specific weight loading and layout hooks.
    """

    def __init__(self) -> None:
        self._engine: Optional[ShardedP2PCheckpointEngine] = None
        self._cfg_key: Optional[tuple[int, str]] = None
        self._peer_id: Optional[str] = None
        self._layout_bound: bool = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    @property
    def engine(self) -> Optional[ShardedP2PCheckpointEngine]:
        return self._engine

    def _event_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        return self._loop

    def prepare(
        self,
        bucket_size: int,
        engine_kwargs: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Lazily initialize (or rebuild on config change) the receiver engine and return wire metadata."""
        kwargs = dict(engine_kwargs or {})
        cfg_key = (int(bucket_size), json.dumps(kwargs, sort_keys=True, default=str))
        engine = self._engine
        if engine is not None and self._cfg_key == cfg_key:
            self._peer_id = None
        else:
            self._close_engine()
            engine = ShardedP2PCheckpointEngine(bucket_size=int(bucket_size), is_master=False, **kwargs)

        try:
            meta = engine.prepare()
            wire = meta.to_wire_dict()
            peer_id = meta.peer_id
        except BaseException as error:
            if engine is self._engine:
                raise
            try:
                engine.close()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise

        self._engine = engine
        self._cfg_key = cfg_key
        self._peer_id = peer_id
        return wire

    def init(
        self,
        world_size: int,
        num_trainers: int,
        peer_metas: list[dict[str, Any]],
        peer_rank_map: dict[str, int],
    ) -> None:
        """Connect the persistent receiver engine to trainer peers using self-addressed ``peer_id``."""
        if self._engine is None:
            raise RuntimeError("ShardedP2PWeightReceiver.init called before prepare")
        if self._peer_id not in peer_rank_map:
            raise KeyError(f"ShardedP2PWeightReceiver.init: local peer_id={self._peer_id!r} missing from peer_rank_map")
        peers = [ShardedP2PWorkerMeta.from_wire_dict(d) for d in peer_metas]
        self._engine.init_process_group(
            rank=int(peer_rank_map[self._peer_id]),
            world_size=int(world_size),
            role="rollout",
            num_trainers=int(num_trainers),
            peers=peers,
        )

    def bind_layout(self, get_layout: Optional[Callable[[], Any]]) -> None:
        """Bind rollout ownership layout once on the receiver engine (callable before reload tracking starts)."""
        ce = self._engine
        if (
            ce is not None
            and get_layout is not None
            and getattr(ce, "needs_rollout_layout", False)
            and not self._layout_bound
        ):
            layout = get_layout()
            if layout is not None:
                ce.set_rollout_layout(layout)
                self._layout_bound = True

    def dispatch_control_op(self, op: str, payload: dict[str, Any]) -> Any:
        """Dispatch framework-agnostic receiver control ops (``prepare``/``init``/``finalize``/``close``)."""
        if op == "prepare":
            return self.prepare(
                bucket_size=int(payload["bucket_size"]),
                engine_kwargs=payload.get("engine_kwargs"),
            )
        if op == "init":
            self.init(
                world_size=int(payload["world_size"]),
                num_trainers=int(payload["num_trainers"]),
                peer_metas=payload["peer_metas"],
                peer_rank_map=payload["peer_rank_map"],
            )
            return None
        if op == "finalize":
            self.finalize()
            return None
        if op == "close":
            self.close()
            return None
        raise ValueError(f"Unknown sharded_p2p control op: {op!r}")

    def apply(
        self,
        *,
        device: torch.device,
        on_bucket: Callable[[list[tuple[str, torch.Tensor]]], None],
        global_steps: Optional[int] = None,
        clone_device_views: bool = False,
    ) -> None:
        """Receive P2P weight buckets into the staging ring and hand each bucket to ``on_bucket``."""
        ce = self._engine
        if ce is None:
            raise RuntimeError("ShardedP2PWeightReceiver.apply called before prepare")
        clone_views = ce.device != "cpu" and clone_device_views

        def _handle_bucket(batch: list[tuple[str, torch.Tensor]]) -> None:
            if ce.device == "cpu" and device.type != "cpu":
                batch = [(name, tensor.to(device=device, non_blocking=True)) for name, tensor in batch]
            elif clone_views:
                batch = [(name, tensor.clone()) for name, tensor in batch]
            on_bucket(batch)

        self._event_loop().run_until_complete(ce.receive_buckets(global_steps, _handle_bucket))

    def finalize(self) -> None:
        """Quiesce in-flight transfers and release ephemeral staging pools after a sync step."""
        if self._engine is not None:
            self._engine.finalize()

    def _close_engine(self) -> None:
        try:
            if self._engine is not None:
                self._engine.close()
        finally:
            self._engine = None
            self._cfg_key = None
            self._peer_id = None
            self._layout_bound = False

    def close(self) -> None:
        """Release the receiver engine and persistent asyncio event loop."""
        engine_error = None
        try:
            self._close_engine()
        except BaseException as error:
            engine_error = error
            raise
        finally:
            loop, self._loop = self._loop, None
            if loop is not None:
                try:
                    if not loop.is_closed():
                        loop.close()
                except BaseException as loop_error:
                    if engine_error is not None:
                        raise engine_error from loop_error
                    raise
