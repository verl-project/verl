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
"""In-worker rollout weight receiver for unified one-sided READ ``sharded_p2p``."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Sequence
from typing import Any, Optional

import torch

from .installer import BoxSource, WeightInstaller
from .puller import StreamPuller
from .transport import PUBLISH_MODES, reject_legacy_write_kwargs
from .wire import ShardedP2PTargetMeta, stream_plan_from_wire

__all__ = ["ShardedP2PWeightReceiver"]


class ShardedP2PWeightReceiver:
    """In-worker persistent receiver driving unified one-sided READ inside a rollout GPU worker.

    Framework-agnostic: owns ``StreamPuller``, cached ``BoxSource``, config key, and event loop.
    Rollout adapters (e.g. vLLM ``vLLMColocateWorkerExtension``) supply ``make_box_source`` and
    ``on_fallback`` callbacks inside their own reload context.
    """

    def __init__(self) -> None:
        self._puller: Optional[StreamPuller] = None
        self._cfg_key: Optional[tuple[int, str]] = None
        self._box_source: Optional[BoxSource] = None
        self._box_source_name: Optional[str] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    @property
    def puller(self) -> Optional[StreamPuller]:
        return self._puller

    def _event_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        return self._loop

    def prepare(
        self,
        bucket_size: int,
        engine_kwargs: Optional[dict[str, Any]] = None,
        *,
        reader_index: int = 0,
    ) -> dict[str, Any]:
        """Lazily initialize (or rebuild on config change) the initiator puller."""
        kwargs = dict(engine_kwargs or {})
        reject_legacy_write_kwargs(kwargs)
        box_source_pref = kwargs.pop("box_source", None)
        publish_mode = kwargs.pop("publish_mode", "stream")
        if publish_mode not in PUBLISH_MODES:
            raise ValueError(f"Unknown sharded_p2p publish_mode {publish_mode!r}, expected {PUBLISH_MODES}")
        if publish_mode == "snapshot":
            raise NotImplementedError("sharded_p2p publish_mode='snapshot' is not yet implemented")
        recv_buffers = int(kwargs.pop("recv_buffers", 2))
        max_concurrent_reads = int(kwargs.pop("max_concurrent_reads", 0))
        nested_p2p_opts = kwargs.pop("p2p_options", None)
        if isinstance(nested_p2p_opts, dict):
            kwargs.update(nested_p2p_opts)
        kwargs.pop("layout_mode", None)
        kwargs.pop("num_buffers", None)

        cfg_key = (
            int(bucket_size),
            json.dumps(
                {"recv_buffers": recv_buffers, "max_concurrent_reads": max_concurrent_reads, **kwargs},
                sort_keys=True,
                default=str,
            ),
        )
        if self._puller is None or self._cfg_key != cfg_key:
            if self._puller is not None:
                self._puller.close()
            self._puller = StreamPuller(
                bucket_size=int(bucket_size),
                reader_index=int(reader_index),
                device=kwargs.pop("device", "auto"),
                p2p_backend=kwargs.pop("p2p_backend", "auto"),
                recv_buffers=recv_buffers,
                ephemeral_buffers=bool(kwargs.pop("ephemeral_buffers", False)),
                timeout=float(kwargs.pop("timeout", 300.0)),
                max_concurrent_reads=max_concurrent_reads,
                p2p_options=kwargs,
            )
            self._cfg_key = cfg_key
            self._box_source = None
        if box_source_pref != self._box_source_name:
            self._box_source_name = box_source_pref
            self._box_source = None
        return self._puller.prepare()

    def init(
        self,
        target_metas: Sequence[dict[str, Any]],
        stream_plan: Optional[dict[str, Any]] = None,
        *,
        peer_rank_map: Optional[dict[str, int]] = None,
        num_readers: Optional[int] = None,
        plan_id: Optional[str] = None,
        active_only: bool = False,
    ) -> dict[str, Any]:
        """Connect the persistent initiator to publishing trainer targets and store window layouts."""
        if self._puller is None:
            raise RuntimeError("ShardedP2PWeightReceiver.init called before prepare")
        targets = [ShardedP2PTargetMeta.from_wire_dict(d) for d in target_metas]
        resolved_plan_id = plan_id
        if resolved_plan_id is None and isinstance(stream_plan, dict) and "plan_id" in stream_plan:
            resolved_plan_id = str(stream_plan["plan_id"])
        windows = stream_plan_from_wire(stream_plan) if stream_plan is not None else None
        reader_idx = None
        if peer_rank_map is not None and self._puller.peer_id in peer_rank_map:
            reader_idx = int(peer_rank_map[self._puller.peer_id])
        resolved_num_readers = (
            int(num_readers)
            if num_readers is not None
            else (len(peer_rank_map) if peer_rank_map is not None else None)
        )
        if self._puller.connect_targets(
            targets,
            windows,
            reader_index=reader_idx,
            num_readers=resolved_num_readers,
            plan_id=resolved_plan_id,
            active_only=active_only,
        ):
            self._box_source = None
        return {"active_publishers": self._puller.active_publishers}

    def dispatch_control_op(self, op: str, payload: dict[str, Any]) -> Any:
        if op == "prepare":
            return self.prepare(
                bucket_size=int(payload["bucket_size"]),
                engine_kwargs=payload.get("engine_kwargs"),
                reader_index=int(payload.get("reader_index", 0)),
            )
        if op == "init":
            return self.init(
                target_metas=payload["target_metas"],
                stream_plan=payload.get("stream_plan"),
                peer_rank_map=payload.get("peer_rank_map"),
                num_readers=payload.get("num_readers"),
                plan_id=payload.get("plan_id"),
                active_only=bool(payload.get("active_only", False)),
            )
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
        device: torch.device | str,
        on_fallback: Callable[[list[tuple[str, torch.Tensor]]], None],
        make_box_source: Optional[
            Callable[[dict[str, tuple[int, ...]], dict[str, torch.dtype], Optional[str]], BoxSource]
        ] = None,
        session_id: int = 0,
        clone_device_views: bool = False,
        on_seen_names: Optional[Callable[[set[str]], None]] = None,
    ) -> dict[str, Any]:
        """Pull all stream windows via one-sided READ and install them into live model weights."""
        if self._puller is None:
            raise RuntimeError("ShardedP2PWeightReceiver.apply called before prepare")

        if self._box_source is not None and not self._box_source.refresh():
            self._box_source = None

        if self._box_source is None:
            if make_box_source is not None:
                metas = self._puller.tensor_metas()
                shapes = {name: shape for name, (shape, _) in metas.items()}
                dtypes = {name: dtype for name, (_, dtype) in metas.items()}
                self._box_source = make_box_source(shapes, dtypes, self._box_source_name)
            else:
                self._box_source = BoxSource()
            self._puller.invalidate_compiled_batches()

        installer = WeightInstaller(
            self._box_source,
            device=device,
            on_fallback=on_fallback,
            clone_device_views=clone_device_views,
        )
        metrics = self._event_loop().run_until_complete(
            self._puller.pull_stream(
                session_id=int(session_id),
                installer=installer,
                box_source=self._box_source,
            )
        )
        if on_seen_names is not None:
            on_seen_names(installer.seen_names)
        return metrics

    def finalize(self) -> None:
        if self._puller is not None:
            self._puller.finalize()

    def close(self) -> None:
        if self._puller is not None:
            try:
                self._puller.close()
            finally:
                self._puller = None
                self._cfg_key = None
                self._box_source = None
        if self._loop is not None:
            try:
                if not self._loop.is_closed():
                    self._loop.close()
            finally:
                self._loop = None
