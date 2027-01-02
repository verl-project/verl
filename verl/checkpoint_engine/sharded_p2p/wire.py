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
"""Wire metadata and serialization helpers for unified one-sided READ ``sharded_p2p``."""

from __future__ import annotations

import hashlib
import json
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional

import torch

from verl.plugin.platform.p2p import RemoteRegion

from .layout import Segment, SlabLayout, StreamWindow

__all__ = [
    "ShardedP2PTargetMeta",
    "compress_stream_plan_wire",
    "layout_from_wire",
    "layout_to_wire",
    "stream_plan_from_wire",
    "stream_plan_to_wire",
]


def _dtype_to_str(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _dtype_from_str(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unknown torch.dtype name on wire: {name!r}")
    return dtype


def layout_to_wire(layout: SlabLayout) -> dict[str, Any]:
    """Serialize a :class:`SlabLayout` to msgpack/JSON-safe primitives."""
    rows: list[list[Any]] = []
    for seg in layout.segments:
        row: list[Any] = [
            seg.name,
            list(seg.global_shape),
            _dtype_to_str(seg.dtype),
            list(seg.offset),
            list(seg.shape),
            int(seg.start),
            bool(seg.transposed),
        ]
        if not seg.unstack_moe:
            row.append(False)
        rows.append(row)
    return {
        "mode": layout.mode,
        "total_bytes": int(layout.total_bytes),
        "segments": rows,
    }


def layout_from_wire(data: dict[str, Any]) -> SlabLayout:
    """Deserialize a :class:`SlabLayout` from wire primitives."""
    segments = tuple(
        Segment(
            name=str(row[0]),
            global_shape=tuple(int(x) for x in row[1]),
            dtype=_dtype_from_str(str(row[2])),
            offset=tuple(int(x) for x in row[3]),
            shape=tuple(int(x) for x in row[4]),
            start=int(row[5]),
            transposed=bool(row[6]),
            unstack_moe=bool(row[7]) if len(row) > 7 else True,
        )
        for row in data["segments"]
    )
    return SlabLayout(
        mode=str(data["mode"]),
        total_bytes=int(data["total_bytes"]),
        segments=segments,
    )


def stream_plan_to_wire(windows: Sequence[StreamWindow]) -> dict[str, Any]:
    """Serialize reader-facing window layouts (no trainer PackItems) to msgpack-safe primitives."""
    return {
        "windows": [
            {
                "window_id": int(w.window_id),
                "layouts": [layout_to_wire(layout) for layout in w.layouts],
            }
            for w in windows
        ]
    }


def compress_stream_plan_wire(wire_plan: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return ``(plan_id, compressed_wire_dict)`` for compact RPC broadcast and steady-state caching."""
    if wire_plan.get("encoding") == "json+zlib" and "plan_id" in wire_plan:
        return str(wire_plan["plan_id"]), wire_plan
    raw = json.dumps(wire_plan, separators=(",", ":")).encode("utf-8")
    plan_id = hashlib.blake2b(raw, digest_size=16).hexdigest()
    compressed = zlib.compress(raw, level=1)
    return plan_id, {"plan_id": plan_id, "encoding": "json+zlib", "data": compressed}


def stream_plan_from_wire(data: dict[str, Any]) -> list[tuple[int, tuple[SlabLayout, ...]]]:
    """Deserialize reader-facing window layouts (supports plain dicts and ``json+zlib`` blobs)."""
    if data.get("encoding") == "json+zlib":
        data = json.loads(zlib.decompress(data["data"]))
    return [
        (int(entry["window_id"]), tuple(layout_from_wire(item) for item in entry["layouts"]))
        for entry in data["windows"]
    ]


@dataclass(frozen=True)
class ShardedP2PTargetMeta:
    """Metadata advertised by one trainer target to rollout initiators."""

    rank: int
    peer_id: str
    p2p_info: bytes
    regions: list[RemoteRegion]
    zmq_addr: str
    bucket_size: int
    num_buffers: int
    publish_mode: str = "stream"
    cached_plan_id: Optional[str] = None
    locality: Optional[dict[str, Any]] = None
    dp_replica_rank: Optional[int] = None

    def to_wire_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "rank": int(self.rank),
            "peer_id": self.peer_id,
            "p2p_info": bytes(self.p2p_info),
            "regions": [
                {
                    "peer": r.peer,
                    "addr": int(r.addr),
                    "nbytes": int(r.nbytes),
                    "kind": r.kind,
                    "dev_id": int(r.dev_id),
                }
                for r in self.regions
            ],
            "zmq_addr": self.zmq_addr,
            "bucket_size": int(self.bucket_size),
            "num_buffers": int(self.num_buffers),
            "publish_mode": self.publish_mode,
            "cached_plan_id": self.cached_plan_id,
        }
        if self.locality is not None:
            out["locality"] = dict(self.locality)
        if self.dp_replica_rank is not None:
            out["dp_replica_rank"] = int(self.dp_replica_rank)
        return out

    @classmethod
    def from_wire_dict(cls, data: dict[str, Any]) -> ShardedP2PTargetMeta:
        raw_plan_id = data.get("cached_plan_id")
        raw_locality = data.get("locality")
        raw_dp_rank = data.get("dp_replica_rank")
        return cls(
            rank=int(data["rank"]),
            peer_id=str(data["peer_id"]),
            p2p_info=bytes(data["p2p_info"]),
            regions=[
                RemoteRegion(
                    peer=str(r["peer"]),
                    addr=int(r["addr"]),
                    nbytes=int(r["nbytes"]),
                    kind=str(r["kind"]),
                    dev_id=int(r.get("dev_id", 0)),
                )
                for r in data["regions"]
            ],
            zmq_addr=str(data.get("zmq_addr", "")),
            bucket_size=int(data["bucket_size"]),
            num_buffers=int(data["num_buffers"]),
            publish_mode=str(data.get("publish_mode", "stream")),
            cached_plan_id=None if raw_plan_id is None else str(raw_plan_id),
            locality=dict(raw_locality) if isinstance(raw_locality, dict) else None,
            dp_replica_rank=None if raw_dp_rank is None else int(raw_dp_rank),
        )
