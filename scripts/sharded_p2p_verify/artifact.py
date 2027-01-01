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
"""Pure-stdlib versioned Transfer Plan artifact data model & JSON/gzip I/O.

Captures all 4 pure-metadata boundaries of ``sharded_p2p`` without tensor payloads:
  1. Trainer ``ExportGroup`` inputs (``all_rank_groups``)
  2. Global compiled ``StreamWindow``s (reader layouts + trainer ``pack_items`` & ``advance_groups``)
  3. Per-reader ``BoxSource`` demand & scatter-target storage descriptors
  4. Compiled per-reader ``ReadBatch`` / ``ReadPlan`` RDMA descriptors + protocol parameters

This module intentionally has ZERO ``torch`` or ``verl`` runtime imports so exported
``.plan.json[.gz]`` artifacts can be parsed, fingerprinted, and inspected anywhere.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.1.0"
_GZIP_MAGIC = b"\x1f\x8b"

EXPECTED_PLAN_CHECK_IDS: tuple[str, ...] = (
    "PLAN-SCHEMA",
    "PLAN-SCHED",
    "PLAN-SOURCE",
    "PLAN-PACK",
    "PLAN-READ",
    "PLAN-PROVENANCE",
    "PLAN-DEMAND",
    "PLAN-INSTALL",
)
EXPECTED_PLAN_CHECK_SET: frozenset[str] = frozenset(EXPECTED_PLAN_CHECK_IDS)

# Explicit, fail-closed PyTorch dtype byte-size table (no torch import required).
_DTYPE_ITEMSIZE: dict[str, int] = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "float8_e4m3fnuz": 1,
    "float8_e5m2fnuz": 1,
    "float8_e8m0fnu": 1,
    "float16": 2,
    "half": 2,
    "bfloat16": 2,
    "int16": 2,
    "short": 2,
    "uint16": 2,
    "float32": 4,
    "float": 4,
    "int32": 4,
    "int": 4,
    "uint32": 4,
    "float64": 8,
    "double": 8,
    "int64": 8,
    "long": 8,
    "uint64": 8,
    "complex64": 8,
    "cfloat": 8,
    "complex128": 16,
    "cdouble": 16,
}


def dtype_name(dt: Any) -> str:
    if isinstance(dt, str):
        return dt.removeprefix("torch.")
    return str(dt).removeprefix("torch.")


def dtype_itemsize(dt_name: Any) -> int:
    clean = dtype_name(dt_name)
    if clean in _DTYPE_ITEMSIZE:
        return _DTYPE_ITEMSIZE[clean]
    raise ValueError(f"Unknown dtype name: {dt_name!r}")


def _require_strict_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Field {field_name!r} must be an integer, got {type(val).__name__}: {val!r}")
    return int(val)


def compute_semantic_plan_id(
    *,
    bucket_size: int,
    layout_mode: str,
    align: int,
    num_buffers: int,
    recv_buffers: int,
    num_trainers: int,
    num_readers: int,
    all_rank_groups: list[list[dict[str, Any]]],
    windows: list[dict[str, Any]],
    readers: list[dict[str, Any]],
) -> str:
    """Compute a deterministic semantic fingerprint covering all 4 artifact boundaries + runtime config."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "bucket_size": int(bucket_size),
        "layout_mode": str(layout_mode),
        "align": int(align),
        "num_buffers": int(num_buffers),
        "recv_buffers": int(recv_buffers),
        "num_trainers": int(num_trainers),
        "num_readers": int(num_readers),
        "all_rank_groups": all_rank_groups,
        "windows": windows,
        "readers": [
            {
                "reader_rank": r.get("reader_rank"),
                "reader_index": r.get("reader_index"),
                "deterministic_order": r.get("deterministic_order", False),
                "demands": r.get("demands"),
                "scatter_targets": r.get("scatter_targets"),
                "per_window_batches": r.get("per_window_batches"),
            }
            for r in readers
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2b(raw, digest_size=16).hexdigest()


@dataclass
class TransferPlanArtifact:
    """Self-contained, JSON-serializable Transfer Plan bundle for offline verification."""

    scenario: str
    bucket_size: int
    layout_mode: str
    align: int
    num_buffers: int
    recv_buffers: int
    num_trainers: int
    num_readers: int
    all_rank_groups: list[list[dict[str, Any]]]
    windows: list[dict[str, Any]]
    readers: list[dict[str, Any]]
    wire_plan_id: str
    semantic_plan_id: str
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def recompute_semantic_plan_id(self) -> str:
        return compute_semantic_plan_id(
            bucket_size=self.bucket_size,
            layout_mode=self.layout_mode,
            align=self.align,
            num_buffers=self.num_buffers,
            recv_buffers=self.recv_buffers,
            num_trainers=self.num_trainers,
            num_readers=self.num_readers,
            all_rank_groups=self.all_rank_groups,
            windows=self.windows,
            readers=self.readers,
        )

    @classmethod
    def from_live_plan(cls, **kwargs: Any) -> TransferPlanArtifact:
        """Lazy delegate to ``capture.build_artifact_from_live_plan`` (keeps ``artifact.py`` stdlib-only)."""
        from .capture import build_artifact_from_live_plan

        return build_artifact_from_live_plan(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "scenario": self.scenario,
            "wire_plan_id": self.wire_plan_id,
            "semantic_plan_id": self.semantic_plan_id,
            "config": {
                "bucket_size": self.bucket_size,
                "layout_mode": self.layout_mode,
                "align": self.align,
                "num_buffers": self.num_buffers,
                "recv_buffers": self.recv_buffers,
                "num_trainers": self.num_trainers,
                "num_readers": self.num_readers,
            },
            "metadata": self.metadata,
            "all_rank_groups": self.all_rank_groups,
            "windows": self.windows,
            "readers": self.readers,
        }

    @classmethod
    def from_dict(cls, data: Any) -> TransferPlanArtifact:
        if not isinstance(data, dict):
            raise ValueError(f"TransferPlanArtifact JSON root must be an object, got {type(data).__name__}")
        cfg = data.get("config")
        if not isinstance(cfg, dict):
            raise ValueError("TransferPlanArtifact missing dict 'config'")
        for req_list in ("all_rank_groups", "windows", "readers"):
            if not isinstance(data.get(req_list), list):
                raise ValueError(f"TransferPlanArtifact missing list {req_list!r}")
        for req_str in ("schema_version", "scenario", "wire_plan_id", "semantic_plan_id"):
            if not isinstance(data.get(req_str), str):
                raise ValueError(f"TransferPlanArtifact missing string {req_str!r}")
        if not isinstance(cfg.get("layout_mode"), str):
            raise ValueError("TransferPlanArtifact config missing string 'layout_mode'")
        meta = data.get("metadata")
        if meta is not None and not isinstance(meta, dict):
            raise ValueError(f"TransferPlanArtifact 'metadata' must be an object, got {type(meta).__name__}")
        return cls(
            schema_version=str(data["schema_version"]),
            scenario=str(data["scenario"]),
            wire_plan_id=str(data["wire_plan_id"]),
            semantic_plan_id=str(data["semantic_plan_id"]),
            bucket_size=_require_strict_int(cfg.get("bucket_size"), "config.bucket_size"),
            layout_mode=str(cfg["layout_mode"]),
            align=_require_strict_int(cfg.get("align"), "config.align"),
            num_buffers=_require_strict_int(cfg.get("num_buffers"), "config.num_buffers"),
            recv_buffers=_require_strict_int(cfg.get("recv_buffers"), "config.recv_buffers"),
            num_trainers=_require_strict_int(cfg.get("num_trainers"), "config.num_trainers"),
            num_readers=_require_strict_int(cfg.get("num_readers"), "config.num_readers"),
            all_rank_groups=list(data["all_rank_groups"]),
            windows=list(data["windows"]),
            readers=list(data["readers"]),
            metadata=dict(meta or {}),
        )


def save_artifact(artifact: TransferPlanArtifact, path: str | Path, *, compress: bool = False) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    use_gzip = bool(compress or out.suffix == ".gz")
    payload = json.dumps(artifact.to_dict(), indent=None if use_gzip else 2).encode("utf-8")
    if use_gzip:
        with gzip.open(out, "wb") as f:
            f.write(payload)
    else:
        out.write_bytes(payload)
    return out


def load_raw_artifact_dict(path: str | Path) -> Any:
    """Read raw JSON payload from a plain or gzip-compressed artifact file (detected by magic bytes)."""
    p = Path(path)
    raw = p.read_bytes()
    if raw[:2] == _GZIP_MAGIC:
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))


def load_artifact(path: str | Path) -> TransferPlanArtifact:
    """Load a ``TransferPlanArtifact`` from JSON or gzip-compressed JSON (detected by magic bytes)."""
    return TransferPlanArtifact.from_dict(load_raw_artifact_dict(path))
