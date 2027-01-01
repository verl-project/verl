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
"""Single-pass plan synthesis runner & bounded matrix expansion (synthesis only — no verdict gating)."""

from __future__ import annotations

import itertools
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from verl.checkpoint_engine.sharded_p2p.layout import MODES

from ..artifact import TransferPlanArtifact, dtype_itemsize, save_artifact
from ..capture import compile_and_capture_plan
from .builders import build_rollout_demands_and_targets, build_trainer_export_groups
from .config import LogicalTensorSpec, PlanGenConfig, RolloutTopology, TrainerTopology, config_from_dict
from .topology import (
    build_logical_inventory,
    resolve_rollout_topology,
    resolve_trainer_topology,
    verify_inventory_completeness,
)

_SAFE_SCENARIO_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class _ResolvedSynthesis:
    trainer_topology: TrainerTopology
    rollout_topology: RolloutTopology
    inventory: list[LogicalTensorSpec]
    estimate: dict[str, Any]


def _validate_scenario_filename(scenario: str) -> None:
    if not scenario or scenario in (".", "..") or not _SAFE_SCENARIO_RE.match(scenario):
        raise ValueError(
            f"Invalid scenario name {scenario!r} for output filename; "
            f"allowed characters are [A-Za-z0-9._-] (no path separators or '..')."
        )


def _validate_backend_divisibility(cfg: PlanGenConfig, ttopo: TrainerTopology) -> None:
    """Validate backend-specific model/topology divisibility constraints (shared by dry-run & compile)."""
    model = cfg.model
    if ttopo.backend == "megatron":
        if ttopo.tp > 1:
            if model.num_heads % ttopo.tp != 0:
                raise ValueError(f"Megatron num_heads={model.num_heads} not divisible by train_tp={ttopo.tp}")
            if model.num_kv_heads >= ttopo.tp and model.num_kv_heads % ttopo.tp != 0:
                raise ValueError(f"Megatron num_kv_heads={model.num_kv_heads} not divisible by train_tp={ttopo.tp}")
            if model.num_kv_heads < ttopo.tp and ttopo.tp % model.num_kv_heads != 0:
                raise ValueError(f"Megatron GQA requires train_tp={ttopo.tp} divisible by num_kv_heads={model.num_kv_heads}")
            if model.intermediate_size % ttopo.tp != 0:
                raise ValueError(f"Megatron intermediate_size={model.intermediate_size} not divisible by train_tp={ttopo.tp}")
            if model.vocab_size % ttopo.tp != 0:
                raise ValueError(f"Megatron vocab_size={model.vocab_size} not divisible by train_tp={ttopo.tp}")
        if ttopo.etp > 1 and model.num_experts > 0 and model.moe_intermediate_size % ttopo.etp != 0:
            raise ValueError(
                f"Megatron moe_intermediate_size={model.moe_intermediate_size} not divisible by train_etp={ttopo.etp}"
            )


def _resolve_synthesis(cfg: PlanGenConfig) -> _ResolvedSynthesis:
    """Resolve trainer/rollout topologies, logical inventory, and heuristic footprint ONCE."""
    cfg.model.validate()
    if cfg.layout_mode not in MODES:
        raise ValueError(f"layout_mode must be one of {MODES}, got {cfg.layout_mode!r}")
    if cfg.bucket_bytes < 64:
        raise ValueError(f"bucket_bytes must be >= 64, got {cfg.bucket_bytes}")
    if isinstance(cfg.align, bool) or not isinstance(cfg.align, int) or cfg.align < 1:
        raise ValueError(f"align must be a positive integer >= 1, got {cfg.align!r}")
    if cfg.num_buffers < 1 or cfg.recv_buffers < 1:
        raise ValueError("num_buffers and recv_buffers must be >= 1")
    if cfg.max_shards < 1 or cfg.max_targets < 1:
        raise ValueError("max_shards and max_targets must be >= 1")

    ttopo = resolve_trainer_topology(cfg)
    _validate_backend_divisibility(cfg, ttopo)
    rtopo = resolve_rollout_topology(cfg)
    inv = build_logical_inventory(cfg.model)

    total_model_bytes = sum(
        (math.prod(t.global_shape) if t.global_shape else 1) * dtype_itemsize(t.dtype)
        for t in inv
    )
    # Heuristic pre-compile estimate (actual materialized counts are ALSO enforced after building).
    est_shards = len(inv) * max(1, ttopo.tp if ttopo.backend == "megatron" else ttopo.fsdp)
    if cfg.emit_replicas:
        rep_mult = max(1, ttopo.dp if ttopo.backend == "megatron" else ttopo.dp_replicate)
        est_shards *= rep_mult
    est_targets = len(inv) * rtopo.world_size

    estimate = {
        "scenario": cfg.scenario,
        "model": cfg.model.name,
        "train_backend": ttopo.backend,
        "num_trainers": ttopo.world_size,
        "num_readers": rtopo.world_size,
        "trainer_mesh": {
            "tp": ttopo.tp,
            "pp": ttopo.pp,
            "cp": ttopo.cp,
            "dp": ttopo.dp,
            "vpp": ttopo.vpp,
            "ep": ttopo.ep,
            "etp": ttopo.etp,
            "edp": ttopo.edp,
            "fsdp": ttopo.fsdp,
            "ulysses": ttopo.ulysses,
        },
        "rollout_mesh": {
            "replicas": rtopo.replicas,
            "tp": rtopo.tp,
            "pp": rtopo.pp,
            "dp": rtopo.dp,
            "ep": rtopo.ep,
            "ep_layout": rtopo.ep_layout,
            "demand": rtopo.demand,
            "merged_qkv": rtopo.merged_qkv,
            "strided_gate_up": rtopo.strided_gate_up,
        },
        "logical_tensors": len(inv),
        "total_model_bytes": total_model_bytes,
        "estimated_trainer_shards": est_shards,
        "estimated_reader_targets": est_targets,
        "bucket_bytes": cfg.bucket_bytes,
        "layout_mode": cfg.layout_mode,
        "align": cfg.align,
        "num_buffers": cfg.num_buffers,
        "recv_buffers": cfg.recv_buffers,
        "guards": {"max_shards": cfg.max_shards, "max_targets": cfg.max_targets},
    }
    return _ResolvedSynthesis(
        trainer_topology=ttopo,
        rollout_topology=rtopo,
        inventory=inv,
        estimate=estimate,
    )


def estimate_plan_footprint(cfg: PlanGenConfig) -> dict[str, Any]:
    """Dry-run estimator: resolves topologies + authoritative inventory without compiling or serializing."""
    return _resolve_synthesis(cfg).estimate


def generate_plan(
    cfg: PlanGenConfig,
    *,
    out_path: Optional[str | Path] = None,
) -> tuple[TransferPlanArtifact, dict[str, Any]]:
    """Synthesize and compile a concrete ``TransferPlanArtifact`` via production planners.

    This function ONLY synthesizes and optionally saves the artifact; certification is performed
    exclusively through ``verdict.verify_artifact`` / ``verdict.verify_saved_artifact_roundtrip``.
    """
    t0 = time.perf_counter()
    resolved = _resolve_synthesis(cfg)
    est = resolved.estimate

    if est["estimated_reader_targets"] > cfg.max_targets:
        raise ValueError(
            f"Estimated reader targets ({est['estimated_reader_targets']:,}) exceeds --max-targets={cfg.max_targets:,}. "
            f"Use --dry-run to inspect footprint or raise --max-targets explicitly."
        )
    if est["estimated_trainer_shards"] > cfg.max_shards:
        raise ValueError(
            f"Estimated trainer shards ({est['estimated_trainer_shards']:,}) exceeds --max-shards={cfg.max_shards:,}. "
            f"Use --dry-run to inspect footprint or raise --max-shards explicitly."
        )

    ttopo = resolved.trainer_topology
    rtopo = resolved.rollout_topology
    inv = resolved.inventory

    all_rank_groups = build_trainer_export_groups(cfg, inv, ttopo)
    actual_shards = sum(len(grp.metas) for rg in all_rank_groups for grp in rg)
    if actual_shards > cfg.max_shards:
        raise ValueError(
            f"Actual materialized trainer shards ({actual_shards:,}) exceeds --max-shards={cfg.max_shards:,}."
        )

    reader_boxes, reader_targets, reader_names = build_rollout_demands_and_targets(cfg, inv, rtopo)
    actual_targets = sum(len(tlist) for rt in reader_targets for tlist in rt.values())
    if actual_targets > cfg.max_targets:
        raise ValueError(
            f"Actual materialized reader scatter targets ({actual_targets:,}) exceeds --max-targets={cfg.max_targets:,}."
        )

    inv_check = verify_inventory_completeness(inv, all_rank_groups, reader_boxes, cfg.model)

    metadata = {
        "generator": "scripts.sharded_p2p_verify.synthesis",
        "scope_note": (
            "Synthetic post-export HF shard metadata & virtual scatter storage geometry "
            "compiled by real production sharded_p2p planners (not native Megatron/VeOmni/vLLM hooks)."
        ),
        "model_spec": asdict(cfg.model),
        "trainer_topology": {k: v for k, v in asdict(ttopo).items() if k != "rank_table"},
        "rollout_topology": {k: v for k, v in asdict(rtopo).items() if k != "rank_table"},
        "trainer_rank_table": ttopo.rank_table,
        "rollout_rank_table": rtopo.rank_table,
        "inventory_check": inv_check,
    }

    artifact, _windows, _batches = compile_and_capture_plan(
        scenario=cfg.scenario,
        all_rank_groups=all_rank_groups,
        reader_boxes=reader_boxes,
        reader_scatter_targets=reader_targets,
        reader_box_source_names=reader_names,
        bucket_size=cfg.bucket_bytes,
        layout_mode=cfg.layout_mode,
        align=cfg.align,
        num_buffers=cfg.num_buffers,
        recv_buffers=cfg.recv_buffers,
        deterministic_order=cfg.deterministic_order,
        metadata=metadata,
    )

    saved_path: Optional[str] = None
    if out_path is not None:
        saved_path = str(save_artifact(artifact, out_path))

    total_batches = sum(len(wb) for r in artifact.readers for wb in r["per_window_batches"])
    total_desc_bytes = sum(
        int(p["nbytes"])
        for r in artifact.readers
        for wb in r["per_window_batches"]
        for b in wb
        for p in b["plans"]
    )
    peak_slab = max(
        (int(lay["total_bytes"]) for w in artifact.windows for lay in w["layouts"]),
        default=0,
    )
    action_totals = {"scatter": 0, "whole": 0, "skip": 0}
    for r in artifact.readers:
        act = r.get("action_summary", {})
        for k in action_totals:
            action_totals[k] += int(act.get(k, 0))

    summary: dict[str, Any] = {
        "scenario": artifact.scenario,
        "num_trainers": artifact.num_trainers,
        "num_readers": artifact.num_readers,
        "num_windows": len(artifact.windows),
        "total_read_batches": total_batches,
        "total_descriptor_bytes": total_desc_bytes,
        "peak_slab_bytes": peak_slab,
        "peak_slab_utilization": round(peak_slab / cfg.bucket_bytes, 4) if cfg.bucket_bytes else 0.0,
        "action_totals": action_totals,
        "actual_trainer_shards": actual_shards,
        "actual_reader_targets": actual_targets,
        "inventory_check": inv_check,
        "wire_plan_id": artifact.wire_plan_id,
        "semantic_plan_id": artifact.semantic_plan_id,
        "artifact_path": saved_path,
        "compile_wall_time_s": round(time.perf_counter() - t0, 4),
    }
    return artifact, summary


def expand_matrix_configs(
    matrix_path: str | Path,
    *,
    max_cases: int = 256,
    validate_filenames: bool = False,
) -> list[PlanGenConfig]:
    """Expand a matrix JSON file into validated ``PlanGenConfig``s with pre-expansion cardinality bounds."""
    if max_cases < 1:
        raise ValueError(f"max_cases must be >= 1, got {max_cases}")
    raw = json.loads(Path(matrix_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Matrix file must be a JSON object")

    defaults = raw.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise ValueError("Matrix 'defaults' must be a JSON object")

    explicit_cases = raw.get("cases")
    if explicit_cases is not None and not isinstance(explicit_cases, list):
        raise ValueError("Matrix 'cases' must be a JSON list")
    grid = raw.get("grid")
    if grid is not None and not isinstance(grid, dict):
        raise ValueError("Matrix 'grid' must be a JSON object")

    n_explicit = len(explicit_cases) if explicit_cases is not None else 0
    n_grid = 0
    grid_keys: list[str] = []
    grid_vals: list[list[Any]] = []
    if grid:
        grid_keys = sorted(grid.keys())
        for k in grid_keys:
            v = grid[k]
            if not isinstance(v, list) or len(v) == 0:
                raise ValueError(f"Matrix grid entry {k!r} must be a non-empty JSON list")
            grid_vals.append(v)
        n_grid = math.prod(len(v) for v in grid_vals)

    total_expected = n_explicit + n_grid
    if total_expected == 0:
        raise ValueError("Matrix file must contain non-empty 'cases' and/or 'grid'")
    if total_expected > max_cases:
        raise ValueError(
            f"Matrix expands to {total_expected:,} cases (cases={n_explicit}, grid={n_grid}), "
            f"exceeding max_cases={max_cases}."
        )

    cases_raw: list[dict[str, Any]] = []
    if explicit_cases:
        for idx, c in enumerate(explicit_cases):
            if not isinstance(c, dict):
                raise ValueError(f"Matrix cases[{idx}] must be a JSON object")
            merged = {**defaults, **c}
            merged.setdefault("scenario", f"case_{idx:03d}")
            cases_raw.append(merged)
    if grid_keys:
        for idx, combo in enumerate(itertools.product(*grid_vals)):
            merged = dict(defaults)
            for k, v in zip(grid_keys, combo, strict=True):
                merged[k] = v
            merged.setdefault(
                "scenario",
                f"grid_{idx:03d}_" + "_".join(f"{k}{v}" for k, v in zip(grid_keys, combo, strict=True)),
            )
            cases_raw.append(merged)

    configs: list[PlanGenConfig] = []
    seen_scenarios: set[str] = set()
    for c_dict in cases_raw:
        cfg = config_from_dict(c_dict)
        if cfg.scenario in seen_scenarios:
            raise ValueError(
                f"Duplicate scenario name {cfg.scenario!r} in matrix {matrix_path}; "
                f"every matrix case must have a unique scenario name to prevent output collisions."
            )
        seen_scenarios.add(cfg.scenario)
        if validate_filenames:
            _validate_scenario_filename(cfg.scenario)
        configs.append(cfg)
    return configs
