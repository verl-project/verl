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
"""Synthetic Trainer ExportGroup generation & Rollout virtual scatter storage/demand builders."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import torch

from verl.checkpoint_engine.sharded_p2p.layout import SKIP, WHOLE
from verl.workers.engine.hf_shard import ExportGroup, HFShardMeta

from ..artifact import dtype_itemsize
from .config import LogicalTensorSpec, PlanGenConfig, RolloutTopology, TrainerTopology
from .topology import _split_range


def _scale_row_interval(r0: int, nr: int, block_r: int) -> tuple[int, int]:
    """Exact cross-boundary scale-row owner interval (sharded_quant.py:254-291):
    a shard owns block row b iff b*block_r lies in [r0, r0+nr)."""
    lo = (r0 + block_r - 1) // block_r
    hi = (r0 + nr + block_r - 1) // block_r
    return lo, hi


def build_trainer_export_groups(
    cfg: PlanGenConfig,
    inventory: Sequence[LogicalTensorSpec],
    topo: TrainerTopology,
) -> list[list[ExportGroup]]:
    M = topo.world_size
    model = cfg.model
    groups: list[list[ExportGroup]] = [[] for _ in range(M)]
    by_name = {t.name: t for t in inventory}

    if topo.backend == "megatron":
        # Validate Megatron divisibility against TP/ETP
        if topo.tp > 1:
            if model.num_heads % topo.tp != 0:
                raise ValueError(f"Megatron num_heads={model.num_heads} not divisible by train_tp={topo.tp}")
            if model.num_kv_heads >= topo.tp and model.num_kv_heads % topo.tp != 0:
                raise ValueError(f"Megatron num_kv_heads={model.num_kv_heads} not divisible by train_tp={topo.tp}")
            if model.num_kv_heads < topo.tp and topo.tp % model.num_kv_heads != 0:
                raise ValueError(f"Megatron GQA requires train_tp={topo.tp} divisible by num_kv_heads={model.num_kv_heads}")
            if model.intermediate_size % topo.tp != 0:
                raise ValueError(f"Megatron intermediate_size={model.intermediate_size} not divisible by train_tp={topo.tp}")
            if model.vocab_size % topo.tp != 0:
                raise ValueError(f"Megatron vocab_size={model.vocab_size} not divisible by train_tp={topo.tp}")
        if topo.etp > 1 and model.num_experts > 0 and model.moe_intermediate_size % topo.etp != 0:
            raise ValueError(
                f"Megatron moe_intermediate_size={model.moe_intermediate_size} not divisible by train_etp={topo.etp}"
            )

        # Map layer -> pp stage
        layer_to_stage: dict[int, int] = {}
        for st_idx, layers in enumerate(topo.stage_layers):
            for l_idx in layers:
                layer_to_stage[l_idx] = st_idx

        # Track stacked MoE layers already emitted as 3D ExportGroups
        emitted_stacked_layers: set[int] = set()

        for spec in inventory:
            if spec.role == "scale":
                continue  # Emitted alongside parent weight in the same ExportGroup

            # Determine owning PP stage
            if spec.role == "embed":
                target_pp = 0
            elif spec.role in ("lm_head",) or (spec.role == "norm" and spec.layer_idx is None):
                target_pp = topo.pp - 1
            else:
                assert spec.layer_idx is not None
                target_pp = layer_to_stage[spec.layer_idx]

            # Stacked 3D MoE (unstacked downstream by planner's split_gate_up + unstack_moe)
            if (
                spec.role in ("expert_gate", "expert_up", "expert_down")
                and model.expert_format == "stacked"
            ):
                assert spec.layer_idx is not None
                if spec.layer_idx in emitted_stacked_layers:
                    continue
                emitted_stacked_layers.add(spec.layer_idx)
                if model.quant != "none":
                    raise ValueError(
                        "Stacked 3D MoE + fp8-block is not modeled as stacked; use --expert-format per-expert for FP8 MoE."
                    )
                pfx = f"model.layers.{spec.layer_idx}"
                E, Im, H = model.num_experts, model.moe_intermediate_size, model.hidden_size
                dt = model.torch_dtype()
                e_per = E // topo.ep
                gu_name = f"{pfx}.mlp.experts.gate_up_proj.weight"
                dn_name = f"{pfx}.mlp.experts.down_proj.weight"
                owner_etp = spec.layer_idx % topo.etp
                is_coll = topo.etp > 1

                for r_info in topo.rank_table:
                    if r_info["pp"] != target_pp:
                        continue
                    if not cfg.emit_replicas and r_info["edp"] != 0:
                        continue
                    r = r_info["rank"]
                    e0 = r_info["ep"] * e_per
                    if r_info["etp"] == owner_etp:
                        groups[r].append(
                            ExportGroup(
                                gu_name,
                                (HFShardMeta(gu_name, (E, 2 * Im, H), dt, (e0, 0, 0), (e_per, 2 * Im, H)),),
                                collective=is_coll,
                            )
                        )
                        groups[r].append(
                            ExportGroup(
                                dn_name,
                                (HFShardMeta(dn_name, (E, H, Im), dt, (e0, 0, 0), (e_per, H, Im)),),
                                collective=is_coll,
                            )
                        )
                    else:
                        # Non-contributing ETP rank emits empty collective head (Option D active-only contract)
                        groups[r].append(ExportGroup(gu_name, (), collective=True))
                        groups[r].append(ExportGroup(dn_name, (), collective=True))
                continue

            # Preserve-fused 3D MoE (gpt-oss)
            if spec.shard_kind == "expert_fused":
                assert spec.layer_idx is not None
                E = model.num_experts
                e_per = E // topo.ep
                dt = model.torch_dtype()
                owner_etp = spec.layer_idx % topo.etp
                is_coll = topo.etp > 1
                for r_info in topo.rank_table:
                    if r_info["pp"] != target_pp:
                        continue
                    if not cfg.emit_replicas and r_info["edp"] != 0:
                        continue
                    r = r_info["rank"]
                    e0 = r_info["ep"] * e_per
                    if r_info["etp"] == owner_etp:
                        groups[r].append(
                            ExportGroup(
                                spec.name,
                                (
                                    HFShardMeta(
                                        spec.name,
                                        spec.global_shape,
                                        dt,
                                        (e0, 0, 0),
                                        (e_per, spec.global_shape[1], spec.global_shape[2]),
                                        preserve_fused=True,
                                    ),
                                ),
                                collective=is_coll,
                            )
                        )
                    else:
                        groups[r].append(ExportGroup(spec.name, (), collective=True))
                continue

            # Per-expert 2D MoE
            if spec.shard_kind in ("expert_col", "expert_row"):
                assert spec.expert_id is not None
                E = model.num_experts
                e_per = E // topo.ep
                owner_ep = spec.expert_id // e_per
                dt = getattr(torch, spec.dtype)
                scale_spec = by_name.get(f"{spec.name}_scale_inv")
                for r_info in topo.rank_table:
                    if r_info["pp"] != target_pp or r_info["ep"] != owner_ep:
                        continue
                    if not cfg.emit_replicas and r_info["edp"] != 0:
                        continue
                    r = r_info["rank"]
                    etp_r = r_info["etp"]
                    R, C = spec.global_shape
                    if spec.shard_kind == "expert_col":
                        r0, nr = _split_range(R, topo.etp, etp_r, label=spec.name)
                        metas = [HFShardMeta(spec.name, (R, C), dt, (r0, 0), (nr, C))]
                        if scale_spec is not None:
                            br, bc = spec.block_shape or (128, 128)
                            if r0 % br != 0 or nr % br != 0:
                                raise ValueError(
                                    f"Megatron explicit ETP shard on {spec.name} ({r0}..{r0+nr}) not aligned to FP8 block_r={br}"
                                )
                            metas.append(
                                HFShardMeta(
                                    scale_spec.name,
                                    scale_spec.global_shape,
                                    torch.float32,
                                    (r0 // br, 0),
                                    (nr // br, scale_spec.global_shape[1]),
                                )
                            )
                    else:
                        c0, nc = _split_range(C, topo.etp, etp_r, label=spec.name)
                        metas = [HFShardMeta(spec.name, (R, C), dt, (0, c0), (R, nc))]
                        if scale_spec is not None:
                            br, bc = spec.block_shape or (128, 128)
                            if c0 % bc != 0 or nc % bc != 0:
                                raise ValueError(
                                    f"Megatron explicit ETP shard on {spec.name} cols ({c0}..{c0+nc}) not aligned to FP8 block_c={bc}"
                                )
                            metas.append(
                                HFShardMeta(
                                    scale_spec.name,
                                    scale_spec.global_shape,
                                    torch.float32,
                                    (0, c0 // bc),
                                    (scale_spec.global_shape[0], nc // bc),
                                )
                            )
                    groups[r].append(ExportGroup(spec.name, tuple(metas), collective=False))
                continue

            # Dense / Norm / Embed / LM Head / Router
            dt = getattr(torch, spec.dtype)
            scale_spec = by_name.get(f"{spec.name}_scale_inv")
            for r_info in topo.rank_table:
                if r_info["pp"] != target_pp:
                    continue
                if not cfg.emit_replicas and (r_info["dp"] != 0 or r_info["cp"] != 0):
                    continue
                r = r_info["rank"]
                tp_r = r_info["tp"]

                if spec.shard_kind == "replicated":
                    if not cfg.emit_replicas and tp_r != 0:
                        continue
                    groups[r].append(
                        ExportGroup(
                            spec.name,
                            (HFShardMeta(spec.name, spec.global_shape, dt, (0,) * len(spec.global_shape), spec.global_shape),),
                            collective=False,
                        )
                    )
                elif spec.shard_kind in ("col", "vocab_col"):
                    R, C = spec.global_shape
                    if spec.is_kv and model.num_kv_heads < topo.tp:
                        # GQA: replicate KV heads across TP subgroup; emit once per KV head unless emit_replicas
                        rep_factor = topo.tp // model.num_kv_heads
                        if not cfg.emit_replicas and (tp_r % rep_factor != 0):
                            continue
                        kv_idx = tp_r // rep_factor
                        r0, nr = _split_range(R, model.num_kv_heads, kv_idx, label=spec.name)
                    else:
                        r0, nr = _split_range(R, topo.tp, tp_r, label=spec.name)
                    metas = [HFShardMeta(spec.name, (R, C), dt, (r0, 0), (nr, C))]
                    if scale_spec is not None:
                        br, bc = spec.block_shape or (128, 128)
                        if r0 % br != 0 or nr % br != 0:
                            raise ValueError(
                                f"Megatron explicit TP shard on {spec.name} rows ({r0}..{r0+nr}) not aligned to FP8 block_r={br}"
                            )
                        metas.append(
                            HFShardMeta(
                                scale_spec.name,
                                scale_spec.global_shape,
                                torch.float32,
                                (r0 // br, 0),
                                (nr // br, scale_spec.global_shape[1]),
                            )
                        )
                    groups[r].append(ExportGroup(spec.name, tuple(metas), collective=False))
                elif spec.shard_kind == "row":
                    R, C = spec.global_shape
                    c0, nc = _split_range(C, topo.tp, tp_r, label=spec.name)
                    metas = [HFShardMeta(spec.name, (R, C), dt, (0, c0), (R, nc))]
                    if scale_spec is not None:
                        br, bc = spec.block_shape or (128, 128)
                        if c0 % bc != 0 or nc % bc != 0:
                            raise ValueError(
                                f"Megatron explicit TP shard on {spec.name} cols ({c0}..{c0+nc}) not aligned to FP8 block_c={bc}"
                            )
                        metas.append(
                            HFShardMeta(
                                scale_spec.name,
                                scale_spec.global_shape,
                                torch.float32,
                                (0, c0 // bc),
                                (scale_spec.global_shape[0], nc // bc),
                            )
                        )
                    groups[r].append(ExportGroup(spec.name, tuple(metas), collective=False))
                else:
                    raise ValueError(f"Unhandled shard_kind {spec.shard_kind!r}")

        return groups

    # ------------------------------------------------------------------
    # FSDP2 and VeOmni (Shard(0) dim-0 sharding + VeOmni EP block mesh)
    # ------------------------------------------------------------------
    emitted_stacked_layers_fsdp: set[int] = set()
    for spec in inventory:
        if spec.role == "scale":
            continue
        dt = getattr(torch, spec.dtype)
        scale_spec = by_name.get(f"{spec.name}_scale_inv")

        # Stacked 3D MoE under FSDP2 (dim-0 sharded across experts)
        if (
            topo.backend == "fsdp2"
            and spec.role in ("expert_gate", "expert_up", "expert_down")
            and model.expert_format == "stacked"
        ):
            assert spec.layer_idx is not None
            if spec.layer_idx in emitted_stacked_layers_fsdp:
                continue
            emitted_stacked_layers_fsdp.add(spec.layer_idx)
            if model.quant != "none":
                raise ValueError("Use --expert-format per-expert for FP8 MoE under FSDP2.")
            pfx = f"model.layers.{spec.layer_idx}"
            E, Im, H = model.num_experts, model.moe_intermediate_size, model.hidden_size
            gu_name = f"{pfx}.mlp.experts.gate_up_proj.weight"
            dn_name = f"{pfx}.mlp.experts.down_proj.weight"
            for r_info in topo.rank_table:
                if not cfg.emit_replicas and r_info["dp_replicate"] != 0:
                    continue
                r = r_info["rank"]
                e0, ne = _split_range(E, topo.fsdp, r_info["fsdp"], require_divisible=False, label=gu_name)
                if ne > 0:
                    groups[r].append(
                        ExportGroup(gu_name, (HFShardMeta(gu_name, (E, 2 * Im, H), dt, (e0, 0, 0), (ne, 2 * Im, H)),), collective=False)
                    )
                    groups[r].append(
                        ExportGroup(dn_name, (HFShardMeta(dn_name, (E, H, Im), dt, (e0, 0, 0), (ne, H, Im)),), collective=False)
                    )
            continue

        # VeOmni expert ownership via EP * expert_block_mesh == M
        if topo.backend == "veomni" and spec.shard_kind in ("expert_col", "expert_row"):
            assert spec.expert_id is not None
            e_per = model.num_experts // topo.ep
            owner_ep = spec.expert_id // e_per
            R, C = spec.global_shape
            # Shard dim-0 across expert_block_mesh (or single rank if expert_block_mesh == 1)
            for r_info in topo.rank_table:
                if r_info["ep"] != owner_ep:
                    continue
                r = r_info["rank"]
                r0, nr = _split_range(R, topo.expert_block_mesh, r_info["expert_block"], require_divisible=False, label=spec.name)
                if nr <= 0:
                    continue
                metas = [HFShardMeta(spec.name, (R, C), dt, (r0, 0), (nr, C))]
                if scale_spec is not None:
                    br, _bc = spec.block_shape or (128, 128)
                    if r0 % br != 0 or nr % br != 0:
                        raise ValueError(
                            f"VeOmni expert shard {spec.name} ({r0}..{r0+nr}) not aligned to FP8 block_r={br}; "
                            f"cross-boundary FP8 fallback is DTensor-only (sharded_quant.py:254-291)."
                        )
                    metas.append(
                        HFShardMeta(
                            scale_spec.name,
                            scale_spec.global_shape,
                            torch.float32,
                            (r0 // br, 0),
                            (nr // br, scale_spec.global_shape[1]),
                        )
                    )
                groups[r].append(ExportGroup(spec.name, tuple(metas), collective=False))
            continue

        # Standard FSDP2 / VeOmni dense Shard(0) (including cross-boundary FP8 on FSDP2!)
        any_cross_boundary = False
        if scale_spec is not None and len(spec.global_shape) >= 1:
            br, _bc = spec.block_shape or (128, 128)
            d0_chk = spec.global_shape[0]
            for f_i in range(topo.fsdp):
                rr0, nnr = _split_range(d0_chk, topo.fsdp, f_i, require_divisible=False, label=spec.name)
                if nnr > 0 and (rr0 % br != 0 or nnr % br != 0):
                    any_cross_boundary = True
                    break

        for r_info in topo.rank_table:
            if topo.backend == "veomni" and r_info["sp"] != 0:
                continue
            if not cfg.emit_replicas and r_info["dp_replicate"] != 0:
                continue
            r = r_info["rank"]
            f_idx = r_info["fsdp"]
            if len(spec.global_shape) == 0:
                if f_idx == 0:
                    groups[r].append(ExportGroup(spec.name, (HFShardMeta(spec.name, (), dt, (), ()),), collective=False))
                continue
            d0 = spec.global_shape[0]
            r0, nr = _split_range(d0, topo.fsdp, f_idx, require_divisible=False, label=spec.name)
            if nr <= 0:
                continue
            off = (r0,) + (0,) * (len(spec.global_shape) - 1)
            lshp = (nr,) + spec.global_shape[1:]
            metas = [HFShardMeta(spec.name, spec.global_shape, dt, off, lshp, preserve_fused=spec.preserve_fused)]
            if scale_spec is not None:
                br, _bc = spec.block_shape or (128, 128)
                s_lo, s_hi = _scale_row_interval(r0, nr, br)
                if s_hi > s_lo:
                    metas.append(
                        HFShardMeta(
                            scale_spec.name,
                            scale_spec.global_shape,
                            torch.float32,
                            (s_lo, 0),
                            (s_hi - s_lo, scale_spec.global_shape[1]),
                        )
                    )
            groups[r].append(ExportGroup(spec.name, tuple(metas), collective=any_cross_boundary))

    return groups



class VirtualStorageAllocator:
    """Metadata-only destination storage allocator (zero tensor RAM, deterministic unique storage_ids)."""

    def __init__(self, reader_rank: int, device: str = "virtual:0") -> None:
        self.reader_rank = reader_rank
        self.device = device
        self._counter = 0

    def alloc_backing(self, nbytes: int) -> tuple[str, int]:
        sid = f"vbuf_r{self.reader_rank}_{self._counter}"
        self._counter += 1
        return sid, int(nbytes)

    def make_contiguous_target(
        self,
        box: tuple[tuple[int, ...], tuple[int, ...]],
        dtype: str,
    ) -> dict[str, Any]:
        _off, shp = box
        isz = dtype_itemsize(dtype)
        numel = math.prod(shp) if shp else 1
        nbytes = numel * isz
        sid, backing_bytes = self.alloc_backing(nbytes)
        strides: list[int] = []
        acc = 1
        for d in reversed(shp):
            strides.append(acc)
            acc *= max(int(d), 1)
        strides.reverse()
        return {
            "box": [[int(x) for x in box[0]], [int(x) for x in box[1]]],
            "storage_id": sid,
            "storage_base_delta": 0,
            "storage_nbytes": backing_bytes,
            "storage_offset": 0,
            "shape": [int(x) for x in shp],
            "stride": strides,
            "dtype": dtype,
            "itemsize": isz,
            "device": self.device,
        }


def build_rollout_demands_and_targets(
    cfg: PlanGenConfig,
    inventory: Sequence[LogicalTensorSpec],
    rtopo: RolloutTopology,
) -> tuple[list[Optional[dict[str, Any]]], list[dict[str, list[dict[str, Any]]]], list[str]]:
    model = cfg.model
    N = rtopo.world_size
    by_name = {t.name: t for t in inventory}

    layer_to_stage: dict[int, int] = {}
    for st_idx, layers in enumerate(rtopo.stage_layers):
        for l_idx in layers:
            layer_to_stage[l_idx] = st_idx

    def _owns_expert(ep_r: int, expert_id: int) -> bool:
        if rtopo.ep == 1:
            return True
        if rtopo.expert_map is not None:
            return expert_id in rtopo.expert_map[ep_r]
        if rtopo.ep_layout == "strided":
            return (expert_id % rtopo.ep) == ep_r
        e_per = model.num_experts // rtopo.ep
        return (expert_id // e_per) == ep_r

    def _owned_expert_boxes_3d(ep_r: int, shape3: tuple[int, int, int]) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        E, d1, d2 = shape3
        owned = [e for e in range(E) if _owns_expert(ep_r, e)]
        if not owned:
            return []
        # Coalesce contiguous runs along dim 0
        runs: list[tuple[int, int]] = []
        lo = hi = owned[0]
        for e in owned[1:]:
            if e == hi + 1:
                hi = e
            else:
                runs.append((lo, hi - lo + 1))
                lo = hi = e
        runs.append((lo, hi - lo + 1))
        return [((r0, 0, 0), (rn, d1, d2)) for r0, rn in runs]

    reader_boxes: list[Optional[dict[str, Any]]] = []
    reader_targets: list[dict[str, list[dict[str, Any]]]] = []
    reader_names: list[str] = []

    for r_info in rtopo.rank_table:
        rr = r_info["rank"]
        pp_r = r_info["pp"]
        tp_r = r_info["tp"]
        ep_r = r_info["ep"]

        if rtopo.demand == "whole" and rtopo.pp == 1 and rtopo.ep == 1:
            reader_boxes.append(None)
            reader_targets.append({})
            reader_names.append("synthetic_default_whole")
            continue

        alloc = VirtualStorageAllocator(rr)
        boxes: dict[str, Any] = {}
        targets: dict[str, list[dict[str, Any]]] = {}

        # Pre-compute per-layer shared virtual backings for --merged-qkv and --strided-gate-up
        qkv_backing: dict[int, tuple[str, int, int, int, int]] = {}  # layer -> (sid, backing_nbytes, q_loc, k_loc, v_loc)
        gu_backing: dict[tuple[int, Optional[int]], tuple[str, int, int, int]] = {}  # (layer, expert_id) -> (sid, backing_nbytes, i_loc, H)

        def _check_owned_layer(spec: LogicalTensorSpec) -> bool:
            if spec.role == "embed":
                return pp_r == 0
            if spec.role == "lm_head" or (spec.role == "norm" and spec.layer_idx is None):
                return pp_r == (rtopo.pp - 1)
            assert spec.layer_idx is not None
            return layer_to_stage[spec.layer_idx] == pp_r

        for spec in inventory:
            if not _check_owned_layer(spec):
                boxes[spec.name] = SKIP
                continue

            if spec.expert_id is not None and not _owns_expert(ep_r, spec.expert_id):
                boxes[spec.name] = SKIP
                continue

            if rtopo.demand in ("whole", "ownership"):
                if spec.shard_kind == "expert_fused" and rtopo.ep > 1:
                    e_boxes = _owned_expert_boxes_3d(ep_r, spec.global_shape)
                    if not e_boxes:
                        boxes[spec.name] = SKIP
                    else:
                        boxes[spec.name] = e_boxes[0] if len(e_boxes) == 1 else tuple(e_boxes)
                        targets[spec.name] = [alloc.make_contiguous_target(b, spec.dtype) for b in e_boxes]
                else:
                    boxes[spec.name] = WHOLE
                continue

            # Scatter demand mode
            if spec.shard_kind == "replicated":
                boxes[spec.name] = WHOLE
                continue

            if spec.shard_kind == "expert_fused":
                e_boxes = _owned_expert_boxes_3d(ep_r, spec.global_shape)
                if not e_boxes:
                    boxes[spec.name] = SKIP
                else:
                    boxes[spec.name] = e_boxes[0] if len(e_boxes) == 1 else tuple(e_boxes)
                    targets[spec.name] = [alloc.make_contiguous_target(b, spec.dtype) for b in e_boxes]
                continue

            # Routed experts under rollout EP > 1: owned whole by EP rank (no extra TP cut when EP == TP*DP)
            if spec.shard_kind in ("expert_col", "expert_row") and rtopo.ep > 1:
                R, C = spec.global_shape
                box = ((0, 0), (R, C))
                boxes[spec.name] = box
                targets[spec.name] = [alloc.make_contiguous_target(box, spec.dtype)]
                continue

            if spec.shard_kind in ("scale_col", "scale_row"):
                assert spec.parent_weight is not None
                parent = by_name[spec.parent_weight]
                if parent.shard_kind in ("expert_col", "expert_row") and rtopo.ep > 1:
                    box = ((0, 0), spec.global_shape)
                    boxes[spec.name] = box
                    targets[spec.name] = [alloc.make_contiguous_target(box, spec.dtype)]
                    continue
                R, C = spec.global_shape
                if spec.shard_kind == "scale_col":
                    if spec.is_kv and model.num_kv_heads < rtopo.tp:
                        kv_idx = tp_r // (rtopo.tp // model.num_kv_heads)
                        r0, nr = _split_range(R, model.num_kv_heads, kv_idx, label=spec.name)
                    else:
                        r0, nr = _split_range(R, rtopo.tp, tp_r, label=spec.name)
                    box = ((r0, 0), (nr, C))
                else:
                    c0, nc = _split_range(C, rtopo.tp, tp_r, label=spec.name)
                    box = ((0, c0), (R, nc))
                boxes[spec.name] = box
                targets[spec.name] = [alloc.make_contiguous_target(box, spec.dtype)]
                continue

            R, C = spec.global_shape
            if spec.shard_kind in ("col", "vocab_col", "expert_col"):
                if spec.is_kv and model.num_kv_heads < rtopo.tp:
                    kv_idx = tp_r // (rtopo.tp // model.num_kv_heads)
                    r0, nr = _split_range(R, model.num_kv_heads, kv_idx, label=spec.name)
                else:
                    r0, nr = _split_range(R, rtopo.tp, tp_r, label=spec.name)
                box = ((r0, 0), (nr, C))
            elif spec.shard_kind in ("row", "expert_row"):
                c0, nc = _split_range(C, rtopo.tp, tp_r, label=spec.name)
                box = ((0, c0), (R, nc))
            else:
                raise ValueError(f"Unhandled rollout shard_kind {spec.shard_kind!r}")

            boxes[spec.name] = box

            # Optional fused/strided virtual storage geometry
            if rtopo.merged_qkv and spec.role in ("q_proj", "k_proj", "v_proj"):
                assert spec.layer_idx is not None
                isz = dtype_itemsize(spec.dtype)
                if spec.layer_idx not in qkv_backing:
                    q_loc = (model.num_heads * model.head_dim) // rtopo.tp
                    kv_parts = min(model.num_kv_heads, rtopo.tp)
                    kv_loc = (model.num_kv_heads * model.head_dim) // kv_parts
                    total_rows = q_loc + 2 * kv_loc
                    sid, bbytes = alloc.alloc_backing(total_rows * model.hidden_size * isz)
                    qkv_backing[spec.layer_idx] = (sid, bbytes, q_loc, kv_loc, kv_loc)
                sid, bbytes, q_loc, k_loc, _v_loc = qkv_backing[spec.layer_idx]
                H = model.hidden_size
                if spec.role == "q_proj":
                    st_off = 0
                elif spec.role == "k_proj":
                    st_off = q_loc * H
                else:
                    st_off = (q_loc + k_loc) * H
                targets[spec.name] = [
                    {
                        "box": [[int(x) for x in box[0]], [int(x) for x in box[1]]],
                        "storage_id": sid,
                        "storage_base_delta": 0,
                        "storage_nbytes": bbytes,
                        "storage_offset": st_off,
                        "shape": [int(box[1][0]), int(box[1][1])],
                        "stride": [H, 1],
                        "dtype": spec.dtype,
                        "itemsize": isz,
                        "device": alloc.device,
                    }
                ]
            elif rtopo.strided_gate_up and spec.role in ("gate_proj", "up_proj", "shared_gate", "shared_up"):
                assert spec.layer_idx is not None
                isz = dtype_itemsize(spec.dtype)
                key = (spec.layer_idx, -1 if spec.role.startswith("shared_") else None)
                i_loc, H = int(box[1][0]), int(box[1][1])
                if key not in gu_backing:
                    # Non-contiguous column-interleaved backing [i_loc, 2 * H]:
                    # gate at offset 0 stride [2*H, 1], up at offset H stride [2*H, 1]
                    sid, bbytes = alloc.alloc_backing(i_loc * (2 * H) * isz)
                    gu_backing[key] = (sid, bbytes, i_loc, H)
                sid, bbytes, _iloc, H_b = gu_backing[key]
                st_off = 0 if spec.role in ("gate_proj", "shared_gate") else H_b
                targets[spec.name] = [
                    {
                        "box": [[int(x) for x in box[0]], [int(x) for x in box[1]]],
                        "storage_id": sid,
                        "storage_base_delta": 0,
                        "storage_nbytes": bbytes,
                        "storage_offset": st_off,
                        "shape": [i_loc, H_b],
                        "stride": [2 * H_b, 1],
                        "dtype": spec.dtype,
                        "itemsize": isz,
                        "device": alloc.device,
                    }
                ]
            else:
                targets[spec.name] = [alloc.make_contiguous_target(box, spec.dtype)]

        reader_boxes.append(boxes)
        reader_targets.append(targets)
        reader_names.append(f"synthetic_virtual_{rtopo.demand}")

    return reader_boxes, reader_targets, reader_names

