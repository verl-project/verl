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
"""Physical trainer/rollout rank mappings and independent authoritative logical tensor inventory."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from verl.workers.engine.hf_shard import ExportGroup

from .config import LogicalTensorSpec, ModelSpec, PlanGenConfig, RolloutTopology, TrainerTopology


def _partition_layers(
    num_layers: int,
    pp: int,
    vpp: int = 1,
    explicit_stage_counts: Optional[Sequence[int]] = None,
) -> tuple[tuple[int, ...], ...]:
    if pp < 1:
        raise ValueError(f"pp must be >= 1, got {pp}")
    if vpp < 1:
        raise ValueError(f"vpp must be >= 1, got {vpp}")
    if explicit_stage_counts is not None:
        counts = [int(c) for c in explicit_stage_counts]
        if len(counts) != pp:
            raise ValueError(f"stage_layers length {len(counts)} != pp {pp}")
        if any(c < 0 for c in counts) or sum(counts) != num_layers:
            raise ValueError(f"stage_layers {counts} must be non-negative and sum to num_layers={num_layers}")
        stages: list[tuple[int, ...]] = []
        cursor = 0
        for c in counts:
            stages.append(tuple(range(cursor, cursor + c)))
            cursor += c
        return tuple(stages)

    # Interleaved VPP chunks across PP stages; supports uneven layer counts cleanly.
    total_chunks = pp * vpp
    base, rem = divmod(num_layers, total_chunks)
    per_stage: list[list[int]] = [[] for _ in range(pp)]
    cursor = 0
    for chunk_idx in range(total_chunks):
        cnt = base + (1 if chunk_idx < rem else 0)
        stage = chunk_idx % pp
        per_stage[stage].extend(range(cursor, cursor + cnt))
        cursor += cnt
    return tuple(tuple(s) for s in per_stage)


def _split_range(total: int, parts: int, idx: int, *, require_divisible: bool = True, label: str = "") -> tuple[int, int]:
    if parts < 1 or idx < 0 or idx >= parts:
        raise ValueError(f"Invalid split {label}: parts={parts}, idx={idx}")
    if require_divisible and total % parts != 0:
        raise ValueError(f"{label} size {total} is not divisible by {parts}")
    base, rem = divmod(total, parts)
    start = idx * base + min(idx, rem)
    length = base + (1 if idx < rem else 0)
    return start, length




def build_logical_inventory(model: ModelSpec) -> list[LogicalTensorSpec]:
    """Build the authoritative HF logical tensor inventory BEFORE trainer/reader derivation."""
    model.validate()
    inv: list[LogicalTensorSpec] = []
    dt = model.dtype
    H = model.hidden_size
    I = model.intermediate_size
    q_dim = model.num_heads * model.head_dim
    kv_dim = model.num_kv_heads * model.head_dim
    E = model.num_experts
    Im = model.moe_intermediate_size
    br, bc = model.block_shape

    def _add_linear(
        name: str,
        shape: tuple[int, int],
        role: str,
        layer_idx: int,
        shard_kind: str,
        *,
        expert_id: Optional[int] = None,
        is_kv: bool = False,
        quantizable: bool = True,
    ) -> None:
        if quantizable and model.quant == "fp8-block":
            R, C = shape
            if R % br != 0 or C % bc != 0:
                raise ValueError(
                    f"FP8 block quantization requires global shape of {name} ({R}, {C}) "
                    f"to be divisible by block_shape ({br}, {bc}) (per sharded_quant.py:505-518)."
                )
            inv.append(
                LogicalTensorSpec(
                    name=name,
                    global_shape=shape,
                    dtype="float8_e4m3fn",
                    role=role,
                    layer_idx=layer_idx,
                    expert_id=expert_id,
                    shard_kind=shard_kind,
                    block_shape=(br, bc),
                    is_kv=is_kv,
                )
            )
            scale_kind = "scale_col" if shard_kind in ("col", "expert_col") else "scale_row"
            inv.append(
                LogicalTensorSpec(
                    name=f"{name}_scale_inv",
                    global_shape=(R // br, C // bc),
                    dtype="float32",
                    role="scale",
                    layer_idx=layer_idx,
                    expert_id=expert_id,
                    shard_kind=scale_kind,
                    block_shape=(br, bc),
                    parent_weight=name,
                    is_kv=is_kv,
                )
            )
        else:
            inv.append(
                LogicalTensorSpec(
                    name=name,
                    global_shape=shape,
                    dtype=dt,
                    role=role,
                    layer_idx=layer_idx,
                    expert_id=expert_id,
                    shard_kind=shard_kind,
                    is_kv=is_kv,
                )
            )

    # Embeddings
    inv.append(
        LogicalTensorSpec(
            name="model.embed_tokens.weight",
            global_shape=(model.vocab_size, H),
            dtype=dt,
            role="embed",
            layer_idx=None,
            expert_id=None,
            shard_kind="vocab_col",
        )
    )

    for layer in range(model.num_layers):
        pfx = f"model.layers.{layer}"
        inv.append(
            LogicalTensorSpec(
                name=f"{pfx}.input_layernorm.weight",
                global_shape=(H,),
                dtype=dt,
                role="norm",
                layer_idx=layer,
                expert_id=None,
                shard_kind="replicated",
            )
        )
        _add_linear(f"{pfx}.self_attn.q_proj.weight", (q_dim, H), "q_proj", layer, "col")
        _add_linear(f"{pfx}.self_attn.k_proj.weight", (kv_dim, H), "k_proj", layer, "col", is_kv=True)
        _add_linear(f"{pfx}.self_attn.v_proj.weight", (kv_dim, H), "v_proj", layer, "col", is_kv=True)
        _add_linear(f"{pfx}.self_attn.o_proj.weight", (H, q_dim), "o_proj", layer, "row")
        inv.append(
            LogicalTensorSpec(
                name=f"{pfx}.post_attention_layernorm.weight",
                global_shape=(H,),
                dtype=dt,
                role="norm",
                layer_idx=layer,
                expert_id=None,
                shard_kind="replicated",
            )
        )

        is_moe_layer = E > 0 and layer >= model.dense_layers
        if not is_moe_layer:
            _add_linear(f"{pfx}.mlp.gate_proj.weight", (I, H), "gate_proj", layer, "col")
            _add_linear(f"{pfx}.mlp.up_proj.weight", (I, H), "up_proj", layer, "col")
            _add_linear(f"{pfx}.mlp.down_proj.weight", (H, I), "down_proj", layer, "row")
        else:
            # Router gate (never FP8 quantized)
            inv.append(
                LogicalTensorSpec(
                    name=f"{pfx}.mlp.gate.weight",
                    global_shape=(E, H),
                    dtype=dt,
                    role="router",
                    layer_idx=layer,
                    expert_id=None,
                    shard_kind="replicated",
                )
            )
            if model.shared_experts > 0:
                s_inter = Im * model.shared_experts
                _add_linear(f"{pfx}.mlp.shared_experts.gate_proj.weight", (s_inter, H), "shared_gate", layer, "col")
                _add_linear(f"{pfx}.mlp.shared_experts.up_proj.weight", (s_inter, H), "shared_up", layer, "col")
                _add_linear(f"{pfx}.mlp.shared_experts.down_proj.weight", (H, s_inter), "shared_down", layer, "row")

            if model.expert_format == "preserve-fused":
                if model.quant != "none":
                    raise ValueError("preserve-fused 3D MoE tensors do not support fp8-block quantization in synthetic plan generation.")
                inv.append(
                    LogicalTensorSpec(
                        name=f"{pfx}.mlp.experts.gate_up_proj",
                        global_shape=(E, 2 * Im, H),
                        dtype=dt,
                        role="expert_fused_gate_up",
                        layer_idx=layer,
                        expert_id=None,
                        shard_kind="expert_fused",
                        preserve_fused=True,
                    )
                )
                inv.append(
                    LogicalTensorSpec(
                        name=f"{pfx}.mlp.experts.down_proj",
                        global_shape=(E, H, Im),
                        dtype=dt,
                        role="expert_fused_down",
                        layer_idx=layer,
                        expert_id=None,
                        shard_kind="expert_fused",
                        preserve_fused=True,
                    )
                )
            else:
                # Both "per-expert" and "stacked" (after split_gate_up + unstack_moe) expand to per-expert HF names!
                for e in range(E):
                    epfx = f"{pfx}.mlp.experts.{e}"
                    _add_linear(f"{epfx}.gate_proj.weight", (Im, H), "expert_gate", layer, "expert_col", expert_id=e)
                    _add_linear(f"{epfx}.up_proj.weight", (Im, H), "expert_up", layer, "expert_col", expert_id=e)
                    _add_linear(f"{epfx}.down_proj.weight", (H, Im), "expert_down", layer, "expert_row", expert_id=e)

    # Final norm & lm_head
    inv.append(
        LogicalTensorSpec(
            name="model.norm.weight",
            global_shape=(H,),
            dtype=dt,
            role="norm",
            layer_idx=None,
            expert_id=None,
            shard_kind="replicated",
        )
    )
    if not model.tie_word_embeddings:
        inv.append(
            LogicalTensorSpec(
                name="lm_head.weight",
                global_shape=(model.vocab_size, H),
                dtype=dt,
                role="lm_head",
                layer_idx=None,
                expert_id=None,
                shard_kind="vocab_col",
            )
        )
    return inv




def resolve_trainer_topology(cfg: PlanGenConfig) -> TrainerTopology:
    backend = cfg.train_backend
    if backend not in ("megatron", "fsdp2", "veomni"):
        raise ValueError(f"Unsupported train_backend {backend!r}; expected megatron|fsdp2|veomni")

    tp, pp, cp, vpp = cfg.train_tp, cfg.train_pp, cfg.train_cp, cfg.train_vpp
    ep, etp, ulysses = cfg.train_ep, cfg.train_etp, cfg.train_ulysses
    for name, val in (("tp", tp), ("pp", pp), ("cp", cp), ("vpp", vpp), ("ep", ep), ("etp", etp), ("ulysses", ulysses)):
        if val < 1:
            raise ValueError(f"train_{name} must be >= 1, got {val}")

    if backend == "megatron":
        if cfg.train_world_size is None:
            dp = 1 if cfg.train_dp is None else int(cfg.train_dp)
            if dp < 1:
                raise ValueError(f"train_dp must be >= 1, got {dp}")
            M = tp * pp * cp * dp
        else:
            M = int(cfg.train_world_size)
            if M < 1:
                raise ValueError(f"train_world_size must be >= 1, got {M}")
            denom = tp * pp * cp
            if M % denom != 0:
                raise ValueError(
                    f"Megatron dense mesh violation: train_world_size={M} is not divisible by "
                    f"tp*pp*cp = {tp}*{pp}*{cp} = {denom}"
                )
            dp = M // denom
            if cfg.train_dp is not None and int(cfg.train_dp) != dp:
                raise ValueError(
                    f"Conflicting Megatron topology: train_world_size={M} implies dp={dp}, "
                    f"but --train-dp={cfg.train_dp} was given"
                )
        # Expert mesh shares physical PP stages: M = PP * ETP * EP * EDP
        exp_denom = pp * ep * etp
        if M % exp_denom != 0:
            raise ValueError(
                f"Megatron expert mesh violation: train_world_size={M} is not divisible by "
                f"pp*ep*etp = {pp}*{ep}*{etp} = {exp_denom} (EP is a refactorization of the same world, not a multiplier)"
            )
        edp = M // exp_denom
        if ep > 1 and cfg.model.num_experts == 0:
            raise ValueError(f"train_ep={ep} > 1 requires a model with num_experts > 0")
        if cfg.model.num_experts > 0 and cfg.model.num_experts % ep != 0:
            raise ValueError(f"num_experts={cfg.model.num_experts} must be divisible by train_ep={ep}")

        stage_layers = _partition_layers(cfg.model.num_layers, pp, vpp, cfg.train_stage_layers)
        stage_size = M // pp
        rank_table: list[dict[str, int]] = []
        for rank in range(M):
            pp_r = rank // stage_size
            local = rank % stage_size
            # Dense factorization within stage: (dp, cp, tp)
            tp_r = local % tp
            cp_r = (local // tp) % cp
            dp_r = local // (tp * cp)
            # Expert factorization within the SAME physical PP stage: (edp, ep, etp)
            etp_r = local % etp
            ep_r = (local // etp) % ep
            edp_r = local // (etp * ep)
            rank_table.append(
                {
                    "rank": rank,
                    "pp": pp_r,
                    "tp": tp_r,
                    "cp": cp_r,
                    "dp": dp_r,
                    "ep": ep_r,
                    "etp": etp_r,
                    "edp": edp_r,
                }
            )
        return TrainerTopology(
            backend="megatron",
            world_size=M,
            tp=tp,
            pp=pp,
            cp=cp,
            dp=dp,
            vpp=vpp,
            ep=ep,
            etp=etp,
            edp=edp,
            stage_layers=stage_layers,
            rank_table=rank_table,
        )

    if backend == "fsdp2":
        if pp != 1 or tp != 1 or ep != 1 or etp != 1 or vpp != 1:
            raise ValueError(
                "FSDP2 trainer backend uses dim-0 FSDP sharding over M = dp_replicate * fsdp_size; "
                "set train_tp=train_pp=train_ep=train_etp=train_vpp=1."
            )
        M = int(cfg.train_world_size) if cfg.train_world_size is not None else (
            int(cfg.train_fsdp) if cfg.train_fsdp > 0 else (int(cfg.train_dp) if cfg.train_dp else 2)
        )
        if M < 1:
            raise ValueError(f"train_world_size must be >= 1, got {M}")
        fsdp = M if cfg.train_fsdp == -1 else int(cfg.train_fsdp)
        if fsdp < 1 or M % fsdp != 0:
            raise ValueError(f"FSDP2 violation: train_fsdp={fsdp} must divide train_world_size={M}")
        dp_rep = M // fsdp
        if cfg.train_dp is not None and int(cfg.train_dp) != M:
            raise ValueError(
                f"FSDP2 consistency mismatch: train_world_size={M}, expected train_dp=={M} or omit --train-dp"
            )
        stage_layers = (tuple(range(cfg.model.num_layers)),)
        rank_table = [
            {"rank": r, "dp_replicate": r // fsdp, "fsdp": r % fsdp, "pp": 0, "tp": 0, "ep": 0, "etp": 0}
            for r in range(M)
        ]
        return TrainerTopology(
            backend="fsdp2",
            world_size=M,
            dp=M,
            fsdp=fsdp,
            dp_replicate=dp_rep,
            stage_layers=stage_layers,
            rank_table=rank_table,
        )

    # VeOmni: sp_size = max(ulysses, cp), dp_size = M / sp_size, dp_replicate = dp_size / fsdp_size
    # Expert domain: EP * expert_block_mesh == M (per veomni/transformer_impl.py & veomni_utils.py)
    if pp != 1 or tp != 1 or etp != 1 or vpp != 1:
        raise ValueError(
            "VeOmni trainer backend uses SP/FSDP + EP block mesh (set train_tp=train_pp=train_etp=train_vpp=1; "
            "use --train-ulysses / --train-cp / --train-fsdp / --train-ep)."
        )
    if cfg.model.num_experts > 0 and cfg.model.expert_format == "stacked":
        raise ValueError(
            "VeOmni expands fused expert stacks into per-expert HF metadata (veomni_utils.py:465-480). "
            "Pass --expert-format per-expert for VeOmni MoE topologies."
        )
    sp = max(ulysses, cp)
    M = int(cfg.train_world_size) if cfg.train_world_size is not None else max(sp, ep, 2)
    if M < 1 or M % sp != 0:
        raise ValueError(f"VeOmni violation: train_world_size={M} must be divisible by sp=max(ulysses,cp)={sp}")
    dp_size = M // sp
    fsdp = dp_size if cfg.train_fsdp == -1 else int(cfg.train_fsdp)
    if fsdp < 1 or dp_size % fsdp != 0:
        raise ValueError(f"VeOmni violation: train_fsdp={fsdp} must divide dp_size={dp_size} (M={M}, sp={sp})")
    dp_rep = dp_size // fsdp
    if ep > 1 and cfg.model.num_experts == 0:
        raise ValueError(f"train_ep={ep} > 1 requires a model with num_experts > 0")
    if M % ep != 0:
        raise ValueError(f"VeOmni expert mesh violation: train_world_size={M} must be divisible by train_ep={ep}")
    if cfg.model.num_experts > 0 and cfg.model.num_experts % ep != 0:
        raise ValueError(
            f"VeOmni requires uniform local experts per EP rank (veomni_utils.py): "
            f"num_experts={cfg.model.num_experts} not divisible by train_ep={ep}"
        )
    exp_block = M // ep
    stage_layers = (tuple(range(cfg.model.num_layers)),)
    rank_table = []
    for r in range(M):
        sp_r = r % sp
        dp_r = r // sp
        fsdp_r = dp_r % fsdp
        rep_r = dp_r // fsdp
        ep_r = r // exp_block
        eb_r = r % exp_block
        rank_table.append(
            {
                "rank": r,
                "sp": sp_r,
                "dp": dp_r,
                "fsdp": fsdp_r,
                "dp_replicate": rep_r,
                "ep": ep_r,
                "expert_block": eb_r,
                "pp": 0,
                "tp": 0,
            }
        )
    return TrainerTopology(
        backend="veomni",
        world_size=M,
        cp=cp,
        ulysses=ulysses,
        dp=dp_size,
        fsdp=fsdp,
        dp_replicate=dp_rep,
        ep=ep,
        expert_block_mesh=exp_block,
        stage_layers=stage_layers,
        rank_table=rank_table,
    )


def resolve_rollout_topology(cfg: PlanGenConfig) -> RolloutTopology:
    tp, pp, dp, rep, ep = (
        cfg.rollout_tp,
        cfg.rollout_pp,
        cfg.rollout_dp,
        cfg.rollout_replicas,
        cfg.rollout_ep,
    )
    for name, val in (("tp", tp), ("pp", pp), ("dp", dp), ("replicas", rep), ("ep", ep)):
        if val < 1:
            raise ValueError(f"rollout_{name} must be >= 1, got {val}")
    if cfg.rollout_ep_layout not in ("contiguous", "strided"):
        raise ValueError(f"rollout_ep_layout must be contiguous|strided, got {cfg.rollout_ep_layout!r}")
    if cfg.demand not in ("whole", "ownership", "scatter"):
        raise ValueError(f"demand must be whole|ownership|scatter, got {cfg.demand!r}")

    N = rep * tp * pp * dp
    if cfg.rollout_world_size is not None and int(cfg.rollout_world_size) != N:
        raise ValueError(
            f"Rollout world size mismatch: replicas*tp*pp*dp = {rep}*{tp}*{pp}*{dp} = {N}, "
            f"but --rollout-world-size={cfg.rollout_world_size} (note: EP is NOT an extra multiplier)"
        )
    if ep > 1:
        if cfg.model.num_experts == 0:
            raise ValueError(f"rollout_ep={ep} > 1 requires a model with num_experts > 0")
        if ep != tp * dp:
            raise ValueError(
                f"vLLM rollout EP contract (verl/workers/config/rollout.py:527-530): "
                f"when rollout_ep > 1, rollout_ep ({ep}) MUST equal rollout_tp * rollout_dp ({tp} * {dp} = {tp * dp})"
            )
        if cfg.rollout_expert_map is None and cfg.model.num_experts % ep != 0:
            raise ValueError(
                f"num_experts={cfg.model.num_experts} not divisible by rollout_ep={ep}; "
                f"provide explicit rollout_expert_map in --spec for uneven expert ownership"
            )

    # Validate GQA policy on rollout TP
    if tp > 1:
        if cfg.model.num_heads % tp != 0:
            raise ValueError(f"num_heads={cfg.model.num_heads} must be divisible by rollout_tp={tp}")
        kv = cfg.model.num_kv_heads
        if kv >= tp:
            if kv % tp != 0:
                raise ValueError(f"num_kv_heads={kv} >= rollout_tp={tp} must be divisible by rollout_tp")
        else:
            if tp % kv != 0:
                raise ValueError(
                    f"GQA KV-head replication requires rollout_tp={tp} divisible by num_kv_heads={kv}"
                )

    stage_layers = _partition_layers(cfg.model.num_layers, pp, 1, cfg.rollout_stage_layers)
    expert_map: Optional[dict[int, list[int]]] = None
    if cfg.rollout_expert_map is not None:
        expert_map = {int(k): [int(e) for e in v] for k, v in cfg.rollout_expert_map.items()}
        if set(expert_map.keys()) != set(range(ep)):
            raise ValueError(f"rollout_expert_map keys must be 0..{ep-1}, got {sorted(expert_map.keys())}")
        all_e = [e for es in expert_map.values() for e in es]
        if sorted(all_e) != list(range(cfg.model.num_experts)):
            raise ValueError("rollout_expert_map must partition 0..num_experts-1 cleanly")

    rank_table: list[dict[str, int]] = []
    per_replica = pp * dp * tp
    for r in range(N):
        rep_r = r // per_replica
        rem = r % per_replica
        pp_r = rem // (dp * tp)
        rem2 = rem % (dp * tp)
        dp_r = rem2 // tp
        tp_r = rem2 % tp
        ep_r = (dp_r * tp + tp_r) if ep > 1 else 0
        rank_table.append(
            {
                "rank": r,
                "replica": rep_r,
                "pp": pp_r,
                "dp": dp_r,
                "tp": tp_r,
                "ep": ep_r,
            }
        )
    return RolloutTopology(
        world_size=N,
        tp=tp,
        pp=pp,
        dp=dp,
        replicas=rep,
        ep=ep,
        ep_layout=cfg.rollout_ep_layout,
        demand=cfg.demand,
        merged_qkv=cfg.merged_qkv,
        strided_gate_up=cfg.strided_gate_up,
        stage_layers=stage_layers,
        expert_map=expert_map,
        rank_table=rank_table,
    )




def verify_inventory_completeness(
    inventory: Sequence[LogicalTensorSpec],
    all_rank_groups: Sequence[Sequence[ExportGroup]],
    reader_boxes: Sequence[Optional[Mapping[str, Any]]],
    model: ModelSpec,
) -> dict[str, Any]:
    """Cross-check that trainer exports + reader demands cover 100% of the authoritative model inventory."""
    expected_names = {t.name: t for t in inventory}
    trainer_logical_names: set[str] = set()
    total_shards = 0
    for rg in all_rank_groups:
        for grp in rg:
            for meta in grp.metas:
                total_shards += 1
                # Stacked 3D MoE expands into per-expert HF names unless preserve_fused=True
                if (
                    len(meta.global_shape) == 3
                    and not meta.preserve_fused
                    and ".mlp.experts." in meta.name
                ):
                    pfx, rest = meta.name.split(".mlp.experts.", 1)
                    E = meta.global_shape[0]
                    if rest.startswith("gate_up_proj"):
                        key = rest.split(".", 1)[1] if "." in rest else "weight"
                        for e in range(E):
                            trainer_logical_names.add(f"{pfx}.mlp.experts.{e}.gate_proj.{key}")
                            trainer_logical_names.add(f"{pfx}.mlp.experts.{e}.up_proj.{key}")
                    elif rest.startswith("down_proj"):
                        key = rest.split(".", 1)[1] if "." in rest else "weight"
                        for e in range(E):
                            trainer_logical_names.add(f"{pfx}.mlp.experts.{e}.down_proj.{key}")
                else:
                    trainer_logical_names.add(meta.name)

    missing_from_trainer = sorted(set(expected_names) - trainer_logical_names)
    extra_in_trainer = sorted(trainer_logical_names - set(expected_names))
    if missing_from_trainer or extra_in_trainer:
        raise RuntimeError(
            f"Independent inventory mismatch in trainer export! "
            f"missing={missing_from_trainer[:5]} (total {len(missing_from_trainer)}), "
            f"extra={extra_in_trainer[:5]} (total {len(extra_in_trainer)})"
        )

    for r_idx, rb in enumerate(reader_boxes):
        if rb is None:
            continue
        missing_in_reader = sorted(set(expected_names) - set(rb.keys()))
        extra_in_reader = sorted(set(rb.keys()) - set(expected_names))
        if missing_in_reader or extra_in_reader:
            raise RuntimeError(
                f"Independent inventory mismatch on reader {r_idx}! "
                f"missing={missing_in_reader[:5]} (total {len(missing_in_reader)}), "
                f"extra={extra_in_reader[:5]} (total {len(extra_in_reader)})"
            )

    return {
        "logical_tensors": len(expected_names),
        "trainer_shards": total_shards,
        "inventory_complete": True,
    }

