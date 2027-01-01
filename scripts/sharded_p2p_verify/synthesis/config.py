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
"""Synthetic model specs, topology dataclasses, presets, HF config.json parsing, and config loading."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from verl.checkpoint_engine.sharded_p2p.layout import DEFAULT_ALIGN


@dataclass
class ModelSpec:
    name: str
    num_layers: int = 2
    dense_layers: int = 0
    hidden_size: int = 256
    intermediate_size: int = 512
    num_heads: int = 4
    num_kv_heads: int = 4
    head_dim: int = 64
    vocab_size: int = 1024
    num_experts: int = 0
    moe_intermediate_size: int = 256
    shared_experts: int = 0
    dtype: str = "bfloat16"
    quant: str = "none"  # "none" | "fp8-block"
    block_shape: tuple[int, int] = (128, 128)
    expert_format: str = "stacked"  # "per-expert" | "stacked" | "preserve-fused"
    tie_word_embeddings: bool = False

    def torch_dtype(self) -> torch.dtype:
        dt = getattr(torch, self.dtype, None)
        if not isinstance(dt, torch.dtype):
            raise ValueError(f"Unsupported dtype {self.dtype!r}")
        return dt

    def validate(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.dense_layers < 0 or self.dense_layers > self.num_layers:
            raise ValueError(f"dense_layers must be in [0, num_layers={self.num_layers}], got {self.dense_layers}")
        for attr in ("hidden_size", "intermediate_size", "num_heads", "num_kv_heads", "head_dim", "vocab_size"):
            if getattr(self, attr) < 1:
                raise ValueError(f"{attr} must be >= 1, got {getattr(self, attr)}")
        if self.num_experts < 0:
            raise ValueError(f"num_experts must be >= 0, got {self.num_experts}")
        if self.num_experts > 0 and self.moe_intermediate_size < 1:
            raise ValueError("moe_intermediate_size must be >= 1 when num_experts > 0")
        if self.shared_experts < 0:
            raise ValueError(f"shared_experts must be >= 0, got {self.shared_experts}")
        if self.quant not in ("none", "fp8-block"):
            raise ValueError(f"quant must be 'none' or 'fp8-block', got {self.quant!r}")
        if self.expert_format not in ("per-expert", "stacked", "preserve-fused"):
            raise ValueError(f"expert_format must be per-expert|stacked|preserve-fused, got {self.expert_format!r}")
        if self.quant == "fp8-block":
            br, bc = self.block_shape
            if br < 1 or bc < 1:
                raise ValueError(f"block_shape entries must be >= 1, got {self.block_shape}")
        self.torch_dtype()


PRESETS: dict[str, ModelSpec] = {
    "tiny-dense": ModelSpec(
        name="tiny-dense",
        num_layers=2,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        num_kv_heads=4,
        head_dim=64,
        vocab_size=1024,
        num_experts=0,
        dtype="bfloat16",
        quant="none",
    ),
    "tiny-gqa": ModelSpec(
        name="tiny-gqa",
        num_layers=2,
        hidden_size=256,
        intermediate_size=512,
        num_heads=8,
        num_kv_heads=2,
        head_dim=32,
        vocab_size=1024,
        num_experts=0,
        dtype="bfloat16",
        quant="none",
    ),
    "tiny-moe": ModelSpec(
        name="tiny-moe",
        num_layers=2,
        dense_layers=0,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        vocab_size=1024,
        num_experts=8,
        moe_intermediate_size=256,
        shared_experts=0,
        dtype="bfloat16",
        quant="none",
        expert_format="stacked",
    ),
    "tiny-fp8": ModelSpec(
        name="tiny-fp8",
        num_layers=2,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        num_kv_heads=4,
        head_dim=64,
        vocab_size=1024,
        num_experts=0,
        dtype="bfloat16",
        quant="fp8-block",
        block_shape=(128, 128),
    ),
    "tiny-gpt-oss": ModelSpec(
        name="tiny-gpt-oss",
        num_layers=2,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        vocab_size=1024,
        num_experts=8,
        moe_intermediate_size=256,
        dtype="bfloat16",
        quant="none",
        expert_format="preserve-fused",
    ),
}


@dataclass(frozen=True)
class LogicalTensorSpec:
    name: str
    global_shape: tuple[int, ...]
    dtype: str
    role: str
    layer_idx: Optional[int]
    expert_id: Optional[int]
    shard_kind: str  # "col" | "row" | "replicated" | "vocab_col" | "expert_col" | "expert_row" | "expert_fused" | "scale_col" | "scale_row"
    preserve_fused: bool = False
    block_shape: Optional[tuple[int, int]] = None
    parent_weight: Optional[str] = None
    is_kv: bool = False


@dataclass
class TrainerTopology:
    backend: str  # "megatron" | "fsdp2" | "veomni"
    world_size: int
    tp: int = 1
    pp: int = 1
    cp: int = 1
    dp: int = 1
    vpp: int = 1
    ep: int = 1
    etp: int = 1
    edp: int = 1
    fsdp: int = -1
    ulysses: int = 1
    dp_replicate: int = 1
    expert_block_mesh: int = 1
    stage_layers: tuple[tuple[int, ...], ...] = ()
    rank_table: list[dict[str, int]] = field(default_factory=list)


@dataclass
class RolloutTopology:
    world_size: int
    tp: int = 1
    pp: int = 1
    dp: int = 1
    replicas: int = 1
    ep: int = 1
    ep_layout: str = "contiguous"  # "contiguous" | "strided"
    demand: str = "scatter"  # "whole" | "ownership" | "scatter"
    merged_qkv: bool = False
    strided_gate_up: bool = False
    stage_layers: tuple[tuple[int, ...], ...] = ()
    expert_map: Optional[dict[int, list[int]]] = None
    rank_table: list[dict[str, int]] = field(default_factory=list)


@dataclass
class PlanGenConfig:
    scenario: str
    model: ModelSpec
    # Trainer
    train_backend: str = "megatron"
    train_world_size: Optional[int] = None
    train_dp: Optional[int] = None
    train_tp: int = 1
    train_pp: int = 1
    train_cp: int = 1
    train_vpp: int = 1
    train_ep: int = 1
    train_etp: int = 1
    train_fsdp: int = -1
    train_ulysses: int = 1
    train_stage_layers: Optional[list[int]] = None
    emit_replicas: bool = False
    # Rollout
    rollout_world_size: Optional[int] = None
    rollout_tp: int = 1
    rollout_pp: int = 1
    rollout_dp: int = 1
    rollout_replicas: int = 1
    rollout_ep: int = 1
    rollout_ep_layout: str = "contiguous"
    rollout_stage_layers: Optional[list[int]] = None
    rollout_expert_map: Optional[dict[int, list[int]]] = None
    demand: str = "scatter"
    merged_qkv: bool = False
    strided_gate_up: bool = False
    # Planner
    bucket_bytes: int = 64 * 1024 * 1024
    layout_mode: str = "canonical"
    align: int = DEFAULT_ALIGN
    num_buffers: int = 2
    recv_buffers: int = 2
    deterministic_order: bool = False
    # Guards
    max_targets: int = 500_000
    max_shards: int = 500_000




def parse_block_shape(raw: str) -> tuple[int, int]:
    parts = raw.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected --block-shape RxC (e.g. 128x128), got {raw!r}")
    br, bc = int(parts[0]), int(parts[1])
    if br < 1 or bc < 1:
        raise ValueError(f"block_shape must be positive, got {raw!r}")
    return (br, bc)


def load_model_spec_from_hf_config(path: str | Path) -> ModelSpec:
    """Safely parse a local HuggingFace model directory (reads config.json) or config.json file.

    Read-only JSON parsing: never downloads weights, constructs models, or runs remote code.
    Supports both flat causal-LM configs and multimodal configs with a nested ``text_config``.
    """
    p = Path(path)
    if p.is_dir():
        p = p / "config.json"
    if not p.is_file():
        raise FileNotFoundError(f"HF config JSON not found at: {p} (from --model-path {path!r})")
    top = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(top, dict):
        raise ValueError(f"HF config at {p} must be a JSON object")

    # Unwrap nested text_config (e.g. Qwen3.5-MoE / VL conditional generation models)
    if "num_hidden_layers" not in top and isinstance(top.get("text_config"), dict):
        data = dict(top["text_config"])
        for inherit_key in ("tie_word_embeddings", "quantization_config", "dtype", "torch_dtype"):
            if inherit_key not in data and inherit_key in top:
                data[inherit_key] = top[inherit_key]
        arch = str(top.get("model_type") or data.get("model_type") or p.parent.name)
    else:
        data = top
        arch = str(data.get("model_type") or p.parent.name)

    required_keys = ("num_hidden_layers", "hidden_size", "num_attention_heads")
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise ValueError(
            f"HF config {p} missing required fields {missing}; supply explicit overrides or use --spec."
        )

    num_layers = int(data["num_hidden_layers"])
    hidden_size = int(data["hidden_size"])
    num_heads = int(data["num_attention_heads"])
    num_kv_heads = int(data.get("num_key_value_heads", num_heads))
    head_dim = int(data.get("head_dim", hidden_size // num_heads))
    intermediate_size = int(data.get("intermediate_size", hidden_size * 4))
    vocab_size = int(data.get("vocab_size", 32000))
    num_experts = int(
        data.get("num_experts")
        or data.get("num_local_experts")
        or data.get("n_routed_experts")
        or 0
    )
    moe_inter = int(data.get("moe_intermediate_size", intermediate_size))
    dense_layers = int(data.get("first_k_dense_replace", 0))
    if "n_shared_experts" in data and data["n_shared_experts"] is not None:
        shared_experts = int(data["n_shared_experts"])
    elif data.get("shared_expert_intermediate_size"):
        se_inter = int(data["shared_expert_intermediate_size"])
        shared_experts = max(1, se_inter // max(moe_inter, 1))
    else:
        shared_experts = 0
    tie_emb = bool(data.get("tie_word_embeddings", False))
    preserve_fused = arch in ("gpt_oss", "gpt-oss")
    expert_format = "preserve-fused" if preserve_fused else ("stacked" if num_experts > 0 else "per-expert")

    raw_dtype = str(data.get("dtype") or data.get("torch_dtype") or "bfloat16").removeprefix("torch.")
    if raw_dtype not in ("bfloat16", "float16", "float32"):
        raw_dtype = "bfloat16"

    quant = "none"
    block_shape = (128, 128)
    qcfg = data.get("quantization_config")
    if isinstance(qcfg, dict) and str(qcfg.get("quant_method", "")).lower() in ("fp8", "compressed-tensors"):
        quant = "fp8-block"
        bs = qcfg.get("weight_block_size")
        if isinstance(bs, list) and len(bs) == 2:
            block_shape = (int(bs[0]), int(bs[1]))

    spec = ModelSpec(
        name=f"hf_{arch}",
        num_layers=num_layers,
        dense_layers=dense_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        num_experts=num_experts,
        moe_intermediate_size=moe_inter,
        shared_experts=shared_experts,
        dtype=raw_dtype,
        quant=quant,
        block_shape=block_shape,
        expert_format=expert_format,
        tie_word_embeddings=tie_emb,
    )
    spec.validate()
    return spec




def config_from_dict(d: Mapping[str, Any]) -> PlanGenConfig:
    model_path = d.get("model_path") or d.get("hf_config")
    if "preset" in d and d["preset"]:
        if d["preset"] not in PRESETS:
            raise ValueError(f"Unknown preset {d['preset']!r}; choose from {sorted(PRESETS)}")
        model = ModelSpec(**asdict(PRESETS[d["preset"]]))
    elif model_path:
        model = load_model_spec_from_hf_config(model_path)
    else:
        model = ModelSpec(**asdict(PRESETS["tiny-dense"]))

    m_override = d.get("model") if isinstance(d.get("model"), Mapping) else {}
    for k in (
        "name",
        "num_layers",
        "dense_layers",
        "hidden_size",
        "intermediate_size",
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "vocab_size",
        "num_experts",
        "moe_intermediate_size",
        "shared_experts",
        "dtype",
        "quant",
        "expert_format",
        "tie_word_embeddings",
    ):
        val = m_override.get(k, d.get(k))
        if val is not None:
            setattr(model, k, val)
    bs_val = m_override.get("block_shape", d.get("block_shape"))
    if bs_val is not None:
        model.block_shape = parse_block_shape(bs_val) if isinstance(bs_val, str) else (int(bs_val[0]), int(bs_val[1]))

    if "bucket_bytes" in d and d["bucket_bytes"] is not None:
        bucket_bytes = int(d["bucket_bytes"])
    elif "bucket_mib" in d and d["bucket_mib"] is not None:
        bucket_bytes = int(round(float(d["bucket_mib"]) * 1024 * 1024))
    else:
        bucket_bytes = 64 * 1024 * 1024

    scenario = str(d.get("scenario") or f"{model.name}_{d.get('train_backend', 'megatron')}")
    return PlanGenConfig(
        scenario=scenario,
        model=model,
        train_backend=str(d.get("train_backend", "megatron")),
        train_world_size=d.get("train_world_size"),
        train_dp=d.get("train_dp"),
        train_tp=int(d.get("train_tp", 1)),
        train_pp=int(d.get("train_pp", 1)),
        train_cp=int(d.get("train_cp", 1)),
        train_vpp=int(d.get("train_vpp", 1)),
        train_ep=int(d.get("train_ep", 1)),
        train_etp=int(d.get("train_etp", 1)),
        train_fsdp=int(d.get("train_fsdp", -1)),
        train_ulysses=int(d.get("train_ulysses", 1)),
        train_stage_layers=d.get("train_stage_layers"),
        emit_replicas=bool(d.get("emit_replicas", False)),
        rollout_world_size=d.get("rollout_world_size"),
        rollout_tp=int(d.get("rollout_tp", 1)),
        rollout_pp=int(d.get("rollout_pp", 1)),
        rollout_dp=int(d.get("rollout_dp", 1)),
        rollout_replicas=int(d.get("rollout_replicas", 1)),
        rollout_ep=int(d.get("rollout_ep", 1)),
        rollout_ep_layout=str(d.get("rollout_ep_layout", "contiguous")),
        rollout_stage_layers=d.get("rollout_stage_layers"),
        rollout_expert_map=d.get("rollout_expert_map"),
        demand=str(d.get("demand", "scatter")),
        merged_qkv=bool(d.get("merged_qkv", False)),
        strided_gate_up=bool(d.get("strided_gate_up", False)),
        bucket_bytes=bucket_bytes,
        layout_mode=str(d.get("layout_mode", d.get("layout", "canonical"))),
        align=int(d.get("align", DEFAULT_ALIGN)),
        num_buffers=int(d.get("num_buffers", 2)),
        recv_buffers=int(d.get("recv_buffers", 2)),
        deterministic_order=bool(d.get("deterministic_order", False)),
        max_targets=int(d.get("max_targets", 500_000)),
        max_shards=int(d.get("max_shards", 500_000)),
    )


