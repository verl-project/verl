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
"""CPU unit and loopback E2E tests for Stage-1 sharded block quantization and unified HF shard export.

Covers:
1. BF16 passthrough + ``preserve_dtype`` FP32 preservation on unified ``get_per_tensor_param_shard``.
2. Native ``compressed-tensors`` (e.g. Kimi-K3) and verl override quantization
   (``MXFP8``, ``MXFP4``, ``FP8_BLOCK``, mixed ``MXFP8 + MXFP4``, SGLang MXFP8) across
   FSDP/VeOmni ``BlockPlacement`` (``Shard(0)``, HSDP, ``EP+FSDP Shard(1)``) and
   Megatron ``BlockPlacement`` / ``IndexedPlacement`` (TP Column/RowParallel + interleaved runs).
3. Native ``Fp8Config`` and DeepSeek-V4 / DeepSeek-V4.1 ``quantization_config``
   (32x32 UE8M0 FP8 dense + 1x32 E8M0 FP4 routed experts + EP ownership filtering).
4. Stage-1 strict non-crossing block-boundary fail-fast ``ValueError`` assertions.
5. Open-VeOmni ``ExportNameMapper`` + ``veomni_shard_export`` + ``delta_sync`` integration.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch

from verl.checkpoint_engine import CheckpointEngineRegistry, ShardedP2PCheckpointEngine
from verl.checkpoint_engine.sharded_p2p.installer import BoxSource, WeightInstaller
from verl.workers.engine.hf_shard import ShardSpecHFShardSource
from verl.workers.engine.spec import BlockPlacement, IndexedPlacement, ShardSpec
from verl.workers.engine.utils import _hf_entry_identity, hf_delta_export, prime_delta_snapshots
from verl.workers.qat.compressed_tensors import (
    CompressedTensorsWeightQuantizer,
    Fp8ConfigWeightQuantizer,
    SGLangMxfp8WeightQuantizer,
    build_compressed_tensors_config,
    dispatch_rollout_weight_quantizer,
)
from verl.workers.qat.sharded_quant import (
    BlockQuantRecipe,
    index_runs_1d,
    quantize_2d_tensor,
    quantize_param_shard,
)
from verl.workers.rollout.vllm.utils.box_source import OwnershipFilterBoxSource


def _assert_bit_exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape, f"shape mismatch: {actual.shape} vs {expected.shape}"
    assert actual.dtype == expected.dtype, f"dtype mismatch: {actual.dtype} vs {expected.dtype}"
    if actual.element_size() == 1:
        torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8), atol=0, rtol=0)
    else:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _make_ep_box_source(local_experts: dict[int, list[int]], names: list[str]) -> OwnershipFilterBoxSource:
    """Build a real OwnershipFilterBoxSource for a fake vLLM model with given per-layer local experts."""
    import torch.nn as nn

    class _FakeMoE(nn.Module):
        def __init__(self, emap: list[int]):
            super().__init__()
            self.expert_map_manager = SimpleNamespace(expert_map=torch.tensor(emap, dtype=torch.int32))

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleDict()
            max_e = max((max(v) for v in local_experts.values() if v), default=0) + 1
            for lid, owned in local_experts.items():
                emap = [owned.index(e) if e in owned else -1 for e in range(max_e)]
                layer = nn.Module()
                layer.ffn = nn.Module()
                layer.ffn.experts = _FakeMoE(emap)
                self.layers[str(lid)] = layer

    vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=False, pipeline_parallel_size=1, enable_expert_parallel=True)
    )
    return OwnershipFilterBoxSource(_FakeModel(), {n: () for n in names}, vllm_config=vllm_cfg)


async def _run_loopback_sync(
    trainer_models: list[object],
    *,
    num_generators: int = 1,
    gen_local_experts: list[dict[int, list[int]] | None] | None = None,
    bucket_size: int = 65536,
    rollout_dtype: torch.dtype = torch.bfloat16,
    steps: tuple[int, ...] = (1,),
) -> list[list[dict[str, torch.Tensor]]]:
    num_trainers = len(trainer_models)
    sources = [ShardSpecHFShardSource(m, cast_fp32_to=rollout_dtype) for m in trainer_models]
    all_groups = [s.plan() for s in sources]
    windows = ShardedP2PCheckpointEngine.compile_plan(all_groups, bucket_size=bucket_size)

    trainers = [
        CheckpointEngineRegistry.new(
            "sharded_p2p",
            bucket_size=bucket_size,
            is_master=(r == 0),
            device="cpu",
            p2p_backend="loopback",
        )
        for r in range(num_trainers)
    ]
    generators = [
        CheckpointEngineRegistry.new(
            "sharded_p2p",
            bucket_size=bucket_size,
            is_master=False,
            device="cpu",
            p2p_backend="loopback",
        )
        for _ in range(num_generators)
    ]

    metas = [t.prepare(rank=i, role="trainer") for i, t in enumerate(trainers)] + [
        g.prepare(rank=num_trainers + j, role="rollout") for j, g in enumerate(generators)
    ]
    tkw, gkw = ShardedP2PCheckpointEngine.build_topology(num_trainers, num_generators, metas, windows=windows)
    for i, t in enumerate(trainers):
        t.init_process_group(**{k: v[i] for k, v in tkw.items()})
    for j, g in enumerate(generators):
        g.init_process_group(**{k: v[j] for k, v in gkw.items()})

    resolved_bs: list[BoxSource | None] = [None] * num_generators
    if gen_local_experts is not None:
        for j, (g, local_exp) in enumerate(zip(generators, gen_local_experts, strict=True)):
            if local_exp is not None:
                names = list(g._ensure_puller().tensor_metas().keys())
                resolved_bs[j] = _make_ep_box_source(local_exp, names)

    per_step: list[list[dict[str, torch.Tensor]]] = []
    try:
        for step in steps:

            async def _recv_all(
                gen: ShardedP2PCheckpointEngine,
                bs: BoxSource | None,
                *,
                _step: int = step,
            ) -> dict[str, torch.Tensor]:
                out: dict[str, torch.Tensor] = {}
                if bs is None:
                    async for name, w in gen.receive_weights(global_steps=_step):
                        out[name] = w.clone()
                else:

                    def _on_fb(batch: list[tuple[str, torch.Tensor]]) -> None:
                        for name, w in batch:
                            out[name] = w.clone()

                    installer = WeightInstaller(bs, device="cpu", on_fallback=_on_fb)
                    await gen._ensure_puller().pull_stream(session_id=_step, installer=installer, box_source=bs)
                return out

            send_tasks = [
                asyncio.create_task(t.send_weights(src, global_steps=step))
                for t, src in zip(trainers, sources, strict=True)
            ]
            recv_tasks = [asyncio.create_task(_recv_all(g, bs)) for g, bs in zip(generators, resolved_bs, strict=True)]
            results = await asyncio.gather(*send_tasks, *recv_tasks)
            per_step.append(results[num_trainers:])
    finally:
        for eng in (*trainers, *generators):
            eng.finalize()
            eng.close()
    return per_step


def _expected_quantized_reference(
    full_tensors: dict[str, torch.Tensor],
    quantizer,
    *,
    preserve_dtype_names: set[str] | None = None,
    rollout_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Compute full-tensor reference outputs directly from ``quantizer.recipe_for_shard``."""
    preserve = preserve_dtype_names or set()
    out: dict[str, torch.Tensor] = {}
    for name, full in full_tensors.items():
        recipe = None if quantizer is None else quantizer.recipe_for_shard(name, tuple(full.shape), full.dtype)
        if recipe is None:
            out[name] = full.clone() if name in preserve else full.to(rollout_dtype)
            continue
        q, s = quantize_2d_tensor(full, recipe)
        prefix = name[: -len("weight")]
        out[prefix + recipe.weight_key] = q
        out[prefix + recipe.scale_key] = s
    return out


class _UnifiedBlockTrainer:
    """Fake VeOmni/FSDP2 trainer exercising Shard(0), HSDP replicas, and EP+FSDP Shard(1)."""

    def __init__(
        self,
        full_tensors: dict[str, torch.Tensor],
        rank: int,
        world_size: int,
        *,
        quantizer=None,
        shard_dim_by_name: dict[str, int] | None = None,
        hsdp_replicas: int = 1,
        preserve_dtype_names: set[str] | None = None,
        model_type: str = "qwen3",
    ) -> None:
        self.full_tensors = full_tensors
        self.rank = rank
        self.world_size = world_size
        self._rollout_weight_quantizer = quantizer
        self.shard_dim_by_name = shard_dim_by_name or {}
        self.hsdp_replicas = hsdp_replicas
        self.preserve_dtype_names = preserve_dtype_names or set()
        self.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))

    def get_per_tensor_param_shard(self, with_indices: bool = True, meta_only: bool = False):
        shard_size = self.world_size // self.hsdp_replicas
        replica_id = self.rank // shard_size
        shard_rank = self.rank % shard_size

        def _gen():
            for name, full in self.full_tensors.items():
                preserve = name in self.preserve_dtype_names
                if full.ndim == 2:
                    sdim = self.shard_dim_by_name.get(name, 0)
                    dim_len = full.shape[sdim]
                    chunk = dim_len // shard_size
                    start = shard_rank * chunk
                    if sdim == 0:
                        local = (
                            torch.empty((chunk * full.shape[1],), dtype=full.dtype, device="meta")
                            if meta_only
                            else full[start : start + chunk, :].contiguous()
                        )
                        place = BlockPlacement((chunk, full.shape[1]), (start, 0), tuple(full.shape))
                    else:
                        local = (
                            torch.empty((full.shape[0] * chunk,), dtype=full.dtype, device="meta")
                            if meta_only
                            else full[:, start : start + chunk].contiguous()
                        )
                        place = BlockPlacement((full.shape[0], chunk), (0, start), tuple(full.shape))
                    spec = ShardSpec(
                        full_shape=tuple(full.shape),
                        place=place,
                        contributes=(replica_id == 0),
                        preserve_dtype=preserve,
                    )
                else:
                    local = (
                        torch.empty((full.numel(),), dtype=full.dtype, device="meta")
                        if meta_only
                        else full.contiguous()
                    )
                    place = BlockPlacement(tuple(full.shape), tuple([0] * full.ndim), tuple(full.shape))
                    spec = ShardSpec(
                        full_shape=tuple(full.shape),
                        place=place,
                        contributes=(self.rank == 0),
                        preserve_dtype=preserve,
                    )
                yield name, local, spec

        return _gen(), None


class _UnifiedMegatronTrainer:
    """Fake Megatron trainer exercising TP ColumnParallel, RowParallel, and IndexedPlacement."""

    def __init__(
        self,
        full_tensors: dict[str, torch.Tensor],
        rank: int,
        world_size: int,
        *,
        quantizer=None,
        mode_by_name: dict[str, str] | None = None,
        preserve_dtype_names: set[str] | None = None,
    ) -> None:
        self.full_tensors = full_tensors
        self.rank = rank
        self.world_size = world_size
        self._rollout_weight_quantizer = quantizer
        self.mode_by_name = mode_by_name or {}
        self.preserve_dtype_names = preserve_dtype_names or set()

    def get_per_tensor_param_shard(self, with_indices: bool = True):
        def _gen():
            for name, full in self.full_tensors.items():
                preserve = name in self.preserve_dtype_names
                mode = self.mode_by_name.get(name, "col")
                if full.ndim == 2 and mode == "col":
                    rows = full.shape[0] // self.world_size
                    r0 = self.rank * rows
                    local = full[r0 : r0 + rows, :].contiguous()
                    place = BlockPlacement((rows, full.shape[1]), (r0, 0), tuple(full.shape))
                    spec = ShardSpec(
                        full_shape=tuple(full.shape), place=place, contributes=True, preserve_dtype=preserve
                    )
                elif full.ndim == 2 and mode == "row":
                    cols = full.shape[1] // self.world_size
                    c0 = self.rank * cols
                    local = full[:, c0 : c0 + cols].contiguous()
                    place = BlockPlacement((full.shape[0], cols), (0, c0), tuple(full.shape))
                    spec = ShardSpec(
                        full_shape=tuple(full.shape), place=place, contributes=True, preserve_dtype=preserve
                    )
                elif full.ndim == 2 and mode == "indexed_1x32":
                    # Interleaved 32-element horizontal strips per rank (non-rectangular IndexedPlacement).
                    flat = full.contiguous().view(-1)
                    n_blocks = flat.numel() // 32
                    idx = torch.cat(
                        [
                            torch.arange(b * 32, (b + 1) * 32, dtype=torch.int64)
                            for b in range(self.rank, n_blocks, self.world_size)
                        ]
                    )
                    local = flat[idx].contiguous()
                    runs = index_runs_1d(idx)
                    place = IndexedPlacement(
                        full_shape=tuple(full.shape), runs=runs, indices=idx if with_indices else None
                    )
                    spec = ShardSpec(
                        full_shape=tuple(full.shape), place=place, contributes=True, preserve_dtype=preserve
                    )
                else:
                    local = full.contiguous()
                    place = BlockPlacement(tuple(full.shape), tuple([0] * full.ndim), tuple(full.shape))
                    spec = ShardSpec(
                        full_shape=tuple(full.shape),
                        place=place,
                        contributes=(self.rank == 0),
                        preserve_dtype=preserve,
                    )
                yield name, local, spec

        return _gen(), None


# ---------------------------------------------------------------------------
# 1. BF16 passthrough + preserve_dtype FP32 on unified get_per_tensor_param_shard
# ---------------------------------------------------------------------------


def test_bf16_sharded_p2p_unified_veomni_and_megatron():
    g = torch.Generator().manual_seed(11)
    full = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 64, generator=g, dtype=torch.float32),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
        "layers.0.attn.attn_sink": torch.randn(16, generator=g, dtype=torch.float32),
    }
    preserve = {"layers.0.attn.attn_sink"}
    expected = _expected_quantized_reference(full, None, preserve_dtype_names=preserve, rollout_dtype=torch.bfloat16)

    # VeOmni/FSDP HSDP (2 replicas x 2 shards = 4 ranks)
    veomni_trainers = [
        _UnifiedBlockTrainer(
            full,
            rank=r,
            world_size=4,
            hsdp_replicas=2,
            shard_dim_by_name={"model.layers.0.self_attn.o_proj.weight": 1},
            preserve_dtype_names=preserve,
        )
        for r in range(4)
    ]
    res_v = asyncio.run(_run_loopback_sync(veomni_trainers, steps=(1, 2)))
    for step_res in res_v:
        got = step_res[0]
        assert set(got.keys()) == set(expected.keys())
        for k, exp in expected.items():
            _assert_bit_exact(got[k], exp)

    # Megatron TP Column + RowParallel (2 ranks)
    mcore_trainers = [
        _UnifiedMegatronTrainer(
            full,
            rank=r,
            world_size=2,
            mode_by_name={
                "model.layers.0.self_attn.q_proj.weight": "col",
                "model.layers.0.self_attn.o_proj.weight": "row",
            },
            preserve_dtype_names=preserve,
        )
        for r in range(2)
    ]
    res_m = asyncio.run(_run_loopback_sync(mcore_trainers, steps=(1, 2)))
    for step_res in res_m:
        got = step_res[0]
        assert set(got.keys()) == set(expected.keys())
        for k, exp in expected.items():
            _assert_bit_exact(got[k], exp)


# ---------------------------------------------------------------------------
# 2. Compressed-Tensors (native Kimi-K3 + verl override + SGLang MXFP8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    ["mxfp8", "mxfp4", "fp8_block_128", "mixed_kimi_k3", "sglang_mxfp8"],
)
def test_compressed_tensors_sharded_p2p_e2e_bit_exact(case):
    pytest.importorskip("compressed_tensors")
    g = torch.Generator().manual_seed(42)

    if case == "fp8_block_128":
        ct_cfg = build_compressed_tensors_config(linear="FP8_BLOCK", moe="FP8_BLOCK", ignore=[], config_file=None)
        quantizer = CompressedTensorsWeightQuantizer(ct_cfg)
        full = {
            "model.layers.0.self_attn.q_proj.weight": torch.randn(256, 256, generator=g, dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.0.gate_proj.weight": torch.randn(256, 256, generator=g, dtype=torch.bfloat16),
            "lm_head.weight": torch.randn(32, 64, generator=g, dtype=torch.bfloat16),
        }
    elif case == "mxfp8":
        ct_cfg = build_compressed_tensors_config(linear="MXFP8", moe="MXFP8", ignore=[], config_file=None)
        quantizer = CompressedTensorsWeightQuantizer(ct_cfg)
        full = {
            "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 128, generator=g, dtype=torch.bfloat16),
            "model.layers.0.self_attn.o_proj.weight": torch.randn(64, 128, generator=g, dtype=torch.bfloat16),
            "model.layers.0.input_layernorm.weight": torch.randn(64, generator=g, dtype=torch.bfloat16),
        }
    elif case == "mxfp4":
        ct_cfg = build_compressed_tensors_config(linear=None, moe="MXFP4", ignore=[], config_file=None)
        quantizer = CompressedTensorsWeightQuantizer(ct_cfg)
        full = {
            "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 128, generator=g, dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.0.down_proj.weight": torch.randn(64, 128, generator=g, dtype=torch.bfloat16),
            "model.embed_tokens.weight": torch.randn(32, 64, generator=g, dtype=torch.bfloat16),
        }
    elif case == "mixed_kimi_k3":
        # Native Kimi-K3 style compressed-tensors: MXFP8 dense + MXFP4 routed experts (w1/w2/w3)
        ct_cfg = build_compressed_tensors_config(linear="MXFP8", moe="MXFP4", ignore=[], config_file=None)
        quantizer = CompressedTensorsWeightQuantizer(ct_cfg)
        full = {
            "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 128, generator=g, dtype=torch.bfloat16),
            "model.layers.0.block_sparse_moe.experts.0.w1.weight": torch.randn(
                64, 128, generator=g, dtype=torch.bfloat16
            ),
            "model.layers.0.block_sparse_moe.experts.0.w2.weight": torch.randn(
                64, 128, generator=g, dtype=torch.bfloat16
            ),
            "model.layers.0.block_sparse_moe.experts.1.w3.weight": torch.randn(
                64, 128, generator=g, dtype=torch.bfloat16
            ),
            "model.layers.0.block_sparse_moe.gate.weight": torch.randn(4, 64, generator=g, dtype=torch.bfloat16),
            "lm_head.weight": torch.randn(32, 64, generator=g, dtype=torch.bfloat16),
        }
    else:
        ct_cfg = build_compressed_tensors_config(linear="MXFP8", moe="MXFP8", ignore=[], config_file=None)
        quantizer = SGLangMxfp8WeightQuantizer(ct_cfg)
        full = {
            "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 128, generator=g, dtype=torch.bfloat16),
            "lm_head.weight": torch.randn(32, 64, generator=g, dtype=torch.bfloat16),
        }

    expected = _expected_quantized_reference(full, quantizer)

    # A) VeOmni/FSDP HSDP (2 replicas x 2 shard ranks = 4 ranks) + EP Shard(1) on experts
    shard_dims = {k: (1 if ".experts." in k else 0) for k in full}
    veomni_trainers = [
        _UnifiedBlockTrainer(
            full,
            rank=r,
            world_size=4,
            hsdp_replicas=2,
            quantizer=quantizer,
            shard_dim_by_name=shard_dims,
        )
        for r in range(4)
    ]
    res_v = asyncio.run(_run_loopback_sync(veomni_trainers, steps=(1, 2)))
    for step_res in res_v:
        got = step_res[0]
        assert set(got.keys()) == set(expected.keys())
        for k, exp in expected.items():
            _assert_bit_exact(got[k], exp)

    # B) Megatron TP ColumnParallel + RowParallel (non-rectangular multi-rank IndexedPlacement
    #    is covered end-to-end with real Gloo in test_shard_spec_multirank_gloo_indexed_quant_pp_and_stage2).
    modes = {}
    for k in full:
        if k.endswith("o_proj.weight") or ".w2." in k or "down_proj" in k:
            modes[k] = "row"
        else:
            modes[k] = "col"
    mcore_trainers = [
        _UnifiedMegatronTrainer(full, rank=r, world_size=2, quantizer=quantizer, mode_by_name=modes) for r in range(2)
    ]
    res_m = asyncio.run(_run_loopback_sync(mcore_trainers, steps=(1, 2)))
    for step_res in res_m:
        got = step_res[0]
        assert set(got.keys()) == set(expected.keys())
        for k, exp in expected.items():
            _assert_bit_exact(got[k], exp)


# ---------------------------------------------------------------------------
# 3. DeepSeek-V4.1 & DeepSeek-V4 native quantization_config + generic Fp8Config
# ---------------------------------------------------------------------------


def test_deepseek_v41_native_quant_sharded_p2p_e2e_and_ep_filtering():
    dsv41_qcfg = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }
    model_cfg = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="deepseek_v41", quantization_config=dsv41_qcfg),
        local_path=None,
    )
    rollout_cfg = SimpleNamespace(
        name="vllm",
        quantization=None,
        checkpoint_engine=SimpleNamespace(backend="sharded_p2p"),
    )
    quantizer = dispatch_rollout_weight_quantizer(model_config=model_cfg, rollout_config=rollout_cfg)
    assert isinstance(quantizer, Fp8ConfigWeightQuantizer)
    assert quantizer.supports_sharded_quant

    g = torch.Generator().manual_seed(77)
    full = {
        "embed.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
        "layers.0.attn.wq_a.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
        "layers.0.attn.wo_b.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
        "layers.0.attn.attn_sink": torch.randn(16, generator=g, dtype=torch.float32),
        "layers.0.ffn.gate.bias": torch.randn(4, generator=g, dtype=torch.float32),
        "layers.0.ffn.shared_experts.w1.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
        "layers.0.ffn.experts.0.w1.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
        "layers.0.ffn.experts.0.w2.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
        "layers.0.ffn.experts.1.w3.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
        "layers.0.ffn.experts.2.w1.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
        "layers.0.ffn.experts.3.w2.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
    }
    preserve = {"layers.0.attn.attn_sink", "layers.0.ffn.gate.bias"}
    expected = _expected_quantized_reference(full, quantizer, preserve_dtype_names=preserve)

    # Verify exact DeepSeek-V4.1 wire dtypes & names
    assert expected["layers.0.attn.wq_a.weight"].dtype == torch.float8_e4m3fn
    assert expected["layers.0.attn.wq_a.scale"].dtype == torch.float8_e8m0fnu
    assert expected["layers.0.attn.wq_a.scale"].shape == (2, 2)
    assert expected["layers.0.ffn.experts.0.w1.weight"].dtype == torch.uint8
    assert expected["layers.0.ffn.experts.0.w1.weight"].shape == (64, 32)
    assert expected["layers.0.ffn.experts.0.w1.scale"].dtype == torch.uint8
    assert expected["layers.0.ffn.experts.0.w1.scale"].shape == (64, 2)
    assert expected["layers.0.attn.attn_sink"].dtype == torch.float32
    assert expected["layers.0.ffn.gate.bias"].dtype == torch.float32
    assert expected["embed.weight"].dtype == torch.bfloat16

    # 2 rollout EP workers: worker 0 owns experts {0, 1}, worker 1 owns experts {2, 3}.
    gen_local_experts = [{0: [0, 1]}, {0: [2, 3]}]
    trainers = [
        _UnifiedBlockTrainer(
            full,
            rank=r,
            world_size=2,
            quantizer=quantizer,
            shard_dim_by_name={"layers.0.attn.wo_b.weight": 1, "layers.0.ffn.experts.0.w2.weight": 1},
            preserve_dtype_names=preserve,
            model_type="deepseek_v41",
        )
        for r in range(2)
    ]
    res = asyncio.run(_run_loopback_sync(trainers, num_generators=2, gen_local_experts=gen_local_experts, steps=(1, 2)))
    for step_res in res:
        got0, got1 = step_res
        # Worker 0 receives dense + experts 0,1 (.weight and .scale) and NEVER experts 2,3
        assert not any(".experts.2." in k or ".experts.3." in k for k in got0)
        assert "layers.0.ffn.experts.0.w1.weight" in got0
        assert "layers.0.ffn.experts.0.w1.scale" in got0
        assert "layers.0.ffn.experts.1.w3.scale" in got0
        # Worker 1 receives dense + experts 2,3 (.weight and .scale) and NEVER experts 0,1
        assert not any(".experts.0." in k or ".experts.1." in k for k in got1)
        assert "layers.0.ffn.experts.2.w1.weight" in got1
        assert "layers.0.ffn.experts.2.w1.scale" in got1
        assert "layers.0.ffn.experts.3.w2.scale" in got1
        for k, v in got0.items():
            _assert_bit_exact(v, expected[k])
        for k, v in got1.items():
            _assert_bit_exact(v, expected[k])


def test_deepseek_v4_fp8_experts_and_generic_fp8_config():
    # DeepSeek-V4 with expert_dtype="fp8" uses FP32 UE8M0 scales and quantizes mtp.*.main_proj.weight
    dsv4_qcfg = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp8",
    }
    q_dsv4 = Fp8ConfigWeightQuantizer(dsv4_qcfg, model_types={"deepseek_v4"})
    r_mtp = q_dsv4.recipe_for_shard("mtp.0.main_proj.weight", (64, 64), torch.bfloat16)
    r_exp = q_dsv4.recipe_for_shard("layers.0.ffn.experts.0.w1.weight", (64, 64), torch.bfloat16)
    assert r_mtp is not None and r_mtp.scale_dtype == torch.float32 and r_mtp.scale_fmt == "ue8m0"
    assert r_exp is not None and not r_exp.is_fp4 and r_exp.scale_dtype == torch.float32

    # DeepSeek-V4 defaults weight_block_size to [128, 128] (V4.1 defaults to [32, 32])
    # and honors top-level hf_config.expert_dtype over quantization_config.expert_dtype.
    from types import SimpleNamespace

    from verl.workers.qat import dispatch_rollout_weight_quantizer

    q_v4_default = dispatch_rollout_weight_quantizer(
        model_config=SimpleNamespace(
            local_path="/model",
            hf_config=SimpleNamespace(
                model_type="deepseek_v4",
                text_config=None,
                expert_dtype="fp4",
                quantization_config={"quant_method": "fp8"},
            ),
        ),
        rollout_config=SimpleNamespace(
            name="vllm",
            checkpoint_engine=SimpleNamespace(backend="sharded_p2p"),
            quantization=SimpleNamespace(linear=None, moe=None, ignore=[], config_file=None, moe_activation=None),
        ),
    )
    assert isinstance(q_v4_default, Fp8ConfigWeightQuantizer)
    r_v4_dense = q_v4_default.recipe_for_shard("layers.0.attn.wq_a.weight", (256, 256), torch.bfloat16)
    r_v4_exp = q_v4_default.recipe_for_shard("layers.0.ffn.experts.0.w1.weight", (64, 64), torch.bfloat16)
    assert r_v4_dense is not None and (r_v4_dense.block_rows, r_v4_dense.block_cols) == (128, 128)
    assert r_v4_dense.scale_dtype == torch.float8_e8m0fnu
    assert r_v4_exp is not None and r_v4_exp.is_fp4 and (r_v4_exp.block_rows, r_v4_exp.block_cols) == (1, 32)
    q_v41_default = Fp8ConfigWeightQuantizer({"quant_method": "fp8"}, model_types={"deepseek_v41"})
    r_v41_dense = q_v41_default.recipe_for_shard("layers.0.attn.wq_a.weight", (64, 64), torch.bfloat16)
    assert r_v41_dense is not None and (r_v41_dense.block_rows, r_v41_dense.block_cols) == (32, 32)

    # Generic native Fp8Config -> emits .weight_scale_inv and honors ignored_layers
    pytest.importorskip("compressed_tensors")
    native_fp8_cfg = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "ignored_layers": ["model.layers.0.mlp.gate"],
    }
    q_fp8 = Fp8ConfigWeightQuantizer(native_fp8_cfg)
    g = torch.Generator().manual_seed(99)
    full = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate.weight": torch.randn(32, 64, generator=g, dtype=torch.bfloat16),
    }
    expected = _expected_quantized_reference(full, q_fp8)
    assert "model.layers.0.self_attn.q_proj.weight_scale_inv" in expected
    assert expected["model.layers.0.self_attn.q_proj.weight_scale_inv"].dtype == torch.float32
    assert "model.layers.0.mlp.gate.weight_scale_inv" not in expected
    assert expected["model.layers.0.mlp.gate.weight"].dtype == torch.bfloat16

    trainers = [_UnifiedBlockTrainer(full, rank=r, world_size=2, quantizer=q_fp8) for r in range(2)]
    got = asyncio.run(_run_loopback_sync(trainers))[0][0]
    assert set(got.keys()) == set(expected.keys())
    for k, exp in expected.items():
        _assert_bit_exact(got[k], exp)


# ---------------------------------------------------------------------------
# 4. Stage-1 strict non-crossing block-boundary fail-fast assertions
# ---------------------------------------------------------------------------


def test_stage1_non_crossing_boundary_assertions():
    recipe_32x32 = BlockQuantRecipe(
        block_rows=32,
        block_cols=32,
        pack_factor=1,
        weight_dtype=torch.float8_e4m3fn,
        scale_dtype=torch.float8_e8m0fnu,
        scale_fmt="ue8m0",
        weight_key="weight",
        scale_key="scale",
        is_fp4=False,
    )
    recipe_1x32_fp4 = BlockQuantRecipe(
        block_rows=1,
        block_cols=32,
        pack_factor=2,
        weight_dtype=torch.uint8,
        scale_dtype=torch.uint8,
        scale_fmt="e8m0",
        weight_key="weight_packed",
        scale_key="weight_scale",
        is_fp4=True,
    )

    # 2D 32x32: r0 % 32 != 0
    with pytest.raises(ValueError, match="cross .* block boundaries"):
        quantize_param_shard(
            "layers.0.attn.wq_a.weight",
            torch.zeros(32, 64, dtype=torch.bfloat16),
            ShardSpec(full_shape=(96, 64), place=BlockPlacement((32, 64), (16, 0), (96, 64)), contributes=True),
            recipe_32x32,
        )

    # 2D 32x32: nr < 32 (nr % 32 != 0)
    with pytest.raises(ValueError, match="cross .* block boundaries"):
        quantize_param_shard(
            "layers.0.attn.wq_a.weight",
            torch.zeros(16, 64, dtype=torch.bfloat16),
            ShardSpec(full_shape=(64, 64), place=BlockPlacement((16, 64), (0, 0), (64, 64)), contributes=True),
            recipe_32x32,
        )

    # 2D 32x32: c0 % 32 != 0
    with pytest.raises(ValueError, match="cross .* block boundaries"):
        quantize_param_shard(
            "layers.0.attn.wo_b.weight",
            torch.zeros(64, 32, dtype=torch.bfloat16),
            ShardSpec(full_shape=(64, 96), place=BlockPlacement((64, 32), (0, 16), (64, 96)), contributes=True),
            recipe_32x32,
        )

    # 1x32 MXFP4: dim-1 cut crossing 32-element group boundary
    with pytest.raises(ValueError, match="cross .* block boundaries"):
        quantize_param_shard(
            "model.layers.0.mlp.experts.0.down_proj.weight",
            torch.zeros(32, 16, dtype=torch.bfloat16),
            ShardSpec(full_shape=(32, 64), place=BlockPlacement((32, 16), (0, 0), (32, 64)), contributes=True),
            recipe_1x32_fp4,
        )

    # IndexedPlacement: unaligned 1x32 run
    with pytest.raises(ValueError, match="Stage-1"):
        quantize_param_shard(
            "model.layers.0.self_attn.q_proj.weight",
            torch.zeros(24, dtype=torch.bfloat16),
            ShardSpec(
                full_shape=(4, 64),
                place=IndexedPlacement(full_shape=(4, 64), runs=((8, 0, 24),)),
                contributes=True,
            ),
            recipe_1x32_fp4,
        )

    # IndexedPlacement: non-rectangular runs (row 0 cols 0..31 + row 1 cols 32..63) cannot satisfy 2D block_rows > 1
    with pytest.raises(ValueError, match="rectangular"):
        quantize_param_shard(
            "layers.0.attn.wq_a.weight",
            torch.zeros(64, dtype=torch.bfloat16),
            ShardSpec(
                full_shape=(64, 64),
                place=IndexedPlacement(full_shape=(64, 64), runs=((0, 0, 32), (96, 32, 32))),
                contributes=True,
            ),
            recipe_32x32,
        )


# ---------------------------------------------------------------------------
# 5. Open-VeOmni ExportNameMapper + veomni_shard_export + delta_sync integration
# ---------------------------------------------------------------------------


def test_veomni_export_name_mappers_and_shard_export():
    veomni_ckpt = pytest.importorskip("veomni.models.checkpoint")
    from veomni.models.transformers.deepseek_v4.checkpoint_tensor_converter import (
        DeepseekV4CheckpointTensorConverter,
    )
    from veomni.models.transformers.deepseek_v41.checkpoint_tensor_converter import (
        DeepseekV41ReleaseSourceConverter,
        _build_release_key_map,
    )
    from veomni.models.transformers.kimi_k3.checkpoint_tensor_converter import (
        KimiK3CheckpointTensorConverter,
    )

    from verl.workers.engine.veomni.utils.veomni_utils import veomni_shard_export

    # --- A) Kimi-K3 ExportNameMapper + veomni_shard_export + Stage-1 MXFP8/MXFP4 ---
    pytest.importorskip("compressed_tensors")

    class _TinyKimiK3(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="kimi_k3")
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Module()])
            self.model.layers[0].self_attn = torch.nn.Module()
            self.model.layers[0].self_attn.q_proj = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            self.model.layers[0].block_sparse_moe = torch.nn.Module()
            self.model.layers[0].block_sparse_moe.experts = torch.nn.Module()
            self.model.layers[0].block_sparse_moe.experts.gate_up_proj = torch.nn.Parameter(
                torch.randn(2, 128, 64, dtype=torch.bfloat16)
            )
            self.model.layers[0].block_sparse_moe.experts.down_proj = torch.nn.Parameter(
                torch.randn(2, 64, 64, dtype=torch.bfloat16)
            )

        @staticmethod
        def _create_checkpoint_tensor_converter(_model=None):
            return KimiK3CheckpointTensorConverter(num_experts=2)

    kimi = _TinyKimiK3()
    mapper = veomni_ckpt.get_export_name_mapper(kimi)
    assert mapper is not None
    raw_shards = list(veomni_shard_export(kimi)[0])
    names = [n for n, _, _ in raw_shards]
    assert names == [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.block_sparse_moe.experts.0.w1.weight",
        "model.layers.0.block_sparse_moe.experts.0.w3.weight",
        "model.layers.0.block_sparse_moe.experts.1.w1.weight",
        "model.layers.0.block_sparse_moe.experts.1.w3.weight",
        "model.layers.0.block_sparse_moe.experts.0.w2.weight",
        "model.layers.0.block_sparse_moe.experts.1.w2.weight",
    ]
    # Verify exact gate/up split values
    shard_map = {n: t for n, t, _ in raw_shards}
    _assert_bit_exact(
        shard_map["model.layers.0.block_sparse_moe.experts.1.w1.weight"],
        kimi.model.layers[0].block_sparse_moe.experts.gate_up_proj.detach()[1, :64],
    )
    _assert_bit_exact(
        shard_map["model.layers.0.block_sparse_moe.experts.1.w3.weight"],
        kimi.model.layers[0].block_sparse_moe.experts.gate_up_proj.detach()[1, 64:],
    )

    # Pipe directly into Stage-1 quantizer (MXFP8 dense + MXFP4 routed experts)
    ct_q = CompressedTensorsWeightQuantizer(
        build_compressed_tensors_config(linear="MXFP8", moe="MXFP4", ignore=[], config_file=None)
    )
    q_shards = {n: (t, s) for n, t, s in ct_q.quantize_shards(veomni_shard_export(kimi)[0])}
    assert q_shards["model.layers.0.self_attn.q_proj.weight"][0].dtype == torch.float8_e4m3fn
    assert q_shards["model.layers.0.self_attn.q_proj.weight_scale"][0].dtype == torch.uint8
    assert q_shards["model.layers.0.block_sparse_moe.experts.0.w1.weight_packed"][0].dtype == torch.uint8
    assert q_shards["model.layers.0.block_sparse_moe.experts.0.w1.weight_packed"][1].full_shape == (64, 32)
    assert q_shards["model.layers.0.block_sparse_moe.experts.0.w1.weight_packed"][0].numel() == 64 * 32
    assert q_shards["model.layers.0.block_sparse_moe.experts.0.w1.weight_scale"][1].full_shape == (64, 2)
    assert q_shards["model.layers.0.block_sparse_moe.experts.0.w1.weight_scale"][0].numel() == 64 * 2

    # --- B) DeepSeek-V4.1 ExportNameMapper + veomni_shard_export + Fp8ConfigWeightQuantizer ---
    v41_text_cfg = SimpleNamespace(
        num_hidden_layers=1,
        num_nextn_predict_layers=0,
        engram_layer_ids=[],
        compress_ratios=[0],
    )
    v41_cfg = SimpleNamespace(
        model_type="deepseek_v41",
        text_config=v41_text_cfg,
        enable_vision=False,
        quantization_config={
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
    )
    exact_map, expert_prefixes = _build_release_key_map(v41_cfg, bare_backbone=False)

    class _TinyDSV41(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = v41_cfg
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(32, 64, dtype=torch.bfloat16)
            self.model.ngram = torch.nn.Module()
            self.model.ngram.table = torch.nn.Parameter(torch.zeros(8, 8, dtype=torch.bfloat16), requires_grad=False)
            self.model.layers = torch.nn.ModuleList([torch.nn.Module()])
            layer0 = self.model.layers[0]
            layer0.self_attn = torch.nn.Module()
            layer0.self_attn.wq_a = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            layer0.self_attn.attn_sink = torch.nn.Parameter(torch.randn(8, dtype=torch.float32))
            layer0.mlp = torch.nn.Module()
            layer0.mlp.experts = torch.nn.Module()
            layer0.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.randn(2, 128, 64, dtype=torch.bfloat16))
            layer0.mlp.experts.down_proj = torch.nn.Parameter(torch.randn(2, 64, 64, dtype=torch.bfloat16))

        def _create_checkpoint_tensor_converter(self, _model=None):
            return DeepseekV41ReleaseSourceConverter(
                v41_cfg,
                inner=None,  # type: ignore[arg-type]
                bare_backbone=False,
                exact_map=exact_map,
                expert_prefixes=expert_prefixes,
            )

    dsv41 = _TinyDSV41()
    v41_shards = list(veomni_shard_export(dsv41)[0])
    v41_names = [n for n, _, _ in v41_shards]
    assert "model.ngram.table" not in v41_names  # frozen engram skipped
    assert v41_names == [
        "embed.weight",
        "layers.0.attn.attn_sink",
        "layers.0.attn.wq_a.weight",
        "layers.0.ffn.experts.0.w1.weight",
        "layers.0.ffn.experts.0.w3.weight",
        "layers.0.ffn.experts.1.w1.weight",
        "layers.0.ffn.experts.1.w3.weight",
        "layers.0.ffn.experts.0.w2.weight",
        "layers.0.ffn.experts.1.w2.weight",
    ]
    sink_spec = dict((n, sp) for n, _, sp in v41_shards)["layers.0.attn.attn_sink"]
    assert sink_spec.preserve_dtype is True

    # Quantize V4.1 shards via Fp8ConfigWeightQuantizer
    q_v41 = Fp8ConfigWeightQuantizer(v41_cfg.quantization_config, model_types={"deepseek_v41"})
    v41_q_map = {n: (t, sp) for n, t, sp in q_v41.quantize_shards(veomni_shard_export(dsv41)[0])}
    assert v41_q_map["layers.0.attn.wq_a.weight"][0].dtype == torch.float8_e4m3fn
    assert v41_q_map["layers.0.attn.wq_a.scale"][0].dtype == torch.float8_e8m0fnu
    assert v41_q_map["layers.0.ffn.experts.0.w1.weight"][0].dtype == torch.uint8
    assert v41_q_map["layers.0.ffn.experts.0.w1.scale"][0].dtype == torch.uint8
    assert v41_q_map["layers.0.attn.attn_sink"][0].dtype == torch.float32
    assert v41_q_map["embed.weight"][0].dtype == torch.bfloat16
    # Vision tower weights stay unquantized BF16 even when their suffix matches
    # language dense linears (e.g. .attn.wo.weight).
    assert q_v41.recipe_for_shard("vision.blocks.0.attn.wo.weight", (1152, 1152), torch.bfloat16) is None
    assert q_v41.recipe_for_shard("model.vision.blocks.0.attn.wo.weight", (1152, 1152), torch.bfloat16) is None

    # --- C) DeepSeek-V4 ExportNameMapper ---
    dsv4_conv = DeepseekV4CheckpointTensorConverter(num_experts=4)
    dsv4_mapper = dsv4_conv.get_export_name_mapper(SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v4")))
    assert dsv4_mapper.map_dense("model.layers.0.self_attn.wq_a.weight") == "layers.0.attn.wq_a.weight"
    assert dsv4_mapper.map_expert("model.layers.0.mlp.experts.gate_up_proj", 3) == [
        ("layers.0.ffn.experts.3.w1.weight", "gate"),
        ("layers.0.ffn.experts.3.w3.weight", "up"),
    ]
    assert dsv4_mapper.map_expert("model.layers.0.mlp.experts.down_proj", 3) == [
        ("layers.0.ffn.experts.3.w2.weight", "down"),
    ]

    # --- D) Unified delta_sync works directly on veomni_shard_export's HF-mapped stream ---
    snaps: dict[str, torch.Tensor] = {}
    prime_delta_snapshots(veomni_shard_export(kimi)[0], snaps, pin=False)
    with torch.no_grad():
        kimi.model.layers[0].block_sparse_moe.experts.gate_up_proj[1, 65, 3] += 1.0
    deltas = list(hf_delta_export(veomni_shard_export(kimi)[0], snaps, _hf_entry_identity))
    non_empty = [(slots, idx, val) for slots, _dt, counts, idx, val, _pg in deltas if counts[0].item() > 0]
    assert len(non_empty) == 1
    slots, idx, val = non_empty[0]
    assert slots == [("model.layers.0.block_sparse_moe.experts.1.w3.weight", (64, 64))]
    assert idx.tolist() == [1 * 64 + 3]
    _assert_bit_exact(
        val,
        kimi.model.layers[0].block_sparse_moe.experts.gate_up_proj.detach()[1, 65, 3].view(1),
    )


# ---------------------------------------------------------------------------
# 6. Stage-2 VeOmni/FSDP2 Dense Shard(0) 2D cross-boundary amax all_reduce + meta_only
# ---------------------------------------------------------------------------


def _assemble_and_verify_from_ranks(
    rank: int,
    world_size: int,
    out_pair: list[tuple[str, torch.Tensor, ShardSpec]],
    expected_w: torch.Tensor,
    expected_s: torch.Tensor,
    *,
    expect_unique_scale_owners: bool = True,
) -> None:
    """Gather quantized (weight, scale) shards across ranks via Gloo and verify exact assembly."""
    import torch.distributed as dist

    packed = []
    for name, tensor, spec in out_pair:
        place = spec.place
        assert isinstance(place, BlockPlacement)
        raw_bytes = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        packed.append(
            (
                name,
                raw_bytes,
                str(tensor.dtype),
                tuple(int(d) for d in place.local_shape),
                tuple(int(d) for d in place.global_offset),
                tuple(int(d) for d in spec.full_shape),
                bool(spec.contributes),
            )
        )
    gathered: list = [None] * world_size
    dist.all_gather_object(gathered, packed)
    if rank != 0:
        return

    for slot_idx, expected in enumerate((expected_w, expected_s)):
        full_shape = tuple(expected.shape)
        assembled = torch.zeros(full_shape, dtype=expected.dtype)
        write_counts = torch.zeros(full_shape, dtype=torch.int32)
        for rank_items in gathered:
            _name, raw_bytes, dtype_str, lshape, goff, fshape, contributes = rank_items[slot_idx]
            assert dtype_str == str(expected.dtype)
            assert fshape == full_shape
            flat = (
                torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).view(expected.dtype)
                if raw_bytes
                else torch.empty(0, dtype=expected.dtype)
            )
            if not contributes:
                assert flat.numel() == 0
                assert lshape[0] == 0
                continue
            r0, c0 = goff
            nr, nc = lshape
            assert flat.numel() == nr * nc
            assembled[r0 : r0 + nr, c0 : c0 + nc] = flat.view(nr, nc)
            write_counts[r0 : r0 + nr, c0 : c0 + nc] += 1
        if expect_unique_scale_owners or slot_idx == 0:
            assert torch.all(write_counts == 1), (
                f"slot {slot_idx}: expected every element written exactly once, "
                f"min={write_counts.min().item()}, max={write_counts.max().item()}"
            )
        _assert_bit_exact(assembled, expected)


def _stage2_gloo_worker(rank: int, world_size: int, init_file: str) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, Shard
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        mesh_1d = init_device_mesh("cpu", (world_size,), mesh_dim_names=("dp_shard",))
        mesh_hsdp = init_device_mesh("cpu", (2, world_size // 2), mesh_dim_names=("dp_replicate", "dp_shard"))

        recipe_32_ue8m0 = BlockQuantRecipe(
            block_rows=32,
            block_cols=32,
            pack_factor=1,
            weight_dtype=torch.float8_e4m3fn,
            scale_dtype=torch.float8_e8m0fnu,
            scale_fmt="ue8m0",
            weight_key="weight",
            scale_key="scale",
            is_fp4=False,
        )
        recipe_128_fp32 = BlockQuantRecipe(
            block_rows=128,
            block_cols=128,
            pack_factor=1,
            weight_dtype=torch.float8_e4m3fn,
            scale_dtype=torch.float32,
            scale_fmt=None,
            weight_key="weight",
            scale_key="weight_scale",
            is_fp4=False,
        )
        recipe_2x4_fp32 = BlockQuantRecipe(
            block_rows=2,
            block_cols=4,
            pack_factor=1,
            weight_dtype=torch.float8_e4m3fn,
            scale_dtype=torch.float32,
            scale_fmt=None,
            weight_key="weight",
            scale_key="weight_scale",
            is_fp4=False,
        )

        # Cases on 1D Shard(0) mesh (world_size=4):
        # - (64, 64) 32x32: nr=16 < 32, ranks 1 & 3 own 0 scale rows
        # - (96, 64) 32x32: nr=24 < 32, ranks 1 & 2 straddle block boundaries, rank 3 owns 0 scale rows
        # - (160, 64) 32x32: nr=40 > 32, mix of interior + head/tail partial bands
        # - (288, 64) 32x32: nr=72 > 2*32, rank 1 has head + interior + tail simultaneously
        # - (128, 128) 128x128: 1 block spans all 4 ranks (nr=32), only rank 0 owns scale
        # - (256, 128) 128x128: 2 ranks per 128-row block (nr=64)
        # - (2, 8) 2x4: M < dp_shard -> ranks 2 & 3 have nr=0 (deadlock guard!)
        # - (10, 8) 2x4: uneven Shard(0) split (3, 3, 3, 1 rows)
        cases = [
            ("layers.0.attn.wq_a.weight", (64, 64), recipe_32_ue8m0, 101),
            ("layers.0.attn.wkv.weight", (96, 64), recipe_32_ue8m0, 102),
            ("layers.0.attn.wq_b.weight", (160, 64), recipe_32_ue8m0, 103),
            ("layers.0.attn.wo_b.weight", (288, 64), recipe_32_ue8m0, 104),
            ("model.layers.0.self_attn.k_proj.weight", (128, 128), recipe_128_fp32, 105),
            ("model.layers.0.self_attn.q_proj.weight", (256, 128), recipe_128_fp32, 106),
            ("model.layers.0.self_attn.tiny_empty_tail.weight", (2, 8), recipe_2x4_fp32, 107),
            ("model.layers.0.self_attn.tiny_uneven.weight", (10, 8), recipe_2x4_fp32, 108),
        ]

        for name, shape, recipe, seed in cases:
            g = torch.Generator().manual_seed(seed)
            full = torch.randn(shape, generator=g, dtype=torch.bfloat16)
            # Also inject a near-zero block (< _FP8_MIN_AMAX) to verify min-amax parity.
            full[: min(shape[0], recipe.block_rows), : recipe.block_cols] = 0.0
            exp_w, exp_s = quantize_2d_tensor(full, recipe)

            spec = ShardSpec(full_shape=shape, mesh=mesh_1d, placements=(Shard(0),))
            lshape, goff = compute_local_shape_and_global_offset(shape, mesh_1d, [Shard(0)])
            r0, nr = int(goff[0]), int(lshape[0])
            local = full[r0 : r0 + nr, :].contiguous().reshape(-1)

            # 1) meta_only=True must run ZERO all_reduce and match placements/dtypes/numels exactly.
            orig_all_reduce = dist.all_reduce

            def _forbid_all_reduce(*_args, **_kwargs):
                raise AssertionError("meta_only=True must not invoke dist.all_reduce")

            dist.all_reduce = _forbid_all_reduce
            try:
                meta_out = quantize_param_shard(name, local, spec, recipe, meta_only=True)
            finally:
                dist.all_reduce = orig_all_reduce

            out = quantize_param_shard(name, local, spec, recipe, meta_only=False)
            for (mn, mt, ms), (rn, rt, rs) in zip(meta_out, out, strict=True):
                assert mn == rn
                assert mt.device.type == "meta"
                assert mt.dtype == rt.dtype
                assert mt.numel() == rt.numel()
                assert ms.full_shape == rs.full_shape
                assert ms.place == rs.place
                assert ms.contributes == rs.contributes
                assert ms.preserve_dtype == rs.preserve_dtype is True

            _assemble_and_verify_from_ranks(rank, world_size, out, exp_w, exp_s)

        # HSDP 2D mesh: (dp_replicate=2, dp_shard=2), placements=(Replicate(), Shard(0))
        # Replica 0 (ranks 0, 1) reduces over its dp_shard subgroup; Replica 1 (ranks 2, 3) skips all_reduce.
        g = torch.Generator().manual_seed(202)
        hsdp_full = torch.randn((32, 64), generator=g, dtype=torch.bfloat16)
        hsdp_exp_w, hsdp_exp_s = quantize_2d_tensor(hsdp_full, recipe_32_ue8m0)
        hsdp_spec = ShardSpec(full_shape=(32, 64), mesh=mesh_hsdp, placements=(Replicate(), Shard(0)))
        lshape, goff = compute_local_shape_and_global_offset((32, 64), mesh_hsdp, [Replicate(), Shard(0)])
        r0, nr = int(goff[0]), int(lshape[0])
        local = hsdp_full[r0 : r0 + nr, :].contiguous().reshape(-1)
        if rank >= world_size // 2:
            # Non-contributing HSDP replica must never call all_reduce.
            orig_all_reduce = dist.all_reduce

            def _forbid_replica_ar(*_args, **_kwargs):
                raise AssertionError("non-contributing HSDP replica must not call all_reduce")

            dist.all_reduce = _forbid_replica_ar
            try:
                hsdp_out = quantize_param_shard("layers.0.attn.wq_a.weight", local, hsdp_spec, recipe_32_ue8m0)
            finally:
                dist.all_reduce = orig_all_reduce
            assert all(not sp.contributes and t.numel() == 0 for _, t, sp in hsdp_out)
        else:
            hsdp_out = quantize_param_shard("layers.0.attn.wq_a.weight", local, hsdp_spec, recipe_32_ue8m0)
        _assemble_and_verify_from_ranks(rank, world_size, hsdp_out, hsdp_exp_w, hsdp_exp_s)
    finally:
        dist.destroy_process_group()


def test_stage2_fsdp_dense_2d_cross_boundary_gloo(tmp_path):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip("Requires Gloo")
    init_file = str(tmp_path / "gloo_stage2_init")
    mp.spawn(_stage2_gloo_worker, args=(4, init_file), nprocs=4, join=True)


def test_sharded_p2p_build_layout_uses_meta_only_without_quant_kernels(monkeypatch):
    """Step-1 ``_build_layout`` passes ``meta_only=True`` so quantization kernels run once per sync, not twice."""
    import verl.workers.qat.sharded_quant as sq

    dsv41_qcfg = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }
    quantizer = Fp8ConfigWeightQuantizer(dsv41_qcfg, model_types={"deepseek_v41"})
    g = torch.Generator().manual_seed(303)
    full = {
        "layers.0.attn.wq_a.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
        "layers.0.ffn.experts.0.w1.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
    }
    expected = _expected_quantized_reference(full, quantizer)

    quant_calls = 0
    orig_quant = sq.quantize_2d_tensor

    def _counting_quant(tensor_2d, recipe):
        nonlocal quant_calls
        quant_calls += 1
        return orig_quant(tensor_2d, recipe)

    monkeypatch.setattr(sq, "quantize_2d_tensor", _counting_quant)

    trainers = [_UnifiedBlockTrainer(full, rank=r, world_size=2, quantizer=quantizer) for r in range(2)]
    res = asyncio.run(_run_loopback_sync(trainers, steps=(1, 2)))
    for step_res in res:
        got = step_res[0]
        assert set(got.keys()) == set(expected.keys())
        for k, exp in expected.items():
            _assert_bit_exact(got[k], exp)

    # 2 trainers x 2 tensors x 2 sync steps = 8 calls total (0 extra calls during Step-1 _build_layout).
    assert quant_calls == 2 * len(full) * 2


def test_load_config_file_native_dynamic_fp8_blockwise(tmp_path):
    """``rollout.quantization.config_file`` accepts native HF dynamic blockwise ``fp8`` configs."""
    import json

    valid = tmp_path / "fp8_block128.json"
    valid.write_text(
        json.dumps(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "ignored_layers": ["lm_head", "in_proj_a"],
                "ignored_layers_match_mode": "substring",
            }
        )
    )
    loaded = build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(valid))
    assert loaded["quant_method"] == "fp8"
    assert loaded["weight_block_size"] == [128, 128]

    invalid = tmp_path / "fp8_static.json"
    invalid.write_text(
        json.dumps({"quant_method": "fp8", "activation_scheme": "static", "weight_block_size": [128, 128]})
    )
    with pytest.raises(ValueError, match="activation_scheme='dynamic'"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(invalid))

    pytest.importorskip("compressed_tensors")
    q = Fp8ConfigWeightQuantizer(loaded)
    assert q.recipe_for_shard("model.layers.0.self_attn.k_proj.weight", (512, 2048), torch.bfloat16) is not None
    assert q.recipe_for_shard("model.layers.0.linear_attn.in_proj_a.weight", (32, 2048), torch.bfloat16) is None


def test_fp8_quantizer_rejects_mxfp8_checks_qat_and_matches_full_export():
    """Native FP8 dispatch rejects ``quant_method='mxfp8'``, restricts QAT compatibility to
    128x128 FP32 scales, and keeps full-tensor ``__call__`` bit-identical to ``quantize_shards``
    for custom block sizes and UE8M0 scales."""
    from types import SimpleNamespace

    from verl.workers.qat import dispatch_rollout_weight_quantizer

    def _rollout():
        return SimpleNamespace(
            name="vllm",
            checkpoint_engine=SimpleNamespace(backend="naive"),
            quantization=SimpleNamespace(linear=None, moe=None, ignore=[], config_file=None, moe_activation=None),
        )

    def _model(qcfg):
        return SimpleNamespace(
            local_path="/model",
            hf_config=SimpleNamespace(model_type="qwen3", text_config=None, quantization_config=qcfg),
        )

    mxfp8_cfg = {"quant_method": "mxfp8", "activation_scheme": "dynamic", "weight_block_size": [1, 32]}
    with pytest.raises(ValueError, match="mxfp8"):
        Fp8ConfigWeightQuantizer(mxfp8_cfg)
    with pytest.raises(NotImplementedError, match="mxfp8"):
        dispatch_rollout_weight_quantizer(model_config=_model(mxfp8_cfg), rollout_config=_rollout())

    pytest.importorskip("compressed_tensors")
    fp8_32_ue8m0 = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
    }
    fp8_128_fp32 = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}

    qat_fp8 = SimpleNamespace(enable=True, mode="fp8")
    # Non-128x128 or UE8M0 native FP8 must not falsely claim ModelOpt FP8 QAT compatibility.
    with pytest.raises(ValueError, match="QAT mode"):
        dispatch_rollout_weight_quantizer(
            model_config=_model(fp8_32_ue8m0), rollout_config=_rollout(), qat_config=qat_fp8
        )
    q_128 = dispatch_rollout_weight_quantizer(
        model_config=_model(fp8_128_fp32), rollout_config=_rollout(), qat_config=qat_fp8
    )
    assert isinstance(q_128, Fp8ConfigWeightQuantizer)

    # Full-tensor __call__ and sharded quantize_shards must produce identical FP8/UE8M0 outputs.
    q_32 = Fp8ConfigWeightQuantizer(fp8_32_ue8m0)
    torch.manual_seed(7)
    w_dense = torch.randn(64, 64, dtype=torch.bfloat16)
    w_packed = torch.randn(2, 128, 64, dtype=torch.bfloat16)
    full_out = dict(
        q_32(
            [
                ("model.layers.0.self_attn.q_proj.weight", w_dense),
                ("model.layers.0.mlp.experts.gate_up_proj", w_packed),
            ]
        )
    )
    assert full_out["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn
    assert full_out["model.layers.0.self_attn.q_proj.weight_scale_inv"].dtype == torch.float8_e8m0fnu
    assert full_out["model.layers.0.self_attn.q_proj.weight_scale_inv"].shape == (2, 2)
    assert "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv" in full_out
    assert "model.layers.0.mlp.experts.1.up_proj.weight_scale_inv" in full_out

    shard_out = {
        name: tensor
        for name, tensor, _spec in q_32.quantize_shards(
            [("model.layers.0.self_attn.q_proj.weight", w_dense, ShardSpec(full_shape=(64, 64)))]
        )
    }
    _assert_bit_exact(
        full_out["model.layers.0.self_attn.q_proj.weight"],
        shard_out["model.layers.0.self_attn.q_proj.weight"].view(64, 64),
    )
    _assert_bit_exact(
        full_out["model.layers.0.self_attn.q_proj.weight_scale_inv"],
        shard_out["model.layers.0.self_attn.q_proj.weight_scale_inv"].view(2, 2),
    )


def test_veomni_shard_export_preserves_prequantized_fp8_params(monkeypatch):
    """Pre-quantized 1-byte FP8 parameters must not be cast to BF16 before setting preserve_dtype."""
    import sys
    import types
    from types import SimpleNamespace

    from verl.workers.engine.veomni.utils.veomni_utils import veomni_shard_export

    class _IdentityMapper:
        skip_names: set[str] = set()

        def map_dense(self, name):
            return name

        def keep_fp32(self, name):
            return False

    fake_ps = SimpleNamespace(ep_enabled=False, ep_size=1, ep_rank=0, ep_fsdp_enabled=False)
    fake_parallel_state = types.ModuleType("veomni.distributed.parallel_state")
    fake_parallel_state.get_parallel_state = lambda: fake_ps
    fake_distributed = types.ModuleType("veomni.distributed")
    fake_distributed.parallel_state = fake_parallel_state
    fake_checkpoint = types.ModuleType("veomni.models.checkpoint")
    fake_checkpoint.get_checkpoint_tensor_converter = lambda _m: None
    fake_checkpoint.get_export_name_mapper = lambda _m, **_kw: _IdentityMapper()
    fake_models = types.ModuleType("veomni.models")
    fake_models.checkpoint = fake_checkpoint
    fake_veomni = types.ModuleType("veomni")
    fake_veomni.distributed = fake_distributed
    fake_veomni.models = fake_models

    for mod_name, mod in (
        ("veomni", fake_veomni),
        ("veomni.distributed", fake_distributed),
        ("veomni.distributed.parallel_state", fake_parallel_state),
        ("veomni.models", fake_models),
        ("veomni.models.checkpoint", fake_checkpoint),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    class _TinyFP8Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fp8_w = torch.nn.Parameter(torch.randn(4, 4).to(torch.float8_e4m3fn), requires_grad=False)
            self.fp32_w = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.float32))

    shards_iter, _meta = veomni_shard_export(_TinyFP8Model())
    exported = {name: (tensor, spec) for name, tensor, spec in shards_iter}
    fp8_tensor, fp8_spec = exported["fp8_w"]
    assert fp8_tensor.dtype == torch.float8_e4m3fn
    assert fp8_spec.preserve_dtype is True

    fp32_tensor, fp32_spec = exported["fp32_w"]
    assert fp32_tensor.dtype == torch.bfloat16
    assert fp32_spec.preserve_dtype is False


def test_deepseek_v4_recipe_skips_aligner_and_non_divisible_shapes():
    """DeepSeek-V4/V4.1 recipe skips vision/aligner prefixes and non-block-divisible weights."""
    dsv41_cfg = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }
    q = Fp8ConfigWeightQuantizer(dsv41_cfg, model_types={"deepseek_v41"})
    assert q.recipe_for_shard("aligner.fc1.attn.wo.weight", (128, 128), torch.bfloat16) is None
    assert q.recipe_for_shard("model.aligner.main_proj.weight", (128, 128), torch.bfloat16) is None
    assert q.recipe_for_shard("layers.0.attn.wq_a.weight", (20, 64), torch.bfloat16) is None
    assert q.recipe_for_shard("layers.0.attn.wq_a.weight", (64, 64), torch.bfloat16) is not None


def test_iter_export_propagates_internal_type_error():
    """``ShardSpecHFShardSource`` uses signature inspection rather than catching broad ``TypeError``."""
    calls = 0

    def _buggy_export(with_indices=True):
        nonlocal calls
        calls += 1
        raise TypeError("internal bug")

    engine = SimpleNamespace(get_per_tensor_param_shard=_buggy_export, _rollout_weight_quantizer=None)
    with pytest.raises(TypeError, match="internal bug"):
        ShardSpecHFShardSource(engine).plan()
    assert calls == 1

    # Callables without ``with_indices`` / ``meta_only`` still work cleanly without raising.
    q_calls = 0

    def _legacy_quant(gen):
        nonlocal q_calls
        q_calls += 1
        return gen

    legacy_engine = SimpleNamespace(
        get_per_tensor_param_shard=lambda: (iter([("a", torch.zeros(2), ShardSpec(full_shape=(2,)))]), None),
        _rollout_weight_quantizer=SimpleNamespace(quantize_shards=_legacy_quant),
    )
    assert len(ShardSpecHFShardSource(legacy_engine).plan()) == 1
    assert q_calls == 1


def test_fp32_direct_shifted_scale_divisors_match_veomni_1708(monkeypatch):
    """FP32-direct quantization applies VeOmni #1708 anti-cliff divisors (7.0 / 464.0) including Stage-2 cuts."""
    from torch.distributed.tensor import Shard

    from verl.workers.qat import sharded_quant as sq
    from verl.workers.qat.sharded_quant import (
        FP4_SHIFTED_SCALE_DIVISOR,
        FP8_SHIFTED_SCALE_DIVISOR,
        resolve_fp4_scale_divisor,
        resolve_fp8_scale_divisor,
    )

    assert resolve_fp4_scale_divisor(torch.float32) == FP4_SHIFTED_SCALE_DIVISOR == 7.0
    assert resolve_fp4_scale_divisor(torch.bfloat16) == 6.0
    assert resolve_fp8_scale_divisor(torch.float32, "ue8m0") == FP8_SHIFTED_SCALE_DIVISOR == 464.0
    assert resolve_fp8_scale_divisor(torch.float32, "e8m0") == FP8_SHIFTED_SCALE_DIVISOR == 464.0
    assert resolve_fp8_scale_divisor(torch.float32, None) == 448.0
    assert resolve_fp8_scale_divisor(torch.bfloat16, "ue8m0") == 448.0

    # MXFP4 anti-cliff: amax in (6.0, 7.0] stays at E8M0 scale 1.0 (byte 127) for FP32, doubles (128) for BF16.
    fp4_recipe = BlockQuantRecipe(
        block_rows=1,
        block_cols=32,
        pack_factor=2,
        weight_dtype=torch.uint8,
        scale_dtype=torch.uint8,
        scale_fmt="e8m0",
        weight_key="weight",
        scale_key="scale",
        is_fp4=True,
    )
    x_fp4 = torch.zeros((3, 32), dtype=torch.float32)
    x_fp4[0, 0] = 6.5
    x_fp4[1, 0] = 7.0
    x_fp4[2, 0] = 7.25
    _, s_fp4_fp32 = quantize_2d_tensor(x_fp4, fp4_recipe)
    _, s_fp4_bf16 = quantize_2d_tensor(x_fp4.to(torch.bfloat16), fp4_recipe)
    assert s_fp4_fp32.squeeze(-1).tolist() == [127, 127, 128]
    assert s_fp4_bf16.squeeze(-1).tolist() == [128, 128, 128]

    # FP8 UE8M0 anti-cliff: amax in (448.0, 464.0] stays at scale 1.0 (127) for FP32, doubles (128) for BF16.
    fp8_ue8m0_recipe = BlockQuantRecipe(
        block_rows=32,
        block_cols=32,
        pack_factor=1,
        weight_dtype=torch.float8_e4m3fn,
        scale_dtype=torch.uint8,
        scale_fmt="ue8m0",
        weight_key="weight",
        scale_key="scale",
        is_fp4=False,
    )
    x_fp8 = torch.zeros((96, 32), dtype=torch.float32)
    x_fp8[0, 0] = 456.0
    x_fp8[32, 0] = 464.0
    x_fp8[64, 0] = 466.0
    _, s_fp8_fp32 = quantize_2d_tensor(x_fp8, fp8_ue8m0_recipe)
    _, s_fp8_bf16 = quantize_2d_tensor(x_fp8.to(torch.bfloat16), fp8_ue8m0_recipe)
    assert s_fp8_fp32.squeeze(-1).tolist() == [127, 127, 128]
    assert s_fp8_bf16.squeeze(-1).tolist() == [128, 128, 128]

    # Stage-2 cross-rank boundary blocks with FP32 must match full-tensor quantize_2d_tensor bitwise.
    g = torch.Generator().manual_seed(1708)
    full_fp32 = torch.randn((96, 64), generator=g, dtype=torch.float32) * 100.0
    full_fp32[31, 0] = 456.0  # sits right on a cross-rank boundary inside block row 0
    full_fp32[63, 32] = 464.0
    exp_w, exp_s = quantize_2d_tensor(full_fp32, fp8_ue8m0_recipe)

    ws = 4
    splits = [24, 24, 24, 24]
    offsets = [0, 24, 48, 72]

    class _FakeMesh:
        ndim = 1
        shape = (ws,)

        def __init__(self, r: int):
            self._r = r
            self._sym_get_coordinate = [r]

        def _is_current_rank_part_of_mesh(self) -> bool:
            return True

        def size(self, dim: int) -> int:
            assert dim == 0
            return ws

        def get_coordinate(self):
            return [self._r]

        def get_local_rank(self, dim: int = 0) -> int:
            assert dim == 0
            return self._r

        def get_group(self, mesh_dim: int = 0):
            return f"pg_{mesh_dim}"

    all_bufs: list[torch.Tensor] = []

    def _collect_amax(buf: torch.Tensor, _pg):
        all_bufs.append(buf.clone())
        return buf

    monkeypatch.setattr(sq, "_all_reduce_max_inplace", _collect_amax)
    for r in range(ws):
        local = full_fp32[offsets[r] : offsets[r] + splits[r]].contiguous()
        spec = ShardSpec(full_shape=(96, 64), mesh=_FakeMesh(r), placements=(Shard(0),))
        quantize_param_shard("layers.0.attn.wq_a.weight", local, spec, fp8_ue8m0_recipe)

    global_amax = torch.stack(all_bufs, dim=0).amax(dim=0)
    monkeypatch.setattr(sq, "_all_reduce_max_inplace", lambda _buf, _pg: global_amax.clone())

    got_w = torch.empty_like(exp_w)
    got_s = torch.empty_like(exp_s)
    for r in range(ws):
        local = full_fp32[offsets[r] : offsets[r] + splits[r]].contiguous()
        spec = ShardSpec(full_shape=(96, 64), mesh=_FakeMesh(r), placements=(Shard(0),))
        (_, w_flat, w_spec), (_, s_flat, s_spec) = quantize_param_shard(
            "layers.0.attn.wq_a.weight", local, spec, fp8_ue8m0_recipe
        )
        r0, _ = w_spec.place.global_offset
        nr, nc = w_spec.place.local_shape
        got_w[r0 : r0 + nr, :nc] = w_flat.view(nr, nc)
        if s_spec.contributes:
            sr0, _ = s_spec.place.global_offset
            snr, snc = s_spec.place.local_shape
            got_s[sr0 : sr0 + snr, :snc] = s_flat.view(snr, snc)

    assert torch.equal(got_w.view(torch.uint8), exp_w.view(torch.uint8))
    assert torch.equal(got_s, exp_s)


def test_veomni_shard_export_keeps_fp32_for_quant_without_bf16_roundtrip(monkeypatch):
    """``veomni_shard_export(keep_fp32_for_quant=True)`` keeps FP32 master weights for direct quantization."""
    import sys
    import types
    from types import SimpleNamespace

    from verl.workers.engine.veomni.utils.veomni_utils import veomni_shard_export

    class _Mapper:
        skip_names: set[str] = set()

        def map_dense(self, name):
            return name

        def map_expert(self, name, expert_id):
            if name.endswith(".gate_up_proj"):
                prefix = name[: -len(".gate_up_proj")]
                return [
                    (f"{prefix}.{expert_id}.gate_proj.weight", "gate"),
                    (f"{prefix}.{expert_id}.up_proj.weight", "up"),
                ]
            prefix = name[: -len(".down_proj")]
            return [(f"{prefix}.{expert_id}.down_proj.weight", "full")]

        def keep_fp32(self, name):
            return name == "keep_fp32_buf"

    fake_ps = SimpleNamespace(ep_enabled=False, ep_size=1, ep_rank=0, ep_fsdp_enabled=False)
    fake_parallel_state = types.ModuleType("veomni.distributed.parallel_state")
    fake_parallel_state.get_parallel_state = lambda: fake_ps
    fake_distributed = types.ModuleType("veomni.distributed")
    fake_distributed.parallel_state = fake_parallel_state
    fake_checkpoint = types.ModuleType("veomni.models.checkpoint")
    fake_checkpoint.get_checkpoint_tensor_converter = lambda _m: None
    fake_checkpoint.get_export_name_mapper = lambda _m, **_kw: _Mapper()
    fake_models = types.ModuleType("veomni.models")
    fake_models.checkpoint = fake_checkpoint
    fake_veomni = types.ModuleType("veomni")
    fake_veomni.distributed = fake_distributed
    fake_veomni.models = fake_models

    for mod_name, mod in (
        ("veomni", fake_veomni),
        ("veomni.distributed", fake_distributed),
        ("veomni.distributed.parallel_state", fake_parallel_state),
        ("veomni.models", fake_models),
        ("veomni.models.checkpoint", fake_checkpoint),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = torch.nn.Linear(8, 8, bias=False, dtype=torch.float32)
            self.keep_fp32_buf = torch.nn.Parameter(torch.randn(8, dtype=torch.float32))
            experts = torch.nn.Module()
            experts.gate_up_proj = torch.nn.Parameter(torch.randn(2, 8, 8, dtype=torch.float32))
            mlp = torch.nn.Module()
            mlp.experts = experts
            layer0 = torch.nn.Module()
            layer0.mlp = mlp
            self.layers = torch.nn.ModuleList([layer0])

    model = _Model()

    # Quantized rollout export: keep FP32 master weights (preserve_dtype=False so unquantized weights wire as BF16).
    shards_iter, _ = veomni_shard_export(model, keep_fp32_for_quant=True)
    exported = {name: (tensor, spec) for name, tensor, spec in shards_iter}
    assert exported["dense.weight"][0].dtype == torch.float32
    assert exported["dense.weight"][1].preserve_dtype is False
    assert exported["keep_fp32_buf"][0].dtype == torch.float32
    assert exported["keep_fp32_buf"][1].preserve_dtype is True
    assert exported["layers.0.mlp.experts.0.gate_proj.weight"][0].dtype == torch.float32
    assert exported["layers.0.mlp.experts.0.gate_proj.weight"][1].preserve_dtype is False
    assert exported["layers.0.mlp.experts.1.up_proj.weight"][0].dtype == torch.float32

    # Unquantized / delta export: keep_fp32_for_quant=False casts non-keep_fp32 weights to BF16.
    bf16_iter, _ = veomni_shard_export(model, keep_fp32_for_quant=False)
    bf16_exported = {name: tensor.dtype for name, tensor, _ in bf16_iter}
    assert bf16_exported["dense.weight"] == torch.bfloat16
    assert bf16_exported["keep_fp32_buf"] == torch.float32
    assert bf16_exported["layers.0.mlp.experts.0.gate_proj.weight"] == torch.bfloat16


def test_load_veomni_model_to_gpu_reattaches_low_precision_all_gather(monkeypatch):
    """``load_veomni_model_to_gpu`` calls VeOmni's ``reattach_low_precision_all_gather`` when present."""
    import sys
    import types

    from verl.workers.engine.veomni.utils import veomni_utils

    calls: list[str] = []

    class _DummyModel:
        def to(self, device):
            calls.append(f"to:{device}")
            return self

    monkeypatch.setattr(veomni_utils, "get_device_id", lambda: "cpu")

    fake_lp = types.ModuleType("veomni.distributed.fsdp2.low_precision_all_gather")
    fake_lp.reattach_low_precision_all_gather = lambda m: calls.append("reattach")
    fake_fsdp2 = types.ModuleType("veomni.distributed.fsdp2")
    fake_fsdp2.low_precision_all_gather = fake_lp
    fake_dist = types.ModuleType("veomni.distributed")
    fake_dist.fsdp2 = fake_fsdp2
    fake_veomni = types.ModuleType("veomni")
    fake_veomni.distributed = fake_dist
    for mod_name, mod in (
        ("veomni", fake_veomni),
        ("veomni.distributed", fake_dist),
        ("veomni.distributed.fsdp2", fake_fsdp2),
        ("veomni.distributed.fsdp2.low_precision_all_gather", fake_lp),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    veomni_utils.load_veomni_model_to_gpu(_DummyModel())
    assert calls == ["to:cpu", "reattach"]


def test_fp4_cpu_reference_rtne_midpoints():
    """CPU FP4 reference uses round-to-nearest-even at every E2M1 midpoint (0.25..5.0)."""
    recipe = BlockQuantRecipe(
        block_rows=1,
        block_cols=32,
        weight_dtype=torch.uint8,
        scale_dtype=torch.uint8,
        scale_fmt="ue8m0",
        weight_key="weight",
        scale_key="scale",
        is_fp4=True,
        pack_factor=2,
    )
    # Put amax = 6.0 in slot 0 so scale = 2^0 = 1.0 (for BF16 divisor 6.0) and normalized values equal inputs.
    mids = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    expected_even_codes = [0, 2, 2, 4, 4, 6, 6]
    row = torch.zeros(1, 32, dtype=torch.bfloat16)
    row[0, 0] = 6.0
    for i, m in enumerate(mids):
        row[0, 1 + i] = m
        row[0, 1 + len(mids) + i] = -m

    packed, scale = quantize_2d_tensor(row, recipe)
    assert scale.item() == 127  # 2^0 in E8M0
    lo_nib = packed[0] & 0x0F
    hi_nib = (packed[0] >> 4) & 0x0F
    nibbles = torch.stack([lo_nib, hi_nib], dim=-1).reshape(-1).tolist()
    assert nibbles[0] == 7  # +6.0
    for i, exp_code in enumerate(expected_even_codes):
        assert nibbles[1 + i] == exp_code
        assert nibbles[1 + len(mids) + i] == (0x8 | exp_code)


def test_batched_cross_boundary_fp8_amax_matches_single_all_reduce_bitwise(monkeypatch):
    """B3: precompute_batched_cross_boundary_amax produces bitwise identical FP8 weights & scales in 1 all_reduce."""
    from torch.distributed.tensor import Replicate, Shard

    from verl.workers.qat import sharded_quant as sq
    from verl.workers.qat.sharded_quant import precompute_batched_cross_boundary_amax

    # Fake 4-rank FSDP Shard(0) group where full_rows=192, block_rows=128 -> local nr=48 crosses block boundary!
    class _FakeMesh:
        def __init__(self, coord, sizes):
            self._coord = coord
            self._sizes = sizes

        def get_coordinate(self):
            return self._coord

        def size(self, dim):
            return self._sizes[dim]

        def get_group(self, mesh_dim=0):
            return f"pg-{self._coord[0]}" if len(self._sizes) > 1 else "pg-world"

    recipe = BlockQuantRecipe(
        block_rows=128,
        block_cols=128,
        pack_factor=1,
        weight_dtype=torch.float8_e4m3fn,
        scale_dtype=torch.uint8,
        scale_fmt="ue8m0",
        weight_key="weight",
        scale_key="scale",
        is_fp4=False,
    )

    torch.manual_seed(123)
    full_tensors = {
        "layers.0.q_proj.weight": torch.randn((256, 256), dtype=torch.bfloat16) * 3.0,
        "layers.0.k_proj.weight": torch.randn((384, 256), dtype=torch.bfloat16) * 2.5,
        "layers.0.v_proj.weight": torch.randn((128, 256), dtype=torch.bfloat16) * 1.7,
    }
    shard_size = 4

    # Simulate rank-by-rank local shards + deterministic elementwise MAX across all 4 ranks.
    all_reduce_calls = []

    def _run_per_rank(batched: bool):
        all_reduce_calls.clear()
        per_rank_items: list[list[tuple[str, torch.Tensor, ShardSpec, BlockQuantRecipe]]] = [
            [] for _ in range(shard_size)
        ]
        for r in range(shard_size):
            mesh = _FakeMesh((0, r), (2, shard_size))
            for name, full in full_tensors.items():
                nr = full.shape[0] // shard_size
                r0 = r * nr
                spec = ShardSpec(
                    full_shape=tuple(full.shape),
                    place=None,
                    mesh=mesh,
                    placements=(Replicate(), Shard(0)),
                    publish_all_replicas=True,
                )
                # Patch compute_local_shape_and_global_offset via explicit BlockPlacement in derive path:
                local = full[r0 : r0 + nr].contiguous().reshape(-1)
                per_rank_items[r].append((name, local, spec, recipe))

        def _fake_compute(shape, mesh, placements):
            r = mesh.get_coordinate()[-1]
            nr = shape[0] // shard_size
            return (nr, shape[1]), (r * nr, 0)

        monkeypatch.setattr("verl.workers.engine.spec.compute_local_shape_and_global_offset", _fake_compute)

        if batched:
            # Capture each rank's flat buffer before reduction, compute exact cross-rank MAX, then return.
            captured: list[torch.Tensor] = []

            def _capture_max(buf, pg):
                all_reduce_calls.append((pg, buf.numel()))
                captured.append(buf.clone())
                return buf

            monkeypatch.setattr(sq, "_all_reduce_max_inplace", _capture_max)
            for r in range(shard_size):
                precompute_batched_cross_boundary_amax(per_rank_items[r])
            assert len(all_reduce_calls) == shard_size  # Exactly 1 all_reduce per rank for all 3 weights!
            global_max = torch.stack(captured, dim=0).amax(dim=0)

            monkeypatch.setattr(sq, "_all_reduce_max_inplace", lambda buf, pg: buf.copy_(global_max))
            out = {}
            for r in range(shard_size):
                amax_map = precompute_batched_cross_boundary_amax(per_rank_items[r])
                out[r] = {
                    name: quantize_param_shard(name, local, spec, rec, precomputed_amax=amax_map[name])
                    for name, local, spec, rec in per_rank_items[r]
                }
            return out

        # Single-tensor baseline: compute exact per-tensor global max across ranks.
        out = {r: {} for r in range(shard_size)}
        for idx, name in enumerate(full_tensors):
            captured = []
            monkeypatch.setattr(
                sq,
                "_all_reduce_max_inplace",
                lambda buf, pg, captured=captured: (captured.append(buf.clone()), buf)[1],
            )
            for r in range(shard_size):
                n, local, spec, rec = per_rank_items[r][idx]
                quantize_param_shard(n, local, spec, rec)
            global_max = torch.stack(captured, dim=0).amax(dim=0)
            monkeypatch.setattr(
                sq,
                "_all_reduce_max_inplace",
                lambda buf, pg, global_max=global_max: buf.copy_(global_max),
            )
            for r in range(shard_size):
                n, local, spec, rec = per_rank_items[r][idx]
                out[r][name] = quantize_param_shard(n, local, spec, rec)
        return out

    ref = _run_per_rank(batched=False)
    got = _run_per_rank(batched=True)
    for r in range(shard_size):
        for name in full_tensors:
            for (n1, t1, _), (n2, t2, _) in zip(ref[r][name], got[r][name], strict=True):
                assert n1 == n2
                _assert_bit_exact(t1, t2)
