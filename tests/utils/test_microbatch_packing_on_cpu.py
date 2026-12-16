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

"""CPU unit tests for micro-batch row compaction and unified FlopsCounter workload modeling."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from verl.utils.profiler.flops_counter import ESTIMATE_FUNC
from verl.utils.tensor.microbatch_packing import (
    MicrobatchPackPlan,
    PackingSpec,
    _compute_normalized_costs,
    log_microbatch_pack_metrics,
    plan_microbatch_pack,
)
from verl.utils.tensor.seqlen_balancing import calculate_workload


def _assert_valid_plan(plan: MicrobatchPackPlan, seqlens: list[int], max_token_len: int) -> None:
    assert len(plan.cells) == plan.dp_size
    seen: list[int] = []
    for d in range(plan.dp_size):
        assert len(plan.cells[d]) == plan.num_rows
        for cell in plan.cells[d]:
            assert len(cell) > 0, "cells must be non-empty"
            tok = sum(seqlens[i] for i in cell)
            assert tok <= max_token_len, f"cell token count {tok} exceeds {max_token_len}"
            seen.extend(cell)
    assert sorted(seen) == list(range(len(seqlens)))
    assert plan.dp_chunk_sizes == [len(p) for p in plan.dp_partitions]
    assert sum(plan.dp_chunk_sizes) == len(seqlens)
    assert plan.micro_batch_sizes_per_dp == [[len(c) for c in plan.cells[d]] for d in range(plan.dp_size)]
    assert plan.plan_ms >= 0.0
    assert plan.dense_straggler >= 1.0 - 1e-9


def test_calculate_workload_direct_flops_counter_and_fallback():
    seqlens = [512, 4096, 16384]
    seq_t = torch.tensor(seqlens, dtype=torch.int64)

    # 1. FlopsCounter-backed models evaluate exact per-sample FLOPs directly (no polynomial assumption).
    llama_cfg = SimpleNamespace(
        model_type="llama",
        hidden_size=4096,
        vocab_size=32000,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
        intermediate_size=11008,
    )
    w_llama = calculate_workload(seq_t, hf_config=llama_cfg)
    expected_llama = [ESTIMATE_FUNC["llama"](llama_cfg, t, [t], 1.0) for t in seqlens]
    assert w_llama.tolist() == pytest.approx(expected_llama, rel=1e-12)

    # Pure sliding-window model (zero full-attention layers) stays exact linear above sliding_window.
    pure_sliding_cfg = SimpleNamespace(
        model_type="gemma3_text",
        hidden_size=2048,
        vocab_size=64000,
        num_hidden_layers=12,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=256,
        intermediate_size=8192,
        sliding_window=1024,
        layer_types=["sliding_attention"] * 12,
    )
    w_slide = calculate_workload(torch.tensor([4096, 8192], dtype=torch.int64), hf_config=pure_sliding_cfg)
    assert w_slide[1].item() == pytest.approx(2.0 * w_slide[0].item(), rel=1e-9)

    # 2. Fallback: exact upstream int64 formula when hf_config is absent, or 6*H/full_ratio for unregistered models.
    w_default = calculate_workload(seq_t)
    assert w_default.dtype == torch.int64
    assert w_default.tolist() == [24576 * t + t * t for t in seqlens]
    assert calculate_workload(seq_t, hf_config=SimpleNamespace(hidden_size=True)).tolist() == w_default.tolist()

    layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)]
    hybrid_fallback = SimpleNamespace(
        text_config=SimpleNamespace(hidden_size=2048, num_hidden_layers=40, layer_types=layer_types)
    )
    expected_coeff = int(round(6.0 * 2048 / 0.25))
    assert calculate_workload(seq_t, hf_config=hybrid_fallback).tolist() == [
        expected_coeff * t + t * t for t in seqlens
    ]

    interval_fallback = SimpleNamespace(
        hidden_size=2048,
        num_hidden_layers=40,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        full_attention_interval=4,
    )
    assert calculate_workload(seq_t, hf_config=interval_fallback).tolist() == [
        expected_coeff * t + t * t for t in seqlens
    ]

    # 3. Pack path _compute_normalized_costs strictly matches calculate_workload up to max normalization.
    c_pack = _compute_normalized_costs(seqlens, hf_config=llama_cfg)
    assert max(c_pack) == pytest.approx(1.0)
    for wf, cp in zip(w_llama.tolist(), c_pack, strict=True):
        assert cp == pytest.approx(wf / w_llama.max().item(), rel=1e-12)


def test_plan_microbatch_pack_compacts_rows_and_preserves_bijection():
    # Bimodal lengths: equal-size DP wastes rows while ragged compaction shrinks R* to 3
    seqlens = [14000] * 16 + [3000] * 48
    hf_cfg = SimpleNamespace(hidden_size=2048, num_hidden_layers=40)
    plan = plan_microbatch_pack(
        seqlens,
        sync_domains=[[0, 1, 2, 3], [4, 5, 6, 7]],
        max_token_len=18432,
        hf_config=hf_cfg,
    )
    _assert_valid_plan(plan, seqlens, max_token_len=18432)
    assert plan.num_rows == 3
    metrics = log_microbatch_pack_metrics(plan)
    assert set(metrics) == {
        "microbatch_pack/num_rows",
        "microbatch_pack/dense_straggler",
        "microbatch_pack/plan_ms",
    }
    assert metrics["microbatch_pack/num_rows"] == 3.0
    assert metrics["microbatch_pack/plan_ms"] >= 0.0


def test_plan_microbatch_pack_32gpu_multi_domain_and_global_sync():
    # 32 DP ranks across 4 independent EP=8 domains vs 1 global FSDP sync domain
    sync_domains = [[g * 8 + i for i in range(8)] for g in range(4)]
    seqlens = [16000 - (i % 13) * 1100 for i in range(384)]
    max_tok = 18432
    hybrid_cfg = SimpleNamespace(
        hidden_size=2048,
        num_hidden_layers=40,
        layer_types=["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)],
    )

    plan_multi = plan_microbatch_pack(
        torch.tensor(seqlens, dtype=torch.int64),
        sync_domains=sync_domains,
        max_token_len=max_tok,
        hf_config=hybrid_cfg,
    )
    _assert_valid_plan(plan_multi, seqlens, max_tok)
    assert plan_multi.sync_domains == sync_domains
    assert plan_multi.dense_straggler <= 1.05

    plan_global = plan_microbatch_pack(
        seqlens,
        dp_size=32,
        max_token_len=max_tok,
    )
    _assert_valid_plan(plan_global, seqlens, max_tok)
    assert plan_global.sync_domains == [list(range(32))]


def test_half_cell_bound_skips_impossible_rows_before_schedule_rounding():
    from verl.utils.tensor import microbatch_packing as packing

    # Total volume fits in two rows, but five long samples require at least three.
    lengths = [9] * 5 + [1] * 3
    with patch.object(packing, "_pack_fixed_cells", wraps=packing._pack_fixed_cells) as attempt:
        plan = plan_microbatch_pack(lengths, dp_size=2, max_token_len=16, num_batches_divided_by=2)
    assert attempt.call_args_list[0].args[3] == 8  # first attempt is four rows × two ranks
    assert plan.num_rows == 4
    _assert_valid_plan(plan, lengths, 16)
    assert plan_microbatch_pack([8] * 4, dp_size=2, max_token_len=16).num_rows == 1


def test_slot_balancing_preserves_packed_cells_and_domain_rows():
    # The former searches split [10, 11] and traded [0] / [7] for [14] / [8] across domains.
    lengths = [9, 2, 10, 12, 7, 1, 10, 10, 12, 2, 14, 2, 9, 2, 12]
    plan = plan_microbatch_pack(lengths, sync_domains=[[0, 1], [2, 3]], max_token_len=16)
    _assert_valid_plan(plan, lengths, 16)
    assert plan.cells == [
        [[10, 11], [0], [9]],
        [[3, 13, 5], [7], [1]],
        [[8], [2], [12]],
        [[14], [6], [4]],
    ]


def test_plan_microbatch_pack_divisor_min_rows_and_ordering():
    seqlens = [2048] * 48
    plan = plan_microbatch_pack(
        seqlens,
        dp_size=4,
        max_token_len=4096,
        pp_size=4,
        num_batches_divided_by=4,
        min_num_micro_batch=7,
    )
    _assert_valid_plan(plan, seqlens, max_token_len=4096)
    assert plan.num_rows == 8
    spec = PackingSpec(max_token_len=4096, pp_size=4, num_batches_divided_by=4, min_num_micro_batch=7)
    spec.validate_cells(plan.cells, plan.num_rows, seqlens, dp_size=4)

    # Row order: largest_first places heaviest row first
    skewed = [8000, 8000, 7000, 7000, 2000, 2000, 1000, 1000]
    plan_lf = plan_microbatch_pack(skewed, dp_size=2, max_token_len=8000, row_order_mode="largest_first")
    row0_max = max(sum(skewed[i] for i in plan_lf.cells[d][0]) for d in range(2))
    row_last_max = max(sum(skewed[i] for i in plan_lf.cells[d][-1]) for d in range(2))
    assert row0_max >= row_last_max


def test_plan_microbatch_pack_input_validation():
    with pytest.raises(ValueError, match="Either sync_domains or positive int dp_size"):
        plan_microbatch_pack([10, 10], max_token_len=20)
    with pytest.raises(ValueError, match="equal sizes"):
        plan_microbatch_pack([10, 10, 10], sync_domains=[[0, 1], [2]], max_token_len=20)
    with pytest.raises(ValueError, match="partition range"):
        plan_microbatch_pack([10, 10, 10, 10], sync_domains=[[0, 1], [1, 2]], max_token_len=20)
    with pytest.raises(ValueError, match="exceeds max_token_len"):
        plan_microbatch_pack([30, 10], dp_size=2, max_token_len=20)
    with pytest.raises(ValueError, match="Window size"):
        plan_microbatch_pack([10], dp_size=2, max_token_len=20)
    with pytest.raises(ValueError, match="non-negative"):
        plan_microbatch_pack([-1, 10], dp_size=2, max_token_len=20)
    with pytest.raises(ValueError, match="row_order_mode"):
        plan_microbatch_pack([10, 10], dp_size=2, max_token_len=20, row_order_mode="invalid")
