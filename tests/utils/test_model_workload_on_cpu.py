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

"""Model estimator parity with the historical KK workload and token-bounded plans."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from verl.utils.profiler.flops_counter import ESTIMATE_FUNC
from verl.utils.tensor.batch_plan import (
    BatchPlanSpec,
    compile_batch_plan,
    get_whole_balanced_layout,
    plan_micro_batches,
)
from verl.utils.tensor.seqlen_balancing import calculate_workload, get_window_balanced_layout


@pytest.fixture
def qwen35_config():
    """Text configuration of the Qwen3.5-35B-A3B checkpoint used in the experiments."""
    text = SimpleNamespace(
        model_type="qwen3_5_moe_text",
        vocab_size=248320,
        hidden_size=2048,
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_experts_per_tok=8,
        num_experts=256,
        layer_types=["linear_attention" if (i + 1) % 4 else "full_attention" for i in range(40)],
    )
    return SimpleNamespace(model_type="qwen3_5_moe", text_config=text)


def test_qwen35_workload_matches_archived_experiment(qwen35_config):
    lengths = torch.tensor([139264, 50000, 50000, 50000, 0])
    with patch("verl.utils.profiler.flops_counter.get_device_flops", side_effect=AssertionError("CPU-only planning")):
        workload = calculate_workload(lengths, hf_config=qwen35_config)
    # Archived Qwen3.5 experiment values, in analytical TFLOPs per trajectory.
    torch.testing.assert_close(
        workload, torch.tensor([7686.0251701248, 1662.640128, 1662.640128, 1662.640128, 0.0], dtype=torch.float64)
    )
    torch.testing.assert_close(workload, calculate_workload(lengths, hf_config=qwen35_config.text_config))


def test_dense_workload_uses_registered_text_config():
    config = SimpleNamespace(
        model_type="qwen2",
        hidden_size=128,
        vocab_size=1024,
        num_hidden_layers=4,
        num_key_value_heads=2,
        num_attention_heads=4,
        intermediate_size=512,
    )
    lengths = [1, 512, 1024]
    expected = [ESTIMATE_FUNC["qwen2"](config, length, [length], 1.0) for length in lengths]
    wrapper = SimpleNamespace(model_type="unregistered_wrapper", text_config=config)
    torch.testing.assert_close(
        calculate_workload(torch.tensor(lengths), hf_config=wrapper), torch.tensor(expected, dtype=torch.float64)
    )


def test_estimator_runs_once_per_positive_distinct_length(monkeypatch):
    estimator = Mock(side_effect=lambda config, total, lengths, time: total / time)
    monkeypatch.setitem(ESTIMATE_FUNC, "test_workload", estimator)
    config = SimpleNamespace(model_type="test_workload")
    actual = calculate_workload(torch.tensor([0, 4, 8, 4, 8]), hf_config=config)
    torch.testing.assert_close(actual, torch.tensor([0, 4, 8, 4, 8], dtype=torch.float64))
    assert estimator.call_count == 2
    assert {call.args[1] for call in estimator.call_args_list} == {4, 8}
    assert all(call.args == (config, call.args[1], [call.args[1]], 1.0) for call in estimator.call_args_list)


@pytest.mark.parametrize("bad_cost", [float("nan"), float("inf"), -1.0, 0.0])
def test_invalid_estimator_uses_experimental_fallback(monkeypatch, bad_cost):
    monkeypatch.setitem(ESTIMATE_FUNC, "test_invalid", Mock(return_value=bad_cost))
    config = SimpleNamespace(model_type="test_invalid", hidden_size=128)
    lengths = torch.tensor([1, 2, 3])
    torch.testing.assert_close(calculate_workload(lengths, hf_config=config), 768 * lengths + lengths**2)


def test_incomplete_estimator_and_hybrid_fallback():
    lengths = torch.tensor([0, 1, 2048])
    incomplete = SimpleNamespace(model_type="qwen2", hidden_size=128)
    torch.testing.assert_close(calculate_workload(lengths, hf_config=incomplete), 768 * lengths + lengths**2)
    hybrid = SimpleNamespace(
        model_type="unknown",
        hidden_size=128,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
    )
    torch.testing.assert_close(calculate_workload(lengths, hf_config=hybrid), 3072 * lengths + lengths**2)
    torch.testing.assert_close(calculate_workload(lengths), 24576 * lengths + lengths**2)
    assert calculate_workload(torch.tensor([], dtype=torch.int64), hf_config=incomplete).numel() == 0


@pytest.mark.parametrize("explicit_windows", [False, True])
def test_model_flops_changes_dp_assignment_within_the_same_window(qwen35_config, explicit_windows):
    lengths = [57000, 32000, 74000, 123000, 7000, 138000, 93000, 82000]
    spec = BatchPlanSpec(max_token_len=200000)
    plans_by_model = []
    for hf_config in (qwen35_config, None):
        costs = calculate_workload(torch.tensor(lengths, dtype=torch.int64), hf_config=hf_config)
        if explicit_windows:
            layout = get_window_balanced_layout(costs, [list(range(8))], 2)
        else:
            layout = get_whole_balanced_layout(costs, [list(range(4)), list(range(4, 8))], mini_batch_size=8)
        plans_by_model.append(compile_batch_plan(lengths, layout, spec, hf_config=hf_config))
    plans, legacy = plans_by_model
    assert {tuple(sorted(p["sample_indices"])) for p in plans} == {(0, 4, 5, 6), (1, 2, 3, 7)}
    assert {tuple(sorted(p["sample_indices"])) for p in legacy} == {(0, 1, 5, 7), (2, 3, 4, 6)}
    assert sorted(i for p in plans for i in p["sample_indices"]) == list(range(8))
    for plan in plans:
        mini = plan["mini_batches"][0]
        assert mini["global_batch_size"] == 8
        assert len(mini["indices"]) == 4
        for micro in mini["micro_plan"]["indices"]:
            assert sum(lengths[plan["sample_indices"][mini["indices"][i]]] for i in micro) <= spec.max_token_len


def test_model_flops_changes_micro_kk_without_relaxing_the_token_limit(qwen35_config):
    lengths = [59000, 15000, 8000, 39000, 54000, 58000, 19000, 31000]
    spec = BatchPlanSpec(max_token_len=100000)
    planned = plan_micro_batches([lengths], spec, hf_config=qwen35_config)[0]
    assert planned == [[0, 1, 6], [2, 5, 7], [3, 4]]
    assert len(plan_micro_batches([lengths], spec)[0]) == 4
    assert sorted(i for micro in planned for i in micro) == list(range(8))
    assert all(sum(lengths[i] for i in micro) <= 100000 for micro in planned)
