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
"""Regression coverage for verl#6492."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

import verl.utils.distributed.device as device_module


def _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size: int = 4, cp_size: int = 1, cp_rank: int = 0):
    megatron = types.ModuleType("megatron")
    core = types.ModuleType("megatron.core")
    parallel_state = types.ModuleType("megatron.core.parallel_state")
    packed_seq_params = types.ModuleType("megatron.core.packed_seq_params")

    parallel_state.get_context_parallel_world_size = lambda: cp_size
    parallel_state.get_context_parallel_rank = lambda: cp_rank
    parallel_state.get_context_parallel_group = lambda: object()
    parallel_state.get_tensor_model_parallel_world_size = lambda: tp_size

    parallel_state.get_dynamic_data_context_parallel_groups = lambda group_size: ("dcp", group_size)

    class PackedSeqParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    packed_seq_params.PackedSeqParams = PackedSeqParams

    core.parallel_state = parallel_state
    megatron.core = core
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", parallel_state)
    monkeypatch.setitem(sys.modules, "megatron.core.packed_seq_params", packed_seq_params)
    monkeypatch.setattr(device_module, "is_npu_available", False)

    util_path = Path(__file__).parents[2] / "verl" / "workers" / "engine" / "megatron" / "models" / "util.py"
    spec = importlib.util.spec_from_file_location("mcore_util_regression", util_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _nested_tensor(rows: list[torch.Tensor]) -> torch.Tensor:
    return torch.nested.as_nested_tensor(rows, layout=torch.jagged)


def test_preprocess_thd_engine_rounds_packed_length_to_bucket_without_cp(monkeypatch):
    mcore_util = _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size=1, cp_size=1)
    input_ids = _nested_tensor([torch.arange(513)])

    packed, _, _ = mcore_util.preprocess_thd_engine(input_ids, pad_to_length_bucket=512)

    assert packed.shape == (1, 1024)


def test_vlm_thd_repacking_preserves_bucketed_lengths(monkeypatch):
    """Qwen VLM repacking must agree with the outer THD metadata."""
    mcore_util = _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size=4, cp_size=1)
    rows = [torch.arange(7) + 1, torch.arange(2212) + 20]
    input_ids = _nested_tensor(rows)
    _, packed_seq_params, _ = mcore_util.preprocess_thd_engine(input_ids, pad_to_length_bucket=512)

    dense_ids, attention_mask = mcore_util.build_vlm_attn_mask_thd(
        input_ids,
        pad_token_id=0,
        packed_seq_params=packed_seq_params,
    )
    repacked_ids, repacked_params = mcore_util.preprocess_packed_seqs(dense_ids, attention_mask)

    assert dense_ids.shape == (2, 2552)
    assert attention_mask.sum(dim=-1).tolist() == [8, 2552]
    assert repacked_ids.shape == (1, 2560)
    torch.testing.assert_close(repacked_params.cu_seqlens_q_padded, packed_seq_params.cu_seqlens_q_padded)
    restored = mcore_util.postprocess_thd_engine(repacked_ids, packed_seq_params, input_ids, batch_size=2)
    for actual, expected in zip(restored.unbind(), rows, strict=True):
        torch.testing.assert_close(actual, expected)


def test_vlm_thd_mask_without_packed_metadata_keeps_original_lengths(monkeypatch):
    mcore_util = _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size=1, cp_size=1)
    input_ids = _nested_tensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])

    dense_ids, attention_mask = mcore_util.build_vlm_attn_mask_thd(input_ids, pad_token_id=0)

    assert dense_ids.tolist() == [[1, 2, 3], [4, 5, 0]]
    assert attention_mask.tolist() == [[True, True, True], [True, True, False]]


def test_preprocess_thd_engine_pads_to_minimum_rows(monkeypatch):
    mcore_util = _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size=1)
    input_ids = _nested_tensor([torch.arange(100, dtype=torch.long)])

    local_ids, packed_seq_params, local_positions = mcore_util.preprocess_thd_engine(
        input_ids,
        min_local_rows=128,
    )

    assert local_ids.shape == (1, 128)
    assert packed_seq_params.cu_seqlens_q_padded.tolist() == [0, 128]
    torch.testing.assert_close(local_ids[0, :100], torch.arange(100, dtype=torch.long))
    torch.testing.assert_close(local_ids[0, 100:], torch.zeros(28, dtype=torch.long))
    torch.testing.assert_close(local_positions[0, :100], torch.arange(100, dtype=torch.long))
    torch.testing.assert_close(local_positions[0, 100:], torch.zeros(28, dtype=torch.long))


@pytest.mark.parametrize(
    ("seqlens", "cp_size", "tp_size", "cp_layout", "min_local_rows"),
    [
        ([4], 2, 1, "zigzag", 3),
        ([3, 4], 4, 2, "zigzag", 9),
        ([4], 2, 4, "contiguous", 5),
    ],
)
def test_preprocess_and_postprocess_thd_engine_align_min_local_rows(
    monkeypatch, seqlens, cp_size, tp_size, cp_layout, min_local_rows
):
    rows = [torch.arange(1, length + 1, dtype=torch.long) for length in seqlens]
    input_ids = _nested_tensor(rows)

    rank_locals = []
    packed_seq_params = None
    for cp_rank in range(cp_size):
        mcore_util = _load_mcore_util_with_stubbed_megatron(
            monkeypatch, tp_size=tp_size, cp_size=cp_size, cp_rank=cp_rank
        )
        local_ids, packed_seq_params, _ = mcore_util.preprocess_thd_engine(
            input_ids,
            cp_layout=cp_layout,
            min_local_rows=min_local_rows,
        )
        rank_locals.append(local_ids)

    align_size, _ = mcore_util.get_thd_padding_alignment(tp_size, cp_size, cp_layout=cp_layout)
    padded_seqlens = packed_seq_params.cu_seqlens_q_padded.diff()
    assert (padded_seqlens % align_size == 0).all()
    assert all(local.shape[1] >= min_local_rows for local in rank_locals)
    assert all(local.shape[1] % tp_size == 0 for local in rank_locals)

    def fake_all_gather(outputs, local_output, group):
        del group
        for destination, source in zip(outputs, rank_locals, strict=True):
            destination.copy_(source)

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    restored = mcore_util.postprocess_thd_engine(
        rank_locals[-1],
        packed_seq_params,
        input_ids,
        batch_size=len(rows),
        cp_layout=cp_layout,
    )
    for actual, expected in zip(restored.unbind(), rows, strict=True):
        torch.testing.assert_close(actual, expected)


def test_preprocess_thd_engine_rejects_non_positive_min_local_rows(monkeypatch):
    mcore_util = _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size=1, cp_size=2)
    input_ids = _nested_tensor([torch.arange(1, 5, dtype=torch.long)])

    with pytest.raises(ValueError, match="min_local_rows must be positive"):
        mcore_util.preprocess_thd_engine(input_ids, min_local_rows=0)


def test_thd_router_replay_drops_record_padding_and_restores_expert_zero(monkeypatch):
    mcore_util = _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size=2, cp_size=1)
    input_ids = _nested_tensor([torch.arange(7, dtype=torch.long)])
    recorded_routes = torch.tensor([[[[1]], [[2]], [[3]], [[4]], [[5]], [[6]], [[7]], [[9]]]], dtype=torch.uint8)

    _, packed_seq_params, _ = mcore_util.preprocess_thd_engine(input_ids)
    exported_routes = mcore_util.postprocess_thd_engine(
        recorded_routes,
        packed_seq_params,
        input_ids,
        batch_size=1,
    )
    replay_routes, _, _ = mcore_util.preprocess_thd_engine(exported_routes)

    torch.testing.assert_close(replay_routes[0, :7], recorded_routes[0, :7])
    assert replay_routes[0, 7].item() == 0


@pytest.mark.parametrize("cp_rank", [0, 1])
def test_preprocess_thd_engine_pads_multidimensional_router_data(monkeypatch, cp_rank):
    mcore_util = _load_mcore_util_with_stubbed_megatron(
        monkeypatch,
        tp_size=1,
        cp_size=2,
        cp_rank=cp_rank,
    )
    route = torch.arange(48 * 8, dtype=torch.long).reshape(1, 48, 8)
    routed_experts = _nested_tensor([route])

    local_routes, packed_seq_params, _ = mcore_util.preprocess_thd_engine(routed_experts)

    expected = torch.zeros((2, 48, 8), dtype=torch.long)
    if cp_rank == 0:
        expected[0] = route[0]
    assert local_routes.shape == (1, 2, 48, 8)
    assert packed_seq_params.cu_seqlens_q_padded.tolist() == [0, 4]
    torch.testing.assert_close(local_routes[0], expected)


# [1..7] is padded to [1, 2, 3, 4, 5, 6, 7, 0], and rolling it by -1 gives [2, 3, 4, 5, 6, 7, 0, 1].
# Zigzag gives rank 0 the global rows {0, 1, 6, 7} and rank 1 the rows {2, 3, 4, 5}.
@pytest.mark.parametrize(
    ("cp_rank", "expected"),
    [
        (0, [2, 3, 0, 1]),
        (1, [4, 5, 6, 7]),
    ],
)
def test_preprocess_thd_engine_preserves_1d_zigzag_roll_alignment(monkeypatch, cp_rank, expected):
    mcore_util = _load_mcore_util_with_stubbed_megatron(
        monkeypatch,
        tp_size=1,
        cp_size=2,
        cp_rank=cp_rank,
    )
    labels = _nested_tensor([torch.arange(1, 8, dtype=torch.long)])

    local_labels, packed_seq_params, _ = mcore_util.preprocess_thd_engine(labels, need_roll=True)

    assert packed_seq_params.cu_seqlens_q_padded.tolist() == [0, 8]
    torch.testing.assert_close(local_labels[0], torch.tensor(expected, dtype=torch.long))


@pytest.mark.parametrize(
    ("cp_rank", "expected_ids", "expected_positions"),
    [
        (0, [10, 11, 12, 13, 14], [0, 1, 2, 3, 4]),
        (1, [0, 20, 21, 22, 0], [0, 0, 1, 2, 0]),
    ],
)
def test_preprocess_thd_engine_contiguous_uses_global_packed_intervals(
    monkeypatch, cp_rank, expected_ids, expected_positions
):
    mcore_util = _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size=1, cp_size=2, cp_rank=cp_rank)
    input_ids = _nested_tensor(
        [
            torch.tensor([10, 11, 12, 13, 14], dtype=torch.long),
            torch.tensor([20, 21, 22], dtype=torch.long),
        ]
    )

    local_ids, packed_seq_params, local_positions = mcore_util.preprocess_thd_engine(
        input_ids,
        cp_layout="contiguous",
    )

    assert packed_seq_params.cu_seqlens_q_padded.tolist() == [0, 6, 10]
    # A zigzag-only factor of two would incorrectly pad these rows to 8 and 4.
    assert packed_seq_params.cu_seqlens_q_padded.tolist() != [0, 8, 12]
    torch.testing.assert_close(local_ids[0], torch.tensor(expected_ids, dtype=torch.long))
    torch.testing.assert_close(local_positions[0], torch.tensor(expected_positions, dtype=torch.long))


def test_preprocess_thd_engine_rejects_unknown_cp_layout(monkeypatch):
    mcore_util = _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size=1, cp_size=2)
    input_ids = _nested_tensor([torch.tensor([10, 11], dtype=torch.long)])

    with pytest.raises(ValueError, match="Unsupported context parallel layout: interleaved"):
        mcore_util.preprocess_thd_engine(input_ids, cp_layout="interleaved")


def test_preprocess_thd_engine_contiguous_rolls_each_sequence_independently(monkeypatch):
    mcore_util = _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size=1, cp_size=2, cp_rank=0)
    labels = _nested_tensor(
        [
            torch.tensor([1, 2, 3, 4], dtype=torch.long),
            torch.tensor([5, 6, 7, 8], dtype=torch.long),
        ]
    )

    local_labels, _, _ = mcore_util.preprocess_thd_engine(
        labels,
        need_roll=True,
        cp_layout="contiguous",
    )

    torch.testing.assert_close(local_labels[0], torch.tensor([2, 3, 4, 1], dtype=torch.long))


def test_postprocess_thd_engine_contiguous_inverts_global_intervals(monkeypatch):
    mcore_util = _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size=1, cp_size=2, cp_rank=0)
    input_ids = _nested_tensor(
        [
            torch.tensor([10, 11, 12, 13, 14], dtype=torch.long),
            torch.tensor([20, 21, 22], dtype=torch.long),
        ]
    )
    _, packed_seq_params, _ = mcore_util.preprocess_thd_engine(input_ids, cp_layout="contiguous")
    rank_outputs = [
        torch.tensor([[[100, 0], [101, 0], [102, 0], [103, 0], [104, 0]]], dtype=torch.float32)[..., 0],
        torch.tensor([[[105, 0], [106, 0], [107, 0], [108, 0], [109, 0]]], dtype=torch.float32)[..., 0],
    ]
    assert not rank_outputs[0].is_contiguous()

    def fake_all_gather(outputs, local_output, group):
        del group
        assert local_output.is_contiguous()
        assert all(output.is_contiguous() for output in outputs)
        for destination, source in zip(outputs, rank_outputs, strict=True):
            destination.copy_(source)

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)

    restored = mcore_util.postprocess_thd_engine(
        rank_outputs[0],
        packed_seq_params,
        input_ids,
        batch_size=2,
        cp_layout="contiguous",
    )

    torch.testing.assert_close(restored[0], torch.tensor([100, 101, 102, 103, 104], dtype=torch.float32))
    torch.testing.assert_close(restored[1], torch.tensor([106, 107, 108], dtype=torch.float32))


def test_postprocess_thd_engine_rejects_unknown_cp_layout(monkeypatch):
    mcore_util = _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size=1, cp_size=2)

    with pytest.raises(ValueError, match="Unsupported context parallel layout: interleaved"):
        mcore_util.postprocess_thd_engine(
            torch.empty(1, 1),
            packed_seq_params=None,
            input_ids=torch.empty(1),
            batch_size=1,
            post_process=False,
            cp_layout="interleaved",
        )


def test_preprocess_thd_engine_pads_short_topk_sequence_dimension(monkeypatch):
    mcore_util = _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size=1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 1)
    topk = 64
    teacher_logprobs = _nested_tensor([torch.arange(topk, dtype=torch.float32).reshape(1, topk)])

    packed, packed_seq_params, position_ids = mcore_util.preprocess_thd_engine(
        teacher_logprobs,
        local_cp_size=2,
    )

    assert packed.shape == (1, 2, topk)
    torch.testing.assert_close(packed, torch.zeros_like(packed))
    torch.testing.assert_close(position_ids, torch.tensor([[1, 0]], dtype=torch.long))
    assert packed_seq_params.local_cp_size == 2
