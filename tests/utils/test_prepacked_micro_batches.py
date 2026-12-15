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

import pickle
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.microbatch_packing import LOCAL_PREPACKED_SIZES_KEY, PackingSpec
from verl.workers.engine import prepacked
from verl.workers.engine.utils import prepare_micro_batches

SIZES = "prepacked_micro_batch_sizes"


def _batch(lengths=(2, 4, 1, 3), *, ragged=False, sizes=(2, 2), **metadata):
    rows = [torch.full((length,), i + 1) for i, length in enumerate(lengths)]
    if ragged:
        fields = {"input_ids": torch.nested.as_nested_tensor(rows, layout=torch.jagged)}
    else:
        ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
        fields = {"input_ids": ids, "attention_mask": ids != 0}
    data = TensorDict(fields, batch_size=[len(rows)])
    for k, v in ({SIZES: sizes, "max_token_len_per_gpu": 3, "sp_size": 2} | metadata).items():
        tu.assign_non_tensor_data(data, k, v)
    return data


@pytest.mark.parametrize("ragged", [True, False])
def test_actual_lengths_and_stage_cap(ragged):
    data = _batch(ragged=ragged, sizes=(np.int64(2), 2), force_group_size=2)
    before = data["input_ids"].unbind()
    micro, indices = prepare_micro_batches(data, num_batches_divided_by=2, min_num_micro_batch=2)
    assert indices is None
    assert [len(mb) for mb in micro] == [2, 2]
    for i, after in enumerate(row for mb in micro for row in mb["input_ids"].unbind()):
        torch.testing.assert_close(after, before[i])
    # A controller tag or loss mask must not hide an over-budget row on the execution worker.
    tu.assign_non_tensor_data(data, "global_token_num", [0] * len(data))
    data["loss_mask"] = torch.zeros(len(data), 1)
    tu.assign_non_tensor_data(data, "max_token_len_per_gpu", 2)
    with pytest.raises(ValueError, match="6 actual tokens, exceeding token cap 4"):
        prepare_micro_batches(data)


@pytest.mark.parametrize(
    "sizes",
    [None, [], (), [0, 4], [-1, 5], [2, 1], [2, 3], [True, 3], [2.0, 2], ["2", 2], "22", b"\x02\x02", {2: 2}],
)
def test_rejects_bad_sizes_without_coercion(sizes):
    with pytest.raises(ValueError, match=SIZES):
        prepare_micro_batches(_batch(sizes=sizes))


@pytest.mark.parametrize(
    "metadata,kwargs,message",
    [
        ({"use_dynamic_bsz": False}, {}, "static batching"),
        ({"max_token_len_per_gpu": None}, {}, "max_token_len_per_gpu"),
        ({"sp_size": False}, {}, "sp_size"),
        ({SIZES: [1, 3], "force_group_size": 2}, {}, "force_group_size"),
        ({}, {"min_num_micro_batch": 3}, "min_num_micro_batch"),
        ({}, {"num_batches_divided_by": 4}, "divisor=4"),
        ({}, {"num_batches_divided_by": 0}, "num_batches_divided_by"),
    ],
)
def test_local_runtime_constraints(metadata, kwargs, message):
    with pytest.raises(ValueError, match=message):
        prepare_micro_batches(_batch(**metadata), **kwargs)


@pytest.mark.parametrize("ragged", [True, False])
def test_thd_budget_at_inference_and_update_admission(ragged):
    # 3 * 5 raw tokens fit into 16, but CP2 zigzag needs 3 * 8.
    data = _batch(lengths=(5, 5, 5), ragged=ragged, sizes=(3,), max_token_len_per_gpu=8)
    with pytest.raises(ValueError, match="24 .*cap 16"):
        prepare_micro_batches(data, sequence_length_alignment=4)
    spec = PackingSpec(max_token_len=16, sp_size=2, sequence_length_alignment=4)
    worker = SimpleNamespace(
        _query_dispatch_info=lambda _: SimpleNamespace(bwd_packing_spec=spec),
        engine_config=SimpleNamespace(forward_only=False, use_dynamic_bsz=True, max_token_len_per_gpu=8),
    )
    data = data.exclude(SIZES)
    tu.assign_non_tensor_data(data, "global_mini_batch_sizes", [3])
    tu.assign_non_tensor_data(data, "global_mini_batch_padding_counts", [0])
    tu.assign_non_tensor_data(data, LOCAL_PREPACKED_SIZES_KEY, [[3]])
    with pytest.raises(ValueError, match="24 .*cap 16"):
        prepacked.prepare_prepacked_update(worker, data)
    tu.assign_non_tensor_data(data, LOCAL_PREPACKED_SIZES_KEY, [[2, 1]])
    batches, count = prepacked.prepare_prepacked_update(worker, data)
    assert count == 1
    rows, _ = prepare_micro_batches(next(batches), sequence_length_alignment=4)
    assert list(map(len, rows)) == [2, 1]


def test_ragged_storage_holes_are_not_tokens():
    data = _batch(lengths=(2, 2, 1), sizes=(2, 1), max_token_len_per_gpu=2)
    data["input_ids"] = torch.nested.nested_tensor_from_jagged(
        torch.arange(16), offsets=torch.tensor([0, 5, 11, 16]), lengths=torch.tensor([2, 2, 1])
    )
    micro, indices = prepare_micro_batches(data)
    assert indices is None
    assert [row.numel() for mb in micro for row in mb["input_ids"].unbind()] == [2, 2, 1]


@pytest.mark.parametrize("holes", [False, True])
def test_admitted_contiguous_slices_preserve_ragged_axes_and_non_tensors(holes):
    data = _batch(lengths=(2, 2, 1), sizes=(1, 2), ragged=True)
    if holes:
        data["input_ids"] = torch.nested.nested_tensor_from_jagged(
            torch.arange(16), offsets=torch.tensor([0, 5, 11, 16]), lengths=torch.tensor([2, 2, 1])
        )
    data["position_ids"] = tu.nested_tensor_from_tensor_list(
        [torch.stack([row, row + 10]) for row in data["input_ids"].unbind()], ragged_idx=2
    )
    tu.assign_non_tensor_stack(data, "uids", ["a", "b", "c"])
    tu.assign_non_tensor_data(data, "scalar", "unchanged")
    sliced = prepacked._slice_rows(data, 1, 3)
    for key in ("position_ids", "input_ids"):
        for actual, expected in zip(sliced[key].unbind(), data[key].unbind()[1:], strict=True):
            torch.testing.assert_close(actual, expected)
    assert tu.get(sliced, "uids") == ["b", "c"] and tu.get(sliced, "scalar") == "unchanged"


def test_invalid_padded_mask():
    data = _batch()
    data["attention_mask"] = torch.tensor([[1, -1, 0, 0]]).expand(4, -1)
    with pytest.raises(ValueError, match="binary"):
        prepare_micro_batches(data)
    data["attention_mask"] = torch.ones(4, 1)
    with pytest.raises(ValueError, match="same.*shape"):
        prepare_micro_batches(data)


def test_admitted_jagged_response_padding_uses_local_max_not_sum():
    lengths = [7, 4, 4, 2]
    data = TensorDict(
        {"old_log_probs": tu.nested_tensor_from_tensor_list([torch.arange(n) for n in lengths])}, batch_size=4
    )
    window = prepacked._slice_rows(data, 1, 4)
    spans = {}
    with patch.object(prepacked, "_jagged_span", wraps=prepacked._jagged_span) as measure:
        row = prepacked._slice_rows(window, 0, 2, spans=spans)
        again = prepacked._slice_rows(window.clone(recurse=False), 0, 2, spans=spans)
        assert measure.call_count == 1
    expected = tu.index_select_tensor_dict(data, [1, 2]).to_padded_tensor()["old_log_probs"]
    actual = row.to_padded_tensor()["old_log_probs"]
    assert actual.shape == (2, 4)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(again.to_padded_tensor()["old_log_probs"], expected)


def test_wire_metadata_and_serialized_window_do_not_grant_admission():
    # Even a serialized *genuine* process-local token cannot skip validation on receipt.
    data = _batch(max_token_len_per_gpu=1)
    proof = (prepacked._LOCAL_ADMISSION, ((0, 2), (2, 4)), {})
    tu.assign_non_tensor_data(data, "_verl_update_admission", proof)
    with pytest.raises(ValueError, match="token cap 2"):
        prepare_micro_batches(data)
    data._verl_update_admission = proof
    with pytest.raises(ValueError, match="token cap 2"):
        prepare_micro_batches(pickle.loads(pickle.dumps(data)))


def test_no_admission_on_standard_dynamic_or_static_path():
    data = _batch().exclude(SIZES)
    with patch("verl.workers.engine.prepacked.prepare_prepacked", side_effect=AssertionError):
        assert prepare_micro_batches(data)[0]
        tu.assign_non_tensor_data(data, "use_dynamic_bsz", False)
        tu.assign_non_tensor_data(data, "micro_batch_size_per_gpu", 2)
        micro, indices = prepare_micro_batches(data)
        assert indices is None and [len(mb) for mb in micro] == [2, 2]


def _gloo_worker(rank, rdzv):
    timeout = timedelta(seconds=30)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=f"file://{rdzv}", timeout=timeout)
    try:
        groups = [dist.new_group(ranks=ranks, timeout=timeout) for ranks in ([0, 1], [2, 3])]
        dp = groups[rank // 2]
        # All local plans are valid; each sub-group agrees internally, but ranks disagree on row count.
        data = _batch(sizes=(2, 2) if rank < 2 else (1, 1, 1, 1))
        with pytest.raises(ValueError, match="min=2, max=4"):
            prepare_micro_batches(data, dp_group=dp)
        # Single-rank local validation failure aborts all ranks cleanly without deadlock.
        data = _batch(max_token_len_per_gpu=2 if rank == 1 else 3)
        with pytest.raises(ValueError, match="rank 1"):
            prepare_micro_batches(data, dp_group=dp)
        # Subsequent execution across all ranks succeeds, even with ragged local sample counts.
        data = _batch(lengths=(1, 2, 3), sizes=(1, 2)) if rank == 1 else _batch()
        micro, indices = prepare_micro_batches(data, dp_group=dp)
        assert indices is None and len(micro) == 2
        token = torch.tensor([1])
        for _ in micro:
            dist.all_reduce(token)
        assert token.item() == 16
    finally:
        dist.destroy_process_group()


def test_four_gloo_ranks_reject_across_dp_subgroups(tmp_path):
    mp.spawn(_gloo_worker, args=(str(tmp_path / "gloo"),), nprocs=4)


def _nccl_worker(rank, rdzv):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=2, init_method=f"file://{rdzv}", timeout=timedelta(seconds=30)
    )
    try:
        # Admission must not use the payload device: worker input can still be on host.
        data = _batch(sizes=(2, 2) if rank == 0 else (2, 0))
        with pytest.raises(ValueError, match="rank 1"):
            prepare_micro_batches(data)
        assert len(prepare_micro_batches(_batch())[0]) == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_nccl_available() or torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
def test_nccl_accepts_and_rejects_host_input(tmp_path):
    mp.spawn(_nccl_worker, args=(str(tmp_path / "nccl"),), nprocs=2)
