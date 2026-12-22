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

"""Parity with legacy KK splitting and optimizer-step sample membership."""

from dataclasses import asdict
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict
from transfer_queue import BatchMeta, KVBatchMeta

from verl.protocol import BatchData
from verl.single_controller.base.decorator import make_nd_compute_dataproto_dispatch_fn
from verl.single_controller.base.worker import DispatchInfo
from verl.single_controller.base.worker_group import WorkerGroup
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.batch_plan import (
    DISPATCH_PLAN_KEY,
    MICRO_PLAN_KEY,
    MINI_PLAN_KEY,
    BatchPlanSpec,
    compile_batch_plan,
    get_whole_balanced_layout,
    iterate_batch_plan,
    plan_micro_batches,
)
from verl.utils.tensor.seqlen_balancing import calculate_workload, rearrange_micro_batches, restore_dynamic_batch
from verl.workers.engine.utils import prepare_micro_batches


def _batch(lengths):
    batch = TensorDict(
        {
            "input_ids": tu.nested_tensor_from_tensor_list([torch.arange(length) for length in lengths]),
            "sample_id": torch.arange(len(lengths)),
            "loss_mask": torch.tensor([int(i % 5 != 0) for i in range(len(lengths))]),
        },
        batch_size=[len(lengths)],
    )
    return batch


def _seeded_plan(lengths, dp_size, mini_batch_size, spec, epochs=1, seed=42, dataloader_kwargs=None):
    """Compile test fixtures from contiguous rank shards through the production layout/compiler APIs."""
    local_batch = len(lengths) // dp_size
    samples_by_rank = [list(range(rank * local_batch, (rank + 1) * local_batch)) for rank in range(dp_size)]
    costs = calculate_workload(torch.tensor(lengths, dtype=torch.int64))
    layout = get_whole_balanced_layout(
        costs, samples_by_rank, mini_batch_size, epochs, seed, dataloader_kwargs, spec.force_group_size
    )
    return compile_batch_plan(lengths, layout, spec)


@pytest.mark.parametrize("alignment", [1, 4])
@pytest.mark.parametrize("group_size", [1, 2])
@pytest.mark.parametrize("divisor", [None, 2])
def test_micro_plan_matches_legacy_kk(alignment, group_size, divisor):
    lengths = [2, 7, 9, 3, 6, 5, 8, 4, 3, 8, 5, 7, 4, 2, 6, 9]
    spec = BatchPlanSpec(
        max_token_len=40,
        sequence_length_alignment=alignment,
        batch_length_alignment=8,
        force_group_size=group_size,
        num_batches_divided_by=divisor,
    )
    planned = plan_micro_batches([lengths], spec)[0]
    _, legacy = rearrange_micro_batches(
        _batch(lengths),
        max_token_len=40,
        sequence_length_alignment=alignment,
        batch_length_alignment=8,
        force_group_size=group_size,
        num_batches_divided_by=divisor,
    )
    assert planned == legacy
    data = _batch(lengths)
    tu.assign_non_tensor(data, use_dynamic_bsz=True, max_token_len_per_gpu=40, force_group_size=group_size)
    tu.assign_non_tensor_data(data, MICRO_PLAN_KEY, {"spec": asdict(spec), "indices": planned})
    with patch.object(dist, "all_reduce", side_effect=AssertionError("plan must not run collectives")):
        micros, indices = prepare_micro_batches(
            data, num_batches_divided_by=divisor, sequence_length_alignment=alignment, batch_length_alignment=8
        )
    ids = torch.cat([micro["sample_id"] for micro in micros])
    torch.testing.assert_close(restore_dynamic_batch(ids, indices), data["sample_id"])
    assert MICRO_PLAN_KEY not in data
    assert all(MICRO_PLAN_KEY not in micro for micro in micros)


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("dp_size", [1, 2, 4])
def test_epochs_preserve_each_global_optimizer_batch(shuffle, dp_size):
    lengths = [2 + i % 7 for i in range(32)]
    epochs, mini_size, seed = 3, 16, 17
    spec = BatchPlanSpec(max_token_len=32)
    plans = _seeded_plan(lengths, dp_size, mini_size, spec, epochs, seed, {"shuffle": shuffle})
    legacy = [
        list(
            tu.make_iterator(
                TensorDict({"id": torch.arange(32 // dp_size) + rank * (32 // dp_size)}, batch_size=[32 // dp_size]),
                mini_size // dp_size,
                epochs,
                seed + rank,
                {"shuffle": shuffle},
            )
        )
        for rank in range(dp_size)
    ]
    for step in range(epochs * 2):
        actual = [
            plans[rank]["sample_indices"][i]
            for rank in range(dp_size)
            for i in plans[rank]["mini_batches"][step]["indices"]
        ]
        expected = [int(i) for rank in range(dp_size) for i in legacy[rank][step]["id"]]
        assert sorted(actual) == sorted(expected)
        assert len({len(plans[rank]["mini_batches"][step]["micro_plan"]["indices"]) for rank in range(dp_size)}) == 1
    assert plans == _seeded_plan(lengths, dp_size, mini_size, spec, epochs, seed, {"shuffle": shuffle})


def test_epoch_layout_preserves_seeded_membership_with_noncontiguous_global_rows():
    lengths = [2 + i % 7 for i in range(32)]
    rank_samples = [list(range(0, 32, 2))[::-1], list(range(1, 32, 2))]
    spec = BatchPlanSpec(max_token_len=32)
    layout = get_whole_balanced_layout(
        lengths, rank_samples, 16, epochs=3, seed=17, dataloader_kwargs={"shuffle": True}
    )
    plans = compile_batch_plan(lengths, layout, spec)
    legacy = [
        list(
            tu.make_iterator(
                TensorDict({"id": torch.tensor(samples)}, batch_size=[16]), 8, 3, 17 + rank, {"shuffle": True}
            )
        )
        for rank, samples in enumerate(rank_samples)
    ]
    for step, samples_by_rank in enumerate(layout):
        assert sorted(i for samples in samples_by_rank for i in samples) == sorted(
            int(i) for minis in legacy for i in minis[step]["id"]
        )
        for rank, samples in enumerate(samples_by_rank):
            plan = plans[rank]
            assert [plan["sample_indices"][i] for i in plan["mini_batches"][step]["indices"]] == samples


def test_compiler_reuses_rank_unions_and_step_statistics_for_repeated_samples():
    lengths = [2, 3, 4, 5, 6, 7]
    layout = [[[4, 0], [1, 3]], [[1, 4], [5, 0]]]
    plans = compile_batch_plan(lengths, layout, BatchPlanSpec(max_token_len=16), padding_mask=[False] * 5 + [True])
    assert [plan["sample_indices"] for plan in plans] == [[4, 0, 1], [1, 3, 5, 0]]
    assert [[mini["indices"] for mini in plan["mini_batches"]] for plan in plans] == [
        [[0, 1], [2, 0]],
        [[0, 1], [2, 3]],
    ]
    for step, real_count in enumerate([4, 3]):
        minis = [plan["mini_batches"][step] for plan in plans]
        assert all(mini["global_batch_size"] == real_count for mini in minis)
        assert minis[0]["global_token_num"] is minis[1]["global_token_num"]
        assert minis[0]["global_token_num"] == [lengths[i] for samples in layout[step] for i in samples]


@pytest.mark.parametrize("use_metadata", [False, True])
def test_transport_selects_rank_union_and_does_not_mutate_input(use_metadata):
    lengths = [2 + i % 7 for i in range(32)]
    plans = _seeded_plan(lengths, 2, 16, BatchPlanSpec(max_token_len=32), 3, 17, {"shuffle": True})
    if use_metadata:
        data = BatchMeta(
            global_indexes=list(range(32)),
            partition_ids=["test"] * 32,
            extra_info={DISPATCH_PLAN_KEY: plans, "temperature": 0.7},
        )
    else:
        data = _batch(lengths)
        tu.assign_non_tensor_data(data, DISPATCH_PLAN_KEY, plans)
    shards = BatchData(data).chunk(2)
    for rank, shard in enumerate(shards):
        if use_metadata:
            assert shard.global_indexes == plans[rank]["sample_indices"]
            assert DISPATCH_PLAN_KEY not in shard.extra_info
            assert len(shard.extra_info[MINI_PLAN_KEY]["mini_batches"]) == 6
            assert shard.extra_info["temperature"] == 0.7
        else:
            assert shard["sample_id"].tolist() == plans[rank]["sample_indices"]
            plan = tu.pop(shard, MINI_PLAN_KEY)
            for mini in iterate_batch_plan(shard, plan):
                assert len(mini) == 8
                tu.assign_non_tensor(mini, use_dynamic_bsz=True, max_token_len_per_gpu=32)
                micros, _ = prepare_micro_batches(mini)
                assert sum(len(micro) for micro in micros) == 8
                assert all(int(micro["input_ids"].offsets()[-1]) <= 32 for micro in micros)
    if use_metadata:
        assert data.extra_info[DISPATCH_PLAN_KEY] == plans
    else:
        assert tu.get(data, DISPATCH_PLAN_KEY) == plans


def test_kv_transport_converts_once_on_driver():
    plans = _seeded_plan([3] * 8, 2, 8, BatchPlanSpec(max_token_len=8))
    kv_meta = KVBatchMeta(
        partition_id="test",
        keys=[str(i) for i in range(8)],
        tags=[{} for _ in range(8)],
        extra_info={DISPATCH_PLAN_KEY: plans},
    )
    meta = BatchMeta(global_indexes=list(range(8)), partition_ids=["test"] * 8, extra_info=kv_meta.extra_info)
    with patch("verl.utils.misc.transferqueue_utils.kv_batch_meta2batch_meta", return_value=meta) as convert:
        shards = BatchData(kv_meta).chunk(2)
    convert.assert_called_once_with(kv_meta)
    assert [shard.global_indexes for shard in shards] == [plan["sample_indices"] for plan in plans]


def test_static_plan_keeps_original_order_and_none_restore_indices():
    spec = BatchPlanSpec(use_dynamic_bsz=False, micro_batch_size=2)
    plans = _seeded_plan([3] * 16, 2, 8, spec)
    data = _batch([3] * 16)
    tu.assign_non_tensor(data, use_dynamic_bsz=False, micro_batch_size_per_gpu=2)
    tu.assign_non_tensor_data(data, DISPATCH_PLAN_KEY, plans)
    for shard in BatchData(data).chunk(2):
        for mini in iterate_batch_plan(shard, tu.pop(shard, MINI_PLAN_KEY)):
            expected = mini["sample_id"].clone()
            micros, indices = prepare_micro_batches(mini)
            assert indices is None
            assert [len(micro) for micro in micros] == [2, 2]
            torch.testing.assert_close(torch.cat([micro["sample_id"] for micro in micros]), expected)
            assert MICRO_PLAN_KEY not in mini
            assert all(MICRO_PLAN_KEY not in micro for micro in micros)
            storage_ptr = mini["sample_id"].untyped_storage().data_ptr()
            assert all(micro["sample_id"].untyped_storage().data_ptr() == storage_ptr for micro in micros)


@pytest.mark.parametrize(
    "spec",
    [BatchPlanSpec(max_token_len=8), BatchPlanSpec(use_dynamic_bsz=False, micro_batch_size=2)],
    ids=["dynamic", "static"],
)
def test_generic_chunk_ignores_micro_plan(spec):
    data = _batch([2, 3, 4, 5])
    tu.assign_non_tensor(data, micro_batch_size_per_gpu=2)
    plan = {"spec": asdict(spec), "indices": [[0, 1], [2, 3]]}
    tu.assign_non_tensor_data(data, MICRO_PLAN_KEY, plan)

    chunks = tu.chunk_tensordict(data, 4)

    assert [chunk["sample_id"].tolist() for chunk in chunks] == [[0], [1], [2], [3]]
    assert [int(chunk["input_ids"].offsets().diff().item()) for chunk in chunks] == [2, 3, 4, 5]
    assert tu.get(data, MICRO_PLAN_KEY) == plan


def test_static_engine_rejects_reordered_micro_plan():
    data = _batch([2, 3, 4, 5])
    spec = BatchPlanSpec(use_dynamic_bsz=False, micro_batch_size=2)
    tu.assign_non_tensor(data, use_dynamic_bsz=False, micro_batch_size_per_gpu=2)
    tu.assign_non_tensor_data(data, MICRO_PLAN_KEY, {"spec": asdict(spec), "indices": [[2, 3], [0, 1]]})
    with pytest.raises(ValueError, match="contiguous fixed-size chunk order"):
        prepare_micro_batches(data)


@pytest.mark.parametrize(
    "lengths,spec",
    [
        ([[9, 9]], BatchPlanSpec(max_token_len=8)),
        ([[5, 5], [1, 1]], BatchPlanSpec(max_token_len=8, num_batches_divided_by=3)),
        ([[5, 5, 5]], BatchPlanSpec(max_token_len=8, force_group_size=2)),
        ([[1, 1]], BatchPlanSpec(max_token_len=4, batch_length_alignment=8)),
    ],
)
def test_unsatisfiable_constraints_fail_on_driver(lengths, spec):
    with pytest.raises(ValueError):
        plan_micro_batches(lengths, spec)


def test_mismatched_or_incomplete_plan_fails_before_execution():
    for indices, capacity in [([[0, 0]], 8), ([[0], [1]], 9)]:
        data = _batch([2, 3])
        tu.assign_non_tensor(data, use_dynamic_bsz=True, max_token_len_per_gpu=8)
        spec = BatchPlanSpec(max_token_len=capacity)
        tu.assign_non_tensor_data(data, MICRO_PLAN_KEY, {"spec": asdict(spec), "indices": indices})
        with pytest.raises(ValueError):
            prepare_micro_batches(data)


def _distributed_parity(rank, init_file):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        lengths = [2, 9, 3, 8, 5, 7, 6, 4] * 2
        spec = BatchPlanSpec(max_token_len=16, num_batches_divided_by=2)
        plans = _seeded_plan(lengths, 2, 16, spec, 2, 29, {"shuffle": True})
        param = torch.tensor(0.25, requires_grad=True)
        baseline = param.detach().clone().requires_grad_()
        for step, mini in enumerate(plans[rank]["mini_batches"]):
            sample_ids = [plans[rank]["sample_indices"][i] for i in mini["indices"]]
            batch = _batch([lengths[i] for i in sample_ids])
            _, legacy = rearrange_micro_batches(batch, 16, dp_group=dist.group.WORLD, num_batches_divided_by=2)
            assert legacy == mini["micro_plan"]["indices"]
            tu.assign_non_tensor(batch, use_dynamic_bsz=True, max_token_len_per_gpu=16)
            tu.assign_non_tensor_data(batch, MICRO_PLAN_KEY, mini["micro_plan"])
            with patch.object(dist, "all_reduce", side_effect=AssertionError("planning collective")):
                micros, _ = prepare_micro_batches(batch, dp_group=dist.group.WORLD, num_batches_divided_by=2)
            # Masked padding remains attached to each sample; check a complete optimizer update.
            global_ids = [
                plans[r]["sample_indices"][i] for r in range(2) for i in plans[r]["mini_batches"][step]["indices"]
            ]
            denominator = sum(i % 5 != 0 for i in global_ids)
            x = torch.tensor(sample_ids, dtype=torch.float32) / 16
            mask = torch.tensor([i % 5 != 0 for i in sample_ids])
            for micro in micros:
                idx = micro["sample_id"]
                (((param * x[idx] - 1) ** 2 * mask[idx]).sum() * 2 / denominator).backward()
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad /= 2
            full_x = torch.tensor(global_ids, dtype=torch.float32) / 16
            full_mask = torch.tensor([i % 5 != 0 for i in global_ids])
            (((baseline * full_x - 1) ** 2 * full_mask).sum() / denominator).backward()
            torch.testing.assert_close(param.grad, baseline.grad)
            with torch.no_grad():
                param -= 0.1 * param.grad
                baseline -= 0.1 * baseline.grad
            param.grad = baseline.grad = None
            torch.testing.assert_close(param, baseline)
    finally:
        dist.destroy_process_group()


def test_two_dp_gloo_legacy_and_masked_optimizer_parity(tmp_path):
    mp.spawn(_distributed_parity, args=(str(tmp_path / "gloo_init"),), nprocs=2, join=True)


@pytest.mark.parametrize("metadata", [False, True])
@pytest.mark.parametrize("src_only", [False, True])
def test_real_nd_dispatch_shares_rank_plan_with_model_parallel_peers(monkeypatch, metadata, src_only):
    plans = _seeded_plan([3] * 16, 2, 8, BatchPlanSpec(max_token_len=12), epochs=2)
    if metadata:
        data = BatchMeta(
            global_indexes=list(range(16)), partition_ids=["test"] * 16, extra_info={DISPATCH_PLAN_KEY: plans}
        )
    else:
        data = _batch([3] * 16)
        tu.assign_non_tensor_data(data, DISPATCH_PLAN_KEY, plans)
    worker_group = WorkerGroup.__new__(WorkerGroup)
    worker_group._workers = [None] * 4
    worker_group._dispatch_info = {
        "actor": [DispatchInfo(dp_rank=rank, is_mp_src=peer == 0) for rank in range(2) for peer in range(2)]
    }
    # Only object-store transport is mocked; execute the registered ND dispatch itself.
    monkeypatch.setattr("verl.utils.distributed.ray_utils.parallel_put", lambda items, **kwargs: items)
    dispatch = make_nd_compute_dataproto_dispatch_fn("actor", dispatch_mp_src_only=src_only)["dispatch_fn"]
    args, kwargs = dispatch(worker_group, data)
    assert kwargs == {}
    for rank in range(2):
        shard = args[0][rank * 2]
        assert (args[0][rank * 2 + 1] is None) if src_only else (args[0][rank * 2 + 1] is shard)
        local_plan = shard.extra_info[MINI_PLAN_KEY] if metadata else tu.get(shard, MINI_PLAN_KEY)
        assert local_plan["mini_batches"] == plans[rank]["mini_batches"]


def test_inference_plan_uses_shared_splitter_and_restores_outputs():
    lengths = [2, 9, 3, 8, 5, 7, 6, 4]
    spec = BatchPlanSpec(max_token_len=16)
    samples_by_rank = [[0, 1, 2, 3], [4, 5, 6, 7]]
    micros = plan_micro_batches([[lengths[i] for i in samples] for samples in samples_by_rank], spec)
    data = _batch(lengths)
    tu.assign_non_tensor(data, use_dynamic_bsz=True, max_token_len_per_gpu=16)
    tu.assign_non_tensor_data(
        data,
        DISPATCH_PLAN_KEY,
        [
            {"sample_indices": samples, "micro_plan": {"spec": asdict(spec), "indices": indices}}
            for samples, indices in zip(samples_by_rank, micros, strict=True)
        ],
    )
    for shard in BatchData(data).chunk(2):
        with patch.object(dist, "all_reduce", side_effect=AssertionError("unexpected planning collective")):
            batches, indices = prepare_micro_batches(shard)
        outputs = torch.cat([batch["sample_id"] for batch in batches])
        torch.testing.assert_close(restore_dynamic_batch(outputs, indices), shard["sample_id"])
