# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""How mini-batches show up in a trace of the engine workers.

The update loop names each iteration ``mini_batch<i>`` and advances the profiler once per
mini-batch: a mini-batch is the unit a ``torch.profiler.schedule`` sub-samples the update loop by
(see ``TorchProfilerScheduleConfig``). The forward-only stages (log-prob / ref / values) run their
batches without advancing the profiler, so a schedule never sub-samples them.

These tests drive the worker methods with mocked engines, so no GPU or ray is needed.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.batch_plan import MINI_PLAN_KEY
from verl.workers.engine_workers import TrainingWorker


def _engine(**overrides):
    engine = SimpleNamespace(
        train_mode=lambda **kwargs: nullcontext(),
        eval_mode=lambda **kwargs: nullcontext(),
        infer_batch=lambda data, loss_function=None: {},
        is_mp_src_rank_with_outputs=lambda: False,
        get_data_parallel_rank=lambda: 0,
        get_data_parallel_size=lambda: 1,
    )
    for key, value in overrides.items():
        setattr(engine, key, value)
    return engine


def _worker(engine):
    worker = TrainingWorker.__new__(TrainingWorker)
    worker.engine = engine
    worker.engine_config = SimpleNamespace(
        forward_only=False,
        use_dynamic_bsz=False,
        infer_max_token_len_per_gpu=128,
        infer_micro_batch_size_per_gpu=1,
        max_token_len_per_gpu=128,
        micro_batch_size_per_gpu=1,
        use_fused_kernels=False,
    )
    worker.model_config = {}
    worker.loss_fn = lambda: None
    worker.profiler = MagicMock()
    return worker


def _record_names(monkeypatch):
    """Collect the names of the record_function ranges the worker opens."""
    names = []

    def fake_record_function(name):
        names.append(name)
        return nullcontext()

    monkeypatch.setattr(torch.profiler, "record_function", fake_record_function)
    return names


def test_worker_layout_updates_profiler_and_scheduler(monkeypatch):
    mini_batches = [TensorDict({}, batch_size=[]) for _ in range(3)]
    monkeypatch.setattr(tu, "make_iterator", lambda data, **kwargs: iter(mini_batches))
    names = _record_names(monkeypatch)

    worker = _worker(_engine())
    scheduler_updates = []
    worker.train_batch = lambda batch: scheduler_updates.append(tu.get(batch, "update_lr_scheduler")) or {}

    data = TensorDict({}, batch_size=[3])
    tu.assign_non_tensor(data, mini_batch_size=1)

    assert TrainingWorker.train_mini_batch(worker, data) is None
    # Numbered from the start of the step: without the index every iteration looks alike.
    assert names == ["mini_batch0", "mini_batch1", "mini_batch2"]
    # The profiler is advanced once per mini-batch -- the unit a torch.profiler.schedule
    # sub-samples the update loop by.
    assert worker.profiler.step.call_count == len(mini_batches)
    assert scheduler_updates == [False, False, True]


def _run_updates(worker, data, count):
    """Run both worker methods, mocking only the engine calls and profiler."""
    worker.profiler.check_enable.return_value = False
    worker.engine.train_batch = MagicMock()
    worker.engine.lr_scheduler_step = MagicMock()

    assert worker.train_mini_batch(data) is None
    batches = [call.args[0] for call in worker.engine.train_batch.call_args_list]
    assert len(batches) == worker.profiler.step.call_count == count
    assert [tu.get(batch, "update_lr_scheduler") for batch in batches] == [False] * (count - 1) + [True]
    worker.engine.lr_scheduler_step.assert_called_once_with()
    return batches


@pytest.mark.parametrize("layout", ["fixed", "variable", "planned"])
def test_token_counts_describe_each_optimizer_minibatch(layout, monkeypatch):
    dp_group = object()
    worker = _worker(_engine(get_data_parallel_size=lambda: 2, get_data_parallel_group=lambda: dp_group))
    lengths = [2, 3, 4, 5]
    input_ids = tu.nested_tensor_from_tensor_list([torch.arange(n) for n in lengths])
    data = TensorDict({"input_ids": input_ids}, batch_size=[4])
    tu.assign_non_tensor_data(data, "global_token_num", lengths + [12, 13, 14, 15])
    if layout == "variable":
        tu.assign_non_tensor_data(data, "global_mini_batch_sizes", [2, 6])
        tu.assign_non_tensor_data(data, "global_mini_batch_padding_counts", [0, 0])
        expected = [[2, 12], [3, 4, 5, 13, 14, 15]]
    else:
        expected = [[2, 3, 12, 13], [4, 5, 14, 15]]
        if layout == "fixed":
            tu.assign_non_tensor(data, mini_batch_size=4)
        else:
            minis = [
                {
                    "indices": list(range(start, start + 2)),
                    "micro_plan": {"spec": {}, "indices": [[0, 1]]},
                    "global_token_num": tokens,
                }
                for start, tokens in zip((0, 2), expected, strict=True)
            ]
            tu.assign_non_tensor_data(data, MINI_PLAN_KEY, {"mini_batches": minis})

    def gather(output, local_tokens, group):
        assert group is dp_group
        output[:] = [local_tokens, [n + 10 for n in local_tokens]]

    all_gather = MagicMock(side_effect=gather)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather)

    batches = _run_updates(worker, data, count=2)
    assert [tu.get(batch, "global_token_num") for batch in batches] == expected
    assert all_gather.call_count == (0 if layout == "planned" else 2)


@pytest.mark.parametrize("planned", [False, True])
def test_controller_layout_excludes_padding_from_loss_normalization(planned):
    worker = _worker(_engine(get_data_parallel_size=lambda: 2))
    data = TensorDict({"row": torch.arange(5)}, batch_size=[5])
    tu.assign_non_tensor(data, epochs=2)
    tu.assign_non_tensor_data(data, "global_mini_batch_sizes", [4, 6])
    tu.assign_non_tensor_data(data, "global_mini_batch_padding_counts", [1, 1])
    if planned:
        tu.assign_non_tensor_data(
            data,
            MINI_PLAN_KEY,
            {
                "mini_batches": [
                    {
                        "indices": indices,
                        "micro_plan": {"spec": {}, "indices": [list(range(len(indices)))]},
                        "global_batch_size": size,
                        "global_token_num": [1] * total,
                    }
                    for _ in range(2)
                    for indices, size, total in (([0, 1], 3, 4), ([2, 3, 4], 5, 6))
                ]
            },
        )

    batches = _run_updates(worker, data, count=4)
    expected = [[0, 1], [2, 3, 4]]
    assert [batch["row"].tolist() for batch in batches] == expected * 2
    assert [tu.get(batch, "global_batch_size") for batch in batches] == [3, 5] * 2


@pytest.mark.parametrize("legacy_mask", [False, True])
def test_unpadded_shuffle_uses_fixed_global_size_without_count_collectives(monkeypatch, legacy_mask):
    def unexpected(*args, **kwargs):
        pytest.fail("an unpadded shuffle must not communicate row counts")

    monkeypatch.setattr(torch.distributed, "all_reduce", unexpected)
    monkeypatch.setattr(torch.distributed, "all_gather_object", unexpected)
    worker = _worker(_engine(get_data_parallel_size=lambda: 2, get_data_parallel_group=unexpected))
    data = TensorDict({"row": torch.arange(4)}, batch_size=[4])
    tu.assign_non_tensor(data, mini_batch_size=4, epochs=2, dataloader_kwargs={"shuffle": True})
    if legacy_mask:
        tu.assign_non_tensor_data(data, tu.PADDING_MASK_KEY, [False] * 8)
    else:
        tu.assign_non_tensor_data(data, "global_batch_size", 4)

    batches, count = worker._make_mini_batches(data)
    batches = list(batches)
    assert len(batches) == count == 4
    for batch in batches:
        assert len(batch) == 2
        assert tu.get(batch, "global_batch_size") == 4
        assert tu.PADDING_MASK_KEY not in batch


@pytest.mark.parametrize("dp_group", [object(), None])
@pytest.mark.parametrize("dp_rank", [0, 1])
def test_worker_layout_counts_shuffled_non_padding_rows_across_dp(monkeypatch, dp_group, dp_rank):
    # Only rank 0 has padding. Rank 1 must still enter every count reduction.
    other_counts = [2, 2] if dp_rank == 0 else [1, 2]
    reduced = []

    def all_reduce(value, op, group):
        assert group is dp_group and op == torch.distributed.ReduceOp.SUM
        assert value.ndim == 0 and value.dtype == torch.int64 and value.device.type == "cpu"
        value.add_(other_counts[len(reduced) % 2])
        reduced.append(value.item())

    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "gloo")
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda *args: pytest.fail("unexpected object gather"))
    worker = _worker(
        _engine(
            get_data_parallel_size=lambda: 2,
            get_data_parallel_rank=lambda: dp_rank,
            get_data_parallel_group=lambda: dp_group,
        )
    )
    data = TensorDict({"row": torch.arange(4)}, batch_size=[4])
    tu.assign_non_tensor(
        data,
        mini_batch_size=4,
        epochs=2,
        dataloader_kwargs={"shuffle": True},
    )
    tu.assign_non_tensor_data(data, tu.PADDING_MASK_KEY, [False, True, False, False] + [False] * 4)

    batches = _run_updates(worker, data, count=4)
    assert len(reduced) == 4
    assert sum(reduced[:2]) == sum(reduced[2:]) == 7
    for i, batch in enumerate(batches):
        rows = batch["row"].tolist()
        local_count = sum(row != 1 for row in rows) if dp_rank == 0 else len(rows)
        assert tu.get(batch, "global_batch_size") == local_count + other_counts[i % 2]


def test_worker_layout_rejects_non_global_padding_mask():
    worker = _worker(_engine(get_data_parallel_size=lambda: 2))
    data = TensorDict({"row": torch.arange(4)}, batch_size=[4])
    tu.assign_non_tensor(data, mini_batch_size=4)
    tu.assign_non_tensor_data(data, tu.PADDING_MASK_KEY, [False, True, False, False])

    with pytest.raises(ValueError, match="must describe the global batch"):
        TrainingWorker.train_mini_batch(worker, data)


def test_forward_only_stage_is_not_a_profiler_step():
    data = TensorDict({}, batch_size=[])
    tu.assign_non_tensor(data, global_token_num=[4])
    worker = _worker(_engine())

    assert TrainingWorker.infer_batch(worker, data) is None
    worker.profiler.step.assert_not_called()
