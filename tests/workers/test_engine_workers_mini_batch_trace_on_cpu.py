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
    worker.prepare_batch_fn = None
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


@pytest.mark.parametrize("layout", ["fixed", "variable", "legacy_count"])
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
            tu.assign_non_tensor(data, num_mini_batch=2)

    def gather(output, local_tokens, group):
        assert group is dp_group
        output[:] = [local_tokens, [n + 10 for n in local_tokens]]

    all_gather = MagicMock(side_effect=gather)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather)

    batches = _run_updates(worker, data, count=2)
    assert [tu.get(batch, "global_token_num") for batch in batches] == expected
    assert all_gather.call_count == 2


def test_controller_layout_excludes_padding_from_loss_normalization():
    worker = _worker(_engine(get_data_parallel_size=lambda: 2))
    data = TensorDict({"row": torch.arange(5)}, batch_size=[5])
    tu.assign_non_tensor(data, epochs=2)
    tu.assign_non_tensor_data(data, "global_mini_batch_sizes", [4, 6])
    tu.assign_non_tensor_data(data, "global_mini_batch_padding_counts", [1, 1])
    batches = _run_updates(worker, data, count=4)
    expected = [[0, 1], [2, 3, 4]]
    assert [batch["row"].tolist() for batch in batches] == expected * 2
    assert [tu.get(batch, "global_batch_size") for batch in batches] == [3, 5] * 2


def test_train_batch_prepares_loss_arguments_before_engine_split():
    def train_batch(batch, loss_function):
        assert loss_function is worker.loss_fn
        assert tu.get_non_tensor_data(batch, "loss_batch_info", None) == {"count": 3}
        return {}

    group = object()
    engine = _engine(train_batch=MagicMock(side_effect=train_batch), get_data_parallel_group=lambda: group)
    worker = _worker(engine)
    worker.profiler.check_enable.return_value = False
    prepare = MagicMock(return_value={"count": 3})
    data = TensorDict({}, batch_size=[2])
    tu.assign_non_tensor_data(data, "global_token_num", [4, 5])
    TrainingWorker.set_loss_fn(worker, worker.loss_fn, prepare_batch_fn=prepare)
    TrainingWorker.train_batch(worker, data)
    prepare.assert_called_once_with(data, dp_group=group, dp_size=1)
    engine.train_batch.assert_called_once()
    TrainingWorker.set_loss_fn(worker, worker.loss_fn)
    assert worker.prepare_batch_fn is None


def test_forward_only_stage_is_not_a_profiler_step():
    data = TensorDict({}, batch_size=[])
    tu.assign_non_tensor(data, global_token_num=[4])
    worker = _worker(_engine())

    assert TrainingWorker.infer_batch(worker, data) is None
    worker.profiler.step.assert_not_called()


@pytest.mark.parametrize("last_epoch", [False, True])
def test_fully_rejected_minibatch_preserves_adam_state(last_epoch):
    param = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([param], lr=0.1, weight_decay=0.0)
    engine = _engine(is_mp_src_rank_with_outputs=lambda: True, lr_scheduler_step=MagicMock(return_value=0.01))
    worker = _worker(engine)
    snapshots = []

    def train(batch):
        optimizer.zero_grad()
        loss = param * batch["advantage"]
        loss.backward()
        optimizer.step()
        snapshots.append((param.detach().clone(), {k: v.clone() for k, v in optimizer.state[param].items()}))
        return tu.get_tensordict({}, {"metrics": {"loss": loss.item(), "grad_norm": param.grad.item(), "mfu": 0.3}})

    worker.train_batch = train
    # An ordinary zero-advantage update still steps Adam. A rejected one must not.
    data = TensorDict({"advantage": torch.tensor([1.0, 0.0, 0.0])}, batch_size=[3])
    tu.assign_non_tensor_data(data, "global_mini_batch_sizes", [1, 1, 1])
    tu.assign_non_tensor_data(data, "global_mini_batch_padding_counts", [0, 0, 0])
    tu.assign_non_tensor_data(data, "rejected_mini_batches", [False, False, True])
    tu.assign_non_tensor(data, is_last_epoch_dispatch=last_epoch)
    metrics = tu.get(worker.train_mini_batch(data), "metrics")

    expected_param, expected_state = snapshots[1]
    torch.testing.assert_close(param, expected_param, rtol=0, atol=0)
    for key, value in expected_state.items():
        torch.testing.assert_close(optimizer.state[param][key], value, rtol=0, atol=0)
    assert expected_state["step"].item() == 2
    assert worker.profiler.step.call_count == 3
    assert engine.lr_scheduler_step.call_count == int(last_epoch)
    assert metrics.get("lr", []) == ([0.01] if last_epoch else [])
    assert metrics["loss"] == [1.0, 0.0, 0.0]
    assert metrics["grad_norm"] == [1.0, 0.0, 0.0]
    assert metrics["mfu"] == [0.3, 0.3, 0.0]
