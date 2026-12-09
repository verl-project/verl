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

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from tensordict import TensorDict

from verl.utils.profiler import DistProfiler
from verl.utils.profiler.config import NPUProfilerScheduleConfig, NPUToolConfig, ProfilerConfig
from verl.utils.profiler.profile import emits_micro_batch_events, step_micro_batch
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
from verl.workers.engine_workers_tinker import TinkerTrainingWorker


def _tinker_worker(engine, profiler):
    return SimpleNamespace(
        loss_fn=lambda: None,
        engine=engine,
        engine_config=SimpleNamespace(
            forward_only=False,
            use_dynamic_bsz=False,
            max_token_len_per_gpu=128,
            micro_batch_size_per_gpu=1,
            use_fused_kernels=False,
        ),
        model_config={},
        profiler=profiler,
    )


def test_tinker_forward_backward_requests_model_output():
    captured = {}

    def forward_backward_batch(data, **kwargs):
        captured["return_model_output"] = tu.get_non_tensor_data(data, key="return_model_output", default=None)
        return {}

    engine = SimpleNamespace(
        train_mode=lambda **kwargs: nullcontext(),
        forward_backward_batch=forward_backward_batch,
        is_mp_src_rank_with_outputs=lambda: False,
    )
    worker = _tinker_worker(engine, DistProfiler(rank=0))
    result = TinkerTrainingWorker.forward_backward(worker, TensorDict({}, batch_size=[]))

    assert result is None
    assert captured["return_model_output"] is True


@pytest.fixture
def npu_native_profiler(monkeypatch):
    pytest.importorskip("torch_npu")
    from verl.utils.profiler.mstx_profile import NPUProfiler

    native = MagicMock(spec=["step"])
    monkeypatch.setattr(NPUProfiler, "_active_prof", native)
    return native


@pytest.mark.parametrize(
    "rank,enable,unit,active,expected",
    [
        (0, True, "micro_batch", 2, 6),
        (1, True, "micro_batch", 2, 0),
        (0, False, "micro_batch", 2, 0),
        (0, True, "micro_batch", 0, 0),
        (0, True, "mini_batch", 2, 0),
    ],
)
def test_tinker_micro_schedule_preserves_split_optimizer_control(
    npu_native_profiler, rank, enable, unit, active, expected
):
    modes = []

    @contextmanager
    def train_mode(**kwargs):
        modes.append(kwargs)
        yield

    forward_backward = MagicMock(spec=["__call__"])

    @emits_micro_batch_events
    def forward_backward_batch(data, **kwargs):
        forward_backward(data, **kwargs)
        for _ in range(3):
            step_micro_batch()
        return {}

    engine = SimpleNamespace(
        engine_config=SimpleNamespace(strategy="fsdp"),
        train_mode=train_mode,
        forward_backward_batch=forward_backward_batch,
        is_mp_src_rank_with_outputs=lambda: False,
        optimizer=SimpleNamespace(param_groups=[]),
        optimizer_zero_grad=MagicMock(spec=["__call__"]),
        optimizer_step=MagicMock(spec=["__call__"], return_value=None),
    )
    profiler = DistProfiler(
        rank=rank,
        config=ProfilerConfig(enable=enable, tool="npu", ranks=[0]),
        tool_config=NPUToolConfig(schedule=NPUProfilerScheduleConfig(step_unit=unit, warmup=1, active=active)),
    )
    worker = _tinker_worker(engine, profiler)
    data = TensorDict({}, batch_size=[])
    for _ in range(2):
        assert TinkerTrainingWorker.forward_backward(worker, data) is None
    assert forward_backward.call_count == 2
    forward_backward.assert_called_with(data, loss_function=worker.loss_fn, forward_only=False)
    assert npu_native_profiler.step.call_count == expected
    assert modes == [{"disable_auto_offload": False, "zero_grad_on_exit": False}] * 2
    engine.optimizer_zero_grad.assert_not_called()
    engine.optimizer_step.assert_not_called()

    step_micro_batch()
    TinkerTrainingWorker.optimizer_zero_grad(worker)
    assert TinkerTrainingWorker.optimizer_step(worker) == {}
    engine.optimizer_zero_grad.assert_called_once_with()
    engine.optimizer_step.assert_called_once_with()
    assert modes[-2:] == [{"zero_grad_on_exit": False}, {"zero_grad_on_exit": True}]
    assert npu_native_profiler.step.call_count == expected


@pytest.mark.parametrize("strategy,exception,expected", [("fsdp", ValueError, 1), ("megatron", NotImplementedError, 0)])
def test_tinker_micro_schedule_clears_context_on_training_failure(npu_native_profiler, strategy, exception, expected):
    def forward_backward_batch(data, **kwargs):
        step_micro_batch()
        raise ValueError("backward failed")

    if strategy == "fsdp":
        forward_backward_batch = emits_micro_batch_events(forward_backward_batch)

    engine = SimpleNamespace(
        engine_config=SimpleNamespace(strategy=strategy),
        train_mode=lambda **kwargs: nullcontext(),
        forward_backward_batch=forward_backward_batch,
    )
    profiler = DistProfiler(
        rank=0,
        config=ProfilerConfig(enable=True, tool="npu"),
        tool_config=NPUToolConfig(schedule=NPUProfilerScheduleConfig(step_unit="micro_batch", active=2)),
    )
    worker = _tinker_worker(engine, profiler)
    message = "backward failed" if strategy == "fsdp" else "strategy='megatron'"
    with pytest.raises(exception, match=message):
        TinkerTrainingWorker.forward_backward(worker, TensorDict({}, batch_size=[]))
    step_micro_batch()
    assert npu_native_profiler.step.call_count == expected


@pytest.mark.parametrize(("return_model_output", "expected"), [(False, False), (True, True)])
def test_fsdp_forward_backward_honors_return_model_output(monkeypatch, return_model_output, expected):
    data = TensorDict({"loss_mask": torch.ones(1)}, batch_size=[1])
    if return_model_output:
        tu.assign_non_tensor(data, return_model_output=True)

    loss = torch.tensor(1.0, requires_grad=True)
    model_output = {"log_probs": torch.tensor([-1.25])}
    engine = SimpleNamespace(
        ulysses_sequence_parallel_size=1,
        scaler=None,
        get_data_parallel_group=lambda: None,
        get_data_parallel_size=lambda: 1,
        _gradient_sync_context=lambda **kwargs: nullcontext(),
        forward_step=lambda micro_batch, loss_function, forward_only: (
            loss,
            {"model_output": model_output.copy(), "loss": 1.0, "metrics": {}},
        ),
    )

    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr("verl.workers.engine.fsdp.transformer_impl.get_device_id", lambda: "cpu")
    monkeypatch.setattr(
        "verl.workers.engine.fsdp.transformer_impl.prepare_micro_batches",
        lambda data, **kwargs: ([data], None),
    )
    monkeypatch.setattr(
        "verl.workers.engine.fsdp.transformer_impl.postprocess_batch_func",
        lambda output_lst, **kwargs: output_lst[0],
    )

    result = FSDPEngine.forward_backward_batch(engine, data, loss_function=lambda: None, forward_only=False)

    assert ("model_output" in result) is expected
    if expected:
        assert torch.equal(result["model_output"]["log_probs"], model_output["log_probs"])
