# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

import asyncio
import contextlib
import os
import sys
import types
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from verl.utils.logger.rollout_trace import RolloutTraceConfig, rollout_trace_attr, rollout_trace_op


@pytest.fixture(autouse=True)
def reset_rollout_trace_config_singleton():
    """Reset the RolloutTraceConfig singleton around each test.

    Resetting afterwards matters as much as before: the whole CPU suite runs in one
    pytest process, so a leftover ``backend="weave"`` would make every later
    ``@rollout_trace_op`` call in any test file import the real (uninstalled) weave.
    """
    RolloutTraceConfig.reset()
    yield
    RolloutTraceConfig.reset()


@pytest.fixture
def mock_weave_client():
    """Mocks the weave module and its client, yielding the mock client."""
    mock_weave = MagicMock()
    mock_client = MagicMock()
    mock_call = MagicMock()
    mock_client.create_call.return_value = mock_call
    mock_weave.init.return_value = mock_client

    # Also mock the call_context if it's used internally by the decorator
    mock_weave.trace.context.call_context.return_value = MagicMock()

    with patch.dict(sys.modules, {"weave": mock_weave, "weave.trace.context": mock_weave.trace.context}):
        yield mock_client


@pytest.fixture
def mock_trackio_client():
    """Mocks the trackio module, yielding the mock module."""
    mock_trackio = MagicMock()
    mock_trackio.context_vars = types.SimpleNamespace(current_run=MagicMock())
    mock_trackio.context_vars.current_run.get.return_value = None
    mock_trackio.Trace.side_effect = lambda messages, metadata=None: {
        "_type": "trackio.trace",
        "messages": messages,
        "metadata": metadata or {},
    }

    with patch.dict(sys.modules, {"trackio": mock_trackio}):
        yield mock_trackio


@pytest.fixture
def mock_mlflow_client():
    """Mocks the mlflow module, yielding the mock module and active span."""
    mock_mlflow = MagicMock()
    mock_span = MagicMock()
    mock_span.outputs = None
    mock_mlflow.start_span.return_value.__enter__.return_value = mock_span

    with patch.dict(sys.modules, {"mlflow": mock_mlflow}):
        yield mock_mlflow, mock_span


class TracedClass:
    @rollout_trace_op
    # @weave.op
    # @mlflow.trace
    async def my_method(self, a, b="default"):
        return f"result: {a}, {b}"

    @rollout_trace_op
    # @weave.op
    # @mlflow.trace
    async def middle_method(self, a, b="default"):
        await self.my_method("test_a1", b="test_b1")
        return f"result: {a}, {b}"

    @rollout_trace_op
    # @mlflow.trace
    async def my_method_with_exception(self):
        raise ValueError("Test Exception")

    async def upper_method(self):
        await self.my_method("test_a0", b="test_b0")
        await self.middle_method("test_a2", b="test_b2")
        return True


class UntracedClass:
    @rollout_trace_op
    async def my_method(self, x):
        return x * 2


class ChatTraceClass:
    @rollout_trace_op
    async def run(self, messages, sampling_params):
        return {
            "prompt_ids": [1, 2, 3],
            "response_ids": [4],
            "response_text": "4",
            "reward": 1.0,
        }


class GeneratedTokenOutput(BaseModel):
    token_ids: list[int]


class FakeTokenizer:
    def decode(self, token_ids):
        return "decoded:" + ",".join(str(token_id) for token_id in token_ids)


class LLMGenerateTraceClass:
    def __init__(self):
        self.tokenizer = FakeTokenizer()

    @rollout_trace_op
    async def generate(self, *, prompt_ids):
        return GeneratedTokenOutput(token_ids=[3, 4])


class CancellableTraceClass:
    def __init__(self, tokenizer=None):
        self.started = asyncio.Event()
        self.tokenizer = tokenizer

    @rollout_trace_op
    async def wait_forever(self, prompt_ids=None):
        self.started.set()
        await asyncio.Future()

    @rollout_trace_op
    async def fast_generate(self, *, prompt_ids):
        return GeneratedTokenOutput(token_ids=[3, 4])


class SyncTracedClass:
    @rollout_trace_op
    def compute(self, x):
        return x + 1

    @rollout_trace_op
    def fail(self, x):
        raise ValueError(f"sync fail: {x}")


async def test_rollout_trace_on_untraced_class():
    """Tests that the decorator works correctly when no backend is configured."""
    instance = UntracedClass()
    assert await instance.my_method(10) == 20


async def test_rollout_trace_with_tracer(mock_weave_client):
    """Tests that the decorator calls the tracer's methods correctly."""
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="weave")
    instance = TracedClass()
    assert RolloutTraceConfig.get_client() is mock_weave_client

    result = await instance.my_method("test_a", b="test_b")

    assert result == "result: test_a, test_b"
    mock_weave_client.create_call.assert_called_once()
    call_kwargs = mock_weave_client.create_call.call_args.kwargs
    assert call_kwargs["op"] == "TracedClass.my_method"
    expected_inputs = {"a": "test_a", "b": "test_b"}
    assert call_kwargs["inputs"] == expected_inputs

    mock_call = mock_weave_client.create_call.return_value
    mock_weave_client.finish_call.assert_called_once_with(mock_call, output=result)


async def test_token2text_decodes_llm_generate_input_and_output(mock_mlflow_client):
    """Per-turn LLM traces decode prompt input ids and generated output ids."""
    _, mock_span = mock_mlflow_client
    RolloutTraceConfig.init(
        project_name="my-project",
        experiment_name="my-experiment",
        backend="mlflow",
        token2text=True,
    )

    instance = LLMGenerateTraceClass()
    result = await instance.generate(prompt_ids=[1, 2])

    assert result == GeneratedTokenOutput(token_ids=[3, 4])
    mock_span.set_inputs.assert_called_once_with({"prompt_ids": [1, 2]})
    mock_span.set_outputs.assert_called_once_with(
        {
            "token_ids": [3, 4],
            "prompt_text": "decoded:1,2",
            "response_text": "decoded:3,4",
        }
    )


async def test_rollout_trace_with_exception(mock_weave_client):
    """Tests that `finish` is called with the exception when one is raised."""
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="weave")
    instance = TracedClass()

    with pytest.raises(ValueError, match="Test Exception"):
        await instance.my_method_with_exception()

    mock_weave_client.create_call.assert_called_once()
    mock_call = mock_weave_client.create_call.return_value
    mock_weave_client.finish_call.assert_called_once()

    # Check that finish_call was called with the exception
    args, kwargs = mock_weave_client.finish_call.call_args
    assert args[0] == mock_call
    assert "exception" in kwargs
    assert isinstance(kwargs["exception"], ValueError)


async def test_rollout_trace_with_dummy_backend(mock_weave_client):
    """Tests that the tracer is not called when the backend is 'dummy'."""
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="dummy")
    instance = TracedClass()

    await instance.my_method("test_a")

    mock_weave_client.create_call.assert_not_called()


async def test_rollout_trace_with_trackio_backend(mock_trackio_client):
    """Tests that the trackio backend logs a Trackio Trace."""
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="trackio")
    instance = TracedClass()

    with rollout_trace_attr(step=1, sample_index=2, rollout_n=3):
        result = await instance.my_method("test_a", b="test_b")

    assert result == "result: test_a, test_b"
    mock_trackio_client.init.assert_called_once_with(
        project="my-project", name="my-experiment", config={"framework": "verl"}
    )
    mock_trackio_client.Trace.assert_called_once()
    trace_kwargs = mock_trackio_client.Trace.call_args.kwargs
    assert trace_kwargs["messages"][0]["content"] == "verl rollout trace operation: TracedClass.my_method"
    assert trace_kwargs["metadata"]["step"] == 1
    assert trace_kwargs["metadata"]["sample_index"] == 2
    mock_trackio_client.log.assert_called_once()
    log_kwargs = mock_trackio_client.log.call_args.kwargs
    assert log_kwargs["step"] == 1


async def test_trackio_backend_uses_chat_messages_when_available(mock_trackio_client):
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="trackio")
    instance = ChatTraceClass()
    input_messages = [
        {"role": "system", "content": "You are a concise math assistant."},
        {"role": "user", "content": "What is 2 + 2?"},
    ]

    with rollout_trace_attr(step=1, sample_index=2, rollout_n=3):
        await instance.run(
            messages=input_messages,
            sampling_params={"temperature": 0.0, "max_tokens": 16},
        )

    trace_kwargs = mock_trackio_client.Trace.call_args.kwargs
    assert trace_kwargs["messages"] == [
        *input_messages,
        {"role": "assistant", "content": "4"},
    ]
    assert trace_kwargs["metadata"]["inputs"] == {"sampling_params": {"temperature": 0.0, "max_tokens": 16}}
    assert trace_kwargs["metadata"]["output"]["prompt_ids"] == [1, 2, 3]
    assert trace_kwargs["metadata"]["output"]["response_text"] == "4"


async def test_trace_disabled_with_trace_false(mock_weave_client):
    """Tests that tracing is disabled when trace=False."""
    RolloutTraceConfig.init(
        project_name="my-project",
        experiment_name="my-experiment",
        backend="weave",
    )
    instance = TracedClass()

    assert RolloutTraceConfig.get_backend() == "weave"

    with rollout_trace_attr(step=1, sample_index=0, rollout_n=0, trace=False):
        result = await instance.my_method("test_a", b="test_b")
        assert result == "result: test_a, test_b"

    # No tracing should have occurred
    mock_weave_client.create_call.assert_not_called()

    # Verify that tracing works again with trace=True (default)
    with rollout_trace_attr(step=1, sample_index=0, rollout_n=0):
        result = await instance.my_method("test_a", b="test_b")
        assert result == "result: test_a, test_b"

    assert mock_weave_client.create_call.call_count == 1


async def test_trace_false_disables_nested_trace_ops(mock_weave_client):
    """Tests that trace=False disables all nested @rollout_trace_op calls."""
    RolloutTraceConfig.init(
        project_name="my-project",
        experiment_name="my-experiment",
        backend="weave",
    )
    instance = TracedClass()

    with rollout_trace_attr(step=1, sample_index=0, rollout_n=0, trace=False):
        # Call upper_method which internally calls my_method and middle_method
        # All of these are decorated with @rollout_trace_op
        result = await instance.upper_method()
        assert result is True

    # No tracing should have occurred for any of the nested calls
    mock_weave_client.create_call.assert_not_called()

    with rollout_trace_attr(step=1, sample_index=0, rollout_n=0):
        result = await instance.my_method("test_a", b="test_b")
        assert result == "result: test_a, test_b"

    assert mock_weave_client.create_call.call_count == 1


async def test_trace_enabled_restored_after_exception(mock_weave_client):
    """Tests that trace state is restored even if an exception occurs when trace=False."""
    RolloutTraceConfig.init(
        project_name="my-project",
        experiment_name="my-experiment",
        backend="weave",
    )
    instance = TracedClass()

    assert RolloutTraceConfig.get_backend() == "weave"

    # Use trace=False and raise an exception
    try:
        with rollout_trace_attr(step=1, sample_index=0, rollout_n=0, trace=False):
            raise RuntimeError("Test exception with trace disabled")
    except RuntimeError:
        pass

    with rollout_trace_attr(step=1, sample_index=0, rollout_n=0):
        result = await instance.my_method("test_a", b="test_b")
        assert result == "result: test_a, test_b"

    assert mock_weave_client.create_call.call_count == 1


@pytest.mark.parametrize("backend", ["weave", "mlflow", "trackio"])
def test_rollout_trace_config_init_atomic_rollback_and_retry(backend):
    """Failed backend init leaves singleton uninitialized so retries succeed cleanly."""
    if backend == "weave":
        mock_module = MagicMock()
        mock_client = MagicMock()
        mock_module.init.side_effect = [RuntimeError("weave network failure"), mock_client]
        modules = {"weave": mock_module, "weave.trace.context": mock_module.trace.context}
        expected_client = mock_client
    elif backend == "mlflow":
        mock_module = MagicMock()
        mock_module.set_experiment.side_effect = [RuntimeError("mlflow uri failure"), MagicMock()]
        modules = {"mlflow": mock_module}
        expected_client = mock_module
    else:
        mock_module = MagicMock()
        mock_module.context_vars = types.SimpleNamespace(current_run=MagicMock())
        mock_module.context_vars.current_run.get.return_value = None
        mock_module.init.side_effect = [RuntimeError("trackio init failure"), None]
        modules = {"trackio": mock_module}
        expected_client = mock_module

    with patch.dict(sys.modules, modules):
        with pytest.raises(RuntimeError, match="failure"):
            RolloutTraceConfig.init(
                project_name="proj-a",
                experiment_name="exp-a",
                backend=backend,
                token2text=True,
                max_samples_per_step_per_worker=4,
            )

        cfg = RolloutTraceConfig.get_instance()
        assert RolloutTraceConfig.get_backend() is None
        assert RolloutTraceConfig.get_client() is None
        assert cfg._initialized is False
        assert RolloutTraceConfig.enable_token2text() is False
        assert cfg.project_name is None
        assert cfg.experiment_name is None
        assert cfg.max_samples_per_step_per_worker is None

        # Retry succeeds and publishes all fields atomically.
        RolloutTraceConfig.init(
            project_name="proj-a",
            experiment_name="exp-a",
            backend=backend,
            token2text=True,
            max_samples_per_step_per_worker=4,
        )
        assert RolloutTraceConfig.get_backend() == backend
        assert RolloutTraceConfig.get_client() is expected_client
        assert cfg._initialized is True
        assert RolloutTraceConfig.enable_token2text() is True
        assert cfg.project_name == "proj-a"
        assert cfg.experiment_name == "exp-a"
        assert cfg.max_samples_per_step_per_worker == 4


async def test_rollout_trace_op_weave_cancelled_error_finishes_call_once(mock_weave_client):
    """CancelledError inside wrapped coroutine finalizes the weave call exactly once."""
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="weave")
    instance = CancellableTraceClass()

    task = asyncio.create_task(instance.wait_forever(prompt_ids=[1, 2]))
    try:
        await asyncio.wait_for(instance.started.wait(), timeout=2.0)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
        with contextlib.suppress(BaseException):
            await task

    mock_weave_client.create_call.assert_called_once()
    mock_call = mock_weave_client.create_call.return_value
    mock_weave_client.finish_call.assert_called_once()
    args, kwargs = mock_weave_client.finish_call.call_args
    assert args == (mock_call,)
    assert isinstance(kwargs["exception"], asyncio.CancelledError)


async def test_rollout_trace_op_trackio_cancelled_error_logs_once(mock_trackio_client):
    """CancelledError inside wrapped coroutine logs the error trace to trackio exactly once."""
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="trackio")
    instance = CancellableTraceClass()

    with rollout_trace_attr(step=3, sample_index=1, rollout_n=0):
        task = asyncio.create_task(instance.wait_forever(prompt_ids=[1, 2]))
        try:
            await asyncio.wait_for(instance.started.wait(), timeout=2.0)
            task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            if not task.done():
                task.cancel()
            with contextlib.suppress(BaseException):
                await task

    mock_trackio_client.Trace.assert_called_once()
    trace_kwargs = mock_trackio_client.Trace.call_args.kwargs
    assert trace_kwargs["metadata"]["status"] == "error"
    assert trace_kwargs["metadata"]["exception_type"] == "CancelledError"
    mock_trackio_client.log.assert_called_once()


async def test_rollout_trace_op_mlflow_cancelled_error_exits_and_marks_error(mock_mlflow_client):
    """CancelledError inside wrapped coroutine marks MLflow span error and exits context once."""
    mock_mlflow, mock_span = mock_mlflow_client
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="mlflow")
    instance = CancellableTraceClass()

    task = asyncio.create_task(instance.wait_forever(prompt_ids=[1, 2]))
    try:
        await asyncio.wait_for(instance.started.wait(), timeout=2.0)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
        with contextlib.suppress(BaseException):
            await task

    mock_span.set_outputs.assert_not_called()
    mock_span.record_exception.assert_called_once()
    assert isinstance(mock_span.record_exception.call_args.args[0], asyncio.CancelledError)
    mock_span.set_status.assert_called_once_with("ERROR")
    exit_mock = mock_mlflow.start_span.return_value.__exit__
    exit_mock.assert_called_once()
    assert exit_mock.call_args.args[0] is asyncio.CancelledError


@pytest.mark.parametrize("backend", ["weave", "trackio", "mlflow"])
async def test_rollout_trace_op_token2text_cancelled_error_finalizes_once(
    backend, mock_weave_client, mock_trackio_client, mock_mlflow_client, monkeypatch
):
    """CancelledError during _add_token2text finalizes the trace exactly once across backends."""
    import verl.utils.logger.rollout_trace as rollout_trace_mod

    started = asyncio.Event()

    async def slow_add_token2text(_instance, _inputs, _output):
        started.set()
        await asyncio.Future()

    monkeypatch.setattr(rollout_trace_mod, "_add_token2text", slow_add_token2text)

    RolloutTraceConfig.init(
        project_name="my-project",
        experiment_name="my-experiment",
        backend=backend,
        token2text=True,
    )
    instance = CancellableTraceClass(tokenizer=FakeTokenizer())

    task = asyncio.create_task(instance.fast_generate(prompt_ids=[1, 2]))
    try:
        await asyncio.wait_for(started.wait(), timeout=2.0)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
        with contextlib.suppress(BaseException):
            await task

    if backend == "weave":
        mock_weave_client.create_call.assert_called_once()
        mock_weave_client.finish_call.assert_called_once()
        assert isinstance(mock_weave_client.finish_call.call_args.kwargs["exception"], asyncio.CancelledError)
    elif backend == "trackio":
        mock_trackio_client.Trace.assert_called_once()
        assert mock_trackio_client.Trace.call_args.kwargs["metadata"]["exception_type"] == "CancelledError"
        mock_trackio_client.log.assert_called_once()
    else:
        mock_mlflow, mock_span = mock_mlflow_client
        mock_span.set_outputs.assert_not_called()
        mock_span.record_exception.assert_called_once()
        assert isinstance(mock_span.record_exception.call_args.args[0], asyncio.CancelledError)
        mock_span.set_status.assert_called_once_with("ERROR")
        exit_mock = mock_mlflow.start_span.return_value.__exit__
        exit_mock.assert_called_once()
        assert exit_mock.call_args.args[0] is asyncio.CancelledError


async def test_rollout_trace_op_weave_finish_call_error_not_called_twice(mock_weave_client):
    """If weave finish_call fails on the output path, it must not be invoked a second time."""
    mock_weave_client.finish_call.side_effect = RuntimeError("finish_call boom")
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="weave")

    async_instance = TracedClass()
    with pytest.raises(RuntimeError, match="finish_call boom"):
        await async_instance.my_method("a", b="b")
    assert mock_weave_client.finish_call.call_count == 1
    assert "output" in mock_weave_client.finish_call.call_args.kwargs

    mock_weave_client.finish_call.reset_mock()
    sync_instance = SyncTracedClass()
    with pytest.raises(RuntimeError, match="finish_call boom"):
        sync_instance.compute(10)
    assert mock_weave_client.finish_call.call_count == 1
    assert mock_weave_client.finish_call.call_args.kwargs == {"output": 11}


async def test_rollout_trace_op_trackio_log_error_not_called_twice(mock_trackio_client):
    """If trackio.log fails on the output path, it must not log a second error trace."""
    mock_trackio_client.log.side_effect = RuntimeError("trackio log boom")
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="trackio")

    async_instance = TracedClass()
    with pytest.raises(RuntimeError, match="trackio log boom"):
        await async_instance.my_method("a", b="b")
    assert mock_trackio_client.log.call_count == 1

    mock_trackio_client.log.reset_mock()
    sync_instance = SyncTracedClass()
    with pytest.raises(RuntimeError, match="trackio log boom"):
        sync_instance.compute(10)
    assert mock_trackio_client.log.call_count == 1


@pytest.mark.parametrize("backend", ["weave", "trackio", "mlflow"])
@pytest.mark.parametrize("finalizer_exc", [RuntimeError("finalize boom"), asyncio.CancelledError("finalize cancel")])
async def test_rollout_trace_op_error_finalization_failure_preserves_original_exception(
    backend, finalizer_exc, mock_weave_client, mock_trackio_client, mock_mlflow_client
):
    """Backend failure (Exception or BaseException) during error finalization must never mask the original error."""
    if backend == "weave":
        mock_weave_client.finish_call.side_effect = finalizer_exc
    elif backend == "trackio":
        mock_trackio_client.log.side_effect = finalizer_exc
    else:
        mock_mlflow, mock_span = mock_mlflow_client
        mock_span.record_exception.side_effect = finalizer_exc
        mock_span.set_status.side_effect = finalizer_exc
        mock_mlflow.start_span.return_value.__exit__.side_effect = finalizer_exc

    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend=backend)

    # 1. Async business exception must survive finalizer failure.
    async_instance = TracedClass()
    with pytest.raises(ValueError, match="Test Exception"):
        await async_instance.my_method_with_exception()

    # 2. Async CancelledError must survive finalizer failure.
    cancel_instance = CancellableTraceClass()
    task = asyncio.create_task(cancel_instance.wait_forever(prompt_ids=[1, 2]))
    try:
        await asyncio.wait_for(cancel_instance.started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
        with contextlib.suppress(BaseException):
            await task

    # 3. Sync business exception must survive finalizer failure across all backends (including mlflow).
    sync_instance = SyncTracedClass()
    with pytest.raises(ValueError, match="sync fail: 7"):
        sync_instance.fail(7)

    if backend == "mlflow":
        mock_mlflow, _ = mock_mlflow_client
        assert mock_mlflow.start_span.return_value.__exit__.call_count == 3


def test_rollout_trace_op_sync_mlflow_success(mock_mlflow_client):
    """Sync mlflow rollout_trace_op uses manual start_span and records inputs/outputs cleanly."""
    mock_mlflow, mock_span = mock_mlflow_client
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="mlflow")

    sync_instance = SyncTracedClass()
    assert sync_instance.compute(10) == 11

    mock_mlflow.start_span.assert_called_once_with(name="SyncTracedClass.compute")
    mock_span.set_inputs.assert_called_once_with({"x": 10})
    mock_span.set_outputs.assert_called_once_with(11)
    mock_mlflow.start_span.return_value.__exit__.assert_called_once_with(None, None, None)


def test_rollout_trace_op_sync_mlflow_preserves_explicit_span_outputs(mock_mlflow_client):
    """Sync mlflow rollout_trace_op keeps explicit span.outputs instead of overwriting with return value."""
    mock_mlflow, mock_span = mock_mlflow_client
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="mlflow")

    class ExplicitOutputClass:
        @rollout_trace_op
        def summarize(self, payload):
            mock_span.outputs = {"summary": "compact"}
            return {"full_payload": payload}

    result = ExplicitOutputClass().summarize([1, 2, 3])
    assert result == {"full_payload": [1, 2, 3]}
    mock_span.set_outputs.assert_not_called()
    assert mock_span.outputs == {"summary": "compact"}
    mock_mlflow.start_span.return_value.__exit__.assert_called_once_with(None, None, None)


def test_rollout_trace_op_sync_mlflow_generator_lifecycle(mock_mlflow_client):
    """Sync mlflow rollout_trace_op keeps the span open across generator iteration, errors, and early close."""
    mock_mlflow, mock_span = mock_mlflow_client
    exit_mock = mock_mlflow.start_span.return_value.__exit__
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="mlflow")
    closed_flag = False

    class SyncGenClass:
        @rollout_trace_op
        def stream_ok(self, n):
            yield from range(n)

        @rollout_trace_op
        def stream_fail(self):
            yield "first"
            raise ValueError("stream boom")

        @rollout_trace_op
        def stream_closable(self):
            nonlocal closed_flag
            try:
                yield "one"
                yield "two"
            finally:
                closed_flag = True

    inst = SyncGenClass()

    # 1. Normal exhaustion keeps span open until StopIteration and records all yielded items.
    gen_ok = inst.stream_ok(2)
    assert next(gen_ok) == 0
    assert exit_mock.call_count == 0
    assert next(gen_ok) == 1
    assert exit_mock.call_count == 0
    with pytest.raises(StopIteration):
        next(gen_ok)
    mock_span.set_outputs.assert_called_once_with([0, 1])
    exit_mock.assert_called_once_with(None, None, None)

    # 2. Iteration error closes span with the error without masking it even if __exit__ raises.
    mock_span.reset_mock()
    mock_span.outputs = None
    exit_mock.reset_mock()
    exit_mock.side_effect = RuntimeError("exit boom")
    gen_fail = inst.stream_fail()
    assert next(gen_fail) == "first"
    assert exit_mock.call_count == 0
    with pytest.raises(ValueError, match="stream boom"):
        next(gen_fail)
    mock_span.set_outputs.assert_not_called()
    exit_mock.assert_called_once()
    assert exit_mock.call_args.args[0] is ValueError

    # 3. Early gen.close() closes inner generator, records partial outputs, and exits span once cleanly.
    mock_span.reset_mock()
    mock_span.outputs = None
    exit_mock.reset_mock()
    exit_mock.side_effect = None
    gen_close = inst.stream_closable()
    assert next(gen_close) == "one"
    assert exit_mock.call_count == 0
    gen_close.close()
    assert closed_flag is True
    mock_span.set_outputs.assert_called_once_with(["one"])
    exit_mock.assert_called_once_with(None, None, None)


@pytest.mark.parametrize("exit_exc", [RuntimeError("attr exit boom"), asyncio.CancelledError("attr exit cancel")])
async def test_rollout_trace_attr_mlflow_exit_failure_preserves_cancelled_error(exit_exc, mock_mlflow_client):
    """rollout_trace_attr preserves CancelledError even when MLflow span.__exit__ raises Exception/BaseException."""
    mock_mlflow, mock_span = mock_mlflow_client
    mock_span.trace_id = "trace-1"
    mock_mlflow.start_span.return_value.__exit__.side_effect = exit_exc
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="mlflow")

    started = asyncio.Event()

    async def run():
        with rollout_trace_attr(step=1, sample_index=0, rollout_n=0, name="attr_span"):
            started.set()
            await asyncio.Future()

    task = asyncio.create_task(run())
    try:
        await asyncio.wait_for(started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
        with contextlib.suppress(BaseException):
            await task

    mock_mlflow.start_span.return_value.__exit__.assert_called_once()
    assert mock_mlflow.start_span.return_value.__exit__.call_args.args[0] is asyncio.CancelledError


def test_rollout_trace_attr_mlflow_tag_failure_still_exits_span(mock_mlflow_client):
    """If mlflow.set_trace_tag fails inside rollout_trace_attr, the span is still closed once."""
    mock_mlflow, mock_span = mock_mlflow_client
    mock_span.trace_id = "trace-1"
    mock_mlflow.set_trace_tag.side_effect = RuntimeError("tag failed")
    mock_mlflow.start_span.return_value.__exit__.side_effect = asyncio.CancelledError("exit failed")
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="mlflow")

    with pytest.raises(RuntimeError, match="tag failed"):
        with rollout_trace_attr(step=1, sample_index=0, rollout_n=0, name="attr_span"):
            pass

    mock_mlflow.start_span.return_value.__exit__.assert_called_once()
    assert mock_mlflow.start_span.return_value.__exit__.call_args.args[0] is RuntimeError


@pytest.mark.parametrize("exit_exc", [RuntimeError("weave attr exit"), asyncio.CancelledError("weave attr cancel")])
def test_rollout_trace_attr_weave_exit_failure_preserves_body_exception(exit_exc, mock_weave_client):
    """If weave.attributes.__exit__ fails while handling a body error, the original error is preserved."""
    mock_weave = sys.modules["weave"]
    mock_weave.attributes.return_value.__exit__.side_effect = exit_exc
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="weave")

    with pytest.raises(ValueError, match="body boom"):
        with rollout_trace_attr(step=1, sample_index=0, rollout_n=0):
            raise ValueError("body boom")

    mock_weave.attributes.return_value.__exit__.assert_called_once()
    assert mock_weave.attributes.return_value.__exit__.call_args.args[0] is ValueError


@pytest.mark.skipif(
    os.environ.get("RUN_WEAVE_INTEGRATION_TESTS", "false").lower() != "true",
    reason="Skipping weave integration test. Set RUN_WEAVE_INTEGRATION_TESTS=true to run.",
)
async def test_rollout_trace_with_real_weave_backend():
    """Integration test with a real weave backend."""

    # This assumes that the weave environment (e.g., project) is configured
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="weave")

    instance = TracedClass()

    with rollout_trace_attr(step=1, sample_index=2, rollout_n=3):
        await instance.upper_method()

    with pytest.raises(ValueError, match="Test Exception"):
        await instance.my_method_with_exception()

    print("\nWeave integration test ran successfully. Check your weave project for the trace.")


@pytest.mark.skipif(
    os.environ.get("RUN_MLFLOW_INTEGRATION_TESTS", "false").lower() != "true",
    reason="Skipping mlflow integration test. Set RUN_MLFLOW_INTEGRATION_TESTS=true to run.",
)
async def test_rollout_trace_with_real_mlflow_backend():
    """Integration test with a real mlflow backend."""

    # This assumes that the mlflow environment (e.g., project) is configured
    RolloutTraceConfig.init(project_name="my-project", experiment_name="my-experiment", backend="mlflow")

    instance = TracedClass()

    with rollout_trace_attr(step=1, sample_index=2, rollout_n=3, name="agent_run"):
        assert await instance.upper_method()

    # with pytest.raises(ValueError, match="Test Exception"):
    #     await instance.my_method_with_exception()

    print("\nWeave integration test ran successfully. Check your weave project for the trace.")
