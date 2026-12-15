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

import contextlib
import functools
import inspect
import json
import logging
import os
from contextvars import ContextVar
from typing import Optional

from pydantic import BaseModel

from verl.utils.distributed.ray_utils import get_event_loop

logger = logging.getLogger(__name__)

_trace_enabled: ContextVar[bool] = ContextVar("_trace_enabled", default=True)
_trace_attributes: ContextVar[dict | None] = ContextVar("_trace_attributes", default=None)


class RolloutTraceConfig:
    """Configuration for rollout tracing with various backends.

    Singleton configuration class for managing rollout trace settings across different
            tracing backends like Weave, MLflow, and Trackio.

    Args:
        backend (Optional[str]): Tracing backend to use ('weave', 'mlflow', or None).
        client (Optional[object]): Client instance for the selected backend.
        token2text (bool): Whether to convert tokens to text in traces. Defaults to False.
        project_name (str): Name of the project for tracing.
        experiment_name (str): Name of the experiment for tracing.
        max_samples_per_step_per_worker (Optional[int]): Maximum number of unique samples to trace
            per worker per step. If None, all samples are traced. If set, each worker will randomly
            select up to this many unique samples to trace (including all their rollouts for GRPO).
            Total traces = max_samples_per_step_per_worker * num_workers * n_rollouts_per_sample.
    """

    _instance: Optional["RolloutTraceConfig"] = None
    backend: str | None = None
    client: object | None = None
    token2text: bool = False
    _initialized: bool = False
    project_name: str = None
    experiment_name: str = None
    max_samples_per_step_per_worker: int | None = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    @classmethod
    def get_instance(cls) -> "RolloutTraceConfig":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def init(
        cls,
        project_name: str,
        experiment_name: str,
        backend: str,
        token2text: bool = False,
        max_samples_per_step_per_worker: int | None = None,
    ):
        config = cls.get_instance()
        if config._initialized:
            return

        if backend == "weave":
            import weave

            client = weave.init(project_name)
        elif backend == "mlflow":
            import mlflow

            mlflow.config.enable_async_logging()
            MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:////tmp/mlruns.db")
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.set_experiment(project_name)
            client = mlflow
        elif backend == "trackio":
            import trackio
            from trackio import context_vars

            if context_vars.current_run.get() is None:
                trackio.init(project=project_name, name=experiment_name, config={"framework": "verl"})
            client = trackio
        else:
            client = None

        config.backend = backend
        config.client = client
        config.token2text = token2text
        config.project_name = project_name
        config.experiment_name = experiment_name
        config.max_samples_per_step_per_worker = max_samples_per_step_per_worker
        config._initialized = True

    @classmethod
    def get_backend(cls) -> str | None:
        return cls.get_instance().backend

    @classmethod
    def get_client(cls) -> object | None:
        return cls.get_instance().client

    @classmethod
    def enable_token2text(cls) -> bool | None:
        return cls.get_instance().token2text

    @classmethod
    def reset(cls):
        cls._instance = None


@contextlib.contextmanager
def rollout_trace_attr(
    sample_index=None, step=None, rollout_n=None, name="rollout_trace", validate=False, trace: bool = True
):
    """A context manager to add attributes to a trace for the configured backend.

    Args:
        sample_index: Sample index for the trace.
        step: Training step number.
        rollout_n: Rollout number (for GRPO with multiple rollouts per sample).
        name: Name for the trace span (used by mlflow backend).
        validate: Whether this is a validation run.
        trace: If False, disables tracing for the duration of the context.
    """
    backend = RolloutTraceConfig.get_backend()

    should_skip = backend is not None and not trace

    if should_skip:
        token = _trace_enabled.set(False)
        try:
            yield
        finally:
            _trace_enabled.reset(token)
        return

    # Build attributes for the trace
    attributes = {}
    if backend:
        if sample_index is not None:
            attributes["sample_index"] = sample_index
        if step is not None:
            attributes["step"] = step
        if rollout_n is not None:
            attributes["rollout_n"] = rollout_n
        attributes["validate"] = validate
        attributes["experiment_name"] = RolloutTraceConfig.get_instance().experiment_name

    if not attributes or backend is None:
        yield
        return

    token = _trace_attributes.set(attributes)
    if backend == "weave":
        import weave

        try:
            attr_cm = weave.attributes(attributes)
            attr_cm.__enter__()
            try:
                yield
            except BaseException as e:
                try:
                    attr_cm.__exit__(type(e), e, e.__traceback__)
                except BaseException:
                    logger.warning("Failed to exit weave.attributes context", exc_info=True)
                raise
            else:
                attr_cm.__exit__(None, None, None)
        finally:
            _trace_attributes.reset(token)
    elif backend == "mlflow":
        import mlflow

        try:
            span_cm = mlflow.start_span(name=name)
            span = span_cm.__enter__()
            try:
                trace_id = span.trace_id
                for key, value in attributes.items():
                    mlflow.set_trace_tag(trace_id, str(key), str(value))
                yield
            except BaseException as e:
                _exit_mlflow_span_on_error(span_cm, span, e, name, skip_generator_exit=True)
                raise
            else:
                span_cm.__exit__(None, None, None)
        finally:
            _trace_attributes.reset(token)
    else:
        try:
            yield
        finally:
            _trace_attributes.reset(token)


def _json_trace_content(value):
    if isinstance(value, BaseModel):
        value = value.model_dump()
    return json.dumps(value, default=str, ensure_ascii=False)


def _json_trace_metadata(value):
    if isinstance(value, BaseModel):
        value = value.model_dump()
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, dict):
        return {str(k): _json_trace_metadata(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_trace_metadata(v) for v in value]
    return str(value)


def _trackio_message_dict(message):
    if not isinstance(message, dict):
        return None
    role = message.get("role")
    if not isinstance(role, str):
        return None
    return dict(message)


def _trackio_output_dict(output):
    if isinstance(output, BaseModel):
        return output.model_dump()
    if isinstance(output, dict):
        return output
    if hasattr(output, "__dict__"):
        return dict(vars(output))
    return None


def _trackio_trace_key(op_name):
    return "rollout_trace/" + "".join(char if char.isalnum() or char in "._-" else "_" for char in op_name)


def _trackio_trace_step(attributes):
    step = attributes.get("step")
    if step is None:
        return None
    try:
        return int(step)
    except (TypeError, ValueError):
        return None


def _log_trackio_trace(op_name, inputs, output=None, exception=None):
    trackio = RolloutTraceConfig.get_client()
    attributes = _current_trace_attributes()
    metadata_inputs = {key: value for key, value in inputs.items() if key != "messages"}
    output_dict = _trackio_output_dict(output)
    metadata = {
        "op": op_name,
        "backend": "trackio",
        "experiment_name": RolloutTraceConfig.get_instance().experiment_name,
        "inputs": _json_trace_metadata(metadata_inputs),
        **{key: _json_trace_metadata(value) for key, value in attributes.items()},
    }
    if exception is not None:
        metadata["status"] = "error"
        metadata["exception_type"] = type(exception).__name__
    else:
        metadata["status"] = "success"
        metadata["output"] = _json_trace_metadata(output_dict if output_dict is not None else output)

    messages = []
    input_messages = inputs.get("messages") if isinstance(inputs, dict) else None
    if isinstance(input_messages, list):
        messages = [
            message for message in (_trackio_message_dict(message) for message in input_messages) if message is not None
        ]

    if not messages:
        messages = [
            {"role": "system", "content": f"verl rollout trace operation: {op_name}"},
            {"role": "user", "content": _json_trace_content({"inputs": inputs})},
        ]

    if exception is not None:
        messages.append(
            {
                "role": "assistant",
                "content": _json_trace_content(
                    {
                        "exception_type": type(exception).__name__,
                        "exception": str(exception),
                    }
                ),
            }
        )
    elif output_dict is not None and output_dict.get("response_text"):
        messages.append({"role": "assistant", "content": str(output_dict["response_text"])})
    elif output_dict is not None and output_dict.get("answer"):
        messages.append({"role": "assistant", "content": str(output_dict["answer"])})
    else:
        messages.append({"role": "assistant", "content": _json_trace_content({"output": output})})

    trackio.log(
        {_trackio_trace_key(op_name): trackio.Trace(messages=messages, metadata=metadata)},
        step=_trackio_trace_step(attributes),
    )


def _current_trace_attributes():
    backend = RolloutTraceConfig.get_backend()
    if backend == "weave":
        from weave.trace.context import call_context

        return {**call_context.call_attributes.get()}
    return {**(_trace_attributes.get() or {})}


def _trace_field(value, field_name):
    if isinstance(value, dict):
        return value.get(field_name)
    return getattr(value, field_name, None)


def _trace_output_copy(output):
    if isinstance(output, BaseModel):
        return output.model_dump()
    if isinstance(output, dict):
        return dict(output)
    if hasattr(output, "__dict__"):
        return dict(vars(output))
    return None


async def _add_token2text(instance, inputs, output):
    tokenizer = getattr(instance, "tokenizer", None)
    decode = getattr(tokenizer, "decode", None)
    if not callable(decode):
        return output

    # Agent-loop outputs contain prompt_ids/response_ids, while per-turn
    # LLMServerClient.generate calls receive prompt_ids and return token_ids.
    prompt_ids = _trace_field(output, "prompt_ids")
    if prompt_ids is None:
        prompt_ids = inputs.get("prompt_ids")
    response_ids = _trace_field(output, "response_ids")
    if response_ids is None:
        response_ids = _trace_field(output, "token_ids")

    if prompt_ids is None and response_ids is None:
        return output

    output_copy = _trace_output_copy(output)
    if output_copy is None:
        return output

    loop = get_event_loop()
    if prompt_ids is not None:
        output_copy["prompt_text"] = await loop.run_in_executor(None, decode, prompt_ids)
    if response_ids is not None:
        output_copy["response_text"] = await loop.run_in_executor(None, decode, response_ids)
    return output_copy


def _record_mlflow_base_exception(span, exc: BaseException) -> None:
    """Record non-Exception BaseExceptions (e.g. asyncio.CancelledError) on an MLflow span.

    MLflow's ``start_span`` context manager closes the span in ``finally``, but its
    ``except Exception`` handler does not mark non-Exception cancellations as ERROR.
    """
    record_exception = getattr(span, "record_exception", None)
    if callable(record_exception):
        try:
            record_exception(exc)
        except BaseException:
            try:
                record_exception(f"{type(exc).__name__}: {exc}")
            except BaseException:
                logger.warning("Failed to record BaseException on MLflow span", exc_info=True)
    set_status = getattr(span, "set_status", None)
    if callable(set_status):
        try:
            set_status("ERROR")
        except BaseException:
            logger.warning("Failed to set ERROR status on MLflow span", exc_info=True)


def _exit_mlflow_span_on_error(
    span_cm, span, exc: BaseException, name: str, *, skip_generator_exit: bool = False
) -> None:
    """Record non-Exception BaseExceptions and close an MLflow span without masking ``exc``."""
    try:
        ignored = (Exception, GeneratorExit) if skip_generator_exit else Exception
        if not isinstance(exc, ignored):
            _record_mlflow_base_exception(span, exc)
    except BaseException:
        logger.warning("Failed to record error state on MLflow span for %s", name, exc_info=True)
    finally:
        try:
            span_cm.__exit__(type(exc), exc, exc.__traceback__)
        except BaseException:
            logger.warning("Failed to close MLflow span for %s", name, exc_info=True)


def _set_mlflow_span_outputs_if_unset(span, value) -> None:
    """Record ``value`` on an MLflow span only if the decorated body has not set ``span.outputs``."""
    if getattr(span, "outputs", None) is None:
        span.set_outputs(value)


def _trace_mlflow_sync_generator(func, self, args, kwargs, inputs):
    """Keep an MLflow span open across a synchronous generator's lifetime."""
    import mlflow

    span_cm = mlflow.start_span(name=func.__qualname__)
    span = span_cm.__enter__()
    outputs = []
    exited = False

    def _close_success():
        nonlocal exited
        if not exited:
            exited = True
            try:
                _set_mlflow_span_outputs_if_unset(span, outputs)
            except BaseException as e:
                _exit_mlflow_span_on_error(span_cm, span, e, func.__qualname__, skip_generator_exit=True)
                raise
            span_cm.__exit__(None, None, None)

    def _close_error(exc: BaseException):
        nonlocal exited
        if not exited:
            exited = True
            _exit_mlflow_span_on_error(span_cm, span, exc, func.__qualname__, skip_generator_exit=True)

    try:
        span.set_inputs(inputs)
        gen = func(self, *args, **kwargs)
    except BaseException as e:
        _close_error(e)
        raise

    try:
        sent = None
        thrown: BaseException | None = None
        while True:
            try:
                item = gen.throw(thrown) if thrown is not None else gen.send(sent)
                thrown = None
            except StopIteration as stop:
                _close_success()
                return stop.value
            outputs.append(item)
            try:
                sent = yield item
            except GeneratorExit:
                try:
                    gen.close()
                except BaseException as close_exc:
                    _close_error(close_exc)
                    raise
                _close_success()
                raise
            except BaseException as exc:
                thrown = exc
                sent = None
    except BaseException as e:
        _close_error(e)
        raise


def rollout_trace_op(func):
    @functools.wraps(func)
    async def async_wrapper(self, *args, **kwargs):
        if not _trace_enabled.get():
            return await func(self, *args, **kwargs)

        backend = RolloutTraceConfig.get_backend()
        enable_token2text = RolloutTraceConfig.enable_token2text()
        if backend is None:
            return await func(self, *args, **kwargs)

        sig = inspect.signature(func)
        bound_args = sig.bind(self, *args, **kwargs)
        bound_args.apply_defaults()
        inputs = dict(bound_args.arguments)
        del inputs["self"]

        if backend == "weave":
            tracer = RolloutTraceConfig.get_client()

            cur_attributes = _current_trace_attributes()
            call = tracer.create_call(op=func.__qualname__, inputs=inputs, attributes=cur_attributes)
            try:
                result = await func(self, *args, **kwargs)
                traced_output = await _add_token2text(self, inputs, result) if enable_token2text else result
            except BaseException as e:
                try:
                    tracer.finish_call(call, exception=e)
                except BaseException:
                    logger.warning("Failed to finalize weave call for %s", func.__qualname__, exc_info=True)
                raise
            else:
                tracer.finish_call(call, output=traced_output)
                return result
        elif backend == "mlflow":
            import mlflow

            span_cm = mlflow.start_span(name=func.__qualname__)
            span = span_cm.__enter__()
            try:
                span.set_inputs(inputs)
                result = await func(self, *args, **kwargs)
                traced_output = await _add_token2text(self, inputs, result) if enable_token2text else result
            except BaseException as e:
                _exit_mlflow_span_on_error(span_cm, span, e, func.__qualname__)
                raise
            else:
                try:
                    _set_mlflow_span_outputs_if_unset(span, traced_output)
                except BaseException as e:
                    _exit_mlflow_span_on_error(span_cm, span, e, func.__qualname__)
                    raise
                span_cm.__exit__(None, None, None)
                return result
        elif backend == "trackio":
            try:
                result = await func(self, *args, **kwargs)
                traced_output = await _add_token2text(self, inputs, result) if enable_token2text else result
            except BaseException as e:
                try:
                    _log_trackio_trace(func.__qualname__, inputs, exception=e)
                except BaseException:
                    logger.warning("Failed to log error trackio trace for %s", func.__qualname__, exc_info=True)
                raise
            else:
                _log_trackio_trace(func.__qualname__, inputs, output=traced_output)
                return result

        else:
            return await func(self, *args, **kwargs)

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        if not _trace_enabled.get():
            return func(self, *args, **kwargs)

        backend = RolloutTraceConfig.get_backend()
        if backend is None:
            return func(self, *args, **kwargs)

        sig = inspect.signature(func)
        bound_args = sig.bind(self, *args, **kwargs)
        bound_args.apply_defaults()
        inputs = dict(bound_args.arguments)
        del inputs["self"]

        if backend == "weave":
            tracer = RolloutTraceConfig.get_client()

            cur_attributes = _current_trace_attributes()
            call = tracer.create_call(op=func.__qualname__, inputs=inputs, attributes=cur_attributes)
            try:
                result = func(self, *args, **kwargs)
            except BaseException as e:
                try:
                    tracer.finish_call(call, exception=e)
                except BaseException:
                    logger.warning("Failed to finalize weave call for %s", func.__qualname__, exc_info=True)
                raise
            else:
                tracer.finish_call(call, output=result)
                return result
        elif backend == "mlflow":
            if inspect.isgeneratorfunction(func):
                return _trace_mlflow_sync_generator(func, self, args, kwargs, inputs)

            import mlflow

            span_cm = mlflow.start_span(name=func.__qualname__)
            span = span_cm.__enter__()
            try:
                span.set_inputs(inputs)
                result = func(self, *args, **kwargs)
            except BaseException as e:
                _exit_mlflow_span_on_error(span_cm, span, e, func.__qualname__)
                raise
            else:
                try:
                    _set_mlflow_span_outputs_if_unset(span, result)
                except BaseException as e:
                    _exit_mlflow_span_on_error(span_cm, span, e, func.__qualname__)
                    raise
                span_cm.__exit__(None, None, None)
                return result
        elif backend == "trackio":
            try:
                result = func(self, *args, **kwargs)
            except BaseException as e:
                try:
                    _log_trackio_trace(func.__qualname__, inputs, exception=e)
                except BaseException:
                    logger.warning("Failed to log error trackio trace for %s", func.__qualname__, exc_info=True)
                raise
            else:
                _log_trackio_trace(func.__qualname__, inputs, output=result)
                return result
        else:
            return func(self, *args, **kwargs)

    return async_wrapper if inspect.iscoroutinefunction(func) else wrapper
