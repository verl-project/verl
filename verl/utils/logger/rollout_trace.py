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
import os
from contextvars import ContextVar
from typing import Optional

from pydantic import BaseModel

from verl.utils.distributed.ray_utils import get_event_loop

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

        config.backend = backend
        config.token2text = token2text
        config.project_name = project_name
        config.experiment_name = experiment_name
        config.max_samples_per_step_per_worker = max_samples_per_step_per_worker

        if backend == "weave":
            import weave

            config.client = weave.init(project_name)
        elif backend == "mlflow":
            import mlflow

            mlflow.config.enable_async_logging()
            config.client = mlflow

            MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:////tmp/mlruns.db")
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

            mlflow.set_experiment(project_name)
        elif backend == "trackio":
            import trackio
            from trackio import context_vars

            if context_vars.current_run.get() is None:
                trackio.init(project=project_name, name=experiment_name, config={"framework": "verl"})
            config.client = trackio
        else:
            config.client = None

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
            with weave.attributes(attributes):
                yield
        finally:
            _trace_attributes.reset(token)
    elif backend == "mlflow":
        import mlflow

        try:
            with mlflow.start_span(name=name) as span:
                trace_id = span.trace_id
                for key, value in attributes.items():
                    mlflow.set_trace_tag(trace_id, str(key), str(value))
                yield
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

                if enable_token2text:
                    _result = await _add_token2text(self, inputs, result)
                    tracer.finish_call(call, output=_result)
                else:
                    tracer.finish_call(call, output=result)

                return result

            except Exception as e:
                tracer.finish_call(call, exception=e)
                raise e
        elif backend == "mlflow":
            import mlflow

            with mlflow.start_span(name=func.__qualname__) as span:
                span.set_inputs(inputs)
                result = await func(self, *args, **kwargs)
                if enable_token2text:
                    _result = await _add_token2text(self, inputs, result)
                    span.set_outputs(_result)
                else:
                    span.set_outputs(result)

            return result
        elif backend == "trackio":
            try:
                result = await func(self, *args, **kwargs)
                if enable_token2text:
                    _result = await _add_token2text(self, inputs, result)
                    _log_trackio_trace(func.__qualname__, inputs, output=_result)
                else:
                    _log_trackio_trace(func.__qualname__, inputs, output=result)
                return result
            except Exception as e:
                _log_trackio_trace(func.__qualname__, inputs, exception=e)
                raise e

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
                tracer.finish_call(call, output=result)
                return result
            except Exception as e:
                tracer.finish_call(call, exception=e)
                raise e
        elif backend == "mlflow":
            import mlflow

            return mlflow.trace(func)(self, *args, **kwargs)
        elif backend == "trackio":
            try:
                result = func(self, *args, **kwargs)
                _log_trackio_trace(func.__qualname__, inputs, output=result)
                return result
            except Exception as e:
                _log_trackio_trace(func.__qualname__, inputs, exception=e)
                raise e
        else:
            return func(self, *args, **kwargs)

    return async_wrapper if inspect.iscoroutinefunction(func) else wrapper


if os.environ.get("QWEN4_RL_ALIGNMENT") == "1":
    import hashlib
    import uuid
    from collections import Counter
    from pathlib import Path

    import torch

    def qwen4_digest(prompt, response):
        ids = torch.cat([prompt.cpu().flatten(), response.cpu().flatten()]).to(torch.int32)
        return hashlib.sha256(ids.numpy().tobytes()).hexdigest()

    def qwen4_record_actor_rows(data):
        target = os.getenv("Q4_EXACT_EVIDENCE")
        if not target:
            return
        step = data.get("q4_policy_step", None)
        rank = torch.distributed.get_rank()
        if step is None or "responses" not in data or "prompts" not in data:
            print("Q4_RANK_FIELDS", rank, tuple(data.keys()), flush=True)
            return
        step = int(getattr(step, "data", step))
        keys = [
            qwen4_digest(p, r)
            for p, r in zip(data["prompts"].unbind(), data["responses"].unbind(), strict=True)
        ]
        dest = Path(target) / "rank_map"
        dest.mkdir(exist_ok=True)
        (dest / f"{step}-{rank}.json").write_text(json.dumps(keys))

    @torch.no_grad()
    def capture_qwen4_logprobs(old, current, mask, phase, ids=None, step=None, questions=None, prompts=None):
        target = os.getenv("Q4_EXACT_EVIDENCE")
        if not target:
            return
        root = Path(target)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
        if old.dtype != torch.float32 or current.dtype != torch.float32:
            raise TypeError((old.dtype, current.dtype))
        assert old.shape == current.shape == mask.shape and old.ndim == 2
        old, current, mask = old.cpu(), current.cpu(), mask.bool().cpu()
        if ids is not None:
            ids = ids.cpu()
            assert ids.shape == mask.shape
        rows, bad, total, peak = [], 0, 0, 0.0
        first = None
        for j, keep in enumerate(mask):
            a, b = old[j][keep], current[j][keep]
            nz = (
                ((a.view(torch.int32) != b.view(torch.int32)) | ~torch.isfinite(a) | ~torch.isfinite(b))
                .nonzero()
                .flatten()
            )
            bad += len(nz)
            total += len(a)
            if len(a):
                peak = max(peak, float((a - b).abs().max()))
            tokens = ids[j][keep] if ids is not None else None
            positions = keep.nonzero().flatten()
            row = dict(index=j, positions=positions, ids=tokens, base=a, independent=b, first=nz[:10])
            if len(nz):
                row["valid_mask"] = keep
                if questions is not None:
                    info = questions[j]
                    info = getattr(info, "data", info)
                    if isinstance(info, dict):
                        row["question_id"] = info.get("question_id", info.get("index"))
                if prompts is not None:
                    row["prompt_ids"] = prompts[j].detach().cpu()
                    row["first_causal_positions"] = positions[nz[:10]] + len(row["prompt_ids"]) - 1
                if first is None:
                    k = int(nz[0])
                    first = dict(
                        row=j,
                        question_id=row.get("question_id"),
                        response_position=int(positions[k]),
                        token_id=int(tokens[k]) if tokens is not None else None,
                        causal_position=int(row["first_causal_positions"][0])
                        if prompts is not None
                        else None,
                        valid_mask=keep.tolist(),
                        base_fp32=float(a[k]),
                        independent_fp32=float(b[k]),
                        base_bits=int(a.view(torch.int32)[k]),
                        independent_bits=int(b.view(torch.int32)[k]),
                    )
            rows.append(row)
        key = f"{phase}-{rank}-{uuid.uuid4().hex}.pt"
        desc = dict(
            phase=phase,
            step=step,
            policy_version=step - 1 if step is not None else None,
            rank=rank,
            total=total,
            bad=bad,
            peak=peak,
        )
        torch.save(dict(**desc, rows=rows), root / key)
        print("Q4_EXACT", phase, step, rank, total, bad, peak, key, flush=True)
        if first is not None:
            actor_ranks = [rank] if phase == "update" else []
            if phase == "old" and prompts is not None and ids is not None:
                j = first["row"]
                signature = qwen4_digest(prompts[j], rows[j]["ids"])
                for path in sorted((root / "rank_map").glob(f"{step}-*.json")):
                    if signature in json.loads(path.read_text()):
                        actor_ranks.append(int(path.stem.split("-")[-1]))
            detail = dict(
                **desc,
                **first,
                actor_ranks=actor_ranks,
                raw=key,
                config="../hydra/.hydra/config.yaml",
                log="../stdout.log",
                status="FAILED",
            )
            (root / (key + ".json")).write_text(json.dumps(detail, default=str))
            try:
                with (root / "first_logprob_difference.json").open("x") as f:
                    json.dump(detail, f, default=str)
            except FileExistsError:
                pass
            if (root / "FAIL_ON_NONZERO").exists():
                raise RuntimeError(f"Saved {bad} bitwise differences in {root / key}")

    _qwen4_policy_calls = Counter()

    def qwen4_record_prompts(prompts, step):
        root = os.getenv("Q4_EXACT_EVIDENCE")
        if not root:
            return
        rows = [
            row.reshape(-1).detach().to(device="cpu", dtype=torch.int32).contiguous()
            for row in prompts.unbind()
        ]
        digests = [hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in rows]
        path = Path(root) / f"prompts-{step:04d}"
        torch.save(rows, path.with_suffix(".pt"))
        path.with_suffix(".json").write_text(json.dumps(digests))

    @torch.no_grad()
    def record_qwen4_policy(model, phase):
        root = os.getenv("Q4_EXACT_EVIDENCE")
        if not root:
            return
        sequence = _qwen4_policy_calls[phase]
        _qwen4_policy_calls[phase] += 1
        steps = int(os.environ.get("Q4_POLICY_STEPS", "2"))
        if sequence >= {"actor_before": 1, "actor_after": steps, "rollout": steps + 1}[phase]:
            return
        block = next(
            (m for name, m in model.named_modules() if name.endswith("layers.0.attn_hyper_connection")), None
        )
        if block is None:
            print("Q4_POLICY_MISSING_LAYER", phase, sequence, flush=True)
            return
        dest = Path(root) / "policy"
        dest.mkdir(exist_ok=True)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
        weights, layout = {}, {}
        for name in ("hc_norm", "input_mix_weight_up"):
            param = getattr(block, name).weight.detach()
            placements = getattr(param, "placements", ())
            mesh = getattr(param, "device_mesh", None)
            local = param.to_local() if hasattr(param, "to_local") else param
            weights[name] = local.to(dtype=torch.bfloat16).contiguous().cpu()
            layout[name] = dict(
                global_shape=list(param.shape),
                local_shape=list(local.shape),
                placements=[str(s) for s in placements],
                mesh_ranks=mesh.mesh.flatten().tolist() if mesh is not None else None,
            )
        gamma = getattr(block, "_textgr_gamma", None)
        gamma_ok = None
        if phase == "rollout" and gamma is not None:
            gamma_ok = torch.equal(gamma, block.hc_norm.weight.detach().float())
        path = dest / f"{phase}-{sequence}-{rank}-{os.getpid()}.pt"
        digests = {}
        if phase == "rollout" and steps > 2:
            digests = {
                name: hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()
                for name, t in weights.items()
            }
            weights = {}
        torch.save(
            dict(
                phase=phase,
                sequence=sequence,
                rank=rank,
                pid=os.getpid(),
                weights=weights,
                digests=digests,
                layout=layout,
                gamma_matches_current_weight=gamma_ok,
            ),
            path,
        )
        print("Q4_POLICY", phase, sequence, rank, path.name, gamma_ok, flush=True)
