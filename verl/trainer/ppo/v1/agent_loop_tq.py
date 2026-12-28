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

# TODO: move this file to verl.experimental.agent_loop after V1 is stable
"""TransferQueue adapter for AgentLoopManager and AgentLoopWorker"""

import asyncio
import logging
import os
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import numpy as np
import ray
import torch
import transfer_queue as tq
from tensordict import NonTensorData, NonTensorStack, TensorDict

from verl.experimental.agent_loop import (
    AgentLoopManager,
    AgentLoopOutput,
    AgentLoopWorker,
    get_trajectory_info,
)
from verl.trainer.ppo.v1 import tq_schema
from verl.utils.distributed.ray_utils import auto_await
from verl.utils.logger.rollout_trace import RolloutTraceConfig
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def apply_greedy_sampling_params(params: dict[str, Any]) -> None:
    # Greedy REMAX baselines are used for their rewards, not score-centering training heads.
    params.pop("topk_log_probs", None)
    params["top_p"] = 1.0
    params["top_k"] = -1
    params["temperature"] = 0


async def _settle_session_tasks(tasks: list[asyncio.Task[Any]]) -> list[BaseException]:
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return [result for result in results if isinstance(result, BaseException)]


def _normalize_trace_key(value: Any) -> Any:
    """Convert tensor/array/scalar values into stable hashable keys for trace budgeting."""
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return tuple(value.tolist())
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return value.item()
        return tuple(value.tolist())
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, str | bytes):
        return value
    if isinstance(value, Sequence):
        return tuple(_normalize_trace_key(elem) for elem in value)
    try:
        hash(value)
        return value
    except TypeError:
        return str(value)


def _extract_batch_row_scalar(value: Any, row_idx: int, batch_size: int) -> Any:
    """Extract and scalarize row ``row_idx`` from a batch field without slicing strings/bytes."""
    if value is None or isinstance(value, str | bytes | bytearray):
        return value
    if isinstance(value, NonTensorStack):
        elem = value[row_idx]
        if isinstance(elem, NonTensorData):
            elem = elem.data
        return _normalize_trace_key(elem)
    if isinstance(value, NonTensorData):
        data = value.data
        if data is None or isinstance(data, str | bytes | bytearray):
            return data
        if isinstance(data, torch.Tensor | np.ndarray):
            if data.ndim == 0:
                return data.item()
            if data.shape[0] == batch_size:
                return _normalize_trace_key(data[row_idx])
            return _normalize_trace_key(data)
        if isinstance(data, Sequence):
            if len(data) == batch_size:
                return _normalize_trace_key(data[row_idx])
            return _normalize_trace_key(data)
        return _normalize_trace_key(data)
    if isinstance(value, torch.Tensor | np.ndarray):
        if value.ndim == 0:
            return value.item()
        return _normalize_trace_key(value[row_idx])
    if isinstance(value, Sequence):
        return _normalize_trace_key(value[row_idx])
    return _normalize_trace_key(value)


@ray.remote
class AgentLoopWorkerTQ(AgentLoopWorker):
    _MAX_TRACE_STEP_BUCKETS = 8

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tq.init()
        self.background_tasks = set()
        self._traced_samples_by_mode: dict[bool, OrderedDict[Any, set[Any]]] = {
            False: OrderedDict(),
            True: OrderedDict(),
        }

    def _should_trace_sample(self, *, step: Any, validate: bool, sample_id: Any) -> bool:
        """Determine whether a prompt should be traced under the online per-worker budget.

        V1 ``StreamingDataloader`` may invoke ``generate_sequences`` multiple times for the
        same ``global_steps`` as refills arrive. Keeping separate bounded LRU maps of admitted
        unique prompt IDs per ``step`` for train (``validate=False``) and validation
        (``validate=True``) enforces ``max_samples_per_step_per_worker`` across refills
        without letting train steps evict an active validation step bucket:
        - When no trace backend is configured, fast-path ``False``.
        - When ``max_samples_per_step_per_worker is None``, trace all prompts.
        - When ``max_samples_per_step_per_worker <= 0``, trace no prompts.
        - Otherwise, admit up to ``max_samples_per_step_per_worker`` unique prompts per
          ``step`` within each mode (re-checking an already admitted prompt returns ``True``),
          evicting the least-recently-used step bucket in that mode once more than
          ``_MAX_TRACE_STEP_BUCKETS`` buckets exist.
        """
        if RolloutTraceConfig.get_backend() is None:
            return False

        max_samples = RolloutTraceConfig.get_instance().max_samples_per_step_per_worker
        if max_samples is None:
            return True
        if max_samples <= 0:
            return False

        traced_by_mode = getattr(self, "_traced_samples_by_mode", None)
        if traced_by_mode is None:
            traced_by_mode = {False: OrderedDict(), True: OrderedDict()}
            self._traced_samples_by_mode = traced_by_mode

        mode_buckets = traced_by_mode.setdefault(bool(validate), OrderedDict())
        step_key = _normalize_trace_key(step)
        traced_samples = mode_buckets.get(step_key)
        if traced_samples is None:
            traced_samples = set()
            mode_buckets[step_key] = traced_samples
            while len(mode_buckets) > self._MAX_TRACE_STEP_BUCKETS:
                mode_buckets.popitem(last=False)
        else:
            mode_buckets.move_to_end(step_key)

        normalized_sample_id = _normalize_trace_key(sample_id)
        if normalized_sample_id in traced_samples:
            return True
        if len(traced_samples) < max_samples:
            traced_samples.add(normalized_sample_id)
            return True
        return False

    async def generate_sequences(self, batch: TensorDict) -> None:
        """Spawn agent loop for each sample in the batch without waiting for the results."""
        if "validate" in batch:
            raw_validate = batch["validate"]
            if isinstance(raw_validate, torch.Tensor):
                validate = bool(raw_validate.reshape(-1)[0].item()) if raw_validate.numel() > 0 else False
            elif isinstance(raw_validate, np.ndarray):
                validate = bool(raw_validate.reshape(-1)[0].item()) if raw_validate.size > 0 else False
            else:
                validate = bool(raw_validate)
        else:
            validate = False
        batch.pop("validate", None)
        config = self.config.actor_rollout_ref.rollout
        sampling_params = dict(
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            repetition_penalty=1.0,
            logprobs=config.calculate_log_probs,
        )
        # the trainer never consumes the sampler head on validation rollouts
        if config.topk_log_probs and not validate:
            sampling_params["topk_log_probs"] = config.topk_log_probs

        # override sampling params for validation
        if validate:
            sampling_params["top_p"] = config.val_kwargs.top_p
            sampling_params["top_k"] = config.val_kwargs.top_k
            sampling_params["temperature"] = config.val_kwargs.temperature

        # by default, we assume it's a single turn agent
        if "agent_name" not in batch:
            default_agent_loop = config.agent.default_agent_loop
            batch["agent_name"] = NonTensorData(default_agent_loop)

        batch_size = len(batch)
        raw_global_steps = batch.get("global_steps") if "global_steps" in batch else None
        raw_index = batch.get("index") if "index" in batch else None
        raw_uid = batch.get("uid") if "uid" in batch else None

        row_steps = [_extract_batch_row_scalar(raw_global_steps, i, batch_size) for i in range(batch_size)]
        row_indices = [
            _extract_batch_row_scalar(raw_index, i, batch_size) if raw_index is not None else i
            for i in range(batch_size)
        ]
        row_uids = (
            [_extract_batch_row_scalar(raw_uid, i, batch_size) for i in range(batch_size)]
            if raw_uid is not None
            else None
        )
        trajectory_info = await get_trajectory_info(
            row_steps[0] if row_steps else None,
            row_indices,
            validate,
        )
        for i in range(batch_size):
            trajectory_info[i]["step"] = row_steps[i]

        trace_enabled = RolloutTraceConfig.get_backend() is not None

        # create background tasks for each sample in the batch
        for i in range(batch_size):
            prompt = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    prompt[k] = v[i]
                elif isinstance(v, NonTensorStack):
                    prompt[k] = v[i].data
                elif isinstance(v, NonTensorData):
                    prompt[k] = v.data
                else:
                    logger.exception(f"Unsupported type {type(v)} for key {k}")

            if row_uids is not None:
                prompt["uid"] = row_uids[i]
            if raw_index is not None:
                prompt["index"] = row_indices[i]
            if raw_global_steps is not None:
                prompt["global_steps"] = row_steps[i]

            if trace_enabled:
                sample_id = row_uids[i] if row_uids is not None and row_uids[i] is not None else row_indices[i]
                trace_this_sample = self._should_trace_sample(
                    step=row_steps[i],
                    validate=validate,
                    sample_id=sample_id,
                )
            else:
                trace_this_sample = False

            # “fire-and-forget” background tasks
            task = asyncio.create_task(
                self._run_prompt(prompt, sampling_params, trajectory=trajectory_info[i], trace=trace_this_sample)
            )
            self.background_tasks.add(task)
            task.add_done_callback(self.background_tasks.discard)

    async def _run_session(
        self,
        *,
        uid: str,
        session_id: int,
        partition_id: str,
        sampling_params: dict,
        trajectory: dict,
        trace: bool,
        prompt: dict,
    ) -> None:
        key = tq_schema.session_key(uid, session_id)
        session_trajectory = {**trajectory, "rollout_n": session_id}
        await tq.async_kv_put(
            key=key,
            partition_id=partition_id,
            tag=tq_schema.session_tag(tq_schema.SESSION_RUNNING, session_id),
        )
        try:
            await self._run_agent_loop(
                sampling_params,
                trajectory=session_trajectory,
                trace=trace,
                session_id=session_id,
                **prompt,
            )
        except Exception:
            await tq.async_kv_put(
                key=key,
                partition_id=partition_id,
                tag=tq_schema.session_tag(tq_schema.SESSION_FAILURE, session_id),
            )
            raise
        else:
            # Publish session completion only after all of its trajectory writes have finished.
            await tq.async_kv_put(
                key=key,
                partition_id=partition_id,
                tag=tq_schema.session_tag(tq_schema.SESSION_FINISHED, session_id),
            )

    async def _run_prompt(self, prompt: dict, sampling_params: dict, trajectory: dict, trace: bool = False) -> None:
        """Spawn multiple agent loops in parallel according to rollout.n or rollout.val_kwargs.n."""
        uid, partition_id = prompt["uid"], "train" if not trajectory["validate"] else "val"
        await tq.async_kv_put(
            key=uid, partition_id=partition_id, tag=tq_schema.prompt_status_tag(tq_schema.PROMPT_RUNNING)
        )
        tasks = []
        try:
            # NOTE: user can dynamically adjust n for each sample here, e.g according to task difficulty.
            config = self.config.actor_rollout_ref.rollout
            n = prompt.pop("__rollout_n__", config.n if not trajectory["validate"] else config.val_kwargs.n)
            do_sample = prompt.pop("__do_sample__", True)

            run_sampling_params = dict(sampling_params)
            if not trajectory["validate"] and not do_sample:
                apply_greedy_sampling_params(run_sampling_params)

            tasks = []
            for i in range(n):
                task = asyncio.create_task(
                    self._run_session(
                        uid=uid,
                        session_id=i,
                        partition_id=partition_id,
                        sampling_params=run_sampling_params,
                        trajectory=trajectory,
                        trace=trace,
                        prompt=prompt,
                    )
                )
                tasks.append(task)

            # Publish a terminal status only after every session settles, so no sibling can write after
            # the dataloader clears a failed group.
            session_errors = await _settle_session_tasks(tasks)
            if session_errors:
                for error in session_errors:
                    logger.error(
                        f"Error in _run_prompt for uid={uid}",
                        exc_info=(type(error), error, error.__traceback__),
                    )
                status = tq_schema.PROMPT_FAILURE
            else:
                status = tq_schema.PROMPT_FINISHED
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag=tq_schema.prompt_status_tag(status))
        except Exception as e:
            logger.exception(f"Error in _run_prompt: {e}")
            if tasks:
                await _settle_session_tasks(tasks)
            await tq.async_kv_put(
                key=uid, partition_id=partition_id, tag=tq_schema.prompt_status_tag(tq_schema.PROMPT_FAILURE)
            )

    async def _agent_loop_postprocess(
        self, output: AgentLoopOutput | list[AgentLoopOutput], validate, **kwargs
    ) -> None:
        """Put agent loop outputs into TransferQueue."""
        uid, session_id = kwargs["uid"], kwargs["session_id"]
        outputs = output if isinstance(output, list) else [output]
        if not outputs:
            logger.warning(f"Empty output for prompt {uid}_{session_id}")
            return

        await self._compute_score(outputs, kwargs=kwargs)

        final_output = outputs[-1]
        # TODO: Support output:list[AgentLoopOutput]
        await self._compute_teacher_logprobs(
            final_output,
            prompt_ids=final_output.prompt_ids,
            response_ids=final_output.response_ids,
            validate=validate,
            sample_kwargs=kwargs,
        )

        if final_output.reward_score is not None:
            for output in outputs[:-1]:
                output.reward_score = final_output.reward_score
                output.extra_fields["reward_extra_info"] = final_output.extra_fields["reward_extra_info"]

        # NOTE: agent loop may has multiple outputs, put each output into TransferQueue.
        keys, fields, tags = [], [], []
        for i, output in enumerate(outputs):
            prompts = torch.tensor(output.prompt_ids, dtype=torch.int64)
            responses = torch.tensor(output.response_ids, dtype=torch.int64)
            input_ids = torch.cat([prompts, responses], dim=0)
            attention_mask = torch.ones_like(input_ids, dtype=torch.int64)
            multi_modal_inputs = self._compute_multi_modal_inputs(output, input_ids)
            position_ids = self._compute_position_ids(
                input_ids.unsqueeze(0), attention_mask.unsqueeze(0), multi_modal_inputs
            ).squeeze(0)

            keys.append(tq_schema.trajectory_key(uid, session_id, i))
            field = output.as_dict()
            field.update(kwargs)
            # do not store raw image/video
            field.pop("multi_modal_data", None)
            # TODO: uniform response_mask and loss_mask
            field["loss_mask"] = field["response_mask"]
            field["input_ids"] = input_ids
            field["position_ids"] = position_ids
            field["multi_modal_inputs"] = multi_modal_inputs
            fields.append(field)
            prompt_len, response_len = field["prompts"].size(0), field["responses"].size(0)
            tags.append(
                {
                    "status": "success",
                    "prompt_len": prompt_len,
                    "response_len": response_len,
                    "seq_len": prompt_len + response_len,
                    # These tags are used for off-policy staleness control, if a trajectory
                    # spans too many global steps, we need to filter it out.
                    # global_steps: which global steps this sample is from dataloader
                    "global_steps": kwargs["global_steps"],
                    # min_global_steps: start generation model weights version of this trajectory
                    "min_global_steps": field["extra_fields"].get("min_global_steps"),
                    # max_global_steps: end generation model weights version of this trajectory
                    "max_global_steps": field["extra_fields"].get("max_global_steps"),
                }
            )

        await tq.async_kv_batch_put(
            keys=keys,
            fields=list_of_dict_to_tensordict(fields),
            tags=tags,
            partition_id="train" if not validate else "val",
        )


class AgentLoopManagerTQ(AgentLoopManager):
    def __init__(self, *args, **kwargs):
        self.agent_loop_workers_class = AgentLoopWorkerTQ
        # Streaming refills dispatch a few prompts at a time, so rotate the first worker across calls.
        self._next_worker = 0
        super().__init__(*args, **kwargs)

    @classmethod
    @auto_await
    async def create(cls, *args, **kwargs):
        """Create agent loop manager."""
        instance = cls(*args, **kwargs)
        await instance._init_agent_loop_workers()
        return instance

    def generate_sequences(self, prompts: TensorDict) -> None:
        """
        Dispatch input batch to agent loop workers without blocking. Workers should put agent loop outputs
        into TransferQueue once an agent loop finished.

        Args:
            prompts (TensorDict): Input batch from train or validation dataset.
        """
        num_workers = len(self.agent_loop_workers)
        chunks = prompts.chunk(num_workers)
        start = self._next_worker
        self._next_worker = (start + len(chunks)) % num_workers
        ray.get(
            [
                self.agent_loop_workers[(start + i) % num_workers].generate_sequences.remote(chunk)
                for i, chunk in enumerate(chunks)
            ]
        )
