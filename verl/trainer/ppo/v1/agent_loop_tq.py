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
import hashlib
import logging
import os
from typing import Any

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
from verl.experimental.agent_loop.agent_loop import _expand_deepseek_v41_output
from verl.trainer.ppo.v1 import tq_schema
from verl.utils.distributed.ray_utils import auto_await
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict
from verl.utils.tokenizer.deepseek import align_deepseek_v41_routes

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


@ray.remote
class AgentLoopWorkerTQ(AgentLoopWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tq.init()
        self.background_tasks = set()

    async def generate_sequences(self, batch: TensorDict) -> None:
        """Spawn agent loop for each sample in the batch without waiting for the results."""
        validate = batch["validate"] if "validate" in batch else False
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

        trajectory_info = await get_trajectory_info(batch["global_steps"], batch["index"], validate)

        # create background tasks for each sample in the batch
        for i in range(len(batch)):
            # TODO(wuxibin): add trace support
            trace_this_sample = False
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
        await tq.async_kv_put(
            key=key,
            partition_id=partition_id,
            tag=tq_schema.session_tag(tq_schema.SESSION_RUNNING, session_id),
        )
        try:
            await self._run_agent_loop(
                sampling_params,
                trajectory=trajectory,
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

            dispatch_index = prompt.pop("__dispatch_index__", None)
            tasks = []
            for i in range(n):
                session_prompt, session_params = prompt, run_sampling_params
                if dispatch_index is not None and config.full_determinism:
                    # TQ UIDs are random and dataset indices can repeat. Keep scheduling priority independent.
                    request_id = f"det-{partition_id}-{int(trajectory['step'])}-{int(dispatch_index)}-{i}"
                    session_prompt = dict(prompt, __request_id__=request_id)
                    if config.name == "vllm":
                        digest = hashlib.blake2b(f"{config.seed}:{request_id}".encode(), digest_size=8).digest()
                        session_params = dict(run_sampling_params, seed=int.from_bytes(digest, "big") >> 1)
                task = asyncio.create_task(
                    self._run_session(
                        uid=uid,
                        session_id=i,
                        partition_id=partition_id,
                        sampling_params=session_params,
                        trajectory=trajectory,
                        trace=trace,
                        prompt=session_prompt,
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
            multi_modal_inputs = self._compute_multi_modal_inputs(output, input_ids)
            expanded, response_rows = _expand_deepseek_v41_output(output, multi_modal_inputs)
            vision_types = None
            if "image_grid_hw" in multi_modal_inputs and multi_modal_inputs["image_grid_hw"].numel():
                vision_types = multi_modal_inputs.get("vision_token_types")
            aligned_routes = None
            if output.routed_experts is not None and vision_types is not None:
                experts = torch.as_tensor(output.routed_experts, dtype=torch.int16).detach().cpu()
                if experts.ndim != 3:
                    raise ValueError(
                        f"routed_experts must have shape [sequence, layers, topk], got {tuple(experts.shape)}"
                    )
                aligned_routes = align_deepseek_v41_routes(experts, vision_types[0].tolist())
            if i == len(outputs) - 1:
                await self._compute_teacher_logprobs(
                    output,
                    prompt_ids=expanded.prompt_ids,
                    response_ids=expanded.response_ids,
                    validate=validate,
                    sample_kwargs=kwargs,
                    vision_token_types=vision_types,
                )

            keys.append(tq_schema.trajectory_key(uid, session_id, i))
            field = output.as_dict(aligned_routes=aligned_routes)
            field.update(kwargs)
            # do not store raw image/video
            field.pop("multi_modal_data", None)
            # Adopt the actor image expansion while preserving response token boundaries.
            if response_rows is not None:
                field["prompts"] = torch.tensor(expanded.prompt_ids, dtype=torch.int64)
                field["responses"] = torch.tensor(expanded.response_ids, dtype=torch.int64)
                field["response_mask"] = torch.tensor(expanded.response_mask, dtype=torch.int64)
                input_ids = torch.cat([field["prompts"], field["responses"]], dim=0)
                if expanded.response_logprobs is not None:
                    field["rollout_log_probs"] = torch.tensor(expanded.response_logprobs, dtype=torch.float32)
                if "rollout_topk_ids" in field:
                    from verl.trainer.ppo.score_centering import dummy_rollout_topk

                    old_rows = slice(prompts.size(0) - 1, prompts.size(0) - 1 + responses.size(0))
                    # A token is predicted by the preceding logits row.
                    prediction_rows = response_rows - 1
                    ids, logprobs = dummy_rollout_topk(input_ids.numel(), field["rollout_topk_ids"].size(-1))
                    ids[prediction_rows] = field["rollout_topk_ids"][old_rows]
                    logprobs[prediction_rows] = field["rollout_topk_log_probs"][old_rows]
                    field["rollout_topk_ids"] = ids
                    field["rollout_topk_log_probs"] = logprobs
                    complete = torch.ones(input_ids.size(0), dtype=torch.bool)
                    complete[prediction_rows] = field["rollout_support_complete"][old_rows]
                    field["rollout_support_complete"] = complete
                if "rm_scores" in field:
                    expanded_scores = field["rm_scores"].new_zeros(len(expanded.response_ids))
                    expanded_scores[response_rows - field["prompts"].numel()] = field["rm_scores"]
                    field["rm_scores"] = expanded_scores

            if (
                "rollout_log_probs" not in field
                and self.rollout_config.get("calculate_log_probs", False)
                and not any(expanded.response_mask)
            ):
                field["rollout_log_probs"] = torch.zeros_like(field["responses"], dtype=torch.float32)
            attention_mask = torch.ones_like(input_ids, dtype=torch.int64)
            position_ids = self._compute_position_ids(
                input_ids.unsqueeze(0), attention_mask.unsqueeze(0), multi_modal_inputs
            ).squeeze(0)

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

        route_template = next((f["routed_experts"] for f in fields if "routed_experts" in f), None)
        if route_template is not None or self.rollout_config.get("enable_rollout_routing_replay", False):
            for field in fields:
                has_routes = "routed_experts" in field
                field["routed_experts_available"] = torch.tensor(has_routes)
                if not has_routes and route_template is not None:
                    field["routed_experts"] = route_template.new_zeros(
                        (field["input_ids"].size(0), *route_template.shape[1:])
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
