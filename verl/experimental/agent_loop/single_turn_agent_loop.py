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
import logging
import os
from typing import Any
from uuid import uuid4

import torch

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.utils.logger.rollout_trace import rollout_trace_op
from verl.utils.profiler import simple_timer
from verl.workers.rollout.replica import TokenOutput

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@register("single_turn_agent")
class SingleTurnAgentLoop(AgentLoopBase):
    """Naive agent loop that only do single turn chat completion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> AgentLoopOutput:
        # priority may arrive as np.int64 from non_tensor_batch; normalize to Python int.
        priority = int(priority)
        messages = list(kwargs["raw_prompt"])

        # 1. extract multimodal inputs from messages
        multi_modal_data = await self.process_multi_modal_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")
        audios = multi_modal_data.get("audios")
        mm_processor_kwargs = self._get_mm_processor_kwargs(audios)

        # 2. build the initial prompt with Continuous Token (the only tokenization path).
        # Multimodal inputs require a VL builder + processor; fail loudly otherwise.
        self._assert_mm_supported(bool(multi_modal_data))
        mm_inputs = {}
        prompt_ids = await self.ct_build_initial_tokens(
            messages,
            images=images,
            videos=videos,
            audios=audios,
            mm_inputs_out=mm_inputs,
        )

        # Capture the processor features so SGLang can be handed the video (see
        # AgentLoopBase.build_sglang_video_payload); without this they are computed and dropped.
        mm_processor_output = self.build_sglang_video_payload(videos, mm_inputs)

        # 3. generate sequences
        metrics = {}
        with simple_timer("generate_sequences", metrics):
            request_id = f"det-{priority}" if getattr(self.rollout_config, "full_determinism", False) else uuid4().hex
            output: TokenOutput = await self.server_manager.generate(
                request_id=request_id,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=images,
                audio_data=audios,
                video_data=videos,
                mm_processor_output=mm_processor_output,
                mm_processor_kwargs=mm_processor_kwargs,
                priority=priority,
            )
        if metrics.get("num_preempted") is None:
            metrics["num_preempted"] = output.num_preempted if output.num_preempted is not None else -1

        merge_result, response_mask, response_logprobs = await self.ct_merge_assistant_token(
            prompt_ids,
            output.token_ids,
            [],
            [] if output.log_probs else None,
            assistant_logprobs=output.log_probs if output.log_probs else None,
        )
        response_ids = merge_result.token_ids[-len(response_mask) :] if response_mask else []
        prompt_ids = merge_result.token_ids[: len(merge_result.token_ids) - len(response_mask)]

        # Continuous Token builders may keep a compact rollout prompt (one
        # placeholder per media item) while the trainer needs the expanded
        # stream plus per-position features. Probe the builder capability instead
        # of branching on a model name: any builder that implements
        # ``expand_prompt_tokens`` (DeepSeek-V4.1 VL today) gets its expansion
        # applied here, so VL runs reuse the generic single-turn loop.
        expand_prompt_tokens = getattr(self.continuous_token_builder, "expand_prompt_tokens", None)
        multi_modal_inputs = None
        if expand_prompt_tokens is not None:
            rendered_text = mm_inputs.get("rendered_text")
            if rendered_text is None:
                raise RuntimeError(
                    "The Continuous Token builder implements expand_prompt_tokens but did not provide "
                    "mm_inputs_out['rendered_text']; rollout and trainer prompts would diverge."
                )
            expanded_ids, token_types, image_inputs = expand_prompt_tokens(
                rendered_text,
                images,
                prompt_ids,
            )
            if len(expanded_ids) > self.prompt_length:
                raise ValueError(
                    f"Expanded multimodal prompt is {len(expanded_ids)} tokens, exceeding "
                    f"rollout.prompt_length={self.prompt_length}. Increase data.max_prompt_length."
                )
            if output.routed_experts is not None and expanded_ids != list(prompt_ids):
                raise ValueError(
                    "DeepSeek-V4.1 vision expansion is incompatible with routed-experts replay: "
                    "the engine records experts against compact prompt positions. Disable router "
                    "replay (actor_rollout_ref.rollout.enable_rollout_routing_replay=False) for vision runs."
                )
            prompt_ids = expanded_ids
            # Every sample of a VL-builder run carries token_types, including
            # pure-text samples (all -1, no images). Dropping the field for text
            # samples would make extract_multi_modal_inputs collect fewer rows
            # than the batch and misalign the TND packer in mixed text/image data.
            multi_modal_inputs = {
                "token_types": torch.tensor(token_types, dtype=torch.long).unsqueeze(0),
                "images": image_inputs,
            }

        output: AgentLoopOutput = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=response_mask[: self.response_length],
            response_logprobs=response_logprobs[: self.response_length] if response_logprobs else None,
            routed_experts=(
                output.routed_experts[: len(prompt_ids) + self.response_length]
                if output.routed_experts is not None
                else None
            ),
            multi_modal_data=multi_modal_data,
            multi_modal_inputs=multi_modal_inputs,
            mm_processor_kwargs=mm_processor_kwargs,
            mm_processor_output=mm_processor_output,
            num_turns=2,
            metrics=metrics,
            extra_fields=output.extra_fields,
        )

        # keeping the schema consistent with tool_agent_loop
        output.extra_fields.update({"turn_scores": [], "tool_rewards": []})

        return output
