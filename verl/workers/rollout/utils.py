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
import asyncio
import logging
import os
from itertools import groupby, zip_longest

import numpy as np
import uvicorn
from fastapi import FastAPI

from verl.utils.tokenizer import get_processor_token_id

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def get_max_position_embeddings(hf_config) -> int:
    max_len = getattr(hf_config, "max_position_embeddings", None)
    if max_len is None:
        text_config = getattr(hf_config, "text_config", None)
        if text_config is not None:
            max_len = getattr(text_config, "max_position_embeddings", None)

    if max_len is None:
        raise ValueError("max_position_embeddings not found in HFModelConfig!")
    return int(max_len)


def get_node_visible_devices(worker_accelerator_ids: list[list[str]]) -> str:
    """Join the accelerator ids of one node's rollout workers into a visible-devices string.

    Each worker contributes its first accelerator id. Workers that hold no accelerator (e.g. on
    platforms where the inference engine opens the devices itself) contribute nothing; if none of the
    node's workers holds one, the result is an empty string.
    """
    num_with_ids = sum(1 for ids in worker_accelerator_ids if ids)
    if num_with_ids == 0:
        return ""
    if num_with_ids != len(worker_accelerator_ids):
        raise ValueError(
            "Either all or none of a node's rollout workers must hold an accelerator, got accelerator ids "
            f"{worker_accelerator_ids}"
        )
    return ",".join(str(ids[0]) for ids in worker_accelerator_ids)


class _UvicornServerAutoPort(uvicorn.Server):
    """Uvicorn Server that reports the system-assigned port when port=0."""

    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.actual_port: int | None = None
        self._startup_done: asyncio.Event = asyncio.Event()

    async def startup(self, sockets=None) -> None:
        try:
            await super().startup(sockets=sockets)
            if self.servers and self.config.port == 0:
                sock = self.servers[0].sockets[0]
                self.actual_port = sock.getsockname()[1]
            else:
                self.actual_port = self.config.port
        finally:
            self._startup_done.set()

    async def get_port(self) -> int | None:
        await self._startup_done.wait()
        return self.actual_port


async def run_uvicorn(app: FastAPI, server_args, server_address) -> tuple[int, asyncio.Task]:
    app.server_args = server_args
    config = uvicorn.Config(app, host=server_address, port=0, log_level="warning")
    server = _UvicornServerAutoPort(config)
    server_task = asyncio.create_task(server.serve())
    server_port = await server.get_port()
    if server_port is None:
        # server.startup() failed. await the task to re-raise exception from server.serve()
        await server_task

        # Fails on unexpected situation.
        raise RuntimeError("Unexpected: HTTP server started without reporting listened port")
    logger.info(f"HTTP server started on port {server_port}")
    return server_port, server_task


def routing_replay_prompts_match(
    actor_ids: list[int],
    rollout_ids: list[int],
    *,
    image_token_id: int | None = None,
    image_count: int = 0,
) -> bool:
    """Compare replay prompts, allowing V4.1 image expansion from a compact prompt only."""
    if actor_ids == rollout_ids:
        return True
    if image_token_id is None or image_count <= 0:
        return False
    compact, expanded = sorted((actor_ids, rollout_ids), key=len)
    if compact.count(image_token_id) != image_count:
        return False

    runs = zip_longest(groupby(compact), groupby(expanded), fillvalue=(None, ()))
    for (token, compact_run), (other_token, expanded_run) in runs:
        if token != other_token:
            return False
        compact_len = sum(1 for _ in compact_run)
        expanded_len = sum(1 for _ in expanded_run)
        if token == image_token_id:
            # A V4.1 image spans 2 + height * (width + 1) tokens, at least four per image.
            if expanded_len < 4 * compact_len:
                return False
        elif expanded_len != compact_len:
            return False
    return True


def validate_deepseek_v41_route_count(route_rows: int, model_prompt_tokens: int | None, generated_tokens: int) -> None:
    """Require routes to cover the rollout model's token order, including its expanded prompt."""
    if model_prompt_tokens is None:
        raise ValueError("DeepSeek-V4.1 routing replay requires the rollout model's prompt token count")
    sequence_length = model_prompt_tokens + generated_tokens
    if route_rows not in (sequence_length, sequence_length - 1):
        raise ValueError(
            "DeepSeek-V4.1 routing replay requires one route row per rollout token "
            f"(apart from the optional final row), got {route_rows} route rows for {sequence_length} tokens"
        )


def dedup_image_tokens(prompt_ids: list[int], processor):
    """Deduplicate image tokens in prompt_ids, since vLLM will expand each image placeholder by image_data.
    For example,
    ```
    Qwen2-VL, Qwen2.5-VL, Qwen3-VL and GLM-5.3-Flash (the same for <|video_pad|>):
    <|vision_start|><|image_pad|><|image_pad|>...<|image_pad|><|vision_end|>
    =>
    <|vision_start|><|image_pad|><|vision_end|>

    Gemma4:
    <|image><|image|><|image|>...<|image|><image|>
    =>
    <|image|>
    ```
    """
    match processor.__class__.__name__:
        case "Qwen2VLProcessor" | "Qwen2_5_VLProcessor" | "Qwen3VLProcessor" | "Glm5NextProcessor":
            prompt_ids = np.array(prompt_ids)
            mask = np.ones(len(prompt_ids), dtype=bool)
            is_value = (prompt_ids == processor.image_token_id) | (prompt_ids == processor.video_token_id)
            mask[1:] &= ~(is_value[1:] & (prompt_ids[1:] == prompt_ids[:-1]))
            return prompt_ids[mask].tolist()
        case "Gemma4Processor":
            prompt_ids = np.array(prompt_ids)
            is_image = prompt_ids == get_processor_token_id(processor, "image")
            is_boi = prompt_ids == get_processor_token_id(processor, "boi")
            is_eoi = prompt_ids == get_processor_token_id(processor, "eoi")
            mask = np.ones(len(prompt_ids), dtype=bool)
            mask[1:] &= ~(is_image[1:] & is_image[:-1])
            mask[:-1] &= ~(is_boi[:-1] & is_image[1:])
            mask[1:] &= ~(is_eoi[1:] & is_image[:-1])
            return prompt_ids[mask].tolist()
        case _:
            return prompt_ids
