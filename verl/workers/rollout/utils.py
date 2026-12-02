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


def dedup_image_tokens(prompt_ids: list[int], processor):
    """Deduplicate image tokens in prompt_ids, since vLLM will expand each image placeholder by image_data.
    For example,
    ```
    Qwen2-VL, Qwen2.5-VL and Qwen3-VL (the same for <|video_pad|>):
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
        case "Qwen2VLProcessor" | "Qwen2_5_VLProcessor" | "Qwen3VLProcessor":
            prompt_ids = np.array(prompt_ids)
            mask = np.ones(len(prompt_ids), dtype=bool)
            is_value = (prompt_ids == processor.image_token_id) | (prompt_ids == processor.video_token_id)
            mask[1:] &= ~(is_value[1:] & is_value[:-1])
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


def get_vision_placeholder_token_ids(processor) -> list[int]:
    """Vision placeholder token ids the policy must never sample.

    An `<|image_pad|>` or `<|video_pad|>` token only means something when a real image or video
    sits behind it: the k-th run of placeholders pairs with the k-th row of `image_grid_thw` /
    `video_grid_thw`. Nothing stops the policy from sampling one anyway -- it is an ordinary entry
    of the vocabulary -- and then that pairing silently breaks. Every downstream consumer trusts
    it, so each one has its own way of dying: `get_rope_index` walks off the end of the grid
    iterator, and `merge_multimodal_embeddings` scatters into a mask that no longer matches the
    embedding count. Both take the whole training job down with them.

    A tool that returns an image is unaffected: that image arrives in the next turn's prompt, not
    in what the model generates.

    Returns an empty list for text-only models, leaving sampling untouched.
    """
    token_ids = []
    for modality in ("image", "video"):
        token_id = get_processor_token_id(processor, modality)
        if token_id is not None:
            token_ids.append(token_id)
    return token_ids
