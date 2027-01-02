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

from verl.utils.tokenizer import collapse_vision_tokens, get_processor_token_id, uses_vision_token_expansion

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


def dedup_image_tokens(
    prompt_ids: list[int], processor, *, preserve_image_boundaries: bool = False, image_count: int | None = None
) -> list[int]:
    """Compact image placeholders before the inference engine expands them.

    SGLang expands image tokens in place and needs Gemma4's surrounding BOI/EOI tokens.
    M3 uses image_count to validate vLLM requests. Other callers leave M3 inputs untouched.
    For example,
    ```
    Qwen2-VL, Qwen2.5-VL, Qwen3-VL and GLM-5.3-Flash (the same for <|video_pad|>):
    <|vision_start|><|image_pad|><|image_pad|>...<|image_pad|><|vision_end|>
    =>
    <|vision_start|><|image_pad|><|vision_end|>

    Gemma4 (default):
    <|image><|image|><|image|>...<|image|><image|>
    =>
    <|image|>

    DeepSeek-V4.1:
    <｜deepseek_image｜><｜deepseek_image｜>...<｜deepseek_image｜>
    =>
    <｜deepseek_image｜>
    Note: DeepSeek-V4.1 has no BOI/EOI boundary tokens, so collapsing consecutive
    runs works for single-image and token-separated multi-image prompts, but two
    back-to-back images with zero intervening tokens would merge into one
    placeholder.
    ```
    """
    match processor.__class__.__name__:
        case "Gemma4Processor":
            return _dedup_image_blocks(
                prompt_ids,
                get_processor_token_id(processor, "image"),
                get_processor_token_id(processor, "boi"),
                get_processor_token_id(processor, "eoi"),
                preserve_image_boundaries=preserve_image_boundaries,
            )
        case "MiniMaxM3VLProcessor" | "MiniMaxVLProcessor" if image_count is not None:
            image = get_processor_token_id(processor, "image")
            tokens = _dedup_image_blocks(
                prompt_ids,
                image,
                get_processor_token_id(processor, "vision_start"),
                get_processor_token_id(processor, "vision_end"),
                validate_blocks=True,
            )
            count = tokens.count(image)
            if count != image_count:
                raise ValueError(f"Prompt has {count} image placeholders but received {image_count} images")
            return tokens
        case "DeepseekV41Processor":
            tokens = collapse_vision_tokens(prompt_ids, processor)
            if image_count is not None:
                image = get_processor_token_id(processor, "image")
                count = tokens.count(image)
                if count != image_count:
                    raise ValueError(
                        f"Prompt has {count} image placeholders but received {image_count} images "
                        "(DeepSeek-V4.1 has no image boundary tokens, so adjacent images without "
                        "separating tokens cannot be collapsed by run-length deduplication)"
                    )
            return tokens
        case _ if uses_vision_token_expansion(processor):
            return collapse_vision_tokens(prompt_ids, processor)
        case _:
            if image_count:
                raise NotImplementedError(
                    f"dedup_image_tokens does not support processor {type(processor).__name__!r} "
                    f"for multimodal requests (received image_count={image_count}). "
                    "Add explicit placeholder deduplication to avoid silent double expansion in vLLM."
                )
            return prompt_ids


def _dedup_image_blocks(
    prompt_ids: list[int],
    image: int | None,
    start: int | None,
    end: int | None,
    *,
    validate_blocks: bool = False,
    preserve_image_boundaries: bool = False,
) -> list[int]:
    tokens = np.asarray(prompt_ids)
    is_image = tokens == image
    is_start = tokens == start
    is_end = tokens == end
    collapsible = is_image

    if validate_blocks:
        if None in (image, start, end) or len({image, start, end}) != 3:
            raise ValueError("Expected distinct image and vision boundary token IDs")
        starts, ends = np.flatnonzero(is_start), np.flatnonzero(is_end)
        if starts.size != ends.size:
            raise ValueError("Unmatched vision boundaries in image prompt")
        # Outside complete image blocks, each bare placeholder represents a separate image.
        collapsible = np.zeros_like(is_image)
        for left, right in zip(starts, ends, strict=True):
            interior = slice(left + 1, right)
            if right <= left + 1 or not is_image[interior].all():
                raise ValueError(f"Vision block at token {left} is malformed or contains an expanded video")
            collapsible[interior] = True

    keep = np.ones(len(tokens), dtype=bool)
    keep[1:] &= ~(collapsible[1:] & collapsible[:-1])
    if not preserve_image_boundaries:
        keep[:-1] &= ~(is_start[:-1] & is_image[1:])
        keep[1:] &= ~(is_end[1:] & is_image[:-1])
    return tokens[keep].tolist()


def validate_topk_token_ids(ids: np.ndarray, vocab_size: int | None = None) -> None:
    """Check provider token ids before narrowing them to int32."""
    if ids.size and (ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids > np.iinfo(np.int32).max)):
        raise ValueError("sampler top-k ids must be nonnegative int32 integers")
    if vocab_size is not None and (vocab_size <= 0 or np.any(ids >= vocab_size)):
        raise ValueError("sampler top-k ids and sampled ids must lie within the model vocabulary")


def validate_topk_logprobs(logprobs: np.ndarray) -> None:
    """Allow -inf for zero probability and a small rounding tolerance at zero."""
    if logprobs.dtype.kind not in "fiu" or np.any(np.isnan(logprobs)) or np.any(logprobs > 1e-6):
        raise ValueError("sampler top-k log-probs must be nonpositive and finite or -inf")


def validate_ranked_topk_rows(ids: np.ndarray, logprobs: np.ndarray, *, rank_atol: float = 0.0) -> None:
    """Check rank order and uniqueness along the last axis of validated arrays."""
    previous = logprobs[..., :-1]
    if rank_atol:
        previous = previous + rank_atol
    out_of_order = previous < logprobs[..., 1:]
    if np.any(out_of_order):
        max_inversion = float(np.max(logprobs[..., 1:][out_of_order] - logprobs[..., :-1][out_of_order]))
        raise ValueError(
            f"sampler top-k log-probs must be ordered by rank "
            f"(max_inversion={max_inversion:.3e}, rank_atol={rank_atol})"
        )
    sorted_ids = np.sort(ids, axis=-1)
    if np.any(sorted_ids[..., :-1] == sorted_ids[..., 1:]):
        raise ValueError("sampler top-k ids must be unique within each row")


def validate_topk_head_mass(
    mass: np.ndarray | np.floating, *, mass_atol: float = 1e-5, label: str = "sampler top-k head"
) -> None:
    """Check the mass computed in the provider's accumulation precision."""
    if np.any(mass > 1.0 + mass_atol):
        raise ValueError(f"{label} probability mass must not exceed one")


def validate_topk_unit_mass(
    mass: np.ndarray | np.floating, *, mass_atol: float = 1e-5, label: str = "a complete sampler head"
) -> None:
    """Require unit mass for a complete head or the provider's full support."""
    if not np.allclose(mass, 1.0, atol=mass_atol, rtol=0):
        raise ValueError(f"{label} must have unit probability mass")


def validate_topk_sampled_logprobs(
    ids: np.ndarray,
    logprobs: np.ndarray,
    sampled_ids: np.ndarray,
    sampled_logprobs: np.ndarray,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-6,
) -> None:
    """Check sampled log-probs for tokens also recorded in the head."""
    rows, columns = np.nonzero(ids == sampled_ids[:, None])
    if not np.allclose(logprobs[rows, columns], sampled_logprobs[rows], atol=atol, rtol=rtol):
        raise ValueError("sampled-token log-probs must match the corresponding sampler head entries")


def validate_complete_topk_head(
    ids: np.ndarray, logprobs: np.ndarray, sampled_ids: np.ndarray, mass: np.ndarray, *, mass_atol: float = 1e-5
) -> None:
    """Validate rows that the provider has identified as complete."""
    if not np.all(((ids == sampled_ids[:, None]) & np.isfinite(logprobs)).any(-1)):
        raise ValueError("a complete sampler head must contain the sampled token with finite log-prob")
    validate_topk_unit_mass(mass, mass_atol=mass_atol)


def warn_topk_logprob_budget(
    *, temperature: float, top_p: float, top_k: int, min_p: float, logprobs: int | None, warned_signatures: set[tuple]
) -> None:
    """Warn once per effective request profile when the recorded head is below sampling top-k.

    This is a record-budget diagnostic, not evidence about support. Top-p/min-p may still
    shrink the actual support enough to fit, in which case provider coverage stays complete.
    """
    if logprobs is None or logprobs <= 0 or top_k <= logprobs:
        return
    signature = (temperature, top_p, top_k, min_p, logprobs)
    if signature not in warned_signatures:
        logger.warning(
            "The recorded head size %s is smaller than the effective sampling top_k=%s; "
            "increase rollout.topk_log_probs to record more sampler tokens. "
            "Actual support may still fit after top_p/min_p truncation. "
            "Effective request: temperature=%s, top_p=%s, min_p=%s.",
            logprobs,
            top_k,
            temperature,
            top_p,
            min_p,
        )
        warned_signatures.add(signature)


def log_incomplete_topk_coverage(
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    logprobs: int | None,
    warned_signatures: set[tuple],
    target_logger: logging.Logger = logger,
) -> None:
    """Log incomplete support evidence once per effective request profile."""
    signature = (temperature, top_p, top_k, min_p, logprobs)
    if signature not in warned_signatures:
        target_logger.info(
            "The recorded top-k head does not prove complete sampling support for every token; "
            "score centering retains its head-plus-tail approximation for unknown rows. "
            "Effective request: temperature=%s, top_p=%s, top_k=%s, min_p=%s, logprobs=%s.",
            *signature,
        )
        warned_signatures.add(signature)
