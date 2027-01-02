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
import base64
import io
import logging
import os
from typing import Any, Optional
from uuid import uuid4

import aiohttp
import numpy as np
import torch
from omegaconf import DictConfig
from torch.nn import functional as F

from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config import (
    DistillationConfig,
    DistillationLossConfig,
    DistillationTeacherModelConfig,
)
from verl.workers.rollout.llm_server import LLMServerClient

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def _get_teacher_sampling_params(
    teacher_model_config: DistillationTeacherModelConfig,
    distillation_loss_config: DistillationLossConfig,
) -> dict[str, Any]:
    """Get sampling parameters for teacher model when computing log probabilities for distillation."""
    # Temperature has no effect on prompt_logprobs: the teacher performs a forward pass over
    # existing tokens (no sampling). Always use temperature=1.0 regardless of the config value.
    # The default distillation.yaml copies the student rollout temperature via Hydra interpolation
    # (temperature: ${oc.select:actor_rollout_ref.rollout.temperature}), which causes a spurious
    # crash when rollout.temperature != 1.0.
    if teacher_model_config.inference.temperature != 1.0:
        logger.warning(
            "Teacher inference temperature is set to %.1f, but temperature has no effect "
            "on prompt_logprobs (forward pass only). Using temperature=1.0.",
            teacher_model_config.inference.temperature,
        )
    num_logprobs = distillation_loss_config.topk if distillation_loss_config.loss_settings.use_topk else 0
    # These params go to every teacher backend; set backend-only fields
    # (e.g. vLLM's `detokenize`) in that backend's server instead.
    return {
        "max_tokens": 1,
        "temperature": 1.0,
        "prompt_logprobs": num_logprobs,
    }


def _pad_teacher_outputs(
    teacher_ids: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    prompt_width: int,
    response_width: int,
    prompt_length: int,
    response_length: int,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO(wuxibin): remove padding and use tensordict.
    left_pad_size = prompt_width - prompt_length
    right_pad_size = response_width - response_length
    padding = (0, 0, left_pad_size, right_pad_size)
    return (
        F.pad(teacher_ids, padding, value=pad_token_id).unsqueeze(0),
        F.pad(teacher_logprobs, padding, value=0.0).unsqueeze(0),
    )


class AsyncTeacherLLMServerManager:
    """Teacher-specific async client used for distillation logprob computation."""

    def __init__(
        self,
        config: DictConfig,
        teacher_client: dict[str, LLMServerClient],
    ):
        self.distillation_config: DistillationConfig = omega_conf_to_dataclass(config.distillation)
        self.distillation_loss_config: DistillationLossConfig = self.distillation_config.distillation_loss
        self.teacher_key: str = self.distillation_config.teacher_key

        self.teacher_model_configs: dict[str, DistillationTeacherModelConfig] = self.distillation_config.teacher_models
        expected = set(self.teacher_model_configs)
        if set(teacher_client.keys()) != expected:
            raise ValueError(
                f"teacher client keys {sorted(teacher_client.keys())} "
                f"do not match teacher routing keys {sorted(expected)}."
            )
        self.teacher_client: dict[str, LLMServerClient] = teacher_client

    def _resolve_teacher_key(self, routing_key: Optional[str]) -> str:
        if len(self.teacher_model_configs) == 1:
            # Single-teacher path: route everything to the one teacher regardless of the sample's key.
            return next(iter(self.teacher_model_configs))
        if routing_key is None:
            raise ValueError(
                f"Routing key is required for multi-teacher distillation "
                f"(configured via distillation.teacher_key={self.teacher_key!r})."
            )
        if routing_key not in self.teacher_model_configs:
            raise ValueError(
                f"No teacher configured for routing key {routing_key!r}. "
                f"Configured teachers: {sorted(self.teacher_model_configs)}."
            )
        return routing_key

    async def compute_teacher_logprobs_single(
        self,
        sequence_ids: list[int],
        multi_modal_data: Optional[dict[str, Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        mm_processor_output: Optional[list[dict[str, Any]]] = None,
        routing_key: Optional[str] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute teacher log probabilities for a single unpadded sequence."""
        multi_modal_data = multi_modal_data or {}
        teacher_key = self._resolve_teacher_key(routing_key)
        teacher_model_config = self.teacher_model_configs[teacher_key]
        client = self.teacher_client[teacher_key]
        teacher_output = await client.generate(
            request_id=uuid4().hex,
            prompt_ids=sequence_ids,
            sampling_params=_get_teacher_sampling_params(teacher_model_config, self.distillation_loss_config),
            image_data=multi_modal_data.get("images"),
            video_data=multi_modal_data.get("videos"),
            audio_data=multi_modal_data.get("audios"),
            mm_processor_output=mm_processor_output,
            mm_processor_kwargs=mm_processor_kwargs,
        )
        # Shapes: # S, (1 or K), where S is the response length, K is either 1 or topk depending on
        # the distillation loss settings.
        teacher_ids = torch.tensor(teacher_output.extra_fields["prompt_ids"], dtype=torch.int32)
        teacher_logprobs = torch.tensor(teacher_output.extra_fields["prompt_logprobs"])
        assert teacher_ids.shape[0] == teacher_logprobs.shape[0] == len(sequence_ids)
        return teacher_ids, teacher_logprobs


class PerPositionTeacher:
    """Opt-in vLLM token-in/token-out adapter for live, response-aligned student top-k tensors.

    Pass a caller-owned session (including any auth and timeout) and the server root URL.
    Each unpadded sequence is a single prefill. vLLM handles chunking within the sequence.
    """

    def __init__(self, session: aiohttp.ClientSession, base_url: str, model: str, max_concurrency: int = 16):
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        self.session = session
        self.url = base_url.rstrip("/") + "/inference/v1/generate"
        self.model = model
        self.max_concurrency = max_concurrency

    async def _score(self, tokens: list[int], prompt_length: int, rows: torch.Tensor) -> torch.Tensor:
        payload = {
            "model": self.model,
            "token_ids": tokens,
            "sampling_params": {
                "max_tokens": 1,
                "prompt_logprobs": 0,
                # Causal row j predicts token start + j + 1.
                "prompt_logprob_start": prompt_length - 1,
                "prompt_logprob_token_ids": rows.tolist(),
            },
        }
        hint = (
            "Per-position candidate_ids require vLLM #56984 (nested prompt_logprob_token_ids). "
            "Check the token-in/token-out endpoint and --max-logprobs >= K."
        )
        async with self.session.post(self.url, json=payload) as response:
            if response.status in (400, 404, 422):
                raise RuntimeError(f"HTTP {response.status}: {hint} {(await response.text())[:512]}")
            response.raise_for_status()
            data = await response.json()
        if not isinstance(data, dict) or not isinstance(data.get("prompt_token_id_logprobs"), str):
            raise RuntimeError(f"Missing prompt_token_id_logprobs. {hint}")
        try:
            raw = base64.b64decode(data["prompt_token_id_logprobs"], validate=True)
            scores = np.lib.format.read_array(io.BytesIO(raw), allow_pickle=False)
        except (ValueError, EOFError, OSError) as exc:
            raise ValueError("Invalid base64 NPY prompt_token_id_logprobs") from exc
        if scores.dtype != np.float32 or scores.shape != tuple(rows.shape):
            raise ValueError(f"Expected float32 scores {tuple(rows.shape)}, got {scores.dtype} {scores.shape}")
        return torch.from_numpy(scores)

    async def reverse_kl(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_mask: torch.Tensor,
        student_topk_ids: torch.Tensor,
        student_topk_logprobs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return masked loss [B,T] and teacher scores [B,T,K] in student order.

        input_ids and attention_mask cover [prompt | response]. The last T slots are
        response-aligned. Masked tool tokens remain in the context, unlike padding.
        Supply differentiable student values for training, e.g. log_probs.topk(k).
        """
        from verl.trainer.distillation.losses import student_topk_per_pos_reverse_kl

        if student_topk_ids.ndim != 3 or student_topk_ids.shape != student_topk_logprobs.shape:
            raise ValueError("Expected matching student top-k ids and logprobs [B, T, K]")
        batch, width, k = student_topk_ids.shape
        if not k or student_topk_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected int32 or int64 candidate IDs with K > 0")
        if input_ids.ndim != 2 or input_ids.shape != attention_mask.shape or input_ids.size(0) != batch:
            raise ValueError("Expected input_ids and attention_mask [B, P+T]")
        prefix = input_ids.size(1) - width
        if prefix < 1 or response_mask.shape != (batch, width):
            raise ValueError("Expected a prompt prefix and response_mask [B, T]")

        if input_ids.dtype not in (torch.int32, torch.int64) or not student_topk_logprobs.is_floating_point():
            raise ValueError("Expected integer input_ids and floating-point student logprobs")
        tokens = input_ids.cpu()
        attention = attention_mask.cpu().bool()
        active = response_mask.cpu().bool()
        if (active & ~attention[:, prefix:]).any():
            raise ValueError("Response mask selects padding")
        ids = student_topk_ids.cpu()
        selected = ids[active]
        if (selected < 0).any() or (selected.sort(-1).values.diff(dim=-1) == 0).any():
            raise ValueError("Active candidate IDs must be nonnegative and unique within each row")
        teacher = torch.zeros(ids.shape, dtype=torch.float32, device="cpu")

        async def score_sample(i: int):
            if not active[i].any():
                return
            prompt_length = int(attention[i, :prefix].sum())
            if not prompt_length:
                raise ValueError("Scoring requires at least one unpadded prompt token")
            keep = attention[i, prefix:]
            valid = active[i, keep]
            rows = ids[i, keep].masked_fill(~valid[:, None], -1)
            scores = await self._score(tokens[i, attention[i]].tolist(), prompt_length, rows)
            if not scores[valid].isfinite().all():
                raise ValueError("Non-finite teacher scores on active candidate IDs")
            teacher[i, active[i]] = scores[valid]

        for start in range(0, batch, self.max_concurrency):
            indices = range(start, min(start + self.max_concurrency, batch))
            results = await asyncio.gather(*(score_sample(i) for i in indices), return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        teacher = teacher.to(student_topk_logprobs.device)
        return student_topk_per_pos_reverse_kl(student_topk_logprobs, teacher, response_mask), teacher
