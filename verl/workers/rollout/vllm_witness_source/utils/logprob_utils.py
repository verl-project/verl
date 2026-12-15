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
"""vLLM FlatLogprobs extraction and top-k logprob validation helpers."""

import logging
import os

import numpy as np

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def extract_sampled_logprobs(logprobs) -> list[float]:
    """Sampled-token log-prob per generated token.

    ``logprobs`` is a vLLM ``FlatLogprobs`` (``SamplingParams(flat_logprobs=True)``), whose row per position starts
    with the sampled token. Reading that first entry gives ``logprobs[i][token_ids[i]].logprob`` without rebuilding a
    Logprob dict per position, which indexing ``FlatLogprobs`` would do.
    """
    return [logprobs.logprobs[start] for start in logprobs.start_indices]


def extract_response_topk_logprobs(logprobs, k: int) -> tuple[list[float], np.ndarray, np.ndarray]:
    """Sampled-token log-probs and the sampler top-k head per generated token.

    ``logprobs`` is a vLLM ``FlatLogprobs`` (``SamplingParams(flat_logprobs=True)``), which stores
    ``[sampled, top-1, ..., top-k]`` for every position in flat lists. Reshaping them avoids
    rebuilding one Logprob dict per position on the server event loop, and numpy arrays avoid
    shipping millions of Python scalars through Ray.

    Returns:
        Tuple containing:
            sampled_log_probs: Sampled-token log-probs, length T.
            ids: Top-k token ids ordered by rank, shape (T, k), dtype int32.
            log_probs: Top-k log-probs matching ``ids``, shape (T, k), dtype float32.
    """
    if k <= 0:
        raise ValueError("the sampler head size must be positive")
    num_tokens, width = len(logprobs), k + 1
    if len(logprobs.token_ids) != num_tokens * width or len(logprobs.logprobs) != num_tokens * width:
        raise ValueError(f"expected {width} logprob entries per generated token, got {len(logprobs.token_ids)} total")
    # Checking only the total permits a short row and a long row to cancel out. Never invent
    # missing slots: an -inf slot proves a zero probability only when the provider returned it.
    if hasattr(logprobs, "start_indices") and hasattr(logprobs, "end_indices"):
        if logprobs.start_indices != list(range(0, num_tokens * width, width)) or logprobs.end_indices != list(
            range(width, (num_tokens + 1) * width, width)
        ):
            raise ValueError(f"expected {width} logprob entries per generated token with contiguous flat rows")
    ids = np.asarray(logprobs.token_ids, dtype=np.int32).reshape(num_tokens, width)
    log_probs = np.asarray(logprobs.logprobs, dtype=np.float32).reshape(num_tokens, width)
    head_ids, head_log_probs = ids[:, 1:], log_probs[:, 1:]
    if np.any(ids < 0) or np.any(np.isnan(log_probs)) or np.any(np.isposinf(log_probs)) or np.any(log_probs > 1e-6):
        raise ValueError("sampler top-k ids must be nonnegative and log-probs must be finite or -inf")
    if not np.all(np.isfinite(log_probs[:, 0])) or np.any(~np.isfinite(head_log_probs).any(-1)):
        raise ValueError("the sampled token and at least one head token must have finite log-probs")
    if np.any(head_log_probs[:, :-1] < head_log_probs[:, 1:]):
        raise ValueError("sampler top-k log-probs must be ordered by rank")
    sorted_ids = np.sort(head_ids, axis=-1)
    if np.any(sorted_ids[:, :-1] == sorted_ids[:, 1:]):
        raise ValueError("sampler top-k ids must be unique within each head")
    if np.any(np.exp(head_log_probs).sum(-1) > 1.0 + 1e-5):
        raise ValueError("sampler top-k head probability mass must not exceed one")
    rows, columns = np.nonzero(head_ids == ids[:, :1])
    if not np.allclose(head_log_probs[rows, columns], log_probs[rows, 0], atol=1e-6, rtol=1e-6):
        raise ValueError("sampled-token log-probs must match the corresponding sampler head entries")
    return log_probs[:, 0].tolist(), ids[:, 1:].copy(), log_probs[:, 1:].copy()


def validate_topk_logprob_request(sampling_params) -> None:
    """Require a global top-k request before using provider -inf as support evidence.

    vLLM's custom-token logprob path replaces the ranked head with requested ids and may pad
    missing records with -inf. Its FlatLogprobs rank labels alone cannot distinguish it.
    """
    if sampling_params.logprobs:
        if getattr(sampling_params, "logprob_token_ids", None) is not None:
            raise ValueError("rollout.topk_log_probs requires the global top-k head, not custom logprob_token_ids")
        if sampling_params.temperature == 0:
            raise ValueError(
                "rollout.topk_log_probs requires stochastic sampling with temperature > 0; "
                "greedy processed log-probs are not the sampling distribution"
            )


def warn_topk_logprob_budget(sampling_params, warned_signatures: set[tuple]) -> None:
    """Warn once per effective request profile when the recorded head is below sampling top-k.

    This is a record-budget diagnostic, not evidence about support. Top-p/min-p may still
    shrink the actual support enough to fit, in which case provider coverage stays complete.
    """
    if (
        sampling_params.logprobs is None
        or sampling_params.logprobs <= 0
        or sampling_params.top_k <= sampling_params.logprobs
    ):
        return
    signature = (
        sampling_params.temperature,
        sampling_params.top_p,
        sampling_params.top_k,
        sampling_params.min_p,
        sampling_params.logprobs,
    )
    if signature not in warned_signatures:
        logger.warning(
            "The recorded head size %s is smaller than the effective sampling top_k=%s; "
            "increase rollout.topk_log_probs to record more sampler tokens. "
            "Actual support may still fit after top_p/min_p truncation. "
            "Effective request: temperature=%s, top_p=%s, min_p=%s.",
            sampling_params.logprobs,
            sampling_params.top_k,
            sampling_params.temperature,
            sampling_params.top_p,
            sampling_params.min_p,
        )
        warned_signatures.add(signature)


def extract_response_topk_logprobs_with_coverage(
    logprobs, k: int, vocab_size: int | None = None
) -> tuple[list[float], np.ndarray, np.ndarray, np.ndarray]:
    """Extract a global ranked top-k head and evidence that its support is complete.

    Call only for the provider's global top-k, never custom ``logprob_token_ids``: that path
    can use -inf for missing-record padding. Real vLLM FlatLogprobs offsets and ranks are
    checked, so a short record cannot be mistaken for zero-probability slots. Without this
    provider layout the evidence is unknown (False), including legacy records.

    A returned -inf in a global top-k proves that every omitted token also has probability
    zero. Recording the entire model vocabulary also proves completeness. An all-finite
    partial head remains unknown even if its probability mass rounds to one. Returns the
    usual sampled log-probs, ids and head log-probs, plus a bool array of shape (T,).
    """
    sampled, ids, head_log_probs = extract_response_topk_logprobs(logprobs, k)
    complete = np.zeros(len(sampled), dtype=np.bool_)
    sampled_ids = np.asarray(logprobs.token_ids[:: k + 1], dtype=np.int32)
    if vocab_size is not None:
        if vocab_size <= 0 or np.any(ids >= vocab_size) or np.any(sampled_ids >= vocab_size):
            raise ValueError("sampler top-k ids and sampled ids must lie within the model vocabulary")
    if not all(hasattr(logprobs, key) for key in ("start_indices", "end_indices", "ranks")):
        return sampled, ids, head_log_probs, complete
    ranks = np.asarray(logprobs.ranks).reshape(len(sampled), k + 1)
    if not np.all(ranks[:, 1:] == np.arange(1, k + 1)):
        raise ValueError("sampler top-k entries must have consecutive provider ranks 1..k")
    if k == vocab_size:
        complete[:] = True
    complete |= np.isneginf(head_log_probs).any(-1)
    sampled_in_head = ((ids == sampled_ids[:, None]) & np.isfinite(head_log_probs)).any(-1)
    if np.any(complete & ~sampled_in_head):
        raise ValueError("a complete sampler head must contain the sampled token with finite log-prob")
    if not np.allclose(np.exp(head_log_probs[complete]).sum(-1), 1.0, atol=1e-5, rtol=0):
        raise ValueError("a complete sampler head must have unit probability mass")
    return sampled, ids, head_log_probs, complete
