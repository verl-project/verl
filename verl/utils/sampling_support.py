# Copyright 2026 Individual Contributor: Xiaoyuan Wang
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
"""Sampling support of rollout tokens ("Keep Sampling Mask", ``rollout.keep_sampling_mask``).

With top-k, top-p or min-p, vLLM samples every token from the set of tokens that survive the
truncation, its sampling support S_t, and reports ``processed_logprobs`` normalized over S_t. The
trainer normalizes over the whole vocabulary, so ``old_log_prob - rollout_log_prob`` equals
``log pi(S_t)`` at every token even with identical weights. vLLM >= 0.28 returns S_t
(``return_sampling_mask``); this module carries it from the rollout to the trainer and computes the
trainer's log-probs over it, so both sides score the same distribution.

A support travels as a CSR pair of int32 arrays: ``ids`` holds the token ids of all supports one
after another and ``sizes`` holds the number of ids of each token. A size of 0 means "no support
recorded": that token keeps the full-vocabulary log-prob (prompt tokens, tool and other context
tokens, padding). In the trainer batch ``sizes`` spans the whole prompt+response sequence, one entry
per logits row: row ``t`` predicts token ``t + 1``, so response token ``r`` sits at row
``prompt_length - 1 + r``, as in ``verl.trainer.ppo.score_centering.pad_rollout_topk``.
"""

from typing import Optional

import numpy as np
import torch

# Extra fields of a rollout TokenOutput / AgentLoopOutput, one support per generated response token.
SUPPORT_IDS_FIELD = "sampling_support_ids"
SUPPORT_SIZES_FIELD = "sampling_support_sizes"

# Trainer batch fields; sizes are laid over the whole prompt+response sequence.
ROLLOUT_SUPPORT_IDS = "rollout_support_ids"
ROLLOUT_SUPPORT_SIZES = "rollout_support_sizes"


def prepare_sampling_support_request(sampling_params: dict) -> None:
    """Make a rollout request acceptable to a vLLM engine started with ``return_sampling_mask``.

    vLLM records the support only for stochastic requests whose size ``top_k`` bounds, and rejects
    every other request once the engine records supports. A greedy request (temperature 0, such as
    verl's default validation) is sent as top-1 sampling at temperature 1, which keeps only the most
    likely token and therefore draws the same token; its support is that one token. Any other
    request without ``top_k > 0`` is refused here with the configuration that fixes it.

    Args:
        sampling_params: Keyword arguments for ``vllm.SamplingParams``, modified in place.

    Raises:
        ValueError: If a stochastic request has no ``top_k > 0``.
    """
    temperature = sampling_params.get("temperature", 1.0)
    if temperature is not None and temperature <= 0:
        sampling_params.update(temperature=1.0, top_k=1, top_p=1.0, min_p=0.0)
        return
    top_k = sampling_params.get("top_k")
    if top_k is None or top_k <= 0:
        raise ValueError(
            "rollout.keep_sampling_mask needs top_k > 0 on every sampled request, because vLLM records the "
            f"sampling support only when top_k bounds its size; got top_k={top_k}. Set rollout.top_k (and "
            "rollout.val_kwargs.top_k for sampled validation) to a positive cap; for top-p or min-p sampling "
            "choose a cap the nucleus never reaches."
        )


def extract_sampling_support(
    sampling_mask: Optional[list[list[int]]], num_tokens: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pack vLLM's per-token sampling masks into a CSR support.

    Args:
        sampling_mask: ``CompletionOutput.sampling_mask.token_ids`` of vLLM, one list of kept token ids
            per generated token, or None when vLLM returned none. vLLM returns none for a request that
            ended before its first sampled token, such as one aborted while waiting.
        num_tokens: Number of generated tokens the masks must cover.

    Returns:
        Tuple containing:
            ids: Kept token ids of all tokens, concatenated, dtype int32.
            sizes: Number of kept ids per generated token, shape (num_tokens,), dtype int32.

    Raises:
        RuntimeError: If generated tokens have no masks, the masks do not cover every generated token, or a
            mask is empty.
    """
    if sampling_mask is None:
        if num_tokens == 0:
            return empty_sampling_support()
        raise RuntimeError(
            "rollout.keep_sampling_mask is on but vLLM returned no sampling mask; the engine must run with "
            "return_sampling_mask=True (vLLM >= 0.28)."
        )
    if len(sampling_mask) != num_tokens:
        raise RuntimeError(f"vLLM returned {len(sampling_mask)} sampling masks for {num_tokens} generated tokens.")
    sizes = np.fromiter((len(kept) for kept in sampling_mask), dtype=np.int32, count=num_tokens)
    if num_tokens and sizes.min() <= 0:
        raise RuntimeError("vLLM returned an empty sampling mask for a generated token.")
    ids = np.fromiter((token_id for kept in sampling_mask for token_id in kept), dtype=np.int32, count=int(sizes.sum()))
    return ids, sizes


def empty_sampling_support() -> tuple[np.ndarray, np.ndarray]:
    """Return a support that covers no tokens.

    Returns:
        Tuple of empty int32 ``ids`` and ``sizes`` arrays.
    """
    return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)


def concat_sampling_supports(*supports: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate CSR supports of consecutive token spans.

    Args:
        *supports: ``(ids, sizes)`` pairs in token order.

    Returns:
        The ``(ids, sizes)`` pair of the concatenated span, dtype int32.
    """
    if not supports:
        return empty_sampling_support()
    ids = np.concatenate([np.asarray(ids, dtype=np.int32) for ids, _ in supports])
    sizes = np.concatenate([np.asarray(sizes, dtype=np.int32) for _, sizes in supports])
    return ids, sizes


def truncate_sampling_support(support: tuple[np.ndarray, np.ndarray], num_tokens: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep the supports of the first ``num_tokens`` tokens.

    Args:
        support: ``(ids, sizes)`` pair.
        num_tokens: Number of leading tokens to keep, at least 0.

    Returns:
        The truncated ``(ids, sizes)`` pair.
    """
    ids, sizes = support
    sizes = np.asarray(sizes, dtype=np.int32)[: max(num_tokens, 0)]
    return np.asarray(ids, dtype=np.int32)[: int(sizes.sum())], sizes


def align_sampling_support(
    merge_result,
    support: Optional[tuple[np.ndarray, np.ndarray]],
    assistant_support: Optional[tuple[np.ndarray, np.ndarray]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a Continuous Token merge to the response supports, like ``align_response_metadata``.

    Supports of trimmed prefix tokens are dropped, inserted boundary tokens and appended context
    tokens get no support (size 0), and appended assistant tokens get their sampling supports.

    Args:
        merge_result: The ``verl.utils.tokenizer.continuous_token.MergeResult`` of the merge.
        support: Supports of the response tokens before the merge, or None for no tokens yet.
        assistant_support: Supports of the appended assistant tokens; required for an assistant merge.

    Returns:
        The ``(ids, sizes)`` pair aligned with the merged response tokens.

    Raises:
        ValueError: If an assistant merge has no matching ``assistant_support``.
    """
    ids, sizes = support if support is not None else empty_sampling_support()
    ids, sizes = np.asarray(ids, dtype=np.int32), np.asarray(sizes, dtype=np.int32)
    removed = merge_result.removed_prefix_token_count
    if removed:
        ids, sizes = truncate_sampling_support((ids, sizes), len(sizes) - removed)
    parts = [(ids, sizes), (np.zeros(0, dtype=np.int32), np.zeros(len(merge_result.inserted_token_ids), np.int32))]
    if merge_result.kind == "assistant":
        if assistant_support is None or len(assistant_support[1]) != merge_result.appended_token_count:
            got = None if assistant_support is None else len(assistant_support[1])
            raise ValueError(
                f"assistant sampling supports must cover the {merge_result.appended_token_count} appended "
                f"assistant tokens, got {got}"
            )
        parts.append(assistant_support)
    elif merge_result.kind == "context":
        parts.append((np.zeros(0, dtype=np.int32), np.zeros(merge_result.appended_token_count, dtype=np.int32)))
    else:
        raise ValueError(f"Unknown Continuous Token merge kind: {merge_result.kind!r}")
    return concat_sampling_supports(*parts)


def layout_sampling_support(
    support_ids,
    support_sizes,
    responses: torch.Tensor,
    response_mask: torch.Tensor,
    prompt_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Check the response supports and lay them over the prompt+response logits rows.

    Args:
        support_ids: Kept token ids of all response tokens, concatenated, array-like of ints.
        support_sizes: Number of kept ids per response token, shape (R,), array-like of ints.
        responses: Response token ids, shape (R,).
        response_mask: Response mask, shape (R,), 1 for model-generated tokens.
        prompt_length: Number of prompt tokens.

    Returns:
        Tuple containing:
            ids: The support ids unchanged, dtype int32.
            sizes: Support size per logits row, shape (prompt_length + R,), dtype int32; response token
                ``r`` sits at row ``prompt_length - 1 + r``, every other row is 0.

    Raises:
        ValueError: If the supports do not cover exactly the response, a generated token has no
            support, a support repeats or holds a negative id, or a token lies outside its support.
    """
    ids = np.asarray(support_ids, dtype=np.int64).reshape(-1)
    sizes = np.asarray(support_sizes, dtype=np.int64).reshape(-1)
    tokens = responses.detach().cpu().numpy().astype(np.int64).reshape(-1)
    generated = response_mask.detach().cpu().numpy().reshape(-1) != 0
    if len(sizes) != len(tokens):
        raise ValueError(
            f"sampling supports cover {len(sizes)} tokens, but the response has {len(tokens)}; an agent loop "
            "that edits the response must align the supports with it (see align_sampling_support)."
        )
    if (sizes < 0).any() or int(sizes.sum()) != len(ids):
        raise ValueError(f"sampling support sizes sum to {int(sizes.sum())}, but there are {len(ids)} support ids")
    if (sizes[generated] == 0).any():
        raise ValueError("every generated response token needs its sampling support")
    if len(ids):
        if ids.min() < 0:
            raise ValueError("sampling support ids must be non-negative")
        rows = np.repeat(np.arange(len(sizes)), sizes)
        width = int(max(ids.max(), tokens.max())) + 1
        keys = rows * width + ids
        if len(np.unique(keys)) != len(keys):
            raise ValueError("a sampling support repeats a token id")
        has_support = sizes > 0
        token_keys = np.arange(len(sizes))[has_support] * width + tokens[has_support]
        if not np.isin(token_keys, keys).all():
            raise ValueError("a response token lies outside its recorded sampling support")
    full_sizes = torch.zeros(prompt_length + len(sizes), dtype=torch.int32)
    full_sizes[prompt_length - 1 : prompt_length - 1 + len(sizes)] = torch.from_numpy(sizes.astype(np.int32))
    return torch.from_numpy(ids.astype(np.int32)), full_sizes


def sampling_support_rows(support_ids: torch.Tensor, support_sizes: torch.Tensor) -> torch.Tensor:
    """Expand CSR supports into one row of token ids per logits row, padded with -1.

    Args:
        support_ids: Kept token ids of all rows, concatenated, shape (N,), any integer dtype.
        support_sizes: Support size per row, shape (num_rows,), any integer dtype.

    Returns:
        Token ids of shape (num_rows, K), dtype int64, where K is the largest size (at least 1); rows
        are padded with -1, and a row of size 0 is all -1.
    """
    sizes = support_sizes.reshape(-1).long()
    num_rows = sizes.numel()
    width = max(int(sizes.max()), 1) if num_rows else 1
    rows = torch.full((num_rows, width), -1, dtype=torch.long, device=sizes.device)
    ids = support_ids.reshape(-1).long()
    if ids.numel():
        row_index = torch.repeat_interleave(torch.arange(num_rows, device=sizes.device), sizes)
        starts = torch.cumsum(sizes, dim=0) - sizes
        col_index = torch.arange(ids.numel(), device=sizes.device) - starts[row_index]
        rows[row_index, col_index] = ids.to(sizes.device)
    return rows


def logprobs_over_sampling_support(
    logits: torch.Tensor,
    labels: torch.Tensor,
    support: torch.Tensor,
    full_log_probs: torch.Tensor,
    temperature: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Log-probs of ``labels`` under the softmax restricted to each row's sampling support.

    Rows with a support get ``z[label] - logsumexp(z[S])`` in float32, the gradient of the policy
    restricted to S; rows without one (all -1) keep ``full_log_probs``. Only the support columns are
    gathered, so the cost is O(rows * K) on top of the full-vocabulary pass that produced
    ``full_log_probs``.

    Args:
        logits: Logits of shape (n, V), any float dtype; already divided by the temperature unless
            ``temperature`` is given.
        labels: Target token ids of shape (n,); every label must lie in its row's support.
        support: Support token ids of shape (n, K), padded with -1.
        full_log_probs: Full-vocabulary log-probs of ``labels``, shape (n,), used for rows without a support.
        temperature: Per-row temperature of shape (n,) to divide float32 ``logits`` by, default None.

    Returns:
        Log-probs of shape (n,), dtype float32.
    """
    labels = labels.reshape(-1, 1).long()
    support = support.to(device=logits.device, dtype=torch.long)
    in_support = support >= 0
    has_support = in_support.any(dim=-1)
    # A row without a support gathers its own label in every slot, so its unselected value stays finite
    # and torch.where cannot pass a NaN gradient back to the logits.
    gather_ids = torch.where(in_support, support, labels)
    in_support = in_support | ~has_support.unsqueeze(-1)
    support_logits = logits.gather(-1, gather_ids).float()
    label_logits = logits.gather(-1, labels).float().squeeze(-1)
    if temperature is not None:
        temperature = temperature.reshape(-1).float()
        support_logits = support_logits / temperature.unsqueeze(-1)
        label_logits = label_logits / temperature
    support_logits = support_logits.masked_fill(~in_support, float("-inf"))
    support_log_probs = label_logits - torch.logsumexp(support_logits, dim=-1)
    return torch.where(has_support, support_log_probs, full_log_probs.float())
