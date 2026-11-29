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

import numpy as np
import pytest
import torch

from verl.utils.sampling_support import (
    align_sampling_support,
    concat_sampling_supports,
    extract_sampling_support,
    layout_sampling_support,
    logprobs_over_sampling_support,
    prepare_sampling_support_request,
    sampling_support_rows,
    truncate_sampling_support,
)
from verl.utils.tokenizer.continuous_token import MergeResult


def _csr(supports):
    sizes = np.array([len(s) for s in supports], dtype=np.int32)
    ids = np.array([t for s in supports for t in s], dtype=np.int32)
    return ids, sizes


def _vllm_top_k_top_p(logits: torch.Tensor, k: int, p: float) -> torch.Tensor:
    """Mirror of vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_top_p_pytorch on fp32 logits."""
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)
    kth = logits_sort.gather(1, torch.full((logits.shape[0], 1), logits.shape[1] - k))
    logits_sort = logits_sort.masked_fill(logits_sort < kth, float("-inf"))
    probs_sum = logits_sort.softmax(dim=-1).cumsum(dim=-1)
    top_p_mask = probs_sum <= 1 - p
    top_p_mask[:, -1] = False
    logits_sort = logits_sort.masked_fill(top_p_mask, float("-inf"))
    return torch.empty_like(logits).scatter_(-1, logits_idx, logits_sort)


def _support_oracle(logits, labels, support_sets, temperature=1.0):
    """log_softmax over each row's support of the temperature-scaled fp32 logits."""
    z = logits.float() / temperature
    masked = torch.full_like(z, float("-inf"))
    for row, ids in enumerate(support_sets):
        masked[row, ids] = z[row, ids]
    return torch.log_softmax(masked, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)


# --- rollout requests ---


def test_greedy_request_is_sent_as_top1_sampling():
    params = {"temperature": 0, "top_p": 0.9, "top_k": -1, "logprobs": 0}
    prepare_sampling_support_request(params)
    assert params == {"temperature": 1.0, "top_p": 1.0, "top_k": 1, "min_p": 0.0, "logprobs": 0}


def test_sampled_request_with_top_k_is_unchanged():
    params = {"temperature": 0.7, "top_p": 0.95, "top_k": 20}
    prepare_sampling_support_request(params)
    assert params == {"temperature": 0.7, "top_p": 0.95, "top_k": 20}


@pytest.mark.parametrize("params", [{"temperature": 1.0, "top_p": 0.8, "top_k": -1}, {"temperature": 1.0}])
def test_sampled_request_without_top_k_is_refused(params):
    with pytest.raises(ValueError, match="top_k > 0"):
        prepare_sampling_support_request(params)


# --- CSR supports ---


def test_extract_packs_vllm_masks_per_generated_token():
    ids, sizes = extract_sampling_support([[7, 3], [5], [1, 2, 9]], num_tokens=3)
    assert ids.dtype == sizes.dtype == np.int32
    assert ids.tolist() == [7, 3, 5, 1, 2, 9] and sizes.tolist() == [2, 1, 3]


@pytest.mark.parametrize(
    "mask, num_tokens, match",
    [(None, 2, "no sampling mask"), ([[1]], 2, "1 sampling masks for 2"), ([[1], []], 2, "empty sampling mask")],
)
def test_extract_rejects_missing_or_misaligned_masks(mask, num_tokens, match):
    with pytest.raises(RuntimeError, match=match):
        extract_sampling_support(mask, num_tokens)


def test_extract_gives_a_request_without_tokens_an_empty_support():
    # vLLM returns no sampling mask for a request that ended before its first sampled token (an abort)
    ids, sizes = extract_sampling_support(None, num_tokens=0)
    assert ids.dtype == sizes.dtype == np.int32 and ids.size == sizes.size == 0


def test_concat_and_truncate_keep_ids_aligned_with_sizes():
    support = concat_sampling_supports(_csr([[1, 2], [3]]), _csr([[4], [5, 6, 7]]))
    assert support[0].tolist() == [1, 2, 3, 4, 5, 6, 7] and support[1].tolist() == [2, 1, 1, 3]
    ids, sizes = truncate_sampling_support(support, 3)
    assert ids.tolist() == [1, 2, 3, 4] and sizes.tolist() == [2, 1, 1]
    ids, sizes = truncate_sampling_support(support, 0)
    assert ids.tolist() == [] and sizes.tolist() == []


def test_align_follows_continuous_token_edits_across_turns():
    # turn 1: two assistant tokens
    first = MergeResult(token_ids=[0] * 5, appended_token_count=2, kind="assistant")
    support = align_sampling_support(first, None, _csr([[11, 12], [13]]))
    assert support[1].tolist() == [2, 1]
    # tool response: the builder trims the last assistant token, inserts one boundary token, appends 3 context tokens
    context = MergeResult(
        token_ids=[0] * 8, appended_token_count=3, kind="context", inserted_token_ids=[99], removed_prefix_token_count=1
    )
    support = align_sampling_support(context, support)
    assert support[0].tolist() == [11, 12] and support[1].tolist() == [2, 0, 0, 0, 0]
    # turn 2: one assistant token
    second = MergeResult(token_ids=[0] * 9, appended_token_count=1, kind="assistant")
    support = align_sampling_support(second, support, _csr([[21, 22, 23]]))
    assert support[0].tolist() == [11, 12, 21, 22, 23] and support[1].tolist() == [2, 0, 0, 0, 0, 3]


def test_align_rejects_assistant_merge_without_matching_supports():
    merge = MergeResult(token_ids=[0] * 3, appended_token_count=2, kind="assistant")
    with pytest.raises(ValueError, match="cover the 2 appended"):
        align_sampling_support(merge, None, _csr([[1]]))
    with pytest.raises(ValueError, match="cover the 2 appended"):
        align_sampling_support(merge, None, None)


def test_layout_places_supports_on_the_rows_that_predict_response_tokens():
    ids, sizes = _csr([[4, 9], [], [6]])
    responses, response_mask = torch.tensor([4, 30, 6]), torch.tensor([1, 0, 1])
    out_ids, out_sizes = layout_sampling_support(ids, sizes, responses, response_mask, prompt_length=3)
    assert out_ids.dtype == out_sizes.dtype == torch.int32
    assert out_ids.tolist() == [4, 9, 6]
    # row P-1+r predicts response token r; prompt rows and the last row carry no support
    assert out_sizes.tolist() == [0, 0, 2, 0, 1, 0]


@pytest.mark.parametrize(
    "supports, responses, mask, match",
    [
        ([[4], [5]], [4, 5, 6], [1, 1, 1], "cover 2 tokens"),
        ([[4], []], [4, 5], [1, 1], "every generated response token"),
        ([[4, 4], [5]], [4, 5], [1, 1], "repeats"),
        ([[4], [-1, 5]], [4, 5], [1, 1], "non-negative"),
        ([[4], [6, 7]], [4, 5], [1, 1], "outside its recorded sampling support"),
    ],
)
def test_layout_rejects_supports_that_do_not_match_the_response(supports, responses, mask, match):
    ids, sizes = _csr(supports)
    with pytest.raises(ValueError, match=match):
        layout_sampling_support(ids, sizes, torch.tensor(responses), torch.tensor(mask), prompt_length=2)


def test_layout_rejects_sizes_that_do_not_sum_to_the_ids():
    with pytest.raises(ValueError, match="sum to 3"):
        layout_sampling_support(np.array([4, 5]), np.array([1, 2]), torch.tensor([4, 5]), torch.tensor([1, 1]), 2)


def test_rows_expand_csr_supports_with_minus_one_padding():
    rows = sampling_support_rows(torch.tensor([3, 1, 4, 1, 5], dtype=torch.int32), torch.tensor([0, 2, 0, 3, 0]))
    assert rows.dtype == torch.long
    assert rows.tolist() == [[-1, -1, -1], [3, 1, -1], [-1, -1, -1], [4, 1, 5], [-1, -1, -1]]
    empty = sampling_support_rows(torch.zeros(0, dtype=torch.int32), torch.zeros(4, dtype=torch.int32))
    assert empty.tolist() == [[-1]] * 4


# --- log-probs over the support ---


@pytest.mark.parametrize("temperature", [1.0, 0.6])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_support_log_probs_match_log_softmax_restricted_to_the_support_with_gradient(temperature, dtype):
    torch.manual_seed(0)
    n, vocab = 6, 23
    logits = (torch.randn(n, vocab) * 3).to(dtype).requires_grad_(True)
    supports = [[0, 5, 7], [2], [3, 4, 5, 6, 8, 9, 10], [1, 22], [11, 12, 13], [19, 20]]
    labels = torch.tensor([s[-1] for s in supports])
    support = sampling_support_rows(*map(torch.from_numpy, _csr(supports)))
    full = torch.log_softmax(logits.float() / temperature, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)

    scaled = logits / temperature if temperature != 1.0 else logits
    got = logprobs_over_sampling_support(scaled, labels, support, full_log_probs=full)
    got_t = logprobs_over_sampling_support(
        logits, labels, support, full_log_probs=full, temperature=torch.full((n,), temperature)
    )

    ref_logits = logits.detach().clone().requires_grad_(True)
    ref = _support_oracle(ref_logits, labels, supports, temperature)
    tol = dict(atol=2e-2, rtol=2e-2) if dtype == torch.bfloat16 and temperature != 1.0 else dict(atol=1e-5, rtol=1e-5)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, ref, **tol)
    torch.testing.assert_close(got_t, ref.detach(), atol=1e-5, rtol=1e-5)
    # a one-token support has log-prob 0 whatever the logits
    assert got_t[1].item() == 0.0

    weights = torch.randn(n)
    (got_t * weights).sum().backward()
    (ref * weights).sum().backward()
    # bf16 gradients are fp32 values rounded to bf16, which may round a near-tie the other way
    grad_tol = dict(atol=1e-3, rtol=1e-2) if dtype == torch.bfloat16 else dict(atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(logits.grad.float(), ref_logits.grad.float(), **grad_tol)
    # columns outside the support get no gradient
    outside = torch.ones(n, vocab, dtype=torch.bool)
    for row, ids in enumerate(supports):
        outside[row, ids] = False
    assert (logits.grad[outside] == 0).all()


def test_extra_minus_one_columns_do_not_change_the_result():
    torch.manual_seed(1)
    logits, labels = torch.randn(3, 11), torch.tensor([2, 5, 9])
    support = torch.tensor([[2, 3], [5, 6], [9, 1]])
    padded = torch.nn.functional.pad(support, (0, 4), value=-1)
    full = torch.log_softmax(logits, -1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(
        logprobs_over_sampling_support(logits, labels, support, full),
        logprobs_over_sampling_support(logits, labels, padded, full),
        atol=1e-7,
        rtol=0,
    )


def test_rows_without_support_keep_the_full_vocabulary_log_prob_and_a_finite_gradient():
    torch.manual_seed(2)
    logits = torch.randn(3, 9, requires_grad=True)
    labels = torch.tensor([1, 4, 7])
    support = torch.tensor([[-1, -1], [4, 0], [-1, -1]])
    full = torch.log_softmax(logits, -1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    got = logprobs_over_sampling_support(logits, labels, support, full)
    assert got[0] == full[0] and got[2] == full[2]
    torch.testing.assert_close(got[1], torch.log_softmax(logits[1, [4, 0]], -1)[0])
    got.sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_ties_follow_the_recorded_support_not_the_trainer_ranking():
    # tokens 1 and 2 tie; the sampler kept only token 2, so the trainer must normalize over {0, 2}
    logits = torch.tensor([[2.0, 1.0, 1.0, -3.0]])
    labels = torch.tensor([2])
    got = logprobs_over_sampling_support(logits, labels, torch.tensor([[0, 2]]), torch.zeros(1))
    torch.testing.assert_close(got, torch.log_softmax(torch.tensor([2.0, 1.0]), -1)[1:])


@pytest.mark.parametrize("top_k, top_p, temperature", [(20, 0.95, 1.0), (1024, 0.8, 1.0), (8, 1.0, 0.7)])
def test_support_log_probs_equal_vllm_processed_log_probs(top_k, top_p, temperature):
    # vLLM's processed_logprobs: log_softmax of the top-k/top-p filtered fp32 logits / temperature;
    # its sampling mask is the set of finite filtered logits.
    torch.manual_seed(3)
    n, vocab = 64, 2048
    logits = torch.randn(n, vocab) * 4
    processed = _vllm_top_k_top_p(logits / temperature, top_k, top_p)
    mask = torch.isfinite(processed)
    sampled = torch.multinomial(torch.softmax(processed, dim=-1), 1).squeeze(-1)
    vllm_log_probs = torch.log_softmax(processed, dim=-1).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

    ids, sizes = extract_sampling_support([row.nonzero().squeeze(-1).tolist() for row in mask], num_tokens=n)
    support = sampling_support_rows(torch.from_numpy(ids), torch.from_numpy(sizes))
    full = torch.log_softmax(logits / temperature, dim=-1).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
    got = logprobs_over_sampling_support(
        logits, sampled, support, full_log_probs=full, temperature=torch.full((n,), temperature)
    )

    torch.testing.assert_close(got, vllm_log_probs, atol=1e-5, rtol=1e-5)
    # the full-vocabulary log-prob verl used before is off by log pi(S) <= 0
    assert (full <= vllm_log_probs + 1e-6).all() and (full < vllm_log_probs - 1e-3).any()
