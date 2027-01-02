# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from verl.workers.rollout.utils import (
    log_incomplete_topk_coverage,
    warn_topk_logprob_budget,
)
from verl.workers.rollout.vllm.utils.logprob_utils import (
    extract_response_topk_logprobs_with_coverage,
    validate_topk_logprob_request,
)


@dataclass
class _FlatLogprobs:
    token_ids: list[int]
    logprobs: list[float]
    start_indices: list[int]
    end_indices: list[int]
    ranks: list[int]

    def __len__(self):
        return len(self.start_indices)


def _flat(heads):
    k = len(heads[0])
    return _FlatLogprobs(
        token_ids=[token_id for _ in heads for token_id in [0, *range(k)]],
        logprobs=[value for head in heads for value in [head[0], *head]],
        start_indices=list(range(0, len(heads) * (k + 1), k + 1)),
        end_indices=list(range(k + 1, (len(heads) + 1) * (k + 1), k + 1)),
        ranks=[rank for _ in heads for rank in [1, *range(1, k + 1)]],
    )


def test_ranked_zero_slot_proves_coverage_without_probability_mass_heuristic():
    flat = _flat([[0.0, float("-inf"), float("-inf")], [-1e-8, -20.0, -30.0]])
    _, ids, log_probs, complete = extract_response_topk_logprobs_with_coverage(flat, k=3, vocab_size=11)

    assert complete.dtype == np.bool_ and complete.tolist() == [True, False]
    assert ids.shape == log_probs.shape == (2, 3)
    # The all-finite head rounds to unit mass in fp32 but still lacks proof about omitted tokens.
    assert np.exp(log_probs[1]).sum() == 1


def test_whole_model_vocabulary_proves_coverage_with_all_finite_slots():
    flat = _flat([np.log([0.7, 0.2, 0.1]).tolist()])
    _, _, _, complete = extract_response_topk_logprobs_with_coverage(flat, k=3, vocab_size=3)
    assert complete.tolist() == [True]


def test_legacy_layout_without_provider_evidence_stays_unknown():
    flat = SimpleNamespace(token_ids=[0, 0, 1], logprobs=[0.0, 0.0, float("-inf")])

    class Legacy:
        token_ids, logprobs = flat.token_ids, flat.logprobs

        def __len__(self):
            return 1

    _, _, _, complete = extract_response_topk_logprobs_with_coverage(Legacy(), k=2, vocab_size=2)
    assert complete.tolist() == [False]


def test_short_and_long_flat_rows_cannot_cancel_out_to_invent_zero_slots():
    flat = _flat([[0.0, float("-inf")], [0.0, float("-inf")]])
    flat.end_indices = [2, 6]
    flat.start_indices = [0, 2]
    with pytest.raises(ValueError, match="contiguous flat rows"):
        extract_response_topk_logprobs_with_coverage(flat, k=2)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), 1.0])
def test_invalid_provider_logprobs_are_rejected(bad_value):
    flat = _flat([[bad_value, float("-inf")]])
    with pytest.raises(ValueError, match="finite or -inf"):
        extract_response_topk_logprobs_with_coverage(flat, k=2)


def test_duplicate_global_head_ids_are_rejected():
    flat = _flat([[-0.2, -2.0]])
    flat.token_ids = [0, 0, 0]
    with pytest.raises(ValueError, match="unique"):
        extract_response_topk_logprobs_with_coverage(flat, k=2)


def test_individually_valid_logprobs_with_impossible_head_mass_are_rejected():
    flat = _flat([[-0.1, -0.2]])
    with pytest.raises(ValueError, match="mass must not exceed one"):
        extract_response_topk_logprobs_with_coverage(flat, k=2)


def test_sampled_logprob_must_match_a_recorded_head_entry():
    flat = _flat([[-0.1, -2.5]])
    flat.logprobs[0] = -1.0
    with pytest.raises(ValueError, match="match the corresponding"):
        extract_response_topk_logprobs_with_coverage(flat, k=2)


def test_complete_head_cannot_omit_a_sampled_token_with_positive_probability():
    flat = _flat([[0.0, float("-inf")]])
    flat.token_ids[0] = 3
    flat.logprobs[0] = -2.0
    with pytest.raises(ValueError, match="must contain the sampled token"):
        extract_response_topk_logprobs_with_coverage(flat, k=2, vocab_size=4)


def test_complete_evidence_with_nonunit_head_mass_is_corrupt_not_a_fallback():
    flat = _flat([[-0.5, float("-inf")]])
    with pytest.raises(ValueError, match="unit probability mass"):
        extract_response_topk_logprobs_with_coverage(flat, k=2)


def test_sampled_id_must_be_in_known_model_vocabulary_even_without_provider_layout():
    class Legacy:
        token_ids = [3, 0, 1]
        logprobs = [-2.0, -0.1, -2.5]

        def __len__(self):
            return 1

    with pytest.raises(ValueError, match="sampled ids must lie within"):
        extract_response_topk_logprobs_with_coverage(Legacy(), k=2, vocab_size=3)


def test_missing_ranked_slot_cannot_be_used_as_complete_evidence():
    flat = _flat([[0.0, float("-inf")]])
    flat.ranks[-1] = 0
    with pytest.raises(ValueError, match="consecutive provider ranks"):
        extract_response_topk_logprobs_with_coverage(flat, k=2)


def test_out_of_vocabulary_id_cannot_prove_whole_vocab_coverage():
    flat = _flat([[-0.2, -2.0]])
    flat.token_ids[-1] = 2
    with pytest.raises(ValueError, match="model vocabulary"):
        extract_response_topk_logprobs_with_coverage(flat, k=2, vocab_size=2)


def test_custom_token_logprobs_may_pad_missing_records_so_cannot_supply_global_head():
    # Even consecutive ranks and an -inf cannot prove support when ids were explicitly requested.
    params = SimpleNamespace(logprobs=3, logprob_token_ids=[0], temperature=1.0)
    with pytest.raises(ValueError, match="custom logprob_token_ids"):
        validate_topk_logprob_request(params)


def test_greedy_processed_logprobs_are_not_a_stochastic_sampling_head():
    with pytest.raises(ValueError, match="stochastic sampling"):
        validate_topk_logprob_request(SimpleNamespace(logprobs=3, logprob_token_ids=None, temperature=0.0))
    # Baselines and validation still request ordinary sampled-token log-probs without a head.
    validate_topk_logprob_request(SimpleNamespace(logprobs=0, logprob_token_ids=None, temperature=0.0))


def test_stochastic_full_head_request_is_accepted():
    validate_topk_logprob_request(SimpleNamespace(logprobs=3, logprob_token_ids=None, temperature=0.01))


def test_effective_request_budget_warning_is_once_per_profile_even_when_support_fits(caplog):
    params = dict(logprobs=2, top_k=8, top_p=0.2, min_p=0.05, temperature=0.7, warned_signatures=set())
    warn_topk_logprob_budget(**params)
    warn_topk_logprob_budget(**params)
    messages = [record.message for record in caplog.records if "effective sampling top_k" in record.message]
    assert len(messages) == 1
    assert "top_k=8" in messages[0] and "temperature=0.7" in messages[0] and "min_p=0.05" in messages[0]
    # Coverage is decided from returned records; the record-budget warning does not force fallback.
    _, _, _, complete = extract_response_topk_logprobs_with_coverage(_flat([[0.0, float("-inf")]]), k=2)
    assert complete.tolist() == [True]


@pytest.mark.parametrize("top_k,record_k", [(-1, 2), (0, 2), (2, 2), (1, 2), (8, 0)])
def test_no_record_budget_warning_when_head_is_not_below_enabled_sampling_top_k(caplog, top_k, record_k):
    warned = set()
    warn_topk_logprob_budget(
        temperature=1.0, top_p=0.9, top_k=top_k, min_p=0.0, logprobs=record_k, warned_signatures=warned
    )
    assert not warned
    assert not [record for record in caplog.records if "effective sampling top_k" in record.message]


def test_incomplete_coverage_logs_once_per_profile_to_provider_logger(caplog):
    provider_logger = logging.getLogger("test.rollout.provider")
    caplog.set_level(logging.INFO, logger=provider_logger.name)
    warned = set()
    for logprobs in (2, 2, 3):
        log_incomplete_topk_coverage(
            temperature=0.7,
            top_p=0.9,
            top_k=8,
            min_p=0.05,
            logprobs=logprobs,
            warned_signatures=warned,
            target_logger=provider_logger,
        )
    assert caplog.record_tuples == [
        (
            provider_logger.name,
            logging.INFO,
            "The recorded top-k head does not prove complete sampling support for every token; "
            "score centering retains its head-plus-tail approximation for unknown rows. "
            f"Effective request: temperature=0.7, top_p=0.9, top_k=8, min_p=0.05, logprobs={logprobs}.",
        )
        for logprobs in (2, 3)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_first", [False, True])
async def test_partial_rollout_resume_keeps_missing_coverage_unknown(monkeypatch, legacy_first):
    from verl.workers.rollout import llm_server
    from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient
    from verl.workers.rollout.replica import TokenOutput

    def segment(token_id, complete, reason):
        extra = {
            "response_topk_ids": np.array([[token_id, token_id + 1]], dtype=np.int32),
            "response_topk_log_probs": np.array([[-0.1, -2.0]], dtype=np.float32),
        }
        if complete:
            extra["response_support_complete"] = np.array([True], dtype=np.bool_)
        return TokenOutput(token_ids=[token_id], extra_fields=extra, stop_reason=reason)

    pending = iter([segment(11, not legacy_first, "aborted"), segment(13, legacy_first, "completed")])

    async def fake_generate(self, request_id, *, prompt_ids, **kwargs):
        return next(pending)

    async def no_wait(delay):
        return None

    monkeypatch.setattr(llm_server.LLMServerClient, "generate", fake_generate)
    monkeypatch.setattr(llm_server.asyncio, "sleep", no_wait)
    client = FullyAsyncLLMServerClient(config=SimpleNamespace(), load_balancer_handle=None)
    output = await client.generate(request_id="r0", prompt_ids=[1], sampling_params={})

    assert output.extra_fields["response_support_complete"].dtype == np.bool_
    assert output.extra_fields["response_support_complete"].tolist() == [not legacy_first, legacy_first]
    assert len(output.extra_fields["response_support_complete"]) == len(output.token_ids)


def test_synthetic_padding_support_evidence_matches_its_complete_dummy_heads():
    from verl.trainer.ppo.padding_utils import construct_minimal_padding_template

    source = {
        "rollout_topk_ids": torch.zeros(6, 3, dtype=torch.int32),
        "rollout_topk_log_probs": torch.zeros(6, 3),
        "rollout_support_complete": torch.zeros(6, dtype=torch.bool),
    }
    padded, _ = construct_minimal_padding_template(source, {}, eos_token_id=1)
    evidence = padded["rollout_support_complete"]
    assert evidence.shape == padded["input_ids"].shape and evidence.dtype == torch.bool
    assert evidence.all()
    assert padded["response_mask"].sum() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [None, 5])
async def test_resumed_topk_joins_once_per_field(monkeypatch, budget):
    from verl.workers.rollout import llm_server
    from verl.workers.rollout.replica import TokenOutput

    segments = [TokenOutput(token_ids=[1], stop_reason="abort")]
    for token in [2, 3, None, 4, 5, 6]:
        ids = np.array([] if token is None else [token], dtype=np.int32)
        extra = {"response_topk_ids": ids[:, None], "response_topk_log_probs": -ids[:, None].astype(np.float32)}
        if token != 3:
            extra["response_support_complete"] = np.ones(len(ids), dtype=np.bool_)
        segments.append(
            TokenOutput(
                token_ids=ids.tolist(), stop_reason="completed" if token == 6 else "aborted", extra_fields=extra
            )
        )
    pending = iter(segments)

    async def generate(*args, **kwargs):
        return next(pending)

    async def no_wait(delay):
        pass

    joins = []

    def join(chunks):
        joins.append(len(chunks))
        return np.concatenate(chunks)

    monkeypatch.setattr(llm_server.LLMServerClient, "generate", generate)
    monkeypatch.setattr(llm_server.asyncio, "sleep", no_wait)
    monkeypatch.setattr(llm_server, "np", SimpleNamespace(zeros=np.zeros, bool_=np.bool_, concatenate=join))
    client = llm_server.FullyAsyncLLMServerClient(config=SimpleNamespace())
    params = {} if budget is None else {"max_tokens": budget}
    result = await client.generate(request_id="req", prompt_ids=[0], sampling_params=params)

    expected = list(range(2, (budget or 6) + 1))
    assert result.token_ids == [1, *expected]
    assert result.stop_reason == ("length" if budget else "completed")
    fields = result.extra_fields
    assert fields["response_topk_ids"].tolist() == [[i] for i in expected]
    assert fields["response_topk_log_probs"].tolist() == [[-i] for i in expected]
    assert fields["response_support_complete"].tolist() == [False, True, False] + [True] * (len(expected) - 2)
    assert len(joins) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [[], [7]])
async def test_single_topk_result_preserves_empty_heads(monkeypatch, tokens):
    from verl.workers.rollout import llm_server
    from verl.workers.rollout.replica import TokenOutput

    ids = np.array([[7, 8]], dtype=np.int32)[: len(tokens)]
    scores = np.array([[-0.2, -1.7]], dtype=np.float32)[: len(tokens)]

    async def generate(*args, **kwargs):
        return TokenOutput(
            token_ids=tokens,
            stop_reason="completed",
            extra_fields={"response_topk_ids": ids, "response_topk_log_probs": scores},
        )

    monkeypatch.setattr(llm_server.LLMServerClient, "generate", generate)
    client = llm_server.FullyAsyncLLMServerClient(config=SimpleNamespace())
    result = await client.generate(request_id="req", prompt_ids=[0], sampling_params={})
    fields = result.extra_fields
    np.testing.assert_array_equal(fields["response_topk_ids"], ids, strict=True)
    np.testing.assert_array_equal(fields["response_topk_log_probs"], scores, strict=True)
    assert fields["response_support_complete"].tolist() == [False] * len(tokens)
