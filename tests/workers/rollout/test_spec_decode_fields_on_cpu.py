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

from types import SimpleNamespace

import pytest

from verl.workers.rollout.utils import get_sglang_spec_decode_fields, get_vllm_spec_decode_fields

EXPECTED = {"spec_num_draft_tokens": 12, "spec_num_accepted_tokens": 7, "spec_num_verify_steps": 4}


@pytest.mark.parametrize(
    ("proposed", "accepted"),
    [
        ("spec_num_proposed_drafts", "spec_num_correct_drafts"),
        ("spec_proposed_drafts", "spec_accepted_drafts"),
        ("spec_draft_token_num", "spec_accept_token_num"),
    ],
)
def test_sglang_request_totals(proposed, accepted):
    assert get_sglang_spec_decode_fields({proposed: 12, accepted: 7, "spec_verify_ct": 4}) == EXPECTED


def test_sglang_zero_is_not_missing():
    meta = {
        "spec_num_proposed_drafts": 12,
        "spec_num_correct_drafts": 0,
        "spec_proposed_drafts": 9,
        "spec_accepted_drafts": 6,
        "spec_verify_ct": 4,
    }
    assert get_sglang_spec_decode_fields(meta) == {**EXPECTED, "spec_num_accepted_tokens": 0}


@pytest.mark.parametrize(
    "meta",
    [
        {},
        {"spec_verify_ct": 4},
        {"spec_num_proposed_drafts": 12, "spec_accepted_drafts": 7, "spec_verify_ct": 4},
        {"spec_num_proposed_drafts": 12, "spec_num_correct_drafts": 7},
    ],
)
def test_sglang_omit_incomplete_counters(meta):
    assert get_sglang_spec_decode_fields(meta) == {}


def test_vllm_prefer_sequence_metrics():
    stats = {"num_draft_tokens": 12, "num_accepted_draft_tokens": 7, "num_spec_steps": 4}
    output = SimpleNamespace(spec_decode_metrics=SimpleNamespace(to_dict=lambda: stats))
    legacy = SimpleNamespace(num_draft_tokens=6, num_accepted_tokens=1, num_verify_steps=2)
    result = SimpleNamespace(outputs=[output], metrics=SimpleNamespace(request_spec_decode_stats=legacy))
    assert get_vllm_spec_decode_fields(result) == EXPECTED


def test_vllm_request_metrics_fallback():
    legacy = SimpleNamespace(num_draft_tokens=12, num_accepted_tokens=7, num_verify_steps=4)
    result = SimpleNamespace(outputs=[SimpleNamespace()], metrics=SimpleNamespace(request_spec_decode_stats=legacy))
    assert get_vllm_spec_decode_fields(result) == EXPECTED


@pytest.mark.parametrize("metrics", [None, SimpleNamespace(to_dict=lambda: {"num_spec_steps": 4})])
def test_vllm_omit_incomplete_counters(metrics):
    result = SimpleNamespace(outputs=[SimpleNamespace(spec_decode_metrics=metrics)], metrics=None)
    assert get_vllm_spec_decode_fields(result) == {}
