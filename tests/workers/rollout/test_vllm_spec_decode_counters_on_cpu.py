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
from unittest.mock import AsyncMock

import pytest

from verl.workers.rollout import llm_server
from verl.workers.rollout.replica import TokenOutput
from verl.workers.rollout.vllm.utils.spec_decode import extract_spec_decode_counters


def _counts(drafts, accepts, verifies):
    return {"spec_num_draft_tokens": drafts, "spec_num_accepted_tokens": accepts, "spec_num_verify_steps": verifies}


@pytest.mark.parametrize(
    "native",
    [
        SimpleNamespace(num_draft_tokens=12, histogram=[1, 2, 0, 1]),
        {"num_draft_tokens": 12, "num_accepted_draft_tokens": 5, "num_spec_steps": 4},
    ],
)
def test_native_then_legacy_then_missing(native):
    legacy = SimpleNamespace(num_draft_tokens=3, num_accepted_tokens=0, num_verify_steps=1)
    completion = SimpleNamespace(spec_decode_metrics=native)
    output = SimpleNamespace(outputs=[completion], metrics=SimpleNamespace(request_spec_decode_stats=legacy))
    assert extract_spec_decode_counters(output) == _counts(12, 5, 4)
    completion.spec_decode_metrics = None
    assert extract_spec_decode_counters(output) == _counts(3, 0, 1)
    output.metrics = None
    assert extract_spec_decode_counters(output) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first,last,expected",
    [
        (_counts(6, 2, 2), _counts(3, 0, 1), _counts(9, 2, 3)),
        ({}, _counts(3, 0, 1), _counts(3, 0, 1)),
        ({}, {}, {}),
    ],
)
async def test_resume_keeps_reported_counters_at_token_limit(monkeypatch, first, last, expected):
    segments = [TokenOutput(token_ids=[1], stop_reason="aborted", extra_fields=x) for x in (first, last)]
    monkeypatch.setattr(llm_server.LLMServerClient, "generate", AsyncMock(side_effect=segments))
    monkeypatch.setattr(llm_server.asyncio, "sleep", AsyncMock())
    client = llm_server.FullyAsyncLLMServerClient(config=SimpleNamespace())
    output = await client.generate(request_id="test", prompt_ids=[0], sampling_params={"max_tokens": 2})
    assert output.stop_reason == "length"
    assert {k: v for k, v in output.extra_fields.items() if k.startswith("spec_num_")} == expected
