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
"""Request metrics reach loggers without requiring an installed vLLM engine."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from verl.trainer.ppo.trainer_utils import compute_spec_decode_metrics
from verl.utils.logger.tracking import Tracking
from verl.workers.rollout import llm_server
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient
from verl.workers.rollout.replica import TokenOutput
from verl.workers.rollout.utils import extract_vllm_spec_decode_counters


def _native(drafts, histogram):
    return SimpleNamespace(
        outputs=[SimpleNamespace(spec_decode_metrics=SimpleNamespace(num_draft_tokens=drafts, histogram=histogram))]
    )


def _counters(drafts, accepts, verifies):
    return {
        "spec_num_draft_tokens": drafts,
        "spec_num_accepted_tokens": accepts,
        "spec_num_verify_steps": verifies,
    }


@pytest.mark.parametrize(
    "drafts,histogram,accepted,verifies",
    [(12, [1, 2, 0, 1], 5, 4), (9, [3, 0, 0, 0], 0, 3), (6, [0, 0, 2], 4, 2), (0, [], 0, 0)],
)
def test_native_histogram_counts_zero_acceptance_steps(drafts, histogram, accepted, verifies):
    assert extract_vllm_spec_decode_counters(_native(drafts, histogram)) == _counters(drafts, accepted, verifies)


def test_legacy_metrics_and_native_precedence():
    legacy = SimpleNamespace(num_draft_tokens=10, num_accepted_tokens=6, num_verify_steps=4)
    request = SimpleNamespace(metrics=SimpleNamespace(request_spec_decode_stats=legacy))
    assert extract_vllm_spec_decode_counters(request) == _counters(10, 6, 4)
    request.outputs = _native(12, [1, 2, 0, 1]).outputs
    assert extract_vllm_spec_decode_counters(request) == _counters(12, 5, 4)


@pytest.mark.parametrize(
    "request_output",
    [
        SimpleNamespace(),
        SimpleNamespace(outputs=[], metrics=None),
        SimpleNamespace(outputs=None, metrics=SimpleNamespace()),
        SimpleNamespace(outputs=[SimpleNamespace(spec_decode_metrics=None)]),
        _native(3, None),
        _native(None, [1]),
        SimpleNamespace(metrics=SimpleNamespace(request_spec_decode_stats=SimpleNamespace(num_draft_tokens=3))),
    ],
)
def test_missing_or_incomplete_statistics_are_not_fabricated(request_output):
    assert extract_vllm_spec_decode_counters(request_output) == {}


def test_incomplete_native_metrics_can_fall_back_to_complete_legacy_metrics():
    request = _native(3, None)
    request.metrics = SimpleNamespace(
        request_spec_decode_stats=SimpleNamespace(num_draft_tokens=3, num_accepted_tokens=2, num_verify_steps=1)
    )
    assert extract_vllm_spec_decode_counters(request) == _counters(3, 2, 1)


@pytest.fixture
def install_segments(monkeypatch):
    def install(segments):
        pending = iter(segments)

        async def generate(self, request_id, **kwargs):
            return next(pending)

        monkeypatch.setattr(llm_server.LLMServerClient, "generate", generate)

    real_sleep = asyncio.sleep

    async def no_wait(_delay):
        await real_sleep(0)

    monkeypatch.setattr(llm_server.asyncio, "sleep", no_wait)
    return install


async def _generate(install_segments, segments, *, sampling_params=None):
    install_segments(segments)
    client = FullyAsyncLLMServerClient(config=SimpleNamespace(), load_balancer_handle=None)
    return await client.generate(request_id="spec-metrics", prompt_ids=[1], sampling_params=sampling_params or {})


@pytest.mark.asyncio
@pytest.mark.parametrize("counts", [_counters(12, 5, 4), _counters(9, 0, 3), _counters(0, 0, 0)])
async def test_single_completed_request_keeps_counters(install_segments, counts):
    segment = TokenOutput(token_ids=[101], stop_reason="completed", extra_fields=counts.copy())
    output = await _generate(install_segments, [segment])
    assert {key: output.extra_fields[key] for key in counts} == counts
    assert segment.extra_fields == counts


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_index", [None, 0, 1, 2])
async def test_resume_sums_only_reported_segments(install_segments, missing_index):
    counts = [_counters(6, 2, 2), _counters(3, 0, 1), _counters(9, 6, 3)]
    segments = [
        TokenOutput(
            token_ids=[101 + index],
            stop_reason="completed" if index == 2 else "aborted",
            extra_fields={} if index == missing_index else count.copy(),
        )
        for index, count in enumerate(counts)
    ]
    output = await _generate(install_segments, segments)
    assert output.token_ids == [101, 102, 103]
    for key in counts[0]:
        expected = sum(count[key] for index, count in enumerate(counts) if index != missing_index)
        assert output.extra_fields[key] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True])
async def test_unreported_metrics_stay_absent(install_segments, resume):
    segments = [TokenOutput(token_ids=[101], stop_reason="completed")]
    if resume:
        segments.insert(0, TokenOutput(token_ids=[100], stop_reason="aborted"))
    output = await _generate(install_segments, segments)
    assert not any(key.startswith("spec_num_") for key in output.extra_fields)


@pytest.mark.asyncio
async def test_response_budget_exit_keeps_last_segment_counters(install_segments):
    counts = _counters(6, 2, 2)
    output = await _generate(
        install_segments,
        [TokenOutput(token_ids=[101, 102], stop_reason="aborted", extra_fields=counts)],
        sampling_params={"max_tokens": 2},
    )
    assert output.stop_reason == "length"
    assert {key: output.extra_fields[key] for key in counts} == counts


@pytest.mark.asyncio
async def test_native_metrics_reach_console_and_wandb(install_segments, monkeypatch, capsys):
    fake_wandb = Mock()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    output = await _generate(
        install_segments,
        [
            TokenOutput(
                token_ids=[101],
                stop_reason="completed",
                extra_fields=extract_vllm_spec_decode_counters(_native(12, [1, 2, 0, 1])),
            )
        ],
    )
    metrics = compute_spec_decode_metrics(
        [output.extra_fields["spec_num_draft_tokens"]],
        [output.extra_fields["spec_num_accepted_tokens"]],
        [output.extra_fields["spec_num_verify_steps"]],
    )
    tracker = Tracking("test", "spec-metrics", default_backend=["console", "wandb"])
    tracker.log(metrics, step=1)
    assert metrics == {"rollout/spec_accept_rate": 5 / 12, "rollout/spec_accept_length": 2.25}
    fake_wandb.log.assert_called_once_with(data=metrics, step=1)
    assert "rollout/spec_accept_rate" in capsys.readouterr().out
