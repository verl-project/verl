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
"""``min_global_steps`` is the weight version a trajectory *started* on.

A weight sync that keeps in-flight requests (instead of aborting them) can land while a request is
generating, so the ``global_steps`` a server returns is the version the request finished on. The
server reports the admission version as ``min_global_steps``; the fully async client must keep it
instead of overwriting it with the end version, or ``trajectory_spans`` and
``trajectory_staleness_worst`` under-count.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from omegaconf import OmegaConf

from verl.workers.rollout import llm_server
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient
from verl.workers.rollout.replica import TokenOutput


class FakeRolloutServer:
    """Returns one canned TokenOutput per call."""

    def __init__(self, outputs: list[TokenOutput]):
        self.outputs = list(outputs)

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        return self.outputs.pop(0)


def _output(stop_reason: str, token_ids: list[int] | None = None, **extra_fields: Any) -> TokenOutput:
    token_ids = [7] if token_ids is None else token_ids
    return TokenOutput(token_ids=token_ids, log_probs=None, stop_reason=stop_reason, extra_fields=extra_fields)


def _run(monkeypatch: pytest.MonkeyPatch, outputs: list[TokenOutput]) -> TokenOutput:
    fake = FakeRolloutServer(outputs)
    monkeypatch.setattr(llm_server.LLMServerClient, "generate", fake.generate)
    real_sleep = asyncio.sleep

    async def no_wait(_delay, *args, **kwargs):
        return await real_sleep(0, *args, **kwargs)

    monkeypatch.setattr(llm_server.asyncio, "sleep", no_wait)
    config = OmegaConf.create(
        {"actor_rollout_ref": {"rollout": {"name": "vllm"}}, "async_training": {"partial_rollout": True}}
    )
    client = FullyAsyncLLMServerClient(config=config, load_balancer_handle=None)
    return asyncio.run(client.generate(request_id="req-0", prompt_ids=[1, 2, 3], sampling_params={}))


def test_keeps_server_reported_start_version_when_weights_change_mid_request(monkeypatch):
    output = _run(monkeypatch, [_output("completed", global_steps=8, min_global_steps=7)])

    assert output.extra_fields["min_global_steps"] == 7
    assert output.extra_fields["max_global_steps"] == 8
    assert output.extra_fields["global_steps"] == 8


def test_start_version_is_the_minimum_over_attempts_with_tokens(monkeypatch):
    output = _run(
        monkeypatch,
        [
            _output("aborted", global_steps=7, min_global_steps=6),
            _output("completed", global_steps=9, min_global_steps=8),
        ],
    )

    assert output.extra_fields["min_global_steps"] == 6
    assert output.extra_fields["max_global_steps"] == 9


def test_zero_token_attempt_does_not_set_the_start_version(monkeypatch):
    """An attempt rejected before producing tokens (e.g. at a closed gate) does not count; the first attempt that
    produced tokens supplies the start version."""
    output = _run(
        monkeypatch,
        [
            _output("aborted", token_ids=[], global_steps=7, min_global_steps=7),
            _output("completed", global_steps=9, min_global_steps=8),
        ],
    )

    assert output.extra_fields["min_global_steps"] == 8
    assert output.extra_fields["max_global_steps"] == 9


def test_none_start_version_falls_back_to_global_steps(monkeypatch):
    """A server that reports min_global_steps as None (e.g. before the first weight sync) falls back to global_steps."""
    output = _run(monkeypatch, [_output("completed", global_steps=5, min_global_steps=None)])

    assert output.extra_fields["min_global_steps"] == 5
    assert output.extra_fields["max_global_steps"] == 5


def test_falls_back_to_global_steps_for_servers_without_a_start_version(monkeypatch):
    output = _run(monkeypatch, [_output("completed", global_steps=5)])

    assert output.extra_fields["min_global_steps"] == 5
    assert output.extra_fields["max_global_steps"] == 5
