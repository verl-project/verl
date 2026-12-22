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
"""Priority of partial rollouts resumed after a weight-sync abort.

With ``rollout.prioritize_resumed_requests``, every attempt after the first one that produced tokens
carries ``min_global_steps - RESUMED_REQUEST_PRIORITY_OFFSET``: lower values are scheduled first, so
a resumed request goes ahead of requests that have not started, and older weights go first.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from verl.workers.config import RolloutConfig
from verl.workers.rollout import llm_server
from verl.workers.rollout.llm_server import (
    RESUMED_REQUEST_PRIORITY_OFFSET,
    FullyAsyncLLMServerClient,
    LLMServerClient,
)
from verl.workers.rollout.replica import TokenOutput


def _config(name: str = "sglang", prioritize: bool = True):
    return OmegaConf.create(
        {"actor_rollout_ref": {"rollout": {"name": name, "prioritize_resumed_requests": prioritize}}}
    )


def _install_segments(monkeypatch: pytest.MonkeyPatch, segments: list[TokenOutput]) -> list:
    """Script one upstream output per resume attempt; return the priority each attempt carried."""
    pending = iter(segments)
    priorities: list = []

    async def fake_generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        priorities.append(kwargs.get("priority"))
        return next(pending)

    # ``super().generate`` binds to the class, so the base class has to be patched.
    monkeypatch.setattr(llm_server.LLMServerClient, "generate", fake_generate)

    real_sleep = asyncio.sleep

    async def no_wait(_delay, *args, **kwargs):
        return await real_sleep(0, *args, **kwargs)

    # The resume loop backs off 1s between attempts; collapse it to keep the test fast.
    monkeypatch.setattr(llm_server.asyncio, "sleep", no_wait)
    return priorities


# Attempt 1 is aborted before it writes anything, attempt 2 writes under version 7, attempt 3 under 8.
SEGMENTS = [
    TokenOutput(token_ids=[], stop_reason="aborted", extra_fields={"global_steps": 6}),
    TokenOutput(token_ids=[101], stop_reason="aborted", extra_fields={"global_steps": 7}),
    TokenOutput(token_ids=[102], stop_reason="aborted", extra_fields={"global_steps": 8}),
    TokenOutput(token_ids=[103], stop_reason="completed", extra_fields={"global_steps": 9}),
]


@pytest.mark.asyncio
async def test_resumed_attempts_carry_the_oldest_weight_version(monkeypatch):
    priorities = _install_segments(monkeypatch, list(SEGMENTS))
    client = FullyAsyncLLMServerClient(config=_config(), load_balancer_handle=None)

    output = await client.generate(request_id="req-0", prompt_ids=[1], sampling_params={}, priority=5)

    resumed = 7 - RESUMED_REQUEST_PRIORITY_OFFSET
    # Until a token exists the request keeps its own priority; afterwards the oldest version decides.
    assert priorities == [5, 5, resumed, resumed]
    assert output.token_ids == [101, 102, 103]
    assert output.extra_fields["min_global_steps"] == 7


def test_resumed_requests_rank_ahead_of_unstarted_ones_oldest_first():
    older = 3 - RESUMED_REQUEST_PRIORITY_OFFSET
    newer = 4 - RESUMED_REQUEST_PRIORITY_OFFSET
    # Per-sample priorities of unstarted requests are non-negative (``np.arange``) or 0.
    assert older < newer < 0


@pytest.mark.asyncio
async def test_switch_off_keeps_the_caller_priority(monkeypatch):
    priorities = _install_segments(monkeypatch, list(SEGMENTS))
    client = FullyAsyncLLMServerClient(config=_config(prioritize=False), load_balancer_handle=None)

    await client.generate(request_id="req-0", prompt_ids=[1], sampling_params={}, priority=5)

    assert priorities == [5, 5, 5, 5]


@pytest.mark.asyncio
async def test_config_stub_without_rollout_section_keeps_the_default(monkeypatch):
    priorities = _install_segments(monkeypatch, list(SEGMENTS))
    client = FullyAsyncLLMServerClient(config=SimpleNamespace(), load_balancer_handle=None)

    await client.generate(request_id="req-0", prompt_ids=[1], sampling_params={})

    assert priorities == [None, None, None, None]


class _FakeServer:
    def __init__(self):
        self.calls: list[dict] = []
        self.generate = SimpleNamespace(remote=self._remote)

    async def _remote(self, **kwargs):
        self.calls.append(kwargs)
        return TokenOutput(token_ids=[1], stop_reason="completed", extra_fields={"global_steps": 0})


async def _send(config, priority: int) -> dict:
    client = LLMServerClient(config=config, load_balancer_handle=None)
    server = _FakeServer()

    async def acquire(request_id, **extra):
        return "server-0", server

    client._acquire_server = acquire
    client._release_server = lambda server_id, request_id=None: None
    await client.generate("req-0", prompt_ids=[1, 2], sampling_params={}, priority=priority)
    return server.calls[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "prioritize", "priority", "forwarded"),
    [
        ("vllm", False, -5, True),
        ("vllm", True, -5, True),
        ("vllm", True, 0, False),
        ("sglang", True, -5, True),
        # SGLang ranks a request without a priority last, so 0 must reach it too.
        ("sglang", True, 0, True),
        ("sglang", False, -5, False),
    ],
)
async def test_priority_reaches_the_server(name, prioritize, priority, forwarded):
    call = await _send(_config(name, prioritize), priority=priority)
    assert ("priority" in call) == forwarded
    if forwarded:
        assert call["priority"] == priority


def test_vllm_needs_the_priority_scheduling_policy():
    with pytest.raises(ValueError, match="scheduling_policy=priority"):
        RolloutConfig(name="vllm", prioritize_resumed_requests=True)
    RolloutConfig(name="vllm", prioritize_resumed_requests=True, scheduling_policy="priority")
    RolloutConfig(name="sglang", prioritize_resumed_requests=True)


@pytest.mark.parametrize(
    ("engine_kwargs", "disaggregation", "ok"),
    [
        ({"vllm": {"scheduling_policy": "fcfs"}}, {}, False),
        ({"vllm": {"scheduling-policy": "fcfs"}}, {}, False),
        ({"vllm": {"scheduling_policy": "priority", "scheduling-policy": "fcfs"}}, {}, False),
        ({}, {"enabled": True, "decode_engine_kwargs": {"scheduling_policy": "fcfs"}}, False),
        (
            {"vllm": {"scheduling_policy": "fcfs"}},
            {"enabled": True, "prefill_engine_kwargs": {"scheduling_policy": "priority"}},
            False,
        ),
        # The merged role kwargs hold both spellings; vLLM gets both flags.
        (
            {"vllm": {"scheduling-policy": "fcfs"}},
            {
                "enabled": True,
                **{f"{r}_engine_kwargs": {"scheduling_policy": "priority"} for r in ("prefill", "decode")},
            },
            False,
        ),
        # Role kwargs are not used without PD.
        ({}, {"decode_engine_kwargs": {"scheduling_policy": "fcfs"}}, True),
        ({"vllm": {"scheduling_policy": "priority"}}, {}, True),
    ],
)
def test_vllm_checks_the_policy_after_engine_overrides(engine_kwargs, disaggregation, ok):
    from verl.workers.config.disaggregation import DisaggregationConfig

    def build():
        return RolloutConfig(
            name="vllm",
            prioritize_resumed_requests=True,
            scheduling_policy="priority",
            engine_kwargs=engine_kwargs,
            disaggregation=DisaggregationConfig(**disaggregation),
        )

    if ok:
        build()
    else:
        with pytest.raises(ValueError, match=r"scheduling_policy(=priority| twice)"):
            build()


def test_other_rollouts_reject_the_switch():
    with pytest.raises(ValueError, match="supports vllm and sglang"):
        RolloutConfig(name="trtllm", prioritize_resumed_requests=True)
