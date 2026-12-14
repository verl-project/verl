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
"""GPU-free tests for FullyAsyncLLMServerClient salt_global_steps propagation and decoupled salting."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("ray")

from verl.checkpoint_engine.base import CheckpointEngineManager
from verl.workers.config import PrefixCacheSaltConfig, RolloutConfig
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerClient
from verl.workers.rollout.replica import (
    TokenOutput,
    collect_rollout_pool_targets,
    prefix_cache_salt,
    prefix_cache_salting_enabled,
)


def _output(
    stop_reason: str,
    *,
    token_ids: list[int] | None = None,
    global_steps: int | None = 5,
    min_global_steps: int | None = None,
    salt_global_steps: int | None = None,
) -> TokenOutput:
    extra_fields: dict = {"global_steps": global_steps}
    if min_global_steps is not None:
        extra_fields["min_global_steps"] = min_global_steps
    if salt_global_steps is not None:
        extra_fields["salt_global_steps"] = salt_global_steps
    return TokenOutput(
        token_ids=[101] if token_ids is None else token_ids,
        log_probs=None,
        stop_reason=stop_reason,
        extra_fields=extra_fields,
    )


def _run(monkeypatch, attempts: list[TokenOutput]) -> TokenOutput:
    client = object.__new__(FullyAsyncLLMServerClient)
    client.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(prompt_length=16, response_length=16))
    )
    iterator = iter(attempts)

    async def fake_super_generate(self, **kwargs):
        return next(iterator)

    async def fake_sleep(_seconds):
        pass

    monkeypatch.setattr(LLMServerClient, "generate", fake_super_generate)
    monkeypatch.setattr("verl.workers.rollout.llm_server.asyncio.sleep", fake_sleep)
    return asyncio.run(client.generate(request_id="req-salt", prompt_ids=[1, 2], sampling_params={}))


def test_fully_async_client_propagates_salt_global_steps_on_single_attempt(monkeypatch):
    output = _run(
        monkeypatch,
        [_output("completed", global_steps=8, min_global_steps=7, salt_global_steps=5)],
    )

    assert output.extra_fields["salt_global_steps"] == 5
    assert output.extra_fields["min_global_steps"] == 7
    assert output.extra_fields["global_steps"] == 8


def test_fully_async_client_propagates_zero_salt_global_steps(monkeypatch):
    output = _run(
        monkeypatch,
        [_output("completed", global_steps=1, min_global_steps=0, salt_global_steps=0)],
    )

    assert output.extra_fields["salt_global_steps"] == 0


def test_fully_async_client_takes_minimum_salt_global_steps_across_token_producing_attempts(monkeypatch):
    output = _run(
        monkeypatch,
        [
            _output("aborted", token_ids=[10], global_steps=7, min_global_steps=7, salt_global_steps=6),
            _output("completed", token_ids=[20], global_steps=9, min_global_steps=8, salt_global_steps=8),
        ],
    )

    assert output.extra_fields["salt_global_steps"] == 6


def test_fully_async_client_ignores_zero_token_attempt_salt_when_later_attempt_generates(monkeypatch):
    output = _run(
        monkeypatch,
        [
            _output("aborted", token_ids=[], global_steps=7, min_global_steps=7, salt_global_steps=5),
            _output("completed", token_ids=[20], global_steps=9, min_global_steps=8, salt_global_steps=8),
        ],
    )

    assert output.extra_fields["salt_global_steps"] == 8


def test_fully_async_client_falls_back_to_last_salt_for_empty_completed_response(monkeypatch):
    output = _run(
        monkeypatch,
        [_output("completed", token_ids=[], global_steps=5, min_global_steps=5, salt_global_steps=4)],
    )

    assert output.extra_fields["salt_global_steps"] == 4


def test_fully_async_client_omits_salt_global_steps_when_unsalted(monkeypatch):
    output = _run(monkeypatch, [_output("completed", global_steps=5, min_global_steps=5)])

    assert "salt_global_steps" not in output.extra_fields


def test_fully_async_client_omits_salt_when_zero_token_salted_abort_precedes_unsalted_tokens(monkeypatch):
    output = _run(
        monkeypatch,
        [
            _output("aborted", token_ids=[], global_steps=7, min_global_steps=7, salt_global_steps=5),
            _output("completed", token_ids=[20], global_steps=9, min_global_steps=8),
        ],
    )

    assert "salt_global_steps" not in output.extra_fields


def test_fully_async_client_clears_empty_fallback_when_last_empty_attempt_is_unsalted(monkeypatch):
    output = _run(
        monkeypatch,
        [
            _output("aborted", token_ids=[], global_steps=7, min_global_steps=7, salt_global_steps=5),
            _output("completed", token_ids=[], global_steps=9, min_global_steps=8),
        ],
    )

    assert "salt_global_steps" not in output.extra_fields


def test_fully_async_client_preserves_explicit_none_salt_before_first_global_steps(monkeypatch):
    explicit_none = TokenOutput(
        token_ids=[10],
        log_probs=[-0.1],
        stop_reason="completed",
        extra_fields={"global_steps": None, "min_global_steps": None, "salt_global_steps": None},
    )
    output = _run(monkeypatch, [explicit_none])

    assert "salt_global_steps" in output.extra_fields
    assert output.extra_fields["salt_global_steps"] is None


def test_local_prefix_cache_salt_activates_shared_salt_and_requires_global_steps():
    cfg_off = RolloutConfig(name="vllm", external_kv_cache_invalidation="reset", prefix_cache_namespace="run")
    assert prefix_cache_salting_enabled(cfg_off) is False
    assert prefix_cache_salt(cfg_off, 7) is None

    cfg_local = RolloutConfig(
        name="vllm",
        external_kv_cache_invalidation="reset",
        prefix_cache_salt=PrefixCacheSaltConfig(enable=True, carried_max_age=2),
        prefix_cache_namespace="run",
    )
    assert prefix_cache_salting_enabled(cfg_local) is True
    assert prefix_cache_salt(cfg_local, 7) == "run:7"
    # Plain dict nested prefix_cache_salt (e.g. un-instantiated config) is also handled.
    cfg_dict = SimpleNamespace(external_kv_cache_invalidation="reset", prefix_cache_salt={"enable": True})
    assert prefix_cache_salting_enabled(cfg_dict) is True

    fake_replica = SimpleNamespace(workers=["w0"], servers=["s0"], world_size=1, config=cfg_local)
    targets = collect_rollout_pool_targets([fake_replica])
    assert targets.requires_global_steps is True

    mgr = object.__new__(CheckpointEngineManager)
    mgr.replicas = [fake_replica]
    assert mgr._requires_global_steps(None) is True
    assert mgr._requires_global_steps(targets) is True
