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

"""Regression tests for the ``_generation_allowed`` gate in ``SGLangHttpServer``.

``abort_all_requests()`` clears the gate before asking SGLang to pause and
must restore it whenever the pause does not complete -- including when the
coroutine is cancelled. ``asyncio.CancelledError`` inherits from
``BaseException``, not ``Exception``, so an ``except Exception`` handler
misses it and leaves the gate cleared forever, deadlocking every later
``generate()`` call that waits on the gate (issue #8893). An incomplete
pause can also leave SGLang itself paused (it sets ``is_pause`` before it
starts waiting), so the handler must resume the engine before reopening
the gate; otherwise a request that passes the open gate waits inside
SGLang and runs on the next weights under the current cache salt. If the
resume cannot confirm the engine unpaused, the server is marked
unconfirmed instead, and ``generate()`` fails fast until the next
successful resume.

These tests build the server without ``__init__`` and drive it with fake
tokenizer managers, so they run on CPU with no GPU, Ray cluster, or model.
"""

from __future__ import annotations

import asyncio

import pytest

from verl.workers.rollout.sglang.async_sglang_server import SGLangHttpServer


class _SlowTokenizerManager:
    """pause_generation() blocks until cancelled, like a slow engine RPC."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def pause_generation(self, req):
        self.started.set()
        await asyncio.sleep(30.0)


class _FailingTokenizerManager:
    async def pause_generation(self, req):
        raise RuntimeError("pause failed")


class _WorkingTokenizerManager:
    def __init__(self) -> None:
        self.paused = False
        self.continued = False

    async def pause_generation(self, req):
        self.paused = True

    async def continue_generation(self, req):
        self.continued = True


class _PauseThenHangTokenizerManager:
    """pause_generation() sets is_pause, then blocks until cancelled.

    Mirrors SGLang, whose pause_generation() sets is_pause before waiting
    for in-flight requests to drain, with no cleanup on cancellation.
    """

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.is_pause = False
        self.continued = False

    async def pause_generation(self, req):
        self.is_pause = True
        self.started.set()
        await asyncio.sleep(30.0)

    async def continue_generation(self, req):
        self.continued = True
        self.is_pause = False


class _FailWhilePausedTokenizerManager:
    """pause_generation() sets is_pause, then raises."""

    def __init__(self) -> None:
        self.is_pause = False
        self.continued = False

    async def pause_generation(self, req):
        self.is_pause = True
        raise RuntimeError("pause failed")

    async def continue_generation(self, req):
        self.continued = True
        self.is_pause = False


class _ResumeFailingTokenizerManager(_FailWhilePausedTokenizerManager):
    async def continue_generation(self, req):
        raise RuntimeError("resume failed")


class _FlakyResumeTokenizerManager(_FailWhilePausedTokenizerManager):
    """continue_generation() fails once, then succeeds."""

    def __init__(self) -> None:
        super().__init__()
        self.continue_calls = 0

    async def continue_generation(self, req):
        self.continue_calls += 1
        if self.continue_calls == 1:
            raise RuntimeError("resume failed")
        self.continued = True
        self.is_pause = False


class _SlowResumeTokenizerManager:
    """pause_generation() sets is_pause, then hangs; so does the resume."""

    def __init__(self) -> None:
        self.pause_started = asyncio.Event()
        self.resume_started = asyncio.Event()
        self.is_pause = False

    async def pause_generation(self, req):
        self.is_pause = True
        self.pause_started.set()
        await asyncio.sleep(30.0)

    async def continue_generation(self, req):
        self.resume_started.set()
        await asyncio.sleep(30.0)


def _make_server(tokenizer_manager, node_rank: int = 0) -> SGLangHttpServer:
    server = SGLangHttpServer.__new__(SGLangHttpServer)
    server.node_rank = node_rank
    server._generation_allowed = asyncio.Event()
    server._generation_allowed.set()
    server._engine_pause_unconfirmed = False
    server.tokenizer_manager = tokenizer_manager
    return server


def test_abort_restores_gate_on_cancellation():
    async def scenario():
        manager = _SlowTokenizerManager()
        server = _make_server(manager)

        task = asyncio.create_task(server.abort_all_requests())
        await manager.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # The pause never completed, so the gate must be open again;
        # otherwise generate() would wait on it forever.
        assert server._generation_allowed.is_set()
        await asyncio.wait_for(server._generation_allowed.wait(), timeout=1.0)

    asyncio.run(scenario())


def test_abort_restores_gate_on_pause_error():
    async def scenario():
        server = _make_server(_FailingTokenizerManager())

        with pytest.raises(RuntimeError, match="pause failed"):
            await server.abort_all_requests()

        assert server._generation_allowed.is_set()

    asyncio.run(scenario())


def test_successful_abort_keeps_gate_closed_until_resume():
    async def scenario():
        manager = _WorkingTokenizerManager()
        server = _make_server(manager)

        await server.abort_all_requests()
        assert manager.paused
        # A completed pause must keep the gate closed: requests that arrive
        # while paused wait for the new weights instead of running.
        assert not server._generation_allowed.is_set()

        await server.resume_generation()
        assert manager.continued
        assert server._generation_allowed.is_set()

    asyncio.run(scenario())


def test_abort_is_noop_on_nonzero_node_rank():
    async def scenario():
        manager = _WorkingTokenizerManager()
        server = _make_server(manager, node_rank=1)

        await server.abort_all_requests()
        assert not manager.paused
        assert server._generation_allowed.is_set()

    asyncio.run(scenario())


def test_cancelled_pause_resumes_engine_before_reopening_gate():
    async def scenario():
        manager = _PauseThenHangTokenizerManager()
        server = _make_server(manager)

        task = asyncio.create_task(server.abort_all_requests())
        await manager.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # SGLang was left paused by the cancelled pause; abort must resume
        # it, not just reopen the gate -- otherwise a later generate() takes
        # the current cache salt and waits inside SGLang for the next
        # resume, running on newer weights under the old salt.
        assert manager.continued
        assert not manager.is_pause
        assert server._generation_allowed.is_set()
        assert not server._engine_pause_unconfirmed

    asyncio.run(scenario())


def test_failed_pause_resumes_engine():
    async def scenario():
        manager = _FailWhilePausedTokenizerManager()
        server = _make_server(manager)

        with pytest.raises(RuntimeError, match="pause failed"):
            await server.abort_all_requests()

        assert manager.continued
        assert not manager.is_pause
        assert server._generation_allowed.is_set()
        assert not server._engine_pause_unconfirmed

    asyncio.run(scenario())


def test_resume_failure_does_not_mask_pause_error():
    async def scenario():
        manager = _ResumeFailingTokenizerManager()
        server = _make_server(manager)

        with pytest.raises(RuntimeError, match="pause failed"):
            await server.abort_all_requests()

        assert server._generation_allowed.is_set()
        # The engine could not be confirmed unpaused, so generate() must
        # fail fast (via this flag) instead of salting new requests.
        assert server._engine_pause_unconfirmed

    asyncio.run(scenario())


def test_failed_recovery_marks_unconfirmed_until_next_resume():
    async def scenario():
        manager = _FlakyResumeTokenizerManager()
        server = _make_server(manager)

        with pytest.raises(RuntimeError, match="pause failed"):
            await server.abort_all_requests()

        assert server._generation_allowed.is_set()
        assert server._engine_pause_unconfirmed

        # The next successful resume confirms the engine state again.
        await server.resume_generation()
        assert manager.continued
        assert not manager.is_pause
        assert not server._engine_pause_unconfirmed
        assert server._generation_allowed.is_set()

    asyncio.run(scenario())


def test_cancellation_during_recovery_marks_unconfirmed():
    async def scenario():
        manager = _SlowResumeTokenizerManager()
        server = _make_server(manager)

        task = asyncio.create_task(server.abort_all_requests())
        await manager.pause_started.wait()
        task.cancel()
        # Wait until the recovery resume is in flight, then cancel again:
        # the gate must still reopen (no #8893 hang), but the engine was
        # never confirmed unpaused.
        await manager.resume_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert server._generation_allowed.is_set()
        assert server._engine_pause_unconfirmed

    asyncio.run(scenario())
