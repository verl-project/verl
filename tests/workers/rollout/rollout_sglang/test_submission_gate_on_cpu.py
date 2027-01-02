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
"""GPU-free tests for SGLangHttpServer submission gating and deactivation rejection."""

import asyncio
from types import SimpleNamespace

import pytest

from verl.workers.config import RolloutConfig

pytest.importorskip("ray")
async_sglang_server = pytest.importorskip("verl.workers.rollout.sglang.async_sglang_server")


class _TokenizerManager:
    def __init__(self):
        self.generate_calls = 0
        self.pause_error = None
        self.resume_error = None
        self.pause_wait = None
        self.pause_entered = asyncio.Event()
        self.resume_calls = 0

    async def generate_request(self, obj, request):
        self.generate_calls += 1
        yield {"output_ids": [7, 8], "meta_info": {"finish_reason": {"type": "length"}}}

    async def pause_generation(self, obj):
        self.pause_entered.set()
        if self.pause_wait is not None:
            await self.pause_wait.wait()
        if self.pause_error is not None:
            raise self.pause_error

    async def continue_generation(self, obj):
        self.resume_calls += 1
        if self.resume_error is not None:
            raise self.resume_error


def _server(monkeypatch):
    monkeypatch.setattr(
        async_sglang_server.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_actor_name=lambda: "submission-test"),
    )
    server = object.__new__(async_sglang_server.SGLangHttpServer)
    server.node_rank = 0
    server.global_steps = 7
    server.config = RolloutConfig(name="sglang", max_model_len=1024, prompt_length=512, response_length=16)
    server.model_config = SimpleNamespace(lora_rank=0, lora={})
    server._default_stop_token_ids = ()
    server._disaggregation_role = "null"
    server._pd_decode_peers = []
    server.tokenizer_manager = _TokenizerManager()
    server._generation_allowed = asyncio.Event()
    server._generation_allowed.set()
    server._rejecting = False
    server._generation_control_lock = asyncio.Lock()
    server._deterministic_sampling = False
    return server


async def _generate(server):
    return await server.generate([1, 2, 3], {"max_new_tokens": 2}, "late-request")


async def _settle():
    await asyncio.sleep(0)
    await asyncio.sleep(0)


def test_deactivated_server_rejects_before_entering_tokenizer_manager(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        await server.abort_all_requests(reject_request=True)
        output = await asyncio.wait_for(_generate(server), 1)
        assert output.stop_reason == "aborted"
        assert output.token_ids == []
        assert output.extra_fields["global_steps"] == 7
        assert server.tokenizer_manager.generate_calls == 0

    asyncio.run(run())


def test_temporary_pause_parks_outside_native_manager_until_resume(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        await server.abort_all_requests()
        task = asyncio.create_task(_generate(server))
        await _settle()
        assert not task.done()
        assert server.tokenizer_manager.generate_calls == 0
        await server.resume_generation()
        assert (await asyncio.wait_for(task, 1)).token_ids == [7, 8]

    asyncio.run(run())


def test_deactivation_wakes_requests_parked_by_an_earlier_temporary_pause(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        await server.abort_all_requests()
        task = asyncio.create_task(_generate(server))
        await _settle()
        await server.abort_all_requests(reject_request=True)
        assert (await asyncio.wait_for(task, 1)).stop_reason == "aborted"
        assert server.tokenizer_manager.generate_calls == 0

    asyncio.run(run())


def test_weight_sync_abort_restores_parking_after_a_deactivation(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        await server.abort_all_requests(reject_request=True)
        await server.abort_all_requests()
        task = asyncio.create_task(_generate(server))
        await _settle()
        assert not task.done()
        await server.resume_generation()
        assert (await asyncio.wait_for(task, 1)).token_ids == [7, 8]

    asyncio.run(run())


def test_failed_deactivation_keeps_requests_rejected_until_explicit_resume(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        server.tokenizer_manager.pause_error = RuntimeError("pause failed")
        with pytest.raises(RuntimeError, match="pause failed"):
            await server.abort_all_requests(reject_request=True)
        assert (await _generate(server)).stop_reason == "aborted"
        assert server.tokenizer_manager.generate_calls == 0
        await server.resume_generation()
        assert (await _generate(server)).token_ids == [7, 8]

    asyncio.run(run())


def test_failed_plain_pause_rolls_back_native_pause_or_fails_closed(monkeypatch):
    class _StatefulTokenizerManager(_TokenizerManager):
        def __init__(self):
            super().__init__()
            self.is_pause = False
            self.is_pause_cond = asyncio.Condition()

        async def pause_generation(self, obj):
            async with self.is_pause_cond:
                self.is_pause = True
            await super().pause_generation(obj)

        async def continue_generation(self, obj):
            await super().continue_generation(obj)
            async with self.is_pause_cond:
                self.is_pause = False
                self.is_pause_cond.notify_all()

        async def generate_request(self, obj, request):
            async with self.is_pause_cond:
                await self.is_pause_cond.wait_for(lambda: not self.is_pause)
            async for chunk in super().generate_request(obj, request):
                yield chunk

    async def run():
        server = _server(monkeypatch)
        server.tokenizer_manager = _StatefulTokenizerManager()
        server.tokenizer_manager.pause_error = RuntimeError("pause failed after setting is_pause")
        with pytest.raises(RuntimeError, match="pause failed"):
            await server.abort_all_requests()
        assert server.tokenizer_manager.is_pause is False
        assert (await asyncio.wait_for(_generate(server), 1)).token_ids == [7, 8]

        server.tokenizer_manager.resume_error = RuntimeError("rollback failed")
        with pytest.raises(RuntimeError, match="pause failed"):
            await server.abort_all_requests()
        assert (await asyncio.wait_for(_generate(server), 1)).stop_reason == "aborted"
        server.tokenizer_manager.resume_error = None
        await server.resume_generation()
        assert (await asyncio.wait_for(_generate(server), 1)).token_ids == [7, 8]

    asyncio.run(run())


def test_pd_prefill_rejection_cancels_paired_decode_without_waiting(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        server._disaggregation_role = "prefill"
        server._pd_bootstrap_host = "127.0.0.1"
        server._disaggregation_bootstrap_port = 12345
        aborted_rids = []
        cancelled_refs = []
        decode_entered = asyncio.Event()
        decode_never_finishes = asyncio.Event()

        class _FakeObjectRef:
            def __init__(self, coro):
                self._task = asyncio.create_task(coro)

            def __await__(self):
                return self._task.__await__()

        monkeypatch.setattr(async_sglang_server.ray, "ObjectRef", _FakeObjectRef)
        monkeypatch.setattr(async_sglang_server.ray, "cancel", cancelled_refs.append)
        created_refs = []

        def start_decode(*args, **kwargs):
            async def _hang():
                decode_entered.set()
                await decode_never_finishes.wait()

            ref = _FakeObjectRef(_hang())
            created_refs.append(ref)
            return ref

        async def abort_decode(rid):
            aborted_rids.append(rid)

        peer = SimpleNamespace(
            generate=SimpleNamespace(remote=start_decode),
            abort_request=SimpleNamespace(remote=abort_decode),
        )
        server._pd_decode_peers = [peer]

        orig_park = server._park_until_admitted
        calls = 0

        async def park_then_reject_recursive_prefill(req_id):
            nonlocal calls
            calls += 1
            if calls == 2:
                server._rejecting = True
            return await orig_park(req_id)

        server._park_until_admitted = park_then_reject_recursive_prefill
        output = await asyncio.wait_for(_generate(server), 1)
        assert output.stop_reason == "aborted"
        assert aborted_rids == ["late-request_D"]
        assert cancelled_refs == created_refs

    asyncio.run(run())


def test_pd_decode_rejection_cancels_parked_prefill_without_waiting(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        server._disaggregation_role = "prefill"
        server._pd_bootstrap_host = "127.0.0.1"
        server._disaggregation_bootstrap_port = 12345

        def reject_decode(*args, **kwargs):
            async def _aborted():
                return async_sglang_server.TokenOutput(
                    token_ids=[],
                    log_probs=None,
                    stop_reason="aborted",
                    extra_fields={"global_steps": 7},
                )

            return asyncio.create_task(_aborted())

        peer = SimpleNamespace(generate=SimpleNamespace(remote=reject_decode))
        server._pd_decode_peers = [peer]

        orig_park = server._park_until_admitted
        calls = 0

        async def park_recursive_prefill(req_id):
            nonlocal calls
            calls += 1
            if calls == 2:
                server._generation_allowed.clear()
            return await orig_park(req_id)

        server._park_until_admitted = park_recursive_prefill
        output = await asyncio.wait_for(_generate(server), 1)
        assert output.stop_reason == "aborted"
        assert server.tokenizer_manager.generate_calls == 0

    asyncio.run(run())


def test_pd_parent_cancellation_cleans_up_prefill_and_decode(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        server._disaggregation_role = "prefill"
        server._pd_bootstrap_host = "127.0.0.1"
        server._disaggregation_bootstrap_port = 12345
        aborted_rids = []
        cancelled_refs = []
        prefill_entered = asyncio.Event()
        prefill_cancelled = False
        decode_entered = asyncio.Event()
        never = asyncio.Event()

        class _FakeObjectRef:
            def __init__(self, coro):
                self._task = asyncio.create_task(coro)

            def __await__(self):
                return self._task.__await__()

        monkeypatch.setattr(async_sglang_server.ray, "ObjectRef", _FakeObjectRef)
        monkeypatch.setattr(async_sglang_server.ray, "cancel", cancelled_refs.append)
        created_refs = []

        async def hang_prefill(obj, _req):
            nonlocal prefill_cancelled
            prefill_entered.set()
            try:
                await never.wait()
            except asyncio.CancelledError:
                prefill_cancelled = True
                raise
            yield {}

        server.tokenizer_manager.generate_request = hang_prefill

        def start_decode(*args, **kwargs):
            async def _hang():
                decode_entered.set()
                await never.wait()

            ref = _FakeObjectRef(_hang())
            created_refs.append(ref)
            return ref

        async def abort_decode(rid):
            aborted_rids.append(rid)

        peer = SimpleNamespace(
            generate=SimpleNamespace(remote=start_decode),
            abort_request=SimpleNamespace(remote=abort_decode),
        )
        server._pd_decode_peers = [peer]

        parent = asyncio.create_task(_generate(server))
        await asyncio.wait_for(asyncio.gather(prefill_entered.wait(), decode_entered.wait()), 1)
        parent.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(parent, 1)
        assert prefill_cancelled
        assert aborted_rids == ["late-request_D"]
        assert cancelled_refs == created_refs

    asyncio.run(run())


def test_pd_decode_failure_propagates_without_waiting_for_prefill(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        server._disaggregation_role = "prefill"
        server._pd_bootstrap_host = "127.0.0.1"
        server._disaggregation_bootstrap_port = 12345
        prefill_never_finishes = asyncio.Event()

        async def slow_generate(obj, request):
            await prefill_never_finishes.wait()
            yield {"output_ids": [7], "meta_info": {"finish_reason": {"type": "stop"}}}

        server.tokenizer_manager.generate_request = slow_generate

        def fail_decode(*args, **kwargs):
            async def _boom():
                raise RuntimeError("decode failed")

            return asyncio.create_task(_boom())

        peer = SimpleNamespace(generate=SimpleNamespace(remote=fail_decode))
        server._pd_decode_peers = [peer]

        with pytest.raises(RuntimeError, match="decode failed"):
            await asyncio.wait_for(_generate(server), 1)

    asyncio.run(run())


def test_failed_resume_does_not_reopen_admission(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        await server.abort_all_requests(reject_request=True)
        server.tokenizer_manager.resume_error = RuntimeError("resume failed")
        with pytest.raises(RuntimeError, match="resume failed"):
            await server.resume_generation()
        assert (await _generate(server)).stop_reason == "aborted"
        assert server.tokenizer_manager.generate_calls == 0

    asyncio.run(run())


def test_resume_waits_for_an_in_progress_pause_control_call(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        server.tokenizer_manager.pause_wait = asyncio.Event()
        pause = asyncio.create_task(server.abort_all_requests())
        await server.tokenizer_manager.pause_entered.wait()
        resume = asyncio.create_task(server.resume_generation())
        await _settle()
        assert server.tokenizer_manager.resume_calls == 0
        server.tokenizer_manager.pause_wait.set()
        await asyncio.wait_for(asyncio.gather(pause, resume), 1)
        assert (await _generate(server)).token_ids == [7, 8]

    asyncio.run(run())


def test_legacy_object_new_fixture_without_rejecting_attribute_works(monkeypatch):
    async def run():
        monkeypatch.setattr(
            async_sglang_server.ray,
            "get_runtime_context",
            lambda: SimpleNamespace(get_actor_name=lambda: "legacy-fixture"),
        )
        server = object.__new__(async_sglang_server.SGLangHttpServer)
        server.node_rank = 0
        server.global_steps = 7
        server.config = RolloutConfig(name="sglang", max_model_len=1024, prompt_length=512, response_length=16)
        server.model_config = SimpleNamespace(lora_rank=0, lora={})
        server._default_stop_token_ids = ()
        server._disaggregation_role = "null"
        server._pd_decode_peers = []
        server.tokenizer_manager = _TokenizerManager()
        server._generation_allowed = asyncio.Event()
        server._generation_allowed.set()
        server._deterministic_sampling = False

        assert (await _generate(server)).token_ids == [7, 8]
        await server.abort_all_requests(reject_request=True)
        assert (await _generate(server)).stop_reason == "aborted"

    asyncio.run(run())


@pytest.mark.parametrize("reject_request", [False, True])
def test_replica_forwards_rejection_only_to_its_primary_server(reject_request):
    async def run():
        calls = []

        async def abort(**kwargs):
            calls.append(kwargs)

        replica = object.__new__(async_sglang_server.SGLangReplica)
        replica.servers = [SimpleNamespace(abort_all_requests=SimpleNamespace(remote=abort)), object()]
        await replica.abort_all_requests(reject_request=reject_request)
        assert calls == [{"reject_request": reject_request}]

    asyncio.run(run())


def _v1_trainer(monkeypatch, server, calls):
    from verl.checkpoint_engine import CheckpointEngineManager

    trainer_separate_async = pytest.importorskip("verl.trainer.ppo.v1.trainer_separate_async")

    def remove(server_ids):
        calls.append(("remove", server_ids))

    async def abort(**kwargs):
        calls.append(("abort", kwargs["reject_request"]))
        await server.abort_all_requests(**kwargs)

    async def sleep():
        output = await asyncio.wait_for(_generate(server), 1)
        calls.append(("sleep", output.stop_reason))

    replica = object.__new__(async_sglang_server.SGLangReplica)
    replica.servers = [SimpleNamespace(abort_all_requests=SimpleNamespace(remote=abort))]
    replica.sleep = sleep
    manager = object.__new__(CheckpointEngineManager)
    manager.replicas = [replica]
    trainer = object.__new__(trainer_separate_async.PPOTrainerSeparateAsync)
    trainer._enable_hybrid_replicas = True
    trainer.current_mode = trainer_separate_async.HybridEngineMode.ROLLOUT
    trainer.checkpoint_manager = manager
    trainer.llm_server_manager = SimpleNamespace(server_addresses=["hybrid"])
    trainer.standalone_server_manager = SimpleNamespace(
        global_load_balancer=SimpleNamespace(remove_servers=SimpleNamespace(remote=remove))
    )
    monkeypatch.setattr(trainer_separate_async.ray, "get", lambda value: value)
    return trainer


def test_v1_switch_rejects_a_late_request_before_releasing_hybrid_memory(monkeypatch):
    server, calls = _server(monkeypatch), []
    trainer = _v1_trainer(monkeypatch, server, calls)

    trainer.switch_to_trainer()

    assert calls == [("remove", ["hybrid"]), ("abort", True), ("sleep", "aborted")]
    assert trainer.current_mode.value == "trainer"
    assert server.tokenizer_manager.generate_calls == 0


def test_v1_failed_pause_does_not_release_memory_or_readmit_requests(monkeypatch):
    server, calls = _server(monkeypatch), []
    server.tokenizer_manager.pause_error = RuntimeError("native pause failed")
    trainer = _v1_trainer(monkeypatch, server, calls)
    original_mode = trainer.current_mode

    with pytest.raises(RuntimeError, match="native pause failed"):
        trainer.switch_to_trainer()

    assert calls == [("remove", ["hybrid"]), ("abort", True)]
    assert trainer.current_mode == original_mode
    assert asyncio.run(_generate(server)).stop_reason == "aborted"
    assert server.tokenizer_manager.generate_calls == 0


def test_v1_switch_without_hybrid_replicas_does_not_pause_or_sleep(monkeypatch):
    server, calls = _server(monkeypatch), []
    trainer = _v1_trainer(monkeypatch, server, calls)
    trainer._enable_hybrid_replicas = False

    trainer.switch_to_trainer()

    assert calls == []
    assert server.tokenizer_manager.generate_calls == 0


def test_cancelled_plain_pause_restores_gate_after_engine_rollback(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        entered = asyncio.Event()
        continued = []

        async def blocking_pause(_req):
            entered.set()
            await asyncio.Event().wait()

        async def rollback_continue(_req):
            continued.append(True)

        server.tokenizer_manager.pause_generation = blocking_pause
        server.tokenizer_manager.continue_generation = rollback_continue

        task = asyncio.create_task(server.abort_all_requests(reject_request=False))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert continued == [True]
        assert server._generation_allowed.is_set()
        assert not getattr(server, "_rejecting", False)
        assert not server._get_generation_control_lock().locked()
        assert await asyncio.wait_for(server._park_until_admitted("after-cancel"), 1) is None

    asyncio.run(run())


def test_cancelled_plain_pause_with_failed_rollback_rejects_instead_of_stranding(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        entered = asyncio.Event()

        async def blocking_pause(_req):
            entered.set()
            await asyncio.Event().wait()

        async def failing_continue(_req):
            raise RuntimeError("continue failed")

        server.tokenizer_manager.pause_generation = blocking_pause
        server.tokenizer_manager.continue_generation = failing_continue

        task = asyncio.create_task(server.abort_all_requests(reject_request=False))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert server._generation_allowed.is_set()
        assert server._rejecting is True
        output = await asyncio.wait_for(server._park_until_admitted("late-after-failed-rollback"), 1)
        assert output is not None and output.stop_reason == "aborted"

    asyncio.run(run())


def test_cancelled_deactivation_pause_keeps_rejecting(monkeypatch):
    async def run():
        server = _server(monkeypatch)
        entered = asyncio.Event()

        async def blocking_pause(_req):
            entered.set()
            await asyncio.Event().wait()

        server.tokenizer_manager.pause_generation = blocking_pause

        task = asyncio.create_task(server.abort_all_requests(reject_request=True))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert server._generation_allowed.is_set()
        assert server._rejecting is True
        output = await asyncio.wait_for(server._park_until_admitted("late-after-deactivation-cancel"), 1)
        assert output is not None and output.stop_reason == "aborted"

    asyncio.run(run())
