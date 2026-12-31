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
"""GPU-free tests for the vLLMHttpServer submission gate.

vLLM's pause stops requests being scheduled but still accepts them. A request
admitted between abort_all_requests() and resume_generation() is parked in the
scheduler's waiting queue and masked out of the drain's liveness check, so
wait_for_requests_to_drain() cannot return. These tests pin the ordering that
makes such an admission impossible.

They also pin abort_all_requests(reject_request=True), which fails late arrivals
instead of parking them when the server is leaving the load balancer and no
resume_generation() is coming soon.

Finally, they pin where generate() runs the request hooks relative to the gate:
_preprocess_sampling_params before admission, _postprocess_output after release.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("ray")
pytest.importorskip("vllm")

from vllm.logprobs import Logprob
from vllm.sampling_params import RequestOutputKind

from verl.workers.config import MtpConfig, PrefixCacheSaltConfig, RolloutConfig
from verl.workers.rollout.vllm import vllm_async_server


class _FakeEngine:
    """Records the state of the gate at the moment the engine is paused."""

    def __init__(self):
        self.output_processor = SimpleNamespace(request_states={}, parent_requests={})
        self.server = None
        self.pause_calls = 0
        self.pause_kwargs = []
        self.resume_calls = 0
        self.admitting_at_pause = None
        self.abort_calls = []
        self.drain_calls = 0
        self.reset_prefix_calls = 0
        self.reset_connector_args = []
        self.pause_kwargs = []
        self.outputs = []
        self.sampling_params = []
        self.closed = 0
        self.prompts = []

    async def add_request(self, request_id, prompt, params, lora_request=None, priority=0, data_parallel_rank=None):
        """Like AsyncLLM.add_request(): returns a collector that yields ``outputs``, the last one finished."""
        self.sampling_params.append(params)
        self.prompts.append(prompt)
        pending = list(self.outputs)
        for i, output in enumerate(pending):
            output.finished = i == len(pending) - 1

        engine = self

        class _Collector:
            def get_nowait(self_inner):
                return pending.pop(0) if pending else None

            async def get(self_inner):
                return pending.pop(0)

            def close(self_inner):
                engine.closed += 1

        return _Collector()

    async def pause_generation(self, **kwargs):
        self.pause_calls += 1
        self.pause_kwargs.append(kwargs)
        self.admitting_at_pause = self.server._admitting

    async def resume_generation(self):
        self.resume_calls += 1

    async def abort(self, request_ids, internal=True):
        self.abort_calls.append(list(request_ids))

    async def wait_for_requests_to_drain(self):
        self.drain_calls += 1

    async def reset_prefix_cache(self, reset_connector=True):
        self.reset_prefix_calls += 1
        self.reset_connector_args.append(reset_connector)

    async def reset_mm_cache(self):
        pass

    async def reset_encoder_cache(self):
        pass


def _make_server(node_rank: int = 0, cls=vllm_async_server.vLLMHttpServer):
    server = object.__new__(cls)
    server.config = RolloutConfig(name="vllm")
    server.node_rank = node_rank
    server.global_steps = 7
    server.engine = _FakeEngine()
    server.engine.server = server
    server._submission_paused = False
    server._admitting = 0
    server._resume_event = asyncio.Event()
    server._resume_event.set()
    server._rejecting = False
    server._disaggregation_role = "null"
    return server


def test_abort_does_not_pause_until_inflight_admissions_land():
    async def main():
        server = _make_server()
        server._admitting = 1  # a turn is past the gate but not yet in the engine

        abort = asyncio.create_task(server.abort_all_requests())
        await asyncio.sleep(0.05)

        assert server._submission_paused is True, "gate must close before the barrier runs"
        assert not abort.done(), "abort must not proceed while an admission is in flight"
        assert server.engine.pause_calls == 0, "engine paused while an admission was in flight"

        server._admitting = 0  # the in-flight admission reaches the engine
        await asyncio.wait_for(abort, timeout=5)

        assert server.engine.pause_calls == 1
        assert server.engine.admitting_at_pause == 0

    asyncio.run(main())


def test_abort_passes_mode_through_pause_wrapper():
    async def main():
        server = _make_server()
        # Profiling hooks can expose only (*args, **kwargs) on the engine instance.
        pause = AsyncMock(wraps=server.engine.pause_generation)
        server.engine.pause_generation = pause

        await server.abort_all_requests(reset_prefix_cache=False)

        pause.assert_awaited_once_with(mode="abort", clear_cache=False)

    asyncio.run(main())


def test_submission_parks_while_gate_closed_and_wakes_on_resume():
    async def main():
        server = _make_server()
        await server.abort_all_requests()
        assert server._submission_paused is True

        task = asyncio.create_task(server._park_until_admitted("r1"))
        await asyncio.sleep(0.05)
        assert not task.done(), "submission must park while the gate is closed"
        assert server._admitting == 0

        await server.resume_generation()
        assert await asyncio.wait_for(task, timeout=5) is None
        assert server._admitting == 1

    asyncio.run(main())


def test_reject_request_fails_late_arrivals_instead_of_parking():
    async def main():
        server = _make_server()
        await server.abort_all_requests(reject_request=True)

        output = await asyncio.wait_for(server._park_until_admitted("late"), timeout=5)

        assert output.stop_reason == "aborted", "a rejecting gate must fail over, not park"
        assert output.token_ids == []
        assert output.extra_fields["global_steps"] == 7
        assert server._admitting == 0, "rejected requests never count as admissions"
        assert server._submission_paused is True, "the gate stays closed until resume_generation"

    asyncio.run(main())


def test_weight_sync_abort_restores_parking_after_a_rejecting_abort():
    # switch_to_trainer aborts with reject_request=True; the weight sync inside the following
    # switch_to_rollout aborts again with the default, and by then a resume is imminent, so
    # requests must go back to parking rather than being failed over.
    async def main():
        server = _make_server()
        await server.abort_all_requests(reject_request=True)
        assert server._rejecting is True

        await server.abort_all_requests()
        assert server._rejecting is False

        task = asyncio.create_task(server._park_until_admitted("r1"))
        await asyncio.sleep(0.05)
        assert not task.done(), "a plain abort must restore parking"

        await server.resume_generation()
        assert await asyncio.wait_for(task, timeout=5) is None

    asyncio.run(main())


def test_resume_clears_rejection():
    async def main():
        server = _make_server()
        await server.abort_all_requests(reject_request=True)

        await server.resume_generation()

        assert server._rejecting is False
        assert server._submission_paused is False
        assert await server._park_until_admitted("r1") is None
        assert server._admitting == 1

    asyncio.run(main())


def test_resume_reopens_gate_on_non_head_server():
    async def main():
        server = _make_server(node_rank=1)
        server._submission_paused = True
        server._resume_event.clear()

        await server.resume_generation()

        assert server._submission_paused is False, "non-head server stays gated forever"
        assert server._resume_event.is_set()
        assert server.engine.resume_calls == 0, "only node rank 0 drives the engine"

    asyncio.run(main())


def test_resume_on_head_server_also_resumes_engine():
    async def main():
        server = _make_server(node_rank=0)
        await server.abort_all_requests()

        await server.resume_generation()

        assert server._submission_paused is False
        assert server._resume_event.is_set()
        assert server.engine.resume_calls == 1

    asyncio.run(main())


def test_barrier_times_out_instead_of_hanging(monkeypatch):
    # raising=False: this asserts the barrier cannot deadlock, not that the constant exists.
    monkeypatch.setattr(vllm_async_server, "_GATE_BARRIER_TIMEOUT_S", 0.05, raising=False)

    async def main():
        server = _make_server()
        server._admitting = 1  # never clears

        await asyncio.wait_for(server.abort_all_requests(), timeout=5)

        assert server.engine.pause_calls == 1, "barrier must proceed rather than deadlock"

    asyncio.run(main())


@pytest.mark.parametrize("parallel", [False, True])
def test_abort_request_only_targets_the_external_id(parallel):
    server = _make_server()
    processor = server.engine.output_processor
    parent = SimpleNamespace(request_id="target-random") if parallel else None
    ids = ["0_target-random", "1_target-random"] if parallel else ["target-random"]
    processor.external_req_ids = {"target": ids, "neighbor": ["target"]}
    processor.request_states = {rid: SimpleNamespace(parent_req=parent) for rid in ids}
    processor.request_states["target"] = SimpleNamespace(parent_req=None)
    server.engine.abort = AsyncMock()
    server.clear_kv_cache = AsyncMock()

    result = asyncio.run(server.abort_request("target", reset_prefix_cache=False))

    assert result == {"aborted": True, "request_id": "target"}
    expected = [*ids, parent.request_id] if parallel else ids
    server.engine.abort.assert_awaited_once_with(expected, internal=True)
    server.clear_kv_cache.assert_not_awaited()
    assert not server._submission_paused


@pytest.mark.parametrize("n", [1, 2])
def test_abort_request_finishes_generate_and_releases_parent(monkeypatch, n):
    """Use vLLM's real abort path and collector; no scheduler or model is needed."""
    from copy import copy
    from functools import partial
    from inspect import signature

    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
    from vllm.v1.engine.parallel_sampling import ParentRequest

    async def main():
        server = _make_generating_server(monkeypatch, vllm_async_server.vLLMHttpServer, [])
        # vLLM 0.35 renamed log_stats to collect_stats.
        stats = "collect_stats" if "collect_stats" in signature(OutputProcessor).parameters else "log_stats"
        processor = OutputProcessor(tokenizer=None, **{stats: False})
        admitted = asyncio.Event()

        async def add_request(request_id, prompt, params, **kwargs):
            req = EngineCoreRequest(
                request_id="internal",
                external_req_id=request_id,
                prompt_token_ids=prompt["prompt_token_ids"],
                mm_features=None,
                sampling_params=params,
                pooling_params=None,
                arrival_time=0.0,
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
            )
            queue = RequestOutputCollector(params.output_kind, req.request_id)
            parent = ParentRequest(req) if params.n > 1 else None
            for index in range(params.n):
                child = copy(req)
                if parent is not None:
                    child.request_id, child.sampling_params = parent.get_child_info(index)
                processor.add_request(child, None, parent, index, queue)
            admitted.set()
            return queue

        engine = server.engine
        engine.add_request = add_request
        engine.output_processor = processor
        engine.engine_core = SimpleNamespace(abort_requests_async=AsyncMock())
        engine.log_requests = False
        engine.abort = partial(vllm_async_server.AsyncLLM.abort, engine)
        task = asyncio.create_task(server.generate([1, 2, 3], {"n": n}, "target"))
        await asyncio.wait_for(admitted.wait(), timeout=2)
        assert not task.done()
        ids = list(processor.external_req_ids["target"])
        assert len(ids) == n
        assert set(processor.parent_requests) == ({"internal"} if n > 1 else set())

        result = await server.abort_request("target", reset_prefix_cache=False)
        assert result["aborted"]
        output = await asyncio.wait_for(task, timeout=2)
        assert output.stop_reason == "aborted"
        assert not processor.parent_requests
        assert not processor.request_states and not processor.external_req_ids
        engine.engine_core.abort_requests_async.assert_awaited_once_with(ids)

    asyncio.run(main())


@pytest.mark.parametrize("failure", [None, "abort", "reset"])
def test_abort_request_reports_cache_failure_separately(failure):
    server = _make_server()
    processor = server.engine.output_processor
    processor.external_req_ids = {"r": ["r-1", "r-2"]}
    processor.request_states = {rid: SimpleNamespace(parent_req=None) for rid in processor.external_req_ids["r"]}
    server.engine.abort = AsyncMock(side_effect=RuntimeError("engine failed") if failure == "abort" else None)
    server.clear_kv_cache = AsyncMock(side_effect=RuntimeError("cache failed") if failure == "reset" else None)

    result = asyncio.run(server.abort_request("r"))

    server.engine.abort.assert_awaited_once_with(["r-1", "r-2"], internal=True)
    assert server.clear_kv_cache.await_count == int(failure != "abort")
    assert result["aborted"] == (failure != "abort")
    if failure == "reset":
        assert result["cache_reset_error"] == "cache failed"
    elif failure == "abort":
        assert result["error"] == "engine failed"
    else:
        assert result == {"aborted": True, "request_id": "r"}


@pytest.mark.parametrize("node_rank", [0, 1])
def test_abort_request_unknown_or_headless_is_a_noop(node_rank):
    server = _make_server(node_rank=node_rank)
    server.engine.output_processor.external_req_ids = {}
    server.engine.abort = AsyncMock()
    server.clear_kv_cache = AsyncMock()
    if node_rank:
        del server.engine
    assert not asyncio.run(server.abort_request("gone"))["aborted"]
    server.clear_kv_cache.assert_not_awaited()
    if not node_rank:
        server.engine.abort.assert_not_awaited()


def test_replica_abort_request_preserves_engine_error():
    replica = object.__new__(vllm_async_server.vLLMReplica)
    failure = {"aborted": False, "request_id": "r", "error": "engine failed"}
    replica.servers = [
        SimpleNamespace(abort_request=SimpleNamespace(remote=AsyncMock(return_value=result)))
        for result in [{"aborted": False, "request_id": "r"}, failure]
    ]
    assert asyncio.run(replica.abort_request("r")) == failure


def test_abort_all_requests_abort_only_leaves_admission_open():
    async def main():
        server = _make_server()
        server.engine.output_processor.request_states = {"r1": object(), "r2": object()}

        # Default reset_prefix_cache=True must not clear caches on the abort-only path.
        result = await server.abort_all_requests(abort_only=True)

        assert server._submission_paused is False
        assert server.engine.pause_calls == 0
        assert server.engine.abort_calls == [["r1", "r2"]]
        assert server.engine.drain_calls == 0
        assert server.engine.reset_prefix_calls == 0
        assert result["aborted_count"] == 2
        assert result["request_ids"] == ["r1", "r2"]

    asyncio.run(main())


def test_abort_all_requests_abort_only_releases_parallel_sampling_parents():
    """n>1 parents live outside request_states and must be aborted after children."""

    async def main():
        server = _make_server()
        server.engine.output_processor.request_states = {"0_p": object(), "1_p": object()}
        server.engine.output_processor.parent_requests = {"p": object()}

        result = await server.abort_all_requests(abort_only=True)

        assert server.engine.abort_calls == [["0_p", "1_p", "p"]]
        assert result["aborted_count"] == 2
        assert result["request_ids"] == ["0_p", "1_p"]
        assert server._submission_paused is False
        assert server.engine.pause_calls == 0

    asyncio.run(main())


def test_snapshot_rejects_pd_disaggregation():
    async def main():
        server = _make_server()
        server._disaggregation_role = "prefill"
        with pytest.raises(NotImplementedError, match="does not support PD disaggregation"):
            await server.snapshot()

    asyncio.run(main())


def test_snapshot_rejects_headless_node_without_touching_engine():
    async def main():
        server = _make_server(node_rank=1)
        del server.engine
        with pytest.raises(RuntimeError, match="requires the node-rank-0 AsyncLLM"):
            await server.snapshot()

    asyncio.run(main())


class _SelectedTokenServer(vllm_async_server.vLLMHttpServer):
    """Scores fixed token IDs at every response position without overriding generate()."""

    def _preprocess_sampling_params(self, sampling_params):
        sampling_params["logprob_token_ids"] = sampling_params.pop("selected_token_ids")

    def _postprocess_output(self, output, final_res, sampling_params):
        rows = final_res.outputs[0].logprobs if final_res.outputs else []
        ids = sampling_params.logprob_token_ids
        output.extra_fields["selected_logprobs"] = [[row[t].logprob for t in ids] for row in rows]
        return output


class _RejectingServer(vllm_async_server.vLLMHttpServer):
    def _preprocess_sampling_params(self, sampling_params):
        raise ValueError("unsupported request")


def _make_generating_server(monkeypatch, cls, outputs):
    server = _make_server(cls=cls)
    server.config = RolloutConfig(name="vllm", max_model_len=64, prompt_length=32, response_length=16)
    server.model_config = SimpleNamespace(processor=None, lora_rank=0, lora={})
    server.replica_rank = 0
    server.engine.outputs = outputs
    # Outside a Ray actor, get_runtime_context() would start a local cluster.
    monkeypatch.setattr(
        vllm_async_server.ray, "get_runtime_context", lambda: SimpleNamespace(get_actor_name=lambda: "test")
    )
    return server


def _request_output(token_ids, rows=None, *, finish_reason="stop"):
    completion = SimpleNamespace(
        token_ids=token_ids, logprobs=rows, finish_reason=finish_reason, routed_experts=None, num_preempted=0
    )
    return SimpleNamespace(outputs=[completion], num_cached_tokens=0, prompt_logprobs=None)


def test_generate_forwards_spec_decode_metrics(monkeypatch):
    result = _request_output([5, 9, 7])
    result.outputs[0].spec_decode_metrics = SimpleNamespace(
        to_dict=lambda: {"num_draft_tokens": 3, "num_accepted_draft_tokens": 1, "num_spec_steps": 2}
    )
    server = _make_generating_server(monkeypatch, vllm_async_server.vLLMHttpServer, [result])
    server.config = RolloutConfig(name="vllm", max_model_len=64, mtp=MtpConfig(enable=True, enable_rollout=True))

    output = asyncio.run(server.generate([1, 2, 3], {"max_tokens": 3}, "r"))
    assert output.extra_fields["spec_num_draft_tokens"] == 3
    assert output.extra_fields["spec_num_accepted_tokens"] == 1
    assert output.extra_fields["spec_num_verify_steps"] == 2


@pytest.mark.parametrize(("finish_reason", "stop_reason"), [("stop", "completed"), ("length", "length")])
def test_default_request_hooks_leave_generate_output_unchanged(monkeypatch, finish_reason, stop_reason):
    async def main():
        request_output = _request_output([5, 9], finish_reason=finish_reason)
        server = _make_generating_server(monkeypatch, vllm_async_server.vLLMHttpServer, [request_output])

        output = await server.generate([1, 2, 3], {"temperature": 1.0, "max_tokens": 2}, "r")

        assert server.engine.sampling_params[0].logprob_token_ids is None
        assert output.token_ids == [5, 9] and output.stop_reason == stop_reason
        assert output.extra_fields == {"global_steps": 7, "min_global_steps": 7, "num_cached_tokens": 0}
        assert server.engine.closed == 1
        assert server._admitting == 0

    asyncio.run(main())


@pytest.mark.parametrize(
    ("n", "caller_kind", "expected_kind"),
    [
        (None, None, RequestOutputKind.FINAL_ONLY),
        (1, None, RequestOutputKind.FINAL_ONLY),
        (None, RequestOutputKind.CUMULATIVE, RequestOutputKind.CUMULATIVE),
        (2, None, RequestOutputKind.CUMULATIVE),
    ],
)
def test_generate_requests_only_the_final_output_for_single_completions(monkeypatch, n, caller_kind, expected_kind):
    """generate() reads only the finished output, so a single-completion request asks vLLM for FINAL_ONLY.

    A caller's output_kind is kept. With n > 1, FINAL_ONLY would reorder outputs by sample index and change
    which completion generate() reads, so vLLM's default is left in place.
    """

    async def main():
        server = _make_generating_server(monkeypatch, vllm_async_server.vLLMHttpServer, [_request_output([5, 9])])
        sampling_params = {"temperature": 1.0, "max_tokens": 2}
        if n is not None:
            sampling_params["n"] = n
        if caller_kind is not None:
            sampling_params["output_kind"] = caller_kind

        output = await server.generate([1, 2, 3], sampling_params, "r")

        assert server.engine.sampling_params[0].output_kind == expected_kind
        assert output.token_ids == [5, 9] and output.stop_reason == "completed"

    asyncio.run(main())


@pytest.mark.parametrize(
    ("hook_updates", "expected_kind"),
    [
        ({"n": 2}, RequestOutputKind.CUMULATIVE),
        ({"output_kind": RequestOutputKind.CUMULATIVE}, RequestOutputKind.CUMULATIVE),
    ],
)
def test_generate_respects_preprocess_hook_n_and_output_kind(monkeypatch, hook_updates, expected_kind):
    """output_kind defaulting runs after _preprocess_sampling_params, so hook overrides win."""

    class _HookServer(vllm_async_server.vLLMHttpServer):
        def _preprocess_sampling_params(self, sampling_params):
            sampling_params.update(hook_updates)

    async def main():
        server = _make_generating_server(monkeypatch, _HookServer, [_request_output([5, 9])])
        output = await server.generate([1, 2, 3], {"temperature": 1.0, "max_tokens": 2}, "r")

        assert server.engine.sampling_params[0].output_kind == expected_kind
        assert output.token_ids == [5, 9] and output.stop_reason == "completed"

    asyncio.run(main())


class _QueuedEngine(_FakeEngine):
    """Engine whose requests land in the (fake) scheduler but are never scheduled.

    Models a request stuck in vLLM's WAITING queue because the batch is larger than
    max_num_seqs: add_request() returns immediately, but no output is ever produced
    until pause_generation(abort) finishes the request.
    """

    def __init__(self):
        super().__init__()
        self.queues: dict[str, asyncio.Queue] = {}
        self.aborted: list[str] = []
        self.engine_aborts: list[tuple[str, bool]] = []

    async def add_request(self, request_id, prompt, params, **kwargs):
        q = asyncio.Queue()
        self.queues[request_id] = q
        self.output_processor.request_states[request_id] = object()

        engine = self
        internal_id = f"{request_id}-internal"  # vLLM's internal request id, which differs from the caller's

        class _Collector:
            request_id = internal_id

            def get_nowait(self_inner):
                try:
                    return q.get_nowait()
                except asyncio.QueueEmpty:
                    return None

            async def get(self_inner):
                return await q.get()

            def close(self_inner):
                engine.closed += 1

        return _Collector()

    async def pause_generation(self, **kwargs):
        await super().pause_generation(**kwargs)
        # abort mode: every in-flight request finishes with an empty output.
        for rid, q in self.queues.items():
            self.aborted.append(rid)
            q.put_nowait(SimpleNamespace(finished=True, outputs=[]))
        self.output_processor.request_states.clear()

    async def abort(self, request_id, internal=False):
        self.engine_aborts.append((request_id, internal))


def _make_queued_server():
    server = _make_server()
    server.engine = _QueuedEngine()
    server.engine.server = server
    return server


def test_abort_is_not_blocked_by_requests_waiting_for_their_first_token():
    # Regression: the barrier used to be released on the first *token*, so requests parked
    # in the scheduler's WAITING queue held _admitting > 0 and abort_all_requests() could
    # not pause the engine until every one of them had been scheduled and prefilled.
    async def main():
        server = _make_queued_server()

        async def submit(rid):
            assert await server._park_until_admitted(rid) is None
            return await server._generate_admitted(
                prompt={"prompt_token_ids": [1]},
                sampling_params=SimpleNamespace(),
                request_id=rid,
                lora_request=None,
                priority=0,
            )

        tasks = [asyncio.create_task(submit(f"r{i}")) for i in range(8)]
        await asyncio.sleep(0.05)

        assert server._admitting == 0, "barrier must be released once add_request returns"
        assert len(server.engine.queues) == 8, "all requests reached the engine"
        assert not any(t.done() for t in tasks), "requests are still waiting for tokens"

        await asyncio.wait_for(server.abort_all_requests(), timeout=1)

        assert server.engine.pause_calls == 1
        assert server.engine.admitting_at_pause == 0
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=1)
        assert all(r.finished and r.outputs == [] for r in results), "aborted requests return empty"
        assert sorted(server.engine.aborted) == sorted(f"r{i}" for i in range(8))
        # Requests that finish normally close their collectors and are not aborted again.
        assert server.engine.closed == 8 and server.engine.engine_aborts == []
        assert server._admitting == 0

    asyncio.run(main())


def test_request_hooks_add_selected_token_scores_without_overriding_generate(monkeypatch):
    async def main():
        rows = [{5: Logprob(logprob=-0.1, rank=1), 7: Logprob(logprob=-2.3, rank=2)}]
        server = _make_generating_server(monkeypatch, _SelectedTokenServer, [_request_output([5], rows)])

        output = await server.generate([1, 2, 3], {"selected_token_ids": [7, 5]}, "r")

        assert server.engine.sampling_params[0].logprob_token_ids == [7, 5]
        assert output.extra_fields["selected_logprobs"] == [[-2.3, -0.1]]
        assert output.log_probs is None
        assert server._admitting == 0, "the output hook runs after the admission is released"

    asyncio.run(main())


def test_preprocess_hook_error_fails_request_before_admission(monkeypatch):
    async def main():
        server = _make_generating_server(monkeypatch, _RejectingServer, [_request_output([5])])

        with pytest.raises(ValueError, match="unsupported request"):
            await server.generate([1, 2, 3], {}, "r")

        assert server.engine.sampling_params == [], "a rejected request must never reach the engine"
        assert server._admitting == 0

    asyncio.run(main())


def test_output_hook_runs_for_requests_aborted_with_empty_outputs(monkeypatch):
    async def main():
        aborted = SimpleNamespace(outputs=[])
        server = _make_generating_server(monkeypatch, _SelectedTokenServer, [aborted])

        output = await server.generate([1, 2, 3], {"selected_token_ids": [7]}, "r")

        assert output.stop_reason == "aborted" and output.token_ids == []
        assert output.extra_fields["selected_logprobs"] == []
        assert server._admitting == 0

    asyncio.run(main())


def test_cancelled_request_releases_barrier_and_aborts_in_engine():
    async def main():
        server = _make_queued_server()
        assert await server._park_until_admitted("r1") is None
        task = asyncio.create_task(
            server._generate_admitted(
                prompt={"prompt_token_ids": [1]},
                sampling_params=SimpleNamespace(),
                request_id="r1",
                lora_request=None,
                priority=0,
            )
        )
        await asyncio.sleep(0.05)
        assert server._admitting == 0

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Aborted by vLLM's internal id, as AsyncLLM.generate() does, and the collector is closed.
        assert server.engine.engine_aborts == [("r1-internal", True)], "cancellation must drop the request"
        assert server.engine.closed == 1
        assert server._admitting == 0

    asyncio.run(main())


def _salted(server):
    server.config = RolloutConfig(
        name="vllm",
        max_model_len=64,
        prompt_length=32,
        response_length=16,
        external_kv_cache_invalidation="salt",
        prefix_cache_namespace="run",
    )
    return server


def _locally_salted(server, carried_max_age=0):
    server.config = RolloutConfig(
        name="vllm",
        max_model_len=64,
        prompt_length=32,
        response_length=16,
        external_kv_cache_invalidation="reset",
        prefix_cache_salt=PrefixCacheSaltConfig(enable=True, carried_max_age=carried_max_age),
        prefix_cache_namespace="run",
    )
    return server


def test_salt_request_parked_across_weight_update_uses_new_version(monkeypatch):
    async def main():
        server = _salted(_make_generating_server(monkeypatch, vllm_async_server.vLLMHttpServer, [_request_output([5])]))
        await server.abort_all_requests()

        task = asyncio.create_task(server.generate([1, 2, 3], {}, "parked"))
        await asyncio.sleep(0.05)
        assert not task.done()

        await server.set_global_steps(8)
        await server.resume_generation()
        await asyncio.wait_for(task, timeout=5)

        assert server.engine.prompts[0]["cache_salt"] == "run:8"

    asyncio.run(main())


def test_request_spanning_a_keep_mode_weight_update_reports_its_start_version(monkeypatch):
    """A weight sync that keeps in-flight requests can land mid-request: report start and end versions."""

    async def main():
        server = _salted(_make_generating_server(monkeypatch, vllm_async_server.vLLMHttpServer, [_request_output([5])]))
        generate_admitted = server._generate_admitted

        async def weights_change_mid_request(**kwargs):
            await server.set_global_steps(8)
            return await generate_admitted(**kwargs)

        monkeypatch.setattr(server, "_generate_admitted", weights_change_mid_request)

        output = await server.generate([1, 2, 3], {}, "spans")

        assert server.engine.prompts[0]["cache_salt"] == "run:7"
        assert output.extra_fields["min_global_steps"] == 7
        assert output.extra_fields["global_steps"] == 8

    asyncio.run(main())


def test_request_admitted_before_the_first_weight_version_reports_the_end_version(monkeypatch):
    """Admitted while global_steps is still None and finished after the first set_global_steps: the start version
    falls back to the end version, so a client's setdefault() never keeps None."""

    async def main():
        server = _make_generating_server(monkeypatch, vllm_async_server.vLLMHttpServer, [_request_output([5])])
        server.global_steps = None
        generate_admitted = server._generate_admitted

        async def first_version_mid_request(**kwargs):
            await server.set_global_steps(0)
            return await generate_admitted(**kwargs)

        monkeypatch.setattr(server, "_generate_admitted", first_version_mid_request)

        output = await server.generate([1, 2, 3], {}, "early")

        assert output.extra_fields["min_global_steps"] == 0
        assert output.extra_fields["global_steps"] == 0

    asyncio.run(main())


def test_carried_salt_pins_a_session_to_its_first_version_up_to_the_max_age(monkeypatch):
    """With prefix_cache_salt.carried_max_age, a session keeps the salt of its first admitted version (so its later
    turns reuse their own history KV) until that version is too old; other and new sessions use the current version.
    Works with external_kv_cache_invalidation='reset' (no external KV side effects)."""

    async def main():
        outputs = [_request_output([5]) for _ in range(5)]
        server = _locally_salted(
            _make_generating_server(monkeypatch, vllm_async_server.vLLMHttpServer, outputs),
            carried_max_age=2,
        )

        async def turn(session):
            server.engine.outputs = [_request_output([5])]
            return await server.generate([1, 2, 3], {}, f"{session}-{len(server.engine.prompts)}", session_id=session)

        first = await turn("episode")  # admitted at 7: pins 7
        await server.set_global_steps(8)
        second = await turn("episode")  # 1 version old: still 7
        other = await turn("other")  # a new session at 8 never matches 7
        await server.set_global_steps(10)
        third = await turn("episode")  # 3 versions old > 2: re-pinned to 10

        salts = [prompt["cache_salt"] for prompt in server.engine.prompts]
        assert salts == ["run:7", "run:7", "run:8", "run:10"]
        assert [o.extra_fields["salt_global_steps"] for o in (first, second, other, third)] == [7, 7, 8, 10]
        # The admission version is still reported as the start version, independent of the pinned salt.
        assert second.extra_fields["min_global_steps"] == 8

    asyncio.run(main())


def test_carried_salt_is_shared_by_sessions_pinned_to_the_same_version(monkeypatch):
    """The salt holds the version, not the session: two sessions started at version 7 both keep "run:7" at version 8
    (sharing a common prefix such as the system prompt), while a session started at 8 does not match them."""

    async def main():
        server = _locally_salted(
            _make_generating_server(monkeypatch, vllm_async_server.vLLMHttpServer, [_request_output([5])]),
            carried_max_age=2,
        )

        async def turn(session):
            server.engine.outputs = [_request_output([5])]
            await server.generate([1, 2, 3], {}, f"{session}-{len(server.engine.prompts)}", session_id=session)

        await turn("a")
        await turn("b")
        await server.set_global_steps(8)
        await turn("a")
        await turn("b")
        await turn("c")
        assert [prompt["cache_salt"] for prompt in server.engine.prompts] == [
            "run:7",
            "run:7",
            "run:7",
            "run:7",
            "run:8",
        ]

    asyncio.run(main())


def test_carried_salt_session_map_is_bounded(monkeypatch):
    """Many sessions without a weight sync (e.g. a long evaluation) cannot grow the pinned-session map unbounded."""
    monkeypatch.setattr(vllm_async_server, "_MAX_PINNED_SESSIONS", 3)
    server = _locally_salted(
        _make_generating_server(monkeypatch, vllm_async_server.vLLMHttpServer, []), carried_max_age=2
    )
    for i in range(10):
        server._session_salt_version(f"s{i}", 7)
    assert list(server._session_salt_versions) == ["s7", "s8", "s9"]


@pytest.mark.parametrize("helper", [_salted, _locally_salted])
def test_carried_salt_is_off_by_default(monkeypatch, helper):
    async def main():
        server = helper(_make_generating_server(monkeypatch, vllm_async_server.vLLMHttpServer, [_request_output([5])]))
        await server.generate([1, 2, 3], {}, "r0", session_id="episode")
        await server.set_global_steps(8)
        server.engine.outputs = [_request_output([5])]
        await server.generate([1, 2, 3], {}, "r1", session_id="episode")
        assert [prompt["cache_salt"] for prompt in server.engine.prompts] == ["run:7", "run:8"]

    asyncio.run(main())


def test_prefix_cache_salt_config_validation():
    with pytest.raises(ValueError, match="carried_max_age must be >= 0"):
        PrefixCacheSaltConfig(enable=True, carried_max_age=-1)

    with pytest.raises(ValueError, match="requires rollout.prefix_cache_salt.enable=True"):
        RolloutConfig(
            name="vllm",
            max_model_len=64,
            prompt_length=32,
            response_length=16,
            prefix_cache_salt=PrefixCacheSaltConfig(enable=False, carried_max_age=2),
        )

    # Carrying a salt across weight updates must not silently weaken external_kv_cache_invalidation='salt'.
    with pytest.raises(ValueError, match="cannot be combined with external_kv_cache_invalidation='salt'"):
        RolloutConfig(
            name="vllm",
            max_model_len=64,
            prompt_length=32,
            response_length=16,
            external_kv_cache_invalidation="salt",
            prefix_cache_salt=PrefixCacheSaltConfig(enable=True, carried_max_age=2),
        )

    # Mapping/dict input is coerced to PrefixCacheSaltConfig cleanly.
    cfg = RolloutConfig(
        name="vllm",
        max_model_len=64,
        prompt_length=32,
        response_length=16,
        prefix_cache_salt={
            "_target_": "verl.workers.config.PrefixCacheSaltConfig",
            "enable": True,
            "carried_max_age": 3,
        },
    )
    assert isinstance(cfg.prefix_cache_salt, PrefixCacheSaltConfig)
    assert cfg.prefix_cache_salt.enable is True and cfg.prefix_cache_salt.carried_max_age == 3

    # Local salting does not trigger external KV connector compatibility checks.
    cfg_with_unrecognized_connector = RolloutConfig(
        name="vllm",
        max_model_len=64,
        prompt_length=32,
        response_length=16,
        external_kv_cache_invalidation="reset",
        prefix_cache_salt=PrefixCacheSaltConfig(enable=True, carried_max_age=2),
        engine_kwargs={"vllm": {"kv_transfer_config": {"kv_connector": "CustomConnector"}}},
    )
    assert cfg_with_unrecognized_connector.prefix_cache_salt.enable is True

    # PD disaggregation is rejected for local salting just as for external salting.
    with pytest.raises(ValueError, match="does not support PD disaggregation"):
        RolloutConfig(
            name="vllm",
            max_model_len=64,
            prompt_length=32,
            response_length=16,
            prefix_cache_salt=PrefixCacheSaltConfig(enable=True),
            disaggregation={"enabled": True},
        )


def test_carried_salt_requires_vllm_backend():
    with pytest.raises(ValueError, match="only supported for rollout.name='vllm'"):
        RolloutConfig(
            name="sglang",
            max_model_len=64,
            prompt_length=32,
            response_length=16,
            prefix_cache_salt=PrefixCacheSaltConfig(enable=True, carried_max_age=2),
        )
    # Strict per-version local salting (carried_max_age=0) stays valid for non-vLLM backends.
    cfg = RolloutConfig(
        name="sglang",
        max_model_len=64,
        prompt_length=32,
        response_length=16,
        prefix_cache_salt=PrefixCacheSaltConfig(enable=True, carried_max_age=0),
    )
    assert cfg.prefix_cache_salt.enable is True and cfg.prefix_cache_salt.carried_max_age == 0


def test_carried_salt_rejects_full_determinism_and_never_pins_det_sessions(monkeypatch):
    with pytest.raises(ValueError, match="not supported with full_determinism=True"):
        RolloutConfig(
            name="vllm",
            max_model_len=64,
            prompt_length=32,
            response_length=16,
            prefix_cache_salt=PrefixCacheSaltConfig(enable=True, carried_max_age=2),
            full_determinism=True,
        )
    # Age 0 stays valid with full_determinism=True.
    cfg = RolloutConfig(
        name="vllm",
        max_model_len=64,
        prompt_length=32,
        response_length=16,
        prefix_cache_salt=PrefixCacheSaltConfig(enable=True, carried_max_age=0),
        full_determinism=True,
    )
    assert cfg.full_determinism is True

    # Defense-in-depth: even if full_determinism or external_kv_cache_invalidation='salt' is set on a
    # non-validated config object, _session_salt_version must never pin sessions.
    server = _make_generating_server(monkeypatch, vllm_async_server.vLLMHttpServer, [])
    server.config = SimpleNamespace(
        external_kv_cache_invalidation="reset",
        prefix_cache_namespace="run",
        prefix_cache_salt=SimpleNamespace(enable=True, carried_max_age=2),
        full_determinism=True,
    )
    assert server._session_salt_version("det-0", 7) == 7
    assert server._session_salt_version("det-0", 8) == 8
    assert "_session_salt_versions" not in server.__dict__

    server.config = SimpleNamespace(
        external_kv_cache_invalidation="salt",
        prefix_cache_namespace="run",
        prefix_cache_salt=SimpleNamespace(enable=True, carried_max_age=2),
        full_determinism=False,
    )
    assert server._session_salt_version("ep-0", 7) == 7
    assert server._session_salt_version("ep-0", 8) == 8
    assert "_session_salt_versions" not in server.__dict__


def test_local_prefix_cache_salt_decoupled_from_external_kv_connector_reset(monkeypatch):
    """Enabling prefix_cache_salt with external_kv_cache_invalidation='reset' must keep reset_connector=True
    on abort/clear/sleep while still failing closed on the admission gate barrier."""
    monkeypatch.setattr(vllm_async_server, "_GATE_BARRIER_TIMEOUT_S", 0.05)

    async def main():
        cfg = RolloutConfig(
            name="vllm",
            free_cache_engine=True,
            external_kv_cache_invalidation="reset",
            prefix_cache_salt=PrefixCacheSaltConfig(enable=True, carried_max_age=2),
        )
        server = _make_server()
        server.config = cfg
        await server.abort_all_requests()
        assert server.engine.pause_kwargs[0]["clear_cache"] is True
        assert server.engine.reset_connector_args == []

        await server.clear_kv_cache()
        assert server.engine.reset_connector_args == [True]

        server.rollout_mode = vllm_async_server.RolloutMode.HYBRID
        server.model_config = SimpleNamespace(lora_rank=0, lora={})
        server.engine = _SleepEngineKeepsConnector()
        await server.sleep()
        assert len(server.engine.sleep_calls) == 1
        assert server.engine.sleep_calls[0]["reset_connector"] is True

        # Gate barrier timeout still fails closed when local salting is enabled.
        server_barrier = _make_server()
        server_barrier.config = cfg
        server_barrier._admitting = 1
        with pytest.raises(RuntimeError, match="barrier timed out"):
            await server_barrier.abort_all_requests()
        assert server_barrier.engine.pause_calls == 0

    asyncio.run(main())


@pytest.mark.parametrize("mode,clear_cache,reset_connector", [("reset", True, []), ("salt", False, [False])])
def test_abort_keeps_external_kv_store_only_when_salted(mode, clear_cache, reset_connector):
    async def main():
        server = _make_server()
        server.config = RolloutConfig(name="vllm", external_kv_cache_invalidation=mode)

        await server.abort_all_requests()

        assert server.engine.pause_kwargs[0]["clear_cache"] is clear_cache
        assert server.engine.reset_connector_args == reset_connector

    asyncio.run(main())


@pytest.mark.parametrize("mode,reset_connector", [("reset", True), ("salt", False)])
def test_clear_kv_cache_resets_connector_only_in_reset_mode(mode, reset_connector):
    async def main():
        server = _make_server()
        server.config = RolloutConfig(name="vllm", external_kv_cache_invalidation=mode)

        await server.clear_kv_cache()

        assert server.engine.reset_connector_args == [reset_connector]

    asyncio.run(main())


def test_salt_barrier_timeout_fails_closed(monkeypatch):
    # Under "salt" a straggling admission would run on the new weights with its old salt.
    monkeypatch.setattr(vllm_async_server, "_GATE_BARRIER_TIMEOUT_S", 0.05)

    async def main():
        server = _make_server()
        server.config = RolloutConfig(name="vllm", external_kv_cache_invalidation="salt")
        server._admitting = 1

        with pytest.raises(RuntimeError, match="barrier timed out"):
            await server.abort_all_requests()
        assert server.engine.pause_calls == 0

    asyncio.run(main())


class _SleepEngine:
    def __init__(self):
        self.sleep_calls = []

    async def sleep(self, level=1, mode="abort"):
        self.sleep_calls.append({"level": level})

    async def wake_up(self, tags=None):
        pass

    async def reset_encoder_cache(self):
        pass


class _SleepEngineKeepsConnector(_SleepEngine):
    async def sleep(self, level=1, mode="abort", reset_connector=True):
        self.sleep_calls.append({"level": level, "reset_connector": reset_connector})


@pytest.mark.parametrize(
    "rollout_mode,method", [("COLOCATED", "sleep"), ("HYBRID", "sleep"), ("STANDALONE", "release")]
)
@pytest.mark.parametrize(
    "mode,engine_cls,expected_reset",
    [
        ("salt", _SleepEngineKeepsConnector, False),  # vLLM with reset_connector: keep the store
        ("reset", _SleepEngineKeepsConnector, True),  # reset mode keeps vLLM's default
        ("salt", _SleepEngine, "unsupported"),  # older vLLM: plain sleep, warned
    ],
)
def test_sleep_keeps_external_kv_store_only_when_salted(rollout_mode, method, mode, engine_cls, expected_reset):
    async def main():
        server = _make_server()
        server.config = RolloutConfig(name="vllm", free_cache_engine=True, external_kv_cache_invalidation=mode)
        server.rollout_mode = vllm_async_server.RolloutMode[rollout_mode]
        server.model_config = SimpleNamespace(lora_rank=0, lora={})
        server.engine = engine_cls()

        await (server.release_kv_cache() if method == "release" else server.sleep())

        (call,) = server.engine.sleep_calls
        assert call.get("reset_connector", "unsupported") == expected_reset

    asyncio.run(main())


def test_local_prefix_cache_reset_drops_carried_session_pins():
    """An abort-and-reset sync clears the local prefix cache, so carried session pins from before the reset
    must be dropped; keep-mode pauses never call abort_all_requests(reset_prefix_cache=True) or clear_kv_cache."""

    class _ResetEngine:
        def __init__(self):
            self.output_processor = SimpleNamespace(request_states={})

        async def pause_generation(self, **kwargs):
            pass

        async def reset_prefix_cache(self, reset_connector=True):
            return True

        async def reset_mm_cache(self):
            pass

        async def reset_encoder_cache(self):
            pass

    async def main():
        cfg = RolloutConfig(
            name="vllm",
            free_cache_engine=True,
            external_kv_cache_invalidation="reset",
            prefix_cache_salt=PrefixCacheSaltConfig(enable=True, carried_max_age=3),
        )
        server = _make_server()
        server.config = cfg
        server.engine = _ResetEngine()

        assert server._session_salt_version("ep-1", 5) == 5
        assert server._session_salt_versions["ep-1"] == 5

        # abort_all_requests(reset_prefix_cache=False) preserves pins (cache not cleared).
        await server.abort_all_requests(reset_prefix_cache=False)
        assert server._session_salt_version("ep-1", 6) == 5

        # abort_all_requests(reset_prefix_cache=True) clears local cache and drops carried pins.
        await server.abort_all_requests(reset_prefix_cache=True)
        assert "_session_salt_versions" not in server.__dict__
        assert server._session_salt_version("ep-1", 6) == 6

        # clear_kv_cache() also drops carried pins.
        await server.clear_kv_cache()
        assert "_session_salt_versions" not in server.__dict__
        assert server._session_salt_version("ep-1", 7) == 7

    asyncio.run(main())
