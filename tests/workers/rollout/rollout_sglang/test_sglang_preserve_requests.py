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
"""GPU test: SGLang serves an in-flight request across a full weight update without flushing KV.

The request starts under version N, pauses in place for the real NCCL weight update, and
finishes under version N+1. Native scheduler observations record the request's actual forward
positions, the weight digest before/after, and every weight-update request's no-flush/no-abort
flags. A versioned cache_salt then isolates the old prefix from a post-update request, and a
second update injects a failure to verify the manager never publishes the next step or resumes
generation with dirty weights.

Usage (1 sender + TP rollout GPUs):
  SGLANG_PRESERVE_TEST_TP=2 pytest tests/workers/rollout/rollout_sglang/test_sglang_preserve_requests.py -v -s

Environment overrides:
  SGLANG_PRESERVE_TEST_TP - SGLang tensor parallel size (default 1; requires 1 + TP GPUs)
  SGLANG_PRESERVE_TEST_MODEL_PATH - model path (default ~/models/Qwen/Qwen2.5-0.5B-Instruct)
  SGLANG_PRESERVE_TEST_EVIDENCE - optional path to write the structured evidence JSON
"""

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("sglang")

import ray
import torch
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqOutput
from sglang.srt.managers.scheduler import Scheduler as NativeScheduler
from sglang.srt.runtime_context import get_parallel

from tests.checkpoint_engine.test_utils import create_trainer_worker_group
from verl.checkpoint_engine import CheckpointEngineManager
from verl.single_controller.ray import RayResourcePool
from verl.single_controller.ray.base import split_resource_pool
from verl.workers.config import CheckpointEngineConfig, HFModelConfig, RolloutConfig
from verl.workers.rollout.sglang.async_sglang_server import SGLangHttpServer, SGLangReplica

MODEL_PATH = os.path.expanduser(os.getenv("SGLANG_PRESERVE_TEST_MODEL_PATH", "~/models/Qwen/Qwen2.5-0.5B-Instruct"))
TP_SIZE = int(os.getenv("SGLANG_PRESERVE_TEST_TP", "1"))
FAILURE_MARKER_ENV = "SGLANG_PRESERVE_TEST_FAILURE_MARKER"
PROMPT_IDS = list(range(1000, 1128))
LIVE_PROMPT_IDS = list(range(2000, 2128))


def _find_final_norm(model):
    for name, param in model.named_parameters():
        if name.endswith("model.norm.weight") or (name.endswith(".norm.weight") and "layernorm" not in name):
            return name, param
    raise RuntimeError("final model norm parameter not found")


def _tensor_digest(tensor):
    tensor = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def _weight_probe(model):
    name, param = _find_final_norm(model)
    tensor = param.detach().to(device="cpu", dtype=torch.float32)
    return {
        "name": name,
        "sha256": _tensor_digest(param),
        "sum": float(tensor.sum()),
        "max_abs": float(tensor.abs().max()),
    }


def _zero_sender_final_norm(worker):
    """Change one real trainer weight so the next full weight sync has an observable effect."""
    import contextlib

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    model = worker.engine.module
    context = (
        FSDP.summon_full_params(model, writeback=True, rank0_only=False)
        if isinstance(model, FSDP)
        else contextlib.nullcontext()
    )
    with context:
        name, param = _find_final_norm(model)
        with torch.no_grad():
            param.zero_()
    return name


class _ObservedWeightUpdater:
    """Proxy around slotted SchedulerWeightUpdaterManager to observe weight-update RPCs."""

    def __init__(self, updater, probe_events, failure_marker):
        self._updater = updater
        self._probe_events = probe_events
        self._failure_marker = failure_marker

    def __getattr__(self, name):
        return getattr(self._updater, name)

    def _call(self, method_name, recv_req):
        if (
            method_name == "update_weights_from_tensor"
            and self._failure_marker
            and os.path.exists(self._failure_marker)
        ):
            result = UpdateWeightsFromTensorReqOutput(success=False, message="test-injected weight update failure")
        else:
            result = getattr(self._updater, method_name)(recv_req)
        event = {"method": method_name, "success": bool(getattr(result, "success", False))}
        if method_name == "update_weights_from_tensor":
            event.update(
                flush_cache=bool(recv_req.flush_cache),
                abort_all_requests=bool(recv_req.abort_all_requests),
            )
        self._probe_events.append(event)
        return result

    def begin_weight_update(self, recv_req):
        return self._call("begin_weight_update", recv_req)

    def end_weight_update(self, recv_req):
        return self._call("end_weight_update", recv_req)

    def update_weights_from_tensor(self, recv_req):
        return self._call("update_weights_from_tensor", recv_req)


class _ObservedScheduler(NativeScheduler):
    """Read-only observations around the native scheduler and weight-update manager."""

    def __init__(self, *args, **kwargs):
        self._probe_history = []
        self._probe_events = []
        self._probe_context = None
        self._failure_marker = os.environ.get(FAILURE_MARKER_ENV)
        super().__init__(*args, **kwargs)
        self._instrument_forward()

    def init_weight_updater(self):
        # The request dispatcher binds these methods immediately afterwards.
        super().init_weight_updater()
        self.weight_updater = _ObservedWeightUpdater(self.weight_updater, self._probe_events, self._failure_marker)

    def _instrument_forward(self):
        runner = self.tp_worker.model_runner
        original_forward = runner.forward

        def observed_forward(forward_batch, *args, **kwargs):
            self._record_forward(forward_batch)
            return original_forward(forward_batch, *args, **kwargs)

        runner.forward = observed_forward

    def run_batch(self, batch, *args, **kwargs):
        context = {
            "rows": {int(req.kv.req_pool_idx): req.rid for req in batch.reqs},
            "records": [],
        }
        self._probe_context = context
        try:
            return super().run_batch(batch, *args, **kwargs)
        finally:
            self._probe_history.extend(context["records"])
            self._probe_context = None

    def _record_forward(self, forward_batch):
        context = self._probe_context
        if context is None:
            return
        try:
            rows = forward_batch.req_pool_indices.detach().cpu().tolist()
            positions = forward_batch.positions.detach().cpu().tolist()
            if forward_batch.forward_mode.is_decode():
                lengths = [1] * len(rows)
                mode = "decode"
            else:
                lengths = forward_batch.extend_seq_lens_cpu
                if lengths is None:
                    lengths = forward_batch.extend_seq_lens.detach().cpu().tolist()
                lengths = list(lengths)
                mode = "extend"
            if len(rows) != len(lengths) or sum(lengths) != len(positions):
                raise RuntimeError(f"bad forward layout rows={rows} lengths={lengths} n={len(positions)}")
            cursor = 0
            for row, length in zip(rows, lengths, strict=True):
                rid = context["rows"].get(int(row))
                if rid is not None:
                    context["records"].append(
                        {"rid": rid, "positions": positions[cursor : cursor + length], "mode": mode}
                    )
                cursor += length
        except Exception as exc:  # Included in the probe so an unexpected layout fails the test explicitly.
            context["records"].append({"rid": "__probe_error__", "error": f"{type(exc).__name__}: {exc}"})

    def _active_requests(self):
        batch = getattr(self, "running_batch", None)
        if batch is None:
            return []
        return [
            {
                "rid": req.rid,
                "output_len": len(req.output_ids),
                "cache_salt": req.cache_salt,
                "cached_tokens": int(req.cached_tokens),
                "finished": bool(req.finished()),
            }
            for req in batch.reqs
        ]

    def get_internal_state(self, recv_req):
        response = super().get_internal_state(recv_req)
        response.internal_state["preserve_probe"] = {
            "tp_rank": int(get_parallel().tp_rank),
            "tp_size": int(self.tp_size),
            "paused": bool(self.pause_state.paused),
            "active": self._active_requests(),
            "history": list(self._probe_history),
            "events": list(self._probe_events),
            "weight": _weight_probe(self.tp_worker.model_runner.model),
        }
        return response


def _observed_scheduler_process(*args, **kwargs):
    import sglang.srt.managers.scheduler as native

    native.Scheduler = _ObservedScheduler
    native.run_scheduler_process(*args, **kwargs)


class _ObservedServer(SGLangHttpServer):
    async def launch_server(self, *args, **kwargs):
        descriptor = Engine.__dict__["_launch_subprocesses"]
        original_launch = Engine._launch_subprocesses

        def observed_launch(**launch_kwargs):
            # Resolve by module import so multiprocessing(spawn) pickles the real module
            # attribute even when Ray serialized _ObservedServer by value.
            import importlib

            try:
                mod = importlib.import_module("tests.workers.rollout.rollout_sglang.test_sglang_preserve_requests")
            except ModuleNotFoundError:
                mod = importlib.import_module("test_sglang_preserve_requests")
            launch_kwargs["run_scheduler_process_func"] = mod._observed_scheduler_process
            return original_launch(**launch_kwargs)

        Engine._launch_subprocesses = staticmethod(observed_launch)
        try:
            await super().launch_server(*args, **kwargs)
        finally:
            Engine._launch_subprocesses = descriptor

    async def observed_probe(self):
        states = await self.tokenizer_manager.get_internal_state()
        return [state["preserve_probe"] for state in states if "preserve_probe" in state]

    async def install_cached_recorder(self):
        self._recorded_cached_tokens = {}
        original = self.tokenizer_manager.generate_request

        async def wrapped(obj, request=None):
            async for output in original(obj, request):
                rid = getattr(obj, "rid", None)
                if rid is not None:
                    self._recorded_cached_tokens.setdefault(rid, []).append(
                        int(output.get("meta_info", {}).get("cached_tokens", 0))
                    )
                yield output

        self.tokenizer_manager.generate_request = wrapped

    async def cached_tokens_for(self, rid):
        return self._recorded_cached_tokens.get(rid)

    async def current_global_steps(self):
        return self.global_steps

    async def cleanup_owned_engine(self):
        try:
            self._attached = False
            Engine.shutdown(self)
        except Exception as exc:  # Still kill only this actor's children when shutdown state differs.
            from sglang.srt.utils import kill_process_tree

            kill_process_tree(os.getpid(), include_parent=False, wait_timeout=30)
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return {"ok": True}


class _ObservedReplica(SGLangReplica):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(_ObservedServer)
        self.at_pause = None
        self.before_resume = None
        self.resume_calls = 0

    async def pause_generation(self):
        await super().pause_generation()
        for _ in range(100):
            self.at_pause = await self.servers[0].observed_probe.remote()
            if self.at_pause and all(probe["paused"] for probe in self.at_pause):
                break
            await asyncio.sleep(0.01)
        else:
            raise RuntimeError("scheduler did not report paused state after in-place pause")

    async def resume_generation(self):
        self.before_resume = await self.servers[0].observed_probe.remote()
        self.resume_calls += 1
        await super().resume_generation()


def _by_rank(probes, tp_size):
    by_rank = {probe["tp_rank"]: probe for probe in probes}
    # SGLang's TokenizerManager reports internal state from each DP rank's TP leader (rank 0).
    assert 0 in by_rank, f"expected TP leader rank 0, got {sorted(by_rank)}"
    assert all(probe["tp_size"] == tp_size for probe in by_rank.values()), (
        f"expected tp_size={tp_size}, got {[probe['tp_size'] for probe in by_rank.values()]}"
    )
    return by_rank


def _live_positions(probe, rid):
    error = next((record for record in probe["history"] if record["rid"] == "__probe_error__"), None)
    assert error is None, f"native forward probe failed: {error}"
    positions = []
    for record in probe["history"]:
        if record["rid"] == rid:
            positions.extend(record["positions"])
    return positions


async def _run_preserved_update(model_path, tp_size, marker):
    checkpoint_config = CheckpointEngineConfig(backend="nccl", update_weights_bucket_megabytes=64)
    sglang_engine_kwargs = {"disable_overlap_schedule": True}
    attention_backend = os.getenv("SGLANG_PRESERVE_TEST_ATTENTION_BACKEND")
    if attention_backend:
        sglang_engine_kwargs["attention_backend"] = attention_backend
    rollout_config = RolloutConfig(
        name="sglang",
        mode="async",
        tensor_model_parallel_size=tp_size,
        prompt_length=128,
        response_length=1536,
        max_model_len=2048,
        max_num_seqs=4,
        max_num_batched_tokens=2048,
        enforce_eager=True,
        preserve_kv_cache=True,
        prefix_cache_mode="versioned",
        enable_prefix_caching=True,
        gpu_memory_utilization=0.35,
        checkpoint_engine=checkpoint_config,
        engine_kwargs={"sglang": sglang_engine_kwargs},
    )
    model_config = HFModelConfig(
        path=model_path,
        use_remove_padding=True,
        override_config={"attn_implementation": "sdpa"},
    )
    required_gpus = 1 + tp_size
    resource_pool = RayResourcePool(process_on_nodes=[required_gpus], max_colocate_count=2)
    trainer_pool, rollout_pool = split_resource_pool(resource_pool, [1, tp_size])
    actor_wg = create_trainer_worker_group(trainer_pool, model_config, checkpoint_config)
    actor_wg.reset()

    replica = _ObservedReplica(
        replica_rank=0,
        config=rollout_config,
        model_config=model_config,
        gpus_per_node=required_gpus,
    )
    await replica.init_standalone(rollout_pool)
    handle = replica._server_handle
    manager = CheckpointEngineManager(config=checkpoint_config, actor_wg=actor_wg, replicas=[replica])
    try:
        await manager.update_weights(global_steps=0)
        await handle.install_cached_recorder.remote()
        replica.at_pause = replica.before_resume = None
        replica.resume_calls = 0

        probe_sampling = {"temperature": 0.0, "max_tokens": 8, "ignore_eos": True, "logprobs": True}
        baseline_first = await handle.generate.remote(PROMPT_IDS, dict(probe_sampling), "baseline-first")
        baseline_cached_first = await handle.cached_tokens_for.remote("baseline-first")
        baseline_again = await handle.generate.remote(PROMPT_IDS, dict(probe_sampling), "baseline-again")
        baseline_cached_again = await handle.cached_tokens_for.remote("baseline-again")
        assert baseline_cached_first[-1] == 0, f"fresh prompt unexpectedly hit: {baseline_cached_first}"
        assert baseline_cached_again[-1] > 0, f"same-version prompt did not hit: {baseline_cached_again}"
        assert baseline_again.token_ids == baseline_first.token_ids
        baseline_salt = baseline_first.extra_fields["cache_salt"]

        mutated_name = ray.get(actor_wg.workers[0].__ray_call__.remote(_zero_sender_final_norm))
        assert mutated_name, "sender did not report its changed weight"

        rid = "preserve-in-flight"
        live_request = handle.generate.remote(
            LIVE_PROMPT_IDS,
            {"temperature": 0.0, "max_tokens": 1536, "ignore_eos": True},
            rid,
        )
        active = None
        seen_active = False
        for _ in range(1000):
            probes = _by_rank(await handle.observed_probe.remote(), tp_size)
            active = next((req for req in probes[0]["active"] if req["rid"] == rid), None)
            if active is not None:
                seen_active = True
                if 1 <= active["output_len"] < 1200:
                    break
            elif seen_active:
                raise AssertionError("request finished before reaching the in-flight weight-update window")
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("request never reached the in-flight weight-update window")

        metrics = await asyncio.wait_for(manager.update_weights(global_steps=1), timeout=180)
        assert isinstance(metrics, dict)
        live_output = await asyncio.wait_for(live_request, timeout=120)
        assert live_output.stop_reason != "abort", "in-place pause must not abort the in-flight request"
        assert len(live_output.token_ids) == 1536
        assert live_output.extra_fields["min_global_steps"] == 0
        assert live_output.extra_fields["max_global_steps"] == 1
        assert replica.resume_calls == 1
        assert replica.at_pause is not None and replica.before_resume is not None

        pause = _by_rank(replica.at_pause, tp_size)
        before_resume = _by_rank(replica.before_resume, tp_size)
        final_probes = _by_rank(await handle.observed_probe.remote(), tp_size)
        weights_before = {rank: probe["weight"] for rank, probe in pause.items()}
        weights_after = {rank: probe["weight"] for rank, probe in before_resume.items()}
        assert all(probe["paused"] for probe in pause.values())
        assert all(probe["paused"] for probe in before_resume.values())
        assert all(weights_before[r]["sha256"] != weights_after[r]["sha256"] for r in weights_before)
        assert all(weights_after[r]["sum"] == 0 and weights_after[r]["max_abs"] == 0 for r in weights_after)
        assert all(any(req["rid"] == rid for req in probe["active"]) for probe in pause.values())
        assert all(any(req["rid"] == rid for req in probe["active"]) for probe in before_resume.values())
        assert all(
            next(req for req in probe["active"] if req["rid"] == rid)["output_len"]
            == next(req for req in pause[rank]["active"] if req["rid"] == rid)["output_len"]
            for rank, probe in before_resume.items()
        )

        expected_positions = list(range(len(LIVE_PROMPT_IDS) + len(live_output.token_ids) - 1))
        for probe in final_probes.values():
            positions = _live_positions(probe, rid)
            assert positions == expected_positions, "history was repeated, dropped, or recomputed"

        for rank, probe in before_resume.items():
            previous_events = len(pause[rank]["events"])
            events = probe["events"][previous_events:]
            assert events[0]["method"] == "begin_weight_update"
            assert events[-1]["method"] == "end_weight_update"
            updates = events[1:-1]
            assert updates and all(event["method"] == "update_weights_from_tensor" for event in updates)
            assert all(event["success"] for event in events)
            assert all(event["flush_cache"] is False for event in updates)
            assert all(event["abort_all_requests"] is False for event in updates)

        after_first = await handle.generate.remote(PROMPT_IDS, dict(probe_sampling), "after-first")
        after_cached_first = await handle.cached_tokens_for.remote("after-first")
        await handle.generate.remote(PROMPT_IDS, dict(probe_sampling), "after-again")
        after_cached_again = await handle.cached_tokens_for.remote("after-again")
        assert after_cached_first[-1] == 0, f"old-version prefix cache was reused: {after_cached_first}"
        assert after_cached_again[-1] > 0, f"new-version prefix was not cached: {after_cached_again}"
        assert after_first.extra_fields["cache_salt"] != baseline_salt
        assert after_first.extra_fields["min_global_steps"] == 1
        assert after_first.extra_fields["max_global_steps"] == 1
        assert baseline_first.log_probs is not None and after_first.log_probs is not None
        changed_behavior = after_first.token_ids != baseline_first.token_ids or any(
            abs(after - before) > 1e-3
            for before, after in zip(baseline_first.log_probs, after_first.log_probs, strict=True)
        )
        assert changed_behavior, "updated weights were not observable in subsequent generation"

        before_failure_resume_calls = replica.resume_calls
        marker.write_text("fail the next weight update")
        with pytest.raises(RuntimeError, match="failed during preserved weight update"):
            await asyncio.wait_for(manager.update_weights(global_steps=2), timeout=180)
        assert manager._weights_dirty is True
        assert manager._applied_global_steps == 1
        assert replica.resume_calls == before_failure_resume_calls
        assert await handle.current_global_steps.remote() == 1
        failed_probes = _by_rank(await handle.observed_probe.remote(), tp_size)
        assert all(probe["paused"] for probe in failed_probes.values())
        assert all(probe["weight"]["sha256"] == weights_after[rank]["sha256"] for rank, probe in failed_probes.items())
        for probe in failed_probes.values():
            events = probe["events"]
            assert events[-2]["method"] == "update_weights_from_tensor"
            assert events[-2]["success"] is False
            assert events[-1]["method"] == "end_weight_update"
            assert events[-1]["success"] is True
        with pytest.raises(RuntimeError, match="weights are mixed"):
            await manager.resume_generation_replicas()
        assert replica.resume_calls == before_failure_resume_calls
        assert await handle.current_global_steps.remote() == 1
        still_paused = _by_rank(await handle.observed_probe.remote(), tp_size)
        assert all(probe["paused"] for probe in still_paused.values())

        marker.unlink()
        await asyncio.wait_for(manager.update_weights(global_steps=2), timeout=180)
        assert manager._weights_dirty is False
        assert manager._applied_global_steps == 2
        assert replica.resume_calls == before_failure_resume_calls + 1
        assert await handle.current_global_steps.remote() == 2
        after_retry = _by_rank(await handle.observed_probe.remote(), tp_size)
        assert all(not probe["paused"] for probe in after_retry.values())

        evidence = {
            "status": "PASS_SGLANG_PRESERVE_REQUESTS",
            "required_gpus": required_gpus,
            "tp_size": tp_size,
            "model_path": model_path,
            "in_flight": {
                "rid": rid,
                "output_len": len(live_output.token_ids),
                "stop_reason": live_output.stop_reason,
                "min_global_steps": live_output.extra_fields["min_global_steps"],
                "max_global_steps": live_output.extra_fields["max_global_steps"],
                "forward_positions": expected_positions,
                "zero_recomputed_prefix_positions": True,
                "active_at_pause": next(req for req in pause[0]["active"] if req["rid"] == rid),
            },
            "weight_update": {
                "begin_then_end": [
                    before_resume[0]["events"][len(pause[0]["events"])]["method"],
                    before_resume[0]["events"][-1]["method"],
                ],
                "update_buckets": len(before_resume[0]["events"]) - len(pause[0]["events"]) - 2,
                "flush_cache": False,
                "abort_all_requests": False,
                "weight_digest_before": weights_before[0],
                "weight_digest_after": weights_after[0],
            },
            "versioned_prefix": {
                "baseline_salt": baseline_salt,
                "after_salt": after_first.extra_fields["cache_salt"],
                "baseline_first_cached_tokens": baseline_cached_first,
                "baseline_repeat_cached_tokens": baseline_cached_again,
                "after_first_cached_tokens": after_cached_first,
                "after_repeat_cached_tokens": after_cached_again,
                "same_prompt_tokens_before": baseline_first.token_ids,
                "same_prompt_tokens_after": after_first.token_ids,
                "same_prompt_logprobs_before": baseline_first.log_probs,
                "same_prompt_logprobs_after": after_first.log_probs,
            },
            "failure": {
                "attempt_global_steps": 2,
                "applied_global_steps_before_retry": 1,
                "weights_dirty_before_retry": True,
                "server_global_steps_before_retry": 1,
                "paused_after_failure": all(probe["paused"] for probe in still_paused.values()),
                "resume_rejected": True,
                "session_closed_after_failure": True,
                "retry_succeeded": True,
                "applied_global_steps": manager._applied_global_steps,
                "weights_dirty": manager._weights_dirty,
                "server_global_steps": await handle.current_global_steps.remote(),
            },
        }
        evidence_path = os.getenv("SGLANG_PRESERVE_TEST_EVIDENCE")
        if evidence_path:
            Path(evidence_path).write_text(json.dumps(evidence, indent=2) + "\n")
        print("SGLANG_PRESERVE_TEST_EVIDENCE " + json.dumps(evidence), flush=True)
        return evidence
    finally:
        manager.close()
        cleanup = await handle.cleanup_owned_engine.remote()
        print("SGLANG_PRESERVE_TEST_CLEANUP " + json.dumps(cleanup), flush=True)


def test_sglang_preserve_requests(tmp_path, monkeypatch):
    required_gpus = 1 + TP_SIZE
    if TP_SIZE < 1 or torch.cuda.device_count() < required_gpus:
        pytest.skip(f"requires {required_gpus} CUDA GPUs for 1 sender + TP{TP_SIZE} SGLang")

    test_dir = Path(__file__).resolve().parent
    root = Path(__file__).resolve().parents[4]
    python_path = os.pathsep.join(filter(None, [os.environ.get("PYTHONPATH"), str(root), str(test_dir)]))
    monkeypatch.setenv("PYTHONPATH", python_path)
    marker = tmp_path / "fail-next-update"
    failure_marker_env = str(marker)
    monkeypatch.setenv(FAILURE_MARKER_ENV, failure_marker_env)
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    ray.init(
        ignore_reinit_error=True,
        num_gpus=required_gpus,
        runtime_env={
            "env_vars": {
                "PYTHONPATH": python_path,
                "TOKENIZERS_PARALLELISM": "false",
                FAILURE_MARKER_ENV: failure_marker_env,
            }
        },
    )
    try:
        asyncio.run(_run_preserved_update(MODEL_PATH, TP_SIZE, marker))
    finally:
        ray.shutdown()
