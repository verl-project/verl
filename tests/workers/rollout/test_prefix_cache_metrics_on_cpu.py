# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""vLLM prefix cache hit rates and V1 rollout counter windows."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from omegaconf import OmegaConf

from verl.workers.rollout.llm_server import LLMServerManager, RolloutPool


def test_aggregate_prefix_cache_metrics():
    from verl.workers.rollout.replica import aggregate_prefix_cache_metrics

    assert aggregate_prefix_cache_metrics([]) == {}
    assert aggregate_prefix_cache_metrics([{"prompt_tokens": 0.0, "cached_tokens": 0.0}]) == {}

    # Different traffic volumes and hit rates: averaging per-replica rates would be wrong.
    first = dict(prompt_tokens=100, cached_tokens=80, external_tokens=30)
    first.update(local_queries=100, local_hits=50, external_queries=50, external_hits=32)
    second = dict(prompt_tokens=300, cached_tokens=60, external_tokens=10)
    second.update(local_queries=300, local_hits=50, external_queries=250, external_hits=12)
    assert aggregate_prefix_cache_metrics([first, second]) == pytest.approx(
        {
            "rollout/prefix_cache/hit_rate": 140 / 400,
            "rollout/prefix_cache/local_hit_rate": 100 / 400,
            "rollout/prefix_cache/external_hit_rate": 44 / 300,
            "rollout/prefix_cache/external_share": 40 / 400,
        }
    )

    mixed = aggregate_prefix_cache_metrics(
        [{"prompt_tokens": 100, "cached_tokens": 80, "external_tokens": 50}, {"prompt_tokens": 300, "cached_tokens": 0}]
    )
    assert mixed["rollout/prefix_cache/hit_rate"] == 0.2
    assert "rollout/prefix_cache/external_share" not in mixed
    lookup_only = aggregate_prefix_cache_metrics([{"local_hits": 42, "local_queries": 80, "external_hits": 10}])
    assert "rollout/prefix_cache/hit_rate" not in lookup_only


def test_pd_prefix_metrics_count_each_prefill_and_no_decode_handoff():
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm.vllm_pd_replica import vLLMPDReplica

    replica = vLLMPDReplica.__new__(vLLMPDReplica)
    replica.replica_rank = 7
    replica._prefill_servers = [Mock(), Mock()]
    replica._decode_servers = [Mock()]
    first, second = replica._prefill_servers
    first.collect_prefix_cache_metrics.remote = AsyncMock(
        return_value=dict(replica_rank=7, prompt_tokens=100, cached_tokens=80, external_tokens=0)
    )
    second.collect_prefix_cache_metrics.remote = AsyncMock(return_value=dict(prompt_tokens=20, cached_tokens=0))
    assert asyncio.run(replica.collect_prefix_cache_metrics(False)) == {
        "replica_rank": 7,
        "prompt_tokens": 120,
        "cached_tokens": 80,
    }
    second.collect_prefix_cache_metrics.remote.assert_awaited_once_with(reset_step_counters=False)
    replica._decode_servers[0].collect_prefix_cache_metrics.remote.assert_not_called()


@pytest.mark.asyncio
async def test_vllm_server_collect_prefix_cache_metrics_prometheus_and_fallback():
    pytest.importorskip("vllm")

    from prometheus_client import CollectorRegistry, Counter

    from verl.workers.rollout.vllm.vllm_async_server import PrometheusStatLogger, vLLMHttpServer

    reg = CollectorRegistry()

    def _make_counter(name: str, initial: float):
        c = Counter(name, "test", ["engine"], registry=reg).labels(engine="0")
        c.inc(initial)
        return {0: c}

    prom_logger = Mock(
        spec=PrometheusStatLogger,
        counter_prefix_cache_queries=_make_counter("vllm:prefix_cache_queries", 1000),
        counter_prefix_cache_hits=_make_counter("vllm:prefix_cache_hits", 300),
        counter_connector_prefix_cache_queries=_make_counter("vllm:external_prefix_cache_queries", 700),
        counter_connector_prefix_cache_hits=_make_counter("vllm:external_prefix_cache_hits", 400),
        counter_prompt_tokens=_make_counter("vllm:prompt_tokens", 1000),
        counter_prompt_tokens_cached=_make_counter("vllm:prompt_tokens_cached", 700),
        counter_prompt_tokens_by_source={"external_kv_transfer": _make_counter("vllm:prompt_tokens_by_source", 350)},
    )

    server = vLLMHttpServer.__new__(vLLMHttpServer)
    server.node_rank = 0
    server.replica_rank = 0
    server.engine = SimpleNamespace(logger_manager=SimpleNamespace(prometheus_logger=prom_logger))
    server._step_prefix_prompt_tokens = 0
    server._step_prefix_cached_tokens = 0
    server._prev_prom_prefix_counters = {}

    collect = server.collect_prefix_cache_metrics
    assert await collect() == dict(
        replica_rank=0,
        local_queries=1000,
        local_hits=300,
        external_queries=700,
        external_hits=400,
        prompt_tokens=1000,
        cached_tokens=700,
        external_tokens=350,
    )

    # Only increments since the last collection belong to this window.
    prom_logger.counter_prefix_cache_queries[0].inc(500)
    prom_logger.counter_prefix_cache_hits[0].inc(250)
    snap = await collect()
    assert (snap["local_queries"], snap["local_hits"], snap["external_hits"], snap["external_tokens"]) == (
        500,
        250,
        0,
        0,
    )

    # Incomplete Prometheus schema: never lose the valid request counters.
    del prom_logger.counter_prompt_tokens_cached
    server._step_prefix_prompt_tokens, server._step_prefix_cached_tokens = 10, 3
    snap = await collect()
    assert (snap["prompt_tokens"], snap["cached_tokens"]) == (10, 3)
    assert "external_tokens" not in snap

    # Fallback path when disable_log_stats=True (logger_manager is None)
    server.engine.logger_manager = None
    server._step_prefix_prompt_tokens, server._step_prefix_cached_tokens = 800, 600
    assert await collect() == dict(replica_rank=0, prompt_tokens=800, cached_tokens=600)
    assert await collect() is None


def _pool(name, *replicas):
    return RolloutPool(name, list(replicas), OmegaConf.create({"name": "vllm"}), [], [])


def _replica(prompt_tokens, cached_tokens):
    snapshot = dict(prompt_tokens=prompt_tokens, cached_tokens=cached_tokens)
    return SimpleNamespace(collect_prefix_cache_metrics=AsyncMock(return_value=snapshot))


@pytest.fixture
def manager():
    manager = LLMServerManager.__new__(LLMServerManager)
    manager._pools = {}
    return manager


@pytest.mark.asyncio
async def test_manager_uses_live_pools(manager):
    hybrid, standalone = _replica(100, 100), _replica(300, 0)
    manager._pools = {"hybrid": _pool("hybrid", hybrid), "standalone": _pool("standalone", standalone)}
    metrics = await manager.collect_prefix_cache_metrics()
    assert metrics["rollout/prefix_cache/hit_rate"] == 0.25
    for replica in (hybrid, standalone):
        replica.collect_prefix_cache_metrics.assert_awaited_once_with()

    manager._pools["hybrid"] = _pool("hybrid", _replica(100, 0))
    assert (await manager.collect_prefix_cache_metrics())["rollout/prefix_cache/hit_rate"] == 0


@pytest.mark.asyncio
async def test_manager_preserves_partial_results_on_error_and_timeout(manager):
    manager.ROLLOUT_METRICS_TIMEOUT_S = 0.05

    async def stalled():
        await asyncio.Event().wait()

    manager._pools["hybrid"] = _pool(
        "hybrid",
        _replica(4, 1),
        SimpleNamespace(collect_prefix_cache_metrics=AsyncMock(side_effect=RuntimeError("unavailable"))),
        SimpleNamespace(collect_prefix_cache_metrics=stalled),
    )
    metrics = await asyncio.wait_for(manager.collect_prefix_cache_metrics(), timeout=2)
    assert metrics["rollout/prefix_cache/hit_rate"] == 0.25
    assert metrics["rollout/telemetry/prefix_cache_replica_coverage"] == pytest.approx(1 / 3)


def test_trainer_cancels_late_reset_without_failing_training(monkeypatch):
    import ray

    from verl.trainer.ppo.v1 import PPOTrainerSync

    trainer = PPOTrainerSync.__new__(PPOTrainerSync)
    trainer.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"name": "sglang"}}})
    trainer.llm_server_manager = Mock()
    assert trainer._collect_prefix_cache_metrics() == {}
    rpc = trainer.llm_server_manager.collect_prefix_cache_metrics.remote
    rpc.assert_not_called()

    trainer.config.actor_rollout_ref.rollout.name = "vllm"
    metrics = {"rollout/prefix_cache/hit_rate": 0.25}
    monkeypatch.setattr(ray, "get", Mock(side_effect=[metrics, ray.exceptions.GetTimeoutError("timeout")]))
    monkeypatch.setattr(ray, "cancel", Mock())
    assert trainer._collect_prefix_cache_metrics() == metrics
    rpc.assert_called_once_with()
    assert 0 < ray.get.call_args.kwargs["timeout"] < 10
    assert trainer._collect_prefix_cache_metrics() == {}
    ray.cancel.assert_called_once_with(rpc.return_value)


def test_fit_drains_validation_before_async_dispatch_and_between_steps(monkeypatch):
    from verl.trainer.ppo.v1 import PPOTrainerColocateAsync, trainer_base

    window = []

    def collect():
        snapshot = window.copy()
        window.clear()
        return {"prefix_window": snapshot}

    trainer = PPOTrainerColocateAsync.__new__(PPOTrainerColocateAsync)
    trainer._collect_prefix_cache_metrics = collect
    monkeypatch.setattr(trainer_base.ray, "get", lambda ref: ref)
    trainer.config = OmegaConf.create(
        {
            "trainer": dict(project_name="test", experiment_name="test", logger=[], test_freq=1, save_freq=-1),
            "actor_rollout_ref": {"rollout": {"name": "vllm"}},
            "global_profiler": {"steps": None},
        }
    )
    trainer.steps_per_epoch = trainer._resume_checkpoint_dir = None
    trainer.global_steps, trainer.total_training_steps = 0, 2
    for name in ("Tracking", "SkipManager", "ValidationGenerationsLogger", "DapoFilteredRewardTableLogger", "tq"):
        monkeypatch.setattr(trainer_base, name, Mock())
    for name in (
        "_start_profiling",
        "_stop_profiling",
        "_fetch_metric_data",
        "_compute_metrics",
        "_shutdown_dump_executor",
    ):
        setattr(trainer, name, Mock())
    trainer.checkpoint_manager = Mock()

    def validate():
        window.append("validation")
        return {"val/score": 1}

    def load_checkpoint(*args):
        assert not window
        # Async rollout can begin before load_checkpoint returns.
        window.append("early rollout")

    def step(*args):
        window.append("train")
        return SimpleNamespace(keys=[], partition_id="train")

    trainer.step = step
    trainer._validate = validate
    trainer._fit(SimpleNamespace(load_checkpoint=SimpleNamespace(remote=load_checkpoint)))
    init, first, second = [call.kwargs["data"] for call in trainer.logger.log.call_args_list]
    assert init == {"val/score": 1}
    assert first["prefix_window"] == ["early rollout", "train"]
    assert second["prefix_window"] == ["train"]


@pytest.mark.parametrize("step", [0, 17])
def test_validate_preserves_salt_version_after_colocated_reward(step, monkeypatch):
    from verl.trainer.ppo.v1 import PPOTrainerSync, trainer_base

    trainer = PPOTrainerSync.__new__(PPOTrainerSync)
    trainer.global_steps = step
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {"rollout": {"val_kwargs": {"n": 1}}},
            "trainer": {"log_val_generations": 0},
            "data": {},
        }
    )
    trainer.val_dataloader = [{"raw_prompt": ["hello"]}]
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=None)
    trainer.checkpoint_manager = Mock()
    trainer._sample_replay = Mock(return_value=(SimpleNamespace(keys=[], partition_id="val"), {}, 0))
    trainer._compute_reward_colocate = lambda batch: batch
    trainer._val_metrics_update = Mock(return_value={})
    monkeypatch.setattr(trainer_base, "tq", MagicMock())
    trainer._validate()
    trainer.checkpoint_manager.update_weights.assert_called_once_with(global_steps=step)
