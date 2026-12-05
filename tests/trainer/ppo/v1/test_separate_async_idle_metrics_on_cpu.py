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

"""CPU-only unit tests for V1 ``separate_async`` trainer and standalone rollouter idle-ratio metrics."""

from types import SimpleNamespace
from typing import Any

import pytest
import ray
from omegaconf import OmegaConf

import verl.trainer.ppo.v1.trainer_base as trainer_base_module
import verl.trainer.ppo.v1.trainer_separate_async as trainer_module
from verl.trainer.config import HybridRolloutSwitchConfig
from verl.trainer.ppo.v1.trainer_separate_async import HybridEngineMode, PPOTrainerSeparateAsync
from verl.workers.rollout.router import GlobalRequestLoadBalancer


class _FakeClock:
    def __init__(self, initial: float = 100.0):
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@ray.remote
class _NoIdleStatsPluginBalancer:
    """Minimal plugin load balancer without reset_idle_stats / consume_idle_stats."""

    def __init__(self, servers: dict[str, Any]):
        self._servers = dict(servers)
        self._inflight = {sid: 0 for sid in servers}

    def require_acquire_fields(self) -> list[str]:
        return []

    def require_release_fields(self) -> list[str]:
        return []

    def acquire_server(self, request_id: str) -> tuple[str, Any]:
        del request_id
        sid = next(iter(self._inflight))
        self._inflight[sid] += 1
        return sid, self._servers[sid]

    def release_server(self, server_id: str, request_id: str | None = None) -> None:
        del request_id
        if self._inflight.get(server_id, 0) > 0:
            self._inflight[server_id] -= 1

    def add_servers(self, servers: dict[str, Any]) -> None:
        for sid, handle in servers.items():
            self._servers[sid] = handle
            self._inflight[sid] = 0

    def remove_servers(self, server_ids: list[str]) -> None:
        for sid in server_ids:
            self._inflight.pop(sid, None)
            self._servers.pop(sid, None)

    def get_all_servers(self) -> list[str]:
        return list(self._inflight.keys())

    def get_status(self) -> dict:
        return {
            "servers": dict(self._inflight),
            "total_inflight": sum(self._inflight.values()),
            "active_servers": len(self._inflight),
        }

    def clear_sticky_cache(self) -> dict:
        return {"cleared_entries": 0, "server_loads": dict(self._inflight)}

    def get_total_inflight(self) -> int:
        return sum(self._inflight.values())


@pytest.fixture(scope="module")
def ray_session():
    ray.init(ignore_reinit_error=True)
    yield
    ray.shutdown()


def _make_trainer(
    clock: _FakeClock,
    *,
    enable_switch: bool,
    load_balancer: Any,
    standalone_ids: list[str],
    hybrid_ids: list[str] | None = None,
    parameter_sync_step: int = 2,
    train_batch_size: int = 32,
) -> PPOTrainerSeparateAsync:
    hybrid_ids = hybrid_ids or []
    trainer = object.__new__(PPOTrainerSeparateAsync)
    trainer.config = OmegaConf.create(
        {
            "data": {"train_batch_size": train_batch_size},
            "trainer": {"nnodes": 1, "n_gpus_per_node": 4},
            "actor_rollout_ref": {
                "rollout": {
                    "nnodes": 1,
                    "n_gpus_per_node": 4,
                    "disaggregation": {"enabled": False},
                }
            },
        }
    )
    trainer.parameter_sync_step = parameter_sync_step
    trainer.global_steps = 1
    trainer.total_training_steps = 3
    trainer.prev_step_profile = False
    trainer.curr_step_profile = False
    trainer.next_step_profile = False
    trainer.timing_raw = {}
    trainer.replay_poll_interval = 1.0
    trainer.current_mode = HybridEngineMode.ROLLOUT if enable_switch else HybridEngineMode.TRAINER
    trainer._enable_hybrid_replicas = enable_switch
    trainer._get_sampleable_count = lambda _step: 0
    trainer._wait_for_sampleable = lambda _step, _target: (clock.advance(4.0) or {})

    trainer.standalone_server_manager = SimpleNamespace(
        global_load_balancer=load_balancer,
        server_addresses=list(standalone_ids),
    )
    trainer.llm_server_manager = SimpleNamespace(
        server_addresses=list(hybrid_ids),
        server_handles=[None for _ in hybrid_ids],
    )
    trainer.checkpoint_manager = SimpleNamespace(
        update_weights=lambda _step: {},
        resume_generation_replicas=lambda: None,
        abort_replicas=lambda reject_request=False: None,
        sleep_replicas=lambda: None,
    )
    trainer.standalone_checkpoint_manager = SimpleNamespace(
        update_weights=lambda _step: (clock.advance(1.0) or {}),
    )
    trainer.hybrid_rollout_config = HybridRolloutSwitchConfig(
        enable_switch=enable_switch,
        switch_threshold_ratio=0.5,
        adaptive_switch_threshold=False,
    )
    if enable_switch:
        trainer._init_hybrid_rollout_state()
        if not hasattr(load_balancer.add_servers, "remote"):
            trainer.add_replicas_to_balancer = lambda: load_balancer.add_servers({hid: None for hid in hybrid_ids})
            trainer.remove_replicas_from_balancer = lambda: load_balancer.remove_servers(list(hybrid_ids))
            trainer.clear_sticky_cache = load_balancer.clear_sticky_cache
    return trainer


class TestLoadBalancerIdleAccounting:
    def test_multi_server_overlap_straggler_and_carryover(self):
        clock = _FakeClock()
        lb = GlobalRequestLoadBalancer(servers={"s0": None, "s1": None}, clock=clock)

        # Window 1 (10s total, 20 server-seconds capacity):
        # [0..2]: both idle (s0=2s, s1=2s)
        clock.advance(2.0)
        s_a, _ = lb.acquire_server("req-a")
        s_b, _ = lb.acquire_server("req-b")
        assert {s_a, s_b} == {"s0", "s1"}

        # Add a second overlapping request on s0; 1 -> 2 -> 1 must stay continuously busy.
        lb._request_id_to_server["req-a2"] = "s0"
        assert lb.acquire_server("req-a2")[0] == "s0"
        clock.advance(3.0)
        lb.release_server("s0")  # s0 drops 2 -> 1 (still busy)
        lb.release_server("s1")  # s1 drops 1 -> 0 (idle from t=5..10 -> +5s)

        # [5..10]: s0 stays busy (inflight=1 carried into window 2), s1 stays idle.
        clock.advance(5.0)
        stats1 = lb.consume_idle_stats()
        assert stats1["num_servers"] == 2
        assert stats1["capacity_seconds"] == pytest.approx(20.0)
        # s0 idle = 2s, s1 idle = 2s + 5s = 7s -> total 9s / 20s = 0.45
        assert stats1["idle_seconds"] == pytest.approx(9.0)
        assert stats1["idle_ratio"] == pytest.approx(0.45)

        # Window 2 (8s total, 16 server-seconds capacity):
        # s0 entered window 2 already busy (inflight=1); releases at +3s, then idle for +5s -> 5s idle.
        # s1 entered window 2 idle; stays idle all 8s -> 8s idle.
        clock.advance(3.0)
        lb.release_server("s0")
        clock.advance(5.0)
        stats2 = lb.consume_idle_stats()
        assert stats2["idle_seconds"] == pytest.approx(13.0)
        assert stats2["capacity_seconds"] == pytest.approx(16.0)
        assert stats2["idle_ratio"] == pytest.approx(13.0 / 16.0)

    def test_server_ids_filter_excludes_lent_hybrid_replicas(self):
        clock = _FakeClock()
        lb = GlobalRequestLoadBalancer(servers={"standalone-0": None, "standalone-1": None}, clock=clock)
        lb.add_servers({"hybrid-0": None, "hybrid-1": None})

        # Keep both standalone servers busy for the whole 10s step, while hybrid servers sit idle
        # for 4s and are then removed when switching back to trainer mode.
        lb._request_id_to_server["r0"] = "standalone-0"
        lb._request_id_to_server["r1"] = "standalone-1"
        lb.acquire_server("r0")
        lb.acquire_server("r1")
        clock.advance(4.0)
        lb.remove_servers(["hybrid-0", "hybrid-1"])
        clock.advance(6.0)

        stats = lb.consume_idle_stats(server_ids=["standalone-0", "standalone-1", "standalone-0"])
        assert stats["num_servers"] == 2
        assert stats["capacity_seconds"] == pytest.approx(20.0)
        assert stats["idle_seconds"] == pytest.approx(0.0)
        assert stats["idle_ratio"] == pytest.approx(0.0)

    def test_subclass_direct_inflight_mutation_is_tracked(self):
        class _CustomSubclass(GlobalRequestLoadBalancer):
            def acquire_server(self, request_id: str) -> tuple[str, Any]:
                del request_id
                self._inflight_requests["s0"] += 1
                return "s0", self._servers["s0"]

        clock = _FakeClock()
        lb = _CustomSubclass(servers={"s0": None}, clock=clock)
        clock.advance(1.0)
        lb.acquire_server("x")
        clock.advance(3.0)
        lb.release_server("s0")
        stats = lb.consume_idle_stats()
        assert stats["idle_ratio"] == pytest.approx(0.25)


class TestSeparateAsyncIdleMetrics:
    def test_default_no_switch_reports_both_ratios_and_excludes_interstep_gap(self, monkeypatch):
        clock = _FakeClock()
        monkeypatch.setattr(trainer_module.time, "perf_counter", clock)
        lb = GlobalRequestLoadBalancer(servers={"s0": None, "s1": None}, clock=clock)
        trainer = _make_trainer(clock, enable_switch=False, load_balancer=lb, standalone_ids=["s0", "s1"])

        # Pre-step warmup / validation gap (both standalone servers idle for 50s): must be discarded by on_step_begin.
        clock.advance(50.0)

        trainer.on_step_begin()
        # Step total = 20s:
        # - Standalone s0 is busy for 20s, s1 is busy for 10s and idle for 10s -> rollouter idle = 10 / 40 = 0.25.
        lb._request_id_to_server["q0"] = "s0"
        lb._request_id_to_server["q1"] = "s1"
        lb.acquire_server("q0")
        lb.acquire_server("q1")

        # Mini-batch 1 sample wait: 3s; compute: 6s.
        trainer.on_sample_begin()
        clock.advance(3.0)
        trainer.on_sample_end()
        clock.advance(6.0)

        # At t=10s into the 20s step, s1 finishes and stays idle for the remaining 10s.
        clock.advance(1.0)
        lb.release_server("s1")  # s1 busy 10s, idle for remaining 10s of the 20s step

        # Mini-batch 2 sample wait: 2s; compute: 7s; update_weights in on_step_end: +1s -> total step = 20s.
        trainer.on_sample_begin()
        clock.advance(2.0)
        trainer.on_sample_end()
        clock.advance(7.0)

        trainer.on_step_end()

        # Trainer waited 3s + 2s = 5s out of 20s step -> 0.25.
        assert trainer._pending_sync_metrics["separate_async/trainer/idle_ratio"] == pytest.approx(0.25)
        # Standalone s0 idle 0s, s1 idle 10s out of 40 server-seconds -> 0.25.
        assert trainer._pending_sync_metrics["separate_async/rollouter/idle_ratio"] == pytest.approx(0.25)

    def test_switch_enabled_excludes_hybrid_rollout_mode_from_both_ratios(self, monkeypatch):
        clock = _FakeClock()
        monkeypatch.setattr(trainer_module.time, "perf_counter", clock)
        lb = GlobalRequestLoadBalancer(servers={"s0": None}, clock=clock)
        lb.add_servers({"h0": None})
        trainer = _make_trainer(
            clock,
            enable_switch=True,
            load_balancer=lb,
            standalone_ids=["s0"],
            hybrid_ids=["h0"],
        )
        trainer.add_replicas_to_balancer = lambda: lb.add_servers({"h0": None})
        trainer.remove_replicas_from_balancer = lambda: lb.remove_servers(["h0"])
        trainer.clear_sticky_cache = lb.clear_sticky_cache

        # Keep standalone s0 busy throughout the step while hybrid h0 sits idle during switch_wait (4s).
        lb._request_id_to_server["s0-req"] = "s0"
        lb.acquire_server("s0-req")

        trainer.on_step_begin()
        # _wait_for_sampleable advances clock by 4.0s while in ROLLOUT mode, then switches to TRAINER mode.
        trainer._wait_for_sampleable_and_switch()
        assert trainer.current_mode == HybridEngineMode.TRAINER

        # Defensive check: if sample hooks ever ran in ROLLOUT mode they would not add trainer idle;
        # here in TRAINER mode, mini-batch sample wait is 2.0s and actor update is 3.0s; update_weights adds 1.0s.
        trainer.on_sample_begin()
        clock.advance(2.0)
        trainer.on_sample_end()
        clock.advance(3.0)

        trainer.on_step_end()

        # Total step = 4s (switch_wait) + 2s (sample) + 3s (train) + 1s (update_weights) = 10s.
        # Trainer idle only counts the 2s in TRAINER mode -> 2 / 10 = 0.20 (NOT 6 / 10 = 0.60).
        assert trainer._pending_sync_metrics["separate_async/trainer/idle_ratio"] == pytest.approx(0.20)
        # Standalone s0 was busy all 10s; idle h0 was excluded -> rollouter idle = 0.0.
        assert trainer._pending_sync_metrics["separate_async/rollouter/idle_ratio"] == pytest.approx(0.0)

    def test_ray_actor_wiring_and_plugin_balancer_fallback(self, ray_session, monkeypatch):
        import time as real_time

        clock = _FakeClock()
        monkeypatch.setattr(trainer_module.time, "perf_counter", clock)

        # 1. Real Ray GlobalRequestLoadBalancer actor reports rollouter idle ratio over RPC.
        ray_lb = ray.remote(GlobalRequestLoadBalancer).remote(servers={"s0": None, "s1": None})
        trainer_default = _make_trainer(clock, enable_switch=False, load_balancer=ray_lb, standalone_ids=["s0", "s1"])
        # Acquire before resetting the step window so 1 of 2 standalone servers stays busy across
        # the entire [on_step_begin, on_step_end] span regardless of Ray RPC scheduling jitter.
        sid, _ = ray.get(ray_lb.acquire_server.remote("req-1"))
        trainer_default.on_step_begin()
        real_time.sleep(0.05)
        clock.advance(4.0)
        trainer_default.on_step_end()
        ray.get(ray_lb.release_server.remote(sid))

        assert trainer_default._pending_sync_metrics["separate_async/trainer/idle_ratio"] == pytest.approx(0.0)
        assert trainer_default._pending_sync_metrics["separate_async/rollouter/idle_ratio"] == pytest.approx(0.5)

        # 2. Custom Ray plugin load balancer without idle methods omits rollouter/idle_ratio cleanly.
        plugin_lb = _NoIdleStatsPluginBalancer.remote(servers={"s0": None})
        trainer_plugin = _make_trainer(clock, enable_switch=False, load_balancer=plugin_lb, standalone_ids=["s0"])
        trainer_plugin.on_step_begin()
        trainer_plugin.on_sample_begin()
        clock.advance(1.0)
        trainer_plugin.on_sample_end()
        trainer_plugin.on_step_end()

        # Step = 1s sample wait + 1s update_weights = 2s -> trainer idle = 0.5.
        assert trainer_plugin._pending_sync_metrics["separate_async/trainer/idle_ratio"] == pytest.approx(0.5)
        assert "separate_async/rollouter/idle_ratio" not in trainer_plugin._pending_sync_metrics

    def test_rollout_mode_sample_guard_and_zero_duration_clamp(self, monkeypatch):
        clock = _FakeClock()
        monkeypatch.setattr(trainer_module.time, "perf_counter", clock)
        lb = GlobalRequestLoadBalancer(servers={"s0": None}, clock=clock)
        trainer = _make_trainer(clock, enable_switch=True, load_balancer=lb, standalone_ids=["s0"])
        trainer._get_sampleable_count = lambda _step: 0

        trainer.on_step_begin()
        assert trainer.current_mode == HybridEngineMode.ROLLOUT
        # Sample hooks invoked while Hybrid Engine is in ROLLOUT mode must not count as trainer idle.
        trainer.on_sample_begin()
        clock.advance(5.0)
        trainer.on_sample_end()
        assert trainer._step_sample_wait_seconds == 0.0

        # Zero-duration step clamps cleanly without ZeroDivisionError.
        zero_trainer = _make_trainer(clock, enable_switch=False, load_balancer=lb, standalone_ids=["s0"])
        zero_trainer.standalone_checkpoint_manager = SimpleNamespace(update_weights=lambda _step: {})
        zero_trainer.on_step_begin()
        zero_trainer.on_step_end()
        assert zero_trainer._pending_sync_metrics["separate_async/trainer/idle_ratio"] == 0.0
        assert "separate_async/rollouter/idle_ratio" not in zero_trainer._pending_sync_metrics

    def test_custom_dataloader_prepare_step_wait_counts_only_in_trainer_mode(self, monkeypatch):
        clock = _FakeClock()
        monkeypatch.setattr(trainer_module.time, "perf_counter", clock)
        monkeypatch.setattr(trainer_base_module.ray, "get", lambda val: val)
        lb = GlobalRequestLoadBalancer(servers={"s0": None}, clock=clock)

        def _attach_custom_dataloader(trainer: PPOTrainerSeparateAsync, preflight_wait_s: float) -> None:
            trainer.trainer_mode = "separate_async"
            trainer.config.data["custom_dataloader"] = {"_target_": "dummy.CustomLoader"}
            trainer.streaming_dataloader = SimpleNamespace(
                wait_sampleable=SimpleNamespace(
                    remote=lambda _step, _target: (clock.advance(preflight_wait_s) or {"custom_dl_preflight": 1.0})
                )
            )

        # 1. Default no-switch (TRAINER mode): 9s preflight wait + 2s compute + 1s update_weights = 12s -> 0.75.
        trainer_no_switch = _make_trainer(clock, enable_switch=False, load_balancer=lb, standalone_ids=["s0"])
        _attach_custom_dataloader(trainer_no_switch, preflight_wait_s=9.0)
        trainer_no_switch.on_step_begin()
        assert trainer_no_switch.prepare_step() == {"custom_dl_preflight": 1.0}
        trainer_no_switch.on_sample_begin()
        trainer_no_switch.on_sample_end()
        clock.advance(2.0)
        trainer_no_switch.on_step_end()
        assert trainer_no_switch._pending_sync_metrics["separate_async/trainer/idle_ratio"] == pytest.approx(0.75)

        # 2. Switch enabled, reclaimed early in on_step_begin (TRAINER mode during prepare_step):
        # 6s preflight wait + 3s compute + 1s update_weights = 10s -> 0.60, without polluting _step_sample_wait_seconds.
        trainer_reclaimed = _make_trainer(clock, enable_switch=True, load_balancer=lb, standalone_ids=["s0"])
        trainer_reclaimed._get_sampleable_count = lambda _step: 16
        _attach_custom_dataloader(trainer_reclaimed, preflight_wait_s=6.0)
        trainer_reclaimed.on_step_begin()
        assert trainer_reclaimed.current_mode == HybridEngineMode.TRAINER
        assert trainer_reclaimed.prepare_step() == {"custom_dl_preflight": 1.0}
        clock.advance(3.0)
        trainer_reclaimed.on_step_end()
        assert trainer_reclaimed._step_sample_wait_seconds == 0.0
        assert trainer_reclaimed._pending_sync_metrics["separate_async/trainer/idle_ratio"] == pytest.approx(0.60)

        # 3. Switch enabled, still lent in ROLLOUT mode during prepare_step:
        # 6s preflight wait + 4s switch_wait (both in ROLLOUT mode) + 1s compute + 1s update_weights = 12s -> 0.0.
        trainer_lent = _make_trainer(clock, enable_switch=True, load_balancer=lb, standalone_ids=["s0"])
        _attach_custom_dataloader(trainer_lent, preflight_wait_s=6.0)
        trainer_lent.on_step_begin()
        assert trainer_lent.current_mode == HybridEngineMode.ROLLOUT
        assert trainer_lent.prepare_step() == {"custom_dl_preflight": 1.0}
        assert trainer_lent.current_mode == HybridEngineMode.TRAINER
        clock.advance(1.0)
        trainer_lent.on_step_end()
        assert trainer_lent._pending_sync_metrics["separate_async/trainer/idle_ratio"] == pytest.approx(0.0)
