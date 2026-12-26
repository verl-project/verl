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

"""0-GPU deterministic CPU and local Ray tests for RFC #9268 Step 1 PR 1a elasticity policy."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import math
import shutil
import tempfile
import threading
import time
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import ray
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf, open_dict
from transfer_queue import KVBatchMeta

from verl.trainer.config import ElasticityConfig, HybridRolloutSwitchConfig
from verl.trainer.ppo.v1.elasticity import (
    AllocationPlan,
    AllocationTopology,
    DataloaderMetrics,
    DeviceAssignment,
    ElasticityHistory,
    ElasticityObserver,
    ElasticitySnapshot,
    LLMServerManagerObserverAdapter,
    MultiTurnMetrics,
    RolloutPoolMetrics,
    SeparateAsyncTrainerObserverAdapter,
    ShadowDecisionLogger,
    StreamingDataloaderObserverAdapter,
    TrainerMetrics,
    check_target_batch_constraints,
    compute_tool_wait_discount,
    decide,
    enumerate_candidate_allocations,
    estimate_current_rates,
    validate_elasticity_config,
    validate_plan_freshness,
)
from verl.trainer.ppo.v1.elasticity.types import (
    format_physical_placement_id,
    parse_physical_placement_id,
)
from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloader, StreamingDataloaderAsync
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config.rollout import RolloutConfig
from verl.workers.rollout import replica as replica_mod
from verl.workers.rollout.llm_server import (
    LLMServerManager,
    RolloutPool,
    _extract_pg_bundle_placements_detailed,
    _read_worker_placement_info,
    _reconcile_workers_with_pg_slots,
)
from verl.workers.rollout.replica import RolloutPlacement, RolloutPoolTargets, RolloutReplica
from verl.workers.rollout.router import GlobalRequestLoadBalancer

_UNSET = object()


class _FakeId:
    def __init__(self, val: str):
        self._val = val

    def hex(self) -> str:
        return self._val


class _FakePG:
    def __init__(self, pid: str, *, bundle_cache: list[dict] | None = None):
        self.id = _FakeId(pid)
        if bundle_cache is not None:
            self.bundle_cache = bundle_cache


class _FakeHandle:
    def __init__(self, aid: str, row: tuple, *, async_rpc: bool = False):
        self._actor_id, self._row, self._async_rpc = _FakeId(aid), row, async_rpc
        outer = self

        class _Call:
            def remote(_self_c, fn):
                assert fn is _read_worker_placement_info
                return asyncio.sleep(0, result=outer._row) if outer._async_rpc else outer._row

        self.__ray_call__ = _Call()


def _make_short_ray_tmp_dir(prefix: str = "r9268_") -> str:
    return tempfile.mkdtemp(prefix=prefix, dir="/tmp")


def _pg_tbl(pid: str, b2n: dict, bundles, state: str = "CREATED") -> dict:
    return {"placement_group_id": pid, "state": state, "bundles_to_node_id": b2n, "bundles": bundles}


def _actor_info(pid: int, *, restarts: int = 0, start: int = 100, state: str = "ALIVE") -> dict:
    return {"State": state, "NumRestarts": restarts, "Pid": pid, "StartTime": start}


def _make_devices(
    tr_r: int,
    ro_r: int,
    *,
    shard: int = 2,
    ro_ws: int = 1,
    protected: set[int] | None = None,
    unhealthy: set[int] | None = None,
    unknown: set[int] | None = None,
    ro_start: int = 0,
) -> tuple[DeviceAssignment, ...]:
    prot, unh, unk, out, did = protected or set(), unhealthy or set(), unknown or set(), [], 0
    for rid in range(tr_r):
        for _ in range(shard):
            out.append(DeviceAssignment(did, "unknown" if did in unk else "train", rid, did not in unh, did in prot))
            did += 1
    for i in range(ro_r):
        for _ in range(ro_ws):
            out.append(
                DeviceAssignment(did, "unknown" if did in unk else "rollout", ro_start + i, did not in unh, did in prot)
            )
            did += 1
    return tuple(out)


def _make_snapshot(*, now: float = 1000.0, **kw) -> ElasticitySnapshot:
    tr_r, ro_r = kw.pop("train_replicas", 1), kw.pop("rollout_replicas", 6)
    shard, ro_ws = kw.pop("shard_group_size", 2), kw.pop("rollout_replica_size", 1)
    gen, ver = kw.pop("allocation_generation", 1), kw.pop("weight_version", 5)
    inv, rstart = kw.pop("placement_invalid", False), kw.pop("rollout_rank_start", 0)
    prot, devs = kw.pop("protected_device_ids", ()), kw.pop("devices", _UNSET)
    mt, mbs = kw.pop("multiturn", None), kw.pop("ppo_mini_batch_size", 4)
    dl_ts, ro_ts, tr_ts = kw.pop("dl_observed_at", now), kw.pop("ro_observed_at", now), kw.pop("tr_observed_at", now)
    tot_inf, inf_r = kw.pop("total_inflight_requests", 12), kw.pop("inflight_by_replica", _UNSET)
    if devs is _UNSET:
        devs = _make_devices(tr_r, ro_r, shard=shard, ro_ws=ro_ws, protected=set(prot), ro_start=rstart)
    elif devs is None:
        devs = ()
    if inf_r is _UNSET:
        ok_inf = ro_r > 0 and type(tot_inf) is int and tot_inf >= 0
        b, r = divmod(tot_inf, ro_r) if ok_inf else (0, 0)
        inf_r = tuple((rstart + i, b + (i < r)) for i in range(ro_r)) if ok_inf else ()
    t_d = {
        "total_devices": tr_r * shard + ro_r * ro_ws,
        "shard_group_size": shard,
        "rollout_replica_size": ro_ws,
        "train_replicas": tr_r,
        "rollout_replicas": ro_r,
        "parameter_sync_step": 2,
        "train_batch_size": mbs * 2,
        "ppo_mini_batch_size": mbs,
        "rollout_n": 8,
        "devices": devs,
        "protected_device_ids": prot,
        "placement_invalid": inv,
    }
    d_d = {
        "sampleable_groups": 16,
        "outstanding_groups": 20,
        "unfinished_sessions": 32,
        "max_outstanding_groups": 32,
        "completed_groups_in_window": 8,
        "window_duration_seconds": 85.2,
        "observed_at": dl_ts,
    }
    r_d = {
        "active_replicas": ro_r,
        "total_replicas": ro_r,
        "total_inflight_requests": tot_inf,
        "replica_ids": tuple(rstart + i for i in range(ro_r)),
        "replica_world_sizes": (ro_ws,) * ro_r,
        "inflight_by_replica": inf_r,
        "max_concurrent_requests_per_replica": 16,
        "placement_invalid": inv,
        "observed_at": ro_ts,
    }
    x_d = {
        "sample_wait_seconds": 0.0,
        "update_duration_seconds": 62.6,
        "global_step": 5,
        "optimizer_update": 10,
        "remaining_updates": 30,
        "weight_sync_seconds": 5.0,
        "observed_at": tr_ts,
    }
    fsets = [
        ({f.name for f in fields(c)}, d)
        for c, d in (
            (AllocationTopology, t_d),
            (DataloaderMetrics, d_d),
            (RolloutPoolMetrics, r_d),
            (TrainerMetrics, x_d),
        )
    ]
    for k, v in kw.items():
        for names, dst in fsets:
            if k in names:
                dst[k] = v
                break
        else:
            raise AssertionError(f"unknown snapshot kwarg: {k}")
    return ElasticitySnapshot(
        now,
        gen,
        ver,
        AllocationTopology(**t_d),
        DataloaderMetrics(**d_d),
        RolloutPoolMetrics(**r_d),
        TrainerMetrics(**x_d),
        mt or MultiTurnMetrics(),
    )


def _rfc_config(**ov) -> ElasticityConfig:
    d = dict(
        mode="shadow",
        min_train_replicas=1,
        max_train_replicas=2,
        min_rollout_replicas=4,
        max_rollout_replicas=6,
        horizon_updates=8,
        safety_margin_seconds=10.0,
        safety_margin_ratio=0.05,
        scaling_efficiency=0.96,
        trial_budget_seconds=240.0,
        trial_budget_ratio=0.85,
        sustained_pressure_steps=2,
        default_expand_pause_seconds=18.8,
        default_shrink_pause_seconds=7.8,
        default_drain_seconds=10.0,
        default_rollout_startup_seconds=25.0,
        default_overlap_credit_ratio=1.0,
    )
    return ElasticityConfig(**{**d, **ov})


def _trainer_cfg(
    *,
    mode="shadow",
    log_path=None,
    enable_switch=False,
    tr_nn=1,
    tr_gpn=2,
    ro_nn=1,
    ro_gpn=6,
    fsdp=2,
    ro_tp=1,
    extra_rp=False,
    disagg=False,
):
    cfg = OmegaConf.create(
        json.loads(
            f'{{"data":{{"train_batch_size":8}},"reward":{{"reward_model":{{"enable_resource_pool":{json.dumps(extra_rp)}}}}},'
            f'"actor_rollout_ref":{{"actor":{{"strategy":"fsdp2","ppo_mini_batch_size":4,"fsdp_config":{{"fsdp_size":2}}}},'
            f'"rollout":{{"nnodes":{ro_nn},"n_gpus_per_node":{ro_gpn},"n":8,"tensor_model_parallel_size":{ro_tp},'
            f'"data_parallel_size":1,"pipeline_model_parallel_size":1,"checkpoint_engine":{{"backend":"nccl"}},'
            f'"disaggregation":{{"enabled":{json.dumps(disagg)}}}}}}},'
            f'"trainer":{{"nnodes":{tr_nn},"n_gpus_per_node":{tr_gpn},"v1":{{"separate_async":{{"parameter_sync_step":2,'
            f'"hybrid_rollout":{{"_target_":"verl.trainer.config.HybridRolloutSwitchConfig","enable_switch":{json.dumps(enable_switch)}}},'
            f'"elasticity":{{"_target_":"verl.trainer.config.ElasticityConfig","mode":{json.dumps(mode)},"shadow_log_decisions":true,"shadow_log_path":{json.dumps(log_path)},"max_train_replicas":2,"min_rollout_replicas":4}}}}}}}}}}'
        )
    )
    with open_dict(cfg):
        cfg.actor_rollout_ref.actor.fsdp_config.fsdp_size = fsdp
    return cfg


def _make_mgr(replicas, *, disagg: bool = False, inflight_ids: list[str] | None = None):
    for r in replicas:
        for w in getattr(r, "workers", None) or ():
            if isinstance(w, _FakeHandle):
                w._async_rpc = True
    mgr = object.__new__(LLMServerManager)
    addrs = [r._server_address for r in replicas]
    mgr._pools = {
        "standalone": RolloutPool(
            "standalone",
            replicas,
            OmegaConf.create({"disaggregation": {"enabled": disagg}}),
            addrs,
            addrs,
        )
    }
    mgr.global_load_balancer = GlobalRequestLoadBalancer(dict(zip(addrs, addrs, strict=True)))
    for rid in inflight_ids or []:
        mgr.global_load_balancer.acquire_server(rid)
    return mgr


def _make_tr_stub(cfg, *, actor_pool=None, actor_wg=None, raw_exp=None, gs: int = 5, total_steps: int = 20):
    t = object.__new__(PPOTrainerSeparateAsync)
    t.config = cfg
    t.hybrid_rollout_config = HybridRolloutSwitchConfig(enable_switch=False)
    t.resource_pool_manager = SimpleNamespace(resource_pool_dict={"global_pool": actor_pool}) if actor_pool else None
    t.actor_rollout_wg = actor_wg
    t._elasticity_device_assignments = raw_exp
    t.parameter_sync_step = 2
    t.global_steps = gs
    t.total_training_steps = total_steps
    t._elasticity_generation = 1
    t.timing_raw = {"update_actor": 125.2, "update_weights": 5.0}
    t._last_step_sample_wait_seconds = 0.0
    t._pending_sync_metrics = {}
    return t


def _save_plan_from_trainer(snap: ElasticitySnapshot, cfg: ElasticityConfig) -> AllocationPlan:
    h0 = ElasticityHistory().record_snapshot(snap, bottleneck="train", decision_step=snap.trainer.global_step - 1)
    dec = decide(snap, h0, cfg, now=snap.observed_at)
    assert dec.plan is not None, dec
    return dec.plan


def _make_dl_stub(*, enabled: bool = True, step: int = 3, ready: int = 16, poll_time: float | None = 1000.0):
    dl = object.__new__(StreamingDataloaderAsync)
    dl._init_replay_state(
        enable_elasticity_metrics=enabled,
        max_off_policy_threshold=2,
        max_off_policy_strategy="drop",
        sampler_kwargs={},
        poll_interval=0.5,
    )
    dl.default_rollout_n = 8
    dl.watermark_sessions = 128
    dl.max_outstanding_groups = 32
    dl.global_steps = step
    dl._last_poll_time = poll_time
    dl._consumed_groups_total["train"] = step * 8
    dl.finished_keys["train"] = {f"g{i}" for i in range(ready)}
    dl.prompt_global_steps["train"] = {f"g{i}": step for i in range(ready)}
    return dl


def _make_cpu_rep(rank: int, *, ws: int = 1, rp=None, workers=None, placements=None, cap: int = 16):
    class _StubRep(RolloutReplica):
        async def launch_servers(self):
            raise AssertionError("no GPU service")

    rep = _StubRep(rank, RolloutConfig(name="vllm", tensor_model_parallel_size=ws), OmegaConf.create({}), 6)
    rep.resource_pool = rp
    if workers is not None:
        rep.workers = workers
    if placements is not None:
        rep.placements = placements
    rep.max_concurrent_requests = cap
    rep._server_handle = rep._server_address = f"http://rep-{rank}"
    return rep


def _patch_ray_internals(monkeypatch, pg_table: dict, actor_table: dict, *, fail_pg: bool = False):
    pg_mod = importlib.import_module("ray.util.placement_group")
    st_mod = importlib.import_module("ray._private.state")

    def _tbl(pg):
        if fail_pg:
            raise RuntimeError("pg down")
        pid = pg.id.hex() if hasattr(pg, "id") else str(pg)
        if pid not in pg_table:
            raise KeyError(pid)
        val = pg_table[pid]
        return val() if callable(val) else val

    def _actors(aid):
        val = actor_table[aid] if aid in actor_table else None
        if isinstance(val, Exception):
            raise val
        return val() if callable(val) else val

    monkeypatch.setattr(pg_mod, "placement_group_table", _tbl)
    monkeypatch.setattr(st_mod, "actors", _actors)


# --------------------------------------------------------------------------- #
# Group 1: Config & mode off
# --------------------------------------------------------------------------- #


def test_hydra_default_elasticity_config_is_off_and_valid():
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=["trainer.v1.trainer_mode=separate_async"])
    el_cfg = omega_conf_to_dataclass(cfg.trainer.v1.separate_async.elasticity)
    assert isinstance(el_cfg, ElasticityConfig)
    assert el_cfg.mode == "off"
    assert el_cfg.min_train_replicas == 1 and el_cfg.min_rollout_replicas == 1
    assert el_cfg.default_overlap_credit_ratio == 1.0
    validate_elasticity_config(cfg, el_cfg)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "invalid_mode"},
        {"min_train_replicas": 0},
        {"min_train_replicas": True},
        {"max_train_replicas": 1, "min_train_replicas": 2},
        {"min_rollout_replicas": 0},
        {"max_rollout_replicas": 1, "min_rollout_replicas": 2},
        {"eligible_devices": [-1]},
        {"eligible_devices": [0, 0]},
        {"protected_devices": [-1]},
        {"horizon_updates": 0},
        {"max_observation_age_seconds": 0.0},
        {"safety_margin_ratio": 1.0},
        {"default_overlap_credit_ratio": 1.2},
        {"scaling_efficiency": float("nan")},
    ],
)
def test_elasticity_config_validation_errors(kwargs):
    with pytest.raises(ValueError):
        ElasticityConfig(**kwargs)


def test_p2_1_mode_off_constructs_zero_elasticity_state_and_guards_decide(monkeypatch):
    cfg = _trainer_cfg(mode="off")
    with open_dict(cfg):
        cfg.reward.reward_model.enable = False
    init_calls: list[object] = []
    orig_init = PPOTrainerSeparateAsync._init_elasticity
    monkeypatch.setattr(PPOTrainer, "__init__", lambda self, c: setattr(self, "config", c))
    monkeypatch.setattr(
        PPOTrainerSeparateAsync,
        "_init_elasticity",
        lambda self, raw: (init_calls.append(raw), orig_init(self, raw))[1],
    )
    t = PPOTrainerSeparateAsync(cfg)
    assert t.config.trainer.v1.separate_async.elasticity.mode == "off"
    assert not init_calls and not t._elasticity_enabled and not hasattr(t, "elasticity_config")
    snap = _make_snapshot()
    dec = decide(snap, ElasticityHistory(), ElasticityConfig(mode="off"))
    assert dec.action == "keep" and dec.reason == "elasticity_disabled" and not dec.telemetry_valid
    res = validate_plan_freshness(
        _save_plan_from_trainer(snap, _rfc_config()), snap, ElasticityConfig(mode="off"), now=snap.observed_at
    )
    assert not res.valid and res.action == "cancel" and res.reasons == ("elasticity_disabled",)


def test_p2_r2_1_disabled_loaders_allocate_zero_elasticity_state_and_skip_clock(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(time, "time", lambda: (calls.append(1), 100.0)[1])
    dl = object.__new__(StreamingDataloaderAsync)
    dl._init_replay_state(
        enable_elasticity_metrics=False,
        max_off_policy_threshold=4,
        max_off_policy_strategy="drop",
        sampler_kwargs={},
        poll_interval=0.5,
    )
    assert not dl._elasticity_tracking_enabled and len(calls) == 1
    assert not hasattr(dl, "_consumed_groups_total") and not hasattr(dl, "_last_poll_time")
    assert not object.__new__(StreamingDataloader)._elasticity_tracking_enabled


def test_mutual_exclusion_with_step_switch_rejects_overlap_and_supports_mapping():
    cfg_bad = _trainer_cfg(mode="shadow", enable_switch=True)
    with pytest.raises(ValueError, match="overlaps"):
        validate_elasticity_config(
            cfg_bad, ElasticityConfig(mode="shadow"), HybridRolloutSwitchConfig(enable_switch=True)
        )
    devs = _make_devices(1, 6, shard=2, ro_ws=1)
    validate_elasticity_config(
        cfg_bad,
        ElasticityConfig(mode="shadow", eligible_devices=[2, 3, 4, 5, 6, 7]),
        HybridRolloutSwitchConfig(enable_switch=True),
        device_assignments=devs,
    )
    snap_ov = _make_snapshot(hybrid_switch_enabled=True, eligible_device_ids=(0, 1, 2, 3, 4, 5, 6, 7))
    dec = decide(snap_ov, ElasticityHistory(), _rfc_config())
    assert dec.action == "keep" and dec.reason == "step_switch_device_overlap"


# --------------------------------------------------------------------------- #
# Group 2: Staleness, metrics, supply, logger
# --------------------------------------------------------------------------- #


def test_p1_1_observer_timestamps_after_reads_and_rejects_skew_and_expiry():
    ticks = iter([100.0, 105.0, 110.0, 112.0])
    clock = lambda: next(ticks)  # noqa: E731
    obs = ElasticityObserver(
        dataloader_adapter=SimpleNamespace(read_dataloader_metrics=lambda: DataloaderMetrics(observed_at=clock())),
        rollout_adapter=SimpleNamespace(read_rollout_metrics=lambda: RolloutPoolMetrics(observed_at=clock())),
        trainer_adapter=SimpleNamespace(
            read_trainer_metrics=lambda: TrainerMetrics(observed_at=clock()),
            read_topology=lambda ro: _make_snapshot().topology,
            read_generation_and_version=lambda: (1, 5),
        ),
        clock=clock,
    )
    snap = obs.observe()
    assert snap.observed_at == 112.0
    assert (
        decide(snap, ElasticityHistory(), _rfc_config(max_observation_age_seconds=10.0), now=112.0).reason
        == "stale_observation"
    )


@pytest.mark.parametrize(
    "snap_kw,eval_now",
    [
        ({"now": 1000.0}, 1031.0),
        ({"now": 1000.0, "dl_observed_at": 969.0}, 1000.0),
        ({"now": 1000.0, "ro_observed_at": 1001.0}, 1000.0),
        ({"now": 1000.0, "tr_observed_at": 1000.5}, 1000.0),
        ({"now": 1000.0}, float("nan")),
    ],
)
def test_stale_observation_keeps_current_allocation(snap_kw, eval_now):
    snap = _make_snapshot(**snap_kw)
    dec = decide(snap, ElasticityHistory(), _rfc_config(max_observation_age_seconds=30.0), now=eval_now)
    assert dec.action == "keep" and dec.is_stale and dec.reason == "stale_observation" and not dec.telemetry_valid


def test_missing_or_invalid_critical_metric_refuses_resize():
    for kw, expected in [
        ({"sampleable_groups": None}, "dataloader.sampleable_groups"),
        ({"total_replicas": 0}, "rollout.total_replicas"),
        ({"active_replicas": 0, "total_inflight_requests": 3}, "rollout.active_replicas"),
        ({"update_duration_seconds": 0.0}, "trainer.update_duration_seconds"),
        ({"sample_wait_seconds": -1.0}, "trainer.sample_wait_seconds"),
    ]:
        dec = decide(_make_snapshot(**kw), ElasticityHistory(), _rfc_config())
        assert dec.action == "keep" and dec.reason == "missing_critical_metrics"
        assert expected in dec.missing_critical_metrics


def test_missing_optional_metrics_falls_back_to_core():
    snap = _make_snapshot(
        completed_groups_in_window=None,
        window_duration_seconds=None,
        max_concurrent_requests_per_replica=None,
        weight_sync_seconds=None,
        rollouter_idle_ratio=None,
        trainer_idle_ratio=None,
    )
    dec = decide(snap, ElasticityHistory(), _rfc_config())
    assert not dec.used_optional_metrics
    assert "rollout.max_concurrent_requests_per_replica" in dec.missing_optional_metrics
    assert "multiturn.tool_wait_ratio" in dec.missing_optional_metrics


def test_p1_2_stock_loader_supply_tracks_wait_and_backlog_shifts():
    s0 = _make_snapshot(
        now=100.0,
        global_step=1,
        optimizer_update=2,
        sampleable_groups=8,
        completed_groups_in_window=None,
        window_duration_seconds=None,
        consumed_groups_total=8,
        update_duration_seconds=40.0,
        sample_wait_seconds=0.0,
    )
    h1 = ElasticityHistory().record_snapshot(s0, bottleneck="none", decision_step=1)
    s1 = _make_snapshot(
        now=190.0,
        global_step=2,
        optimizer_update=4,
        sampleable_groups=10,
        completed_groups_in_window=None,
        window_duration_seconds=None,
        consumed_groups_total=16,
        update_duration_seconds=40.0,
        sample_wait_seconds=0.0,
    )
    _, t_sup, _, is_meas = estimate_current_rates(s1, h1)
    assert is_meas and math.isclose(t_sup, (90.0 / 10.0) * 4.0, rel_tol=1e-6)


def test_p2_r2_2_supply_mean_weighting_and_negative_delta_not_measured():
    s1 = _make_snapshot(now=100.0, global_step=1, optimizer_update=2, sampleable_groups=10, consumed_groups_total=10)
    s2 = _make_snapshot(
        now=180.0,
        global_step=2,
        optimizer_update=4,
        sampleable_groups=2,
        completed_groups_in_window=None,
        window_duration_seconds=None,
        consumed_groups_total=10,
    )
    h = ElasticityHistory().record_snapshot(s1, measured_supply_time_per_update=20.0, decision_step=1)
    h = h.record_snapshot(s2, measured_supply_time_per_update=40.0, decision_step=2)
    obs = h.get_allocation_observation(1, 6)
    assert obs is not None and obs.supply_observation_count == 2
    assert math.isclose(obs.mean_supply_time_per_update_seconds or 0.0, 30.0)
    _, _, _, is_meas = estimate_current_rates(s2, h.record_snapshot(s1, decision_step=1))
    assert not is_meas


def test_p2_2_dataloader_get_elasticity_metrics_zero_mutation_and_version_boundary():
    dl = _make_dl_stub(step=5, ready=0)
    dl.finished_keys["train"] = {"old", "fresh"}
    dl.prompt_global_steps["train"] = {"old": 4, "fresh": 5}
    dl.pending_keys["train"] = {"p1"}
    dl.finished_session_keys["train"] = {"p1_0", "p1_1"}
    m_cur = dl.get_elasticity_metrics("train", consumption_version=5)
    m_next = dl.get_elasticity_metrics("train", consumption_version=6)
    assert m_cur["sampleable_groups"] == 2 and m_next["sampleable_groups"] == 1
    assert m_cur["unfinished_sessions"] == 6 and dl.global_steps == 5
    # Non-inserting lookup for missing partition must not populate defaultdict keys.
    dl.get_elasticity_metrics("missing_part")
    assert "missing_part" not in dl.finished_keys and "missing_part" not in dl.pending_keys


def test_p2_3_invalid_inputs_and_raw_guards_do_not_contaminate_history():
    h = ElasticityHistory()
    bad = _make_snapshot(train_replicas=0)
    assert h.record_snapshot(bad) == h.reset_pressure()
    s_ok = _make_snapshot(update_duration_seconds=50.0, global_step=1)
    h1 = h.record_snapshot(s_ok, bottleneck="train", measured_supply_time_per_update=float("nan"), decision_step=1)
    obs = h1.get_allocation_observation(1, 6)
    assert obs is not None and obs.supply_observation_count == 0
    s_gap = _make_snapshot(update_duration_seconds=50.0, global_step=5)
    h2 = h1.record_snapshot(s_gap, bottleneck="train", decision_step=5)
    assert h2.sustained_pressure_steps == 1


def test_tool_wait_discount_zero_slots_step_gap_and_nonzero_downside():
    cfg = _rfc_config(tool_wait_discount_weight=1.0)
    snap = _make_snapshot(
        multiturn=MultiTurnMetrics(tool_wait_ratio=0.8, available_execution_slots=0, observed_at=1000.0)
    )
    disc, _, used = compute_tool_wait_discount(snap, cfg)
    assert used and math.isclose(disc, 0.1)
    s_ro = _make_snapshot(
        train_replicas=2,
        rollout_replicas=4,
        update_duration_seconds=30.0,
        completed_groups_in_window=2,
        window_duration_seconds=90.0,
        sampleable_groups=0,
        sample_wait_seconds=15.0,
        multiturn=MultiTurnMetrics(tool_wait_ratio=0.85, observed_at=1000.0),
    )
    dec = decide(s_ro, ElasticityHistory(), cfg)
    assert dec.action == "keep" and dec.bottleneck == "tool_bound" and dec.reason == "tool_wait_discounted"


def test_shadow_decision_logger_and_telemetry_error_safety(tmp_path, caplog):
    log_file = tmp_path / "shadow.jsonl"
    sl = ShadowDecisionLogger(enabled=True, log_path=str(log_file))
    snap = _make_snapshot(prepared_overlap_seconds=float("nan"))
    dec = decide(snap, ElasticityHistory(), _rfc_config())
    rec = sl.emit(snap, dec, mode="shadow")
    assert rec["applied"] is False
    parsed = json.loads(log_file.read_text().strip())
    assert parsed["event"] == "elasticity_decision"
    bad_sl = ShadowDecisionLogger(enabled=True, log_path=str(tmp_path))
    with caplog.at_level(logging.WARNING):
        bad_sl.emit(snap, dec, mode="shadow")
    t = _make_tr_stub(_trainer_cfg(mode="shadow"))
    t.elasticity_config = _rfc_config()
    t._elasticity_history = ElasticityHistory().record_snapshot(snap, bottleneck="train", decision_step=4)
    t._elasticity_shadow_logger = sl
    t._elasticity_warned_no_controller = False
    t._elasticity_clock = lambda: 1000.0
    t._get_elasticity_observer = lambda: SimpleNamespace(observe=lambda: (_ for _ in ()).throw(TimeoutError("boom")))
    t._run_elasticity_step_boundary()
    assert t._elasticity_history.sustained_pressure_steps == 0


def test_p3_trainer_adapter_no_blind_typeerror_retry():
    calls = 0

    class _BadDL:
        def get_elasticity_metrics(self, partition_id="train", consumption_version=None):
            nonlocal calls
            calls += 1
            raise TypeError("internal bug")

    ad = StreamingDataloaderObserverAdapter(_BadDL(), consumption_version_getter=lambda: 7)
    with pytest.raises(TypeError, match="internal bug"):
        ad.read_dataloader_metrics()
    assert calls == 1


# --------------------------------------------------------------------------- #
# Group 3: Economics, overlap, deferred, headroom, batch parity
# --------------------------------------------------------------------------- #


def test_synthetic_rfc_9268_expand_shrink_and_replay_determinism():
    cfg = _rfc_config()
    s_exp = _make_snapshot(
        train_replicas=1,
        rollout_replicas=6,
        update_duration_seconds=62.6,
        completed_groups_in_window=8,
        window_duration_seconds=85.2,
        sampleable_groups=16,
    )
    h = ElasticityHistory().record_snapshot(s_exp, bottleneck="train", decision_step=4)
    d1 = decide(s_exp, h, cfg, now=1000.0)
    d2 = decide(s_exp, h, cfg, now=1000.0)
    assert d1 == d2 and d1.plan is not None and d1.plan.direction == "expand_train"
    assert d1.plan.target_train_replicas == 2 and d1.plan.target_rollout_replicas == 4

    s_sh = _make_snapshot(
        train_replicas=2,
        rollout_replicas=4,
        update_duration_seconds=32.0,
        completed_groups_in_window=2,
        window_duration_seconds=120.0,
        sampleable_groups=0,
        sample_wait_seconds=20.0,
        total_inflight_requests=16,
    )
    hs = ElasticityHistory().record_snapshot(s_sh, bottleneck="rollout", decision_step=4)
    ds = decide(s_sh, hs, cfg, now=1000.0)
    assert ds.plan is not None and ds.plan.direction == "shrink_train"
    assert ds.plan.target_train_replicas == 1 and ds.plan.target_rollout_replicas == 6


@pytest.mark.parametrize(
    "prepared_ov,exp_imm_cred,exp_def_cred", [(0.0, 0.0, 10.0), (4.0, 4.0, 10.0), (15.0, 10.0, 10.0)]
)
def test_p2_7_and_p2_r2_3_overlap_bounded_immediate_and_deferred(prepared_ov, exp_imm_cred, exp_def_cred):
    cfg = _rfc_config(default_drain_seconds=10.0, default_expand_pause_seconds=18.8, default_overlap_credit_ratio=1.0)
    snap = _make_snapshot(
        prepared_overlap_seconds=prepared_ov,
        update_duration_seconds=62.6,
        completed_groups_in_window=8,
        window_duration_seconds=85.2,
        sampleable_groups=16,
    )
    h = ElasticityHistory().record_snapshot(snap, bottleneck="train", decision_step=4)
    dec = decide(snap, h, cfg, now=1000.0)
    assert dec.selected_candidate is not None
    imm_fc = dec.selected_candidate.switch_next_estimates[0]
    def_fc = dec.selected_candidate.defer_one_cycle_estimates[0]
    assert math.isclose(imm_fc.overlap_credit_seconds, exp_imm_cred)
    assert math.isclose(def_fc.overlap_credit_seconds, exp_def_cred)
    # Closed-form check catches any 10s drain undercharge on immediate switching.
    t_tr_post = 62.6 / (2.0 * 0.96)
    expected_imm_proposed = (10.0 - exp_imm_cred) + 18.8 + 8 * t_tr_post + 4 * 5.0
    assert math.isclose(imm_fc.proposed_seconds, expected_imm_proposed, rel_tol=1e-6)
    expected_def_proposed = 2 * 62.6 + 5.0 + (10.0 - exp_def_cred) + 18.8 + 6 * t_tr_post + 3 * 5.0
    assert math.isclose(def_fc.proposed_seconds, expected_def_proposed, rel_tol=1e-6)


def test_p2_7_and_p3_one_update_horizon_early_clear_zero_reverse_cost():
    cfg = _rfc_config(default_shrink_pause_seconds=0.0, early_clear_fraction=0.25)
    snap = _make_snapshot(remaining_updates=1, update_duration_seconds=62.6, sampleable_groups=16)
    dec = decide(snap, ElasticityHistory().record_snapshot(snap, bottleneck="train", decision_step=4), cfg, now=1000.0)
    assert dec.action == "keep" and dec.candidates
    assert dec.candidates[0].defer_one_cycle_estimates == ()
    assert dec.candidates[0].switch_next_estimates[2].switch_back_cost_seconds == 0.0


def test_p2_8_and_p2_9_deferred_progression_and_hard_constraint_revalidation():
    cfg = _rfc_config(default_drain_seconds=65.0)
    snap = _make_snapshot(
        now=1000.0,
        global_step=5,
        optimizer_update=10,
        weight_version=5,
        prepared_overlap_seconds=0.0,
        update_duration_seconds=62.6,
        completed_groups_in_window=8,
        window_duration_seconds=85.2,
        sampleable_groups=16,
    )
    plan = _save_plan_from_trainer(snap, cfg)
    assert plan.defer_cycles == 1 and plan.created_at_weight_version == 5 and plan.expected_weight_version == 6
    assert plan.earliest_commit_update == 12
    assert (
        validate_plan_freshness(
            plan, _make_snapshot(now=1001.0, global_step=5, optimizer_update=11, weight_version=5), cfg, now=1001.0
        ).action
        == "defer"
    )
    assert (
        "weight_version_mismatch"
        in validate_plan_freshness(
            plan, _make_snapshot(now=1001.0, global_step=5, optimizer_update=11, weight_version=7), cfg, now=1001.0
        ).reasons
    )
    assert (
        validate_plan_freshness(
            plan, _make_snapshot(now=1002.0, global_step=6, optimizer_update=12, weight_version=6), cfg, now=1002.0
        ).action
        == "commit"
    )
    assert (
        "weight_version_mismatch"
        in validate_plan_freshness(
            plan, _make_snapshot(now=1002.0, global_step=6, optimizer_update=12, weight_version=5), cfg, now=1002.0
        ).reasons
    )
    assert (
        "missed_commit_update"
        in validate_plan_freshness(
            plan, _make_snapshot(now=1003.0, global_step=7, optimizer_update=14, weight_version=6), cfg, now=1003.0
        ).reasons
    )
    assert (
        "missing_optimizer_update"
        in validate_plan_freshness(
            plan, _make_snapshot(now=1002.0, global_step=6, optimizer_update=None, weight_version=6), cfg, now=1002.0
        ).reasons
    )
    s_rev = _make_snapshot(
        now=1002.0,
        global_step=6,
        optimizer_update=12,
        weight_version=6,
        sampleable_groups=0,
        sample_wait_seconds=4.0,
        completed_groups_in_window=None,
        window_duration_seconds=None,
    )
    assert "bottleneck_reversed" in validate_plan_freshness(plan, s_rev, cfg, now=1002.0).reasons
    s_unk = _make_snapshot(
        now=1002.0,
        global_step=6,
        optimizer_update=12,
        weight_version=6,
        max_concurrent_requests_per_replica=None,
        completed_groups_in_window=None,
        window_duration_seconds=None,
        watermark_sessions=None,
        max_outstanding_groups=None,
        unfinished_sessions=0,
        total_inflight_requests=12,
    )
    r_unk = validate_plan_freshness(plan, s_unk, cfg, now=1002.0)
    assert r_unk.action == "defer" and "insufficient_supply_evidence" in r_unk.reasons


def test_p2_5_headroom_counts_only_active_surviving_replicas():
    cfg = _rfc_config(min_rollout_replicas=3, min_rollout_headroom_ratio=0.15)
    snap = _make_snapshot(
        active_replicas=4,
        total_replicas=6,
        replica_active=tuple((i, i < 4) for i in range(6)),
        replica_capacities=tuple((i, 10) for i in range(6)),
        inflight_by_replica=((0, 5), (1, 5), (2, 5), (3, 5), (4, 0), (5, 0)),
        total_inflight_requests=20,
    )
    assert enumerate_candidate_allocations(snap, cfg, "expand_train", t_supply_curr=42.6, is_measured_supply=True)[
        0
    ].feasible
    # Protect inactive 4,5 so donors must come from active 0..3, leaving only 2 active survivors (< min_ro=3).
    snap2 = replace(snap, topology=replace(snap.topology, protected_device_ids=(6, 7)))
    cands2 = enumerate_candidate_allocations(snap2, cfg, "expand_train", t_supply_curr=42.6, is_measured_supply=True)
    assert not cands2[0].feasible and "insufficient_rollout_capacity" in cands2[0].rejection_reasons
    snap3 = _make_snapshot(
        max_concurrent_requests_per_replica=None,
        watermark_sessions=None,
        max_outstanding_groups=None,
        unfinished_sessions=0,
        total_inflight_requests=4,
        inflight_by_replica=tuple((i, 1 if i < 4 else 0) for i in range(6)),
    )
    c3 = enumerate_candidate_allocations(snap3, cfg, "expand_train", t_supply_curr=42.6, is_measured_supply=True)
    assert not c3[0].feasible and "insufficient_supply_evidence" in c3[0].rejection_reasons


@pytest.mark.parametrize(
    "mini_batch_mode,ppo_mini,rollout_n,target_world,legacy_sp,nested_sp,group_size,vpp_ov,shuffle,expect_ok",
    [
        ("fixed_trajectory", 2, 2, 4, 1, 1, 1, None, False, True),
        ("fixed_trajectory", 3, 2, 4, 1, 1, 1, None, False, False),
        ("fixed_trajectory", 4, 2, 4, 2, 1, 2, None, False, True),
        ("fixed_trajectory", 4, 2, 4, 1, 1, 2, None, True, False),
        ("fixed_trajectory", 4, 2, 4, 1, 2, 1, 2, False, True),
    ],
)
def test_p2_6_batch_constraints_match_real_balanced_batches(
    monkeypatch,
    mini_batch_mode,
    ppo_mini,
    rollout_n,
    target_world,
    legacy_sp,
    nested_sp,
    group_size,
    vpp_ov,
    shuffle,
    expect_ok,
):
    import verl.trainer.ppo.v1.trainer_base as tb_mod

    monkeypatch.setattr(
        tb_mod,
        "append_padding_samples",
        lambda b, n, _: KVBatchMeta(
            partition_id=b.partition_id,
            keys=[*b.keys, *(f"p{i}" for i in range(n))],
            tags=[*b.tags, *([{"seq_len": 1, "is_padding": True}] * n)],
            extra_info=b.extra_info,
        ),
    )
    monkeypatch.setattr(tb_mod.tq, "kv_clear", lambda **kw: None)
    eff_sp = legacy_sp if legacy_sp > 1 else nested_sp
    dp = target_world // eff_sp if vpp_ov is None else 2
    if vpp_ov is not None:
        with initialize_config_module(config_module="verl.trainer.config", version_base=None):
            cfg = compose(
                config_name="ppo_trainer",
                overrides=[
                    "model_engine=megatron",
                    "trainer.v1.trainer_mode=separate_async",
                    f"trainer.n_gpus_per_node={target_world}",
                    f"trainer.v1.mini_batch_mode={mini_batch_mode}",
                    "algorithm.adv_estimator=grpo",
                    f"data.train_batch_size={ppo_mini * 2}",
                    f"actor_rollout_ref.actor.ppo_mini_batch_size={ppo_mini}",
                    f"actor_rollout_ref.rollout.n={rollout_n}",
                ],
            )
        with open_dict(cfg.actor_rollout_ref.actor):
            cfg.actor_rollout_ref.actor.use_dynamic_bsz, cfg.actor_rollout_ref.actor.shuffle = True, shuffle
            cfg.actor_rollout_ref.actor.megatron.pipeline_model_parallel_size = (
                cfg.actor_rollout_ref.actor.megatron.virtual_pipeline_model_parallel_size
            ) = 2
            cfg.actor_rollout_ref.actor.megatron.dynamic_context_parallel = False
            cfg.actor_rollout_ref.actor.megatron.override_transformer_config = {
                "microbatch_group_size_per_vp_stage": vpp_ov
            }
    else:
        cfg = OmegaConf.from_dotlist(
            [
                "trainer.nnodes=1",
                f"trainer.n_gpus_per_node={target_world}",
                f"trainer.v1.mini_batch_mode={mini_batch_mode}",
                f"data.train_batch_size={ppo_mini}",
                "actor_rollout_ref.actor.strategy=fsdp2",
                f"actor_rollout_ref.actor.ppo_mini_batch_size={ppo_mini}",
                "actor_rollout_ref.actor.use_dynamic_bsz=true",
                "actor_rollout_ref.actor.ppo_epochs=1",
                f"actor_rollout_ref.actor.shuffle={shuffle}",
                f"actor_rollout_ref.actor.ulysses_sequence_parallel_size={legacy_sp}",
                f"actor_rollout_ref.actor.fsdp_config.fsdp_size={target_world}",
                f"actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size={nested_sp}",
                "actor_rollout_ref.rollout.nnodes=1",
                "actor_rollout_ref.rollout.n_gpus_per_node=1",
                f"actor_rollout_ref.rollout.n={rollout_n}",
                "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
                "actor_rollout_ref.rollout.data_parallel_size=1",
                "actor_rollout_ref.rollout.pipeline_model_parallel_size=1",
            ]
        )

    class _Tr(PPOTrainer):
        def on_sample_end(self, *a, **kw):
            pass

        def on_step_end(self, *a, **kw):
            pass

    tr = object.__new__(_Tr)
    tr.config, tr.tokenizer = cfg, SimpleNamespace(eos_token_id=0)
    topo = AllocationTopology(
        total_devices=target_world + 1,
        shard_group_size=target_world,
        rollout_replica_size=1,
        train_replicas=1,
        rollout_replicas=1,
        parameter_sync_step=1,
        train_batch_size=ppo_mini,
        ppo_mini_batch_size=ppo_mini,
        rollout_n=rollout_n,
        mini_batch_mode=mini_batch_mode,
        use_dynamic_bsz=True,
        ulysses_sp_size=eff_sp,
        vpp_divisor=vpp_ov or 1,
        force_group_size=group_size,
        shuffle=shuffle,
    )
    assert check_target_batch_constraints(topo, 1)[0] is expect_ok
    rows = ppo_mini * rollout_n
    batch = KVBatchMeta(
        partition_id="train",
        keys=[f"k{i}" for i in range(rows)],
        tags=[{"seq_len": 16}] * rows,
        extra_info={"force_group_size": group_size},
    )
    wg = SimpleNamespace(_dispatch_info={"actor": [SimpleNamespace(dp_rank=r) for r in range(dp)]})
    call = lambda: list(
        tr._balanced_batches(
            batch, worker_group=wg, mesh_name="actor", extra_info={}, model_config=cfg.actor_rollout_ref.actor
        )
    )  # noqa: E731
    if expect_ok:
        call()
    else:
        with pytest.raises(ValueError):
            call()
    assert (
        decide(_make_snapshot(actor_strategy="megatron"), ElasticityHistory(), _rfc_config()).reason
        == "unsupported_backend"
    )


def test_p2_r3_1_rejected_telemetry_resets_pressure_and_blocks_cold_trial():
    cfg = _rfc_config(sustained_pressure_steps=2)
    s_good = _make_snapshot(global_step=4, update_duration_seconds=62.6, sampleable_groups=16)
    t = _make_tr_stub(_trainer_cfg(mode="shadow"))
    t.elasticity_config = cfg
    t._elasticity_history = ElasticityHistory().record_snapshot(s_good, bottleneck="train", decision_step=4)
    t._elasticity_shadow_logger = ShadowDecisionLogger(enabled=False)
    t._elasticity_warned_no_controller = False
    t._elasticity_clock = lambda: 1000.0
    s_bad = _make_snapshot(global_step=5, placement_invalid=True)
    t._get_elasticity_observer = lambda: SimpleNamespace(observe=lambda: s_bad)
    t._run_elasticity_step_boundary()
    assert t._elasticity_history.sustained_pressure_steps == 0
    s_next = _make_snapshot(global_step=6, update_duration_seconds=62.6, sampleable_groups=16)
    dec = decide(s_next, t._elasticity_history, cfg, now=1000.0)
    assert dec.action == "keep" and dec.reason == "rejected_insufficient_pressure"


# --------------------------------------------------------------------------- #
# Group 4: Device maps, placement, #9546, CR-2..CR-4, P2.R22.1-P2.R22.4 units
# --------------------------------------------------------------------------- #


def test_p2_4_device_map_restrictions_disagg_extra_pools_and_ownership_resets():
    cfg = _trainer_cfg(mode="shadow", extra_rp=True)
    tr_ad = SeparateAsyncTrainerObserverAdapter(_make_tr_stub(cfg), _rfc_config())
    ro = RolloutPoolMetrics(
        total_replicas=6, active_replicas=6, replica_ids=tuple(range(6)), replica_world_sizes=(1,) * 6
    )
    assert tr_ad.read_topology(ro).placement_invalid
    # Multi-node int_map without explicit trainer devices must not fabricate ownership.
    cfg_2n = _trainer_cfg(mode="shadow", tr_nn=2, tr_gpn=2, ro_nn=1, ro_gpn=4)
    ro_int = replace(
        ro,
        total_replicas=4,
        replica_ids=(0, 1, 2, 3),
        replica_world_sizes=(1,) * 4,
        replica_devices=tuple((i, (4 + i,)) for i in range(4)),
    )
    t2 = SeparateAsyncTrainerObserverAdapter(_make_tr_stub(cfg_2n), _rfc_config()).read_topology(ro_int)
    assert t2.devices == ()
    # RolloutPoolTargets non-PD fallback works; PD disables fallback.
    tgt = RolloutPoolTargets([], [], [2, 2], [], False)
    ad_np = LLMServerManagerObserverAdapter(
        SimpleNamespace(get_pool_weight_transfer_targets=lambda name: tgt), disaggregation_enabled=False
    )
    assert ad_np.read_rollout_metrics().total_replicas == 2
    ad_pd = LLMServerManagerObserverAdapter(
        SimpleNamespace(get_pool_weight_transfer_targets=lambda name: tgt), disaggregation_enabled=True
    )
    assert ad_pd.read_rollout_metrics().total_replicas is None
    # Stale membership_identity fails closed.
    s_base = _make_snapshot()
    s_tampered = replace(s_base, topology=replace(s_base.topology, membership_identity=(("train", 0, 0, "bogus"),)))
    assert decide(s_tampered, ElasticityHistory(), _rfc_config()).reason == "invalid_device_mapping"
    # Nested wg_pool conflict fails closed.
    wp = SimpleNamespace(device_ids=[0, 1], pgs=None, store=None)
    ap = SimpleNamespace(device_ids=[2, 3], pgs=None, store=None)
    t_conf = SeparateAsyncTrainerObserverAdapter(
        _make_tr_stub(
            _trainer_cfg(mode="shadow"), actor_pool=ap, actor_wg=SimpleNamespace(resource_pool=wp, workers=None)
        ),
        _rfc_config(),
    )
    assert t_conf.read_topology(ro).placement_invalid
    # Local LLMServerManager async snapshot reads active/inflight.
    reps = [_make_cpu_rep(i) for i in range(2)]
    mgr = _make_mgr(reps, inflight_ids=["a", "b"])
    res = asyncio.run(mgr.get_elasticity_metrics("standalone"))
    assert res["total_replicas"] == 2 and res["total_inflight_requests"] == 2 and not res["placement_invalid"]


def test_stateless_placement_strict_rank_bundle_index_multiplicity_and_gcs_units(monkeypatch):
    # Strict non-bool rank & world_size.
    bad_rep = _make_cpu_rep(0)
    bad_rep.replica_rank = True  # type: ignore[assignment]
    res = asyncio.run(_make_mgr([bad_rep]).get_elasticity_metrics("standalone"))
    assert res["placement_invalid"] and res["total_replicas"] is None
    # Multiplicity 2+1 vs 1+2 mismatch fails closed.
    t_a = (("pg_bundle", "n0", "p0", 0), ("pg_bundle", "n0", "p0", 1), ("pg_bundle", "n1", "p0", 2))
    r_b = (
        ("n0", "p0", 0, None, ("a", 0, 1, 1)),
        ("n1", "p0", 1, None, ("b", 0, 2, 1)),
        ("n1", "p0", 2, None, ("c", 0, 3, 1)),
    )
    assert not _reconcile_workers_with_pg_slots(r_b, t_a, {"p0": 3})[0]
    # Singleton store==1 allows raw_idx=None; multi-bundle rejects raw_idx=None.
    t_1 = (("pg_bundle", "n0", "p1", 0),)
    r_1 = (("n0", "p1", None, None, ("a", 0, 1, 1)),)
    assert _reconcile_workers_with_pg_slots(r_1, t_1, {"p1": 1})[0]
    assert not _reconcile_workers_with_pg_slots(r_1, t_1, {"p1": None})[0]
    # Non-mutating bundle_cache & duplicate PG ID rejection.
    pg1, pg2 = _FakePG("pgdup", bundle_cache=[{"CPU": 2.0}]), _FakePG("pgdup", bundle_cache=[{"CPU": 2.0}])
    _patch_ray_internals(monkeypatch, {"pgdup": _pg_tbl("pgdup", {0: "n0"}, [{"CPU": 2.0}])}, {})
    assert _extract_pg_bundle_placements_detailed(SimpleNamespace(pgs=[pg1, pg2], store=[1, 1]), 2)[0] == "invalid"
    assert pg1.bundle_cache == [{"CPU": 2.0}]
    # 3-CPU vs 2-CPU mismatch fails closed in observer.
    ro_3cpu = RolloutPoolMetrics(
        total_replicas=1,
        active_replicas=1,
        replica_ids=(0,),
        replica_world_sizes=(1,),
        replica_placements=((0, (("pg_bundle", "n0", "pr", 0),)),),
        replica_bundle_resources=((0, (("CPU", 3.0),)),),
    )
    pg_tr = _FakePG("pt", bundle_cache=[{"CPU": 2.0}, {"CPU": 2.0}])
    _patch_ray_internals(
        monkeypatch,
        {"pt": _pg_tbl("pt", {0: "n0", 1: "n0"}, [{"CPU": 2.0}, {"CPU": 2.0}])},
        {},
    )
    tr_ad = SeparateAsyncTrainerObserverAdapter(
        _make_tr_stub(_trainer_cfg(mode="shadow", ro_gpn=1), actor_pool=SimpleNamespace(pgs=[pg_tr], store=[2])),
        _rfc_config(),
    )
    assert tr_ad.read_topology(ro_3cpu).placement_invalid
    # Stock 3-CPU trainer vs 2-CPU rollout GPU bundle specs are compatible.
    monkeypatch.setattr(ray.actor, "ActorHandle", _FakeHandle)
    monkeypatch.setattr(ray, "get", lambda refs, **kw: list(refs))
    pg_g = _FakePG("ptg", bundle_cache=[{"CPU": 3.0, "GPU": 1.0}] * 2)
    _patch_ray_internals(
        monkeypatch,
        {"ptg": _pg_tbl("ptg", {0: "n0", 1: "n0"}, [{"CPU": 3.0, "GPU": 1.0}] * 2)},
        {"g0": _actor_info(1), "g1": _actor_info(2)},
    )
    ro_2cg = RolloutPoolMetrics(
        total_replicas=1,
        active_replicas=1,
        replica_ids=(0,),
        replica_world_sizes=(1,),
        replica_placements=((0, (("accel", "n0", (0, 2)),)),),
        replica_bundle_resources=((0, (("CPU", 2.0), ("GPU", 1.0))),),
    )
    wg_g = SimpleNamespace(
        workers=[_FakeHandle("g0", ("n0", ("0",), "ptg", 0)), _FakeHandle("g1", ("n0", ("1",), "ptg", 1))]
    )
    assert (
        not SeparateAsyncTrainerObserverAdapter(
            _make_tr_stub(
                _trainer_cfg(mode="shadow", ro_gpn=1), actor_pool=SimpleNamespace(pgs=[pg_g], store=[2]), actor_wg=wg_g
            ),
            _rfc_config(),
        )
        .read_topology(ro_2cg)
        .placement_invalid
    )
    # GCS outage / dead / restart fails closed in LLMServerManager.
    w = _FakeHandle("a0", ("n0", ("0",), "pg0", 0))
    rep_w = _make_cpu_rep(0, rp=SimpleNamespace(pgs=[_FakePG("pg0")], store=[1]), workers=[w])
    monkeypatch.setattr(ray.actor, "ActorHandle", _FakeHandle)
    _patch_ray_internals(
        monkeypatch, {"pg0": _pg_tbl("pg0", {0: "n0"}, [{"GPU": 1.0, "CPU": 1.0}])}, {"a0": RuntimeError("gcs")}
    )
    assert asyncio.run(_make_mgr([rep_w]).get_elasticity_metrics("standalone"))["placement_invalid"]
    _patch_ray_internals(
        monkeypatch, {"pg0": _pg_tbl("pg0", {0: "n0"}, [{"GPU": 1.0, "CPU": 1.0}])}, {"a0": _actor_info(10)}
    )
    assert not asyncio.run(_make_mgr([rep_w]).get_elasticity_metrics("standalone"))["placement_invalid"]
    seq = iter([_actor_info(10, restarts=0), _actor_info(11, restarts=1)])
    _patch_ray_internals(
        monkeypatch, {"pg0": _pg_tbl("pg0", {0: "n0"}, [{"GPU": 1.0, "CPU": 1.0}])}, {"a0": lambda: next(seq)}
    )
    assert asyncio.run(_make_mgr([rep_w]).get_elasticity_metrics("standalone"))["placement_invalid"]
    # Pre/post _replica_sig drift fails closed.
    rep_drift = _make_cpu_rep(0, rp=SimpleNamespace(pgs=[_FakePG("pg0")], store=[1]), workers=[w])
    calls = 0

    def _mut_tbl():
        nonlocal calls
        calls += 1
        if calls == 1:
            rep_drift.healthy = False
        return _pg_tbl("pg0", {0: "n0"}, [{"GPU": 1.0, "CPU": 1.0}])

    _patch_ray_internals(monkeypatch, {"pg0": _mut_tbl}, {"a0": _actor_info(10)})
    assert asyncio.run(_make_mgr([rep_drift]).get_elasticity_metrics("standalone"))["placement_invalid"]


def test_pr9546_workerless_server_driven_rollout_placements_units(monkeypatch):
    # GPU workerless RolloutPlacement emits accel tokens matching PG nodes.
    pg = _FakePG("pgs", bundle_cache=[{"CPU": 1.0, "GPU": 1.0}] * 4)
    _patch_ray_internals(
        monkeypatch,
        {"pgs": _pg_tbl("pgs", {i: "node0" for i in range(4)}, [{"CPU": 1.0, "GPU": 1.0}] * 4)},
        {},
    )
    pool_slice = SimpleNamespace(pgs=[pg], store=[4], start_bundle_index=2, subgroup_world_size=2)
    rep = _make_cpu_rep(
        0,
        ws=2,
        rp=pool_slice,
        workers=[],
        placements=[RolloutPlacement("node0", ["2"]), RolloutPlacement("node0", ["3"])],
    )
    res = asyncio.run(_make_mgr([rep]).get_elasticity_metrics("standalone"))
    assert not res["placement_invalid"]
    assert res["replica_placements"] == ((0, (("accel", "node0", (0, 2)), ("accel", "node0", (0, 3)))),)
    # Empty accel on GPU bundle fails closed.
    rep_empty = _make_cpu_rep(
        0, ws=2, rp=pool_slice, workers=[], placements=[RolloutPlacement("node0", []), RolloutPlacement("node0", [])]
    )
    assert asyncio.run(_make_mgr([rep_empty]).get_elasticity_metrics("standalone"))["placement_invalid"]
    # Node mismatch vs PG token fails closed.
    rep_nm = _make_cpu_rep(
        0,
        ws=2,
        rp=pool_slice,
        workers=[],
        placements=[RolloutPlacement("nodeX", ["2"]), RolloutPlacement("node0", ["3"])],
    )
    assert asyncio.run(_make_mgr([rep_nm]).get_elasticity_metrics("standalone"))["placement_invalid"]
    # Accel on CPU-only bundle fails closed.
    _patch_ray_internals(monkeypatch, {"pgc": _pg_tbl("pgc", {0: "node0"}, [{"CPU": 1.0}])}, {})
    rep_cpu = _make_cpu_rep(
        0,
        ws=1,
        rp=SimpleNamespace(pgs=[_FakePG("pgc")], store=[1]),
        workers=[],
        placements=[RolloutPlacement("node0", ["0"])],
    )
    assert asyncio.run(_make_mgr([rep_cpu]).get_elasticity_metrics("standalone"))["placement_invalid"]
    # Sliced SubRayResourcePool without store fails closed.
    assert _extract_pg_bundle_placements_detailed(SimpleNamespace(pgs=[pg], start_bundle_index=0), 2)[0] == "invalid"


def test_pr9582_hsdp_and_r22_rank_group_pg_boundary_units(monkeypatch):
    monkeypatch.setattr(ray.actor, "ActorHandle", _FakeHandle)
    monkeypatch.setattr(ray, "get", lambda refs, **kw: list(refs))
    pgs = [_FakePG("pt0"), _FakePG("pt1")]
    _patch_ray_internals(
        monkeypatch,
        {
            "pt0": _pg_tbl("pt0", {0: "n0", 1: "n0"}, [{"CPU": 1.0}] * 2),
            "pt1": _pg_tbl("pt1", {0: "n1", 1: "n1"}, [{"CPU": 1.0}] * 2),
        },
        {f"a{i}": _actor_info(100 + i) for i in range(4)},
    )
    cfg = _trainer_cfg(mode="shadow", tr_nn=2, tr_gpn=2, ro_nn=1, ro_gpn=2, fsdp=2)
    ro = RolloutPoolMetrics(
        total_replicas=2,
        active_replicas=2,
        replica_ids=(0, 1),
        replica_world_sizes=(1, 1),
        replica_placements=((0, (("pg_bundle", "n0", "pr", 0),)), (1, (("pg_bundle", "n0", "pr", 1),))),
        replica_bundle_resources=((0, (("CPU", 1.0),)), (1, (("CPU", 1.0),))),
    )
    w_ok = [
        _FakeHandle("a0", ("n0", (), "pt0", 0)),
        _FakeHandle("a1", ("n0", (), "pt0", 1)),
        _FakeHandle("a2", ("n1", (), "pt1", 0)),
        _FakeHandle("a3", ("n1", (), "pt1", 1)),
    ]
    ap = SimpleNamespace(pgs=pgs, store=[2, 2])
    topo_ok = SeparateAsyncTrainerObserverAdapter(
        _make_tr_stub(cfg, actor_pool=ap, actor_wg=SimpleNamespace(workers=w_ok)), _rfc_config()
    ).read_topology(ro)
    assert not topo_ok.placement_invalid and len(topo_ok.devices) == 6
    topo_bad = SeparateAsyncTrainerObserverAdapter(
        _make_tr_stub(cfg, actor_pool=ap, actor_wg=SimpleNamespace(workers=[w_ok[0], w_ok[2], w_ok[1], w_ok[3]])),
        _rfc_config(),
    ).read_topology(ro)
    assert topo_bad.placement_invalid


def test_pr9582_int_map_and_r22_trainer_incarnation_enrichment_units(monkeypatch):
    monkeypatch.setattr(ray.actor, "ActorHandle", _FakeHandle)
    monkeypatch.setattr(ray, "get", lambda refs, **kw: list(refs))
    pg = _FakePG("pt0")
    _patch_ray_internals(
        monkeypatch,
        {"pt0": _pg_tbl("pt0", {0: "n0", 1: "n0"}, [{"CPU": 1.0, "GPU": 1.0}] * 2)},
        {"ta0": _actor_info(200), "ta1": _actor_info(201)},
    )
    w = [_FakeHandle("ta0", ("n0", ("0",), "pt0", 0)), _FakeHandle("ta1", ("n0", ("1",), "pt0", 1))]
    ap, cfg = SimpleNamespace(pgs=[pg], store=[2], device_ids=[0, 1]), _trainer_cfg(mode="shadow", ro_gpn=2)
    ro = RolloutPoolMetrics(
        total_replicas=2,
        active_replicas=2,
        replica_ids=(0, 1),
        replica_world_sizes=(1, 1),
        replica_devices=((0, (2,)), (1, (3,))),
    )
    topo = SeparateAsyncTrainerObserverAdapter(
        _make_tr_stub(cfg, actor_pool=ap, actor_wg=SimpleNamespace(workers=w)), _rfc_config()
    ).read_topology(ro)
    assert not topo.placement_invalid and topo.device_namespace == "int_device_id"
    assert all(
        isinstance(d.physical_id, str) and ":actor=ta" in d.physical_id for d in topo.devices if d.owner == "train"
    )
    exp = _make_devices(1, 2, shard=2, ro_ws=1)
    exp_bad = (replace(exp[0], physical_id="accel:n0:0:0:actor=old:r=0:pid=1:st=1"), *exp[1:])
    assert (
        SeparateAsyncTrainerObserverAdapter(
            _make_tr_stub(cfg, actor_pool=ap, actor_wg=SimpleNamespace(workers=w), raw_exp=exp_bad), _rfc_config()
        )
        .read_topology(ro)
        .placement_invalid
    )
    ro_dup = replace(ro, replica_actor_incarnations=((0, (("ta0", 0, 200, 100),)), (1, (("rb1", 0, 300, 100),))))
    assert (
        SeparateAsyncTrainerObserverAdapter(
            _make_tr_stub(cfg, actor_pool=ap, actor_wg=SimpleNamespace(workers=w)), _rfc_config()
        )
        .read_topology(ro_dup)
        .placement_invalid
    )


def test_pr9582_multinode_opaque_ray_and_r22_actor_suffix_units():
    tok = ("accel", "node-a", (0, 1))
    inc = ("deadbeef", 0, 42, 999)
    pid = format_physical_placement_id(tok, inc)
    ok, ptok, pinc = parse_physical_placement_id(pid)
    assert ok and ptok == tok and pinc == inc
    for bad in ("pg_bundle:n0:p0:0:actor=a:r=01:pid=1:st=0", "accel:n0:0:0:actor=a:r=0:pid=0:st=0", "bogus:x"):
        assert not parse_physical_placement_id(bad)[0]
    # Direct-construction guards in observer.py reject malformed health, ids, ws, list tokens, mixed kinds, bad incs.
    ad = SeparateAsyncTrainerObserverAdapter(_make_tr_stub(_trainer_cfg(mode="shadow", ro_gpn=2)), _rfc_config())
    base_ro = dict(total_replicas=2, active_replicas=2, replica_ids=(0, 1), replica_world_sizes=(1, 1))
    for bad_ro in [
        RolloutPoolMetrics(**{**base_ro, "replica_health": ((True, True),)}),  # type: ignore[arg-type]
        RolloutPoolMetrics(**{**base_ro, "replica_health": ((0, "yes"),)}),  # type: ignore[arg-type]
        RolloutPoolMetrics(**{**base_ro, "replica_ids": (True, 1)}),
        RolloutPoolMetrics(**{**base_ro, "replica_world_sizes": (True, 1)}),
        RolloutPoolMetrics(
            **{**base_ro, "replica_placements": ((0, (("pg_bundle", "n0", "p", 0),)), (1, (("accel", "n0", (0, 0)),)))}
        ),
        RolloutPoolMetrics(
            **{
                **base_ro,
                "replica_placements": ((0, (("pg_bundle", "n0", "p", 0),)), (0, (("pg_bundle", "n0", "p", 1),))),
            }
        ),
        RolloutPoolMetrics(**{**base_ro, "replica_actor_incarnations": ((0, (("a0", 0, 0, 1),)),)}),
        RolloutPoolMetrics(
            **{**base_ro, "replica_actor_incarnations": ((0, (("a0", 0, 1, 1),)), (0, (("a1", 0, 2, 1),)))}
        ),
    ]:
        assert ad.read_topology(bad_ro).placement_invalid


def test_r22_topology_shape_and_fsdp_size_guards_units():
    for bad_fsdp in (3, True, 0, -2):
        ad = SeparateAsyncTrainerObserverAdapter(
            _make_tr_stub(_trainer_cfg(mode="shadow", tr_gpn=2, fsdp=bad_fsdp)), _rfc_config()
        )
        ro = RolloutPoolMetrics(total_replicas=6, active_replicas=6)
        assert ad.read_topology(ro).placement_invalid
    # Policy rejects mismatched total_devices, invalid namespace, duplicate placement tokens, bad actor incarnations.
    s = _make_snapshot()
    assert (
        decide(replace(s, topology=replace(s.topology, total_devices=99)), ElasticityHistory(), _rfc_config()).reason
        == "invalid_device_mapping"
    )
    assert (
        decide(
            replace(s, topology=replace(s.topology, device_namespace="bad_ns")), ElasticityHistory(), _rfc_config()
        ).reason
        == "invalid_device_mapping"
    )  # type: ignore[arg-type]
    dup_pl = tuple((i, (("pg_bundle", "n0", "p", 0),)) for i in range(6))
    assert (
        decide(
            replace(s, rollout=replace(s.rollout, replica_placements=dup_pl)), ElasticityHistory(), _rfc_config()
        ).reason
        == "invalid_device_mapping"
    )
    bad_inc = ((0, (("aid", 0, 0, 1),)),)
    assert (
        decide(
            replace(s, rollout=replace(s.rollout, replica_actor_incarnations=bad_inc)),
            ElasticityHistory(),
            _rfc_config(),
        ).reason
        == "invalid_device_mapping"
    )


# --------------------------------------------------------------------------- #
# Group 5: 5 focused live local-Ray tests
# --------------------------------------------------------------------------- #


def _with_local_ray(fn, *, num_cpus: int = 12):
    tmp_dir = _make_short_ray_tmp_dir("r9268_")
    pgs: list = []
    started = False
    try:
        if not ray.is_initialized():
            ray.init(
                address="local",
                num_cpus=num_cpus,
                ignore_reinit_error=True,
                include_dashboard=False,
                log_to_driver=False,
                _temp_dir=tmp_dir,
            )
            started = True
        fn(pgs)
    finally:
        rm = importlib.import_module("ray.util.placement_group").remove_placement_group
        for pg in pgs:
            try:
                rm(pg)
            except Exception:
                pass
        if started:
            ray.shutdown()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_p1_r2_1_public_init_and_stock_3cpu_vs_2cpu_on_ray():
    from verl.single_controller.ray.base import RayResourcePool

    def _run(pgs):
        @ray.remote(num_cpus=0)
        class _DL:
            def __init__(self):
                import time as _t

                from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloaderAsync as _SDA

                self._dl = object.__new__(_SDA)
                self._dl._init_replay_state(
                    enable_elasticity_metrics=True,
                    max_off_policy_threshold=8,
                    max_off_policy_strategy="drop",
                    sampler_kwargs={},
                    poll_interval=0.5,
                )
                self._dl.default_rollout_n, self._dl.watermark_sessions, self._dl.max_outstanding_groups = 8, 128, 32
                self._dl.global_steps, self._dl._last_poll_time = 3, _t.time()
                self._dl._consumed_groups_total["train"] = 24
                self._dl.finished_keys["train"] = {f"g{i}" for i in range(16)}
                self._dl.prompt_global_steps["train"] = {f"g{i}": 3 for i in range(16)}

            def get_elasticity_metrics(self, partition_id="train", consumption_version=None):
                import time as _t

                self._dl._last_poll_time = _t.time()
                return self._dl.get_elasticity_metrics(partition_id, consumption_version=consumption_version)

        @ray.remote(num_cpus=0)
        class _Mgr:
            def __init__(self, create_pgs: bool, ro_cpus: int, tag: str):
                import ray as _ray
                from omegaconf import OmegaConf as _OC

                from verl.single_controller.ray.base import RayResourcePool as _RP
                from verl.workers.config.rollout import RolloutConfig as _RC
                from verl.workers.rollout.llm_server import LLMServerManager as _LSM
                from verl.workers.rollout.llm_server import RolloutPool as _RPool
                from verl.workers.rollout.replica import RolloutReplica as _RR
                from verl.workers.rollout.router import GlobalRequestLoadBalancer as _LB

                class _Rep(_RR):
                    async def launch_servers(self):
                        raise AssertionError("no GPU")

                reps = []
                for i in range(6):
                    rp = _RP(process_on_nodes=[1], use_gpu=False, max_colocate_count=1, name_prefix=f"r_{tag}_{i}")
                    if create_pgs and ro_cpus == 1:
                        rp.get_placement_groups(strategy="PACK")
                    elif create_pgs:
                        rp.pgs = [_ray.util.placement_group([{"CPU": ro_cpus}], strategy="PACK")]
                        _ray.get(rp.pgs[0].ready())
                    rep = _Rep(i, _RC(name="vllm", tensor_model_parallel_size=1), _OC.create({}), 6)
                    rep.resource_pool, rep.max_concurrent_requests = rp, 16
                    rep._server_handle = rep._server_address = f"http://r-{tag}-{i}"
                    reps.append(rep)
                addrs = [r._server_address for r in reps]
                self._reps, self._mgr = reps, object.__new__(_LSM)
                self._mgr._pools = {"standalone": _RPool("standalone", reps, _OC.create({}), addrs, addrs)}
                self._mgr.global_load_balancer = _LB(dict(zip(addrs, addrs, strict=True)))
                for i in range(12):
                    self._mgr.global_load_balancer.acquire_server(str(i))

            def get_pgs(self):
                return [pg for r in self._reps for pg in (r.resource_pool.pgs or ())]

            async def get_elasticity_metrics(self, name="standalone"):
                return await self._mgr.get_elasticity_metrics(name)

        tr_rp = RayResourcePool(process_on_nodes=[2], use_gpu=False, max_colocate_count=1, name_prefix="tr_p1")
        pgs.extend(tr_rp.get_placement_groups(strategy="PACK"))
        dl, mgr_ok = _DL.remote(), _Mgr.remote(True, 1, "ok")
        pgs.extend(ray.get(mgr_ok.get_pgs.remote()))
        t = _make_tr_stub(_trainer_cfg(mode="shadow"), actor_pool=tr_rp, gs=3)
        t.streaming_dataloader, t.llm_server_manager, t.elasticity_config = dl, mgr_ok, _rfc_config()
        t._elasticity_history, t._elasticity_shadow_logger, t._elasticity_warned_no_controller = (
            ElasticityHistory(),
            ShadowDecisionLogger(enabled=False),
            False,
        )
        t._run_elasticity_step_boundary()
        assert t._elasticity_history.last_membership_identity
        ro_no = LLMServerManagerObserverAdapter(_Mgr.remote(False, 1, "no"), ray_get=ray.get).read_rollout_metrics()
        assert (
            SeparateAsyncTrainerObserverAdapter(
                _make_tr_stub(_trainer_cfg(mode="shadow"), actor_pool=None, gs=3), _rfc_config()
            )
            .read_topology(ro_no)
            .devices
            == ()
        )
        mgr_3c = _Mgr.remote(True, 3, "3c")
        pgs.extend(ray.get(mgr_3c.get_pgs.remote()))
        ro_3c = LLMServerManagerObserverAdapter(mgr_3c, ray_get=ray.get).read_rollout_metrics()
        assert SeparateAsyncTrainerObserverAdapter(t, _rfc_config()).read_topology(ro_3c).placement_invalid

    _with_local_ray(_run, num_cpus=28)


def _spawn_pg_workers(pg_slots: list[tuple]):
    @ray.remote(num_cpus=0)
    class _W:
        def ok(self):
            return True

    strat = ray.util.scheduling_strategies.PlacementGroupSchedulingStrategy
    ws = [
        _W.options(scheduling_strategy=strat(placement_group=pg, placement_group_bundle_index=bi)).remote()
        for pg, bi in pg_slots
    ]
    ray.get([w.ok.remote() for w in ws])
    return ws


def _make_pg_pool(pgs: list, n: int, prefix: str):
    from verl.single_controller.ray.base import RayResourcePool

    rp = RayResourcePool(process_on_nodes=[n], use_gpu=False, max_colocate_count=1, name_prefix=prefix)
    pgs.extend(rp.get_placement_groups(strategy="PACK"))
    return rp


def test_live_ray_actor_liveness_and_donor_pg_replacement_on_ray():
    def _run(pgs):
        rp_tr = _make_pg_pool(pgs, 2, "tr_lv")
        ro_rps = [_make_pg_pool(pgs, 1, f"ro_lv{i}") for i in range(6)]
        ws = _spawn_pg_workers([(rp.pgs[0], 0) for rp in ro_rps])
        reps = [_make_cpu_rep(i, rp=ro_rps[i], workers=[ws[i]]) for i in range(6)]
        mgr = _make_mgr(reps, inflight_ids=[])
        res = asyncio.run(mgr.get_elasticity_metrics("standalone"))
        assert not res["placement_invalid"] and len(res["replica_actor_incarnations"]) == 6
        ro = SeparateAsyncTrainerObserverAdapter(_make_tr_stub(_trainer_cfg(), actor_pool=rp_tr), _rfc_config())
        ro_m = LLMServerManagerObserverAdapter(
            SimpleNamespace(get_elasticity_metrics=lambda n: res)
        ).read_rollout_metrics()
        snap = _make_snapshot(devices=ro.read_topology(ro_m).devices, device_namespace="opaque_ray")
        plan = _save_plan_from_trainer(snap, _rfc_config())
        new_pg = ray.util.placement_group([{"CPU": 1}], strategy="PACK")
        pgs.append(new_pg)
        ray.get(new_pg.ready())
        reps[plan.donor_replica_ids[0]].resource_pool.pgs = [new_pg]
        res2 = asyncio.run(mgr.get_elasticity_metrics("standalone"))
        assert res2["placement_invalid"]
        ro_m2 = LLMServerManagerObserverAdapter(
            SimpleNamespace(get_elasticity_metrics=lambda n: res2)
        ).read_rollout_metrics()
        assert (
            validate_plan_freshness(plan, replace(snap, rollout=ro_m2), _rfc_config(), now=snap.observed_at).action
            == "cancel"
        )

    _with_local_ray(_run, num_cpus=12)


def test_pr9582_hsdp_and_r22_rank_group_pg_boundary_on_ray():
    def _run(pgs):
        p0, p1 = _make_pg_pool(pgs, 2, "h0"), _make_pg_pool(pgs, 2, "h1")
        ws = _spawn_pg_workers([(p0.pgs[0], 0), (p0.pgs[0], 1), (p1.pgs[0], 0), (p1.pgs[0], 1)])
        ap = SimpleNamespace(pgs=[p0.pgs[0], p1.pgs[0]], store=[2, 2])
        cfg = _trainer_cfg(tr_nn=1, tr_gpn=4, ro_nn=1, ro_gpn=2, fsdp=2)
        t_ad = SeparateAsyncTrainerObserverAdapter(
            _make_tr_stub(cfg, actor_pool=ap, actor_wg=SimpleNamespace(workers=ws)), _rfc_config()
        )
        pg_st, toks, _, _, cnts = t_ad._read_pg_binding(ap, None, 2, 4, 2, 2)
        assert pg_st == "ok" and t_ad._read_workers(SimpleNamespace(workers=ws), 4, 2, 2, toks, cnts)[0] == "ok_pg_only"
        assert (
            t_ad._read_workers(SimpleNamespace(workers=[ws[0], ws[2], ws[1], ws[3]]), 4, 2, 2, toks, cnts)[0]
            == "invalid"
        )

    _with_local_ray(_run, num_cpus=12)


def test_r22_int_map_donor_replacement_on_ray():
    def _run(pgs):
        rp_tr = _make_pg_pool(pgs, 2, "tr_im")
        ws = _spawn_pg_workers([(rp_tr.pgs[0], 0), (rp_tr.pgs[0], 1)])
        ro_rp = [_make_pg_pool(pgs, 1, f"ri{i}") for i in range(6)]
        mgr = _make_mgr([_make_cpu_rep(i, rp=ro_rp[i]) for i in range(6)], inflight_ids=[str(i) for i in range(12)])
        res = asyncio.run(mgr.get_elasticity_metrics("standalone"))
        assert not res["placement_invalid"]
        ro_m = LLMServerManagerObserverAdapter(
            SimpleNamespace(get_elasticity_metrics=lambda n: res)
        ).read_rollout_metrics()
        t_ad = SeparateAsyncTrainerObserverAdapter(
            _make_tr_stub(_trainer_cfg(), actor_pool=rp_tr, actor_wg=SimpleNamespace(workers=ws)), _rfc_config()
        )
        topo = t_ad.read_topology(ro_m)
        assert not topo.placement_invalid and topo.device_namespace == "opaque_ray"
        snap = replace(
            _make_snapshot(devices=topo.devices, device_namespace="opaque_ray"),
            rollout=replace(ro_m, max_concurrent_requests_per_replica=16, observed_at=1000.0),
        )
        plan = _save_plan_from_trainer(snap, _rfc_config())
        ray.kill(ws[0], no_restart=True)
        deadline = time.time() + 5.0
        while time.time() < deadline:
            topo2 = t_ad.read_topology(ro_m)
            if topo2.placement_invalid:
                break
            time.sleep(0.1)
        assert topo2.placement_invalid
        assert (
            validate_plan_freshness(plan, replace(snap, topology=topo2), _rfc_config(), now=snap.observed_at).action
            == "cancel"
        )

    _with_local_ray(_run, num_cpus=12)


def test_pr9546_workerless_server_driven_probe_on_ray(monkeypatch):
    from verl.single_controller.ray.base import RayResourcePool, SubRayResourcePool

    monkeypatch.setattr(replica_mod, "get_resource_name", lambda: "CPU")
    monkeypatch.setattr(replica_mod, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(
        replica_mod,
        "get_platform",
        lambda: SimpleNamespace(supports_colocated_worker_groups=lambda: False, ray_resource_options=lambda f: {}),
    )

    class _SrvDrivenRep(RolloutReplica):
        def supports_server_driven_weight_sync(self) -> bool:
            return True

        async def launch_servers(self):
            raise AssertionError("no GPU service")

    def _run(pgs):
        tr_rp = RayResourcePool(process_on_nodes=[2], use_gpu=False, max_colocate_count=1, name_prefix="tr_9546")
        pgs.extend(tr_rp.get_placement_groups(strategy="PACK"))
        ro_shared = RayResourcePool(process_on_nodes=[6], use_gpu=False, max_colocate_count=1, name_prefix="ro_9546")
        pgs.extend(ro_shared.get_placement_groups(strategy="PACK"))
        reps = []
        for i in range(6):
            pool_i = SubRayResourcePool(
                ro_shared.pgs,
                start_bundle_index=i,
                subgroup_world_size=1,
                process_on_nodes=[6],
                use_gpu=False,
            )
            rep = _SrvDrivenRep(
                i, RolloutConfig(name="vllm", tensor_model_parallel_size=1), OmegaConf.create({}), gpus_per_node=6
            )
            rep.max_concurrent_requests = 16
            rep._server_handle = rep._server_address = f"http://sd-{i}"
            asyncio.run(rep.prepare_standalone(resource_pool=pool_i))
            assert rep.workers == [] and len(rep.placements) == 1
            reps.append(rep)
        mgr = _make_mgr(reps, inflight_ids=[str(i) for i in range(12)])
        dl = _make_dl_stub(step=5, ready=16, poll_time=time.time())
        t = _make_tr_stub(_trainer_cfg(mode="shadow"), actor_pool=tr_rp, gs=5)
        dl_ad = SimpleNamespace(
            read_dataloader_metrics=lambda: replace(
                StreamingDataloaderObserverAdapter(dl, consumption_version_getter=lambda: 6).read_dataloader_metrics(),
                completed_groups_in_window=8,
                window_duration_seconds=85.2,
            )
        )
        obs = ElasticityObserver(
            dataloader_adapter=dl_ad,
            rollout_adapter=LLMServerManagerObserverAdapter(mgr),
            trainer_adapter=SeparateAsyncTrainerObserverAdapter(t, _rfc_config()),
        )
        snap = obs.observe()
        assert not snap.topology.placement_invalid and snap.topology.device_namespace == "opaque_ray"
        assert len(snap.topology.devices) == 8
        # Also confirm a plain single-replica RayResourcePool works with workerless prepare_standalone().
        plain_rp = RayResourcePool(process_on_nodes=[1], use_gpu=False, max_colocate_count=1, name_prefix="ro_plain")
        pgs.extend(plain_rp.get_placement_groups(strategy="PACK"))
        plain_rep = _SrvDrivenRep(
            0, RolloutConfig(name="vllm", tensor_model_parallel_size=1), OmegaConf.create({}), gpus_per_node=1
        )
        plain_rep.max_concurrent_requests = 16
        plain_rep._server_handle = plain_rep._server_address = "http://sd-plain"
        asyncio.run(plain_rep.prepare_standalone(resource_pool=plain_rp))
        assert plain_rep.workers == [] and len(plain_rep.placements) == 1
        assert not asyncio.run(_make_mgr([plain_rep]).get_elasticity_metrics("standalone"))["placement_invalid"]
        cfg_9546 = _rfc_config(default_drain_seconds=65.0)
        h = ElasticityHistory().record_snapshot(snap, bottleneck="train", decision_step=4)
        dec = decide(snap, h, cfg_9546, now=snap.observed_at)
        assert dec.plan is not None and dec.plan.direction == "expand_train" and dec.plan.defer_cycles == 1
        # Advance to deferred commit boundary and verify commit.
        t.global_steps = 6
        snap2 = obs.observe()
        val = validate_plan_freshness(dec.plan, snap2, cfg_9546, now=snap2.observed_at)
        assert val.action == "commit", val

    _with_local_ray(_run, num_cpus=12)


# --------------------------------------------------------------------------- #
# Group 5: Review 6526463835 regressions (R24)
# --------------------------------------------------------------------------- #


def test_r24_same_step_history_shortcut_requires_matching_allocation_and_membership():
    fmt = format_physical_placement_id
    mk = lambda i, o, r, tok, inc: DeviceAssignment(i, o, r, True, False, fmt(tok, inc))  # noqa: E731
    tr = lambda t0: (
        mk(0, "train", 0, ("accel", "n0", (0, 0)), t0),
        mk(1, "train", 0, ("accel", "n0", (0, 1)), ("t1", 0, 101, 100)),
    )  # noqa: E731
    ro = tuple(mk(2 + i, "rollout", i, ("accel", "n1", (0, i)), (f"r{i}", 0, 200 + i, 100)) for i in range(6))
    cfg = _rfc_config(sustained_pressure_steps=2)
    s_a = _make_snapshot(global_step=5, devices=tr(("t0", 0, 100, 100)) + ro, device_namespace="opaque_ray")
    h5 = ElasticityHistory().record_snapshot(
        replace(s_a, trainer=replace(s_a.trainer, global_step=4)), bottleneck="train", decision_step=4
    )
    h5 = h5.record_snapshot(s_a, bottleneck="train", decision_step=5)
    d = decide(s_a, h5, cfg, now=1000.0)
    assert (d.action, d.reason) == ("switch_next_publication", "approved_trial_budget")
    s_b = _make_snapshot(global_step=5, devices=tr(("t0", 1, 200, 200)) + ro, device_namespace="opaque_ray")
    for bad in (s_b, replace(s_a, allocation_generation=2)):
        b = decide(bad, h5, cfg, now=1000.0)
        assert (b.action, b.reason) == ("keep", "rejected_insufficient_pressure")
    # Same-step bottleneck flip ("train" -> "rollout") must not reuse train pressure streak.
    d24 = tuple(
        mk(
            i,
            "train" if i < 4 else "rollout",
            i // 2 if i < 4 else i - 4,
            ("accel", "n0" if i < 4 else "n1", (0, i)),
            (f"p{i}", 0, 100 + i, 100),
        )
        for i in range(8)
    )
    kw = dict(
        train_replicas=2,
        rollout_replicas=4,
        global_step=5,
        devices=d24,
        device_namespace="opaque_ray",
        update_duration_seconds=32.0,
        completed_groups_in_window=2,
        window_duration_seconds=120.0,
        sampleable_groups=0,
        sample_wait_seconds=20.0,
    )
    s_ro = _make_snapshot(**kw)
    s_ro4 = replace(s_ro, trainer=replace(s_ro.trainer, global_step=4))
    rec = (
        lambda b: ElasticityHistory()
        .record_snapshot(s_ro4, bottleneck=b, decision_step=4)
        .record_snapshot(s_ro, bottleneck=b, decision_step=5)
    )  # noqa: E731
    assert (
        d_tr := decide(s_ro, rec("train"), cfg, now=1000.0)
    ).action == "keep" and d_tr.reason == "rejected_insufficient_pressure"
    assert (
        d_ro := decide(s_ro, rec("rollout"), cfg, now=1000.0)
    ).action == "switch_next_publication" and d_ro.reason == "approved_trial_budget"


def test_r24_pool_wide_worker_incarnation_fence_across_replicas(monkeypatch):
    monkeypatch.setattr(ray.actor, "ActorHandle", _FakeHandle)
    pg0, pg1, ev = _FakePG("pg0"), _FakePG("pg1"), threading.Event()
    w0, w1 = _FakeHandle("a0", ("n0", ("0",), "pg0", 0)), _FakeHandle("a1", ("n0", ("1",), "pg1", 0))
    st, flip, cnt = {"cur": _actor_info(10)}, {"on": False}, {"n": 0}
    _a0 = lambda: (cnt.update(n=cnt["n"] + 1), ev.set() if cnt["n"] == 2 else None, st["cur"])[2]  # noqa: E731

    async def _w1():
        if flip["on"]:
            await asyncio.to_thread(ev.wait, 1.0)
            st["cur"] = _actor_info(20, restarts=1, start=200)
        return w1._row

    w0.__ray_call__.remote = lambda fn: asyncio.sleep(0, result=w0._row)
    w1.__ray_call__.remote = lambda fn: _w1()
    tbl = lambda p: _pg_tbl(p, {0: "n0"}, [{"GPU": 1.0, "CPU": 1.0}])  # noqa: E731
    _patch_ray_internals(monkeypatch, {"pg0": tbl("pg0"), "pg1": tbl("pg1")}, {"a0": _a0, "a1": _actor_info(11)})
    r0 = _make_cpu_rep(0, rp=SimpleNamespace(pgs=[pg0], store=[1]), workers=[w0])
    r1 = _make_cpu_rep(1, rp=SimpleNamespace(pgs=[pg1], store=[1]), workers=[w1])
    mgr = _make_mgr([r0, r1])
    ok = asyncio.run(mgr.get_elasticity_metrics("standalone"))
    assert not ok["placement_invalid"] and len(ok["replica_actor_incarnations"]) == 2
    flip["on"], cnt["n"] = True, 0
    ev.clear()
    assert asyncio.run(mgr.get_elasticity_metrics("standalone"))["placement_invalid"] and cnt["n"] == 3


def test_r24_step_end_contains_ray_actor_error_in_observer_and_trainer(caplog):
    from ray.exceptions import RayActorError

    boom = lambda ref, timeout=None: (_ for _ in ()).throw(RayActorError(error_msg="dead"))  # noqa: E731
    dl = SimpleNamespace(get_elasticity_metrics=SimpleNamespace(remote=lambda *a, **kw: "dl"))
    no_fb = SimpleNamespace(remote=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no fallback")))
    mgr = SimpleNamespace(
        get_elasticity_metrics=SimpleNamespace(remote=lambda *a, **kw: "ro"), get_pool_weight_transfer_targets=no_fb
    )
    assert StreamingDataloaderObserverAdapter(dl, ray_get=boom).read_dataloader_metrics() == DataloaderMetrics()
    ad_ro = LLMServerManagerObserverAdapter(mgr, disaggregation_enabled=False, ray_get=boom)
    assert ad_ro.read_rollout_metrics() == RolloutPoolMetrics()
    t = _make_tr_stub(_trainer_cfg(mode="shadow"))
    t._elasticity_enabled, t.curr_step_profile, t._step_sample_wait_seconds = True, False, 0.0
    t._elasticity_warned_no_controller, t._elasticity_clock = False, (lambda: 1000.0)
    t.hybrid_rollout_config = HybridRolloutSwitchConfig(enable_switch=False)
    t.standalone_checkpoint_manager = SimpleNamespace(update_weights=lambda s: {"sync/ok": 1.0})
    t.elasticity_config, t._elasticity_shadow_logger = _rfc_config(), ShadowDecisionLogger(enabled=False)
    t._elasticity_history = ElasticityHistory().record_snapshot(
        _make_snapshot(global_step=4), bottleneck="train", decision_step=4
    )
    t._get_elasticity_observer = lambda: SimpleNamespace(observe=lambda: boom(None))
    with caplog.at_level(logging.WARNING):
        t.on_step_end()
    assert t._elasticity_history.sustained_pressure_steps == 0 and t._pending_sync_metrics["sync/ok"] == 1.0
    t._get_elasticity_observer = lambda: SimpleNamespace(observe=lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        t.on_step_end()


def test_r24_event_loop_nonblocking_pg_timeout_and_inflight_rpc_cancel(monkeypatch):
    from ray.exceptions import GetTimeoutError

    en, gt = threading.Event(), threading.Event()
    pg_fn = lambda pg: (en.set(), gt.wait(0.5), _pg_tbl("pg0", {0: "n0"}, [{"CPU": 1.0}]))[2]  # noqa: E731
    monkeypatch.setattr(importlib.import_module("ray.util.placement_group"), "placement_group_table", pg_fn)
    mgr = _make_mgr([_make_cpu_rep(0, rp=SimpleNamespace(pgs=[_FakePG("pg0")], store=[1]))])

    async def _run():
        tk = asyncio.create_task(mgr.get_elasticity_metrics("standalone", timeout_seconds=0.08))
        while not en.is_set():
            await asyncio.sleep(0.005)
        assert (await mgr.acquire_server("r1"))[0] == "http://rep-0" and not gt.is_set()
        assert (await tk)["placement_invalid"] is True

    try:
        asyncio.run(_run())
    finally:
        gt.set()
    seen: list[dict] = []
    f_new = lambda name, timeout_seconds=None: seen.append({"t": timeout_seconds}) or {}  # noqa: E731
    f_old = lambda name: seen.append({"old": 1}) or {}  # noqa: E731
    for fn in (f_new, f_old):
        LLMServerManagerObserverAdapter(
            SimpleNamespace(get_elasticity_metrics=fn), timeout_seconds=0.25
        ).read_rollout_metrics()
    assert seen == [{"t": 0.25}, {"old": 1}]
    subs, canc, pend = [], [], {"f": True}
    dl = SimpleNamespace(
        get_elasticity_metrics=SimpleNamespace(remote=lambda *a, **kw: (subs.append(f"r{len(subs) + 1}"), subs[-1])[1])
    )
    rg = (
        lambda ref, timeout=None: (_ for _ in ()).throw(GetTimeoutError("t"))
        if ref == "r1"
        else {"sampleable_groups": 16, "observed_at": 1000.0}
    )  # noqa: E731
    rw = lambda rs, timeout=0: ([], list(rs)) if pend["f"] else (list(rs), [])  # noqa: E731
    ad = StreamingDataloaderObserverAdapter(
        dl, ray_get=rg, ray_wait=rw, ray_cancel=lambda r, force=False: canc.append((r, force)), timeout_seconds=0.05
    )
    assert ad.read_dataloader_metrics() == DataloaderMetrics() and subs == ["r1"] and canc == [("r1", False)]
    assert ad.read_dataloader_metrics() == DataloaderMetrics() and subs == ["r1"]
    pend["f"] = False
    assert ad.read_dataloader_metrics().sampleable_groups == 16 and subs == ["r1", "r2"]


def _check_stall_guard(monkeypatch, pg_tbl, is_invalid, recover):
    en, gate, done, calls = threading.Event(), threading.Event(), threading.Event(), {"n": 0}

    def _tbl(pg):
        calls["n"] += 1
        if calls["n"] == 1:
            en.set()
            try:
                gate.wait(timeout=1.0)
            finally:
                done.set()
        return pg_tbl

    monkeypatch.setattr(importlib.import_module("ray.util.placement_group"), "placement_group_table", _tbl)
    try:
        t0 = time.monotonic()
        assert is_invalid() and (time.monotonic() - t0) < 0.3 and en.is_set() and calls["n"] == 1
        assert is_invalid() and calls["n"] == 1
    finally:
        gate.set()
    assert done.wait(timeout=1.0)
    end = time.monotonic() + 1.0
    while time.monotonic() < end and (inv := recover()):
        time.sleep(0.01)
    assert not inv and calls["n"] == 2


def test_r25_llm_server_timed_out_blocking_read_guard_and_recovery(monkeypatch):
    mgr = _make_mgr([_make_cpu_rep(0, rp=SimpleNamespace(pgs=[_FakePG("pg0")], store=[1]))])
    _check_stall_guard(
        monkeypatch,
        _pg_tbl("pg0", {0: "n0"}, [{"CPU": 1.0}]),
        lambda: asyncio.run(mgr.get_elasticity_metrics("standalone", timeout_seconds=0.02))["placement_invalid"],
        lambda: asyncio.run(mgr.get_elasticity_metrics("standalone", timeout_seconds=0.5))["placement_invalid"],
    )


def test_r25_trainer_observer_shared_deadline_and_stall_guard(monkeypatch):
    t_ad = SeparateAsyncTrainerObserverAdapter(
        _make_tr_stub(_trainer_cfg(mode="shadow"), actor_pool=SimpleNamespace(pgs=[_FakePG("pt0")], store=[2])),
        _rfc_config(),
        timeout_seconds=0.02,
    )
    ro = RolloutPoolMetrics(
        total_replicas=6, active_replicas=6, replica_ids=tuple(range(6)), replica_world_sizes=(1,) * 6
    )
    _check_stall_guard(
        monkeypatch,
        _pg_tbl("pt0", {0: "n0", 1: "n0"}, [{"CPU": 1.0}] * 2),
        lambda: t_ad.read_topology(ro).placement_invalid,
        lambda: (setattr(t_ad, "_timeout", 0.5), t_ad.read_topology(ro).placement_invalid)[1],
    )


def test_r26_llm_server_cancelled_blocking_read_guard_and_recovery(monkeypatch):
    en, gate, done, calls = threading.Event(), threading.Event(), threading.Event(), {"n": 0}
    pg_tbl = _pg_tbl("pg0", {0: "n0"}, [{"CPU": 1.0}])

    def _tbl(pg):
        calls["n"] += 1
        if calls["n"] == 1:
            en.set()
            try:
                gate.wait(timeout=1.0)
            finally:
                done.set()
        return pg_tbl

    monkeypatch.setattr(importlib.import_module("ray.util.placement_group"), "placement_group_table", _tbl)
    mgr = _make_mgr([_make_cpu_rep(0, rp=SimpleNamespace(pgs=[_FakePG("pg0")], store=[1]))])

    async def _run():
        try:
            tk = asyncio.create_task(mgr.get_elasticity_metrics("standalone", timeout_seconds=5.0))
            end = time.monotonic() + 1.0
            while not en.is_set() and time.monotonic() < end:
                await asyncio.sleep(0.005)
            assert en.is_set() and calls["n"] == 1
            tk.cancel()
            with pytest.raises(asyncio.CancelledError):
                await tk
            res = await mgr.get_elasticity_metrics("standalone", timeout_seconds=0.5)
            assert res["placement_invalid"] is True and calls["n"] == 1
        finally:
            gate.set()
        assert done.wait(timeout=1.0)
        end = time.monotonic() + 1.0
        inv = True
        while time.monotonic() < end and inv:
            inv = (await mgr.get_elasticity_metrics("standalone", timeout_seconds=0.5))["placement_invalid"]
            if inv:
                await asyncio.sleep(0.01)
        assert not inv and calls["n"] == 2

    asyncio.run(_run())


def test_r27_llm_server_cancelled_worker_placement_rpcs_cancel_refs(monkeypatch):
    class _FakePendingRef:
        def __init__(self, tag: str, started: asyncio.Event | None = None, err: Exception | None = None):
            self.tag, self._started, self._err, self._fut, self._cancelled = tag, started, err, None, False

        def __await__(self):
            async def _coro():
                if self._started is not None:
                    self._started.set()
                if self._err is not None:
                    raise self._err
                if self._cancelled:
                    raise asyncio.CancelledError
                self._fut = asyncio.get_running_loop().create_future()
                return await self._fut

            return _coro().__await__()

    cancelled: list[tuple[str, bool]] = []

    def _fake_cancel(ref, *, force: bool = False):
        cancelled.append((ref.tag, force))
        ref._cancelled = True
        if ref._fut is not None and not ref._fut.done():
            ref._fut.cancel()

    monkeypatch.setattr(ray.actor, "ActorHandle", _FakeHandle)
    monkeypatch.setattr(ray, "ObjectRef", _FakePendingRef)
    monkeypatch.setattr(ray, "cancel", _fake_cancel)
    pg_tbl = _pg_tbl("pg0", {0: "n0", 1: "n0"}, [{"GPU": 1.0, "CPU": 1.0}] * 2)
    _patch_ray_internals(monkeypatch, {"pg0": pg_tbl}, {"a0": _actor_info(10), "a1": _actor_info(11)})
    w0, w1 = _FakeHandle("a0", ("n0", ("0",), "pg0", 0)), _FakeHandle("a1", ("n0", ("1",), "pg0", 1))
    mgr = _make_mgr([_make_cpu_rep(0, ws=2, rp=SimpleNamespace(pgs=[_FakePG("pg0")], store=[2]), workers=[w0, w1])])

    async def _run():
        e0, e1 = asyncio.Event(), asyncio.Event()
        w0.__ray_call__.remote = lambda fn: _FakePendingRef("ref0", started=e0)
        w1.__ray_call__.remote = lambda fn: _FakePendingRef("ref1", started=e1)
        tk = asyncio.create_task(mgr.get_elasticity_metrics("standalone", timeout_seconds=5.0))
        await asyncio.wait_for(asyncio.gather(e0.wait(), e1.wait()), timeout=1.0)
        tk.cancel()
        with pytest.raises(asyncio.CancelledError):
            await tk
        assert cancelled == [("ref0", False), ("ref1", False)]

        cancelled.clear()
        w0.__ray_call__.remote = lambda fn: _FakePendingRef("ref2")
        w1.__ray_call__.remote = lambda fn: _FakePendingRef("ref3", err=RuntimeError("rpc boom"))
        res = await mgr.get_elasticity_metrics("standalone", timeout_seconds=5.0)
        assert res["placement_invalid"] is True and cancelled == [("ref2", False), ("ref3", False)]

    asyncio.run(_run())
