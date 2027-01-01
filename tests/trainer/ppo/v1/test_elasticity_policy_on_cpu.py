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

from dataclasses import replace

import pytest
from hydra import compose, initialize_config_module
from hydra.utils import instantiate

from verl.trainer.config import ElasticityConfig
from verl.trainer.ppo.v1 import elasticity as el


def _snapshot(train=1, width=1):
    ranks = tuple(range((8 - 2 * train) // width))
    devices = tuple(el.DeviceAssignment(i, "train", i // 2) for i in range(2 * train))
    devices += tuple(el.DeviceAssignment(i, "rollout", (i - 2 * train) // width) for i in range(2 * train, 8))
    topo = el.AllocationTopology(8, 2, width, train, len(ranks), 2, 8, 4, 8, devices=devices)
    dl = el.DataloaderMetrics(
        16, 20, 32, max_outstanding_groups=32, completed_groups_in_window=8, window_duration_seconds=85.2
    )
    ro = el.RolloutPoolMetrics(
        len(ranks),
        len(ranks),
        12,
        ranks,
        tuple((r, 12 // len(ranks)) for r in ranks),
        max_concurrent_requests_per_replica=16,
    )
    tr = el.TrainerMetrics(0, 62.6, 5, 10, 30, 5)
    return el.ElasticitySnapshot(1000, 1, 5, topo, dl, ro, tr)


def _change(snap, **sources):
    return replace(snap, **{name: replace(getattr(snap, name), **values) for name, values in sources.items()})


def test_elasticity_hydra_default_is_off_and_matches_dataclass():
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        raw = compose(config_name="ppo_trainer").trainer.v1.separate_async.elasticity
    assert raw.mode == "off" and len(raw) == 11
    assert instantiate(raw, _convert_="partial") == ElasticityConfig()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "resize"},
        {"min_train_replicas": True},
        {"max_rollout_replicas": False},
        {"min_rollout_replicas": 2, "max_rollout_replicas": 1},
        {"min_rollout_replicas": 0},
        {"eligible_devices": [1, 1]},
        {"protected_devices": [-1]},
        {"protected_devices": [0, 0]},
        {"eligible_devices": [True]},
        {"max_observation_age_seconds": float("inf")},
        {"max_observation_age_seconds": float("nan")},
        {"max_observation_age_seconds": False},
    ],
)
def test_elasticity_config_rejects_invalid_bounds_and_types(kwargs):
    with pytest.raises(ValueError):
        ElasticityConfig(**kwargs)


def test_elasticity_history_resets_window_on_alloc_or_membership_change():
    snap = _snapshot()
    h = el.ElasticityHistory().record_snapshot(snap, bottleneck="train", measured_supply_time_per_update=11)
    nxt = _change(snap, trainer={"global_step": 6})
    assert h.record_snapshot(nxt, bottleneck="train").sustained_pressure_steps == 2
    for changed in [replace(nxt, allocation_generation=2), _change(nxt, topology={"devices": ()})]:
        fresh = h.record_snapshot(changed, bottleneck="train")
        assert fresh.sustained_pressure_steps == 1 and not fresh.recent_supply_times_per_update
    assert h.reset_pressure().last_supply_cursor is None
    assert h.observation_count(1, 6) == 1


def test_derive_ray_device_namespace_int_vs_opaque_multinode():
    a, b = (el.PlacementToken("accel", "a", accel_id=str(i)) for i in range(2))
    assert el.derive_ray_device_namespace_and_ids((b, a), 2) == ("int_device_id", {a: 0, b: 1})
    c = replace(a, node_id="b")
    assert el.derive_ray_device_namespace_and_ids((c, a), 2) == ("opaque_ray", {a: 0, c: 1})
    with pytest.raises(ValueError):
        el.derive_ray_device_namespace_and_ids((a, a), 2)


def test_validate_device_map_gates_opaque_ray_node_local_ids():
    snap = _snapshot()
    devices = tuple(
        replace(d, placement=el.PlacementToken("accel", str(i // 2), accel_id=str(i % 2)))
        for i, d in enumerate(snap.topology.devices)
    )
    local = tuple((r, (r % 2,)) for r in range(6))
    snap = _change(snap, rollout={"replica_devices": local})
    assert not el.validate_device_map(snap)
    assert el.validate_device_map(_change(snap, topology={"devices": devices, "device_namespace": "opaque_ray"}))


@pytest.mark.parametrize(
    ("changes", "allowed"),
    [
        ({}, True),
        ({"ulysses_sp_size": 3}, False),
        ({"force_group_size": 3}, False),
        ({"force_group_size": 2, "shuffle": True}, False),
        ({"vpp_divisor": 9}, False),
        ({"use_dynamic_bsz": False, "micro_batch_size_per_gpu": 3}, False),
        ({"use_dynamic_bsz": False, "micro_batch_size_per_gpu": 2, "vpp_divisor": 4}, True),
        ({"mini_batch_mode": "fixed_prompt", "vpp_divisor": 9}, True),
    ],
)
def test_check_target_batch_constraints_matches_balanced_batches(changes, allowed):
    assert el.check_target_batch_constraints(replace(_snapshot().topology, **changes), 2) is allowed


def test_check_step_switch_overlap_rejects_train_and_allows_disjoint():
    snap = _change(_snapshot(), topology={"hybrid_switch_enabled": True})
    cfg = ElasticityConfig(mode="shadow", eligible_devices=[0, 2])
    assert el.check_step_switch_overlap(snap, cfg)
    assert not el.check_step_switch_overlap(snap, replace(cfg, protected_devices=[0]))
    job = {
        "trainer": {"nnodes": 1, "n_gpus_per_node": 2},
        "actor_rollout_ref": {"actor": {}, "rollout": {"nnodes": 1, "n_gpus_per_node": 6}},
    }
    with pytest.raises(ValueError, match="overlaps"):
        el.validate_elasticity_config(job, cfg, {"enable_switch": True}, device_assignments=snap.topology.devices)
    with pytest.raises(ValueError, match="outside"):
        el.validate_elasticity_config(job, replace(cfg, eligible_devices=[8]), {})


def _worker_snapshot(restart=0):
    s = _snapshot()
    slots = tuple(el.PlacementToken("accel", "node", accel_id=str(i)) for i in range(8))
    actors = tuple(el.ActorIncarnation(str(i), restart if i == 2 else 0, i + 18, 1) for i in range(8))
    devices = tuple(replace(d, placement=slots[i], incarnation=actors[i]) for i, d in enumerate(s.topology.devices))
    return _change(
        s,
        topology=dict(devices=devices, device_namespace="int_device_id"),
        rollout=dict(
            replica_placements=tuple((i, (slots[i + 2],)) for i in range(6)),
            replica_actor_incarnations=tuple((i, (actors[i + 2],)) for i in range(6)),
        ),
    )


def test_device_map_cross_checks_rollout_worker_evidence():
    s = _worker_snapshot()
    assert el.validate_device_map(s)
    assert el.validate_device_map(_change(s, rollout={"replica_actor_incarnations": ()}))
    assert not el.validate_device_map(replace(s, rollout=_worker_snapshot(1).rollout))
    slots = s.rollout.replica_placements
    assert not el.validate_device_map(_change(s, rollout={"replica_placements": ((0, slots[1][1]), *slots[1:])}))
    actors = s.rollout.replica_actor_incarnations
    assert not el.validate_device_map(_change(s, rollout={"replica_actor_incarnations": actors[1:]}))


_ACTIVITY = [
    (None, None, (), False),
    (1, 6, (), False),
    (True, 6, (True,) + (False,) * 5, False),
    (1, 6, (True,) * 6, False),
    (6, 6, (1,) * 6, False),
    (6, 6, (), True),
    (6, 6, (True,) * 6, True),
    (5, 6, (False,) + (True,) * 5, True),
]


@pytest.mark.parametrize(("active", "total", "flags", "allowed"), _ACTIVITY)
def test_capacity_uses_verified_activity(active, total, flags, allowed):
    ro = dict(active_replicas=active, total_replicas=total, replica_active=tuple(enumerate(flags)))
    cfg = ElasticityConfig(mode="shadow", min_rollout_replicas=4)
    assert el.check_surviving_rollout_capacity(_change(_snapshot(), rollout=ro), cfg, (0, 1)) is allowed


def test_check_surviving_rollout_capacity_counts_only_active_healthy():
    snap = _snapshot()
    cfg = ElasticityConfig(mode="shadow", min_rollout_replicas=4)
    assert el.check_surviving_rollout_capacity(snap, cfg, (0, 1))
    for key in ("replica_active", "replica_health"):
        changed = _change(snap, rollout={key: ((2, False),)})
        assert not el.check_surviving_rollout_capacity(changed, cfg, (0, 1))
    loaded = _change(snap, rollout={"total_inflight_requests": 55})
    assert not el.check_surviving_rollout_capacity(loaded, cfg, (0, 1))


def test_select_donor_devices_picks_whole_replica_least_inflight():
    snap = _change(_snapshot(width=2), rollout={"inflight_by_replica": ((0, 8), (1, 2), (2, 2))})
    cfg = ElasticityConfig(mode="shadow")
    assert el.select_donor_devices(snap, cfg, "expand_train") == ((4, 5), (1,))
    assert el.select_donor_devices(snap, replace(cfg, protected_devices=[4]), "expand_train") == ((6, 7), (2,))
    assert el.select_donor_devices(_snapshot(train=2), cfg, "shrink_train") == ((2, 3), (1,))
