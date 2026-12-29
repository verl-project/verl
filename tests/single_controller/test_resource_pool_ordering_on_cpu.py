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
"""Placement-group ordering must be stable across fresh and pre-reserved pools.

These tests run without a Ray cluster or accelerators: Ray placement-group
creation and state lookups are stubbed out.
"""

from types import SimpleNamespace

import pytest

from verl.single_controller.ray import base
from verl.single_controller.ray.base import RayResourcePool, RayWorkerGroup, merge_resource_pool, split_resource_pool


class _FakePlacementGroup:
    def __init__(self, pg_id: str, node_id: str) -> None:
        self.id = pg_id
        self.node_id = node_id
        self.bundle_count = 1

    def ready(self):
        return f"{self.id}:ready"


def _install_fake_runtime(monkeypatch, placement_groups, node_ips):
    node_id_by_pg_id = {pg.id: pg.node_id for pg in placement_groups}
    nodes = [{"NodeID": node_id, "NodeManagerAddress": ip} for node_id, ip in node_ips.items()]
    fake_ray = SimpleNamespace(
        nodes=lambda: nodes,
        get=lambda refs: refs,
        _private=SimpleNamespace(
            state=SimpleNamespace(
                state=SimpleNamespace(
                    placement_group_table=lambda pg_id: {
                        "bundles_to_node_id": [node_id_by_pg_id[pg_id]],
                    }
                )
            )
        ),
    )
    monkeypatch.setattr(base, "ray", fake_ray)
    monkeypatch.setattr(
        base,
        "get_platform",
        lambda: SimpleNamespace(supports_colocated_worker_groups=lambda: True),
    )
    monkeypatch.setattr(base, "get_device_name", lambda: "cpu")


def _make_pool(monkeypatch, placement_groups, process_on_nodes=None, name_prefix="test"):
    pool = RayResourcePool(
        process_on_nodes=process_on_nodes or [1] * len(placement_groups),
        use_gpu=False,
        name_prefix=name_prefix,
        max_colocate_count=1,
    )
    monkeypatch.setattr(pool, "request_placement_groups", lambda **kwargs: list(placement_groups))
    return pool


def test_get_placement_groups_returns_sorted_order_on_first_and_later_calls(monkeypatch):
    pg_high_ip = _FakePlacementGroup("pg-high", "node-high")
    pg_low_ip = _FakePlacementGroup("pg-low", "node-low")
    node_ips = {"node-high": "10.0.0.2", "node-low": "10.0.0.1"}
    _install_fake_runtime(monkeypatch, [pg_high_ip, pg_low_ip], node_ips)

    pool = _make_pool(monkeypatch, [pg_high_ip, pg_low_ip], process_on_nodes=[1, 1])
    request_count = 0

    def request_placement_groups(**kwargs):
        nonlocal request_count
        request_count += 1
        return [pg_high_ip, pg_low_ip]

    monkeypatch.setattr(pool, "request_placement_groups", request_placement_groups)

    expected = [pg_low_ip, pg_high_ip]
    first = pool.get_placement_groups()
    second = pool.get_placement_groups()

    assert first == expected
    assert second == expected
    assert pool.pgs == expected
    assert request_count == 1


@pytest.mark.parametrize("pre_reserve", [False, True])
def test_split_resource_pool_uses_node_sorted_order(monkeypatch, pre_reserve):
    pg_high_ip = _FakePlacementGroup("pg-high", "node-high")
    pg_low_ip = _FakePlacementGroup("pg-low", "node-low")
    node_ips = {"node-high": "10.0.0.2", "node-low": "10.0.0.1"}
    placement_groups = [pg_high_ip, pg_low_ip]
    _install_fake_runtime(monkeypatch, placement_groups, node_ips)

    pool = _make_pool(monkeypatch, placement_groups, process_on_nodes=[1, 1])
    if pre_reserve:
        pool.get_placement_groups()

    subpools = split_resource_pool(pool, split_size=1)

    expected = [pg_low_ip, pg_high_ip]
    assert [subpool.pgs for subpool in subpools] == [expected, expected]
    assert [subpool.start_bundle_index for subpool in subpools] == [0, 1]
    assert [subpool.pgs[subpool.start_bundle_index] for subpool in subpools] == expected


@pytest.mark.parametrize("pre_reserve", [False, True])
def test_merge_resource_pool_is_node_sorted_regardless_of_pre_reservation(monkeypatch, pre_reserve):
    rp1_pg_3 = _FakePlacementGroup("rp1-pg-3", "node-3")
    rp1_pg_1 = _FakePlacementGroup("rp1-pg-1", "node-1")
    rp2_pg_4 = _FakePlacementGroup("rp2-pg-4", "node-4")
    rp2_pg_2 = _FakePlacementGroup("rp2-pg-2", "node-2")
    placement_groups = [rp1_pg_3, rp1_pg_1, rp2_pg_4, rp2_pg_2]
    node_ips = {
        "node-1": "10.0.0.1",
        "node-2": "10.0.0.2",
        "node-3": "10.0.0.3",
        "node-4": "10.0.0.4",
    }
    _install_fake_runtime(monkeypatch, placement_groups, node_ips)

    rp1 = _make_pool(monkeypatch, [rp1_pg_3, rp1_pg_1], process_on_nodes=[1, 1], name_prefix="rp1")
    rp2 = _make_pool(monkeypatch, [rp2_pg_4, rp2_pg_2], process_on_nodes=[1, 1], name_prefix="rp2")
    if pre_reserve:
        rp1.get_placement_groups()
        rp2.get_placement_groups()

    merged = merge_resource_pool(rp1, rp2)

    assert merged.pgs == [rp1_pg_1, rp2_pg_2, rp1_pg_3, rp2_pg_4]


@pytest.mark.parametrize("pre_reserve", [False, True])
def test_worker_group_ranks_follow_node_sorted_pgs(monkeypatch, pre_reserve):
    pg_high_ip = _FakePlacementGroup("pg-high", "node-high")
    pg_low_ip = _FakePlacementGroup("pg-low", "node-low")
    node_ips = {"node-high": "10.0.0.2", "node-low": "10.0.0.1"}
    placement_groups = [pg_high_ip, pg_low_ip]
    _install_fake_runtime(monkeypatch, placement_groups, node_ips)

    pool = _make_pool(monkeypatch, placement_groups, process_on_nodes=[1, 1])
    if pre_reserve:
        pool.get_placement_groups()

    group = object.__new__(RayWorkerGroup)
    group.name_prefix = "test"
    group.device_name = "cpu"
    group._ray_master_port_range = None
    group._get_master_addr_port = lambda *args, **kwargs: None
    created_workers = []

    def create_worker(**kwargs):
        created_workers.append((kwargs["rank"], kwargs["pg"]))

    group._create_worker = create_worker

    group._init_with_resource_pool(
        resource_pool=pool,
        ray_cls_with_init=None,
        bin_pack=True,
        detached=False,
    )

    assert created_workers == [(0, pg_low_ip), (1, pg_high_ip)]
