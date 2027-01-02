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

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from verl.single_controller.ray.base import (
    PG_SORT_KEY_FN_ENV,
    PG_SORT_NODE_LABELS_ENV,
    RayResourcePool,
    sort_placement_group_by_node_ip,
)
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

NOT_A_CALLABLE = 123


def custom_reverse_rack_key(node: dict) -> tuple[str, int]:
    """Sample external sort key callable referenced via VERL_RAY_PG_SORT_KEY_FN."""
    rack = (node.get("Labels") or {}).get("custom/rack", "")
    # Sort rack descending, then by node name length.
    return (rack[::-1], len(node.get("NodeName", "")))


def _make_mock_cluster():
    nodes = [
        {
            "NodeID": "n1",
            "NodeManagerAddress": "10.0.0.4",
            "NodeName": "node-b",
            "Labels": {"topology/zone": "z2", "topology/rack": "r1", "custom/rack": "ab"},
        },
        {
            "NodeID": "n2",
            "NodeManagerAddress": "10.0.0.1",
            "NodeName": "node-long-a",
            "Labels": {"topology/zone": "z1", "topology/rack": "r2", "custom/rack": "cd"},
        },
        {
            "NodeID": "n3",
            "NodeManagerAddress": "10.0.0.3",
            "NodeName": "node-c",
            "Labels": {"topology/zone": "z1", "topology/rack": "r1", "custom/rack": "cd"},
        },
        {
            "NodeID": "n4",
            "NodeManagerAddress": "10.0.0.2",
            "NodeName": "node-d",
            "Labels": {"topology/zone": "z2", "topology/rack": "r1", "custom/rack": "ab"},
        },
    ]
    pgs = [SimpleNamespace(id=f"pg_{i}") for i in range(1, 5)]
    pg_table = {f"pg_{i}": {"bundles_to_node_id": {0: f"n{i}"}} for i in range(1, 5)}
    return nodes, pgs, pg_table


def _run_sort(nodes, pgs, pg_table):
    with (
        patch("verl.single_controller.ray.base.ray.nodes", return_value=nodes),
        patch(
            "verl.single_controller.ray.base.ray._private.state.state.placement_group_table",
            side_effect=lambda pg_id: pg_table[pg_id],
        ),
    ):
        return [pg.id for pg in sort_placement_group_by_node_ip(pgs)]


def test_sort_pg_default_by_node_ip(monkeypatch):
    monkeypatch.delenv(PG_SORT_NODE_LABELS_ENV, raising=False)
    monkeypatch.delenv(PG_SORT_KEY_FN_ENV, raising=False)
    nodes, pgs, pg_table = _make_mock_cluster()
    # By IP: n2(10.0.0.1), n4(10.0.0.2), n3(10.0.0.3), n1(10.0.0.4)
    assert _run_sort(nodes, pgs, pg_table) == ["pg_2", "pg_4", "pg_3", "pg_1"]


def test_sort_pg_by_node_labels(monkeypatch):
    monkeypatch.setenv(PG_SORT_NODE_LABELS_ENV, " topology/zone , topology/rack ")
    monkeypatch.delenv(PG_SORT_KEY_FN_ENV, raising=False)
    nodes, pgs, pg_table = _make_mock_cluster()
    # (z1, r1, 10.0.0.3)=n3, (z1, r2, 10.0.0.1)=n2, (z2, r1, 10.0.0.2)=n4, (z2, r1, 10.0.0.4)=n1
    assert _run_sort(nodes, pgs, pg_table) == ["pg_3", "pg_2", "pg_4", "pg_1"]


def test_sort_pg_by_missing_label_falls_back_deterministically(monkeypatch):
    monkeypatch.setenv(PG_SORT_NODE_LABELS_ENV, "nonexistent/label")
    monkeypatch.delenv(PG_SORT_KEY_FN_ENV, raising=False)
    nodes, pgs, pg_table = _make_mock_cluster()
    nodes[0].pop("Labels")
    # Missing label -> "" for all nodes, ties broken by NodeManagerAddress.
    assert _run_sort(nodes, pgs, pg_table) == ["pg_2", "pg_4", "pg_3", "pg_1"]


def test_sort_pg_by_custom_key_fn_overrides_labels(monkeypatch):
    monkeypatch.setenv(PG_SORT_NODE_LABELS_ENV, "topology/zone")
    monkeypatch.setenv(PG_SORT_KEY_FN_ENV, f"{__name__}:custom_reverse_rack_key")
    nodes, pgs, pg_table = _make_mock_cluster()
    # custom_reverse_rack_key:
    # n4: ("ba", 6, 10.0.0.2), n1: ("ba", 6, 10.0.0.4), n3: ("dc", 6, 10.0.0.3), n2: ("dc", 11, 10.0.0.1)
    assert _run_sort(nodes, pgs, pg_table) == ["pg_4", "pg_1", "pg_3", "pg_2"]


@pytest.mark.parametrize("bad_spec", ["no_colon", ":missing_mod", "missing_attr:", f"{__name__}:NOT_A_CALLABLE"])
def test_sort_pg_invalid_key_fn_spec_raises(monkeypatch, bad_spec):
    monkeypatch.setenv(PG_SORT_KEY_FN_ENV, bad_spec)
    nodes, pgs, pg_table = _make_mock_cluster()
    with pytest.raises(ValueError, match=PG_SORT_KEY_FN_ENV):
        _run_sort(nodes, pgs, pg_table)


def test_ppo_ray_runtime_env_forwards_pg_sort_envs(monkeypatch):
    monkeypatch.delenv(PG_SORT_NODE_LABELS_ENV, raising=False)
    monkeypatch.delenv(PG_SORT_KEY_FN_ENV, raising=False)
    env_vars = get_ppo_ray_runtime_env()["env_vars"]
    assert PG_SORT_NODE_LABELS_ENV not in env_vars
    assert PG_SORT_KEY_FN_ENV not in env_vars

    monkeypatch.setenv(PG_SORT_NODE_LABELS_ENV, "topology/zone,topology/rack")
    monkeypatch.setenv(PG_SORT_KEY_FN_ENV, f"{__name__}:custom_reverse_rack_key")
    env_vars = get_ppo_ray_runtime_env()["env_vars"]
    assert env_vars[PG_SORT_NODE_LABELS_ENV] == "topology/zone,topology/rack"
    assert env_vars[PG_SORT_KEY_FN_ENV] == f"{__name__}:custom_reverse_rack_key"


def test_get_placement_groups_returns_sorted_pgs_on_first_call(monkeypatch):
    monkeypatch.setenv(PG_SORT_NODE_LABELS_ENV, "topology/zone,topology/rack")
    monkeypatch.delenv(PG_SORT_KEY_FN_ENV, raising=False)
    nodes, raw_pgs, pg_table = _make_mock_cluster()
    for pg in raw_pgs:
        pg.ready = lambda: None

    pool = RayResourcePool(process_on_nodes=[1] * 4, use_gpu=False)
    with (
        patch.object(pool, "request_placement_groups", return_value=raw_pgs),
        patch("verl.single_controller.ray.base.ray.get", return_value=None),
        patch("verl.single_controller.ray.base.ray.nodes", return_value=nodes),
        patch(
            "verl.single_controller.ray.base.ray._private.state.state.placement_group_table",
            side_effect=lambda pg_id: pg_table[pg_id],
        ),
    ):
        first_result = pool.get_placement_groups()
        second_result = pool.get_placement_groups()

    expected = ["pg_3", "pg_2", "pg_4", "pg_1"]
    assert [pg.id for pg in first_result] == expected
    assert [pg.id for pg in second_result] == expected
    assert first_result is pool.pgs
