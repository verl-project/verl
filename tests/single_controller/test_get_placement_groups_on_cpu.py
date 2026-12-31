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

"""get_placement_groups must hand out the node-sorted list from the first call.

The first call used to cache the node-sorted list in ``self.pgs`` but return the
raw creation-order list, so consumers of the return value (``split_resource_pool``,
``merge_resource_pool``, ``_init_with_subresource_pool``) observed a different
rank-to-node mapping than callers that re-sort locally or touch the pool later.
The tests stub the small ray surface these functions touch, so no real ray
cluster is needed.
"""

from types import SimpleNamespace

import pytest

from verl.single_controller.ray import base as ray_base
from verl.single_controller.ray.base import RayResourcePool


@pytest.fixture
def fake_ray_factory(monkeypatch):
    """Stub the ray surface used by get_placement_groups / sort_placement_group_by_node_ip."""

    def make(pg_to_node, node_ip):
        ray_stub = SimpleNamespace(
            get=lambda objs: objs,
            nodes=lambda: [{"NodeID": nid, "NodeManagerAddress": ip} for nid, ip in node_ip.items()],
            _private=SimpleNamespace(
                state=SimpleNamespace(
                    state=SimpleNamespace(
                        placement_group_table=lambda pg_id: {"bundles_to_node_id": [pg_to_node[pg_id]]}
                    )
                )
            ),
        )
        monkeypatch.setattr(ray_base, "ray", ray_stub)
        return ray_stub

    return make


def _make_pool_with_creation_order(monkeypatch, creation_order):
    pool = RayResourcePool(process_on_nodes=[1, 1], use_gpu=False, name_prefix="test_pg_order")
    monkeypatch.setattr(pool, "request_placement_groups", lambda **kwargs: creation_order)
    return pool


def _fake_pg(pg_id):
    return SimpleNamespace(id=pg_id, bundle_count=1, ready=lambda: None)


def test_first_call_returns_the_node_sorted_list(fake_ray_factory, monkeypatch):
    # pg 0 is created on 10.0.0.2, pg 1 on 10.0.0.1: node order differs from creation order
    fake_ray_factory({0: "n0", 1: "n1"}, {"n0": "10.0.0.2", "n1": "10.0.0.1"})
    creation_order = [_fake_pg(0), _fake_pg(1)]
    pool = _make_pool_with_creation_order(monkeypatch, creation_order)

    first = pool.get_placement_groups()
    second = pool.get_placement_groups()

    # node order (10.0.0.1 < 10.0.0.2) puts pg 1 first, not the creation order pg 0, pg 1
    assert [pg.id for pg in first] == [1, 0]
    assert second is first, "later calls must return the same node-sorted list"
    assert first is pool.pgs


def test_first_call_is_unchanged_when_creation_order_matches_nodes(fake_ray_factory, monkeypatch):
    # pg 0 on the lower node ip, pg 1 on the higher one: sorting is the identity here
    fake_ray_factory({0: "n0", 1: "n1"}, {"n0": "10.0.0.1", "n1": "10.0.0.2"})
    creation_order = [_fake_pg(0), _fake_pg(1)]
    pool = _make_pool_with_creation_order(monkeypatch, creation_order)

    first = pool.get_placement_groups()

    assert [pg.id for pg in first] == [0, 1]
    assert first is pool.pgs
