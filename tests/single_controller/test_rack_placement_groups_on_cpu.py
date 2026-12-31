# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""Rack-aware placement-group construction in ``RayResourcePool``.

No Ray cluster is started: ``placement_group`` is replaced with a recorder, so these assert on
the exact bundles and keyword arguments verl would hand to Ray.
"""

import pytest

from verl.single_controller.ray import base as base_mod
from verl.single_controller.ray.base import RayResourcePool, ResourcePoolManager


@pytest.fixture
def recorded(monkeypatch):
    """Capture placement_group(...) calls instead of creating them."""
    calls = []

    class _FakePG:
        def __init__(self, kwargs):
            self.kwargs = kwargs

        def ready(self):
            return None

    def _fake_placement_group(**kwargs):
        calls.append(kwargs)
        return _FakePG(kwargs)

    monkeypatch.setattr(base_mod, "placement_group", _fake_placement_group)
    return calls


def _pool(**kwargs):
    kwargs.setdefault("process_on_nodes", [4, 4])
    kwargs.setdefault("max_colocate_count", 3)
    kwargs.setdefault("name_prefix", "test_pool")
    return RayResourcePool(**kwargs)


class TestRackResourceBundles:
    def test_rack_resource_added_to_every_bundle(self, recorded):
        _pool(node_rack_resources=["RACK_A", "RACK_B"]).request_placement_groups(device_name="cuda")

        assert len(recorded) == 2
        for call, expected_rack in zip(recorded, ["RACK_A", "RACK_B"], strict=True):
            assert len(call["bundles"]) == 4
            for bundle in call["bundles"]:
                # A tiny slice, like accelerator_type: it constrains scheduling without
                # consuming a resource other pools must also match on.
                assert bundle[expected_rack] == pytest.approx(1e-4)
                assert bundle["CPU"] == 3

    def test_no_rack_resource_leaves_bundles_untouched(self, recorded):
        _pool().request_placement_groups(device_name="cuda")

        for call in recorded:
            for bundle in call["bundles"]:
                assert not [k for k in bundle if k.upper().startswith("RACK_")]

    def test_empty_rack_label_skips_that_group_only(self, recorded):
        _pool(node_rack_resources=["RACK_A", ""]).request_placement_groups(device_name="cuda")

        assert all(b["RACK_A"] == pytest.approx(1e-4) for b in recorded[0]["bundles"])
        assert all(not [k for k in b if k.upper().startswith("RACK_")] for b in recorded[1]["bundles"])

    def test_length_mismatch_drops_rack_pin_entirely(self, recorded):
        """Shifting labels onto the wrong groups is worse than not pinning at all."""
        _pool(node_rack_resources=["RACK_A"]).request_placement_groups(device_name="cuda")

        for call in recorded:
            for bundle in call["bundles"]:
                assert not [k for k in bundle if k.upper().startswith("RACK_")]


class TestNodeTargeting:
    def test_target_node_id_passed_for_strict_pack(self, recorded):
        _pool(placement_group_target_node_ids=["node-a", "node-b"]).request_placement_groups(
            strategy="STRICT_PACK", device_name="cuda"
        )

        assert [c["_soft_target_node_id"] for c in recorded] == ["node-a", "node-b"]

    def test_target_node_id_omitted_for_other_strategies(self, recorded):
        """_soft_target_node_id only means anything for STRICT_PACK."""
        _pool(placement_group_target_node_ids=["node-a", "node-b"]).request_placement_groups(
            strategy="PACK", device_name="cuda"
        )

        assert all("_soft_target_node_id" not in c for c in recorded)

    def test_length_mismatch_drops_node_pin(self, recorded):
        _pool(placement_group_target_node_ids=["node-a"]).request_placement_groups(
            strategy="STRICT_PACK", device_name="cuda"
        )

        assert all("_soft_target_node_id" not in c for c in recorded)

    def test_falls_back_when_ray_rejects_the_private_kwarg(self, monkeypatch):
        """Older Ray has no _soft_target_node_id; the group must still be created."""
        calls = []

        def _fake_placement_group(**kwargs):
            if "_soft_target_node_id" in kwargs:
                raise TypeError("placement_group() got an unexpected keyword argument")
            calls.append(kwargs)
            return object()

        monkeypatch.setattr(base_mod, "placement_group", _fake_placement_group)

        pgs = _pool(placement_group_target_node_ids=["node-a", "node-b"]).request_placement_groups(
            strategy="STRICT_PACK", device_name="cuda"
        )

        assert len(pgs) == 2
        assert all("_soft_target_node_id" not in c for c in calls)

    def test_unrelated_type_error_is_not_swallowed(self, monkeypatch):
        def _fake_placement_group(**kwargs):
            raise TypeError("bundles must be a list")

        monkeypatch.setattr(base_mod, "placement_group", _fake_placement_group)

        with pytest.raises(TypeError, match="bundles must be a list"):
            _pool(placement_group_target_node_ids=["node-a", "node-b"]).request_placement_groups(
                strategy="STRICT_PACK", device_name="cuda"
            )


class TestResourcePoolManagerWiring:
    def test_labels_reach_the_pool(self, monkeypatch):
        monkeypatch.setattr(ResourcePoolManager, "_check_resource_available", lambda self: None)

        manager = ResourcePoolManager(
            resource_pool_spec={"global_pool": [4, 4], "reward_pool": [2]},
            mapping={},
            pool_rack_labels={"global_pool": ["RACK_A", "RACK_B"]},
            pool_placement_group_target_node_ids={"global_pool": ["n0", "n1"]},
        )
        manager.create_resource_pool()

        global_pool = manager.resource_pool_dict["global_pool"]
        assert global_pool.node_rack_resources == ["RACK_A", "RACK_B"]
        assert global_pool.placement_group_target_node_ids == ["n0", "n1"]

        # A pool with no entry must be left completely alone.
        reward_pool = manager.resource_pool_dict["reward_pool"]
        assert reward_pool.node_rack_resources is None
        assert reward_pool.placement_group_target_node_ids is None

    def test_defaults_change_nothing(self, monkeypatch):
        """Existing callers construct ResourcePoolManager without these fields."""
        monkeypatch.setattr(ResourcePoolManager, "_check_resource_available", lambda self: None)

        manager = ResourcePoolManager(resource_pool_spec={"global_pool": [4]}, mapping={})
        manager.create_resource_pool()

        pool = manager.resource_pool_dict["global_pool"]
        assert pool.node_rack_resources is None
        assert pool.placement_group_target_node_ids is None
