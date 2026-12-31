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
"""CPU-only tests for rack-aware placement search (``verl.utils.placement``).

Ray is never started here: the few functions that read the cluster go through ``ray.nodes()``,
which is stubbed with a fake module.
"""

import sys
import types

import pytest

from verl.utils.placement import (
    ParallelismDegrees,
    _even_process_counts,
    _select_nodes_group_within_rack,
    compute_process_on_nodes,
    get_cluster_placement_racks,
    get_rack_capacities,
    init_pool_degrees_and_spec,
    select_balanced_nodes,
    validate_placement_targets_distinct_ray_nodes,
    validate_rack_pinned_pools_feasible,
)


@pytest.fixture
def fake_ray(monkeypatch):
    """Install a fake ``ray`` module whose ``nodes()`` returns whatever the test sets."""

    module = types.ModuleType("ray")
    module._nodes = []
    module.nodes = lambda: module._nodes
    monkeypatch.setitem(sys.modules, "ray", module)
    return module


def _node(node_id, *, gpu=8, npu=0, cpu=96, alive=True, **extra):
    resources = {"CPU": cpu, "GPU": gpu, "NPU": npu}
    resources.update(extra)
    return {"NodeID": node_id, "Alive": alive, "Resources": resources}


# --------------------------------------------------------------------------------------
# ParallelismDegrees
# --------------------------------------------------------------------------------------


class TestParallelismDegrees:
    def test_model_parallel_size_is_derived_not_defaulted(self):
        """Regression: the field used to default to 1 and silently disagree with TPxPPxCP."""
        degrees = ParallelismDegrees(tensor_model_parallel_size=4)
        assert degrees.model_parallel_size == 4

        degrees = ParallelismDegrees(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2,
            context_parallel_size=2,
        )
        assert degrees.model_parallel_size == 8

    def test_stale_model_parallel_size_argument_is_overridden(self):
        degrees = ParallelismDegrees(tensor_model_parallel_size=4, model_parallel_size=999)
        assert degrees.model_parallel_size == 4

    @pytest.mark.parametrize("field", ["tensor_model_parallel_size", "pipeline_model_parallel_size"])
    def test_zero_degree_rejected(self, field):
        """A zero degree used to reach validate() and raise ZeroDivisionError."""
        with pytest.raises(ValueError, match="must be >= 1"):
            ParallelismDegrees(**{field: 0})

    def test_validate_flags_indivisible_world_size(self):
        degrees = ParallelismDegrees(tensor_model_parallel_size=3)
        messages = degrees.validate(n_gpus=8, n_gpus_per_node=8, nnodes=1)
        assert any(m.startswith("ERROR") and "divisible" in m for m in messages)

    def test_validate_flags_ep_not_dividing_dp(self):
        degrees = ParallelismDegrees(
            tensor_model_parallel_size=2,
            data_parallel_size=3,
            expert_model_parallel_size=2,
        )
        messages = degrees.validate(n_gpus=6, n_gpus_per_node=8, nnodes=1)
        assert any(m.startswith("ERROR") and "EP" in m for m in messages)

    def test_validate_warns_on_cross_node_tp(self):
        degrees = ParallelismDegrees(tensor_model_parallel_size=16)
        messages = degrees.validate(n_gpus=16, n_gpus_per_node=8, nnodes=2)
        assert any(m.startswith("WARNING") and "TP" in m for m in messages)
        assert not any(m.startswith("ERROR") for m in messages)

    def test_from_megatron_config_derives_dp(self):
        cfg = types.SimpleNamespace(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            sequence_parallel=True,
        )
        degrees = ParallelismDegrees.from_megatron_config(cfg, n_gpus=16)
        assert degrees.model_parallel_size == 4
        assert degrees.data_parallel_size == 4
        assert degrees.sequence_parallel is True

    def test_to_dict_roundtrip_is_consistent(self):
        degrees = ParallelismDegrees(tensor_model_parallel_size=4, pipeline_model_parallel_size=2)
        as_dict = degrees.to_dict()
        assert as_dict["model_parallel_size"] == 8
        assert ParallelismDegrees(**as_dict).model_parallel_size == 8


# --------------------------------------------------------------------------------------
# Rack discovery
# --------------------------------------------------------------------------------------


class TestRackDiscovery:
    def test_groups_nodes_by_rack_resource(self, fake_ray):
        fake_ray._nodes = [
            _node("n0", RACK_A=1),
            _node("n1", RACK_A=1),
            _node("n2", RACK_B=1),
        ]
        assert get_cluster_placement_racks() == {"RACK_A": ["n0", "n1"], "RACK_B": ["n2"]}

    def test_cpu_only_node_is_excluded(self, fake_ray):
        """A CPU-only head node carrying a rack label must not inflate rack capacity."""
        fake_ray._nodes = [_node("head", gpu=0, npu=0, RACK_A=1), _node("n1", RACK_A=1)]
        assert get_cluster_placement_racks() == {"RACK_A": ["n1"]}

    def test_dead_node_is_excluded(self, fake_ray):
        fake_ray._nodes = [_node("n0", alive=False, RACK_A=1), _node("n1", RACK_A=1)]
        assert get_cluster_placement_racks() == {"RACK_A": ["n1"]}

    def test_npu_node_is_included(self, fake_ray):
        fake_ray._nodes = [_node("n0", gpu=0, npu=8, RACK_A=1)]
        assert get_cluster_placement_racks() == {"RACK_A": ["n0"]}

    def test_multiple_rack_labels_pick_deterministically(self, fake_ray):
        fake_ray._nodes = [_node("n0", RACK_B=1, RACK_A=1)]
        assert get_cluster_placement_racks() == {"RACK_A": ["n0"]}

    def test_no_rack_resources_yields_empty_map(self, fake_ray):
        fake_ray._nodes = [_node("n0"), _node("n1")]
        assert get_cluster_placement_racks() == {}

    def test_ray_failure_is_swallowed(self, monkeypatch):
        module = types.ModuleType("ray")

        def _boom():
            raise RuntimeError("ray not initialized")

        module.nodes = _boom
        monkeypatch.setitem(sys.modules, "ray", module)
        assert get_cluster_placement_racks() == {}

    def test_capacities(self):
        rack_map = {"RACK_A": ["n0", "n1"], "RACK_B": ["n2"]}
        assert get_rack_capacities(rack_map, 8) == {"RACK_A": 16, "RACK_B": 8}


# --------------------------------------------------------------------------------------
# Node selection
# --------------------------------------------------------------------------------------


class TestSelectBalancedNodes:
    def test_prefers_single_rack(self):
        rack_map = {"RACK_A": ["a0", "a1", "a2"], "RACK_B": ["b0"]}
        nodes, counts = select_balanced_nodes(total_npus=16, npus_per_node=8, rack_map=rack_map)
        assert {rack for rack, _ in nodes} == {"RACK_A"}
        assert sum(counts) == 16

    def test_counts_always_match_requested_total(self):
        rack_map = {"RACK_A": ["a0", "a1"], "RACK_B": ["b0", "b1"]}
        for total in (8, 16, 24, 32):
            nodes, counts = select_balanced_nodes(total_npus=total, npus_per_node=8, rack_map=rack_map)
            assert sum(counts) == total, total
            assert len(counts) == len(nodes), total

    def test_partial_node_reported_as_partial(self):
        """Regression: process_on_nodes used to claim a full node even when partly used."""
        rack_map = {"RACK_A": ["a0", "a1"]}
        nodes, counts = select_balanced_nodes(total_npus=12, npus_per_node=8, rack_map=rack_map)
        assert sum(counts) == 12
        assert len(nodes) == 2

    def test_raises_without_racks(self):
        with pytest.raises(ValueError, match="No available rack"):
            select_balanced_nodes(total_npus=8, npus_per_node=8, rack_map={})

    def test_spans_racks_when_no_single_rack_fits(self):
        rack_map = {"RACK_A": ["a0"], "RACK_B": ["b0"]}
        nodes, counts = select_balanced_nodes(total_npus=16, npus_per_node=8, rack_map=rack_map)
        assert len(nodes) == 2
        assert {rack for rack, _ in nodes} == {"RACK_A", "RACK_B"}
        assert sum(counts) == 16

    def test_tp_groups_stay_within_rack(self):
        """TP=8 over two 4-GPU racks cannot hold a group; TP=4 can."""
        rack_map = {"RACK_A": ["a0"], "RACK_B": ["b0"]}
        degrees = ParallelismDegrees(tensor_model_parallel_size=4, data_parallel_size=2)
        nodes, counts = select_balanced_nodes(total_npus=8, npus_per_node=4, rack_map=rack_map, degrees=degrees)
        assert sum(counts) == 8
        # Each 4-GPU TP group lands entirely on one node, hence one rack.
        assert counts == [4, 4]


class TestGroupOrdering:
    """The returned node order must follow group formation order.

    verl assigns global ranks by walking the node list, so a node list sorted by rack id hands
    group g's ranks to a node in a different rack.
    """

    def test_nodes_are_emitted_in_group_order(self):
        # Racks named so that alphabetical order differs from allocation order.
        rack_map = {"RACK_Z": ["z0", "z1"], "RACK_A": ["a0", "a1"]}
        result = _select_nodes_group_within_rack(
            total_npus=32, npus_per_node=8, rack_map=rack_map, group_size=16, description="test"
        )
        assert result is not None
        nodes, counts = result
        assert sum(counts) == 32

        # Each 16-GPU group occupies two 8-GPU nodes of one rack; those two nodes must be
        # adjacent in the list so the group's 16 ranks are contiguous.
        racks_in_order = [rack for rack, _ in nodes]
        assert racks_in_order[0] == racks_in_order[1]
        assert racks_in_order[2] == racks_in_order[3]
        assert racks_in_order[0] != racks_in_order[2]

    def test_group_larger_than_total_rejected(self):
        rack_map = {"RACK_A": ["a0"]}
        assert (
            _select_nodes_group_within_rack(
                total_npus=8, npus_per_node=8, rack_map=rack_map, group_size=16, description="test"
            )
            is None
        )

    def test_indivisible_group_rejected(self):
        rack_map = {"RACK_A": ["a0", "a1"]}
        assert (
            _select_nodes_group_within_rack(
                total_npus=16, npus_per_node=8, rack_map=rack_map, group_size=3, description="test"
            )
            is None
        )

    def test_fragmented_rack_rejected(self):
        """Enough total capacity, but no rack can host one whole group."""
        rack_map = {"RACK_A": ["a0"], "RACK_B": ["b0"]}
        assert (
            _select_nodes_group_within_rack(
                total_npus=8, npus_per_node=4, rack_map=rack_map, group_size=8, description="test"
            )
            is None
        )


class TestEvenProcessCounts:
    def test_exact_fill(self):
        assert _even_process_counts(16, 8, 2) == [8, 8]

    def test_remainder_on_last_node(self):
        assert _even_process_counts(12, 8, 2) == [8, 4]

    def test_single_node(self):
        assert _even_process_counts(5, 8, 1) == [5]


# --------------------------------------------------------------------------------------
# compute_process_on_nodes
# --------------------------------------------------------------------------------------


class TestComputeProcessOnNodes:
    def test_disabled_returns_flat_placement(self, fake_ray):
        fake_ray._nodes = [_node("n0", RACK_A=1)]
        counts, selected = compute_process_on_nodes(8, 2, enable_placement=False)
        assert counts == [8, 8]
        assert selected is None

    def test_no_racks_falls_back_to_flat(self, fake_ray):
        fake_ray._nodes = [_node("n0"), _node("n1")]
        counts, selected = compute_process_on_nodes(8, 2, enable_placement=True)
        assert counts == [8, 8]
        assert selected is None

    def test_enabled_returns_matching_lengths(self, fake_ray):
        fake_ray._nodes = [_node("a0", RACK_A=1), _node("a1", RACK_A=1)]
        counts, selected = compute_process_on_nodes(8, 2, enable_placement=True)
        assert selected is not None
        # The placement group at index i is built from counts[i] bundles on selected[i].
        assert len(counts) == len(selected)
        assert sum(counts) == 16

    def test_search_failure_falls_back_to_flat(self, fake_ray, monkeypatch):
        fake_ray._nodes = [_node("a0", RACK_A=1)]

        import verl.utils.placement as placement_mod

        def _boom(**_kwargs):
            raise RuntimeError("search exploded")

        monkeypatch.setattr(placement_mod, "select_balanced_nodes", _boom)
        counts, selected = compute_process_on_nodes(8, 1, enable_placement=True)
        assert counts == [8]
        assert selected is None


# --------------------------------------------------------------------------------------
# Feasibility validation
# --------------------------------------------------------------------------------------


class TestFeasibilityValidation:
    def test_duplicate_node_targets_rejected(self):
        with pytest.raises(ValueError, match="duplicate Ray NodeID"):
            validate_placement_targets_distinct_ray_nodes(["n0", "n0"])

    def test_distinct_node_targets_accepted(self):
        validate_placement_targets_distinct_ray_nodes(["n0", "n1"])

    def test_single_target_accepted(self):
        validate_placement_targets_distinct_ray_nodes(["n0"])

    def test_feasible_pool_passes(self):
        validate_rack_pinned_pools_feasible(
            resource_pool_spec={"global_pool": [8, 8]},
            pool_rack_labels={"global_pool": ["RACK_A", "RACK_A"]},
            node_available_resources={
                "n0": {"CPU": 96, "GPU": 8, "RACK_A": 1.0},
                "n1": {"CPU": 96, "GPU": 8, "RACK_A": 1.0},
            },
        )

    def test_insufficient_gpu_on_any_single_node_rejected(self):
        """Cluster total is 8 GPUs but STRICT_PACK needs all 8 on one node."""
        with pytest.raises(ValueError, match="cannot place a STRICT_PACK"):
            validate_rack_pinned_pools_feasible(
                resource_pool_spec={"global_pool": [8]},
                pool_rack_labels={"global_pool": ["RACK_A"]},
                node_available_resources={
                    "n0": {"CPU": 96, "GPU": 4, "RACK_A": 1.0},
                    "n1": {"CPU": 96, "GPU": 4, "RACK_A": 1.0},
                },
            )

    def test_insufficient_cpu_rejected(self):
        with pytest.raises(ValueError, match="cannot place a STRICT_PACK"):
            validate_rack_pinned_pools_feasible(
                resource_pool_spec={"global_pool": [8]},
                pool_rack_labels={"global_pool": ["RACK_A"]},
                node_available_resources={"n0": {"CPU": 4, "GPU": 8, "RACK_A": 1.0}},
                max_colocate_count=3,
            )

    def test_missing_rack_resource_rejected(self):
        with pytest.raises(ValueError, match="cannot place a STRICT_PACK"):
            validate_rack_pinned_pools_feasible(
                resource_pool_spec={"global_pool": [8]},
                pool_rack_labels={"global_pool": ["RACK_B"]},
                node_available_resources={"n0": {"CPU": 96, "GPU": 8, "RACK_A": 1.0}},
            )

    def test_no_labels_is_a_noop(self):
        validate_rack_pinned_pools_feasible(
            resource_pool_spec={"global_pool": [8]},
            pool_rack_labels=None,
            node_available_resources={},
        )

    def test_mismatched_label_length_is_skipped(self):
        validate_rack_pinned_pools_feasible(
            resource_pool_spec={"global_pool": [8, 8]},
            pool_rack_labels={"global_pool": ["RACK_A"]},
            node_available_resources={},
        )


# --------------------------------------------------------------------------------------
# Config-driven entry point
# --------------------------------------------------------------------------------------


def _make_config(*, enable_placement, tp=1, pp=1, cp=1, nnodes=2, n_gpus_per_node=8):
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "trainer": {
                "n_gpus_per_node": n_gpus_per_node,
                "nnodes": nnodes,
                "enable_placement": enable_placement,
            },
            "actor_rollout_ref": {
                "actor": {
                    "megatron": {
                        "tensor_model_parallel_size": tp,
                        "pipeline_model_parallel_size": pp,
                        "context_parallel_size": cp,
                        "expert_model_parallel_size": 1,
                        "expert_tensor_parallel_size": 1,
                        "sequence_parallel": False,
                    }
                }
            },
        }
    )


class TestInitPoolDegreesAndSpec:
    def test_disabled_by_default_keeps_flat_spec(self, fake_ray):
        fake_ray._nodes = [_node("a0", RACK_A=1), _node("a1", RACK_A=1)]
        degrees, spec, selected = init_pool_degrees_and_spec(_make_config(enable_placement=False, tp=2))
        assert spec == {"global_pool": [8, 8]}
        assert selected is None
        assert degrees["global_pool"]["tensor_model_parallel_size"] == 2

    def test_missing_enable_placement_key_defaults_to_off(self, fake_ray):
        """A config written before this feature existed must still work."""
        from omegaconf import OmegaConf

        config = _make_config(enable_placement=False, tp=2)
        with open_dict_safe(config):
            del config.trainer.enable_placement
        assert OmegaConf.select(config, "trainer.enable_placement") is None

        _degrees, spec, selected = init_pool_degrees_and_spec(config)
        assert spec == {"global_pool": [8, 8]}
        assert selected is None

    def test_enabled_returns_aligned_spec_and_nodes(self, fake_ray):
        fake_ray._nodes = [_node("a0", RACK_A=1), _node("a1", RACK_A=1)]
        _degrees, spec, selected = init_pool_degrees_and_spec(_make_config(enable_placement=True, tp=8))
        assert selected is not None
        counts = spec["global_pool"]
        # Slot i of the spec must describe slot i of selected_nodes.
        assert len(counts) == len(selected)
        assert sum(counts) == 16

    def test_indivisible_world_size_raises(self, fake_ray):
        fake_ray._nodes = []
        with pytest.raises(ValueError, match="divisible"):
            init_pool_degrees_and_spec(_make_config(enable_placement=False, tp=3, nnodes=1, n_gpus_per_node=8))

    def test_non_megatron_config_yields_no_degrees(self, fake_ray):
        from omegaconf import OmegaConf

        config = OmegaConf.create(
            {
                "trainer": {"n_gpus_per_node": 8, "nnodes": 1, "enable_placement": False},
                "actor_rollout_ref": {"actor": {}},
            }
        )
        degrees, spec, selected = init_pool_degrees_and_spec(config)
        assert degrees == {}
        assert spec == {"global_pool": [8]}
        assert selected is None


def open_dict_safe(config):
    from omegaconf import open_dict

    return open_dict(config)
