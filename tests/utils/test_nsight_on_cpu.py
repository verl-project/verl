# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from omegaconf import OmegaConf

from verl.utils.profiler.config import ProfilerConfig
from verl.utils.profiler.nsight import (
    _count_capture_ranges,
    build_controller_nsight_launch_options,
    build_worker_group_profile_kwargs,
    config_select,
    is_controller_nsys_api_control_enabled,
    profile_rank_selected,
    render_nsight_output_name,
    resolve_nsight_capture_options,
    rollout_replica_ranks,
)


def _as_namespace(values):
    if isinstance(values, dict):
        return SimpleNamespace(**{key: _as_namespace(value) for key, value in values.items()})
    return values


@pytest.mark.parametrize("make_config", [dict, OmegaConf.create, _as_namespace], ids=["dict", "omegaconf", "object"])
@pytest.mark.parametrize("value", [False, 0, None, [1, 2]])
def test_config_select_preserves_existing_values(make_config, value):
    config = make_config({"profiler": {"ranks": value}})
    result = config_select(config, "profiler.ranks", default="missing")
    assert result == value
    # OmegaConf wraps lists in ListConfig, so compare their contents without requiring the same type.
    if not isinstance(value, list):
        assert type(result) is type(value)


def test_config_select_returns_default_for_none_config():
    sentinel = object()
    assert config_select(None, "profiler.ranks", default=sentinel) is sentinel


@pytest.mark.parametrize("make_config", [dict, OmegaConf.create, _as_namespace], ids=["dict", "omegaconf", "object"])
@pytest.mark.parametrize(
    "config, expected",
    [
        ({}, "default"),
        ({"profiler": None}, "default"),
        ({"profiler": {}}, "default"),
        ({"profiler": {"ranks": None}}, None),
    ],
    ids=["missing-intermediate-key", "intermediate-none", "missing-leaf-key", "leaf-none"],
)
def test_config_select_handles_missing_and_none_values(make_config, config, expected):
    config = make_config(config)
    assert config_select(config, "profiler.ranks", default="default") == expected


def test_config_select_traverses_mixed_dict_and_object_layers():
    config = {"profiler": SimpleNamespace(nsys=SimpleNamespace(enable=True))}
    assert config_select(config, "profiler.nsys.enable") is True


@pytest.mark.parametrize(
    "config, rank, override, expected",
    [
        (None, 0, None, False),
        (ProfilerConfig(enable=True), 0, None, True),
        (ProfilerConfig(enable=True), 1, None, False),
        (ProfilerConfig(enable=False), 0, None, False),
        (ProfilerConfig(enable=True, ranks=[]), 0, None, True),
        (ProfilerConfig(enable=True, ranks=[1, 2]), 1, None, True),
        (ProfilerConfig(enable=True, ranks=[1, 2]), 0, None, False),
        (ProfilerConfig(enable=False, ranks=[1]), 1, None, True),
        (ProfilerConfig(enable=False, all_ranks=True, ranks=[0]), 3, None, True),
        ({"all_ranks": True}, 1, None, True),
        (OmegaConf.create({"all_ranks": True}), 1, None, True),
        (SimpleNamespace(all_ranks=True), 1, None, True),
        (ProfilerConfig(enable=True, ranks=[2]), 1, [1], True),
    ],
)
def test_profile_rank_selection(config, rank, override, expected):
    # Rank selection is separate from the overall enable gate in DistProfiler.
    assert profile_rank_selected(config, rank, ranks=override) is expected


@pytest.mark.parametrize(
    "ranks, world_size, expected",
    [
        ([], 1, []),
        ([0 * 3 + 0, 1 * 3 + 1, 2 * 3 + 2], 3, [0, 1, 2]),
        ([1, 0], 1, [0, 1]),
        ([1, 1, 1], 1, [1]),
        (["1"], 1, [1]),
    ],
)
def test_rollout_replica_ranks(ranks, world_size, expected):
    original_ranks = list(ranks)
    assert rollout_replica_ranks(ranks, world_size) == expected
    assert ranks == original_ranks


@pytest.mark.parametrize(
    "steps, continuous, discrete, expected",
    [
        (None, False, False, 0),
        ([], True, False, 0),
        ([1, 2, 4], False, False, 3),
        ([1, 2, 4], True, False, 2),
        ([4, 2, 1, 2], True, False, 2),
        ([1, 1, 2], False, False, 2),
        ([1, 1, 2], False, True, 6 * 2),
        ([1, 1, 2], True, True, 6 * 2),
        ([1, 2, 4], False, True, 6 * 3),
        ([1, 2, 4], True, True, 6 * 3),
    ],
)
def test_count_capture_ranges(steps, continuous, discrete, expected):
    original_steps = copy.deepcopy(steps)
    assert _count_capture_ranges(steps, continuous, discrete=discrete) == expected
    assert steps == original_steps


@pytest.mark.parametrize(
    "options, capture_count, expected",
    [
        (
            {"capture-range": "cudaProfilerApi"},
            7,
            {"capture-range": "cudaProfilerApi", "capture-range-end": "repeat-shutdown:7"},
        ),
        (
            {"capture-range": "cudaProfilerApi", "capture-range-end": None},
            7,
            {"capture-range": "cudaProfilerApi", "capture-range-end": "repeat-shutdown:7"},
        ),
        (
            {"capture-range": "cudaProfilerApi", "capture-range-end": "stop"},
            None,
            {"capture-range": "cudaProfilerApi", "capture-range-end": "stop"},
        ),
        ({"capture-range": "nvtx"}, None, {"capture-range": "nvtx"}),
        ({}, None, {}),
        ({"capture-range": "cudaProfilerApi"}, 0, {"capture-range": "cudaProfilerApi"}),
    ],
    ids=["missing-end", "null-end", "explicit-end", "nvtx", "empty", "zero-captures"],
)
def test_resolve_nsight_capture_options(options, capture_count, expected):
    with patch("verl.utils.profiler.nsight._count_capture_ranges", return_value=capture_count) as count_ranges:
        result = resolve_nsight_capture_options(options, [1], False)
    # None marks cases that do not need a capture count; do not constrain those calls.
    if capture_count is not None:
        count_ranges.assert_called_once_with([1], False)
    assert result == expected


@pytest.mark.parametrize(
    "options",
    [
        {"capture-range": "cudaProfilerApi", "o": "worker"},
        OmegaConf.create({"capture-range": "cudaProfilerApi", "o": "worker"}),
    ],
    ids=["dict", "omegaconf"],
)
def test_resolve_nsight_capture_options_returns_independent_dict(options):
    original_options = copy.deepcopy(options)
    with patch("verl.utils.profiler.nsight._count_capture_ranges", return_value=7):
        result = resolve_nsight_capture_options(options, [1], False)
    assert type(result) is dict
    assert result is not options
    assert result["o"] == "worker"
    result["o"] = "changed"
    assert options == original_options


@pytest.mark.parametrize(
    "overrides, expected_modes",
    [
        ({}, {"profiler_discrete": False, "profile_continuous_steps": False}),
        (
            {"global_tool_config": {"nsys": {"discrete": True}}},
            {"profiler_discrete": True, "profile_continuous_steps": False},
        ),
        (
            {"profile_continuous_steps": True},
            {"profiler_discrete": False, "profile_continuous_steps": True},
        ),
    ],
    ids=["defaults", "discrete", "continuous"],
)
def test_build_worker_group_profile_kwargs(overrides, expected_modes):
    config = OmegaConf.merge(
        {
            "global_profiler": {
                "tool": "nsys",
                "steps": [1],
                "global_tool_config": {"nsys": {"worker_nsight_options": {"capture-range-end": None}}},
            }
        },
        {"global_profiler": overrides},
    )
    original = copy.deepcopy(config)

    kwargs = build_worker_group_profile_kwargs(config, device_name="cuda")

    assert kwargs == {
        "device_name": "cuda",
        "profile_steps": [1],
        "worker_nsight_options": {"capture-range-end": None},
        **expected_modes,
    }
    # RayWorkerGroup fills this field, so its launch options must not alias the source config.
    assert type(kwargs["worker_nsight_options"]) is dict
    kwargs["worker_nsight_options"]["capture-range-end"] = "repeat-shutdown:7"
    assert config == original


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({"tool": "nsys", "steps": None}, {"device_name": "cpu"}),
        ({"tool": "torch", "steps": [1]}, {"device_name": "cpu", "profile_steps": [1]}),
    ],
    ids=["profiling-disabled", "other-tool"],
)
def test_worker_group_profile_kwargs_without_nsight_options(settings, expected):
    config = OmegaConf.create({"global_profiler": settings})
    assert build_worker_group_profile_kwargs(config, device_name="cpu") == expected


def test_worker_group_profile_kwargs_requires_nsight_options():
    config = OmegaConf.create({"global_profiler": {"tool": "nsys", "steps": [1], "global_tool_config": {"nsys": {}}}})
    with pytest.raises(AssertionError, match="options"):
        build_worker_group_profile_kwargs(config, device_name="cuda")


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({}, False),
        ({"tool": "nsys"}, False),
        ({"tool": "nsys", "global_tool_config": {"nsys": {"controller_nsight_options": None}}}, False),
        (
            {"tool": "nsys", "global_tool_config": {"nsys": {"controller_nsight_options": {"capture-range": "nvtx"}}}},
            False,
        ),
        (
            {
                "tool": "torch",
                "global_tool_config": {"nsys": {"controller_nsight_options": {"capture-range": "cudaProfilerApi"}}},
            },
            False,
        ),
        (
            {
                "tool": "nsys",
                "global_tool_config": {"nsys": {"controller_nsight_options": {"capture-range": "cudaProfilerApi"}}},
            },
            True,
        ),
    ],
)
def test_is_controller_nsys_api_control_enabled(settings, expected):
    config = OmegaConf.create({"global_profiler": settings})
    assert is_controller_nsys_api_control_enabled(config) is expected


def test_build_controller_nsight_launch_options():
    config = OmegaConf.create(
        {
            "global_profiler": {
                "steps": [1],
                "profile_continuous_steps": False,
                "global_tool_config": {"nsys": {"controller_nsight_options": {}}},
            }
        }
    )
    with patch(
        "verl.utils.profiler.nsight.resolve_nsight_capture_options", return_value={"o": "resolved"}
    ) as resolve_options:
        result = build_controller_nsight_launch_options(config)
    resolve_options.assert_called_once_with({}, [1], False)
    assert result == {"o": "resolved"}


@pytest.mark.parametrize(
    "output, expected",
    [
        (None, "reward_loop.rank2.%h.pid%p"),
        ("trace_%h_pid%p", "reward_loop.rank2.trace_%h_pid%p"),
        ("{role}_rank_{rank}_%h_pid%p", "reward_loop_rank_2_%h_pid%p"),
        ("{role}_%p", "reward_loop_%p"),
        ("rank_{rank}_%p", "rank_2_%p"),
        ("rank_%q{RANK}_%p", "reward_loop.rank2.rank_2_%p"),
        ("{role}_%q{RANK}_%p", "reward_loop_2_%p"),
        ("worker.run-1.rank%q{RANK}.%h.pid%p", "reward_loop.rank2.worker.run-1.rank2.%h.pid%p"),
    ],
    ids=["default", "prefix", "role-and-rank", "role-only", "rank-only", "rank-env", "role-and-rank-env", "run-field"],
)
def test_render_nsight_output_name(output, expected):
    assert render_nsight_output_name(output, rank=2, role="reward_loop") == expected
