# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""Shared Nsight configuration, rank selection, capture counting, and output rendering."""

import copy
from collections.abc import Iterable
from typing import Any

from .config import GlobalProfilerConfig, ProfilerConfig


def _count_capture_ranges(
    profile_steps: Iterable[int] | None, profile_continuous_steps: bool, *, discrete: bool = False
) -> int:
    """Count distinct steps or adjacent continuous windows.

    Discrete worker-group profiling uses the legacy estimate of six ranges per step.
    """
    steps = sorted(set(profile_steps or []))
    if discrete or not profile_continuous_steps:
        return (6 if discrete else 1) * len(steps)
    return sum(index == 0 or step != steps[index - 1] + 1 for index, step in enumerate(steps))


def resolve_nsight_capture_options(
    options: dict[str, Any], profile_steps: Iterable[int] | None, profile_continuous_steps: bool
) -> dict[str, Any]:
    """Copy launch options and fill an unspecified CUDA capture count.

    Count one capture per selected step, or per adjacent run in continuous mode.
    Preserve an explicit capture-range-end value.
    """
    options = copy.deepcopy(options)
    if options.get("capture-range") == "cudaProfilerApi" and options.get("capture-range-end") is None:
        count = _count_capture_ranges(profile_steps, profile_continuous_steps)
        if count:
            options["capture-range-end"] = f"repeat-shutdown:{count}"
    return options


def render_nsight_output_name(output: str | None, *, rank: int, role: str) -> str:
    """Render role/rank in the output template, leaving Nsight host/PID placeholders intact."""
    if output is None:
        return f"{role}.rank{rank}.%h.pid%p"
    output = str(output).replace("%q{RANK}", str(rank))
    if "{role}" in output or "{rank}" in output:
        return output.replace("{role}", role).replace("{rank}", str(rank))
    return f"{role}.rank{rank}.{output}"


def build_worker_group_profile_kwargs(profiler: GlobalProfilerConfig, *, device_name: str) -> dict:
    """Build WorkerGroup profiling options."""
    kwargs = {"device_name": device_name}
    if profiler.steps is not None:
        kwargs["profile_steps"] = profiler.steps
        if profiler.tool == "nsys":
            nsight = profiler.global_tool_config.get("nsys")
            assert nsight is not None and nsight.worker_nsight_options is not None, (
                "worker_nsight_options must be set when using nsys with profile_steps"
            )
            kwargs["worker_nsight_options"] = copy.deepcopy(nsight.worker_nsight_options)
            kwargs["profiler_discrete"] = nsight.discrete
            kwargs["profile_continuous_steps"] = profiler.profile_continuous_steps
    return kwargs


def profile_rank_selected(profiler_config: ProfilerConfig, rank: int, *, ranks: list[int] | None = None) -> bool:
    """Select a rank; callers must check the overall enable gate separately."""
    if profiler_config.all_ranks:
        return True
    if ranks is None:
        ranks = profiler_config.ranks
    if ranks:
        return rank in ranks
    # Preserve DistProfiler's default: select rank 0 only when profiling is enabled.
    return rank == 0 and profiler_config.enable


def rollout_replica_ranks(ranks: Iterable[int | str], replica_world_size: int) -> list[int]:
    """Map requested global GPU ranks to their owning rollout replicas."""
    return sorted({int(rank) // replica_world_size for rank in ranks})


def is_controller_nsys_api_control_enabled(profiler: GlobalProfilerConfig) -> bool:
    """Return whether the controller uses CUDA-profiler range control."""
    nsight = profiler.global_tool_config.get("nsys")
    if profiler.tool != "nsys" or nsight is None:
        return False
    options = nsight.controller_nsight_options or {}
    return options.get("capture-range") == "cudaProfilerApi"


def build_controller_nsight_launch_options(profiler: GlobalProfilerConfig) -> dict:
    """Build controller launch options by resolving the configured capture window."""
    return resolve_nsight_capture_options(
        profiler.global_tool_config["nsys"].controller_nsight_options, profiler.steps, profiler.profile_continuous_steps
    )
