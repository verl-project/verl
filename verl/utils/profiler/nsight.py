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

from omegaconf import OmegaConf


def _count_capture_ranges(profile_steps, profile_continuous_steps: bool, *, discrete: bool = False) -> int:
    """Count distinct steps or adjacent continuous windows.

    Discrete worker-group profiling uses the legacy estimate of six ranges per step.
    """
    steps = sorted(set(profile_steps or []))
    if discrete or not profile_continuous_steps:
        return (6 if discrete else 1) * len(steps)
    return sum(index == 0 or step != steps[index - 1] + 1 for index, step in enumerate(steps))


def resolve_nsight_capture_options(options, profile_steps, profile_continuous_steps: bool) -> dict:
    """Copy launch options and fill an unspecified CUDA capture count.

    Count one capture per selected step, or per adjacent run in continuous mode.
    Preserve an explicit capture-range-end value.
    """
    options = copy.deepcopy(OmegaConf.to_container(options) if OmegaConf.is_config(options) else options)
    if options.get("capture-range") == "cudaProfilerApi" and options.get("capture-range-end") is None:
        count = _count_capture_ranges(profile_steps, profile_continuous_steps)
        if count:
            options["capture-range-end"] = f"repeat-shutdown:{count}"
    return options


def render_nsight_output_name(output, *, rank: int, role: str) -> str:
    """Render role/rank in the output template, leaving Nsight host/PID placeholders intact."""
    if output is None:
        return f"{role}.rank{rank}.%h.pid%p"
    output = str(output).replace("%q{RANK}", str(rank))
    if "{role}" in output or "{rank}" in output:
        return output.replace("{role}", role).replace("{rank}", str(rank))
    return f"{role}.rank{rank}.{output}"


def build_worker_group_profile_kwargs(config, *, device_name: str) -> dict:
    """Build WorkerGroup profiling options."""
    wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
    if OmegaConf.select(config.global_profiler, "steps") is not None:
        wg_kwargs["profile_steps"] = OmegaConf.select(config.global_profiler, "steps")
        # Only require nsight worker options when tool is nsys
        if OmegaConf.select(config.global_profiler, "tool") == "nsys":
            assert (
                OmegaConf.select(config.global_profiler.global_tool_config.nsys, "worker_nsight_options") is not None
            ), "worker_nsight_options must be set when using nsys with profile_steps"
            wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                OmegaConf.select(config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
            )
            wg_kwargs["profiler_discrete"] = bool(
                OmegaConf.select(config.global_profiler.global_tool_config.nsys, "discrete")
            )
            wg_kwargs["profile_continuous_steps"] = bool(
                OmegaConf.select(config.global_profiler, "profile_continuous_steps")
            )
    wg_kwargs["device_name"] = device_name
    return wg_kwargs


def config_select(config, path: str, default=None):
    """Select a dotted path from DictConfig, mappings, or config objects.

    Return the default for a missing path or root config. Preserve present leaf
    values, including None.
    """
    if config is None:
        return default
    if OmegaConf.is_config(config):
        return OmegaConf.select(config, path, default=default)
    value = config
    missing = object()
    for part in path.split("."):
        if isinstance(value, dict):
            value = value.get(part, missing)
        else:
            value = getattr(value, part, missing)
        if value is missing:
            return default
    return value


def profile_rank_selected(profiler_config, rank: int, *, ranks=None) -> bool:
    """Select a rank; callers must check the overall enable gate separately."""
    if config_select(profiler_config, "all_ranks", default=False):
        return True
    if ranks is None:
        ranks = config_select(profiler_config, "ranks", default=[])
    if ranks:
        return rank in ranks
    # Preserve DistProfiler's default: select rank 0 only when profiling is enabled.
    return rank == 0 and config_select(profiler_config, "enable", default=False)


def rollout_replica_ranks(ranks, replica_world_size: int) -> list[int]:
    """Map requested global GPU ranks to their owning rollout replicas."""
    return sorted({int(rank) // replica_world_size for rank in ranks})


def is_controller_nsys_api_control_enabled(config) -> bool:
    """Return whether the controller uses CUDA-profiler range control."""
    controller_options = (
        OmegaConf.select(
            config,
            "global_profiler.global_tool_config.nsys.controller_nsight_options",
            default={},
        )
        or {}
    )
    return (
        OmegaConf.select(config, "global_profiler.tool") == "nsys"
        and controller_options.get("capture-range") == "cudaProfilerApi"
    )


def build_controller_nsight_launch_options(config) -> dict:
    """Build controller launch options by resolving the configured capture window."""
    return resolve_nsight_capture_options(
        config.global_profiler.global_tool_config.nsys.controller_nsight_options,
        config.global_profiler.steps,
        config.global_profiler.profile_continuous_steps,
    )
