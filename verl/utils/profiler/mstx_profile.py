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

# Inspired from https://gitee.com/ascend/MindSpeed-RL/blob/master/mindspeed_rl/utils/utils.py
import logging
import os
from contextlib import contextmanager
from typing import Any, Callable, Optional

import torch_npu
from packaging import version
from torch_npu.npu import mstx

from .config import NPUToolConfig
from .profile import DistProfiler, ProfilerConfig, _wrap_with_profile_context


def mark_start_range(message: Optional[str] = None) -> None:
    """Start a mark range in the profiler.

    Args:
        message (str, optional):
            The message to be displayed in the profiler. Defaults to None.
    """
    return mstx.range_start(message=message)


def mark_end_range(range_id: str) -> None:
    """End a mark range in the profiler.

    Args:
        range_id (str):
            The id of the mark range to end.
    """
    return mstx.range_end(range_id)


def mark_annotate(message: Optional[str] = None) -> Callable:
    """Decorate a function to annotate a mark range along with the function life cycle.

    Args:
        message (str, optional):
            The message to be displayed in the profiler. Defaults to None.
    """

    def decorator(func):
        profile_message = message or func.__name__
        return mstx.mstx_range(profile_message)(func)

    return decorator


@contextmanager
def marked_timer(name: str, timing_raw: dict[str, float], *args: Any, **kwargs: Any) -> None:
    """Context manager for timing with MSTX markers.

    This utility function measures the execution time of code within its context,
    accumulates the timing information, and adds MSTX markers for profiling.

    Args:
        name (str): The name/identifier for this timing measurement.
        timing_raw (Dict[str, float]): Dictionary to store timing information.

    Yields:
        None: This is a context manager that yields control back to the code block.
    """
    if args:
        logging.warning(f"Args are not supported in mstx_profile, but received: {args}")
    if kwargs:
        logging.warning(f"Kwargs are not supported in mstx_profile, but received: {kwargs}")
    mark_range = mark_start_range(message=name)
    from .performance import _timer

    yield from _timer(name, timing_raw)
    mark_end_range(mark_range)


def get_npu_profiler(
    contents: list[str],
    profile_level: str,
    profile_save_path: str,
    analysis: bool,
    role: Optional[str] = None,
    profile_step: Optional[str] = None,
    schedule: Optional[dict] = None,
):
    """Generate and return an NPU profiler object.

    Args:
        contents (list[str]):
            A list of options to control the collection content,
            such as npu, memory, shapes, module, stack. CPU activity is always collected,
            since the per-stage mstx markers are CPU-side events.
        profile_level (str):
            The collection level, which can be set to level_none,
            level0, level1 and level2.
        profile_save_path (str):
            The path to save the collected data.
        analysis (bool):
            Whether to enables automatic data parsing.
        role (str, optional):
            The role of the current data collection. Defaults to None.
        profile_step(str, optional):
            The current training step. Defaults to None.
        schedule (dict, optional):
            Optional kwargs for ``torch_npu.profiler.schedule``
            (``wait``/``warmup``/``active``/``repeat``/``skip_first``). When provided, the
            caller must drive ``prof.step()`` once per selected batch unit to advance the schedule.
    """
    if profile_level == "level_none":
        level = torch_npu.profiler.ProfilerLevel.Level_none
    elif profile_level == "level0":
        level = torch_npu.profiler.ProfilerLevel.Level0
    elif profile_level == "level1":
        level = torch_npu.profiler.ProfilerLevel.Level1
    elif profile_level == "level2":
        level = torch_npu.profiler.ProfilerLevel.Level2
    else:
        raise ValueError(f"level only supports level0, 1, 2, and level_none, but gets {profile_level}")

    if profile_step:
        profile_save_path = os.path.join(profile_save_path, profile_step)
    if role:
        profile_save_path = os.path.join(profile_save_path, role)

    # The ability to filter communication via mstx_domain_exclude requires torch_npu==2.1 or higher.
    if version.parse(torch_npu.__version__) < version.parse("2.1"):
        raise RuntimeError("torch_npu==2.1 or higher is required to use mstx_domain_exclude")

    experimental_config = torch_npu.profiler._ExperimentalConfig(
        profiler_level=level,
        export_type=torch_npu.profiler.ExportType.Db,
        data_simplification=True,
        msprof_tx=True,
        mstx_domain_exclude=["communication"],
    )

    # CPU activity is always collected, whatever `contents` selects: verl marks each stage with an
    # mstx range, and those markers -- like operator names -- are CPU-side events, so a device-only
    # trace would be bare kernels that cannot be attributed to any stage.
    activites = [torch_npu.profiler.ProfilerActivity.CPU]
    if contents is None or "npu" in contents:
        activites.append(torch_npu.profiler.ProfilerActivity.NPU)

    profile_kwargs = dict(
        with_modules=contents is None or "module" in contents,
        with_stack=contents is None or "stack" in contents,
        record_shapes=contents is None or "shapes" in contents,
        profile_memory=contents is None or "memory" in contents,
        activities=activites,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(profile_save_path, analyse_flag=analysis),
        experimental_config=experimental_config,
    )

    # torch_npu.profiler.schedule drives the wait/warmup/active/repeat state machine
    # via prof.step(); without it the profiler collects continuously.
    if schedule:
        profile_kwargs["schedule"] = torch_npu.profiler.schedule(**schedule)

    return torch_npu.profiler.profile(**profile_kwargs)


class NPUProfiler(DistProfiler):
    """
    NPU profiler. Initialized in a worker to control the NPU profiler.
    """

    _define_count = 0
    # Process-global handle to the currently running NPU profiler. start/stop may
    # happen on the outer ActorRolloutRefWorker while mini-batch step() is issued by
    # the inner TrainingWorker; a class-level handle keeps them on the same backend
    # (same pattern as torch Profiler._active_prof).
    _active_prof = None

    def __init__(self, rank: int, config: ProfilerConfig, tool_config: NPUToolConfig, **kwargs):
        """Initialize the NPUProfiler.

        Args:
            rank (int): The rank of the current process.
            config (Optional[ProfilerConfig]): Configuration for the profiler. If None, a default configuration is used.
            tool_config (NPUToolConfig): The config to control npu profiler behavior.
        """
        if not config:
            config = ProfilerConfig(ranks=[], enable=False)
        if not tool_config:
            assert not config.enable, "tool_config must be set when profiler is enabled"
        self.discrete: bool = tool_config.discrete
        self.tool_config = tool_config
        self.profile_npu = None
        self.profile_contents = tool_config.contents
        self.profile_level = tool_config.level
        self.profile_save_path = config.save_path
        self.analysis = tool_config.analysis
        # Resolved once from config (None => continuous). Not cleared on stop.
        schedule = tool_config.schedule
        self._step_unit = getattr(schedule, "step_unit", "mini_batch")
        self._schedule_kwargs = (
            {
                "skip_first": schedule.skip_first,
                "wait": schedule.wait,
                "warmup": schedule.warmup,
                "active": schedule.active,
                "repeat": schedule.repeat,
            }
            if schedule and schedule.enabled
            else None
        )

    def start(self, **kwargs):
        role = kwargs.get("role", None)
        if not self.discrete and NPUProfiler._define_count == 0:
            self.profile_npu = get_npu_profiler(
                contents=self.profile_contents,
                profile_level=self.profile_level,
                profile_save_path=self.profile_save_path,
                analysis=self.analysis,
                schedule=self._schedule_kwargs,
                role=role,
            )
            self.profile_npu.start()
            NPUProfiler._active_prof = self.profile_npu
            NPUProfiler._define_count += 1

    def stop(self):
        if not self.discrete and NPUProfiler._define_count == 1:
            self.profile_npu.stop()
            self.profile_npu = None
            NPUProfiler._active_prof = None
            NPUProfiler._define_count -= 1

    def uses_micro_batch_schedule(self) -> bool:
        """Return whether an active NPU schedule counts training micro-batches."""
        return self._schedule_kwargs is not None and self._step_unit == "micro_batch"

    def step(self, step_unit: str = "mini_batch"):
        """Advance the process-global active profiler by the configured batch unit.

        Uses ``NPUProfiler._active_prof`` so an inner TrainingWorker can advance the
        profiler started by the outer ActorRolloutRefWorker. No-op when no profiler is
        active, or when schedule is not configured (continuous collection does not need
        per-mini-batch stepping). Must still be defined here: without it, the
        dispatcher's ``getattr(self._impl, "step", lambda: None)`` resolves to the
        inherited ``DistProfiler.step`` and raises ``AttributeError``.
        """
        if step_unit == self._step_unit and self._schedule_kwargs and NPUProfiler._active_prof is not None:
            NPUProfiler._active_prof.step()

    def annotate(self, message: Optional[str] = None, role: Optional[str] = None, **kwargs_outer) -> Callable:
        """Decorate a Worker member function to profile the current rank in the current training step.

        Requires the target function to be a member function of a Worker,
        which has a member field `profiler` with NPUProfiler type.

        Args:
            message (str, optional):
                The message to be displayed in the profiler. Defaults to None.
            role (str, optional):
                The role of the current data collection. Defaults to None.
        """

        # Match the torch backend: stages without mini-batch stepping collect in full.
        scheduled = bool(kwargs_outer.get("scheduled", False))

        def decorator(func):
            @contextmanager
            def profile_context(*args, **kwargs_inner):
                # Prefer the stage label (`role`, e.g. "actor_compute_log_prob"): it names both the
                # role and the function, which the method name alone cannot do for a colocated
                # worker. Fall back to the method name for stages that declare no role.
                profile_name = message or role or func.__name__
                discrete_mode = self.discrete

                if not discrete_mode:
                    mark_range = mark_start_range(message=profile_name)
                else:
                    profile_npu = get_npu_profiler(
                        contents=self.profile_contents,
                        profile_level=self.profile_level,
                        profile_save_path=self.profile_save_path,
                        analysis=self.analysis,
                        schedule=self._schedule_kwargs if scheduled else None,
                        role=role,
                    )
                    profile_npu.start()
                    # Unscheduled stages (including discrete Critic training) collect in
                    # full; micro-batch notifications must not step their native profiler.
                    NPUProfiler._active_prof = profile_npu if scheduled else None
                    mark_range = mark_start_range(message=profile_name)

                try:
                    yield func
                finally:
                    mark_end_range(mark_range)
                    if discrete_mode:
                        try:
                            profile_npu.stop()
                        finally:
                            if NPUProfiler._active_prof is profile_npu:
                                NPUProfiler._active_prof = None

            return _wrap_with_profile_context(func, profile_context)

        return decorator
