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

import asyncio
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from omegaconf import OmegaConf

from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.profiler.config import (
    NPUProfilerScheduleConfig,
    NPUToolConfig,
    ProfilerConfig,
    TorchProfilerScheduleConfig,
    TorchProfilerToolConfig,
)
from verl.utils.profiler.mstx_profile import NPUProfiler
from verl.utils.profiler.profile import DistProfiler, emits_micro_batch_events, step_micro_batch


class TestNPUProfilerInitialization(unittest.TestCase):
    def setUp(self):
        NPUProfiler._define_count = 0
        NPUProfiler._active_prof = None

    def test_init_with_default_config(self):
        tool_config = NPUToolConfig()
        config = ProfilerConfig(tool="npu")
        profiler = DistProfiler(rank=0, config=config, tool_config=tool_config)
        self.assertFalse(profiler.check_enable())

    def test_init_with_disabled_config(self):
        config = ProfilerConfig(enable=False, tool="npu")
        tool_config = NPUToolConfig()
        profiler = DistProfiler(rank=0, config=config, tool_config=tool_config)
        self.assertFalse(profiler.check_enable())

    def test_init_with_all_ranks_true(self):
        config = ProfilerConfig(enable=True, all_ranks=True, tool="npu")
        tool_config = NPUToolConfig()
        profiler = DistProfiler(rank=0, config=config, tool_config=tool_config)
        self.assertTrue(profiler.check_this_rank())

    def test_init_with_ranks_list(self):
        config = ProfilerConfig(enable=True, ranks=[1, 2], tool="npu")
        tool_config = NPUToolConfig()
        profiler = DistProfiler(rank=1, config=config, tool_config=tool_config)
        self.assertTrue(profiler.check_this_rank())

    def test_init_with_rank_not_in_ranks(self):
        config = ProfilerConfig(enable=True, ranks=[1, 2], tool="npu")
        tool_config = NPUToolConfig()
        profiler = DistProfiler(rank=3, config=config, tool_config=tool_config)
        self.assertFalse(profiler.check_this_rank())


class TestNPUProfilerStart(unittest.TestCase):
    def setUp(self):
        NPUProfiler._define_count = 0
        NPUProfiler._active_prof = None
        self.config = ProfilerConfig(enable=True, ranks=[0], tool="npu")
        self.tool_config = NPUToolConfig(discrete=False)

    @patch("verl.utils.profiler.mstx_profile.get_npu_profiler")
    def test_start_when_enabled_and_this_rank(self, mock_get_profiler):
        profiler = DistProfiler(rank=0, config=self.config, tool_config=self.tool_config)
        profiler.start(role="worker", profile_step="1")
        self.assertTrue(profiler.check_this_step())
        self.assertEqual(NPUProfiler._define_count, 1)
        mock_get_profiler.assert_called_once()

    @patch("verl.utils.profiler.mstx_profile.get_npu_profiler")
    def test_start_when_not_this_rank(self, mock_get_profiler):
        profiler = DistProfiler(rank=1, config=self.config, tool_config=self.tool_config)
        profiler.start()
        self.assertFalse(profiler.check_this_step())
        self.assertEqual(NPUProfiler._define_count, 0)
        mock_get_profiler.assert_not_called()

    @patch("verl.utils.profiler.mstx_profile.get_npu_profiler")
    def test_start_discrete_mode_does_not_increase_count(self, mock_get_profiler):
        tool_config = NPUToolConfig(discrete=True)
        profiler = DistProfiler(rank=0, config=self.config, tool_config=tool_config)
        profiler.start()
        self.assertEqual(NPUProfiler._define_count, 0)
        mock_get_profiler.assert_not_called()

    @patch("verl.utils.profiler.mstx_profile.get_npu_profiler")
    def test_multiple_start_calls_do_not_increase_count(self, mock_get_profiler):
        profiler = DistProfiler(rank=0, config=self.config, tool_config=self.tool_config)
        profiler.start()
        profiler.start()
        self.assertEqual(NPUProfiler._define_count, 1)
        mock_get_profiler.assert_called_once()


class TestNPUProfilerStartStopInteraction(unittest.TestCase):
    def setUp(self):
        NPUProfiler._define_count = 0
        NPUProfiler._active_prof = None
        self.config = ProfilerConfig(enable=True, ranks=[0], tool="npu")
        self.tool_config = NPUToolConfig(discrete=False)

    @patch("verl.utils.profiler.mstx_profile.get_npu_profiler")
    def test_start_stop_cycle(self, mock_get_profiler):
        mock_profile_npu = MagicMock()
        mock_get_profiler.return_value = mock_profile_npu

        profiler = DistProfiler(rank=0, config=self.config, tool_config=self.tool_config)
        profiler.start()
        self.assertEqual(NPUProfiler._define_count, 1)
        self.assertEqual(mock_profile_npu.start.call_count, 1)
        profiler.stop()
        self.assertEqual(NPUProfiler._define_count, 0)
        mock_profile_npu.step.assert_not_called()
        self.assertEqual(mock_profile_npu.stop.call_count, 1)

    @patch("verl.utils.profiler.mstx_profile.get_npu_profiler")
    def test_multiple_instances_share_define_count(self, mock_get_profiler):
        mock_profile_npu = MagicMock()
        mock_get_profiler.return_value = mock_profile_npu

        profiler1 = DistProfiler(rank=0, config=self.config, tool_config=self.tool_config)
        profiler2 = DistProfiler(rank=0, config=self.config, tool_config=self.tool_config)
        profiler1.start()
        profiler2.start()
        self.assertEqual(NPUProfiler._define_count, 1)
        self.assertEqual(mock_profile_npu.start.call_count, 1)
        profiler1.stop()
        self.assertEqual(NPUProfiler._define_count, 0)


class TestNPUProfilerStep(unittest.TestCase):
    """Regression tests for the per-mini-batch ``step()`` hook.

    ``DistProfiler.step()`` delegates to ``self._impl.step()``. Because ``NPUProfiler``
    subclasses ``DistProfiler`` without running its ``__init__``, a missing ``step()``
    override used to resolve to the inherited ``DistProfiler.step`` and crash with
    ``AttributeError: 'NPUProfiler' object has no attribute '_enable'``.
    """

    def setUp(self):
        NPUProfiler._define_count = 0
        NPUProfiler._active_prof = None
        self.config = ProfilerConfig(enable=True, ranks=[0], tool="npu")
        self.tool_config = NPUToolConfig(discrete=False)

    def test_step_is_noop_and_does_not_raise(self):
        profiler = DistProfiler(rank=0, config=self.config, tool_config=self.tool_config)
        # Must be a clean no-op (no active profiler started) and must not raise.
        profiler.step()
        self.assertEqual(NPUProfiler._define_count, 0)

    @patch("verl.utils.profiler.mstx_profile.get_npu_profiler")
    def test_step_without_schedule_does_not_drive_backend(self, mock_get_profiler):
        mock_profile_npu = MagicMock()
        mock_get_profiler.return_value = mock_profile_npu

        profiler = DistProfiler(rank=0, config=self.config, tool_config=self.tool_config)
        profiler.start(role="worker")
        profiler.step()
        profiler.step()
        # Without schedule, continuous collection does not advance via step().
        mock_profile_npu.step.assert_not_called()
        profiler.stop()
        mock_profile_npu.step.assert_not_called()
        mock_profile_npu.stop.assert_called_once()


class TestNPUProfilerSchedule(unittest.TestCase):
    def setUp(self):
        NPUProfiler._define_count = 0
        NPUProfiler._active_prof = None
        self.config = ProfilerConfig(enable=True, ranks=[0], tool="npu", save_path="/tmp/test")

    @patch("verl.utils.profiler.mstx_profile.get_npu_profiler")
    def test_scheduled_profiler_steps_match_calls(self, mock_get_profiler):
        mock_profile_npu = MagicMock()
        mock_get_profiler.return_value = mock_profile_npu

        schedule_cfg = TorchProfilerScheduleConfig(wait=1, warmup=1, active=2, repeat=1)
        tool_config = NPUToolConfig(discrete=False, schedule=schedule_cfg)
        profiler = DistProfiler(rank=0, config=self.config, tool_config=tool_config)

        profiler.start(role="worker")
        self.assertIs(NPUProfiler._active_prof, mock_profile_npu)
        _, kwargs = mock_get_profiler.call_args
        self.assertEqual(
            kwargs["schedule"],
            {"skip_first": 0, "wait": 1, "warmup": 1, "active": 2, "repeat": 1},
        )

        # Each DistProfiler.step() advances the backend once when schedule is enabled.
        num_mini_batches = 5
        for _ in range(num_mini_batches):
            profiler.step()
        self.assertEqual(mock_profile_npu.step.call_count, num_mini_batches)

        profiler.stop()
        self.assertEqual(mock_profile_npu.step.call_count, num_mini_batches)
        mock_profile_npu.stop.assert_called_once()
        self.assertIsNone(NPUProfiler._active_prof)

    @patch("verl.utils.profiler.mstx_profile.get_npu_profiler")
    def test_inner_worker_step_advances_outer_started_profiler(self, mock_get_profiler):
        """Mirrors ActorRolloutRefWorker start/stop + TrainingWorker mini-batch step()."""
        mock_profile_npu = MagicMock()
        mock_get_profiler.return_value = mock_profile_npu

        schedule_cfg = TorchProfilerScheduleConfig(wait=0, warmup=0, active=2, repeat=1)
        tool_config = NPUToolConfig(discrete=False, schedule=schedule_cfg)
        outer = DistProfiler(rank=0, config=self.config, tool_config=tool_config)
        inner = DistProfiler(rank=0, config=self.config, tool_config=tool_config)

        outer.start(role="e2e")
        self.assertIs(NPUProfiler._active_prof, mock_profile_npu)

        # Inner instance never started its own profiler; step must use _active_prof.
        num_mini_batches = 3
        for _ in range(num_mini_batches):
            inner.step()
        self.assertEqual(mock_profile_npu.step.call_count, num_mini_batches)

        outer.stop()
        self.assertIsNone(NPUProfiler._active_prof)
        mock_profile_npu.stop.assert_called_once()

    @patch("verl.utils.profiler.mstx_profile.get_npu_profiler")
    def test_active_zero_disables_schedule_and_step(self, mock_get_profiler):
        mock_profile_npu = MagicMock()
        mock_get_profiler.return_value = mock_profile_npu

        schedule_cfg = TorchProfilerScheduleConfig(active=0)
        tool_config = NPUToolConfig(discrete=False, schedule=schedule_cfg)
        profiler = DistProfiler(rank=0, config=self.config, tool_config=tool_config)

        profiler.start()
        _, kwargs = mock_get_profiler.call_args
        self.assertIsNone(kwargs["schedule"])

        profiler.step()
        profiler.step()
        mock_profile_npu.step.assert_not_called()
        profiler.stop()
        mock_profile_npu.step.assert_not_called()


class TestNPUProfilerAnnotate(unittest.TestCase):
    def setUp(self):
        NPUProfiler._define_count = 0
        NPUProfiler._active_prof = None
        self.config = ProfilerConfig(enable=True, all_ranks=True, tool="npu")
        self.tool_config = NPUToolConfig(discrete=False)
        self.rank = 0

    def test_annotate_decorator_applied_correctly(self):
        mock_worker = MagicMock()
        mock_worker.profiler = DistProfiler(rank=self.rank, config=self.config, tool_config=self.tool_config)
        # Manually set private attribute for testing annotation in active step
        mock_worker.profiler._this_step = True

        mock_mark_range = "mocked_range_handle"

        with (
            patch("verl.utils.profiler.mstx_profile.mark_start_range") as mock_start_patch,
            patch("verl.utils.profiler.mstx_profile.mark_end_range") as mock_end_patch,
        ):
            mock_start_patch.return_value = mock_mark_range

            with patch("verl.utils.profiler.mstx_profile.get_npu_profiler") as mock_get_profiler:
                decorator = mock_worker.profiler.annotate(message="test")

                @decorator
                def test_func(self, *args, **kwargs):
                    return "result"

                result = test_func(mock_worker)

                self.assertEqual(result, "result")
                mock_start_patch.assert_called_once_with(message="test")
                mock_end_patch.assert_called_once_with(mock_mark_range)
                mock_get_profiler.assert_not_called()

    def test_annotate_when_profiler_disabled(self):
        disabled_config = ProfilerConfig(enable=False, tool="npu")
        mock_worker = MagicMock()
        mock_worker.profiler = DistProfiler(rank=self.rank, config=disabled_config, tool_config=self.tool_config)

        with (
            patch("verl.utils.profiler.mstx_profile.mark_start_range") as mock_start_patch,
            patch("verl.utils.profiler.mstx_profile.mark_end_range") as mock_end_patch,
            patch("verl.utils.profiler.mstx_profile.get_npu_profiler") as mock_get_profiler,
        ):
            decorator = mock_worker.profiler.annotate(message="test")

            @decorator
            def test_func(self, *args, **kwargs):
                return "result"

            result = test_func(mock_worker)

            self.assertEqual(result, "result")
            mock_start_patch.assert_not_called()
            mock_end_patch.assert_not_called()
            mock_get_profiler.assert_not_called()

    def test_annotate_when_this_step_disabled(self):
        mock_worker = MagicMock()
        mock_worker.profiler = DistProfiler(rank=self.rank, config=self.config, tool_config=self.tool_config)
        mock_worker.profiler._this_step = False

        with (
            patch("verl.utils.profiler.mstx_profile.mark_start_range") as mock_start_patch,
            patch("verl.utils.profiler.mstx_profile.mark_end_range") as mock_end_patch,
            patch("verl.utils.profiler.mstx_profile.get_npu_profiler") as mock_get_profiler,
        ):
            decorator = mock_worker.profiler.annotate(message="test")

            @decorator
            def test_func(self, *args, **kwargs):
                return "result"

            result = test_func(mock_worker)

            self.assertEqual(result, "result")
            mock_start_patch.assert_not_called()
            mock_end_patch.assert_not_called()
            mock_get_profiler.assert_not_called()

    def test_annotate_discrete_unscheduled_stage_ignores_schedule(self):
        discrete_tool_config = NPUToolConfig(
            discrete=True, schedule=TorchProfilerScheduleConfig(wait=1, warmup=1, active=2)
        )
        mock_worker = MagicMock()
        mock_worker.profiler = DistProfiler(rank=self.rank, config=self.config, tool_config=discrete_tool_config)
        mock_worker.profiler._this_step = True

        mock_mark_range = "mocked_range_handle"
        mock_profile_npu = MagicMock()

        with (
            patch("verl.utils.profiler.mstx_profile.mark_start_range") as mock_start_patch,
            patch("verl.utils.profiler.mstx_profile.mark_end_range") as mock_end_patch,
            patch("verl.utils.profiler.mstx_profile.get_npu_profiler") as mock_get_profiler,
        ):
            mock_start_patch.return_value = mock_mark_range
            mock_get_profiler.return_value = mock_profile_npu
            decorator = mock_worker.profiler.annotate(message="test", role="test_role")

            @decorator
            def test_func(self, *args, **kwargs):
                return "result"

            result = test_func(mock_worker)

            self.assertEqual(result, "result")
            mock_start_patch.assert_called_once_with(message="test")
            mock_end_patch.assert_called_once_with(mock_mark_range)
            mock_get_profiler.assert_called_once_with(
                contents=mock_worker.profiler._impl.profile_contents,
                profile_level=mock_worker.profiler._impl.profile_level,
                profile_save_path=mock_worker.profiler._impl.profile_save_path,
                analysis=mock_worker.profiler._impl.analysis,
                schedule=None,
                role="test_role",
            )
            mock_profile_npu.start.assert_called_once()
            mock_profile_npu.step.assert_not_called()
            mock_profile_npu.stop.assert_called_once()

    def test_annotate_discrete_with_schedule_steps_during_func(self):
        schedule_cfg = TorchProfilerScheduleConfig(wait=0, warmup=0, active=2, repeat=1)
        discrete_tool_config = NPUToolConfig(discrete=True, schedule=schedule_cfg)
        # Outer worker owns annotate (start/stop); inner worker issues mini-batch step().
        outer = DistProfiler(rank=self.rank, config=self.config, tool_config=discrete_tool_config)
        inner = DistProfiler(rank=self.rank, config=self.config, tool_config=discrete_tool_config)
        mock_worker = MagicMock()
        mock_worker.profiler = outer
        mock_worker.inner_profiler = inner
        mock_worker.profiler._this_step = True

        mock_mark_range = "mocked_range_handle"
        mock_profile_npu = MagicMock()

        with (
            patch("verl.utils.profiler.mstx_profile.mark_start_range") as mock_start_patch,
            patch("verl.utils.profiler.mstx_profile.mark_end_range"),
            patch("verl.utils.profiler.mstx_profile.get_npu_profiler") as mock_get_profiler,
        ):
            mock_start_patch.return_value = mock_mark_range
            mock_get_profiler.return_value = mock_profile_npu
            decorator = mock_worker.profiler.annotate(message="test", role="actor_update", scheduled=True)

            @decorator
            def test_func(self, *args, **kwargs):
                # Mimic TrainingWorker.train_mini_batch stepping via the inner profiler.
                self.inner_profiler.step()
                self.inner_profiler.step()
                self.inner_profiler.step()
                return "result"

            result = test_func(mock_worker)

            self.assertEqual(result, "result")
            _, kwargs = mock_get_profiler.call_args
            self.assertEqual(
                kwargs["schedule"],
                {"skip_first": 0, "wait": 0, "warmup": 0, "active": 2, "repeat": 1},
            )
            self.assertEqual(mock_profile_npu.step.call_count, 3)
            mock_profile_npu.start.assert_called_once()
            mock_profile_npu.stop.assert_called_once()
            self.assertIsNone(NPUProfiler._active_prof)

    def test_annotate_with_default_message(self):
        mock_worker = MagicMock()
        mock_worker.profiler = DistProfiler(rank=self.rank, config=self.config, tool_config=self.tool_config)
        mock_worker.profiler._this_step = True

        mock_mark_range = "mocked_range_handle"
        with (
            patch("verl.utils.profiler.mstx_profile.mark_start_range") as mock_start_patch,
            patch("verl.utils.profiler.mstx_profile.mark_end_range") as mock_end_patch,
        ):
            mock_start_patch.return_value = mock_mark_range
            decorator = mock_worker.profiler.annotate()

            @decorator
            def test_func(self, *args, **kwargs):
                return "result"

            test_func(mock_worker)

            mock_start_patch.assert_called_once_with(message="test_func")
            mock_end_patch.assert_called_once_with(mock_mark_range)


class _MicroBatchEngine:
    def __init__(self, strategy="fsdp"):
        self.engine_config = SimpleNamespace(strategy=strategy)

    @emits_micro_batch_events
    def forward_backward_batch(self, num_micro_batches=1):
        for _ in range(num_micro_batches):
            step_micro_batch()
        return num_micro_batches


class TestNPUMicroBatchSchedule(unittest.TestCase):
    """Exercise the real NPU wrapper and dispatcher with only native collection mocked."""

    def setUp(self):
        self.engine = _MicroBatchEngine()
        self.config = ProfilerConfig(enable=True, tool="npu", ranks=[0])
        self.tool = NPUToolConfig(schedule=NPUProfilerScheduleConfig(step_unit="micro_batch", active=2))
        self.native = MagicMock(spec=["start", "stop", "step"])
        patches = [
            patch.object(NPUProfiler, "_define_count", 0),
            patch.object(NPUProfiler, "_active_prof", None),
            patch("verl.utils.profiler.mstx_profile.mark_start_range", autospec=True),
            patch("verl.utils.profiler.mstx_profile.mark_end_range", autospec=True),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        factory = patch("verl.utils.profiler.mstx_profile.get_npu_profiler", autospec=True, return_value=self.native)
        self.factory = factory.start()
        self.addCleanup(factory.stop)

    def test_npu_config_defaults_and_validation(self):
        default = NPUProfilerScheduleConfig()
        self.assertEqual(default.step_unit, "mini_batch")
        self.assertFalse(default.enabled)
        self.assertFalse(hasattr(TorchProfilerScheduleConfig(), "step_unit"))
        for unit in ("mini_batch", "micro_batch"):
            for active in (0, 1):
                with self.subTest(unit=unit, active=active):
                    schedule = NPUProfilerScheduleConfig(step_unit=unit, active=active)
                    self.assertEqual(schedule.enabled, active > 0)
        with self.assertRaisesRegex(AssertionError, "Unsupported profiler step_unit"):
            NPUProfilerScheduleConfig(step_unit="batch")
        with self.assertRaisesRegex(AssertionError, "wait must be >= 0"):
            NPUProfilerScheduleConfig(wait=-1)

    def test_yaml_configs_resolve_npu_schedule_only(self):
        root = Path(__file__).resolve().parents[2] / "verl/trainer/config"
        for relative in ("actor/actor.yaml", "critic/critic.yaml", "profiler/profiler.yaml"):
            with self.subTest(config=relative):
                config = OmegaConf.load(root / relative)
                tools = config.get("profiler", config).tool_config
                tools.npu.schedule.step_unit = "micro_batch"
                tools.npu.schedule.active = 2
                npu = omega_conf_to_dataclass(tools.npu)
                self.assertIsInstance(npu.schedule, NPUProfilerScheduleConfig)
                self.assertEqual(npu.schedule.step_unit, "micro_batch")
                self.assertTrue(npu.schedule.enabled)
                torch_tool = omega_conf_to_dataclass(tools.torch)
                self.assertIs(type(torch_tool.schedule), TorchProfilerScheduleConfig)
                self.assertFalse(hasattr(torch_tool.schedule, "step_unit"))

    def test_selected_unit_advances_outer_profiler_across_mini_batches(self):
        # Like #8687: outer owns start/stop; inner never starts its own profiler.
        for discrete in (False, True):
            for unit, counts in (("mini_batch", [1, 2]), ("micro_batch", [3, 6])):
                with self.subTest(discrete=discrete, unit=unit):
                    self.native.reset_mock()
                    self.factory.reset_mock()
                    tool = NPUToolConfig(
                        discrete=discrete,
                        schedule=NPUProfilerScheduleConfig(
                            skip_first=1, wait=1, warmup=1, active=2, repeat=1, step_unit=unit
                        ),
                    )
                    outer = DistProfiler(rank=0, config=self.config, tool_config=tool)
                    inner = DistProfiler(rank=0, config=self.config, tool_config=tool)
                    with inner.micro_batch_context(self.engine):
                        step_micro_batch()
                    self.native.step.assert_not_called()

                    @DistProfiler.annotate(role="actor_update", scheduled=True)
                    def update(worker, inner, counts):
                        for expected in counts:
                            # Each train_batch enters/exits a new context; the counter persists.
                            with inner.micro_batch_context(self.engine):
                                self.assertEqual(self.engine.forward_backward_batch(3), 3)
                            inner.step()
                            self.assertEqual(self.native.step.call_count, expected)
                        return "done"

                    outer.start()
                    try:
                        self.assertFalse(inner.check_this_step())
                        self.assertEqual(update(SimpleNamespace(profiler=outer), inner, counts), "done")
                        self.factory.assert_called_once()
                        self.assertEqual(
                            self.factory.call_args.kwargs["schedule"],
                            {"skip_first": 1, "wait": 1, "warmup": 1, "active": 2, "repeat": 1},
                        )
                    finally:
                        outer.stop()
                    with inner.micro_batch_context(self.engine):
                        step_micro_batch()
                    inner.step()
                    self.assertEqual(self.native.step.call_count, counts[-1])
                    self.native.start.assert_called_once_with()
                    self.native.stop.assert_called_once_with()
                    self.assertIsNone(NPUProfiler._active_prof)
                    self.assertEqual(NPUProfiler._define_count, 0)

    def test_micro_context_is_opt_in_and_legacy_schedule_still_steps(self):
        cases = [
            (True, "npu", NPUToolConfig(), 0),
            (True, "npu", NPUToolConfig(schedule=NPUProfilerScheduleConfig(active=1)), 1),
            (True, "npu", NPUToolConfig(schedule=TorchProfilerScheduleConfig(active=1)), 1),
            (True, "npu", NPUToolConfig(schedule=NPUProfilerScheduleConfig(step_unit="micro_batch", active=0)), 0),
            (False, "npu", self.tool, 0),
            (True, None, self.tool, 0),
            (True, "torch", TorchProfilerToolConfig(schedule=TorchProfilerScheduleConfig(active=1)), 0),
        ]
        with patch.object(NPUProfiler, "_active_prof", self.native):
            for enable, tool, tool_config, expected in cases:
                with self.subTest(enable=enable, tool=tool, schedule=tool_config.schedule):
                    self.native.reset_mock()
                    profiler = DistProfiler(
                        rank=0, config=ProfilerConfig(enable=enable, tool=tool), tool_config=tool_config
                    )
                    # Unsupported engines must remain usable unless NPU micro mode is opted in.
                    with profiler.micro_batch_context(object()):
                        step_micro_batch()
                    profiler.step()
                    self.assertEqual(self.native.step.call_count, expected)
        self.factory.assert_not_called()

    def test_micro_context_respects_rank_selection_and_checks_engine(self):
        with patch.object(NPUProfiler, "_active_prof", self.native):
            for ranks, all_ranks, expected in (([], False, 0), ([0], False, 0), ([1], False, 1), ([], True, 1)):
                with self.subTest(ranks=ranks, all_ranks=all_ranks):
                    self.native.reset_mock()
                    profiler = DistProfiler(
                        rank=1,
                        config=ProfilerConfig(enable=True, tool="npu", ranks=ranks, all_ranks=all_ranks),
                        tool_config=self.tool,
                    )
                    with profiler.micro_batch_context(self.engine):
                        step_micro_batch()
                    profiler.step()
                    step_micro_batch()
                    self.assertEqual(self.native.step.call_count, expected)
                    with self.assertRaisesRegex(
                        NotImplementedError, "Use schedule.step_unit=mini_batch or schedule.active=0"
                    ):
                        engine = SimpleNamespace(
                            engine_config=SimpleNamespace(strategy="fsdp"), forward_backward_batch=lambda: None
                        )
                        with profiler.micro_batch_context(engine):
                            self.fail("unsupported engine entered training")

    def test_micro_context_checks_method_capability_independently_of_strategy(self):
        profiler = DistProfiler(rank=0, config=self.config, tool_config=self.tool)
        with patch.object(NPUProfiler, "_active_prof", self.native):
            for strategy in (
                "fsdp",
                "fsdp2",
                "fsdp_turbo",
                "torchtitan",
                "veomni",
                "megatron",
                "automodel",
                "unknown",
                None,
            ):
                for marked in (True, False):
                    with self.subTest(strategy=strategy, marked=marked):
                        self.native.reset_mock()
                        engine = _MicroBatchEngine(strategy)
                        if not marked:
                            engine.forward_backward_batch = lambda: None
                        if marked:
                            with profiler.micro_batch_context(engine):
                                self.assertEqual(engine.forward_backward_batch(2), 2)
                            profiler.step()
                            step_micro_batch()
                            self.assertEqual(self.native.step.call_count, 2)
                        else:
                            with self.assertRaisesRegex(NotImplementedError, f"strategy={strategy!r}"):
                                with profiler.micro_batch_context(engine):
                                    self.fail("unmarked method entered training")
                            step_micro_batch()
                            self.native.step.assert_not_called()
            engine = SimpleNamespace(forward_backward_batch=self.engine.forward_backward_batch)
            self.native.reset_mock()
            with profiler.micro_batch_context(engine):
                self.assertEqual(engine.forward_backward_batch(), 1)
            self.native.step.assert_called_once_with()
            for engine in (object(), SimpleNamespace(engine_config=None), SimpleNamespace(engine_config=object())):
                with self.subTest(engine=engine):
                    self.native.reset_mock()
                    with self.assertRaisesRegex(NotImplementedError, "strategy=None"):
                        with profiler.micro_batch_context(engine):
                            self.fail("engine without a training method entered training")
                    step_micro_batch()
                    self.native.step.assert_not_called()
        self.factory.assert_not_called()

    def test_micro_context_checks_inherited_and_overridden_training_methods(self):
        class InheritedEngine(_MicroBatchEngine):
            pass

        class OverrideEngine(_MicroBatchEngine):
            def forward_backward_batch(self, num_micro_batches=1):
                return num_micro_batches

        class MarkedOverrideEngine(_MicroBatchEngine):
            @emits_micro_batch_events
            def forward_backward_batch(self, num_micro_batches=1):
                return super().forward_backward_batch(num_micro_batches)

        profiler = DistProfiler(rank=0, config=self.config, tool_config=self.tool)
        with patch.object(NPUProfiler, "_active_prof", self.native):
            for engine_type, supported in (
                (InheritedEngine, True),
                (OverrideEngine, False),
                (MarkedOverrideEngine, True),
            ):
                with self.subTest(engine=engine_type.__name__):
                    self.native.reset_mock()
                    engine = engine_type()
                    if supported:
                        for num_micro_batches in (2, 3):
                            with profiler.micro_batch_context(engine):
                                self.assertEqual(engine.forward_backward_batch(num_micro_batches), num_micro_batches)
                            profiler.step()
                        step_micro_batch()
                        self.assertEqual(self.native.step.call_count, 5)
                    else:
                        with self.assertRaisesRegex(NotImplementedError, "forward_backward_batch does not declare"):
                            with profiler.micro_batch_context(engine):
                                self.fail("unmarked override inherited the parent capability")
                        step_micro_batch()
                        self.native.step.assert_not_called()
        self.factory.assert_not_called()

    def test_emits_micro_batch_events_preserves_callable_without_emitting_steps(self):
        calls = []

        def training_method(num_micro_batches=1):
            calls.append(num_micro_batches)
            return num_micro_batches

        marked = emits_micro_batch_events(training_method)
        self.assertIs(marked, training_method)
        profiler = DistProfiler(rank=0, config=self.config, tool_config=self.tool)
        engine = SimpleNamespace(forward_backward_batch=marked)
        with patch.object(NPUProfiler, "_active_prof", self.native):
            with profiler.micro_batch_context(engine):
                self.assertEqual(engine.forward_backward_batch(3), 3)
            self.native.step.assert_not_called()
        self.assertEqual(calls, [3])
        self.factory.assert_not_called()

    def test_nested_context_and_exception_restore_previous_profiler(self):
        profiler = DistProfiler(rank=0, config=self.config, tool_config=self.tool)
        disabled = DistProfiler(rank=0)
        profiler.start()
        try:
            with profiler.micro_batch_context(self.engine):
                step_micro_batch()
                with self.assertRaisesRegex(ValueError, "training failed"):
                    with disabled.micro_batch_context(object()):
                        step_micro_batch()
                        raise ValueError("training failed")
                self.assertEqual(self.native.step.call_count, 1)
                with profiler.micro_batch_context(self.engine):
                    step_micro_batch()
                step_micro_batch()
            step_micro_batch()
            self.assertEqual(self.native.step.call_count, 3)
            with self.assertRaisesRegex(ValueError, "training failed"):
                with profiler.micro_batch_context(self.engine):
                    raise ValueError("training failed")
            step_micro_batch()
            self.assertEqual(self.native.step.call_count, 3)
        finally:
            profiler.stop()

    def test_context_isolated_between_async_tasks(self):
        profiler = DistProfiler(rank=0, config=self.config, tool_config=self.tool)
        disabled = DistProfiler(rank=0)

        async def run():
            selected_entered = asyncio.Event()
            disabled_entered = asyncio.Event()
            selected_finished = asyncio.Event()

            async def selected():
                with profiler.micro_batch_context(self.engine):
                    selected_entered.set()
                    await disabled_entered.wait()
                    step_micro_batch()
                selected_finished.set()

            async def unselected():
                await selected_entered.wait()
                with disabled.micro_batch_context(object()):
                    disabled_entered.set()
                    await selected_finished.wait()
                    step_micro_batch()

            await asyncio.gather(selected(), unselected())

        profiler.start()
        try:
            asyncio.run(run())
            step_micro_batch()
            self.native.step.assert_called_once_with()
        finally:
            profiler.stop()

    def test_discrete_unscheduled_stage_ignores_micro_notifications(self):
        tool = NPUToolConfig(discrete=True, schedule=self.tool.schedule)
        profiler = DistProfiler(rank=0, config=self.config, tool_config=tool)

        @DistProfiler.annotate(role="train_batch")
        def train(worker):
            with profiler.micro_batch_context(self.engine):
                step_micro_batch()
                step_micro_batch()
            profiler.step()
            return "done"

        profiler.start()
        try:
            self.assertEqual(train(SimpleNamespace(profiler=profiler)), "done")
            self.assertIsNone(self.factory.call_args.kwargs["schedule"])
            self.native.step.assert_not_called()
            self.native.start.assert_called_once_with()
            self.native.stop.assert_called_once_with()
            self.assertIsNone(NPUProfiler._active_prof)
        finally:
            profiler.stop()

    def test_discrete_critic_ignores_micro_schedule_for_unsupported_engines(self):
        tool = NPUToolConfig(discrete=True, schedule=self.tool.schedule)
        for rank in (0, 1):
            for strategy in ("megatron", "mindspeed", "automodel"):
                with self.subTest(rank=rank, strategy=strategy):
                    self.native.reset_mock()
                    self.factory.reset_mock()
                    profiler = DistProfiler(rank=rank, config=self.config, tool_config=tool)
                    engine = SimpleNamespace(
                        engine_config=SimpleNamespace(strategy=strategy),
                        model_config=SimpleNamespace(model_type="value_model"),
                    )

                    @DistProfiler.annotate(role="train_batch")
                    def train(worker, engine):
                        with worker.profiler.micro_batch_context(engine):
                            step_micro_batch()
                        worker.profiler.step()
                        return "done"

                    profiler.start()
                    try:
                        self.assertEqual(train(SimpleNamespace(profiler=profiler), engine), "done")
                        self.native.step.assert_not_called()
                        if rank == 0:
                            self.factory.assert_called_once()
                            self.assertIsNone(self.factory.call_args.kwargs["schedule"])
                            self.native.start.assert_called_once_with()
                            self.native.stop.assert_called_once_with()
                        else:
                            self.factory.assert_not_called()
                        self.assertIsNone(NPUProfiler._active_prof)
                    finally:
                        profiler.stop()

    def test_unsupported_micro_schedule_still_rejects_other_training_modes(self):
        for rank in (0, 1):
            for discrete, model_type in ((False, "value_model"), (True, "language_model"), (True, None)):
                with self.subTest(rank=rank, discrete=discrete, model_type=model_type):
                    profiler = DistProfiler(
                        rank=rank,
                        config=self.config,
                        tool_config=NPUToolConfig(discrete=discrete, schedule=self.tool.schedule),
                    )
                    engine = SimpleNamespace(
                        engine_config=SimpleNamespace(strategy="megatron"),
                        model_config=SimpleNamespace(model_type=model_type),
                    )
                    with self.assertRaisesRegex(NotImplementedError, "strategy='megatron'"):
                        with profiler.micro_batch_context(engine):
                            self.fail("unsupported schedule entered training")
                    step_micro_batch()
                    self.native.step.assert_not_called()
        self.factory.assert_not_called()

    def test_discrete_stage_failure_stops_profiler_and_clears_context(self):
        tool = NPUToolConfig(discrete=True, schedule=self.tool.schedule)
        profiler = DistProfiler(rank=0, config=self.config, tool_config=tool)

        @DistProfiler.annotate(role="actor_update", scheduled=True)
        def train(worker):
            with profiler.micro_batch_context(self.engine):
                step_micro_batch()
                raise ValueError("backward failed")

        profiler.start()
        try:
            with self.assertRaisesRegex(ValueError, "backward failed"):
                train(SimpleNamespace(profiler=profiler))
            step_micro_batch()
            self.native.step.assert_called_once_with()
            self.native.stop.assert_called_once_with()
            self.assertIsNone(NPUProfiler._active_prof)
        finally:
            profiler.stop()


if __name__ == "__main__":
    unittest.main()
