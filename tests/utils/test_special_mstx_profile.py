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

import unittest
from unittest.mock import MagicMock, patch

from verl.utils.profiler.config import NPUToolConfig, ProfilerConfig, TorchProfilerScheduleConfig
from verl.utils.profiler.mstx_profile import NPUProfiler
from verl.utils.profiler.profile import DistProfiler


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
    def test_micro_batch_unit_preserves_default_mini_batch_steps(self, mock_get_profiler):
        for unit, expected in (("mini_batch", 1), ("micro_batch", 2)):
            with self.subTest(unit=unit):
                mock_get_profiler.reset_mock()
                tool = NPUToolConfig(discrete=False, schedule=TorchProfilerScheduleConfig(step_unit=unit, active=1))
                profiler = DistProfiler(rank=0, config=self.config, tool_config=tool)
                profiler.start()
                try:
                    profiler.step(step_unit="micro_batch")
                    profiler.step(step_unit="micro_batch")
                    profiler.step()
                    self.assertEqual(mock_get_profiler.return_value.step.call_count, expected)
                    self.assertNotIn("step_unit", mock_get_profiler.call_args.kwargs["schedule"])
                finally:
                    profiler.stop()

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


if __name__ == "__main__":
    unittest.main()
