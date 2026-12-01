# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""CPU regressions for the opt-in counter, using production profiler classes."""

import asyncio
import gzip
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from verl.utils.profiler.config import ProfilerConfig, TorchProfilerScheduleConfig, TorchProfilerToolConfig
from verl.utils.profiler.profile import DistProfiler
from verl.utils.profiler.torch_profile import Profiler


class TestMicroBatchProfiler:
    @staticmethod
    def make_profiler(save_path, *, unit="mini_batch", active=1, discrete=False, enable=True, rank=0):
        schedule = TorchProfilerScheduleConfig(step_unit=unit, wait=1, warmup=1, active=active, repeat=1)
        return DistProfiler(
            rank=rank,
            config=ProfilerConfig(tool="torch", enable=enable, ranks=[0], save_path=str(save_path)),
            tool_config=TorchProfilerToolConfig(contents=["cpu"], discrete=discrete, schedule=schedule),
        )

    def test_config_requires_explicit_opt_in(self):
        assert not TorchProfilerScheduleConfig().enabled
        assert TorchProfilerScheduleConfig(active=1).step_unit == "mini_batch"
        assert not TorchProfilerScheduleConfig(active=1).micro_batch_enabled
        assert not TorchProfilerScheduleConfig(step_unit="micro_batch").micro_batch_enabled
        assert TorchProfilerScheduleConfig(step_unit="micro_batch", active=1).micro_batch_enabled
        legacy = TorchProfilerScheduleConfig("", 3, 2, 1, 4, 5, "custom")
        assert (legacy.skip_first, legacy.wait, legacy.warmup, legacy.active, legacy.repeat) == (3, 2, 1, 4, 5)
        assert legacy.name == "custom" and legacy.step_unit == "mini_batch"
        with pytest.raises(AssertionError, match="step_unit"):
            TorchProfilerScheduleConfig(step_unit="micro")

    @pytest.mark.parametrize(
        "unit,active,enable,forward_only,bind",
        [
            ("mini_batch", 1, True, False, False),
            ("micro_batch", 0, True, False, False),
            ("micro_batch", 1, False, False, False),
            ("micro_batch", 1, True, True, False),
            ("micro_batch", 1, True, False, True),
        ],
    )
    def test_engine_binding_is_opt_in(self, tmp_path, unit, active, enable, forward_only, bind):
        profiler = self.make_profiler(tmp_path, unit=unit, active=active, enable=enable)
        engine = SimpleNamespace(supports_micro_batch_callback=False)
        if bind:
            with pytest.raises(NotImplementedError, match="step_unit=mini_batch"):
                profiler.bind_micro_batch_callback(engine)
        else:
            profiler.bind_micro_batch_callback(engine, forward_only=forward_only)

    @pytest.mark.parametrize("rank,expected", [(0, 2), (1, 0)])
    def test_bound_callback_does_not_double_count_or_bypass_rank(self, tmp_path, rank, expected):
        profiler = self.make_profiler(tmp_path, unit="micro_batch", rank=rank)
        engine = SimpleNamespace(supports_micro_batch_callback=True, set_micro_batch_callback=Mock())
        profiler.bind_micro_batch_callback(engine)
        callback = engine.set_micro_batch_callback.call_args.args[0]
        native = Mock(spec=["step"])
        with patch.object(Profiler, "_active_prof", native):
            callback()
            callback()
            profiler.step()  # Existing PPO/SFT boundary must not count a third micro-batch.
        assert native.step.call_count == expected

    @pytest.mark.parametrize("discrete", [False, True])
    @pytest.mark.parametrize("unit,expected", [("mini_batch", {4, 5}), ("micro_batch", {2})])
    def test_native_trace_selects_the_requested_unit(self, tmp_path, discrete, unit, expected):
        profiler = self.make_profiler(tmp_path, unit=unit, discrete=discrete)

        class Worker:
            @DistProfiler.annotate(role="actor_update", scheduled=True)
            def update(self):
                for mini_batch in range(3):
                    for micro_batch in range(2):
                        with torch.profiler.record_function(f"sample_{mini_batch * 2 + micro_batch}"):
                            torch.ones(2).sum()
                        self.profiler.step(step_unit="micro_batch")
                    self.profiler.step()

        worker = Worker()
        worker.profiler = profiler
        profiler.start()
        try:
            worker.update()
        finally:
            profiler.stop(run_command=False)
        traces = list(tmp_path.glob("*.json.gz"))
        assert len(traces) == 1
        with gzip.open(traces[0], "rt") as stream:
            events = json.load(stream)["traceEvents"]
        samples = {int(e["name"].removeprefix("sample_")) for e in events if e["name"].startswith("sample_")}
        assert samples == expected
        if discrete:
            assert ("_micro2" if unit == "micro_batch" else "_mb2") in traces[0].name

    @pytest.mark.parametrize("unit,expected_factories", [("mini_batch", 0), ("micro_batch", 1)])
    def test_training_scope_is_micro_only_and_cleans_up_on_cancellation(self, tmp_path, unit, expected_factories):
        profiler = self.make_profiler(tmp_path, unit=unit, discrete=True)

        class Worker:
            @DistProfiler.annotate(role="train_mini_batch", scheduled="micro_batch", schedule_only=True)
            async def update(self):
                await self.train()

            @DistProfiler.annotate(role="train_batch", scheduled="micro_batch", schedule_only=True)
            async def train(self):
                await asyncio.sleep(0)
                self.profiler.step(step_unit="micro_batch")
                raise asyncio.CancelledError

        worker = Worker()
        worker.profiler = profiler
        with patch("verl.utils.profiler.torch_profile.get_torch_profiler") as factory:
            profiler.start()
            try:
                with pytest.raises(asyncio.CancelledError):
                    asyncio.run(worker.update())
            finally:
                profiler.stop(run_command=False)
            assert factory.call_count == expected_factories
            if expected_factories:
                factory.return_value.step.assert_called_once()
                factory.return_value.stop.assert_called_once()
        assert Profiler._active_prof is None
