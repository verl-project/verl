# Copyright 2026 Individual Contributor: Frank1E666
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

"""Exercise real marked_timer contexts with CPU-only marker API replacements."""

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import verl.utils.profiler as profiler_pkg
from verl.utils.profiler import nvtx_profile


@pytest.fixture(params=["nvtx", "mstx"])
def marker_backend(request, monkeypatch):
    events = []

    def start_range(message, **kwargs):
        range_id = object()
        events.append(("start", message, range_id))
        return range_id

    def end_range(range_id):
        events.append(("end", range_id))

    if request.param == "nvtx":
        backend = nvtx_profile
        monkeypatch.setattr(backend.nvtx, "start_range", start_range)
        monkeypatch.setattr(backend.nvtx, "end_range", end_range)
    else:
        # Load the real backend without installing the NPU runtime. Only its hardware
        # dependency is replaced; its marked_timer and shared _timer run unchanged.
        npu = ModuleType("torch_npu.npu")
        npu.mstx = SimpleNamespace(range_start=start_range, range_end=end_range)
        torch_npu = ModuleType("torch_npu")
        torch_npu.npu = npu
        spec = importlib.util.spec_from_file_location(
            "verl.utils.profiler.mstx_profile", Path(profiler_pkg.__file__).with_name("mstx_profile.py")
        )
        backend = importlib.util.module_from_spec(spec)
        # Do not register the loaded backend or leave fake hardware modules behind,
        # so other tests in the same process keep their normal platform detection.
        with monkeypatch.context() as imports:
            imports.setitem(sys.modules, "torch_npu", torch_npu)
            imports.setitem(sys.modules, "torch_npu.npu", npu)
            spec.loader.exec_module(backend)

    return backend, events


def test_marked_timer_records_elapsed_time_and_closes_range(marker_backend):
    backend, events = marker_backend
    timing = {}

    with backend.marked_timer("gen", timing):
        assert len(events) == 1

    range_id = events[0][2]
    assert events == [("start", "gen", range_id), ("end", range_id)]
    assert timing["gen"] >= 0


def test_marked_timer_closes_range_without_swallowing_error(marker_backend):
    backend, events = marker_backend
    timing = {}
    error = RuntimeError("rollout failed")

    with pytest.raises(RuntimeError) as raised:
        with backend.marked_timer("gen", timing):
            raise error

    assert raised.value is error
    range_id = events[0][2]
    assert events == [("start", "gen", range_id), ("end", range_id)]
    # Preserve the existing timing contract: failed stages do not add a duration.
    assert timing == {}


def test_nested_marked_timer_keeps_outer_range_open_after_inner_error(marker_backend):
    backend, events = marker_backend
    timing = {}

    with backend.marked_timer("step", timing):
        outer_id = events[0][2]
        with pytest.raises(RuntimeError, match="rollout failed"):
            with backend.marked_timer("gen", timing):
                inner_id = events[1][2]
                raise RuntimeError("rollout failed")
        assert events == [("start", "step", outer_id), ("start", "gen", inner_id), ("end", inner_id)]

    assert events[-1] == ("end", outer_id)
    assert len(events) == 4
    assert set(timing) == {"step"}


def test_cancelled_task_closes_nested_marked_timers(marker_backend):
    backend, events = marker_backend
    timing = {}

    async def run_and_cancel():
        entered = asyncio.Event()

        async def rollout():
            with backend.marked_timer("step", timing), backend.marked_timer("gen", timing):
                entered.set()
                await asyncio.Future()

        task = asyncio.create_task(rollout())
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert len(events) == 2
        task.cancel("cancel rollout")
        with pytest.raises(asyncio.CancelledError, match="cancel rollout"):
            await task
        assert task.cancelled()

    asyncio.run(run_and_cancel())

    outer_id, inner_id = events[0][2], events[1][2]
    assert events == [
        ("start", "step", outer_id),
        ("start", "gen", inner_id),
        ("end", inner_id),
        ("end", outer_id),
    ]
    assert timing == {}
