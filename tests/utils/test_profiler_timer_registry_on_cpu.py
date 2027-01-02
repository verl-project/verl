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
"""Regression tests for codetiming's class-level Timer.timers registry (issue #9653)."""

import pytest
from codetiming import Timer

from verl.utils.profiler.performance import marked_timer, simple_timer


@pytest.fixture(autouse=True)
def clear_codetiming_registry():
    """Keep codetiming's process-wide registry isolated between tests."""
    Timer.timers.clear()
    yield
    Timer.timers.clear()


def _registry_is_empty() -> bool:
    return len(Timer.timers) == 0


def test_simple_timer_records_timing_without_registry_entries():
    timing = {}
    with simple_timer("generate_sequences", timing):
        pass

    assert "generate_sequences" in timing
    assert timing["generate_sequences"] >= 0
    assert _registry_is_empty()


def test_marked_timer_records_timing_without_registry_entries():
    timing = {}
    with marked_timer("compute_score", timing):
        pass

    assert "compute_score" in timing
    assert timing["compute_score"] >= 0
    assert _registry_is_empty()


def test_repeated_timed_calls_do_not_grow_registry():
    timing = {}
    for _ in range(100):
        with simple_timer("generate_sequences", timing):
            pass
        with marked_timer("compute_score", timing):
            pass

    assert set(timing) == {"generate_sequences", "compute_score"}
    assert timing["generate_sequences"] >= 0
    assert timing["compute_score"] >= 0
    assert _registry_is_empty()
