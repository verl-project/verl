# Copyright 2026 Individual Contributor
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

import runpy
import sys
from unittest.mock import MagicMock

import pytest

from verl.checkpoint_engine import NIXLCheckpointEngine
from verl.checkpoint_engine.base import CheckpointEngineRegistry


@pytest.fixture
def nixl_engine(monkeypatch):
    if NIXLCheckpointEngine is not None:
        return NIXLCheckpointEngine

    # Only topology is needed. Don't cache a stub-backed engine or register it for other tests.
    for name in ("cupy", "nixl", "nixl._api", "nixl._bindings"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.setattr(CheckpointEngineRegistry, "_registry", {})
    return runpy.run_module("verl.checkpoint_engine.nixl_checkpoint_engine")["NIXLCheckpointEngine"]


@pytest.mark.parametrize("num_trainers,num_rollouts", [(1, 1), (2, 1), (1, 2), (2, 6)])
def test_nixl_topology(nixl_engine, num_trainers, num_rollouts):
    trainers = [f"trainer{i}" for i in range(num_trainers)]
    rollouts = [f"rollout{i}" for i in range(num_rollouts)]
    actor, rollout = nixl_engine.build_topology(num_trainers, num_rollouts, trainers + rollouts)

    # Only trainer 0 sends weights. Each rollout forwards to its successor, except the last.
    assert actor["prev_agent_metadata"] == [None] * num_trainers
    assert actor["next_agent_metadata"] == [rollouts[0]] + [None] * (num_trainers - 1)
    assert rollout["prev_agent_metadata"] == [trainers[0]] + rollouts[:-1]
    assert rollout["next_agent_metadata"] == rollouts[1:] + [None]
