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

import math
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from verl.trainer.ppo.learning_signal import NoLearningSignalError, NoLearningSignalMonitor

CONFIG_DIR = Path(__file__).resolve().parents[3] / "verl" / "trainer" / "config"


def _monitor(warmup_steps=2, max_consecutive_dead_steps=3):
    return NoLearningSignalMonitor(
        warmup_steps=warmup_steps, grad_eps=1e-9, max_consecutive_dead_steps=max_consecutive_dead_steps
    )


def _observe_all(monitor, norms_by_step):
    """Observe each step and return the steps at which the monitor reported an error."""
    return [step for step, grad_norm in norms_by_step if monitor.observe(step, grad_norm) is not None]


def test_fails_after_consecutive_dead_steps_past_warmup():
    monitor = _monitor()
    for step in range(1, 5):
        assert monitor.observe(step, {"actor/grad_norm": 0.0}) is None

    error = monitor.observe(5, {"actor/grad_norm": np.float32(0.0)})
    assert isinstance(error, NoLearningSignalError)
    assert "for 3 consecutive steps (3-5)" in str(error)


def test_warmup_steps_never_count():
    monitor = _monitor(warmup_steps=10)
    assert _observe_all(monitor, [(step, {"actor/grad_norm": 0.0}) for step in range(1, 11)]) == []


def test_a_step_with_signal_resets_the_streak():
    monitor = _monitor()
    norms = [0.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0]
    assert _observe_all(monitor, [(step, {"actor/grad_norm": n}) for step, n in enumerate(norms, start=1)]) == [8]


def test_steps_without_an_actor_update_or_with_a_non_finite_norm_are_skipped():
    monitor = _monitor()
    steps = [
        (3, {"actor/grad_norm": 0.0}),
        (4, {"critic/vf_loss": 0.1}),  # critic warmup: no actor update this step
        (5, {"actor/grad_norm": math.nan}),
        (6, {"actor/grad_norm": 0.0}),
    ]
    assert _observe_all(monitor, steps) == []

    assert "(3-7)" in str(monitor.observe(7, {"actor/grad_norm": 0.0}))


def test_a_resumed_run_continues_the_streak(tmp_path):
    before = _monitor()
    assert _observe_all(before, [(step, {"actor/grad_norm": 0.0}) for step in range(1, 5)]) == []
    before.save_state(str(tmp_path))

    resumed = _monitor()
    resumed.load_state(str(tmp_path))
    assert "(3-5)" in str(resumed.observe(5, {"actor/grad_norm": 0.0}))

    # A checkpoint written before the check was enabled has no state: the streak starts over.
    fresh = _monitor()
    fresh.load_state(str(tmp_path / "missing"))
    assert fresh.observe(5, {"actor/grad_norm": 0.0}) is None


def test_from_config_is_off_unless_enabled():
    assert NoLearningSignalMonitor.from_config({}) is None
    assert NoLearningSignalMonitor.from_config({"no_learning_signal_check": {"enable": False}}) is None

    monitor = NoLearningSignalMonitor.from_config(
        {"no_learning_signal_check": {"enable": True, "warmup_steps": 5, "max_consecutive_dead_steps": 7}}
    )
    assert (monitor.warmup_steps, monitor.grad_eps, monitor.max_consecutive_dead_steps) == (5, 1e-9, 7)


def test_default_trainer_config_keeps_the_check_off():
    trainer = OmegaConf.load(CONFIG_DIR / "ppo_trainer.yaml").trainer
    assert NoLearningSignalMonitor.from_config(trainer) is None

    trainer.no_learning_signal_check.enable = True
    assert NoLearningSignalMonitor.from_config(trainer).max_consecutive_dead_steps == 50
