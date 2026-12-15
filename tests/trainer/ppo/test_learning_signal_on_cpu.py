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
import pytest
from omegaconf import OmegaConf

from verl.trainer.ppo.learning_signal import NoLearningSignalError, NoLearningSignalMonitor

CONFIG_DIR = Path(__file__).resolve().parents[3] / "verl" / "trainer" / "config"


def _monitor(warmup_steps=2, max_consecutive_dead_steps=3):
    return NoLearningSignalMonitor(
        warmup_steps=warmup_steps, grad_eps=1e-9, max_consecutive_dead_steps=max_consecutive_dead_steps
    )


def test_fails_after_consecutive_dead_steps_past_warmup():
    monitor = _monitor()
    for step in range(1, 5):
        monitor.observe(step, {"actor/grad_norm": 0.0})

    with pytest.raises(NoLearningSignalError, match=r"for 3 consecutive steps \(3-5\)"):
        monitor.observe(5, {"actor/grad_norm": np.float32(0.0)})


def test_warmup_steps_never_count():
    monitor = _monitor(warmup_steps=10)
    for step in range(1, 11):
        monitor.observe(step, {"actor/grad_norm": 0.0})


def test_a_step_with_signal_resets_the_streak():
    monitor = _monitor()
    for step, grad_norm in enumerate([0.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0], start=1):
        monitor.observe(step, {"actor/grad_norm": grad_norm})

    with pytest.raises(NoLearningSignalError, match=r"\(6-8\)"):
        monitor.observe(8, {"actor/grad_norm": 0.0})


def test_steps_without_an_actor_update_or_with_a_non_finite_norm_are_skipped():
    monitor = _monitor()
    monitor.observe(3, {"actor/grad_norm": 0.0})
    monitor.observe(4, {"critic/vf_loss": 0.1})  # critic warmup: no actor update this step
    monitor.observe(5, {"actor/grad_norm": math.nan})
    monitor.observe(6, {"actor/grad_norm": 0.0})

    with pytest.raises(NoLearningSignalError, match=r"\(3-7\)"):
        monitor.observe(7, {"actor/grad_norm": 0.0})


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
