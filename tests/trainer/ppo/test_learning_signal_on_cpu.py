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


def _config(
    check=None, strategy="fsdp", use_megatron_fsdp=False, clip_grad=1.0, override_clip_grad=None, grad_clip=None
):
    optim = {"clip_grad": clip_grad, "grad_clip": grad_clip, "override_optimizer_config": None}
    if override_clip_grad is not None:
        optim["override_optimizer_config"] = {"clip_grad": override_clip_grad}
    actor = {"strategy": strategy, "optim": optim}
    if strategy == "megatron":
        actor["megatron"] = {"use_megatron_fsdp": use_megatron_fsdp}
    return OmegaConf.create({"trainer": {"no_learning_signal_check": check}, "actor_rollout_ref": {"actor": actor}})


def test_from_config_is_off_unless_enabled():
    assert NoLearningSignalMonitor.from_config(_config()) is None
    assert NoLearningSignalMonitor.from_config(_config({"enable": False})) is None

    monitor = NoLearningSignalMonitor.from_config(
        _config({"enable": True, "warmup_steps": 5, "max_consecutive_dead_steps": 7})
    )
    assert (monitor.warmup_steps, monitor.grad_eps, monitor.max_consecutive_dead_steps) == (5, 1e-9, 7)


def test_from_config_rejects_megatron_fsdp_without_grad_clipping():
    # Megatron's single optimizer reports a placeholder grad norm of 0.0 when clip_grad is 0, which
    # Megatron-FSDP returns uncombined; every healthy step would count as dead.
    config = _config({"enable": True}, strategy="megatron", use_megatron_fsdp=True, clip_grad=0.0)
    with pytest.raises(ValueError, match="clip_grad"):
        NoLearningSignalMonitor.from_config(config)

    # The check stays usable where Megatron measures the norm.
    for strategy, use_megatron_fsdp, clip_grad in [("megatron", True, 1.0), ("megatron", False, 0.0)]:
        config = _config({"enable": True}, strategy, use_megatron_fsdp, clip_grad)
        assert NoLearningSignalMonitor.from_config(config) is not None
    # Megatron applies override_optimizer_config after optim, so the override decides.
    config = _config({"enable": True}, "megatron", True, clip_grad=0.0, override_clip_grad=1.0)
    assert NoLearningSignalMonitor.from_config(config) is not None
    config = _config({"enable": True}, "megatron", True, clip_grad=1.0, override_clip_grad=0.0)
    with pytest.raises(ValueError, match="clip_grad"):
        NoLearningSignalMonitor.from_config(config)
    # OptimizerConfig replaces clip_grad with the deprecated grad_clip; the override still wins.
    config = _config({"enable": True}, "megatron", True, clip_grad=0.0, grad_clip=1.0)
    assert NoLearningSignalMonitor.from_config(config) is not None
    config = _config({"enable": True}, "megatron", True, clip_grad=1.0, grad_clip=0.0)
    with pytest.raises(ValueError, match="clip_grad"):
        NoLearningSignalMonitor.from_config(config)
    config = _config({"enable": True}, "megatron", True, clip_grad=1.0, grad_clip=0.0, override_clip_grad=1.0)
    assert NoLearningSignalMonitor.from_config(config) is not None
    # Disabled, the combination is fine.
    assert NoLearningSignalMonitor.from_config(_config(None, "megatron", True, 0.0)) is None


def test_default_trainer_configs_keep_the_check_off():
    for name in ("_generated_ppo_trainer.yaml", "_generated_ppo_megatron_trainer.yaml"):
        config = OmegaConf.load(CONFIG_DIR / name)
        assert NoLearningSignalMonitor.from_config(config) is None

        config.trainer.no_learning_signal_check.enable = True
        assert NoLearningSignalMonitor.from_config(config).max_consecutive_dead_steps == 50
