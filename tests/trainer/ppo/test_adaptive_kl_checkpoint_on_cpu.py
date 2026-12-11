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

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf

from verl.trainer.ppo.core_algos import AdaptiveKLController

pytestmark = [
    pytest.mark.filterwarnings("ignore:Ray state API is no longer experimental:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:NPU not support router replay for now.:UserWarning"),
]


def _advance(controller, observations):
    for current_kl, n_steps in observations:
        controller.update(current_kl=current_kl, n_steps=n_steps)


def test_resume_matches_uninterrupted_controller(tmp_path):
    observations = [(1.7, 128), (0.2, 64), (1.4, 256), (0.5, 32)]
    uninterrupted = AdaptiveKLController(init_kl_coef=0.1, target_kl=1.0, horizon=10_000)
    _advance(uninterrupted, observations)

    checkpointed = AdaptiveKLController(init_kl_coef=0.1, target_kl=1.0, horizon=10_000)
    _advance(checkpointed, observations[:2])
    checkpointed.save(tmp_path)

    resumed = AdaptiveKLController(init_kl_coef=0.1, target_kl=1.0, horizon=10_000)
    assert resumed.load(tmp_path)
    _advance(resumed, observations[2:])

    assert resumed.value == pytest.approx(uninterrupted.value)


def test_missing_state_preserves_initial_value_and_warns(tmp_path):
    controller = AdaptiveKLController(init_kl_coef=0.1, target_kl=1.0, horizon=10_000)

    with patch("verl.trainer.ppo.core_algos.logger.warning") as warning:
        assert not controller.load(tmp_path)

    assert controller.value == 0.1
    warning.assert_called_once_with(
        "No adaptive KL controller state found at %s; using initial value",
        tmp_path / "kl_ctrl.pt",
    )


def test_malformed_state_fails_closed(tmp_path):
    torch.save({"version": torch.tensor(1), "value": torch.ones(2)}, tmp_path / "kl_ctrl.pt")
    controller = AdaptiveKLController(init_kl_coef=0.1, target_kl=1.0, horizon=10_000)
    with pytest.raises(ValueError, match="scalar"):
        controller.load(tmp_path)


def test_nonfinite_state_fails_closed(tmp_path):
    torch.save({"version": torch.tensor(1), "value": torch.tensor(float("nan"))}, tmp_path / "kl_ctrl.pt")
    controller = AdaptiveKLController(init_kl_coef=0.1, target_kl=1.0, horizon=10_000)
    with pytest.raises(ValueError, match="finite"):
        controller.load(tmp_path)


def test_non_integral_version_fails_closed(tmp_path):
    torch.save({"version": torch.tensor(1.5), "value": torch.tensor(0.2)}, tmp_path / "kl_ctrl.pt")
    controller = AdaptiveKLController(init_kl_coef=0.1, target_kl=1.0, horizon=10_000)
    with pytest.raises(ValueError, match="version"):
        controller.load(tmp_path)


def test_legacy_float_state_remains_loadable(tmp_path):
    torch.save({"value": 0.25}, tmp_path / "kl_ctrl.pt")
    controller = AdaptiveKLController(init_kl_coef=0.1, target_kl=1.0, horizon=10_000)
    assert controller.load(tmp_path)
    assert controller.value == pytest.approx(0.25)


class _FakeDataLoader:
    def __init__(self):
        self.loaded = None

    def __len__(self):
        return 10

    def state_dict(self):
        return {"position": 3}

    def load_state_dict(self, state):
        self.loaded = state


class _FakeWorker:
    def __init__(self):
        self.loaded = None

    def save_checkpoint(self, *args, **kwargs):
        return None

    def load_checkpoint(self, *args, **kwargs):
        self.loaded = (args, kwargs)


def _checkpoint_config(root, resume_path=None):
    return OmegaConf.create(
        {
            "data": {},
            "trainer": {
                "default_local_dir": str(root),
                "default_hdfs_dir": None,
                "resume_mode": "resume_path" if resume_path else "disable",
                "resume_from_path": str(resume_path) if resume_path else None,
                "del_local_ckpt_after_load": False,
                "remove_previous_ckpt_in_save": False,
                "max_actor_ckpt_to_keep": None,
                "max_critic_ckpt_to_keep": None,
            },
            "actor_rollout_ref": {"actor": {"checkpoint": {"async_save": False}}},
        }
    )


class _FakeRemoteMethod:
    def remote(self, *args, **kwargs):
        return None


def _fake_trainer(root, resume_path=None):
    return SimpleNamespace(
        config=_checkpoint_config(root, resume_path),
        actor_rollout_wg=_FakeWorker(),
        critic_wg=_FakeWorker(),
        train_dataloader=_FakeDataLoader(),
        streaming_dataloader=SimpleNamespace(save_checkpoint=_FakeRemoteMethod()),
        checkpoint_callback=SimpleNamespace(on_save=lambda **kwargs: None),
        use_critic=False,
        trainer_mode="sync",
        kl_ctrl_in_reward=AdaptiveKLController(init_kl_coef=0.1, target_kl=1.0, horizon=10_000),
        global_steps=3,
    )


def _load_v1_trainer_base():
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    return PPOTrainer


def test_v1_checkpoint_methods_round_trip_controller(tmp_path):
    def relevant_modules():
        return {
            name: module
            for name, module in sys.modules.items()
            if name == "transfer_queue" or name.startswith("verl.trainer.ppo.v1")
        }

    before = relevant_modules()
    test_file = str(Path(__file__).resolve())
    root = str(tmp_path)
    script = f"""
import runpy
from pathlib import Path
from unittest.mock import patch

namespace = runpy.run_path({test_file!r})
PPOTrainer = namespace["_load_v1_trainer_base"]()
root = Path({root!r})
trainer = namespace["_fake_trainer"](root)
trainer.kl_ctrl_in_reward.update(current_kl=2.0, n_steps=128)
with patch("verl.trainer.ppo.v1.trainer_base.ray.get", lambda value: value):
    PPOTrainer._save_checkpoint(trainer)
checkpoint = root / "global_step_3"
assert (checkpoint / "kl_ctrl.pt").exists()

resumed = namespace["_fake_trainer"](root, checkpoint)
PPOTrainer._load_checkpoint(resumed)
assert resumed.kl_ctrl_in_reward.value == trainer.kl_ctrl_in_reward.value
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).parents[3],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert relevant_modules() == before
