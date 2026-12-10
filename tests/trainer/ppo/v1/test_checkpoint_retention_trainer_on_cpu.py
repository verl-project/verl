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
"""PPOTrainer wiring of disk-based checkpoint retention across resumes (#9071)."""

import logging
import os
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

from verl.trainer.ppo.checkpoint_callback import CheckpointCallback
from verl.trainer.ppo.checkpoint_retention import list_checkpoint_steps
from verl.trainer.ppo.v1.trainer_base import PPOTrainer


class _StubTrainer(PPOTrainer):
    def on_step_end(self):
        pass

    def on_sample_end(self):
        pass


def _make_trainer(root, global_steps, max_actor_ckpt_to_keep, actor_async_save=False, critic_async_save=None):
    """critic_async_save=None builds a trainer without a critic."""
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.global_steps = global_steps
    trainer.use_critic = critic_async_save is not None
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "default_local_dir": str(root),
                "default_hdfs_dir": None,
                "max_actor_ckpt_to_keep": max_actor_ckpt_to_keep,
                "max_critic_ckpt_to_keep": None,
            },
            "actor_rollout_ref": {"actor": {"checkpoint": {"async_save": actor_async_save}}},
            "critic": {"checkpoint": {"async_save": bool(critic_async_save)}},
        }
    )
    trainer.checkpoint_callback = CheckpointCallback(config=trainer.config)
    trainer.actor_rollout_wg = MagicMock()
    trainer.critic_wg = MagicMock()
    trainer.streaming_dataloader = MagicMock()
    trainer.streaming_dataloader.save_checkpoint.remote.return_value = []
    return trainer


def _write_checkpoint(root, step):
    os.makedirs(os.path.join(root, f"global_step_{step}", "actor"))


def _save_at(trainer, step):
    trainer.global_steps = step
    trainer._save_checkpoint()


def test_resumed_trainer_rotates_previous_jobs_checkpoints(tmp_path):
    for step in (1, 2, 3):
        _write_checkpoint(tmp_path, step)

    trainer = _make_trainer(tmp_path, global_steps=3, max_actor_ckpt_to_keep=2)
    trainer._init_checkpoint_retention()

    _save_at(trainer, 4)
    assert list_checkpoint_steps(str(tmp_path)) == [3, 4]
    # Folder rotation replaces the actor's in-process rotation, which only sees this job's saves.
    assert trainer.actor_rollout_wg.save_checkpoint.call_args.kwargs["max_ckpt_to_keep"] is None

    _save_at(trainer, 5)
    assert list_checkpoint_steps(str(tmp_path)) == [4, 5]


def test_no_limit_keeps_everything(tmp_path):
    for step in (1, 2, 3):
        _write_checkpoint(tmp_path, step)

    trainer = _make_trainer(tmp_path, global_steps=3, max_actor_ckpt_to_keep=None)
    trainer._init_checkpoint_retention()
    assert trainer._checkpoint_retention is None

    _save_at(trainer, 4)
    assert list_checkpoint_steps(str(tmp_path)) == [1, 2, 3, 4]


@pytest.mark.parametrize(
    "actor_async_save, critic_async_save",
    [(True, None), (False, True)],
    ids=["async_actor", "async_critic"],
)
def test_async_save_keeps_checkpoint_manager_rotation(tmp_path, actor_async_save, critic_async_save):
    # A folder may still be written in the background, so whole-folder rotation stays off.
    trainer = _make_trainer(
        tmp_path,
        global_steps=0,
        max_actor_ckpt_to_keep=2,
        actor_async_save=actor_async_save,
        critic_async_save=critic_async_save,
    )
    trainer._init_checkpoint_retention()
    assert trainer._checkpoint_retention is None

    _save_at(trainer, 1)
    assert trainer.actor_rollout_wg.save_checkpoint.call_args.kwargs["max_ckpt_to_keep"] == 2


def test_load_warns_about_pending_removals_and_checkpoints_ahead(tmp_path, caplog):
    for step in (10, 20, 30, 40, 50):
        _write_checkpoint(tmp_path, step)

    trainer = _make_trainer(tmp_path, global_steps=30, max_actor_ckpt_to_keep=2)
    with caplog.at_level(logging.WARNING, logger="verl.trainer.ppo.v1.trainer_base"):
        trainer._init_checkpoint_retention()

    assert "the next save will remove global_step_10, global_step_20." in caplog.text
    assert "(global_step_40, global_step_50)" in caplog.text
    # Warnings only: nothing is deleted at load.
    assert list_checkpoint_steps(str(tmp_path)) == [10, 20, 30, 40, 50]


def test_fresh_run_warns_once_about_existing_checkpoints(tmp_path, caplog):
    for step in range(1, 21):
        _write_checkpoint(tmp_path, step)

    trainer = _make_trainer(tmp_path, global_steps=0, max_actor_ckpt_to_keep=2)
    with caplog.at_level(logging.WARNING, logger="verl.trainer.ppo.v1.trainer_base"):
        trainer._init_checkpoint_retention()

    assert "Found 20 existing checkpoints" in caplog.text
    # One summary line, not a list of every folder.
    assert "global_step_" not in caplog.text
    assert list_checkpoint_steps(str(tmp_path)) == list(range(1, 21))
