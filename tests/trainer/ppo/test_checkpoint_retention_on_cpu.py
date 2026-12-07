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
"""Checkpoint retention across resumes for the PPO trainer (issue #9071).

`max_actor_ckpt_to_keep` is enforced on the `global_step_N/` folders on disk, so it keeps working
after a job is resumed. The run's history is every folder at or before the resume step plus every
step saved since. Other folders belong to an abandoned run (after a rewind): they are never counted
as backups, never deleted while ahead of the run, and deleted once the run has saved past them.
"""

import os

import pytest

from verl.trainer.ppo.checkpoint_retention import CheckpointRetention, list_checkpoint_steps


def _write_checkpoint(root, step):
    """Lay out a checkpoint the way PPOTrainer._save_checkpoint does."""
    step_dir = os.path.join(root, f"global_step_{step}")
    for sub in ("actor", "critic"):
        os.makedirs(os.path.join(step_dir, sub), exist_ok=True)
        open(os.path.join(step_dir, sub, "model_world_size_1_rank_0.pt"), "w").close()
    open(os.path.join(step_dir, "dataloader_state"), "w").close()
    with open(os.path.join(root, "latest_checkpointed_iteration.txt"), "w") as f:
        f.write(str(step))


def _save(retention, root, step):
    """One save as the trainer will do it: make room, write, then register."""
    retention.prune_before_save()
    _write_checkpoint(root, step)
    retention.register_saved(step)


def _on_disk(root):
    return list_checkpoint_steps(root)


@pytest.fixture
def root(tmp_path):
    return str(tmp_path)


def test_resume_removes_checkpoints_from_earlier_jobs(root):
    # The bug in #9071: a resumed job never rotated out the previous job's checkpoints.
    for step in (1, 2, 3):
        _write_checkpoint(root, step)

    retention = CheckpointRetention(root, max_to_keep=2, resume_step=3)
    _save(retention, root, 4)
    assert _on_disk(root) == [3, 4]

    _save(retention, root, 5)
    assert _on_disk(root) == [4, 5]


def test_removes_whole_step_folder(root):
    # Actor, critic and dataloader state all go, not just actor/.
    for step in (1, 2):
        _write_checkpoint(root, step)

    retention = CheckpointRetention(root, max_to_keep=2, resume_step=2)
    _save(retention, root, 3)

    assert not os.path.exists(os.path.join(root, "global_step_1"))
    assert sorted(os.listdir(os.path.join(root, "global_step_3"))) == ["actor", "critic", "dataloader_state"]


def test_rewind_keeps_checkpoints_ahead_of_resume_step(root):
    for step in (10, 20, 30, 40, 50):
        _write_checkpoint(root, step)

    # User rewinds to step 20 with resume_mode=resume_path.
    retention = CheckpointRetention(root, max_to_keep=2, resume_step=20)
    _save(retention, root, 21)
    _save(retention, root, 22)

    # The run's own history rotates; the abandoned 30-50 are untouched.
    assert _on_disk(root) == [21, 22, 30, 40, 50]


def test_steps_ahead_reports_abandoned_folders(root):
    for step in (10, 20, 30, 40):
        _write_checkpoint(root, step)

    assert CheckpointRetention(root, max_to_keep=2, resume_step=20).steps_ahead() == [30, 40]
    assert CheckpointRetention(root, max_to_keep=2, resume_step=40).steps_ahead() == []


def test_rewind_cleans_up_abandoned_folders_once_passed(root):
    # The old run saved every 5 steps; the user rewinds to 20 and now saves every 10.
    for step in (10, 20, 25, 30, 40, 50):
        _write_checkpoint(root, step)

    retention = CheckpointRetention(root, max_to_keep=2, resume_step=20)

    retention.prune_before_save()
    # While 30 is being written the fallback is the run's own 20, never the abandoned 25
    # (ranking purely by step number would have kept 25 and deleted 20).
    assert _on_disk(root) == [20, 25, 30, 40, 50]

    _write_checkpoint(root, 30)
    retention.register_saved(30)
    # 25 is now behind the run and was never part of it, so it goes; 40 and 50 are still ahead.
    assert _on_disk(root) == [20, 30, 40, 50]

    _save(retention, root, 40)
    assert _on_disk(root) == [30, 40, 50]

    _save(retention, root, 50)
    assert _on_disk(root) == [40, 50]


def test_rewind_overwritten_step_joins_history(root):
    for step in (10, 20, 30):
        _write_checkpoint(root, step)

    # Resume from 10; the run saves 20 again, overwriting the abandoned folder.
    retention = CheckpointRetention(root, max_to_keep=2, resume_step=10)
    _save(retention, root, 20)
    assert _on_disk(root) == [10, 20, 30]

    _save(retention, root, 30)
    assert _on_disk(root) == [20, 30]


def test_latest_checkpoint_survives_interrupted_save(root):
    for step in (1, 2, 3):
        _write_checkpoint(root, step)

    retention = CheckpointRetention(root, max_to_keep=2, resume_step=3)
    retention.prune_before_save()
    # Job is killed here, before step 4 is written: step 3 must still be loadable.
    assert _on_disk(root) == [3]


def test_max_to_keep_one_deletes_only_after_new_save(root):
    _write_checkpoint(root, 1)

    retention = CheckpointRetention(root, max_to_keep=1, resume_step=1)
    retention.prune_before_save()
    assert _on_disk(root) == [1]

    _write_checkpoint(root, 2)
    retention.register_saved(2)
    assert _on_disk(root) == [2]


def test_lowered_limit_warns_at_load_and_removes_at_next_save(root):
    # 5 checkpoints saved with max_to_keep=5; the user now resumes with max_to_keep=3.
    for step in (10, 20, 30, 40, 50):
        _write_checkpoint(root, step)

    retention = CheckpointRetention(root, max_to_keep=3, resume_step=50)

    # Nothing is deleted at load; the steps that will go are reported up front.
    assert _on_disk(root) == [10, 20, 30, 40, 50]
    assert retention.pending_removals() == [10, 20, 30]

    _save(retention, root, 60)
    assert _on_disk(root) == [40, 50, 60]


def test_raised_limit_removes_nothing(root):
    for step in (10, 20):
        _write_checkpoint(root, step)

    retention = CheckpointRetention(root, max_to_keep=5, resume_step=20)
    assert retention.pending_removals() == []

    for step in (30, 40, 50):
        _save(retention, root, step)
    assert _on_disk(root) == [10, 20, 30, 40, 50]


def test_fresh_run_leaves_existing_checkpoints_alone(root):
    # resume_mode=disable in a directory that already has checkpoints.
    for step in (4, 5):
        _write_checkpoint(root, step)

    retention = CheckpointRetention(root, max_to_keep=2, resume_step=0)
    for step in (1, 2, 3):
        _save(retention, root, step)

    assert _on_disk(root) == [2, 3, 4, 5]


@pytest.mark.parametrize("max_to_keep", [None, 0])
def test_unlimited_keeps_everything(root, max_to_keep):
    for step in (1, 2, 3):
        _write_checkpoint(root, step)

    retention = CheckpointRetention(root, max_to_keep=max_to_keep, resume_step=3)
    assert retention.pending_removals() == []
    for step in (4, 5):
        _save(retention, root, step)

    assert _on_disk(root) == [1, 2, 3, 4, 5]


def test_list_checkpoint_steps_ignores_other_entries(root):
    _write_checkpoint(root, 7)
    _write_checkpoint(root, 12)
    os.makedirs(os.path.join(root, "global_step_3_tmp"))
    os.makedirs(os.path.join(root, "other"))
    open(os.path.join(root, "global_step_9"), "w").close()  # a file, not a folder

    assert list_checkpoint_steps(root) == [7, 12]


def test_missing_root_is_empty(tmp_path):
    root = str(tmp_path / "does_not_exist")
    assert list_checkpoint_steps(root) == []
    assert CheckpointRetention(root, max_to_keep=2, resume_step=0).pending_removals() == []
