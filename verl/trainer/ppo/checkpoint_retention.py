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
"""Disk-based retention of ``global_step_N`` checkpoint folders for the PPO trainer.

The checkpoint managers only remember the checkpoints saved by the current process, so a resumed
job never removed the previous jobs' checkpoints (#9071). This rotates the folders on disk instead.

The run's history is every folder at or before the resume step, plus every step saved since. Any
other folder was left by an abandoned run (the user resumed from an earlier step): it is never
counted as a backup, never deleted while it is ahead of the run, and deleted once the run has saved
past it. A fresh run only rotates the steps it saves; folders at other steps are left alone. Nothing
is deleted at load time; deletions happen around saves only.
"""

import logging
import os
import re
import shutil
from typing import Optional

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

_STEP_DIR = re.compile(r"global_step_(\d+)")


def list_checkpoint_steps(root: str) -> list[int]:
    """Return the steps of the ``global_step_N`` folders under ``root``, sorted ascending."""
    if not os.path.isdir(root):
        return []
    steps = []
    for name in os.listdir(root):
        match = _STEP_DIR.fullmatch(name)
        if match and os.path.isdir(os.path.join(root, name)):
            steps.append(int(match.group(1)))
    return sorted(steps)


class CheckpointRetention:
    """Keep at most ``max_to_keep`` of the run's ``global_step_N`` folders under ``root``.

    Call :meth:`prune_before_save` before writing a checkpoint and :meth:`register_saved` after it
    is complete, so a complete checkpoint stays on disk while a new one is being written.

    Args:
        root: The checkpoint directory (``trainer.default_local_dir``).
        max_to_keep: Folders to keep; ``None`` or ``0`` keeps everything.
        resume_step: The step the run resumed from, or 0 for a fresh run.
    """

    def __init__(self, root: str, max_to_keep: Optional[int], resume_step: int):
        self.root = root
        self.max_to_keep = max_to_keep if max_to_keep and max_to_keep > 0 else None
        self.resume_step = resume_step
        if resume_step:
            self._history = [step for step in list_checkpoint_steps(root) if step <= resume_step]
        else:
            # A fresh run starts its own history; existing folders are not part of it.
            self._history = []

    def pending_removals(self) -> list[int]:
        """Steps of the run's history that the next save will remove."""
        if self.max_to_keep is None:
            return []
        return self._oldest_beyond(self._keep_before_save())

    def steps_ahead(self) -> list[int]:
        """Folders past the resume step, left by an abandoned run."""
        return [step for step in list_checkpoint_steps(self.root) if step > self.resume_step]

    def prune_before_save(self) -> None:
        """Make room for the next checkpoint, keeping at least one complete checkpoint."""
        self._remove(self.pending_removals())

    def register_saved(self, step: int) -> None:
        """Record a completed checkpoint, then trim the run's history and abandoned folders passed."""
        if step not in self._history:
            self._history.append(step)
        if self.max_to_keep is None:
            return
        self._remove(self._oldest_beyond(self.max_to_keep))
        if self.resume_step == 0:
            # A fresh run only rotates the steps it saves; folders at other steps are left alone.
            return
        passed = [
            other
            for other in list_checkpoint_steps(self.root)
            if self.resume_step < other < step and other not in self._history
        ]
        self._remove(passed)

    def _keep_before_save(self) -> int:
        # With max_to_keep=1 the only checkpoint stays until its replacement is registered.
        return max(self.max_to_keep - 1, 1)

    def _oldest_beyond(self, keep: int) -> list[int]:
        return self._history[:-keep] if len(self._history) > keep else []

    def _remove(self, steps: list[int]) -> None:
        for step in steps:
            path = os.path.join(self.root, f"global_step_{step}")
            logger.info("Removing old checkpoint %s", path)
            shutil.rmtree(path, ignore_errors=True)
            if os.path.exists(path):
                # Kept in the history, so the next save tries again.
                logger.warning("Could not remove old checkpoint %s; will retry at the next save.", path)
                continue
            if step in self._history:
                self._history.remove(step)
