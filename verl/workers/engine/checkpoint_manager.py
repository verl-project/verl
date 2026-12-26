# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import logging
import os
import random
import re
import shutil
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed
from omegaconf import DictConfig
from transformers import PreTrainedTokenizer, ProcessorMixin

from verl.utils.distributed.device import get_device_name, get_torch_device, is_device_available
from verl.utils.misc.fs import (  # noqa: F401
    find_latest_ckpt_path,
    get_checkpoint_tracker_filename,
    should_save_ckpt_esi,
)

if TYPE_CHECKING:
    from verl.workers.config import CheckpointConfig


class BaseCheckpointManager:
    """
    A checkpoint manager that saves and loads the following states in a SPMD way:
    - model
    - optimizer
    - lr_scheduler
    - extra_states

    We save
    - sharded model states and optimizer states
    - full lr_scheduler states
    - huggingface tokenizer and config for ckpt merge
    """

    def __init__(
        self,
        model,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler = None,
        processing_class: PreTrainedTokenizer | ProcessorMixin = None,
        checkpoint_config: "DictConfig | CheckpointConfig" = None,
    ):
        self.checkpoint_config = checkpoint_config
        checkpoint_load_contents = checkpoint_config.get("load_contents", None) if checkpoint_config else None
        checkpoint_save_contents = checkpoint_config.get("save_contents", None) if checkpoint_config else None
        if checkpoint_load_contents is None:
            checkpoint_load_contents = ["model", "optimizer", "extra"]
        if checkpoint_save_contents is None:
            checkpoint_save_contents = ["model", "optimizer", "extra"]
        self.previous_global_step = None
        self.previous_saved_paths = []
        self._loaded_checkpoint_path = None

        self.model = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.processing_class = processing_class
        self.checkpoint_load_contents = checkpoint_load_contents
        self.checkpoint_save_contents = checkpoint_save_contents

        self.rank = torch.distributed.get_rank()
        self.world_size = torch.distributed.get_world_size()

    @property
    def should_save_model(self) -> bool:
        """
        Returns True if 'model' is in checkpoint_save_contents, indicating the model state should be saved.
        """
        return "model" in self.checkpoint_save_contents

    @property
    def should_save_optimizer(self) -> bool:
        """
        Returns True if 'optimizer' is in checkpoint_save_contents, indicating the optimizer state should be saved.
        """
        return "optimizer" in self.checkpoint_save_contents

    @property
    def should_save_extra(self) -> bool:
        """
        Returns True if 'extra' is in checkpoint_save_contents, indicating the extra state should be saved.
        """
        return "extra" in self.checkpoint_save_contents

    @property
    def should_save_hf_model(self) -> bool:
        """
        Returns True if 'hf_model' is in checkpoint_save_contents, indicating the model should be converted to hf
        model and saved.
        """
        return "hf_model" in self.checkpoint_save_contents

    @property
    def should_save_lora_only(self) -> bool:
        if not self.checkpoint_config:
            return False
        if isinstance(self.checkpoint_config, dict):
            return self.checkpoint_config.get("save_lora_only", False)
        return getattr(self.checkpoint_config, "save_lora_only", False)

    @staticmethod
    def is_lora_only_state_dict(state_dict: dict) -> bool:
        if not state_dict:
            return False
        return all("lora_" in k or ".adapter_" in k for k in state_dict)

    @property
    def should_load_model(self) -> bool:
        """
        Returns True if 'model' is in checkpoint_load_contents, indicating the model state should be loaded.
        """
        return "model" in self.checkpoint_load_contents

    @property
    def should_load_optimizer(self) -> bool:
        """
        Returns True if 'optimizer' is in checkpoint_load_contents, indicating the optimizer state should be loaded.
        """
        return "optimizer" in self.checkpoint_load_contents

    @property
    def should_load_extra(self) -> bool:
        """
        Returns True if 'extra' is in checkpoint_load_contents, indicating the extra state should be loaded.
        """
        return "extra" in self.checkpoint_load_contents

    @property
    def should_load_hf_model(self) -> bool:
        """
        Returns True if 'hf_model' is in checkpoint_load_contents, indicating an HF-format model
        checkpoint should be loaded (e.g. via a bridge).
        """
        return "hf_model" in self.checkpoint_load_contents

    def load_checkpoint(self, local_path: str, hdfs_path: str = None, del_local_after_load: bool = False):
        raise NotImplementedError

    def save_checkpoint(
        self, local_path: str, hdfs_path: str = None, global_step: int = 0, max_ckpt_to_keep: int = None
    ):
        raise NotImplementedError

    @staticmethod
    def checkpath(local_path: str, hdfs_path: str):
        assert local_path is not None or hdfs_path is not None, "local_path and hdfs_path cannot be both None"
        return local_path is not None, local_path if local_path is not None else hdfs_path

    def remove_previous_save_local_path(self, path):
        if isinstance(path, str):
            path = [path]
        for p in path:
            abs_path = os.path.abspath(p)
            print(f"Checkpoint manager remove previous save local path: {abs_path}")
            if not os.path.exists(abs_path):
                continue
            shutil.rmtree(abs_path, ignore_errors=True)

    def ensure_checkpoint_capacity(self, max_ckpt_to_keep: int):
        """
        Remove old checkpoints to make room for a new one, keeping a safety buffer.

        With max_ckpt_to_keep=1, this does nothing - we keep the existing checkpoint
        until the new save completes successfully (handled by register_checkpoint).
        For max_ckpt_to_keep >= 2, we keep (max_ckpt_to_keep - 1) checkpoints before save.
        """
        if not (max_ckpt_to_keep and isinstance(max_ckpt_to_keep, int) and max_ckpt_to_keep > 1):
            return
        if len(self.previous_saved_paths) >= max_ckpt_to_keep:
            keep_start = len(self.previous_saved_paths) - max_ckpt_to_keep + 1
            self.remove_previous_save_local_path(self.previous_saved_paths[:keep_start])
            self.previous_saved_paths = self.previous_saved_paths[keep_start:]

    def register_checkpoint(self, new_path: str, max_ckpt_to_keep: int):
        """
        Register a successfully saved checkpoint and enforce retention limit.

        Adds the new checkpoint path to tracking and removes excess old
        checkpoints beyond max_ckpt_to_keep.
        """
        self.previous_saved_paths.append(new_path)
        # A resumed SFT job must also protect each subsequent checkpoint
        # until the handler publishes its successor, beyond the model save.
        if max_ckpt_to_keep == 1 and self._loaded_checkpoint_path is not None:
            return
        if not (max_ckpt_to_keep and isinstance(max_ckpt_to_keep, int) and max_ckpt_to_keep > 0):
            return
        if len(self.previous_saved_paths) > max_ckpt_to_keep:
            keep_start = len(self.previous_saved_paths) - max_ckpt_to_keep
            self.remove_previous_save_local_path(self.previous_saved_paths[:keep_start])
            self.previous_saved_paths = self.previous_saved_paths[keep_start:]

    def record_loaded_checkpoint(self, loaded_path: str):
        """Remember an exact local checkpoint after it has loaded successfully."""
        if loaded_path and not loaded_path.startswith("hdfs://") and os.path.isdir(loaded_path):
            self._loaded_checkpoint_path = os.path.abspath(loaded_path)

    def finalize_loaded_checkpoint_retention(self, new_path: str, max_ckpt_to_keep: int):
        """Rotate known SFT checkpoints only after the handler publishes their replacement."""
        loaded_path = self._loaded_checkpoint_path
        new_path = os.path.abspath(new_path)
        if (
            max_ckpt_to_keep != 1
            or loaded_path is None
            or not self.previous_saved_paths
            or os.path.abspath(self.previous_saved_paths[-1]) != new_path
            or not os.path.isdir(new_path)
            or os.path.islink(new_path)
        ):
            return

        new_step = self._sft_checkpoint_series_step(new_path)
        if new_step is None:
            return
        new_series, new_step_number = new_step
        pending = []
        candidates = {loaded_path, *(os.path.abspath(path) for path in self.previous_saved_paths[:-1])}
        for path in candidates:
            step = self._sft_checkpoint_series_step(path)
            if step is None or step[0] != new_series or step[1] >= new_step_number or os.path.islink(path):
                continue
            try:
                if os.path.samefile(path, new_path):
                    continue
                self.remove_previous_save_local_path(path)
                if not os.path.lexists(path):
                    continue
            except FileNotFoundError:
                continue
            except OSError:
                pass
            logging.warning("Checkpoint cleanup incomplete for %s; retrying after the next save", path)
            pending.append(path)
        self.previous_saved_paths = [*pending, self.previous_saved_paths[-1]]
        self._loaded_checkpoint_path = new_path

    @staticmethod
    def _sft_checkpoint_series_step(path: str):
        """Return the parent checkpoint series and step for an SFT checkpoint path."""
        path = os.path.abspath(path)
        match = re.fullmatch(r"global_step_(\d+)", os.path.basename(path))
        return (os.path.dirname(path), int(match.group(1))) if match else None

    @staticmethod
    def get_rng_state():
        rng_state = {
            "cpu": torch.get_rng_state(),
            "numpy": np.random.get_state(),
            "random": random.getstate(),
        }

        # get_device_name() reports the platform's accelerator even on hosts that have
        # none, so the accelerator RNG state is only reachable when the device is
        # actually usable in this process.
        if get_device_name() != "cpu" and is_device_available():
            rng_state[get_device_name()] = get_torch_device().get_rng_state()

        return rng_state

    @staticmethod
    def load_rng_state(rng_state):
        torch.set_rng_state(rng_state["cpu"])
        np.random.set_state(rng_state["numpy"])
        random.setstate(rng_state["random"])

        if is_device_available() and get_device_name() in rng_state:
            get_torch_device().set_rng_state(rng_state[get_device_name()])
