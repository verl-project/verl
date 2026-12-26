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

import warnings
from copy import deepcopy
from enum import Enum

from omegaconf import DictConfig, open_dict

from verl.single_controller.base import Worker
from verl.trainer.distillation import is_distillation_enabled
from verl.trainer.ppo.core_algos import AdvantageEstimator

WorkerType = type[Worker]

MINI_BATCH_MODE_FIXED_TRAJECTORY = "fixed_trajectory"
MINI_BATCH_MODE_FIXED_SAMPLE = "fixed_sample"
MINI_BATCH_MODES = (MINI_BATCH_MODE_FIXED_TRAJECTORY, MINI_BATCH_MODE_FIXED_SAMPLE)


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6
    Env = 7
    TeacherModel = 8

    def __str__(self):
        return self._get_role_string()

    def _get_role_string(self):
        role_mapping = {
            Role.Actor: "actor",
            Role.Rollout: "rollout",
            Role.ActorRollout: "actor_rollout",
            Role.Critic: "critic",
            Role.RefPolicy: "ref",
            Role.RewardModel: "rm",
            Role.ActorRolloutRef: "actor_rollout_ref",
            Role.TeacherModel: "teacher",
        }
        return role_mapping.get(self, self.name.lower())

    @classmethod
    def from_string(cls, name: str):
        string_mapping = {
            "actor": cls.Actor,
            "rollout": cls.Rollout,
            "actor_rollout": cls.ActorRollout,
            "critic": cls.Critic,
            "ref": cls.RefPolicy,
            "rm": cls.RewardModel,
            "actor_rollout_ref": cls.ActorRolloutRef,
        }
        role = string_mapping.get(name.lower())
        if role is None:
            raise ValueError(f"No Role found for string: {name}")
        return role


def need_reference_policy(
    config: DictConfig,
) -> bool:
    """Given the config, do we need ref policy."""
    return config.algorithm.get("use_kl_in_reward", False) or config.actor_rollout_ref.actor.use_kl_loss


def need_teacher_policy(
    config: DictConfig,
) -> bool:
    """Given the config, do we need distillation policy."""
    return is_distillation_enabled(config.get("distillation"))


def need_reward_model(
    config: DictConfig,
) -> bool:
    """Given the config, do we need reward model."""
    return config.reward.reward_model.enable


def need_critic(config: DictConfig) -> bool:
    """Given a config, do we need critic."""
    if config.critic.enable is not None:
        return bool(config.critic.enable)
    elif config.algorithm.adv_estimator == AdvantageEstimator.GAE:
        return True
    else:
        warnings.warn(
            "Disabled critic as algorithm.adv_estimator != gae. If it is not intended, please set critic.enable=True",
            stacklevel=2,
        )
        return False


def validate_minibatching_config(config: DictConfig) -> None:
    """Validate PPO mini-batch mode and static batch sizing."""
    v1_config = config.trainer.get("v1") or {}
    mode = v1_config.get("mini_batch_mode", MINI_BATCH_MODE_FIXED_TRAJECTORY)
    if mode not in MINI_BATCH_MODES:
        raise ValueError(f"trainer.v1.mini_batch_mode must be one of {MINI_BATCH_MODES}, got {mode!r}")

    actor = config.actor_rollout_ref.actor
    if not actor.use_dynamic_bsz:
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes
        minimal_bsz = n_gpus
        if actor.strategy == "megatron":
            mesh = actor.megatron
            model_parallel_size = mesh.tensor_model_parallel_size * mesh.pipeline_model_parallel_size
            model_group_size = model_parallel_size * mesh.context_parallel_size
            assert n_gpus % model_group_size == 0, (
                f"n_gpus ({n_gpus}) must be divisible by model_parallel_size ({model_parallel_size}) times "
                f"context_parallel_size ({mesh.context_parallel_size})"
            )
            minimal_bsz = (n_gpus // model_group_size) * actor.ppo_micro_batch_size_per_gpu

        assert minimal_bsz > 0, f"minimal possible batch size must be positive, got {minimal_bsz}"
        # fixed_sample counts prompts; the driver pads each materialized trajectory window before dispatch.
        if mode == MINI_BATCH_MODE_FIXED_TRAJECTORY:
            real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
            assert real_train_batch_size % minimal_bsz == 0, (
                f"real_train_batch_size ({real_train_batch_size}) must be divisible by minimal possible batch size "
                f"({minimal_bsz})"
            )


def create_rl_dataset(data_paths, data_config, tokenizer, processor, is_train=True, max_samples: int = -1):
    """Create a dataset.

    Arguments:
        data_paths: List of paths to data files.
        data_config: The data config.
        tokenizer (Tokenizer): The tokenizer.
        processor (Processor): The processor.

    Returns:
        dataset (Dataset): The dataset.
    """

    from verl.utils.dataset.rl_dataset import get_dataset_class

    # Get the dataset class
    dataset_cls = get_dataset_class(data_config)

    if not is_train:
        # The max_samples subsample inside the dataset keys off data.shuffle, which
        # only describes the train split. For val datasets it must follow
        # data.validation_shuffle -- the same flag the val dataloader sampler uses --
        # so that validation_shuffle=False yields a deterministic head slice instead
        # of a random subsample. Falls back to data.shuffle when validation_shuffle
        # is unset to preserve the existing behavior (#7824).
        validation_shuffle = data_config.get("validation_shuffle", data_config.get("shuffle", False))
        data_config = deepcopy(data_config)
        with open_dict(data_config):
            data_config.shuffle = validation_shuffle

    # Instantiate the dataset using the determined dataset class
    dataset = dataset_cls(
        data_files=data_paths,
        tokenizer=tokenizer,
        processor=processor,
        config=data_config,
        max_samples=max_samples,
    )

    return dataset


def create_rl_sampler(data_config, dataset):
    """Create a sampler for the dataset.

    Arguments:
        data_config: The data config.
        dataset (Dataset): The dataset.

    Returns:
        sampler (Sampler): The sampler.
    """
    import torch
    from torch.utils.data import SequentialSampler

    # torch.utils.data.RandomSampler could not recover properly
    from torchdata.stateful_dataloader.sampler import RandomSampler

    # Use a sampler to facilitate checkpoint resumption.
    # If shuffling is enabled in the data configuration, create a random sampler.
    if data_config.shuffle:
        train_dataloader_generator = torch.Generator()
        seed = data_config.get("seed")
        if seed is not None:
            train_dataloader_generator.manual_seed(seed)
        sampler = RandomSampler(data_source=dataset, generator=train_dataloader_generator)
    else:
        # If shuffling is disabled, use a sequential sampler to iterate through the dataset in order.
        sampler = SequentialSampler(data_source=dataset)

    return sampler
