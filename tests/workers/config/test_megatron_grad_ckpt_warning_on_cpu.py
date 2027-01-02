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

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir

from verl.trainer.utils.config import validate_config
from verl.workers.config import McoreActorConfig, McoreCriticConfig, McoreEngineConfig
from verl.workers.config.engine import warn_megatron_gradient_checkpointing_ignored


def _compose_megatron_ppo_config(extra_overrides: list[str] | None = None):
    config_dir = Path(__file__).resolve().parents[3] / "verl" / "trainer" / "config"
    overrides = [
        "model_engine=megatron",
        "trainer.n_gpus_per_node=1",
        "trainer.nnodes=1",
        "data.train_batch_size=8",
        "actor_rollout_ref.actor.ppo_mini_batch_size=8",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2",
        "critic.ppo_micro_batch_size_per_gpu=2",
        *(extra_overrides or []),
    ]
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        return compose(config_name="ppo_trainer", overrides=overrides)


def test_megatron_actor_warns_when_enable_gradient_checkpointing_ignored():
    actor = McoreActorConfig(
        rollout_n=1,
        ppo_mini_batch_size=8,
        ppo_micro_batch_size_per_gpu=2,
        megatron=McoreEngineConfig(tensor_model_parallel_size=2),
    )
    with pytest.warns(UserWarning, match="enable_gradient_checkpointing=True is ignored by the Megatron engine"):
        actor.validate(n_gpus=2, train_batch_size=8, model_config={"enable_gradient_checkpointing": True})


@pytest.mark.parametrize("recompute_granularity", ["full", "selective"])
def test_megatron_actor_silent_when_recompute_granularity_configured(recwarn, recompute_granularity):
    actor = McoreActorConfig(
        rollout_n=1,
        ppo_mini_batch_size=8,
        ppo_micro_batch_size_per_gpu=2,
        megatron=McoreEngineConfig(
            tensor_model_parallel_size=2,
            override_transformer_config={"recompute_granularity": recompute_granularity},
        ),
    )
    actor.validate(n_gpus=2, train_batch_size=8, model_config={"enable_gradient_checkpointing": True})
    assert not [w for w in recwarn if "enable_gradient_checkpointing" in str(w.message)]


def test_megatron_actor_silent_when_gradient_checkpointing_disabled_or_forward_only(recwarn):
    actor = McoreActorConfig(
        rollout_n=1,
        ppo_mini_batch_size=8,
        ppo_micro_batch_size_per_gpu=2,
        megatron=McoreEngineConfig(tensor_model_parallel_size=2),
    )
    actor.validate(n_gpus=2, train_batch_size=8, model_config={"enable_gradient_checkpointing": False})

    ref_actor = McoreActorConfig(
        rollout_n=1,
        ppo_mini_batch_size=8,
        ppo_micro_batch_size_per_gpu=2,
        megatron=McoreEngineConfig(tensor_model_parallel_size=2, forward_only=True),
    )
    ref_actor.validate(n_gpus=2, train_batch_size=8, model_config={"enable_gradient_checkpointing": True})
    assert not [w for w in recwarn if "enable_gradient_checkpointing" in str(w.message)]


def test_megatron_critic_warns_unless_recompute_set(recwarn):
    critic = McoreCriticConfig(
        ppo_mini_batch_size=8,
        ppo_micro_batch_size_per_gpu=2,
        model={"enable_gradient_checkpointing": True},
        megatron=McoreEngineConfig(tensor_model_parallel_size=2),
    )
    with pytest.warns(UserWarning, match="override_transformer_config.recompute_granularity"):
        critic.validate(n_gpus=2, train_batch_size=8)

    critic_with_recompute = McoreCriticConfig(
        ppo_mini_batch_size=8,
        ppo_micro_batch_size_per_gpu=2,
        model={"enable_gradient_checkpointing": True},
        megatron=McoreEngineConfig(
            tensor_model_parallel_size=2,
            override_transformer_config={"recompute_granularity": "full"},
        ),
    )
    critic_with_recompute.validate(n_gpus=2, train_batch_size=8)
    assert not [w for w in recwarn if "enable_gradient_checkpointing" in str(w.message)]


def test_warn_helper_logs_on_engine_init_and_skips_forward_only(caplog):
    test_logger = logging.getLogger("test_megatron_grad_ckpt")
    model_cfg = SimpleNamespace(enable_gradient_checkpointing=True)

    with caplog.at_level(logging.WARNING, logger="test_megatron_grad_ckpt"):
        emitted = warn_megatron_gradient_checkpointing_ignored(
            SimpleNamespace(forward_only=False, override_transformer_config={"recompute_granularity": None}),
            model_cfg,
            logger=test_logger,
        )
    assert emitted is True
    assert "override_transformer_config.recompute_granularity" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="test_megatron_grad_ckpt"):
        emitted_ref = warn_megatron_gradient_checkpointing_ignored(
            SimpleNamespace(forward_only=True, override_transformer_config={}),
            model_cfg,
            logger=test_logger,
        )
    assert emitted_ref is False
    assert caplog.text == ""


def test_validate_config_warns_for_default_megatron_hydra_config():
    cfg = _compose_megatron_ppo_config()
    with pytest.warns(UserWarning, match="enable_gradient_checkpointing=True is ignored by the Megatron engine"):
        validate_config(cfg, use_reference_policy=True, use_critic=False)

    cfg_recompute = _compose_megatron_ppo_config(
        ["+actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full"]
    )
    with pytest.warns(UserWarning) as record:
        validate_config(cfg_recompute, use_reference_policy=True, use_critic=False)
    assert not [w for w in record if "enable_gradient_checkpointing" in str(w.message)]
