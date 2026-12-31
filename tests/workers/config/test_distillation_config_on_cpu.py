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
"""Check distillation loss compatibility and signed policy-gradient rewards."""

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.trainer.distillation.losses import distillation_loss, distillation_ppo_loss
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config import ActorConfig, DistillationConfig, DistillationLossConfig
from verl.workers.config.distillation import DistillationTeacherModelConfig
from verl.workers.config.rollout import RolloutConfig


@pytest.mark.parametrize("loss_mode", ["k1", "kl"])
@pytest.mark.parametrize("from_omegaconf", [False, True])
def test_k1_aliases_reject_direct_backpropagation(loss_mode, from_omegaconf):
    """Both estimator names must fail before training, including config conversion."""
    settings = {"loss_mode": loss_mode, "use_policy_gradient": False}
    with pytest.raises(ValueError, match="Directly backpropagating.*teacher log probabilities"):
        if from_omegaconf:
            omega_conf_to_dataclass(OmegaConf.create(settings), dataclass_type=DistillationLossConfig)
        else:
            DistillationLossConfig(**settings)


@pytest.mark.parametrize("loss_mode", ["abs", "mse", "k2", "k3", "low_var_kl"])
@pytest.mark.parametrize("from_omegaconf", [False, True])
def test_nonnegative_losses_reject_policy_gradient(loss_mode, from_omegaconf):
    """Reject non-negative single-token losses as policy-gradient rewards."""
    settings = {"loss_mode": loss_mode, "use_policy_gradient": True}
    with pytest.raises(ValueError, match="reverse-KL policy gradient"):
        if from_omegaconf:
            omega_conf_to_dataclass(OmegaConf.create(settings), dataclass_type=DistillationLossConfig)
        else:
            DistillationLossConfig(**settings)


def test_default_distillation_mode_matches_yaml():
    """Keep Python construction compatible with the existing YAML defaults."""
    yaml_config = OmegaConf.load(
        Path(__file__).resolve().parents[3] / "verl/trainer/config/distillation/distillation.yaml"
    )
    config = DistillationLossConfig()
    assert config.loss_mode == yaml_config.distillation_loss.loss_mode == "k3"
    assert config.use_policy_gradient is yaml_config.distillation_loss.use_policy_gradient is False


@pytest.mark.parametrize(
    "loss_mode,use_policy_gradient",
    [
        ("k1", True),
        ("kl", True),
        ("abs", False),
        ("mse", False),
        ("k2", False),
        ("k3", False),
        ("low_var_kl", False),
    ],
)
def test_supported_distillation_modes_remain_available(loss_mode, use_policy_gradient):
    """Allow signed k1 rewards and direct backpropagation of non-negative losses."""
    config = DistillationLossConfig(loss_mode=loss_mode, use_policy_gradient=use_policy_gradient)
    assert config.loss_settings.use_estimator
    assert not config.loss_settings.use_topk


@pytest.mark.parametrize("loss_mode", ["k1", "kl"])
@pytest.mark.parametrize("student_prob,teacher_prob", [(0.8, 0.2), (0.2, 0.8)], ids=["over", "under"])
def test_policy_gradient_k1_aliases_use_signed_log_ratio(loss_mode, student_prob, teacher_prob):
    """At ratio one, the policy loss must equal the signed student-teacher log ratio."""
    student_log_prob, teacher_log_prob = torch.tensor([student_prob, teacher_prob], dtype=torch.float64).log()
    padding = torch.zeros_like(student_log_prob)
    actor = ActorConfig(strategy="fsdp", rollout_n=1, ppo_mini_batch_size=1, ppo_micro_batch_size_per_gpu=1)
    config = DistillationConfig(
        enabled=True,
        n_gpus_per_node=1,
        nnodes=1,
        teacher_models={
            "teacher_model": DistillationTeacherModelConfig(
                model_path="synthetic-teacher",
                inference=RolloutConfig(name="vllm", tensor_model_parallel_size=1),
            )
        },
        distillation_loss=DistillationLossConfig(
            loss_mode=loss_mode,
            use_policy_gradient=True,
            use_task_rewards=False,
            loss_max_clamp=None,
            log_prob_min_clamp=None,
        ),
    )
    data = TensorDict(
        {
            "prompts": torch.tensor([[0]]),
            "responses": torch.tensor([[1]]),
            "attention_mask": torch.ones(1, 2, dtype=torch.int64),
            "response_mask": torch.ones(1, 1, dtype=torch.bool),
            "old_log_probs": student_log_prob.reshape(1, 1),
            "teacher_logprobs": torch.stack([teacher_log_prob, padding]).unsqueeze(-1),
        },
        batch_size=[],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=1, global_batch_size=1)
    output = {"log_probs": torch.stack([student_log_prob, padding])}
    loss, _ = distillation_loss(actor, config, output, data)
    torch.testing.assert_close(loss, student_log_prob - teacher_log_prob)


@pytest.mark.parametrize("loss_mode", ["k1", "kl"])
@pytest.mark.parametrize("use_task_rewards", [False, True])
def test_policy_gradient_distillation_handles_nested_rollout_is_weights(loss_mode, use_task_rewards):
    """Nested rollout_is_weights from NO_PADDING batches must match padded tensors in loss and grad."""
    actor = ActorConfig(strategy="fsdp", rollout_n=1, ppo_mini_batch_size=2, ppo_micro_batch_size_per_gpu=2)
    config = DistillationConfig(
        enabled=True,
        n_gpus_per_node=1,
        nnodes=1,
        teacher_models={
            "teacher_model": DistillationTeacherModelConfig(
                model_path="synthetic-teacher",
                inference=RolloutConfig(name="vllm", tensor_model_parallel_size=1),
            )
        },
        distillation_loss=DistillationLossConfig(
            loss_mode=loss_mode,
            use_policy_gradient=True,
            use_task_rewards=use_task_rewards,
            loss_max_clamp=None,
            log_prob_min_clamp=None,
        ),
    )

    # Sequence 0: prompt len 2, response len 3; Sequence 1: prompt len 1, response len 2.
    prompts = torch.nested.as_nested_tensor([torch.tensor([1, 2]), torch.tensor([3])], layout=torch.jagged)
    responses = torch.nested.as_nested_tensor([torch.tensor([10, 11, 12]), torch.tensor([20, 21])], layout=torch.jagged)
    response_mask_list = [torch.tensor([True, True, True]), torch.tensor([True, True])]
    old_lp_list = [torch.tensor([-0.5, -0.6, -0.7]), torch.tensor([-0.4, -0.8])]
    is_weights_list = [torch.tensor([1.5, 0.0, 2.0]), torch.tensor([0.25, 1.75])]
    advantages_list = [torch.tensor([0.5, -0.2, 0.3]), torch.tensor([-0.4, 0.6])]
    # Model outputs are left-shifted by 1 token relative to full prompt+response.
    student_lp_seq0 = torch.tensor([0.0, -0.45, -0.65, -0.6, 0.0], dtype=torch.float32)
    student_lp_seq1 = torch.tensor([-0.35, -0.85, 0.0], dtype=torch.float32)
    teacher_lp_list = [
        torch.tensor([[0.0], [-0.3], [-0.4], [-0.9], [0.0]]),
        torch.tensor([[-0.2], [-1.0], [0.0]]),
    ]

    def _make_batch(nested_is_weights: bool):
        is_weights = torch.nested.as_nested_tensor(is_weights_list, layout=torch.jagged)
        if not nested_is_weights:
            is_weights = is_weights.to_padded_tensor(0.0)
        batch = TensorDict(
            {
                "prompts": prompts,
                "responses": responses,
                "response_mask": torch.nested.as_nested_tensor(response_mask_list, layout=torch.jagged),
                "old_log_probs": torch.nested.as_nested_tensor(old_lp_list, layout=torch.jagged),
                "advantages": torch.nested.as_nested_tensor(advantages_list, layout=torch.jagged),
                "rollout_is_weights": is_weights,
                "teacher_logprobs": torch.nested.as_nested_tensor(teacher_lp_list, layout=torch.jagged),
            },
            batch_size=[2],
        )
        tu.assign_non_tensor(batch, dp_size=1, batch_num_tokens=5, global_batch_size=2)
        s0 = student_lp_seq0.clone().requires_grad_(True)
        s1 = student_lp_seq1.clone().requires_grad_(True)
        student_nested = torch.nested.as_nested_tensor([s0, s1], layout=torch.jagged)
        return batch, {"log_probs": student_nested}, (s0, s1)

    nested_data, nested_out, (nested_s0, nested_s1) = _make_batch(nested_is_weights=True)
    padded_data, padded_out, (padded_s0, padded_s1) = _make_batch(nested_is_weights=False)

    nested_loss, nested_metrics = distillation_ppo_loss(actor, config, nested_out, nested_data)
    padded_loss, padded_metrics = distillation_ppo_loss(actor, config, padded_out, padded_data)

    torch.testing.assert_close(nested_loss, padded_loss)
    nested_loss.backward()
    padded_loss.backward()
    torch.testing.assert_close(nested_s0.grad, padded_s0.grad)
    torch.testing.assert_close(nested_s1.grad, padded_s1.grad)

    assert set(nested_metrics.keys()) == set(padded_metrics.keys())
    for key in ("distillation/pg_clipfrac", "distillation/ppo_kl", "distillation/pg_clipfrac_lower"):
        assert key in nested_metrics
        assert nested_metrics[key] == pytest.approx(padded_metrics[key])

    # Confirm rollout_is_weights actually affects the distillation loss vs unweighted run.
    unweighted_data, unweighted_out, _ = _make_batch(nested_is_weights=False)
    del unweighted_data["rollout_is_weights"]
    unweighted_loss, _ = distillation_loss(actor, config, unweighted_out, unweighted_data)
    weighted_loss, _ = distillation_loss(actor, config, nested_out, nested_data)
    assert not torch.allclose(weighted_loss, unweighted_loss)
