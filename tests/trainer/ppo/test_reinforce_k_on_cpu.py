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

"""CPU tests for the REINFORCE-K policy loss and V1 rollout bypass."""

import math
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hydra import compose, initialize_config_dir
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla, get_policy_loss_fn
from verl.utils.logger.metric import Metric
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import left_right_2_no_padding
from verl.utils.tensor.torch_functional import allgather_dict_into_dict
from verl.workers.config.actor import ActorConfig, PolicyLossConfig
from verl.workers.config.rollout_correction import RolloutCorrectionConfig
from verl.workers.engine.utils import postprocess_batch_func
from verl.workers.utils.losses import ppo_loss


def _actor(policy_loss):
    return ActorConfig(strategy="fsdp", rollout_n=1, ppo_micro_batch_size_per_gpu=1, policy_loss=policy_loss)


def test_default_policy_loss_is_vanilla():
    config = _actor(PolicyLossConfig())
    assert config.policy_loss.loss_mode == "vanilla"
    loss_fn = get_policy_loss_fn(config.policy_loss.loss_mode)
    assert loss_fn is compute_policy_loss_vanilla
    old = torch.tensor([[-1.0, -1.0, -3.0, -1.0]])
    current = torch.tensor([[-1.0, -1.0, -2.0, -1.0]], requires_grad=True)
    advantages = torch.tensor([[2.0, -1.0, 1.0, 9.0]])
    mask = torch.tensor([[True, True, True, False]])
    loss, _ = loss_fn(old, current, advantages, mask, config=config)
    loss.backward()
    # The third token is clipped and the fourth is padding.
    assert torch.equal(loss, torch.tensor([-2.0, 1.0, -1.2, 0.0]).sum() / 3)
    assert torch.equal(current.grad, torch.tensor([[-2.0, 1.0, 0.0, 0.0]]) / 3)


@pytest.mark.parametrize("beta", [0.0, 0.35])
@pytest.mark.parametrize("weighted", [False, True])
def test_reinforce_k_loss_and_gradient(beta, weighted):
    policy = PolicyLossConfig(loss_mode="reinforce_k", reinforce_k_beta=beta)
    config = _actor(policy)
    loss_fn = get_policy_loss_fn(policy.loss_mode)
    old = torch.tensor([[-3.0, -0.5, -2.0], [-1.0, -2.0, -1.0]], dtype=torch.float64)
    current = torch.tensor([[-0.5, -2.5, -1.5], [-1.5, -2.0, -0.5]], dtype=torch.float64, requires_grad=True)
    advantages = torch.tensor([[1.5, -0.7, 2.0], [-1.0, 0.0, 8.0]], dtype=torch.float64)
    mask = torch.tensor([[True, True, True], [True, False, False]])
    weights = torch.tensor([[0.25, 2.0, 0.5], [1.25, 3.0, 1.0]]) if weighted else None
    if weighted:
        config.global_batch_info.update(dp_size=2, batch_num_tokens=12)
    loss, metrics = loss_fn(old, current, advantages, mask, config=config, rollout_is_weights=weights)

    log_w = current.detach() - old
    reward = -log_w.exp() * advantages
    quad_kl = 0.5 * log_w.square()
    scale = weights.double() * 2 / 12 if weighted else 1 / mask.sum().item()
    expected_loss = ((reward + beta * quad_kl) * scale)[mask].sum()
    expected_grad = ((reward + beta * log_w) * scale).masked_fill(~mask, 0.0)
    torch.testing.assert_close(loss, expected_loss, rtol=1e-12, atol=1e-12)
    loss.backward()
    torch.testing.assert_close(current.grad, expected_grad, rtol=1e-12, atol=1e-12)
    assert torch.count_nonzero(current.grad[~mask]) == 0
    assert metrics["actor/pg_clipfrac"] == 0.0
    assert metrics["actor/ppo_kl"] == pytest.approx(-log_w[mask].mean().item())
    assert metrics["actor/reinforce_k_quad_kl"] == pytest.approx(quad_kl[mask].mean().item())
    assert all(isinstance(value, float) for value in metrics.values())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_reinforce_k_unclipped_ratio_and_padding(dtype):
    policy = PolicyLossConfig(loss_mode="reinforce_k")
    assert policy.reinforce_k_beta == 0.0
    old = torch.tensor([[-23.0, -1000.0]], dtype=dtype)
    current = torch.tensor([[-1.0, -1.0]], dtype=dtype, requires_grad=True)
    mask = torch.tensor([[1.0, 0.0]])
    # Scale the advantage so the gradient fits in fp16 even though exp(22) does not.
    adv = torch.full_like(old, 2.0**-18)
    loss, _ = get_policy_loss_fn(policy.loss_mode)(old, current, adv, mask, config=_actor(policy))
    loss.backward()
    expected = -torch.tensor(22.0).exp() * 2.0**-18
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(current.grad, torch.tensor([[expected, 0.0]], dtype=dtype))


def test_reinforce_k_rejects_negative_beta():
    policy = PolicyLossConfig(loss_mode="reinforce_k", reinforce_k_beta=-0.1)
    x = torch.ones(1, 2)
    with pytest.raises(ValueError, match="reinforce_k_beta"):
        get_policy_loss_fn(policy.loss_mode)(x, x, x, x, config=_actor(policy))


@pytest.mark.parametrize("shape, dtype", [((2, 3), torch.float16), ((2, 0), torch.bool)])
@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-mean"])
@pytest.mark.parametrize("loss_mode", ["reinforce_k", "bypass_mode"])
def test_reinforce_k_empty_mask(shape, dtype, mode, loss_mode):
    correction = RolloutCorrectionConfig(bypass_mode=True, loss_type="reinforce_k")
    config = _actor(PolicyLossConfig(loss_mode=loss_mode, reinforce_k_beta=0.5, rollout_correction=correction))
    current = torch.zeros(shape, requires_grad=True)
    old = torch.full(shape, -1000.0)
    mask = torch.zeros(shape, dtype=dtype)
    loss, metrics = get_policy_loss_fn(loss_mode)(old, current, torch.ones(shape), mask, mode, config)
    loss.backward()
    assert loss.item() == 0.0
    assert torch.equal(current.grad, torch.zeros_like(current))
    assert all(value == 0.0 for value in metrics.values())


def _worker_loss(config, old, current, adv, mask, *, dp_size=1, batch_num_tokens=2, global_batch_size=1):
    data = TensorDict(
        {
            "prompts": torch.zeros(1, 2, dtype=torch.long),
            "responses": torch.zeros(1, 2, dtype=torch.long),
            "input_ids": torch.zeros(1, 4, dtype=torch.long),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
            "position_ids": torch.arange(4).unsqueeze(0),
            "response_mask": mask,
            "old_log_probs": old,
            "advantages": adv,
        },
        batch_size=[1],
    )
    tu.assign_non_tensor(data, dp_size=dp_size, batch_num_tokens=batch_num_tokens, global_batch_size=global_batch_size)
    output = {"log_probs": torch.nested.as_nested_tensor([current], layout=torch.jagged)}
    return ppo_loss(config, output, left_right_2_no_padding(data))


@pytest.mark.parametrize("loss_mode", ["reinforce_k", "bypass_mode"])
def test_reinforce_k_v1_worker_uses_rollout_ratio_once(loss_mode):
    config_dir = Path(__file__).resolve().parents[3] / "verl" / "trainer" / "config"
    overrides = [
        "actor_rollout_ref.rollout.calculate_log_probs=true",
        "algorithm.rollout_correction.bypass_mode=true",
        f"actor_rollout_ref.actor.policy_loss.loss_mode={loss_mode}",
        "+actor_rollout_ref.actor.policy_loss.reinforce_k_beta=0.25",
    ]
    if loss_mode == "bypass_mode":
        overrides += [
            "algorithm.rollout_correction.loss_type=reinforce_k",
            "algorithm.rollout_correction.rollout_is=token",
            "+actor_rollout_ref.actor.policy_loss.rollout_correction=${algorithm.rollout_correction}",
        ]
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="ppo_trainer", overrides=overrides)
    policy = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor.policy_loss)
    old = torch.tensor([[-3.0, -1.0]])
    adv = torch.tensor([[1.0, -2.0]])
    current = torch.tensor([-9.0, -1.0, -2.0, -9.0], requires_grad=True)
    loss, metrics = _worker_loss(_actor(policy), old, current, adv, torch.ones_like(old, dtype=torch.bool))

    # Only positions 1 and 2 predict response tokens. The first ratio exceeds the default IS cap.
    log_w = current[1:3] - old
    # Algorithm 1's detached-weight surrogate has the same gradient under the same reduction.
    paper_loss = (-adv * log_w.exp().detach() * current[1:3] + 0.125 * log_w.square()).mean()
    expected_grad = torch.autograd.grad(paper_loss, current)[0]
    torch.testing.assert_close(loss, (-adv * log_w.exp() + 0.125 * log_w.square()).mean())
    loss.backward()
    torch.testing.assert_close(current.grad, expected_grad)
    assert metrics["actor/reinforce_k_quad_kl"].aggregate() == pytest.approx(1.25)


def _reinforce_k_padding_worker(rank, rendezvous_file, rollout_is):
    dist.init_process_group(
        backend="gloo", init_method=f"file://{rendezvous_file}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        correction = RolloutCorrectionConfig(
            bypass_mode=True, loss_type="reinforce_k", rollout_is=rollout_is, rollout_is_batch_normalize=True
        )
        config = _actor(PolicyLossConfig(loss_mode="bypass_mode", reinforce_k_beta=0.25, rollout_correction=correction))
        old = torch.tensor([[-3.0, -1.0]])
        adv = torch.tensor([[1.0, -2.0]])
        outputs = []
        # Three real rows, padded to two one-row micro-batches per rank.
        for shift in ((0.0, 0.25), (-0.5, None))[rank]:
            mask = torch.full_like(old, shift is not None, dtype=torch.bool)
            current = torch.tensor([-9.0, -3.0, -1.0, -9.0])
            if shift is not None:
                current[1:3] += shift
            current.requires_grad_()
            loss, metrics = _worker_loss(
                config, old, current, adv, mask, dp_size=2, batch_num_tokens=6, global_batch_size=3
            )
            loss.backward()
            outputs.append({"metrics": metrics})

            if shift is None:
                assert loss.item() == 0.0
                assert torch.equal(current.grad, torch.zeros_like(current))
            else:
                log_w = current.detach()[1:3] - old
                reward = -log_w.exp() * adv
                torch.testing.assert_close(loss, (reward + 0.125 * log_w.square()).sum() / 3)
                torch.testing.assert_close(current.grad[1:3], ((reward + 0.25 * log_w) / 3).squeeze(0))
                assert "rollout_corr/rollout_is_batch_norm_factor" not in metrics

        # After backward both ranks must reach the same collective, then reduce the worker's accumulated metrics.
        dist.barrier()
        local = postprocess_batch_func(outputs, indices=None, data=TensorDict({}, batch_size=[2]))
        gathered = allgather_dict_into_dict(local["metrics"], group=dist.group.WORLD)
        combined = {key: Metric.aggregate_dp(values) for key, values in gathered.items()}
        # Sequence IS multiplies both token ratios. Only the three observed micro-batches count.
        exponent = 2 if rollout_is == "sequence" else 1
        expected = sum(math.exp(exponent * shift) for shift in (0.0, 0.25, -0.5)) / 3
        assert combined["rollout_corr/rollout_is_mean"] == pytest.approx(expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rollout_is", ["token", "sequence"])
def test_reinforce_k_bypass_with_padding_only_rank(tmp_path, rollout_is):
    mp.spawn(_reinforce_k_padding_worker, args=(str(tmp_path / "rdzv"), rollout_is), nprocs=2)
