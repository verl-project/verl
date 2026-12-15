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

"""CPU coverage for the TRIAGE policy loss (https://arxiv.org/abs/2610.07043)."""

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import compute_policy_loss_triage
from verl.trainer.utils.config import _validate_triage_config
from verl.utils.logger.metric import AggregationType
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config.actor import ActorConfig, PolicyLossConfig, TriageConfig
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.triage import compute_gate_weights, count_segments


def _actor_config(loss_agg_mode="token-mean", **triage):
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode=loss_agg_mode,
        policy_loss=PolicyLossConfig(loss_mode="triage", triage=TriageConfig(**triage)),
    )


def test_gate_tail_count_and_segment_advantage():
    # Each mean gap is zero. One or two tail tokens trigger different weights in the first two segments.
    delta = torch.tensor([[-2.0, 1.0, 1.0, -2.0, -2.0, 4.0, -2.0, 1.0, 1.0]], requires_grad=True)
    adv = torch.tensor([[1, -1, -1, -1, -1, -1, -1, 1, 1]])
    weights, gated = compute_gate_weights(delta, adv, torch.ones_like(adv), TriageConfig(gate_segment_size=3))
    raw = torch.tensor([[0.55, 1, 1, 0.1, 0.1, 1, 1, 1, 1]])
    torch.testing.assert_close(weights, raw / raw.mean())
    torch.testing.assert_close(gated, raw < 1)
    assert not weights.requires_grad


@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-mean"])
@pytest.mark.parametrize("dp_size", [1, 2])
def test_update_loss_and_gradient_across_microbatches_and_ranks(mode, dp_size):
    # Split one update into two micro-batches or two DP ranks, with unequal token counts.
    cfg = _actor_config(mode, gate_segment_size=2, repair_segment_size=3)
    mask = torch.tensor([[0, 1, 1, 1, 1, 1, 1], [1, 0, 1, 0, 0, 0, 1]], dtype=torch.bool)
    adv = torch.tensor([[-1.0], [1.0]]).expand_as(mask)
    delta = torch.tensor([[0, -0.4, 0, -1.2, 0, -0.1, 0], [-0.3, 0, 0.1, 0, 0, 0, 0.1]])
    current = torch.full_like(delta, -3.0, requires_grad=True)
    old = current.detach() - 0.05
    rollout = (current.detach() - delta).masked_fill(~mask, float("-inf")).requires_grad_()
    tis = torch.linspace(0.5, 1.5, delta.numel()).reshape_as(delta)
    segments = count_segments(mask, 3).item()
    assert segments == 4  # The fully masked middle segment in row 2 is excluded.
    cfg.global_batch_info.update(dp_size=dp_size, batch_num_tokens=mask.sum(), global_batch_size=2)
    losses, fractions = [], []
    for row in (slice(0, 1), slice(1, 2)):
        loss, metrics = compute_policy_loss_triage(
            old[row], current[row], adv[row], mask[row], mode, cfg, tis[row], rollout[row], segments
        )
        losses.append(loss)
        fractions.append(metrics["actor/triage_gated_token_frac"])
    assert (sum(fractions) / dp_size).item() == pytest.approx(2 / 9)
    actual = sum(losses) / dp_size

    # Ratios are inside the PPO clip range. Only the first row is gated.
    gate = torch.ones_like(delta)
    gate[0, 1:] = torch.tensor([0.3, 1, 0.1, 1, 1, 1])
    gate[0, 1:] /= gate[0, 1:].mean()
    tokens = -adv * (current - old).exp() * gate * tis * mask
    expected = tokens.sum() / mask.sum() if mode == "token-mean" else (tokens.sum(1) / mask.sum(1)).mean()
    # Repair acts on the mean of both valid tokens, including the one with a positive gap.
    gap = (current[1, [0, 2]] - rollout.detach()[1, [0, 2]]).mean()
    beta = cfg.policy_loss.triage.repair_huber_beta
    penalty = beta**2 * (torch.sqrt(1 + ((-0.03 - gap) / beta).square()) - 1)
    expected = expected + 0.015 * penalty / 4
    torch.testing.assert_close(actual, expected)
    actual.backward()
    torch.testing.assert_close(current.grad, torch.autograd.grad(expected, current)[0], atol=1e-7, rtol=1e-6)
    assert rollout.grad is None


def test_ppo_loss_passes_rollout_and_update_segment_count():
    data = TensorDict(
        {
            "prompts": torch.ones(1, 1, dtype=torch.long),
            "responses": torch.ones(1, 2, dtype=torch.long),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "response_mask": torch.ones(1, 2, dtype=torch.long),
            "advantages": torch.ones(1, 2),
            "old_log_probs": torch.full((1, 2), -2.0),
            "rollout_log_probs": torch.full((1, 2), -1.0),
        },
        batch_size=[1],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=4, global_batch_size=2)
    output = {"log_probs": torch.full((3,), -2.0)}
    loss, _ = ppo_loss(_actor_config(repair_coef=0), output, data)
    assert loss.item() == pytest.approx(-0.5)
    with pytest.raises(ValueError, match="segment count"):
        ppo_loss(_actor_config(), output, data)
    tu.assign_non_tensor(data, triage_repair_segments=2)
    loss, metrics = ppo_loss(_actor_config(), output, data)
    repair = metrics["actor/triage_repair_loss"]
    assert repair.aggregation == metrics["actor/triage_gated_token_frac"].aggregation == AggregationType.SUM
    assert repair.aggregate() > 0
    assert loss.item() == pytest.approx(-0.5 + 0.015 * repair.aggregate())


@pytest.mark.parametrize(
    "calculate, correction, message",
    [
        (False, {}, "calculate_log_probs"),
        (True, {"bypass_mode": True}, None),
        (True, {"bypass_mode": True, "loss_type": "reinforce"}, "loss_type"),
        (True, {"bypass_mode": True, "rollout_rs": "token_k1"}, "rollout_rs"),
    ],
)
def test_triage_rollout_config(calculate, correction, message):
    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {"policy_loss": {"loss_mode": "triage"}},
                "rollout": {"calculate_log_probs": calculate},
            },
            "algorithm": {"rollout_correction": correction},
        }
    )
    if message is None:
        _validate_triage_config(cfg)
    else:
        with pytest.raises(ValueError, match=message):
            _validate_triage_config(cfg)
