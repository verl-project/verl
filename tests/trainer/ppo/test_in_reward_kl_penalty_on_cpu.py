# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""In-reward KL penalty: only k1 gives the reverse-KL policy gradient.

With ``algorithm.use_kl_in_reward=True`` the penalty is detached and reaches the policy only through
the policy gradient, so the relevant quantity is the exact on-policy expected gradient
``sum_y pi(y) r(y) grad log pi(y)`` over one-token responses, compared with ``-grad KL(pi || pi_ref)``.
"""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

import verl.trainer.utils.config as config_utils
from verl import DataProto
from verl.trainer.config import AlgoConfig
from verl.trainer.config.algorithm import validate_in_reward_kl_penalty
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import FixedKLController
from verl.trainer.ppo.trainer_utils import apply_kl_penalty

ACCEPTED = ["kl", "k1", "kl+", "k1+"]
REJECTED = ["abs", "mse", "k2", "low_var_kl", "k3", "mse+", "k2+", "low_var_kl+", "k3+", "full"]


def _batch(logp, ref_logp):
    v = logp.numel()
    return DataProto(
        batch=TensorDict(
            {
                "old_log_probs": logp.detach().view(v, 1).clone(),
                "ref_log_prob": ref_logp.view(v, 1).clone(),
                "response_mask": torch.ones(v, 1, dtype=logp.dtype),
                "token_level_scores": torch.zeros(v, 1, dtype=logp.dtype),
            },
            batch_size=[v],
        )
    )


def _expected_pg(z, ref_logp, reward_fn):
    """Exact on-policy expected policy-gradient direction for one-token responses."""
    logp = torch.log_softmax(z, 0)
    r = reward_fn(logp)
    return torch.autograd.grad((logp.exp().detach() * r * logp).sum(), z)[0]


def _neg_kl_grad(z, ref_logp):
    logp = torch.log_softmax(z, 0)
    return -torch.autograd.grad((logp.exp() * (logp - ref_logp)).sum(), z)[0]


@pytest.mark.parametrize("kl_penalty", ACCEPTED)
def test_k1_is_accepted(kl_penalty):
    validate_in_reward_kl_penalty(kl_penalty)
    assert AlgoConfig(use_kl_in_reward=True, kl_penalty=kl_penalty).kl_penalty == kl_penalty


@pytest.mark.parametrize("kl_penalty", REJECTED)
def test_other_estimators_are_rejected_in_reward(kl_penalty):
    with pytest.raises(ValueError, match="use_kl_loss"):
        AlgoConfig(use_kl_in_reward=True, kl_penalty=kl_penalty)

    logp = torch.log_softmax(torch.randn(4, dtype=torch.float64), 0)
    with pytest.raises(ValueError, match="reverse-KL policy gradient"):
        apply_kl_penalty(_batch(logp, logp), FixedKLController(kl_coef=1.0), kl_penalty=kl_penalty)


@pytest.mark.parametrize("kl_penalty", REJECTED)
def test_kl_penalty_is_unconstrained_without_in_reward_kl(kl_penalty):
    assert AlgoConfig(use_kl_in_reward=False, kl_penalty=kl_penalty).kl_penalty == kl_penalty
    assert AlgoConfig().kl_penalty == "kl"


@pytest.mark.parametrize(
    ("use_kl_in_reward", "kl_penalty", "raises"),
    [(True, "low_var_kl", True), (True, "kl", False), (False, "low_var_kl", False)],
)
def test_validate_config_checks_in_reward_estimator(monkeypatch, use_kl_in_reward, kl_penalty, raises):
    monkeypatch.setattr(
        config_utils, "omega_conf_to_dataclass", lambda cfg: SimpleNamespace(validate=lambda *args: None)
    )
    monkeypatch.setattr(config_utils, "_validate_router_replay_config", lambda *args: None)
    cfg = OmegaConf.create(
        {
            "trainer": {"n_gpus_per_node": 1, "nnodes": 1},
            "data": {"train_batch_size": 1},
            "algorithm": {"use_kl_in_reward": use_kl_in_reward, "kl_penalty": kl_penalty},
            "actor_rollout_ref": {
                "actor": {"use_dynamic_bsz": True, "use_kl_loss": False, "policy_loss": {}},
                "model": {},
                "rollout": {"val_kwargs": {"do_sample": False}},
            },
        }
    )
    if raises:
        with pytest.raises(ValueError, match="use_kl_in_reward=True"):
            config_utils.validate_config(cfg, use_reference_policy=True, use_critic=False)
    else:
        config_utils.validate_config(cfg, use_reference_policy=True, use_critic=False)


@pytest.mark.parametrize("seed", range(5))
def test_k1_in_reward_gives_exact_reverse_kl_gradient(seed):
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(8, generator=gen, dtype=torch.float64).requires_grad_()
    ref_logp = torch.log_softmax(torch.randn(8, generator=gen, dtype=torch.float64), 0)

    def reward(logp):
        data, _ = apply_kl_penalty(_batch(logp, ref_logp), FixedKLController(kl_coef=1.0), kl_penalty="kl")
        return data.batch["token_level_rewards"].view(-1)

    torch.testing.assert_close(_expected_pg(z, ref_logp, reward), _neg_kl_grad(z, ref_logp), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kl_penalty", ["mse", "low_var_kl"])
def test_second_order_estimators_lose_the_kl_gradient_near_the_reference(kl_penalty):
    """Why k2/k3 are rejected: as rewards they are O(d^2), so their expected PG vanishes near pi_ref."""
    ratios = []
    for eps in (0.1, 0.01):
        gen = torch.Generator().manual_seed(0)
        ref_logits = torch.randn(8, generator=gen, dtype=torch.float64)
        ref_logp = torch.log_softmax(ref_logits, 0)
        z = (ref_logits + eps * torch.randn(8, generator=gen, dtype=torch.float64)).requires_grad_()

        def reward(logp, ref_logp=ref_logp):
            return -core_algos.kl_penalty(logp.detach(), ref_logp, kl_penalty=kl_penalty)

        ratios.append((_expected_pg(z, ref_logp, reward).norm() / _neg_kl_grad(z, ref_logp).norm()).item())

    # k1 would give a ratio of exactly 1 at every eps; here it shrinks roughly linearly with eps.
    assert ratios[0] < 0.2
    assert ratios[1] < 0.2 * ratios[0]
