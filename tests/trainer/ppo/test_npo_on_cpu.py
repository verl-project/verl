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
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.trainer.ppo import npo
from verl.trainer.ppo.utils import Role, need_reference_policy
from verl.trainer.utils.config import _validate_npo_config
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config.actor import PolicyLossConfig, is_npo

VOCAB, K = 11, 4


def _sampler_head(logits, k=K):
    """Top-k head of a sampler with these logits."""
    log_probs = torch.log_softmax(logits.double(), -1)
    values, ids = log_probs.topk(k, -1)
    return ids, values.float()


def _reference(logits, anchor_logits, ids, log_mu, sampled):
    """The statistics by direct enumeration of the partition {head tokens, tail}, in FP64."""
    out = []
    for row in range(logits.shape[0]):
        mu = log_mu[row].double().exp()
        tail_ids = [v for v in range(VOCAB) if v not in ids[row].tolist()]
        mu = torch.cat([mu, (1 - mu.sum()).reshape(1)])

        def partition(row_logits, head=ids[row], tail=tail_ids):
            p = torch.softmax(row_logits.double(), -1)
            return torch.cat([p[head], p[tail].sum().reshape(1)]).log()

        pi, phi = partition(logits[row]), partition(anchor_logits[row])
        kl_pi, kl_phi = (mu * (mu.log() - pi)).sum(), (mu * (mu.log() - phi)).sum()
        d = pi - phi
        var = (mu * (d - (mu * d).sum()) ** 2).sum()
        log_ratio = (torch.log_softmax(logits[row].double(), -1) - torch.log_softmax(anchor_logits[row].double(), -1))[
            sampled[row]
        ]
        out.append((log_ratio + kl_pi - kl_phi, var))
    return torch.stack([h for h, _ in out]), torch.stack([v for _, v in out])


def test_partition_statistics_match_direct_enumeration_and_backpropagate():
    torch.manual_seed(0)
    n = 9
    sampler, anchor_logits = torch.randn(n, VOCAB), torch.randn(n, VOCAB)
    logits = torch.randn(n, VOCAB, dtype=torch.float64, requires_grad=True)
    ids, log_mu = _sampler_head(sampler)
    sampled = torch.randint(0, VOCAB, (n,))

    anchor = npo.partition_statistics(anchor_logits, ids, log_mu, sampled)
    assert anchor["head_log_probs"].shape == (n, K) and not anchor["kl"].requires_grad
    # two rows per chunk: the result does not depend on the chunking
    policy = npo.partition_statistics(
        logits, ids, log_mu, sampled, None, anchor["head_log_probs"].double(), anchor["tail_log_prob"].double(), 2
    )
    h = policy["log_probs"] - anchor["log_probs"] + policy["kl"] - anchor["kl"]
    h_ref, var_ref = _reference(logits, anchor_logits.double(), ids, log_mu, sampled)
    torch.testing.assert_close(h, h_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(policy["var"], var_ref, atol=1e-5, rtol=1e-5)
    assert (policy["var"] >= 0).all() and (policy["kl"] >= -1e-9).all()

    advantages = torch.randn(n, dtype=torch.float64)
    (grad,) = torch.autograd.grad((-advantages * h + policy["var"] / 2).sum(), logits)
    (grad_ref,) = torch.autograd.grad((-advantages * h_ref + var_ref / 2).sum(), logits)
    torch.testing.assert_close(grad, grad_ref, atol=1e-6, rtol=1e-5)


def test_policy_at_the_anchor_has_zero_variance_and_plain_policy_gradient():
    torch.manual_seed(1)
    logits = torch.randn(5, VOCAB, dtype=torch.float64, requires_grad=True)
    ids, log_mu = _sampler_head(torch.randn(5, VOCAB))
    sampled = ids[:, 0]
    anchor = npo.partition_statistics(logits.detach(), ids, log_mu, sampled)
    policy = npo.partition_statistics(
        logits, ids, log_mu, sampled, None, anchor["head_log_probs"].double(), anchor["tail_log_prob"].double()
    )
    torch.testing.assert_close(policy["var"], torch.zeros(5, dtype=torch.float64), atol=1e-12, rtol=0)
    (grad_var,) = torch.autograd.grad(policy["var"].sum(), logits, retain_graph=True)
    torch.testing.assert_close(grad_var, torch.zeros_like(grad_var), atol=1e-5, rtol=0)
    # d h / d logits = one_hot(a) - pi + (pi - mu) on the partition: the score, centred by the sampler
    (grad_h,) = torch.autograd.grad((policy["log_probs"] + policy["kl"]).sum(), logits)
    assert torch.isfinite(grad_h).all() and grad_h.abs().sum() > 0


def test_full_and_complete_heads_have_no_tail():
    torch.manual_seed(2)
    logits = torch.randn(3, VOCAB)
    ids, log_mu = _sampler_head(torch.randn(3, VOCAB), k=VOCAB)
    full = npo.partition_statistics(logits, ids, log_mu, ids[:, 0])
    expected = (log_mu.double().exp() * (log_mu.double() - torch.log_softmax(logits.double(), -1).gather(-1, ids))).sum(
        -1
    )
    torch.testing.assert_close(full["kl"], expected, atol=1e-5, rtol=1e-5)
    # a truncated sampler (top-k sampling) whose head carries all of its mass
    ids, log_mu = _sampler_head(torch.randn(3, VOCAB))
    log_mu = log_mu - log_mu.double().logsumexp(-1, keepdim=True).float()
    complete = npo.partition_statistics(logits, ids, log_mu, ids[:, 0], torch.ones(3, dtype=torch.bool))
    assert torch.isfinite(complete["kl"]).all() and torch.isfinite(complete["tail_log_prob"]).all()
    with pytest.raises(ValueError, match="at most one"):
        npo.partition_statistics(logits, ids, log_mu + 0.1, ids[:, 0])


def test_anchor_swap_follows_the_recursion_and_restores_policy():
    torch.manual_seed(3)
    policy = torch.nn.Linear(3, 2).to(torch.bfloat16)
    beta, alpha = 0.9, 0.7
    slow = npo.init_slow_average(policy)
    m = {k: v.detach().float().clone() for k, v in policy.named_parameters()}
    for _ in range(5):
        with torch.no_grad():
            for p in policy.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        npo.update_slow_average(policy, slow, beta)
        before = {k: v.detach().clone() for k, v in policy.named_parameters()}
        with npo.anchor_weights(policy, slow, alpha):
            for name, param in policy.named_parameters():
                m[name] = beta * m[name] + (1 - beta) * before[name].float()
                expected = (alpha * before[name].float() + (1 - alpha) * m[name]).to(torch.bfloat16)
                torch.testing.assert_close(param.data, expected, atol=0, rtol=0)
        for name, param in policy.named_parameters():
            assert torch.equal(param.data, before[name])
    assert all(value.dtype == torch.float32 and value.device.type == "cpu" for value in slow.values())
    # Exceptions inside the context still restore theta.
    before = {k: v.detach().clone() for k, v in policy.named_parameters()}
    with pytest.raises(RuntimeError, match="boom"), npo.anchor_weights(policy, slow, alpha):
        raise RuntimeError("boom")
    for name, param in policy.named_parameters():
        assert torch.equal(param.data, before[name])
    with pytest.raises(ValueError, match="zero dropout"):
        npo.validate_no_dropout(torch.nn.Sequential(torch.nn.Dropout(0.1)))
    npo.validate_no_dropout(torch.nn.Sequential(torch.nn.Dropout(0.0), torch.nn.Linear(2, 2)))


def _nested(rows):
    return torch.nested.as_nested_tensor(rows, layout=torch.jagged)


def _micro_batch(prompt_lens, response_lens, seed=0):
    """A packed micro-batch as the FSDP engine passes it to the loss function."""
    generator = torch.Generator().manual_seed(seed)
    lengths = [p + r for p, r in zip(prompt_lens, response_lens, strict=True)]
    total = sum(lengths)
    sampler = torch.randn(total, VOCAB, generator=generator)
    ids, log_mu = _sampler_head(sampler)
    input_ids = torch.randint(0, VOCAB, (total,), generator=generator)
    split = lambda values: _nested(list(values.split(lengths)))  # noqa: E731
    data = TensorDict(
        {
            "input_ids": split(input_ids),
            "prompts": _nested([torch.zeros(p, dtype=torch.long) for p in prompt_lens]),
            "responses": _nested([torch.zeros(r, dtype=torch.long) for r in response_lens]),
            "response_mask": _nested([torch.ones(r) for r in response_lens]),
            "advantages": _nested([torch.full((r,), a) for r, a in zip(response_lens, (1.5, -0.5), strict=True)]),
            "rollout_topk_ids": split(ids.int()),
            "rollout_topk_log_probs": split(log_mu),
        },
        batch_size=len(lengths),
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=None)
    return data, total


def test_loss_function_runs_anchor_capture_then_policy_update():
    data, total = _micro_batch(prompt_lens=(3, 2), response_lens=(4, 5))
    offsets = data["input_ids"].offsets()
    anchor_logits = torch.randn(1, total, VOCAB, generator=torch.Generator().manual_seed(7))
    logits = torch.randn(1, total, VOCAB, generator=torch.Generator().manual_seed(8), requires_grad=True)

    # 1. the anchor forward of the batch (engine: no-grad forward with the capture flag)
    tu.assign_non_tensor(data, npo_capture=True)
    with torch.no_grad():
        captured = npo.npo_ppo_loss(data=data, student_logits=anchor_logits)
    assert set(captured) == {"log_probs", "npo_ref_kl", "npo_ref_head_log_probs", "npo_ref_tail_log_prob"}
    captured = {k: torch.nested.nested_tensor_from_jagged(v.squeeze(0), offsets) for k, v in captured.items()}
    loss, metrics = npo.npo_ppo_loss(model_output=captured, data=data)
    assert loss.item() == 0 and metrics == {}

    # 2. what the trainer stores for the update: the anchor outputs, ref_log_prob in response layout
    from verl.utils.tensor.padding import no_padding_2_padding

    ref_log_prob = no_padding_2_padding(captured["log_probs"], data)
    lengths = data["responses"].offsets().diff().tolist()
    data["ref_log_prob"] = _nested([ref_log_prob[i, :n] for i, n in enumerate(lengths)])
    for key in ("npo_ref_kl", "npo_ref_head_log_probs", "npo_ref_tail_log_prob"):
        data[key] = captured[key]
    tu.assign_non_tensor(data, npo_capture=False)

    # 3. the policy update
    outputs = npo.npo_ppo_loss(data=data, student_logits=logits)
    assert set(outputs) == {"log_probs", "npo_kl", "npo_var"}
    model_output = {k: torch.nested.nested_tensor_from_jagged(v.squeeze(0), offsets) for k, v in outputs.items()}
    loss, metrics = npo.npo_ppo_loss(model_output=model_output, data=data)

    # direct evaluation on the rows that predict response tokens
    ids = data["rollout_topk_ids"].values().long()
    sampled = data["input_ids"].values().roll(-1)
    h, var = _reference(logits[0], anchor_logits[0].double(), ids, data["rollout_topk_log_probs"].values(), sampled)
    rows, advantages = [], []
    start = 0
    for prompt, response, advantage in zip((3, 2), (4, 5), (1.5, -0.5), strict=True):
        rows += list(range(start + prompt - 1, start + prompt - 1 + response))
        advantages += [advantage] * response
        start += prompt + response
    advantages = torch.tensor(advantages, dtype=torch.float64)
    expected = (-advantages * h[rows] + var[rows] / 2).mean()
    torch.testing.assert_close(loss, expected, atol=1e-5, rtol=1e-5)
    (grad,) = torch.autograd.grad(loss, logits, retain_graph=True)
    (grad_ref,) = torch.autograd.grad(expected, logits)
    torch.testing.assert_close(grad.double(), grad_ref.double(), atol=1e-6, rtol=1e-4)
    assert math.isclose(metrics["actor/npo_var"].aggregate(), var[rows].mean().item(), rel_tol=1e-4, abs_tol=1e-6)
    assert {"actor/pg_loss", "actor/npo_kl", "actor/npo_anchor_kl", "actor/npo_log_ratio"} <= set(metrics)

    del data["npo_ref_head_log_probs"]
    with pytest.raises(RuntimeError, match="anchor forward"):
        npo.npo_ppo_loss(data=data, student_logits=logits)


def _config(**changes):
    config = OmegaConf.create(
        {
            "trainer": {"use_v1": True, "v1": {"trainer_mode": "separate_async"}},
            "algorithm": {"rollout_correction": {"bypass_mode": True}, "use_kl_in_reward": False},
            "actor_rollout_ref": {
                "model": {"use_fused_kernels": False},
                "actor": {
                    "strategy": "fsdp2",
                    "policy_loss": {"loss_mode": "npo"},
                    "loss_agg_mode": "token-mean",
                    "use_kl_loss": False,
                    "entropy_coeff": 0,
                    "ppo_epochs": 1,
                },
                "rollout": {"name": "vllm", "calculate_log_probs": True, "topk_log_probs": 128},
            },
        }
    )
    for key, value in changes.items():
        OmegaConf.update(config, key, value)
    return config


def test_config_validation_names_the_unmet_requirements():
    _validate_npo_config(_config())
    _validate_npo_config(
        _config(**{"actor_rollout_ref.actor.policy_loss.loss_mode": "vanilla", "trainer.use_v1": False})
    )
    for key, value, message in (
        ("actor_rollout_ref.rollout.topk_log_probs", 0, "topk_log_probs"),
        ("algorithm.rollout_correction.bypass_mode", False, "bypass_mode"),
        ("actor_rollout_ref.actor.strategy", "megatron", "strategy"),
        ("actor_rollout_ref.actor.loss_agg_mode", "seq-mean-token-mean", "token-mean"),
        ("actor_rollout_ref.actor.use_kl_loss", True, "use_kl_loss"),
        ("actor_rollout_ref.actor.ppo_epochs", 2, "ppo_epochs"),
        ("actor_rollout_ref.model.use_fused_kernels", True, "use_fused_kernels"),
        ("trainer.v1.trainer_mode", "colocate_async", "trainer_mode"),
    ):
        with pytest.raises(ValueError, match=message):
            _validate_npo_config(_config(**{key: value}))
    assert is_npo(_config().actor_rollout_ref)
    assert not is_npo(_config(**{"actor_rollout_ref.actor.policy_loss.loss_mode": "vanilla"}).actor_rollout_ref)
    assert not is_npo(OmegaConf.create({"rollout": {"temperature": 1.0}}))
    assert not is_npo(None)
    assert not need_reference_policy(_config())
    assert not need_reference_policy(_config(**{"actor_rollout_ref.actor.policy_loss.loss_mode": "vanilla"}))
    for name in ("npo_beta", "npo_alpha"):
        for value in (0.0, 1.0, 1.5):
            with pytest.raises(ValueError, match=name):
                PolicyLossConfig(**{name: value})
    assert (PolicyLossConfig().npo_beta, PolicyLossConfig().npo_alpha) == (0.99, 0.9)


@pytest.mark.parametrize("loss_mode,use_kl_loss", [("npo", False), ("vanilla", False), ("vanilla", True)])
def test_npo_uses_actor_worker_without_separate_ref_model(loss_mode, use_kl_loss):
    """NPO evaluates its anchor via weight swap on the actor worker: no RefPolicy worker is created."""
    from pathlib import Path

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    GlobalHydra.instance().clear()
    config_dir = Path(__file__).resolve().parents[3] / "verl/trainer/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(
            config_name="ppo_trainer",
            overrides=[
                f"actor_rollout_ref.actor.policy_loss.loss_mode={loss_mode}",
                f"actor_rollout_ref.actor.use_kl_loss={use_kl_loss}",
            ],
        )
    trainer = SimpleNamespace(config=config, _enable_hybrid_replicas=False)
    with patch("verl.trainer.ppo.v1.trainer_base.ResourcePoolManager"), patch("verl.trainer.ppo.v1.trainer_base.ray"):
        PPOTrainer._init_resource_pool_mgr(trainer)
    assert Role.Actor in trainer.role_worker_mapping
    assert (Role.RefPolicy in trainer.role_worker_mapping) == use_kl_loss


def test_zero_tail_with_neg_inf_tail_logits_has_finite_grad():
    logits = torch.tensor([[2.0, 1.0, float("-inf")]], dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([[0, 1]])
    log_mu = torch.tensor([[math.log(0.50003), math.log(0.50002)]], dtype=torch.float32)  # SGLang 1e-4 tol
    sampled = torch.tensor([0])
    anchor = npo.partition_statistics(logits.detach(), ids, log_mu, sampled, support_complete=torch.tensor([True]))
    policy = npo.partition_statistics(
        logits,
        ids,
        log_mu,
        sampled,
        support_complete=torch.tensor([True]),
        anchor_head_log_probs=anchor["head_log_probs"],
        anchor_tail_log_prob=anchor["tail_log_prob"],
    )
    assert anchor["tail_log_prob"].item() == 0.0
    (grad,) = torch.autograd.grad((policy["log_probs"] + policy["kl"] + policy["var"]).sum(), logits)
    assert torch.isfinite(grad).all() and grad[0, 2].item() == 0.0


def test_slow_average_checkpoint_roundtrip_and_validation(tmp_path):
    policy = torch.nn.Linear(3, 2)
    slow = npo.init_slow_average(policy)
    npo.save_slow_average(slow, str(tmp_path), rank=0)
    loaded = npo.load_slow_average(policy, str(tmp_path), rank=0)
    assert loaded is not None and all(torch.equal(loaded[k], slow[k]) for k in slow)
    assert npo.load_slow_average(policy, str(tmp_path / "missing"), rank=0) is None
    # Corrupt key set and shape must raise rather than silently falling back.
    torch.save({"weight": slow["weight"]}, tmp_path / "npo_slow_rank_0.pt")
    with pytest.raises(RuntimeError, match="keys"):
        npo.load_slow_average(policy, str(tmp_path), rank=0)
    torch.save({k: v.to(torch.bfloat16) for k, v in slow.items()}, tmp_path / "npo_slow_rank_0.pt")
    with pytest.raises(RuntimeError, match="mismatch"):
        npo.load_slow_average(policy, str(tmp_path), rank=0)


def test_npo_compute_ref_log_prob_routes_to_actor_wg_without_ref_policy_wg():
    """With use_reference_policy=False and ref_in_actor=False, NPO dispatches anchor capture on actor_rollout_wg."""
    from unittest.mock import MagicMock

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    actor_wg = MagicMock()
    actor_wg.compute_log_prob.return_value = [object()]
    recorded = {}

    def fake_balanced_batches(batch, *, worker_group, mesh_name, extra_info):
        recorded["worker_group"] = worker_group
        recorded["mesh_name"] = mesh_name
        recorded["extra_info"] = extra_info
        yield [object()]

    cfg = _config(**{"actor_rollout_ref.rollout.temperature": 1.0})
    trainer = SimpleNamespace(
        config=cfg,
        use_reference_policy=False,
        ref_in_actor=False,
        actor_rollout_wg=actor_wg,
        _balanced_batches=fake_balanced_batches,
    )
    batch = SimpleNamespace(keys=[0], partition_id="train")
    fake_data = MagicMock()
    fake_data.pop.return_value = "nested_lp"
    fake_data.__getitem__.return_value = "mask"
    fake_data.select.return_value = "selected"

    with (
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_get", return_value=fake_data),
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_put"),
        patch("verl.trainer.ppo.v1.trainer_base.response_from_nested", return_value="ref_lp"),
    ):
        PPOTrainer._compute_ref_log_prob(trainer, batch, metrics={})

    assert recorded["worker_group"] is actor_wg
    assert recorded["mesh_name"] == "actor"
    assert recorded["extra_info"]["npo"] is True
    assert recorded["extra_info"]["npo_capture"] is True
    assert "no_lora_adapter" not in recorded["extra_info"]
    actor_wg.compute_log_prob.assert_called_once()


@pytest.mark.parametrize("loss_mode,expect_ref", [("npo", True), ("vanilla", False)])
def test_npo_step_once_gates_anchor_capture_without_reference_policy(loss_mode, expect_ref):
    """_step_once calls _compute_ref_log_prob for NPO (and skips it for vanilla) when use_reference_policy=False."""
    from unittest.mock import MagicMock

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    batch = SimpleNamespace(extra_info={})
    stages = []

    def make_stage(name):
        def _stage(b, *args, **kwargs):
            stages.append(name)
            return b

        return _stage

    cfg = _config(
        **{
            "actor_rollout_ref.actor.policy_loss.loss_mode": loss_mode,
            "actor_rollout_ref.rollout.temperature": 1.0,
            "trainer.critic_warmup": 0,
        }
    )
    trainer = SimpleNamespace(
        config=cfg,
        global_steps=1,
        use_reference_policy=False,
        use_critic=False,
        on_sample_begin=MagicMock(),
        on_sample_end=MagicMock(),
        _sample_replay=MagicMock(return_value=(batch, {}, 1)),
        reward_loop_manager=SimpleNamespace(reward_loop_worker_handles=object()),
        _compute_old_log_prob=make_stage("old_log_prob"),
        _compute_ref_log_prob=make_stage("ref_log_prob"),
        _compute_advantage=make_stage("advantage"),
        _update_actor=make_stage("update_actor"),
    )

    PPOTrainer._step_once(trainer, metrics={}, timing_raw={}, sample_batch_size=1)

    expected = (
        ["old_log_prob", "ref_log_prob", "advantage", "update_actor"]
        if expect_ref
        else ["old_log_prob", "advantage", "update_actor"]
    )
    assert stages == expected
