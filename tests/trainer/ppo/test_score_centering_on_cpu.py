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
"""CPU coverage for score centering: config, math, vLLM head extraction, padding template and loss integration."""

import math
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.core_algos import (
    compute_policy_loss_bypass_mode,
    compute_policy_loss_reinforce,
    compute_policy_loss_vanilla,
)
from verl.trainer.ppo.padding_utils import construct_minimal_padding_template
from verl.trainer.ppo.score_centering import (
    dummy_rollout_topk,
    pad_rollout_topk,
    score_centering_correction,
    score_centering_logits_processor,
    score_centering_ppo_clip_weight_fn,
    score_centering_ppo_loss,
    score_centering_support_correction,
    score_centering_weight_fn,
    topk_log_probs_from_logits,
)
from verl.trainer.utils.config import _validate_score_centering_config
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import left_right_2_no_padding, no_padding_2_padding
from verl.workers.config import ActorConfig, PolicyLossConfig
from verl.workers.config.rollout import RolloutConfig
from verl.workers.rollout.vllm.utils.logprob_utils import extract_response_topk_logprobs
from verl.workers.utils.losses import ppo_loss


def test_score_centering_presets_are_bypass_reinforce():
    for cfg in (
        RolloutCorrectionConfig.bypass_pg_sc(),
        RolloutCorrectionConfig.bypass_pg_token_tis_sc(),
        RolloutCorrectionConfig.bypass_pg_token_icepop_sc(),
    ):
        assert cfg.score_centering and cfg.bypass_mode and cfg.loss_type == "reinforce"
    assert RolloutCorrectionConfig.bypass_pg_sc().rollout_is is None
    assert RolloutCorrectionConfig.bypass_pg_token_tis_sc(threshold=3.0).rollout_is_threshold == 3.0
    assert RolloutCorrectionConfig.bypass_pg_token_icepop_sc().rollout_is_threshold == "0.5_5.0"


def test_score_centering_ppo_clip_preset_is_bypass_without_is_weights():
    cfg = RolloutCorrectionConfig.bypass_ppo_clip_sc()
    assert cfg.score_centering and cfg.bypass_mode and cfg.loss_type == "ppo_clip" and cfg.rollout_is is None


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(bypass_mode=False, loss_type="reinforce"),
        dict(bypass_mode=False, loss_type="ppo_clip"),
        dict(bypass_mode=True, loss_type="ppo_clip", rollout_is=None, rollout_rs="token_k1"),
        dict(bypass_mode=True, loss_type="reinforce", rollout_is=None, rollout_rs="token_k1"),
        dict(bypass_mode=True, loss_type="reinforce", rollout_is="token", rollout_rs="seq_max_k2"),
        dict(bypass_mode=True, loss_type="ppo_clp", rollout_is=None),
        dict(bypass_mode=True, loss_type="reinforce", rollout_is="sequence"),
        dict(bypass_mode=True, loss_type="reinforce", rollout_is="token", rollout_is_batch_normalize=True),
    ],
)
def test_score_centering_rejects_unsupported_modes(kwargs):
    with pytest.raises(ValueError, match="score_centering"):
        RolloutCorrectionConfig(score_centering=True, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(calculate_log_probs=False),
        dict(logprobs_mode="raw_logprobs"),
    ],
)
@pytest.mark.parametrize("name", ["vllm", "sglang"])
def test_topk_log_probs_needs_the_sampling_distribution(name, kwargs):
    with pytest.raises(ValueError, match="topk_log_probs"):
        RolloutConfig(**{"name": name, "topk_log_probs": 128, "calculate_log_probs": True, **kwargs})


def test_topk_log_probs_rejects_unsupported_rollout_engine():
    with pytest.raises(ValueError, match="vLLM or SGLang"):
        RolloutConfig(name="trtllm", topk_log_probs=128, calculate_log_probs=True)


@pytest.mark.parametrize(
    "name, top_p, top_k",
    [
        ("vllm", 1.0, -1),
        ("vllm", 0.9, -1),
        ("vllm", 0.9, 64),
        ("vllm", 1.0, 128),
        ("sglang", 1.0, -1),
        ("sglang", 0.9, 64),
        ("sglang", 1.0, 128),
    ],
)
def test_topk_log_probs_accepts_sampling_parameters_without_a_manual_centering_mode(name, top_p, top_k):
    RolloutConfig(name=name, topk_log_probs=128, calculate_log_probs=True, top_p=top_p, top_k=top_k)


@pytest.mark.parametrize("top_k", [-1, 0])
def test_topk_log_probs_rejects_unbounded_sglang_top_p_sampling(top_k):
    with pytest.raises(ValueError, match="SGLang score centering requires sampling top_k > 0"):
        RolloutConfig(name="sglang", topk_log_probs=128, calculate_log_probs=True, top_p=0.9, top_k=top_k)


@pytest.mark.parametrize("name", ["vllm", "sglang"])
@pytest.mark.parametrize("top_p", [1.0, 0.9])
def test_topk_log_probs_warns_but_accepts_a_recording_budget_below_sampling_top_k(name, top_p):
    with pytest.warns(UserWarning, match="smaller than the sampling top_k"):
        config = RolloutConfig(name=name, topk_log_probs=128, calculate_log_probs=True, top_k=256, top_p=top_p)
    assert config.top_k == 256 and config.top_p == top_p


def test_topk_log_probs_raises_vllm_max_logprobs():
    cfg = RolloutConfig(name="vllm", topk_log_probs=128, calculate_log_probs=True)
    assert cfg.engine_kwargs["vllm"]["max_logprobs"] == 128
    cfg = RolloutConfig(
        name="vllm", topk_log_probs=32, calculate_log_probs=True, engine_kwargs={"vllm": {"max_logprobs": 64}}
    )
    assert cfg.engine_kwargs["vllm"]["max_logprobs"] == 64
    cfg = RolloutConfig(
        name="vllm", topk_log_probs=128, calculate_log_probs=True, engine_kwargs={"vllm": {"max_logprobs": 20}}
    )
    assert cfg.engine_kwargs["vllm"]["max_logprobs"] == 128


@pytest.mark.parametrize(
    "top_k, engine_kwargs, expected",
    [
        (128, {}, {}),
        (4096, {}, {"sampling_mask_max_tokens": 4352}),
        (8192, {}, {"sampling_mask_max_tokens": 8448}),
        (128, {"sampling_mask_max_tokens": 64}, {"sampling_mask_max_tokens": 384}),
        (128, {"sampling_mask_max_tokens": 512}, {"sampling_mask_max_tokens": 512}),
    ],
)
def test_sglang_topk_log_probs_sizes_sampling_mask_capacity(top_k, engine_kwargs, expected):
    cfg = RolloutConfig(
        name="sglang",
        top_k=top_k,
        topk_log_probs=top_k,
        calculate_log_probs=True,
        engine_kwargs={"sglang": engine_kwargs},
    )
    assert cfg.engine_kwargs["sglang"] == expected


@pytest.mark.parametrize(
    "budget, engine_kwargs, expected",
    [
        (128, {}, {}),
        (256, {}, {"disaggregation_max_top_logprobs_num": 256}),
        (128, {"disaggregation_max_top_logprobs_num": 64}, {"disaggregation_max_top_logprobs_num": 128}),
        (128, {"disaggregation_max_top_logprobs_num": 256}, {"disaggregation_max_top_logprobs_num": 256}),
    ],
)
def test_sglang_untruncated_topk_log_probs_sizes_disaggregation_capacity(budget, engine_kwargs, expected):
    cfg = RolloutConfig(
        name="sglang",
        topk_log_probs=budget,
        calculate_log_probs=True,
        disaggregation={"enabled": True},
        engine_kwargs={"sglang": engine_kwargs},
    )
    assert cfg.engine_kwargs["sglang"] == expected


_RC = {"bypass_mode": True, "loss_type": "reinforce", "rollout_is": "token", "rollout_is_threshold": 2.0}


def _config(algorithm_rc=None, actor_rc=None, **overrides):
    config = {
        "algorithm": {"rollout_correction": {**_RC, "score_centering": True, **(algorithm_rc or {})}},
        "actor_rollout_ref": {
            "actor": {"strategy": "fsdp", "policy_loss": {"loss_mode": "bypass_mode"}},
            "rollout": {"name": "vllm", "topk_log_probs": 128},
        },
        "distillation": {"enabled": False},
        "trainer": {},
    }
    if actor_rc is not False:
        config["actor_rollout_ref"]["actor"]["policy_loss"]["rollout_correction"] = {
            **_RC,
            "score_centering": True,
            **(actor_rc or {}),
        }
    config = OmegaConf.create(config)
    for key, value in overrides.items():
        OmegaConf.update(config, key, value)
    return config


@pytest.mark.parametrize("top_p, top_k", [(1.0, -1), (0.9, -1), (0.9, 64), (1.0, 256)])
def test_score_centering_config_accepts_sampling_parameters_without_a_manual_centering_mode(top_p, top_k):
    _validate_score_centering_config(
        _config(**{"actor_rollout_ref.rollout.top_p": top_p, "actor_rollout_ref.rollout.top_k": top_k})
    )


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2", "veomni", "megatron"])
def test_score_centering_config_accepts_supported_actor_strategies(strategy):
    _validate_score_centering_config(_config(**{"actor_rollout_ref.actor.strategy": strategy}))


def test_score_centering_config_accepts_ppo_clip():
    rollout_correction = {"loss_type": "ppo_clip", "rollout_is": None}
    _validate_score_centering_config(_config(algorithm_rc=rollout_correction, actor_rc=rollout_correction))


def test_score_centering_config_skips_checks_when_off():
    _validate_score_centering_config(
        _config(
            algorithm_rc={"score_centering": False},
            actor_rc=False,
            **{"actor_rollout_ref.rollout.temperature": 0},
        )
    )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(actor_rc=False), "both"),
        (dict(algorithm_rc={"score_centering": False}), "both"),
        (dict(actor_rc={"rollout_is": "sequence"}), "score_centering"),
        (dict(algorithm_rc={"rollout_rs": "token_k2", "rollout_rs_threshold": 0.01}), "rollout_rs"),
        (dict(algorithm_rc={"loss_type": "ppo_clp"}, actor_rc={"loss_type": "ppo_clp"}), "loss_type"),
        ({"actor_rollout_ref.actor.policy_loss.loss_mode": "vanilla"}, "loss_mode"),
        (dict(actor_rc={"rollout_is_threshold": 3.0}), "match"),
        ({"actor_rollout_ref.actor.strategy": "torchtitan"}, "strategy"),
        ({"actor_rollout_ref.rollout.name": "trtllm"}, "vllm or sglang"),
        ({"actor_rollout_ref.rollout.topk_log_probs": 0}, "topk_log_probs"),
        ({"actor_rollout_ref.rollout.temperature": 0}, "temperature"),
        ({"actor_rollout_ref.rollout.temperature": -1}, "temperature"),
        ({"distillation.enabled": True}, "distillation"),
    ],
)
def test_score_centering_config_rejects_misconfigurations(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _validate_score_centering_config(_config(**kwargs))


def _full_vocab_centering(logits, sampler_log_probs):
    # Exact centering term over the whole vocabulary: sum_v sg[q_v] log p_v.
    log_p = torch.log_softmax(logits.float(), dim=-1)
    return (sampler_log_probs.exp().detach() * log_p).sum(-1)


def test_topk_log_probs_match_log_softmax_gather_with_gradient():
    torch.manual_seed(0)
    logits = torch.randn(5, 37, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.stack([torch.randperm(37)[:4] for _ in range(5)])
    out = topk_log_probs_from_logits(logits, ids, chunk_size=2)
    ref = torch.log_softmax(logits.float(), dim=-1).gather(-1, ids)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    weight = torch.randn_like(out)
    (out * weight).sum().backward()
    grad_chunked = logits.grad.clone()
    logits.grad = None
    (ref * weight).sum().backward()
    torch.testing.assert_close(grad_chunked.float(), logits.grad.float(), atol=1e-2, rtol=1e-2)


def _vocab_parallel_topk_worker(rank, world_size, rendezvous_file, out_dir):
    dist.init_process_group(backend="gloo", init_method=f"file://{rendezvous_file}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        logits = torch.randn(5, 36)
        ids = torch.stack([torch.randperm(36)[:4] for _ in range(5)])
        ids[0, 1] = ids[0, 0]  # a repeated id must accumulate its gradient twice
        weight = torch.randn(5, 4)
        shard = 36 // world_size
        local = logits[:, rank * shard : (rank + 1) * shard].clone().requires_grad_(True)
        out = topk_log_probs_from_logits(local, ids, chunk_size=2, process_group=dist.group.WORLD)
        (out * weight).sum().backward()
        # Exercise both the chunked head reduction and the full-row sample reduction.
        sampled = torch.tensor([ids[0, 0], 35, 0, 17, 18])
        joint = topk_log_probs_from_logits(
            local, ids, chunk_size=2, process_group=dist.group.WORLD, sampled_token_ids=sampled
        )
        dense = logits.clone().requires_grad_()
        ref = dense.log_softmax(-1).gather(-1, torch.cat((ids, sampled[:, None]), dim=-1))
        torch.testing.assert_close(joint, ref)
        grad = torch.randn_like(ref)
        expected = torch.autograd.grad(ref, dense, grad)[0].chunk(world_size, dim=-1)[rank]
        torch.testing.assert_close(torch.autograd.grad(joint, local, grad)[0], expected)
        torch.save({"out": out.detach(), "grad": local.grad}, f"{out_dir}/rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_topk_log_probs_vocab_parallel_matches_single_shard(tmp_path):
    world_size = 2
    mp.spawn(_vocab_parallel_topk_worker, args=(world_size, str(tmp_path / "rdzv"), str(tmp_path)), nprocs=world_size)
    torch.manual_seed(0)
    logits = torch.randn(5, 36, requires_grad=True)
    ids = torch.stack([torch.randperm(36)[:4] for _ in range(5)])
    ids[0, 1] = ids[0, 0]
    weight = torch.randn(5, 4)
    ref = topk_log_probs_from_logits(logits, ids, chunk_size=2)
    (ref * weight).sum().backward()
    shards = [torch.load(tmp_path / f"rank{r}.pt") for r in range(world_size)]
    for shard in shards:
        torch.testing.assert_close(shard["out"], ref.detach())
    torch.testing.assert_close(torch.cat([s["grad"] for s in shards], dim=-1), logits.grad)


def test_correction_is_zero_on_policy():
    torch.manual_seed(1)
    logits = torch.randn(3, 11)
    log_p = torch.log_softmax(logits, dim=-1)
    ids = torch.topk(log_p, k=4, dim=-1).indices
    head = log_p.gather(-1, ids)
    correction, q_mass, p_mass = score_centering_correction(head, head, score_centering_weight_fn(None, 2.0))
    torch.testing.assert_close(correction, torch.zeros(3), atol=1e-6, rtol=0)
    torch.testing.assert_close(q_mass, p_mass)


def test_topk_correction_gradient_equals_full_vocab_when_k_is_vocab():
    # With k = V the head/tail split is degenerate (rho = 0/0), so only the gradient of the
    # correction is meaningful; it must match the exact full-vocab centering term's gradient.
    torch.manual_seed(2)
    vocab = 9
    trainer_logits = torch.randn(4, vocab, requires_grad=True)
    sampler_log_probs = torch.log_softmax(torch.randn(4, vocab), dim=-1)
    ids = torch.arange(vocab).expand(4, vocab)
    head = topk_log_probs_from_logits(trainer_logits, ids)
    correction, _, _ = score_centering_correction(head, sampler_log_probs, score_centering_weight_fn(None, 2.0))
    ref = _full_vocab_centering(trainer_logits, sampler_log_probs)
    grad_a = torch.autograd.grad(correction.sum(), trainer_logits)[0]
    grad_b = torch.autograd.grad(ref.sum(), trainer_logits)[0]
    torch.testing.assert_close(grad_a, grad_b, atol=1e-5, rtol=1e-5)


def test_topk_correction_gradient_matches_tail_model():
    # With k < V the tail is modeled as rho * p; the expected gradient must equal
    # the exact gradient of sum_v sg[q_hat_v] log p_v with q_hat from the paper.
    torch.manual_seed(3)
    vocab, k = 13, 5
    trainer_logits = torch.randn(2, vocab, requires_grad=True)
    sampler_log_probs = torch.log_softmax(torch.randn(2, vocab), dim=-1)
    ids = torch.topk(sampler_log_probs, k=k, dim=-1).indices
    head = topk_log_probs_from_logits(trainer_logits, ids)
    correction, q_mass, p_mass = score_centering_correction(
        head, sampler_log_probs.gather(-1, ids), score_centering_weight_fn(None, 2.0)
    )
    log_p = torch.log_softmax(trainer_logits, dim=-1)
    p = log_p.exp().detach()
    q_hat = sampler_log_probs.exp().clone()
    in_head = torch.zeros_like(q_hat, dtype=torch.bool).scatter_(1, ids, True)
    rho = (1 - q_mass) / (1 - p_mass)
    q_hat = torch.where(in_head, q_hat, rho.unsqueeze(-1) * p)
    ref = (q_hat.detach() * log_p).sum(-1)
    grad_a = torch.autograd.grad(correction.sum(), trainer_logits)[0]
    grad_b = torch.autograd.grad(ref.sum(), trainer_logits)[0]
    torch.testing.assert_close(grad_a, grad_b, atol=1e-5, rtol=1e-5)


def test_drift_cancels_under_constant_reward():
    # Constant reward, sampler != trainer: vanilla REINFORCE has a nonzero expected gradient,
    # score centering makes it vanish (up to the tail model, exact here with k = V).
    torch.manual_seed(4)
    vocab = 7
    trainer_logits = torch.randn(1, vocab, requires_grad=True)
    sampler_log_probs = torch.log_softmax(torch.randn(1, vocab), dim=-1)
    ids = torch.arange(vocab).expand(1, vocab)
    head = topk_log_probs_from_logits(trainer_logits, ids)
    correction, _, _ = score_centering_correction(head, sampler_log_probs, score_centering_weight_fn(None, 2.0))
    log_p = torch.log_softmax(trainer_logits, dim=-1)
    q = sampler_log_probs.exp()
    expected_vanilla = torch.autograd.grad((q * log_p).sum(), trainer_logits, retain_graph=True)[0]
    expected_centered = torch.autograd.grad((q.detach() * log_p).sum() - correction.sum(), trainer_logits)[0]
    assert expected_vanilla.abs().max() > 1e-3
    torch.testing.assert_close(expected_centered, torch.zeros_like(expected_centered), atol=1e-6, rtol=0)


def test_weight_fn_matches_tis_and_icepop_rules():
    ratio = torch.tensor([0.1, 0.7, 1.0, 3.0, 9.0])
    torch.testing.assert_close(score_centering_weight_fn(None, 2.0)(ratio), torch.ones(5))
    torch.testing.assert_close(score_centering_weight_fn("token", 2.0)(ratio), ratio.clamp(max=2.0))
    torch.testing.assert_close(
        score_centering_weight_fn("token", "0.5_5.0")(ratio), torch.tensor([0.0, 0.7, 1.0, 3.0, 0.0])
    )


_PPO_CLIPS = [(0.2, 0.2, 3.0), (0.2, 0.28, 10.0)]


def _vanilla_loss_weight(log_ratio, advantages, **clip_ratios):
    # d loss / d log_prob = -A * w(ratio, A) / N
    log_prob = log_ratio.clone().requires_grad_()
    loss, _ = compute_policy_loss_vanilla(
        torch.zeros_like(log_ratio),
        log_prob,
        advantages,
        torch.ones_like(log_ratio, dtype=torch.bool),
        "token-mean",
        _actor_config(RolloutCorrectionConfig.bypass_ppo_clip(), **clip_ratios),
    )
    return -torch.autograd.grad(loss, log_prob)[0] * log_ratio.numel() / advantages


@pytest.mark.parametrize("clip_ratio_low, clip_ratio_high, clip_ratio_c", _PPO_CLIPS)
def test_ppo_clip_weight_is_the_ratio_where_the_clipped_loss_has_a_gradient(
    clip_ratio_low, clip_ratio_high, clip_ratio_c
):
    # both advantage signs in one call: each token follows the clip rule of its own sign
    ratio = torch.tensor([0.1, 0.7, 0.9, 1.0, 1.1, 1.25, 1.5, 2.9, 3.5, 12.0]).expand(2, -1)
    advantages = torch.tensor([[1.5], [-0.5]]).expand_as(ratio)
    clip_ratios = dict(clip_ratio_low=clip_ratio_low, clip_ratio_high=clip_ratio_high, clip_ratio_c=clip_ratio_c)
    weight = score_centering_ppo_clip_weight_fn(**clip_ratios)(ratio, advantages)
    torch.testing.assert_close(weight, _vanilla_loss_weight(ratio.log(), advantages, **clip_ratios))
    assert not torch.equal(weight[0], weight[1])


def test_ppo_clip_weight_halves_at_the_dual_clip_bound_like_the_clipped_loss():
    # at ratio == clip_ratio_c the loss takes the minimum of two equal terms, only one carries the gradient
    log_ratio = torch.tensor([[1.0], [1.0]])
    advantages = torch.tensor([[-1.0], [1.0]])
    clip_ratios = dict(clip_ratio_low=0.2, clip_ratio_high=0.2, clip_ratio_c=log_ratio[0].exp().item())
    weight = score_centering_ppo_clip_weight_fn(**clip_ratios)(log_ratio.exp(), advantages)
    torch.testing.assert_close(weight, _vanilla_loss_weight(log_ratio, advantages, **clip_ratios))
    torch.testing.assert_close(weight, torch.stack((log_ratio[0].exp() / 2, torch.zeros(1))))


def test_ppo_clip_weight_is_zero_beyond_the_log_ratio_clamp_of_the_clipped_loss():
    # the loss clamps the log-ratio to [-20, 20]; the wide bounds keep the clip itself inactive there
    log_ratio = torch.tensor([-21.0, -19.0, 19.0, 21.0]).expand(2, -1)
    advantages = torch.tensor([[1.0], [-1.0]]).expand_as(log_ratio)
    clip_ratios = dict(clip_ratio_low=1.0, clip_ratio_high=1e10, clip_ratio_c=1e10)
    weight = score_centering_ppo_clip_weight_fn(**clip_ratios)(log_ratio.exp(), advantages)
    torch.testing.assert_close(weight, _vanilla_loss_weight(log_ratio, advantages, **clip_ratios))
    assert (weight[:, [0, 3]] == 0).all() and (weight[:, [1, 2]] > 0).all()


@pytest.mark.parametrize("clip_ratio_low, clip_ratio_high, clip_ratio_c", _PPO_CLIPS)
@pytest.mark.parametrize("advantage", [1.0, -1.0])
def test_ppo_clip_drift_cancels_under_constant_advantage(clip_ratio_low, clip_ratio_high, clip_ratio_c, advantage):
    # Constant advantage, sampler != trainer with part of the vocabulary clipped: the clipped loss has a
    # nonzero expected gradient under the sampler, score centering makes it vanish. One batch row per
    # vocabulary token, weighted by its sampler probability; the one-token tail makes the tail model exact.
    torch.manual_seed(4)
    vocab = 7
    trainer_logits = torch.randn(1, vocab, requires_grad=True)
    sampler_log_probs = torch.log_softmax(trainer_logits.detach() + 0.5 * torch.randn(1, vocab), dim=-1)
    ids = torch.topk(sampler_log_probs, k=vocab - 1, dim=-1).indices
    config = _actor_config(
        RolloutCorrectionConfig.bypass_ppo_clip_sc(),
        clip_ratio_low=clip_ratio_low,
        clip_ratio_high=clip_ratio_high,
        clip_ratio_c=clip_ratio_c,
    )
    advantages = advantage * vocab * sampler_log_probs.exp().T
    mask = torch.ones(vocab, 1, dtype=torch.bool)
    weight_fn = score_centering_ppo_clip_weight_fn(clip_ratio_low, clip_ratio_high, clip_ratio_c)

    def expected_grad(centered):
        log_p = torch.log_softmax(trainer_logits, dim=-1)
        correction = None
        if centered:
            correction, _, _ = score_centering_correction(
                log_p.gather(-1, ids),
                sampler_log_probs.gather(-1, ids),
                weight_fn,
                advantages=torch.tensor([advantage]),
            )
            correction = correction.expand(vocab, 1)
        loss, _ = compute_policy_loss_bypass_mode(
            sampler_log_probs.T, log_p.T, advantages, mask, "token-mean", config, sc_correction=correction
        )
        return torch.autograd.grad(loss, trainer_logits)[0]

    assert expected_grad(centered=False).abs().max() > 1e-3
    torch.testing.assert_close(expected_grad(centered=True), torch.zeros(1, vocab), atol=1e-6, rtol=0)


def test_composed_correction_uses_alpha_rho_f_one_over_rho():
    torch.manual_seed(5)
    head_p = torch.log_softmax(torch.randn(2, 6), dim=-1)[:, :3]
    head_q = torch.log_softmax(torch.randn(2, 6), dim=-1)[:, :3]
    tis = score_centering_weight_fn("token", 2.0)
    correction, q_mass, p_mass = score_centering_correction(head_p, head_q, tis)
    rho = (1 - q_mass) / (1 - p_mass)
    alpha = rho * tis(1 / rho)
    residual = head_q.exp() * tis((head_p - head_q).exp()) - alpha.unsqueeze(-1) * head_p.exp()
    torch.testing.assert_close(correction, (residual * head_p).sum(-1))


def _truncated_head(sampler_log_probs, top_p, k):
    # The head as vLLM's processed log-probs return it under top-p: the kept tokens renormalized
    # over the support, the remaining slots -inf with arbitrary valid ids.
    probs, order = torch.sort(sampler_log_probs.exp(), dim=-1, descending=True)
    keep = (probs.cumsum(-1) - probs) < top_p
    assert int(keep.sum(-1).max()) <= k
    sorted_log_probs = sampler_log_probs.gather(-1, order).masked_fill(~keep, float("-inf"))
    return order[:, :k].to(torch.int32), torch.log_softmax(sorted_log_probs, dim=-1)[:, :k]


def _support_mask(ids, head_log_probs, vocab):
    mask = torch.zeros(ids.shape[0], vocab)
    return mask.scatter_(1, ids.long(), head_log_probs.isfinite().float()).bool()


def test_support_correction_is_zero_on_policy():
    torch.manual_seed(6)
    logits = (torch.randn(3, 11) * 2).requires_grad_(True)
    ids, sampler_head = _truncated_head(torch.log_softmax(logits.detach(), dim=-1), top_p=0.7, k=6)
    support_sizes = sampler_head.isfinite().sum(-1)
    assert support_sizes.min() < 6 and support_sizes.max() > 1
    head = topk_log_probs_from_logits(logits, ids)
    correction, _, q_mass = score_centering_support_correction(
        head, sampler_head, score_centering_weight_fn("token", 2.0)
    )
    torch.testing.assert_close(correction, torch.zeros(3), atol=1e-6, rtol=0)
    torch.testing.assert_close(q_mass, torch.ones(3))
    grad = torch.autograd.grad(correction.sum(), logits)[0]
    torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-6, rtol=0)


def test_support_correction_gradient_matches_support_oracle():
    # Exact centering over the support S: sum_S sg[q w] log p^S with p^S the trainer renormalized on S.
    torch.manual_seed(7)
    vocab, k = 11, 6
    trainer_logits = torch.randn(3, vocab, requires_grad=True)
    ids, sampler_head = _truncated_head(torch.log_softmax(torch.randn(3, vocab) * 2, dim=-1), top_p=0.7, k=k)
    tis = score_centering_weight_fn("token", 2.0)
    head = topk_log_probs_from_logits(trainer_logits, ids)
    correction, log_support_mass, _ = score_centering_support_correction(head, sampler_head, tis)

    in_support = _support_mask(ids, sampler_head, vocab)
    log_p = torch.log_softmax(trainer_logits, dim=-1)
    log_p_support = torch.log_softmax(log_p.masked_fill(~in_support, float("-inf")), dim=-1)
    q = torch.zeros(3, vocab).scatter_(1, ids.long(), sampler_head.exp())
    ratio = torch.where(in_support, (log_p_support - q.log()).exp(), torch.ones_like(q))
    ref = ((q * tis(ratio)).detach() * log_p_support.masked_fill(~in_support, 0.0)).sum(-1)
    grad_a = torch.autograd.grad(correction.sum(), trainer_logits, retain_graph=True)[0]
    grad_b = torch.autograd.grad(ref.sum(), trainer_logits)[0]
    torch.testing.assert_close(grad_a, grad_b, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(log_support_mass, log_p.masked_fill(~in_support, float("-inf")).logsumexp(-1))


def test_dummy_rows_are_finite_distributions():
    ids, log_probs = dummy_rollout_topk(3, 4)
    assert ids.dtype == torch.int32 and log_probs.dtype == torch.float32
    assert ids.tolist() == [[0, 1, 2, 3]] * 3
    torch.testing.assert_close(log_probs.exp().sum(-1), torch.ones(3))


def test_pad_rollout_topk_places_heads_after_last_prompt_token():
    k = 2
    response_ids = [[10, 11], [12, 13], [14, 15]]
    response_log_probs = [[-0.1, -2.0]] * 3
    ids, log_probs = pad_rollout_topk(response_ids, response_log_probs, prompt_length=5)
    assert ids.shape == (8, k) and log_probs.shape == (8, k)
    assert ids[4:7].tolist() == response_ids
    assert ids[3].tolist() == [0, 1] and ids[7].tolist() == [0, 1]
    assert math.isclose(log_probs[0, 0].item(), -math.log(k), rel_tol=1e-6)


@dataclass
class _FlatLogprobs:
    """Minimal stand-in for vLLM ``FlatLogprobs``: ``[sampled, top-1, ..., top-k]`` per position."""

    token_ids: list[int]
    logprobs: list[float]
    num_positions: int

    def __len__(self):
        return self.num_positions


def test_extract_reads_sampled_token_and_head_by_rank():
    # position 0 samples the top-1 token; position 1 samples token 42, outside the head
    flat = _FlatLogprobs(
        token_ids=[7, 7, 3, 9, 42, 3, 7, 9],
        logprobs=[-0.6, -0.6, -1.5, -2.0, -8.0, -0.8, -1.5, -2.0],
        num_positions=2,
    )
    sampled, ids, log_probs = extract_response_topk_logprobs(flat, k=3)
    assert sampled == pytest.approx([-0.6, -8.0])
    assert ids.dtype == np.int32 and log_probs.dtype == np.float32
    assert ids.tolist() == [[7, 3, 9], [3, 7, 9]]
    np.testing.assert_allclose(log_probs, [[-0.6, -1.5, -2.0], [-0.8, -1.5, -2.0]], rtol=1e-6)


def test_extract_rejects_ragged_rows():
    flat = _FlatLogprobs(token_ids=[7, 7, 3], logprobs=[-0.1, -0.1, -1.5], num_positions=1)
    with pytest.raises(ValueError, match="entries per generated token"):
        extract_response_topk_logprobs(flat, k=3)


def test_extract_rank_inversion_tolerance():
    within_tol = _FlatLogprobs(token_ids=[7, 7, 3], logprobs=[-1.0, -1.0, -1.0 + 5e-7], num_positions=1)
    extract_response_topk_logprobs(within_tol, k=2)

    above_tol = _FlatLogprobs(token_ids=[7, 7, 3], logprobs=[-1.0, -1.0, -1.0 + 5e-6], num_positions=1)
    with pytest.raises(ValueError, match="ordered by rank"):
        extract_response_topk_logprobs(above_tol, k=2)


def test_extract_preserves_sampled_logprob_relative_tolerance():
    flat = _FlatLogprobs(token_ids=[7, 7, 3], logprobs=[-2.0 + 2e-6, -2.0, -3.0], num_positions=1)
    sampled, _, _ = extract_response_topk_logprobs(flat, k=2)
    assert sampled == [float(np.float32(-2.0 + 2e-6))]

    flat.logprobs[0] = -2.0 + 4e-6
    with pytest.raises(ValueError, match="must match the corresponding"):
        extract_response_topk_logprobs(flat, k=2)


def test_extract_rejects_token_ids_that_would_wrap_to_nonnegative_int32():
    flat = _FlatLogprobs(token_ids=[7, 7, np.int64(2**32 + 3)], logprobs=[-0.1, -0.1, -2.0], num_positions=1)
    with pytest.raises(ValueError, match="nonnegative int32"):
        extract_response_topk_logprobs(flat, k=2)


def test_extract_matches_vllm_dict_logprobs():
    vllm_logprobs = pytest.importorskip("vllm.logprobs")
    k, num_tokens = 4, 6
    generator = torch.Generator().manual_seed(0)
    flat, rows, actions = vllm_logprobs.FlatLogprobs(), [], []
    for position in range(num_tokens):
        values, order = torch.log_softmax(torch.randn(32, generator=generator), -1).sort(descending=True)
        # alternate between a sampled token inside the head and one outside it
        action = int(order[1] if position % 2 == 0 else order[k + 3])
        action_value = float(values[(order == action).nonzero().item()])
        token_ids, log_probs = [action] + order[:k].tolist(), [action_value] + values[:k].tolist()
        rank = int((values >= action_value).sum())
        vllm_logprobs.append_logprobs_for_next_position(flat, token_ids, log_probs, [None] * (k + 1), rank, k)
        vllm_logprobs.append_logprobs_for_next_position(rows, token_ids, log_probs, [None] * (k + 1), rank, k)
        actions.append(action)

    sampled, ids, log_probs = extract_response_topk_logprobs(flat, k)
    # vLLM's dict view is what the server read before switching to flat_logprobs
    assert sampled == [rows[i][actions[i]].logprob for i in range(num_tokens)]
    head = [sorted((v.rank, t, v.logprob) for t, v in row.items() if v.rank <= k) for row in rows]
    assert ids.tolist() == [[t for _, t, _ in row] for row in head]
    assert log_probs.tolist() == [[np.float32(v).item() for _, _, v in row] for row in head]


async def _generate_with_segments(monkeypatch, segments):
    from verl.workers.rollout import llm_server
    from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient

    pending = iter(segments)

    async def fake_generate(self, request_id, *, prompt_ids, **kwargs):
        return next(pending)

    async def no_wait(_delay, *args, **kwargs):
        return None

    # generate reaches the upstream through super(), so the base class is patched
    monkeypatch.setattr(llm_server.LLMServerClient, "generate", fake_generate)
    monkeypatch.setattr(llm_server.asyncio, "sleep", no_wait)
    client = FullyAsyncLLMServerClient(config=SimpleNamespace(), load_balancer_handle=None)
    return await client.generate(request_id="req-0", prompt_ids=[1, 2, 3], sampling_params={})


@pytest.mark.asyncio
async def test_fully_async_client_concatenates_rollout_topk_across_resumes(monkeypatch):
    from verl.workers.rollout.replica import TokenOutput

    def head(base, n):
        return {
            "response_topk_ids": np.arange(base, base + 2 * n, dtype=np.int32).reshape(n, 2),
            "response_topk_log_probs": np.full((n, 2), -float(base), dtype=np.float32),
        }

    segments = [
        TokenOutput(token_ids=[101, 102], stop_reason="aborted", extra_fields=head(10, 2)),
        TokenOutput(token_ids=[103], stop_reason="completed", extra_fields=head(20, 1)),
    ]
    output = await _generate_with_segments(monkeypatch, segments)
    assert output.token_ids == [101, 102, 103]
    assert output.extra_fields["response_topk_ids"].tolist() == [[10, 11], [12, 13], [20, 21]]
    assert output.extra_fields["response_topk_log_probs"].tolist() == [[-10, -10], [-10, -10], [-20, -20]]
    assert output.extra_fields["response_topk_ids"].dtype == np.int32


@pytest.mark.asyncio
async def test_fully_async_client_without_rollout_topk_stays_unchanged(monkeypatch):
    from verl.workers.rollout.replica import TokenOutput

    output = await _generate_with_segments(monkeypatch, [TokenOutput(token_ids=[101], stop_reason="completed")])
    assert "response_topk_ids" not in output.extra_fields


def test_padding_template_uses_dummy_heads():
    k = 3
    sample = TensorDict(
        {
            "prompts": torch.zeros(4, dtype=torch.int64),
            "responses": torch.zeros(2, dtype=torch.int64),
            "input_ids": torch.zeros(6, dtype=torch.int64),
            "attention_mask": torch.ones(6, dtype=torch.int64),
            "response_mask": torch.ones(2, dtype=torch.int64),
            "position_ids": torch.arange(6),
            "rollout_topk_ids": torch.zeros(6, k, dtype=torch.int32),
            "rollout_topk_log_probs": torch.zeros(6, k),
        },
        batch_size=[],
    )
    template, _ = construct_minimal_padding_template(sample, {}, eos_token_id=0)
    seq_len = template["input_ids"].shape[0]
    assert template["rollout_topk_ids"].shape == (seq_len, k)
    torch.testing.assert_close(template["rollout_topk_log_probs"].exp().sum(-1), torch.ones(seq_len))


def _actor_config(rollout_correction, strategy="fsdp", **kwargs):
    config = ActorConfig(
        strategy=strategy,
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        policy_loss=PolicyLossConfig(loss_mode="bypass_mode", rollout_correction=rollout_correction),
        loss_agg_mode="token-mean",
        **kwargs,
    )
    config.global_batch_info.update(dp_size=1, batch_num_tokens=None, global_batch_size=None, loss_scale_factor=None)
    return config


def test_reinforce_adds_advantage_times_correction():
    torch.manual_seed(0)
    log_prob = torch.randn(2, 4, requires_grad=True)
    rollout_log_prob = log_prob.detach() + 0.1
    advantages = torch.randn(2, 4)
    mask = torch.ones(2, 4, dtype=torch.bool)
    correction = torch.randn(2, 4, requires_grad=True)
    config = _actor_config(RolloutCorrectionConfig.bypass_pg_sc())
    loss_sc, metrics = compute_policy_loss_reinforce(
        rollout_log_prob, log_prob, advantages, mask, "token-mean", config, sc_correction=correction
    )
    loss_plain, _ = compute_policy_loss_reinforce(rollout_log_prob, log_prob, advantages, mask, "token-mean", config)
    torch.testing.assert_close(loss_sc, loss_plain + (advantages * correction).mean())
    assert math.isclose(metrics["actor/sc_correction"], correction.mean().item(), rel_tol=1e-5)


def test_bypass_mode_dispatches_correction_to_reinforce():
    torch.manual_seed(1)
    log_prob = torch.randn(2, 3, requires_grad=True)
    old = log_prob.detach()
    adv = torch.randn(2, 3)
    mask = torch.ones(2, 3, dtype=torch.bool)
    corr = torch.randn(2, 3)
    config = _actor_config(RolloutCorrectionConfig.bypass_pg_sc())
    loss, metrics = compute_policy_loss_bypass_mode(old, log_prob, adv, mask, "token-mean", config, sc_correction=corr)
    assert "actor/sc_correction" in metrics


def _nested_batch(lengths, k, vocab, top_p=None):
    rows = [torch.log_softmax(torch.randn(n, vocab) * 2, dim=-1) for n in lengths]
    if top_p is None:
        ids = [torch.randint(0, vocab, (n, k), dtype=torch.int32) for n in lengths]
        log_probs = [row.gather(-1, i.long()) for row, i in zip(rows, ids, strict=True)]
    else:
        ids, log_probs = zip(*[_truncated_head(row, top_p, k) for row in rows], strict=True)
    ids = torch.nested.as_nested_tensor(list(ids), layout=torch.jagged)
    log_probs = torch.nested.as_nested_tensor(list(log_probs), layout=torch.jagged)
    data = TensorDict({"rollout_topk_ids": ids, "rollout_topk_log_probs": log_probs}, batch_size=[len(lengths)])
    if top_p is not None:
        # This synthetic provider knows its complete support, independently of head mass.
        data["rollout_support_complete"] = torch.nested.as_nested_tensor(
            [torch.ones(n, dtype=torch.bool) for n in lengths], layout=torch.jagged
        )
    return data


def _support_rollout_correction(rollout_is=None, **kwargs):
    return RolloutCorrectionConfig(
        bypass_mode=True,
        loss_type="reinforce",
        rollout_is=rollout_is,
        score_centering=True,
        **kwargs,
    )


def test_logits_processor_support_mode_adds_log_support_mass():
    torch.manual_seed(8)
    lengths, k, vocab = [3, 5], 8, 17
    data = _nested_batch(lengths, k, vocab, top_p=0.7)
    logits = torch.randn(1, sum(lengths), vocab, requires_grad=True)
    out = score_centering_logits_processor(
        student_logits=logits, data=data, config=_actor_config(_support_rollout_correction())
    )
    assert set(out) == {
        "sc_correction",
        "sc_sampler_head_mass",
        "sc_train_head_mass",
        "sc_log_support_mass",
        "sc_support_aligned",
        "sc_sampler_tail_mass",
        "sc_support_unknown",
    }
    for v in out.values():
        assert v.shape == (1, sum(lengths))
    assert out["sc_correction"].requires_grad and out["sc_log_support_mass"].requires_grad
    torch.testing.assert_close(out["sc_sampler_head_mass"], torch.ones(1, sum(lengths)))
    torch.testing.assert_close(out["sc_train_head_mass"], out["sc_log_support_mass"].detach().exp())


def test_logits_processor_returns_per_token_scalars():
    torch.manual_seed(2)
    lengths, k, vocab = [3, 5], 4, 17
    data = _nested_batch(lengths, k, vocab)
    logits = torch.randn(1, sum(lengths), vocab, requires_grad=True)
    config = _actor_config(RolloutCorrectionConfig.bypass_pg_sc())
    out = score_centering_logits_processor(student_logits=logits, data=data, config=config)
    assert set(out) == {
        "sc_correction",
        "sc_sampler_head_mass",
        "sc_train_head_mass",
        "sc_log_support_mass",
        "sc_support_aligned",
        "sc_sampler_tail_mass",
        "sc_support_unknown",
    }
    for v in out.values():
        assert v.shape == (1, sum(lengths))
    assert out["sc_correction"].requires_grad
    assert (out["sc_sampler_head_mass"] <= 1.0 + 1e-6).all()


def _packed_batch(prompt_lens, response_lens, k, vocab, advantages):
    """A micro batch in the no-padding layout of the actor update, with random sampler heads on every row."""
    max_prompt, max_response = max(prompt_lens), max(response_lens)
    attention_mask = torch.zeros(len(prompt_lens), max_prompt + max_response, dtype=torch.long)
    for i, (prompt_len, response_len) in enumerate(zip(prompt_lens, response_lens, strict=True)):
        attention_mask[i, max_prompt - prompt_len : max_prompt + response_len] = 1
    data = TensorDict(
        {
            "prompts": torch.randint(0, vocab, (len(prompt_lens), max_prompt)),
            "responses": torch.randint(0, vocab, (len(prompt_lens), max_response)),
            "attention_mask": attention_mask,
            "response_mask": attention_mask[:, max_prompt:],
            "position_ids": (attention_mask.cumsum(-1) - 1).clamp_min(0),
            "advantages": advantages,
        },
        batch_size=[len(prompt_lens)],
    )
    data["input_ids"] = torch.cat([data["prompts"], data["responses"]], dim=1)
    data = left_right_2_no_padding(data)
    lengths = [p + r for p, r in zip(prompt_lens, response_lens, strict=True)]
    data.update(_nested_batch(lengths, k, vocab))
    return data


@pytest.mark.parametrize("fused", [False, True])
def test_logits_processor_centers_ppo_clip_by_the_advantage_sign_of_each_packed_row(fused):
    """Response token r of a sample is predicted by its packed row prompt_len - 1 + r; the clip rule of that
    row follows the sign of that token's advantage, so mixed signs in a batch give one term per row. The
    fused kernel path hands the hook the head log-probs instead of the logits."""
    torch.manual_seed(2)
    k, vocab = 4, 17
    advantages = torch.tensor([[1.0, -2.0, 0.0], [-0.3, 0.7, -1.5]])
    data = _packed_batch([2, 3], [2, 3], k, vocab, advantages)
    logits = torch.randn(1, 10, vocab, requires_grad=True)
    config = _actor_config(RolloutCorrectionConfig.bypass_ppo_clip_sc(), clip_ratio_high=0.28, clip_ratio_c=10.0)
    head = topk_log_probs_from_logits(logits.squeeze(0), data["rollout_topk_ids"].values())
    if fused:
        out = score_centering_logits_processor(
            student_logits=None, student_topk_log_probs=head.unsqueeze(0), data=data, config=config
        )
    else:
        out = score_centering_logits_processor(student_logits=logits, data=data, config=config)

    response_rows = [1, 2, 6, 7, 8]
    row_advantages = torch.zeros(10)
    row_advantages[response_rows] = torch.tensor([1.0, -2.0, -0.3, 0.7, -1.5])
    sampler_head = data["rollout_topk_log_probs"].values()
    weight_fn = score_centering_ppo_clip_weight_fn(0.2, 0.28, 10.0)
    expected, _, _ = score_centering_correction(head, sampler_head, weight_fn, advantages=row_advantages)
    flipped, _, _ = score_centering_correction(head, sampler_head, weight_fn, advantages=-row_advantages)
    assert "sc_correction_neg" not in out
    assert out["sc_correction"].requires_grad
    torch.testing.assert_close(out["sc_correction"], expected.unsqueeze(0))
    assert (expected[response_rows] != flipped[response_rows]).all()


def test_logits_processor_uses_clip_ratio_for_unset_ppo_clip_bounds():
    torch.manual_seed(2)
    k, vocab = 4, 17
    data = _packed_batch([2, 3], [2, 3], k, vocab, torch.tensor([[1.0, -2.0, 0.0], [-0.3, 0.7, -1.5]]))
    logits = torch.randn(1, 10, vocab)
    preset = RolloutCorrectionConfig.bypass_ppo_clip_sc()
    expected = score_centering_logits_processor(
        student_logits=logits, data=data, config=_actor_config(preset, clip_ratio_low=0.3, clip_ratio_high=0.3)
    )
    config = _actor_config(preset, clip_ratio=0.3, clip_ratio_low=None, clip_ratio_high=None)
    out = score_centering_logits_processor(student_logits=logits, data=data, config=config)
    torch.testing.assert_close(out["sc_correction"], expected["sc_correction"])


def test_logits_processor_accepts_precomputed_topk_log_probs_with_gradient():
    torch.manual_seed(21)
    lengths, k, vocab = [3, 5], 4, 17
    data = _nested_batch(lengths, k, vocab)
    # Repeated query ids are valid and their gradient contributions must be preserved.
    data["rollout_topk_ids"].values()[0, 1] = data["rollout_topk_ids"].values()[0, 0]
    config = _actor_config(RolloutCorrectionConfig.bypass_pg_sc())

    eager_logits = torch.randn(1, sum(lengths), vocab, requires_grad=True)
    eager = score_centering_logits_processor(student_logits=eager_logits, data=data, config=config)
    fused_logits = eager_logits.detach().clone().requires_grad_(True)
    ids = data["rollout_topk_ids"].values()
    precomputed = topk_log_probs_from_logits(fused_logits.squeeze(0), ids).unsqueeze(0)
    fused = score_centering_logits_processor(
        student_logits=None,
        student_topk_log_probs=precomputed,
        data=data,
        config=config,
    )

    for key in eager:
        torch.testing.assert_close(fused[key], eager[key])
    eager["sc_correction"].sum().backward()
    fused["sc_correction"].sum().backward()
    torch.testing.assert_close(fused_logits.grad, eager_logits.grad)


def test_logits_processor_aligns_sampler_heads_with_static_padding():
    torch.manual_seed(22)
    lengths, k, vocab = [3, 5], 8, 17
    total_nnz, bucket = sum(lengths), 16
    data = _nested_batch(lengths, k, vocab, top_p=0.7)
    config = _actor_config(_support_rollout_correction())
    logits = torch.randn(1, bucket, vocab, requires_grad=True)

    expected = score_centering_logits_processor(
        student_logits=logits[:, :total_nnz],
        data=data,
        config=config,
    )
    padded = score_centering_logits_processor(
        student_logits=logits,
        data=data,
        config=config,
        pad_to_length_bucket=bucket,
    )

    for key in expected:
        assert padded[key].shape == (1, bucket)
        torch.testing.assert_close(padded[key][:, :total_nnz], expected[key])

    padded_ids = torch.cat(
        (
            data["rollout_topk_ids"].values(),
            torch.zeros(bucket - total_nnz, k, dtype=torch.int32),
        )
    )
    precomputed = topk_log_probs_from_logits(logits.squeeze(0), padded_ids).unsqueeze(0)
    fused = score_centering_logits_processor(
        student_logits=None,
        student_topk_log_probs=precomputed,
        data=data,
        config=config,
        pad_to_length_bucket=bucket,
    )
    for key in padded:
        torch.testing.assert_close(fused[key], padded[key])


def test_logits_processor_slices_static_padding_with_ulysses():
    torch.manual_seed(23)
    lengths, k, vocab = [3, 5], 8, 17
    total_nnz, bucket, sp_size = sum(lengths), 12, 2
    data = _nested_batch(lengths, k, vocab, top_p=0.7)
    config = _actor_config(_support_rollout_correction())
    full_logits = torch.randn(1, bucket, vocab)
    expected = score_centering_logits_processor(
        student_logits=full_logits[:, :total_nnz],
        data=data,
        config=config,
    )

    def rank_one_slice(tensor, dim, padding):
        assert dim == 1 and not padding and tensor.shape[1] == bucket
        return tensor[:, bucket // sp_size :]

    with (
        patch(
            "verl.trainer.ppo.score_centering.get_ulysses_sequence_parallel_world_size",
            return_value=sp_size,
        ),
        patch("verl.trainer.ppo.score_centering.slice_input_tensor", side_effect=rank_one_slice),
    ):
        local = score_centering_logits_processor(
            student_logits=full_logits[:, bucket // sp_size :],
            data=data,
            config=config,
            pad_to_length_bucket=bucket,
        )

    for key in expected:
        assert local[key].shape == (1, bucket // sp_size)
        torch.testing.assert_close(local[key][:, : total_nnz - bucket // sp_size], expected[key][:, 6:])
        assert torch.isfinite(local[key]).all()


@pytest.mark.parametrize(
    "preset, rollout_correction",
    [
        (RolloutCorrectionConfig.bypass_pg_sc(), {"bypass_mode": True, "loss_type": "reinforce"}),
        (
            RolloutCorrectionConfig.bypass_pg_token_icepop_sc(),
            {"bypass_mode": True, "loss_type": "reinforce", "rollout_is": "token", "rollout_is_threshold": "0.5_5.0"},
        ),
    ],
)
def test_logits_processor_reads_mapping_rollout_correction(preset, rollout_correction):
    torch.manual_seed(4)
    lengths, k, vocab = [3, 5], 4, 17
    data = _nested_batch(lengths, k, vocab)
    logits = torch.randn(1, sum(lengths), vocab)
    expected = score_centering_logits_processor(student_logits=logits, data=data, config=_actor_config(preset))
    out = score_centering_logits_processor(
        student_logits=logits, data=data, config=_actor_config({**rollout_correction, "score_centering": True})
    )
    for key in expected:
        torch.testing.assert_close(out[key], expected[key])


def test_logits_processor_megatron_splits_head_by_cp_and_uses_tp_group():
    torch.manual_seed(5)
    lengths, k, vocab = [3, 5], 4, 17
    data = _nested_batch(lengths, k, vocab)
    logits = torch.randn(1, sum(lengths), vocab)
    expected = score_centering_logits_processor(
        student_logits=logits, data=data, config=_actor_config(RolloutCorrectionConfig.bypass_pg_sc())
    )
    config = _actor_config(RolloutCorrectionConfig.bypass_pg_sc(), strategy="megatron")
    with (
        patch(
            "verl.workers.engine.megatron.models.util.preprocess_thd_engine",
            side_effect=lambda x, pre_process, **kwargs: (x.values().unsqueeze(0), None, None),
        ) as mock_split,
        patch("megatron.core.parallel_state.get_tensor_model_parallel_group", return_value=None) as mock_group,
    ):
        out = score_centering_logits_processor(
            student_logits=logits, data=data, config=config, pad_to_length_bucket=512
        )
    assert mock_split.call_count == 2 and mock_group.call_count == 1
    for call in mock_split.call_args_list:
        assert call.kwargs["pad_to_length_bucket"] == 512
    for key in expected:
        torch.testing.assert_close(out[key], expected[key])


def test_joint_sampled_log_probs_round_each_gradient_before_accumulation():
    # Uniform logits make the reference probabilities exact. Include both a head
    # hit and a miss, with opposing gradients and a partial final chunk.
    logits = torch.zeros(3, 4, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.tensor([[0, 2], [1, 3], [3, 2]], dtype=torch.int32)
    sampled = torch.tensor([0, 2, 2])
    grad = torch.tensor([[0.21, -0.7, -0.2], [0.4, 0.3, -0.6], [-0.3, -0.9, 0.91]])
    out = topk_log_probs_from_logits(logits, ids, chunk_size=2, sampled_token_ids=sampled)
    head = topk_log_probs_from_logits(logits, ids, chunk_size=2)
    target = logits.float().log_softmax(-1).gather(-1, sampled[:, None])
    reference = torch.cat((head, target), dim=-1)
    torch.testing.assert_close(out, reference)
    actual = torch.autograd.grad(out, logits, grad)[0]
    expected = torch.autograd.grad(reference, logits, grad)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_megatron_score_centering_shares_normalizer_with_sampled_tokens():
    torch.manual_seed(31)
    data = _nested_batch([3, 5], k=4, vocab=17)
    ids = data["rollout_topk_ids"].values().long()
    labels = ids[:, 0].clone()  # the sampled token also contributes to the correction
    labels[1::2] = 17  # outside the recorded head
    logits = torch.randn(1, 8, 18, requires_grad=True)
    config = _actor_config(RolloutCorrectionConfig.bypass_pg_sc(), strategy="megatron")
    with (
        patch(
            "verl.workers.engine.megatron.models.util.preprocess_thd_engine",
            side_effect=lambda x, **kwargs: (x.values().unsqueeze(0), None, None),
        ),
        patch("megatron.core.parallel_state.get_tensor_model_parallel_group", return_value=None),
    ):
        out = score_centering_ppo_loss(config, data=data, student_logits=logits, sampled_token_ids=labels.unsqueeze(0))

    dense = logits.squeeze(0).log_softmax(-1)
    expected = dense.gather(-1, labels[:, None]).squeeze(-1)
    correction, _, _ = score_centering_correction(
        dense.gather(-1, ids), data["rollout_topk_log_probs"].values(), score_centering_weight_fn(None, 2.0)
    )
    torch.testing.assert_close(out["log_probs"], expected.unsqueeze(0))
    torch.testing.assert_close(out["sc_correction"], correction.unsqueeze(0))
    weights = torch.randn_like(expected)
    actual_loss = ((out["log_probs"] - out["sc_correction"]) * weights).sum()
    ref_loss = ((expected - correction) * weights).sum()
    torch.testing.assert_close(torch.autograd.grad(actual_loss, logits)[0], torch.autograd.grad(ref_loss, logits)[0])


def test_ppo_loss_applies_score_centering_end_to_end():
    torch.manual_seed(3)
    prompts = torch.tensor([[0, 5, 6], [7, 8, 9]])
    responses = torch.tensor([[11, 12, 0], [13, 14, 15]])
    attention_mask = torch.tensor([[0, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])
    response_mask = attention_mask[:, 3:]
    advantages = torch.randn(2, 3)
    data = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "input_ids": torch.cat([prompts, responses], dim=1),
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "position_ids": (attention_mask.cumsum(-1) - 1).clamp_min(0),
            "old_log_probs": -torch.rand(2, 3),
            "advantages": advantages,
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=int(response_mask.sum()), global_batch_size=2)
    data = left_right_2_no_padding(data)

    prompt_lens, response_lens = [2, 3], [2, 3]
    full = {
        "log_probs": [-torch.rand(4), -torch.rand(6)],
        "sc_correction": [torch.randn(4), torch.randn(6)],
        "sc_sampler_head_mass": [torch.rand(4), torch.rand(6)],
        "sc_train_head_mass": [torch.rand(4), torch.rand(6)],
    }
    model_output = {key: torch.nested.as_nested_tensor(rows, layout=torch.jagged) for key, rows in full.items()}

    def response_part(rows):
        # response token r is predicted by sequence position prompt_len - 1 + r
        return torch.stack(
            [
                torch.nn.functional.pad(row[p - 1 : p - 1 + r], (0, 3 - r))
                for row, p, r in zip(rows, prompt_lens, response_lens, strict=True)
            ]
        )

    config = _actor_config(RolloutCorrectionConfig.bypass_pg_sc())
    loss, metrics = ppo_loss(config, model_output, data)

    mask = response_mask.bool()
    log_prob, correction = response_part(full["log_probs"]), response_part(full["sc_correction"])
    expected = (-advantages * log_prob + advantages * correction)[mask].mean()
    torch.testing.assert_close(loss, expected)
    for key in ("sc_correction", "sc_sampler_head_mass", "sc_train_head_mass"):
        expected_metric = response_part(full[key])[mask].mean().item()
        assert math.isclose(metrics[f"actor/{key}"].aggregate(), expected_metric, rel_tol=1e-5)


def test_ppo_loss_adds_the_correction_to_the_clipped_loss():
    torch.manual_seed(7)
    prompts = torch.tensor([[0, 5, 6], [7, 8, 9]])
    responses = torch.tensor([[11, 12, 0], [13, 14, 15]])
    attention_mask = torch.tensor([[0, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])
    response_mask = attention_mask[:, 3:]
    advantages = torch.tensor([[1.0, -2.0, 0.5], [-0.3, 0.7, -1.5]])
    full = {"log_probs": [-torch.rand(4), -torch.rand(6)], "sc_correction": [torch.randn(4), torch.randn(6)]}

    def response_part(rows):
        # response token r is predicted by sequence position prompt_len - 1 + r
        return torch.stack(
            [
                torch.nn.functional.pad(row[p - 1 : p - 1 + r], (0, 3 - r))
                for row, p, r in zip(rows, [2, 3], [2, 3], strict=True)
            ]
        )

    log_ratio = 0.05
    data = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "input_ids": torch.cat([prompts, responses], dim=1),
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "position_ids": (attention_mask.cumsum(-1) - 1).clamp_min(0),
            "old_log_probs": response_part(full["log_probs"]) - log_ratio,
            "advantages": advantages,
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=int(response_mask.sum()), global_batch_size=2)
    data = left_right_2_no_padding(data)
    model_output = {key: torch.nested.as_nested_tensor(rows, layout=torch.jagged) for key, rows in full.items()}

    config = _actor_config(RolloutCorrectionConfig.bypass_ppo_clip_sc())
    loss, metrics = ppo_loss(config, model_output, data)

    mask = response_mask.bool()
    correction = response_part(full["sc_correction"])
    expected = (-advantages * math.exp(log_ratio) + advantages * correction)[mask].mean()
    torch.testing.assert_close(loss, expected)
    assert math.isclose(metrics["actor/sc_correction"].aggregate(), correction[mask].mean().item(), rel_tol=1e-5)
    for key in ("actor/pg_clipfrac", "actor/ppo_kl", "actor/pg_clipfrac_lower"):
        assert key in metrics


def test_ppo_loss_does_not_center_the_decoupled_clipped_loss():
    """The centering term is built for the bypass losses; the default ``vanilla`` loss mode must not take it."""
    log_prob = torch.zeros(1, 2)
    config = _actor_config(RolloutCorrectionConfig.bypass_ppo_clip_sc())
    with pytest.raises(TypeError, match="sc_correction"):
        compute_policy_loss_vanilla(
            log_prob,
            log_prob,
            torch.ones(1, 2),
            torch.ones(1, 2, dtype=torch.bool),
            "token-mean",
            config,
            sc_correction=torch.zeros(1, 2),
        )


def test_score_centering_ppo_loss_shifts_log_probs_built_as_separate_nested_tensors():
    """The Megatron engine nests every hook output on its own offsets, so the support-mass shift
    cannot rely on nested pointwise arithmetic between log_probs and sc_log_support_mass."""
    torch.manual_seed(6)
    prompts = torch.tensor([[0, 5, 6], [7, 8, 9]])
    responses = torch.tensor([[11, 12, 0], [13, 14, 15]])
    attention_mask = torch.tensor([[0, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])
    data = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "input_ids": torch.cat([prompts, responses], dim=1),
            "attention_mask": attention_mask,
            "response_mask": attention_mask[:, 3:],
            "position_ids": (attention_mask.cumsum(-1) - 1).clamp_min(0),
            "old_log_probs": -torch.rand(2, 3),
            "advantages": torch.randn(2, 3),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=5, global_batch_size=2)
    data = left_right_2_no_padding(data)
    rows = {
        "log_probs": [-torch.rand(4), -torch.rand(6)],
        "sc_log_support_mass": [-torch.rand(4), -torch.rand(6)],
        "sc_correction": [torch.randn(4), torch.randn(6)],
    }
    nest = lambda r: torch.nested.as_nested_tensor(r, layout=torch.jagged)
    model_output = {key: nest(r) for key, r in rows.items()}
    config = _actor_config(RolloutCorrectionConfig.bypass_pg_sc())
    loss, _ = score_centering_ppo_loss(config, model_output=model_output, data=data)
    shifted = {
        "log_probs": nest([a - b for a, b in zip(rows["log_probs"], rows["sc_log_support_mass"], strict=True)]),
        "sc_correction": model_output["sc_correction"],
    }
    expected, _ = ppo_loss(config, shifted, data)
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize("loss_type, rollout_is", [("reinforce", "token"), ("ppo_clip", None)])
def test_ppo_loss_gradient_is_unchanged_on_policy(loss_type, rollout_is):
    """With the sampler head equal to the trainer head, score centering changes neither the loss
    nor its gradient with respect to the logits."""
    torch.manual_seed(5)
    vocab, k = 9, 4
    prompts = torch.tensor([[0, 5, 6], [7, 8, 9 % vocab]])
    responses = torch.tensor([[1, 2, 0], [3, 4, 5]])
    attention_mask = torch.tensor([[0, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])
    response_mask = attention_mask[:, 3:]
    data = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "input_ids": torch.cat([prompts, responses], dim=1),
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "position_ids": (attention_mask.cumsum(-1) - 1).clamp_min(0),
            "advantages": torch.randn(2, 3),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=int(response_mask.sum()), global_batch_size=2)
    data = left_right_2_no_padding(data)
    cu_seqlens = data["input_ids"].offsets()
    nnz = int(cu_seqlens[-1])
    logits = torch.randn(nnz, vocab)
    # next-token log-probs of the unpadded sequence, as the engine computes them
    next_ids = torch.roll(data["input_ids"].values(), shifts=-1)
    log_probs = torch.log_softmax(logits, dim=-1).gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
    old_log_probs = torch.nested.nested_tensor_from_jagged(log_probs.detach(), cu_seqlens)
    data["old_log_probs"] = no_padding_2_padding(old_log_probs, data)
    topk_ids = torch.topk(logits, k=k, dim=-1).indices.to(torch.int32)
    data["rollout_topk_ids"] = torch.nested.nested_tensor_from_jagged(topk_ids, cu_seqlens)
    data["rollout_topk_log_probs"] = torch.nested.nested_tensor_from_jagged(
        topk_log_probs_from_logits(logits, topk_ids).detach(), cu_seqlens
    )

    def loss_and_grad(score_centering):
        config = _actor_config(
            RolloutCorrectionConfig(
                bypass_mode=True,
                loss_type=loss_type,
                rollout_is=rollout_is,
                rollout_is_threshold=2.0,
                score_centering=score_centering,
            )
        )
        logits_ = logits.clone().requires_grad_(True)
        log_probs_ = torch.log_softmax(logits_, dim=-1).gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
        model_output = {"log_probs": torch.nested.nested_tensor_from_jagged(log_probs_, cu_seqlens)}
        if score_centering:
            hook = score_centering_ppo_loss(config, student_logits=logits_.unsqueeze(0), data=data)
            model_output.update(
                {
                    key: torch.nested.nested_tensor_from_jagged(value.squeeze(0), cu_seqlens)
                    for key, value in hook.items()
                }
            )
        loss, metrics = score_centering_ppo_loss(config, model_output=model_output, data=data)
        loss.backward()
        return loss.detach(), logits_.grad, metrics

    loss_pg, grad_pg, _ = loss_and_grad(False)
    loss_sc, grad_sc, metrics = loss_and_grad(True)
    assert metrics["actor/sc_correction"].aggregate() == 0.0
    assert torch.equal(loss_sc, loss_pg)
    assert torch.equal(grad_sc, grad_pg)


def test_ppo_loss_support_mode_scores_the_sampled_token_on_the_support():
    """On-policy under top-p, support mode is REINFORCE on the trainer renormalized over the
    sampler's support: unit IS weights, zero centering, and the sampled token's log-prob shifted
    by the trainer's log support mass."""
    torch.manual_seed(6)
    vocab, k = 9, 4
    prompts = torch.tensor([[0, 5, 6], [7, 8, 1]])
    responses = torch.tensor([[1, 2, 0], [3, 4, 5]])
    attention_mask = torch.tensor([[0, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])
    response_mask = attention_mask[:, 3:]
    advantages = torch.randn(2, 3)
    data = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "input_ids": torch.cat([prompts, responses], dim=1),
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "position_ids": (attention_mask.cumsum(-1) - 1).clamp_min(0),
            "advantages": advantages,
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=int(response_mask.sum()), global_batch_size=2)
    data = left_right_2_no_padding(data)
    cu_seqlens = data["input_ids"].offsets()
    nnz = int(cu_seqlens[-1])
    logits = torch.randn(nnz, vocab) * 2
    next_ids = torch.roll(data["input_ids"].values(), shifts=-1)
    # A real sampled token must belong to the support; the original random response fixture
    # could ask to score a token that had zero sampler probability.
    logits[torch.arange(nnz), next_ids] = logits.max(-1).values + 2
    topk_ids, topk_log_probs = _truncated_head(torch.log_softmax(logits, dim=-1), top_p=0.7, k=k)
    in_support = _support_mask(topk_ids, topk_log_probs, vocab)
    data["rollout_topk_ids"] = torch.nested.nested_tensor_from_jagged(topk_ids, cu_seqlens)
    data["rollout_topk_log_probs"] = torch.nested.nested_tensor_from_jagged(topk_log_probs, cu_seqlens)
    data["rollout_support_complete"] = torch.nested.nested_tensor_from_jagged(
        torch.ones(nnz, dtype=torch.bool), cu_seqlens
    )

    def sampled_log_probs(logits_):
        log_p = torch.log_softmax(logits_, dim=-1)
        log_support_mass = log_p.masked_fill(~in_support, float("-inf")).logsumexp(-1)
        return log_p.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1), log_support_mass

    full_vocab, log_support_mass = sampled_log_probs(logits)
    old_log_probs = torch.nested.nested_tensor_from_jagged(full_vocab - log_support_mass, cu_seqlens)
    data["old_log_probs"] = no_padding_2_padding(old_log_probs, data)

    config = _actor_config(_support_rollout_correction(rollout_is="token", rollout_is_threshold=2.0))
    logits_ = logits.clone().requires_grad_(True)
    full_vocab_, _ = sampled_log_probs(logits_)
    model_output = {"log_probs": torch.nested.nested_tensor_from_jagged(full_vocab_, cu_seqlens)}
    hook = score_centering_ppo_loss(config, student_logits=logits_.unsqueeze(0), data=data)
    model_output.update(
        {key: torch.nested.nested_tensor_from_jagged(value.squeeze(0), cu_seqlens) for key, value in hook.items()}
    )
    loss, metrics = score_centering_ppo_loss(config, model_output=model_output, data=data)
    grad = torch.autograd.grad(loss, logits_)[0]

    logits_ref = logits.clone().requires_grad_(True)
    full_vocab_ref, log_support_mass_ref = sampled_log_probs(logits_ref)
    response = no_padding_2_padding(
        torch.nested.nested_tensor_from_jagged(full_vocab_ref - log_support_mass_ref, cu_seqlens), data
    )
    loss_ref = (-advantages * response)[response_mask.bool()].mean()
    grad_ref = torch.autograd.grad(loss_ref, logits_ref)[0]
    assert abs(metrics["actor/sc_correction"].aggregate()) < 1e-6
    torch.testing.assert_close(loss, loss_ref.detach())
    torch.testing.assert_close(grad, grad_ref, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("loss_type", ["reinforce", "ppo_clip"])
@pytest.mark.parametrize("same_policy", [True, False])
def test_score_centering_reference_kl_uses_full_vocab_log_probs(loss_type, same_policy):
    """Only the policy term should score the sampled token on the sampler's support."""
    correction = (
        RolloutCorrectionConfig.bypass_pg_token_tis_sc()
        if loss_type == "reinforce"
        else RolloutCorrectionConfig.bypass_ppo_clip_sc()
    )

    def nest(row):
        return torch.nested.as_nested_tensor([row], layout=torch.jagged)

    # Both response tokens are 0. Only the first has verified support {0, 1}.
    logits = torch.tensor([[0.4, 0.35, 0.25]] * 3).log().requires_grad_()
    log_probs = logits.log_softmax(-1)[:, 0]
    ref_log_probs = log_probs[:2].detach() if same_policy else torch.full((2,), 0.3).log()
    data = TensorDict(
        {
            "prompts": nest(torch.tensor([2])),
            "responses": nest(torch.tensor([0, 0])),
            "input_ids": nest(torch.tensor([2, 0, 0])),
            "response_mask": nest(torch.ones(2, dtype=torch.bool)),
            "advantages": nest(torch.tensor([1.0, -0.5])),
            "ref_log_prob": nest(ref_log_probs),
            "old_log_probs": nest(torch.tensor([0.6, 0.4]).log()),
            "rollout_topk_ids": nest(torch.tensor([[0, 1]] * 3)),
            "rollout_topk_log_probs": nest(torch.tensor([[0.6, 0.4], [0.4, 0.35], [0.4, 0.35]]).log()),
            "rollout_support_complete": nest(torch.tensor([True, False, False])),
        },
        batch_size=[1],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=2, global_batch_size=1)
    config = _actor_config(correction, use_kl_loss=True, kl_loss_type="k3", kl_loss_coef=0.5)
    hook = score_centering_ppo_loss(config, student_logits=logits.unsqueeze(0), data=data)
    model_output = {key: nest(value[0]) for key, value in hook.items()}
    model_output["log_probs"] = nest(log_probs)
    pg_loss, _ = score_centering_ppo_loss(_actor_config(correction), model_output=model_output, data=data)
    loss, metrics = score_centering_ppo_loss(config, model_output=model_output, data=data)

    # The rollout comparison still uses the support-normalized policy on the first token.
    assert metrics["actor/ppo_kl"].aggregate() == pytest.approx(math.log(0.6 / (0.4 / 0.75)) / 2, abs=1e-6)

    # Isolate the KL contribution, including its gradient outside the recorded support.
    log_ratio = ref_log_probs - log_probs[:2]
    expected_kl = (log_ratio.exp() - log_ratio - 1).mean()
    actual_kl = (loss - pg_loss) / config.kl_loss_coef
    actual_grad = torch.autograd.grad(actual_kl, logits, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected_kl, logits)[0]
    torch.testing.assert_close(actual_kl, expected_kl)
    torch.testing.assert_close(actual_grad, expected_grad)
    assert metrics["kl_loss"].aggregate() == pytest.approx(expected_kl.item(), abs=1e-7)


def test_score_centering_loss_rejects_missing_correction():
    # e.g. an entrypoint that selects the loss but never sets the score_centering micro-batch flag
    config = _actor_config(RolloutCorrectionConfig.bypass_pg_token_tis_sc())
    with pytest.raises(RuntimeError, match="logits processor did not run"):
        score_centering_ppo_loss(config, model_output={"log_probs": torch.zeros(1, 2)}, data=None)
