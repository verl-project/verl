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

"""CPU coverage for Future-KL Influenced Policy Optimization (https://arxiv.org/abs/2603.19835)."""

import math
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import compute_policy_loss_fipo, compute_policy_loss_vanilla, get_policy_loss_fn
from verl.trainer.ppo.fipo import compute_discounted_future_kl, compute_fipo_influence, get_fipo_config
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config import ActorConfig, FipoConfig, PolicyLossConfig
from verl.workers.utils.losses import ppo_loss

MODES = ["token-mean", "token-sum", "seq-mean-token-sum", "seq-mean-token-mean", "seq-mean-token-sum-norm"]
FIPO_METRICS = {
    "actor/fipo_future_kl_mean",
    "actor/fipo_influence_weight_mean",
    "actor/fipo_safety_keep_ratio",
    "actor/fipo_clipfrac",
}


def _actor_config(mode="token-mean", **fipo):
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode=mode,
        policy_loss=PolicyLossConfig(loss_mode="fipo", fipo=FipoConfig(**fipo)),
    )


def _brute_force(delta, mask, participating, decay_rate):
    # Sum each suffix independently in double precision, including the current token.
    values = torch.where(mask & participating, delta.double(), 0.0)
    powers = 2.0 ** (-torch.arange(delta.size(1), dtype=torch.float64) / decay_rate)
    result = torch.empty_like(values)
    for t in range(delta.size(1)):
        result[:, t] = (values[:, t:] * powers[: delta.size(1) - t]).sum(1)
    return torch.where(mask, result, 0.0).to(delta.dtype)


@pytest.mark.parametrize("length", [0, 1, 5, 17, 128, 256, 300, 1025])
@pytest.mark.parametrize("chunk_size", [1, 7, 128])
@pytest.mark.parametrize("decay_rate", [0.5, 32.0, 128.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_discounted_future_kl_matches_suffix_sums(length, chunk_size, decay_rate, dtype):
    generator = torch.Generator().manual_seed(17)
    delta = torch.randn(2, length, generator=generator, dtype=dtype) * 0.1
    mask = torch.rand(2, length, generator=generator) > 0.2
    participating = torch.rand(2, length, generator=generator) > 0.3
    actual = compute_discounted_future_kl(delta, mask, decay_rate, participating, chunk_size)
    expected = _brute_force(delta, mask, participating, decay_rate)
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("decay_rate", [0.05, 1.0, 1e6])
@pytest.mark.parametrize("chunk_size", [1, 3, 16, 64, 128, 512])
def test_gaps_preserve_distance_across_chunks(decay_rate, chunk_size):
    mask = torch.tensor([[1, 1, 0, 0, 1, 1]], dtype=torch.bool).repeat(1, 47)
    delta = torch.linspace(-1, 1, mask.numel(), dtype=torch.float64).reshape_as(mask)
    actual = compute_discounted_future_kl(delta, mask, decay_rate, chunk_size=chunk_size)
    torch.testing.assert_close(actual, _brute_force(delta, mask, mask, decay_rate), atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_long_response_matches_geometric_series(dtype):
    length, decay_rate, value = 4096, 32.0, 0.125
    delta = torch.full((1, length), value, dtype=dtype)
    mask = torch.ones_like(delta, dtype=torch.bool)
    remaining = torch.arange(length, 0, -1, dtype=torch.float64)
    gamma = 2 ** (-1 / decay_rate)
    expected = (value * (1 - gamma**remaining) / (1 - gamma)).to(dtype).unsqueeze(0)
    blocked = compute_discounted_future_kl(delta, mask, decay_rate, chunk_size=128)
    serial = compute_discounted_future_kl(delta, mask, decay_rate, chunk_size=1)
    # The serial recurrence rounds the carry at every token.
    block_tol, serial_tol = (5e-7, 3e-6) if dtype == torch.float32 else (1e-13, 1e-13)
    torch.testing.assert_close(blocked, expected, atol=0, rtol=block_tol)
    torch.testing.assert_close(serial, expected, atol=0, rtol=serial_tol)
    torch.testing.assert_close(blocked, serial, atol=0, rtol=serial_tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_cpu_autocast_preserves_future_kl_and_policy_loss(dtype):
    # Leave a partial first block and a valid token count that bf16 cannot represent exactly.
    current = torch.linspace(-0.1, 0.1, 263).reshape(1, -1).to(dtype).requires_grad_()
    mask = torch.ones_like(current)
    mask[:, 125:127] = 0
    cfg = _actor_config(clip_high_only=False)
    reference = current.detach().to(torch.float64 if dtype == torch.float64 else torch.float32)
    expected_kl = _brute_force(reference, mask.bool(), mask.bool(), cfg.policy_loss.fipo.decay_rate)

    def evaluate(log_prob, response_mask):
        return compute_policy_loss_fipo(
            torch.zeros_like(log_prob),
            log_prob,
            torch.ones_like(log_prob),
            response_mask,
            config=cfg,
            metrics_as_tensors=True,
        )

    expected_loss, expected_metrics = evaluate(reference, mask.to(reference.dtype))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        future_kl = compute_discounted_future_kl(current, mask, cfg.policy_loss.fipo.decay_rate)
        loss, metrics = evaluate(current, mask)
    torch.testing.assert_close(future_kl, expected_kl)
    torch.testing.assert_close(metrics["actor/fipo_future_kl_mean"], expected_kl.sum() / mask.bool().sum())
    torch.testing.assert_close((loss, metrics), (expected_loss, expected_metrics), atol=0, rtol=0)
    assert torch.isfinite(torch.autograd.grad(loss, current)[0]).all()


@pytest.mark.parametrize("clip_ratio_c", [0, -1, math.nan, math.inf, True])
def test_invalid_dual_clip_bound(clip_ratio_c):
    ones = torch.ones(1, 2)
    with pytest.raises(ValueError, match="clip_ratio_c"):
        compute_fipo_influence(ones, ones, ones, ones, FipoConfig(), clip_ratio_c=clip_ratio_c)


@pytest.mark.parametrize("enabled", [True, False])
def test_dual_clip_participation(enabled):
    ratio = torch.tensor([[1.0, 4.0, 3.0]])
    cfg = FipoConfig(decay_rate=1, dual_clip_participation_mask=enabled)
    _, stats = compute_fipo_influence(ratio.log(), ratio, -ratio, torch.ones_like(ratio), cfg, clip_ratio_c=3.0)
    expected = math.log(3) / 4 + (0 if enabled else math.log(4) / 2)
    assert stats["future_kl"][0, 0].item() == pytest.approx(expected)
    assert stats["participating"].tolist() == [[True, not enabled, True]]


def test_no_gradient_through_future_ppo_clipped_token():
    # The second ratio increases the first weight, but its own positive-advantage loss is clipped.
    log_prob = torch.tensor([[0.0, 0.4]], requires_grad=True)
    ones = torch.ones_like(log_prob)
    cfg = _actor_config(clip_range=None, decay_rate=1.0)
    weights, stats = compute_fipo_influence(log_prob, log_prob.exp(), ones, ones, get_fipo_config(cfg))
    assert not weights.requires_grad
    assert all(not tensor.requires_grad for tensor in stats.values())
    loss, _ = compute_policy_loss_fipo(torch.zeros_like(ones), log_prob, ones, ones, config=cfg)
    grad = torch.autograd.grad(loss, log_prob)[0]
    assert grad[0, 0].item() == pytest.approx(-math.exp(0.2) / 2)
    assert grad[0, 1].item() == 0.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("clip_range", [0.0, 0.4])
def test_weighted_gradient_and_vanilla_equivalence(dtype, clip_range):
    # Unclipped positive and negative tokens, upper and lower PPO clipping, then Dual-Clip.
    ratio = torch.tensor([[1.1, 1.05, 1.4, 0.5, 4.0]], dtype=dtype)
    adv = torch.tensor([[1.0, -2.0, 1.0, -1.0, -1.0]], dtype=dtype)
    log_prob = ratio.log().requires_grad_()
    mask = torch.ones_like(adv)
    cfg = _actor_config(clip_range=clip_range, safety_threshold=None, clip_high_only=False)
    inputs = (torch.zeros_like(adv), log_prob, adv, mask)
    vanilla, vanilla_metrics = compute_policy_loss_vanilla(*inputs, config=cfg)
    loss, metrics = compute_policy_loss_fipo(*inputs, config=cfg)
    base_grad = torch.autograd.grad(vanilla, log_prob)[0]
    grad = torch.autograd.grad(loss, log_prob)[0]
    weights, _ = compute_fipo_influence(log_prob, ratio, adv, mask, get_fipo_config(cfg), cfg.clip_ratio_c)
    analytical = -adv * ratio / ratio.numel()
    analytical[:, 2:] = 0
    torch.testing.assert_close(base_grad, analytical)
    torch.testing.assert_close(grad, weights * analytical, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(grad, weights * base_grad, atol=1e-7, rtol=1e-6)
    if clip_range == 0:
        assert torch.equal(loss, vanilla)
        assert torch.equal(grad, base_grad)
        assert vanilla_metrics == {key: metrics[key] for key in vanilla_metrics}


@pytest.mark.parametrize("threshold,minimum", [(2.0, 0.8), (2.0, 0.6), (None, 0.8)])
def test_safety_cap_and_keep_ratio(threshold, minimum):
    # Row two has a large negative future log-ratio. Rows three and four fail one trigger each.
    ratio = torch.tensor([[2.5, 1.0], [2.5, 0.01], [2.5, 1.0], [2.0, 1.0]])
    mask = torch.tensor([[1, 0], [1, 1], [1, 0], [1, 0]], dtype=torch.bool)
    adv = torch.tensor([[-1, 0], [-1, 1], [1, 0], [-1, 0]])
    cfg = _actor_config(clip_range=None, decay_rate=1.0, safety_threshold=threshold, safety_min_weight=minimum)
    weights, stats = compute_fipo_influence(ratio.log(), ratio, adv, mask, get_fipo_config(cfg))
    expected = torch.tensor([[2.5, 1.0], [0.25, 0.01], [2.5, 1.0], [2.0, 1.0]])
    if threshold is not None:
        expected[:2, 0] = torch.tensor([1.0, minimum])
    torch.testing.assert_close(weights, expected)
    assert stats["safety_triggered"].sum() == (0 if threshold is None else 2)
    _, metrics = compute_policy_loss_fipo(torch.zeros_like(ratio), ratio.log(), adv, mask, config=cfg)
    keep = metrics["actor/fipo_safety_keep_ratio"]
    assert keep.aggregation == AggregationType.MEAN
    assert keep.aggregate() == pytest.approx(1 if threshold is None else 3 / 5)
    assert metrics["actor/fipo_clipfrac"].aggregate() == 0


@pytest.mark.parametrize(
    "high_only,radius,expected,clipped",
    [
        (True, 0.2, [1, 1, 1.1, 1.2], 3),
        (False, 0.2, [0.8, 0.9, 1.1, 1.2], 2),
        (False, 1.5, [0.1, 0.9, 1.1, 2.5], 1),
    ],
)
def test_clipping_modes_and_fraction(high_only, radius, expected, clipped):
    ratio = torch.tensor([[0.1], [0.9], [1.1], [2.8], [2.9]])
    mask = torch.tensor([[1], [1], [1], [1], [0]])
    cfg = _actor_config(clip_range=radius, clip_high_only=high_only)
    weights, _ = compute_fipo_influence(ratio.log(), ratio, ratio, mask, get_fipo_config(cfg))
    torch.testing.assert_close(weights[:, 0], torch.tensor([*expected, 1.0]))
    _, metrics = compute_policy_loss_fipo(torch.zeros_like(ratio), ratio.log(), ratio, mask, config=cfg)
    assert metrics["actor/fipo_clipfrac"].aggregate() == pytest.approx(clipped / 4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("limit", [5.0, 20.0])
def test_overflow_guard_and_precision(dtype, limit):
    delta = torch.full((2, 100), 20.0, dtype=dtype)
    delta[1].neg_()
    ones = torch.ones_like(delta)
    cfg = FipoConfig(clip_range=None, max_future_kl=limit)
    weights, stats = compute_fipo_influence(delta, delta.exp(), ones, ones, cfg)
    compute_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    assert stats["future_kl"].dtype == stats["influence_weight"].dtype == compute_dtype
    assert stats["future_kl"][0, 0] > 100
    assert torch.isfinite(weights).all()
    expected = torch.tensor([min(math.exp(limit), torch.finfo(dtype).max), math.exp(-limit)], dtype=dtype)
    torch.testing.assert_close(weights, expected[:, None].expand_as(weights))
    assert not stats["clipped"].any()


@pytest.mark.parametrize("max_future_kl", [20.0, 100.0])
def test_large_max_future_kl_unclipped_stays_finite(max_future_kl):
    # Regression for max_future_kl exceeding float32 exp range with clip_range=None and positive advantages.
    current = torch.ones((1, 256), dtype=torch.float32, requires_grad=True)
    old = torch.zeros_like(current)
    adv = torch.ones_like(current)
    mask = torch.ones_like(current, dtype=torch.bool)
    cfg = _actor_config(decay_rate=256.0, clip_range=None, max_future_kl=max_future_kl)

    weights, stats = compute_fipo_influence(
        current.detach(), current.detach().exp(), adv, mask, get_fipo_config(cfg), cfg.clip_ratio_c
    )
    assert stats["future_kl"][0, 0].item() == pytest.approx(184.915, rel=1e-3)
    assert torch.isfinite(weights).all()
    if max_future_kl == 20.0:
        assert weights[0, 0].item() == pytest.approx(math.exp(20.0), rel=1e-6)
    else:
        assert weights[0, 0].item() == pytest.approx(math.exp(math.log(torch.finfo(torch.float32).max) * 0.5), rel=1e-6)

    loss, metrics = compute_policy_loss_fipo(old, current, adv, mask, config=cfg, metrics_as_tensors=True)
    assert torch.isfinite(loss)
    assert torch.isfinite(torch.autograd.grad(loss, current)[0]).all()
    assert all(torch.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize("field", ["log_prob", "old_log_prob", "advantages", "rollout_is_weights", "all"])
def test_nonfinite_padding_does_not_change_loss_metrics_or_gradients(field):
    mask = torch.tensor([[1, 0, 1, 0, 0]], dtype=torch.bool)
    padding = torch.tensor([math.nan, math.inf, -math.inf])
    cfg = _actor_config("seq-mean-token-mean")

    def evaluate(padded):
        inputs = {
            "log_prob": torch.tensor([[0.1, 0, 0.9, 0, 0]]),
            "old_log_prob": torch.zeros(1, 5),
            "advantages": torch.tensor([[1.0, 0, -1.0, 0, 0]]),
            "rollout_is_weights": torch.ones(1, 5),
        }
        for name, value in inputs.items():
            if padded and field in ("all", name):
                value[~mask] = padding
            value.requires_grad_()
        loss, metrics = compute_policy_loss_fipo(
            **inputs, response_mask=mask, config=cfg, loss_agg_mode=cfg.loss_agg_mode, metrics_as_tensors=True
        )
        grads = torch.autograd.grad(loss, tuple(inputs.values()))
        for grad in grads:
            assert torch.isfinite(grad).all() and (grad[~mask] == 0).all()
        assert all(isinstance(value, torch.Tensor) and not value.requires_grad for value in metrics.values())
        return loss, metrics, grads

    torch.testing.assert_close(evaluate(True), evaluate(False))


def test_helpers_ignore_nonfinite_padding_and_nonparticipants():
    mask = torch.tensor([[1, 0, 0, 0, 1]], dtype=torch.bool)
    delta = torch.tensor([[0.0, math.nan, math.inf, -math.inf, 0.1]])
    ratio = torch.where(mask, delta.exp(), delta)
    weights, stats = compute_fipo_influence(delta, ratio, delta, mask, FipoConfig(decay_rate=1), clip_ratio_c=3)
    expected = torch.tensor([[0.1 / 16, 0, 0, 0, 0.1]])
    torch.testing.assert_close(stats["future_kl"], expected)
    torch.testing.assert_close(weights, expected.exp())
    torch.testing.assert_close(stats["participating"], mask)
    assert not stats["safety_triggered"].any() and not stats["clipped"].any()
    # A participation mask alone removes contributions but preserves the output at those positions.
    actual = compute_discounted_future_kl(delta, torch.ones_like(mask), 1, participation_mask=mask)
    torch.testing.assert_close(actual, torch.tensor([[0.1 / 16, 0.1 / 8, 0.1 / 4, 0.1 / 2, 0.1]]))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape", [(2, 0), (2, 1), (2, 5), (0, 0), (0, 5), (0, 10)])
@pytest.mark.parametrize("global_counts", [False, True])
def test_empty_or_fully_masked_response(mode, shape, global_counts):
    cfg = _actor_config(mode)
    if global_counts:
        cfg.global_batch_info.update(batch_num_tokens=0, global_batch_size=0)
    current = torch.ones(shape, requires_grad=True)
    zeros = torch.zeros_like(current)
    loss, metrics = compute_policy_loss_fipo(
        zeros, current, current.detach(), zeros, mode, cfg, metrics_as_tensors=True
    )
    assert loss.item() == 0
    assert all(value.item() == 0 for value in metrics.values())
    assert torch.equal(torch.autograd.grad(loss, current)[0], zeros)


@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (0, 10)])
def test_empty_batch_helpers(shape):
    empty = torch.empty(shape, dtype=torch.float16, requires_grad=True)
    mask = torch.empty(shape, dtype=torch.bool)
    expected = torch.empty(shape, dtype=torch.float32)
    torch.testing.assert_close(compute_discounted_future_kl(empty, mask, 32.0), expected)
    weights, stats = compute_fipo_influence(empty, empty, empty, mask, FipoConfig(), clip_ratio_c=3.0)
    torch.testing.assert_close(weights, empty)
    torch.testing.assert_close(stats["future_kl"], expected)
    assert all(t.shape == shape and not t.requires_grad for t in stats.values())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_single_token(dtype):
    current = torch.tensor([[0.1]], dtype=dtype, requires_grad=True)
    ones = torch.ones_like(current)
    weights, stats = compute_fipo_influence(current, current.exp(), ones, ones, FipoConfig())
    torch.testing.assert_close(weights, current.exp())
    torch.testing.assert_close(stats["future_kl"], current.float())
    loss, metrics = compute_policy_loss_fipo(
        torch.zeros_like(current), current, ones, ones.bool(), config=_actor_config(), metrics_as_tensors=True
    )
    assert torch.isfinite(loss) and torch.isfinite(torch.autograd.grad(loss, current)[0]).all()
    assert all(torch.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize("active", [False, True])
def test_fp16_ppo_extreme_ratios_and_empty_mask(active):
    current = torch.full((1, 100), 20.0, dtype=torch.float16, requires_grad=True)
    mask = torch.full_like(current, float(active))
    cfg = _actor_config(clip_range=None, dual_clip_participation_mask=False)
    loss, metrics = compute_policy_loss_fipo(
        torch.zeros_like(current), current, torch.ones_like(current), mask, config=cfg, metrics_as_tensors=True
    )
    assert loss.item() == pytest.approx(-1.2 * math.exp(20) if active else 0)
    assert torch.equal(torch.autograd.grad(loss, current)[0], torch.zeros_like(current))
    assert all(torch.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("scale", [None, 7])
def test_rollout_weights_and_reductions(mode, scale):
    current = torch.tensor([[0.02, 0.1, 0.0], [0.05, 0.0, 0.0]], requires_grad=True)
    old = torch.zeros_like(current)
    adv = torch.tensor([[1.0, -1.0, 2.0], [-2.0, 1.0, 1.0]])
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.bool)
    rollout = torch.tensor([[0.5, 1.5, 0.6], [1.2, 0.7, 1.0]])
    cfg = _actor_config(mode, decay_rate=1.0)
    cfg.global_batch_info.update(loss_scale_factor=scale)
    actual, _ = compute_policy_loss_fipo(old, current, adv, mask, mode, cfg, rollout)
    # All ratios are inside the PPO bounds. The first weight uses 0.02 + 0.5 * 0.1.
    influence = torch.tensor([[0.07, 0.1, 0.0], [0.05, 0.0, 0.0]]).exp()
    tokens = -adv * current.exp() * influence * rollout * mask
    expected = {
        "token-mean": tokens.sum() / mask.sum(),
        "token-sum": tokens.sum(),
        "seq-mean-token-sum": tokens.sum(1).mean(),
        "seq-mean-token-mean": (tokens.sum(1) / mask.sum(1)).mean(),
        "seq-mean-token-sum-norm": tokens.sum(1).mean() / (scale or mask.size(1)),
    }[mode]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, current)[0], torch.autograd.grad(expected, current)[0])


@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum-norm"])
@pytest.mark.parametrize("dp_size", [1, 2])
def test_update_loss_gradients_and_metrics_across_microbatches_and_ranks(mode, dp_size):
    current = torch.tensor([[0.1, -0.4, 0.0, 0.9, 0.1], [0.05, 0.0, 0.1, 0.0, 0.0]], requires_grad=True)
    mask = torch.tensor([[1, 1, 0, 1, 1], [1, 0, 1, 0, 0]], dtype=torch.bool)
    adv = torch.tensor([[1, 1, 0, -1, 1], [1, 0, -1, 0, 0]])
    old = torch.zeros_like(current)
    cfg = _actor_config(mode)
    expected, reference = compute_policy_loss_fipo(old, current, adv, mask, mode, cfg, metrics_as_tensors=True)
    assert all(isinstance(value, torch.Tensor) and not value.requires_grad for value in reference.values())
    assert reference["actor/fipo_safety_keep_ratio"].item() == pytest.approx(5 / 6)
    assert reference["actor/fipo_clipfrac"].item() == pytest.approx(3 / 6)
    cfg.global_batch_info.update(dp_size=dp_size, global_batch_size=2, batch_num_tokens=mask.sum())
    totals = dict.fromkeys(FIPO_METRICS, 0.0)
    losses = []
    for row in (slice(0, 1), slice(1, 2)):
        loss, metrics = compute_policy_loss_fipo(old[row], current[row], adv[row], mask[row], mode, cfg)
        losses.append(loss)
        for key in totals:
            assert isinstance(metrics[key], Metric) and metrics[key].aggregation == AggregationType.SUM
            totals[key] += metrics[key].aggregate()
    # A worker sums micro-batches, then DP averages the workers.
    actual = sum(losses) / dp_size
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, current)[0], torch.autograd.grad(expected, current)[0])
    for key, total in totals.items():
        assert total / dp_size == pytest.approx(reference[key].item())


@pytest.mark.parametrize("batch_info", [None, {"batch_num_tokens": 4, "dp_size": 1}])
def test_dict_config_policy_loss(batch_info):
    cfg = OmegaConf.create({"clip_ratio": 0.1, "policy_loss": {"loss_mode": "fipo", "fipo": {"decay_rate": 1.0}}})
    if batch_info is not None:
        cfg.global_batch_info = batch_info
        cfg.clip_ratio_low = None
        cfg.clip_ratio_high = 0.15
    OmegaConf.set_readonly(cfg, True)
    current = torch.tensor([[0.0, 0.2]])
    ones = torch.ones_like(current)
    loss, metrics = compute_policy_loss_fipo(torch.zeros_like(current), current, ones, ones, config=cfg)
    # The first influence is exp(0.2 / 2). The second hits both upper clipping bounds.
    upper, count = (1.1, 2) if batch_info is None else (1.15, 4)
    assert loss.item() == pytest.approx(-(math.exp(0.1) + upper * 1.2) / count)
    assert metrics["actor/fipo_future_kl_mean"].aggregate() == pytest.approx(0.3 / count)


def test_policy_loss_preserves_inputs_and_batch_info():
    cfg = _actor_config()
    cfg.global_batch_info.update(dp_size=2, batch_num_tokens=torch.tensor(6), global_batch_size=2)
    inputs = {
        "old_log_prob": torch.tensor([[-1.0, -2.0, -3.0, -4.0]]),
        "log_prob": torch.tensor([[-0.9, -1.0, -0.5, -2.0]], requires_grad=True),
        "advantages": torch.tensor([[1.0, -2.0, -1.0, 3.0]]),
        "response_mask": torch.tensor([[1, 1, 1, 0]], dtype=torch.bool),
        "rollout_is_weights": torch.tensor([[0.5, 1.5, 0.75, 2.0]]),
    }
    originals = {key: value.detach().clone() for key, value in inputs.items()}
    batch_info = deepcopy(cfg.global_batch_info)
    loss, _ = compute_policy_loss_fipo(**inputs, config=cfg)
    torch.autograd.grad(loss, inputs["log_prob"])
    torch.testing.assert_close(inputs, originals, atol=0, rtol=0)
    torch.testing.assert_close(cfg.global_batch_info, batch_info, atol=0, rtol=0)


@pytest.mark.parametrize("explicit", [False, True])
def test_ppo_loss_and_registry(explicit):
    assert get_policy_loss_fn("fipo") is compute_policy_loss_fipo
    if explicit:
        cfg = _actor_config(clip_range=0.05)
    else:
        cfg = ActorConfig(strategy="fsdp", rollout_n=1, policy_loss=OmegaConf.create({"loss_mode": "fipo"}))
        assert get_fipo_config(cfg) == FipoConfig()
    data = TensorDict(
        {
            "prompts": torch.ones(1, 1, dtype=torch.long),
            "responses": torch.ones(1, 2, dtype=torch.long),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "response_mask": torch.ones(1, 2, dtype=torch.long),
            "advantages": torch.ones(1, 2),
            "old_log_probs": torch.full((1, 2), -2.0),
            "rollout_is_weights": torch.tensor([[0.5, 1.5]]),
        },
        batch_size=[1],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=4, global_batch_size=2)
    output = {"log_probs": torch.full((3,), -1.7)}
    loss, metrics = ppo_loss(cfg, output, data)
    weight = 1.05 if explicit else 1.2
    # Both tokens hit the PPO upper bound and the influence upper bound.
    assert loss.item() == pytest.approx(-1.2 * weight * 2 / 4)
    assert metrics["actor/fipo_influence_weight_mean"].aggregate() == pytest.approx(weight * 2 / 4)
    assert all(metrics[key].aggregation == AggregationType.SUM for key in FIPO_METRICS)


@pytest.mark.parametrize("name,strategy", [("actor", "fsdp"), ("dp_actor", "fsdp2"), ("megatron_actor", "megatron")])
@pytest.mark.parametrize("override", [False, True])
def test_hydra_actor_config(name, strategy, override):
    overrides = [f"strategy={strategy}", "ppo_micro_batch_size_per_gpu=1"]
    if override:
        overrides += ["policy_loss.loss_mode=fipo", "policy_loss.fipo.decay_rate=64.0"]
    with initialize_config_dir(config_dir=str(Path("verl/trainer/config/actor").resolve()), version_base=None):
        cfg = compose(config_name=name, overrides=overrides)
    assert cfg.policy_loss.fipo._target_ == "verl.workers.config.FipoConfig"
    policy = omega_conf_to_dataclass(cfg).policy_loss
    assert policy.loss_mode == ("fipo" if override else "vanilla")
    assert isinstance(policy.fipo, FipoConfig)
    assert policy.fipo == FipoConfig(decay_rate=64.0 if override else 32.0)


def test_default_vanilla_policy_is_unchanged():
    cfg = ActorConfig(strategy="fsdp", rollout_n=1)
    assert cfg.policy_loss.loss_mode == "vanilla"
    loss_fn = get_policy_loss_fn(cfg.policy_loss.loss_mode)
    assert loss_fn is compute_policy_loss_vanilla
    current = torch.tensor([[0.1, 0.5, 2.0]], requires_grad=True)
    adv = torch.tensor([[1.0, 1.0, -1.0]])
    loss, metrics = loss_fn(torch.zeros_like(current), current, adv, torch.ones_like(adv), config=cfg)
    assert loss.item() == pytest.approx((-math.exp(0.1) - 1.2 + 3) / 3)
    assert set(metrics) == {"actor/pg_clipfrac", "actor/pg_clipfrac_lower", "actor/ppo_kl"}
    torch.testing.assert_close(torch.autograd.grad(loss, current)[0], torch.tensor([[-math.exp(0.1) / 3, 0.0, 0.0]]))


_INVALID = {
    "decay_rate": [0, -1, math.nan, math.inf, True],
    "clip_range": [-0.1, math.nan, math.inf, False],
    "safety_threshold": [0, -1, math.nan, math.inf, True],
    "safety_min_weight": [-0.1, 1.1, math.nan, math.inf, False],
    "max_future_kl": [0, -1, math.nan, math.inf, True],
    "chunk_size": [0, -1, 1.5, True],
    "clip_high_only": [0, "true"],
    "dual_clip_participation_mask": [1, "false"],
}


@pytest.mark.parametrize("name,value", [(name, value) for name, values in _INVALID.items() for value in values])
def test_invalid_settings(name, value):
    with pytest.raises(ValueError, match=name):
        FipoConfig(**{name: value})
    if name in ("decay_rate", "chunk_size"):
        ones = torch.ones(1, 2)
        with pytest.raises(ValueError, match=name):
            compute_discounted_future_kl(ones, ones, **{"decay_rate": 1, name: value})


def test_invalid_shapes():
    ones = torch.ones(2, 3)
    with pytest.raises(ValueError, match="2D"):
        compute_discounted_future_kl(ones[0], ones[0], 1)
    with pytest.raises(ValueError, match="response_mask"):
        compute_discounted_future_kl(ones, ones[:1], 1)
    with pytest.raises(ValueError, match="participation_mask"):
        compute_discounted_future_kl(ones, ones, 1, ones[:1])
    with pytest.raises(ValueError, match="2D"):
        compute_fipo_influence(*([ones[0]] * 4), FipoConfig())
    for i in range(4):
        inputs = [ones] * 4
        inputs[i] = ones[:1]
        with pytest.raises(ValueError, match="shape"):
            compute_fipo_influence(*inputs, FipoConfig())
