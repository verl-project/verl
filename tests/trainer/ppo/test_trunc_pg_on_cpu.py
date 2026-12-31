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
"""CPU coverage for learner-recomputed support and processed rollout scores."""

import math

import pytest
import torch

from verl.protocol import DataProto
from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.trunc_support import compute_vllm_truncation_mask_and_log_mass


def _reference_support(row, top_p, top_k, min_p):
    """Scalar sampling in probability space. Stop as soon as the retained nucleus reaches p."""
    weights = [math.exp(x - max(row)) for x in row]
    candidates = [i for i, w in enumerate(weights) if w > 0 and w >= min_p * max(weights)]
    candidates.sort(key=lambda i: (-row[i], i))
    if 0 < top_k < len(candidates):
        candidates = candidates[:top_k]
    if top_p == 1:
        return candidates
    total = math.fsum(weights[i] for i in candidates)
    included = []
    for i in candidates:
        included.append(i)
        if math.fsum(weights[j] for j in included) >= top_p * total:
            break
    return included


@pytest.mark.parametrize(
    "top_p,top_k,min_p",
    [
        (1.0, -1, 0.0),
        (1.0, 0, 0.0),
        (1.0, 99, 0.0),
        (1.0, 1, 0.0),
        (1.0, 3, 0.0),
        (1.0, -1, 0.5),
        (1.0, -1, 1.0),
        (0.5, -1, 0.0),
        (0.01, -1, 0.0),
        (0.6, 2, 0.0),
        (0.6, -1, 0.4),
        (0.83, 4, 0.17),
    ],
)
@pytest.mark.parametrize("include_sampled", [False, True])
def test_filters_against_scalar_reference_for_every_label(top_p, top_k, min_p, include_sampled):
    """Compare every possible sampled label with a scalar probability-space sampler."""
    random = torch.randn(6, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(42))
    rows = random.tolist() + [
        [0.0] * 5,
        [-0.5, 0.0, -1.0, 0.0, 0.0],
        [math.log(p) for p in (0.45, 0.25, 0.1, 0.1, 0.1)],
    ]
    logits = torch.tensor(rows, dtype=torch.float64)
    labels = torch.arange(5, dtype=torch.int32).expand(len(rows), -1)
    actual, membership, conditional = compute_vllm_truncation_mask_and_log_mass(
        logits[:, None, :].expand(-1, 5, -1),
        labels,
        top_p,
        top_k,
        min_p,
        chunk_size=3,
        include_sampled=include_sampled,
        return_log_probs=True,
    )
    expected = torch.empty_like(actual)
    original = torch.zeros_like(labels, dtype=torch.bool)
    for i, row in enumerate(rows):
        support = _reference_support(row, top_p, top_k, min_p)
        original[i, support] = True
        probs = logits[i].softmax(dim=-1)
        for label in range(len(row)):
            included = sorted(set(support) | {label}) if include_sampled else support
            expected[i, label] = probs[included].sum().log()
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(membership, original)
    expected_lp = logits.log_softmax(-1) - expected
    if not include_sampled:
        expected_lp.masked_fill_(~original, -torch.inf)
    torch.testing.assert_close(conditional, expected_lp, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "row,top_p,top_k,min_p,expected_ids",
    [
        ([0.0] * 4, 0.5, -1, 0.0, [0, 1]),
        ([0.0] * 4, 0.50001, -1, 0.0, [0, 1, 2]),
        ([0.0, 1.0, 1.0, 1.0], 1.0, 2, 0.0, [1, 2]),
        ([2, 1, 1, 0], 1.0, 2, 0.0, [0, 1]),
        ([2, 1, 1, 0], 0.65, 2, 0.2, [0]),
        ([2, 1, 1, 0], 0.85, 2, 0.2, [0, 1]),
        ([1, 1, 0], 0.4, -1, 0.0, [0]),
        ([1, 1, 0], 0.5, -1, 0.0, [0, 1]),
        ([2, 1, 0], 0.4, -1, 0.0, [0]),
        ([0.0, -math.log(2), -math.log(4)], 1.0, -1, 0.5, [0, 1]),
        ([math.log(p) for p in (0.45, 0.25, 0.1, 0.1, 0.1)], 0.6, -1, 0.4, [0]),
        ([math.log(p) for p in (0.5, 0.3, 0.2)], 0.6, 2, 0.0, [0]),
    ],
)
def test_inclusive_boundaries_and_conditional_nucleus(row, top_p, top_k, min_p, expected_ids):
    """Check ties and the top-p cutoff after applying the other filters."""
    logits = torch.tensor(row, dtype=torch.float64).expand(len(row), -1)
    _, keep = compute_vllm_truncation_mask_and_log_mass(logits, torch.arange(len(row)), top_p, top_k, min_p)
    assert keep.nonzero().flatten().tolist() == expected_ids


def test_min_p_threshold_in_sampler_logit_space():
    """Exercise a float32 boundary where testing rounded probabilities changes membership."""
    # At this fp32 boundary a probability-space comparison can retain a different token.
    row = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float32).log()
    _, member = compute_vllm_truncation_mask_and_log_mass(row.expand(4, -1), torch.arange(4), min_p=0.75)
    torch.testing.assert_close(member, row >= row.max() + torch.tensor(0.75).log())


@pytest.mark.parametrize("temperature,expected_ids", [(0.5, [0]), (1.0, [0, 1]), (2.0, [0, 1, 2])])
def test_truncation_uses_already_scaled_logits(temperature, expected_ids):
    """Vary temperature before computing the same row's nucleus."""
    raw = torch.tensor([0.5, 0.25, 0.125, 0.125], dtype=torch.float64).log()
    logits = (raw / temperature).expand(4, -1)
    mass, member = compute_vllm_truncation_mask_and_log_mass(logits, torch.arange(4), top_p=0.72)
    assert member.nonzero().flatten().tolist() == expected_ids
    expected = logits[0].softmax(-1)[expected_ids].sum().log()
    torch.testing.assert_close(mass, expected.expand_as(mass))


@pytest.mark.parametrize("temperature", [0.7, torch.full((2,), 0.7)])
def test_bf16_temperature_before_nucleus(temperature):
    row = torch.tensor([8.0, 8.0625], dtype=torch.bfloat16)
    mass, member = compute_vllm_truncation_mask_and_log_mass(
        row.expand(2, -1), torch.arange(2), top_p=0.52, temperature=temperature
    )
    assert member.tolist() == [False, True]
    full = (row.float() / 0.7).log_softmax(-1)
    torch.testing.assert_close((full[1] - mass[1]).exp(), torch.tensor(1.0), atol=1e-6, rtol=0)


@pytest.mark.parametrize("valid_vocab_size,banned", [(2, [2]), (2, None), (None, [-1])])
@pytest.mark.parametrize("top_p,keep", [(0.8, [0, 1]), (0.5, [0]), (1.0, [0, 1])])
def test_provider_mask_precedes_sampling_filters(valid_vocab_size, banned, top_p, keep):
    row = torch.tensor([0.5, 0.0, 1.5])
    mass, member = compute_vllm_truncation_mask_and_log_mass(
        row.expand(3, -1), torch.arange(3), top_p=top_p, valid_vocab_size=valid_vocab_size, banned_token_ids=banned
    )
    assert member.nonzero().flatten().tolist() == keep
    conditional = row.log_softmax(-1)[keep] - mass[keep]
    torch.testing.assert_close((conditional - row[keep].log_softmax(-1)).exp(), torch.ones(len(keep)))
    torch.testing.assert_close(row, torch.tensor([0.5, 0.0, 1.5]))


def test_nucleus_normalizes_over_finite_candidates_with_large_oov_logit():
    row = torch.tensor([0.5, 0.0, 1000.0])
    mass, member = compute_vllm_truncation_mask_and_log_mass(
        row.expand(3, -1), torch.arange(3), top_p=0.8, min_p=0.5, banned_token_ids=[2], include_sampled=True
    )
    assert member.tolist() == [True, True, False]
    torch.testing.assert_close(mass, (row[:2].logsumexp(0) - row.logsumexp(0)).expand_as(mass))


@pytest.mark.parametrize("include_sampled", [False, True])
def test_empty_provider_support_has_zero_mass_and_finite_backward(include_sampled):
    logits = torch.tensor([[1.0, 2.0], [-torch.inf, -torch.inf]], requires_grad=True)
    temperature = torch.full((2,), 0.7, requires_grad=True)
    mass, member = compute_vllm_truncation_mask_and_log_mass(
        logits,
        torch.tensor([0, 1]),
        valid_vocab_size=0,
        temperature=temperature,
        min_p=0.5,
        top_k=1,
        top_p=0.7,
        include_sampled=include_sampled,
    )
    assert mass.isneginf().all() and not member.any()
    grad = torch.autograd.grad(mass.sum(), (logits, temperature))
    torch.testing.assert_close(grad, (torch.zeros_like(logits), torch.zeros_like(temperature)))


@pytest.mark.parametrize("exclusions", [dict(valid_vocab_size=2), dict(banned_token_ids=[-1])])
def test_masked_maximum_does_not_erase_conditional_scores(exclusions):
    logits = torch.tensor([[0.5, 0.0, 1e8]], requires_grad=True)
    _, member, conditional = compute_vllm_truncation_mask_and_log_mass(
        logits.expand(3, -1), torch.arange(3), return_log_probs=True, include_sampled=True, **exclusions
    )
    assert member.tolist() == [True, True, False]
    expected = logits[0].index_fill(0, torch.tensor([-1]), -torch.inf).log_softmax(0)
    torch.testing.assert_close(conditional, expected)
    torch.testing.assert_close(
        torch.autograd.grad(conditional[:2].sum(), logits)[0], torch.autograd.grad(expected[:2].sum(), logits)[0]
    )


def test_negative_infinity_is_never_a_member_without_filters():
    logits = torch.tensor([[0.0, -torch.inf], [-torch.inf, -torch.inf]], requires_grad=True)
    mass, member = compute_vllm_truncation_mask_and_log_mass(logits, torch.ones(2, dtype=torch.long))
    assert mass.tolist() == [0.0, -torch.inf] and not member.any()
    assert not torch.autograd.grad(mass.sum(), logits)[0].any()


def test_validate_provider_vocab_and_temperature_shape_before_fast_path():
    logits, labels = torch.ones(2, 3), torch.arange(2)
    for bad_id in (-4, 3, 1.5, True):
        with pytest.raises(ValueError, match="banned_token_ids"):
            compute_vllm_truncation_mask_and_log_mass(logits, labels, banned_token_ids=[bad_id])
    for invalid in (-1, 1.5, True):
        with pytest.raises(ValueError, match="valid_vocab_size"):
            compute_vllm_truncation_mask_and_log_mass(logits, labels, valid_vocab_size=invalid)
    with pytest.raises(ValueError, match="temperature"):
        compute_vllm_truncation_mask_and_log_mass(logits, labels, temperature=torch.ones(2, 1))


@pytest.mark.parametrize("top_k", [-1, 0, 3, 10])
def test_inactive_mass_has_exact_zero_gradient(top_k):
    """A full support has unit mass and contributes no gradient."""
    logits = torch.tensor([[2.0, -torch.inf, 4.0]], dtype=torch.bfloat16, requires_grad=True)
    temp = torch.tensor([0.7], requires_grad=True)
    mass, member = compute_vllm_truncation_mask_and_log_mass(
        logits, torch.tensor([1]), top_k=top_k, temperature=temp, valid_vocab_size=4
    )
    assert mass.dtype == torch.float32 and mass.item() == 0.0 and not member.item()
    torch.testing.assert_close(
        torch.autograd.grad(mass.sum(), (logits, temp)), (torch.zeros_like(logits), torch.zeros_like(temp))
    )


def test_per_row_temperatures_with_greedy_rows_and_frozen_logits():
    rows = torch.tensor([[0.0, 1.0]], dtype=torch.float64).expand(3, -1)
    labels = torch.ones(3, dtype=torch.long)
    temp = rows.new_tensor([0.0, 1e-6, 0.7], requires_grad=True)
    mass, member = compute_vllm_truncation_mask_and_log_mass(rows, labels, top_k=1, temperature=temp, chunk_size=1)
    expected = (rows / torch.where(temp < 1e-5, 1.0, temp)[:, None]).log_softmax(-1)[:, 1]
    assert member.all()
    torch.testing.assert_close(mass, expected)
    torch.testing.assert_close(torch.autograd.grad(mass.sum(), temp), torch.autograd.grad(expected.sum(), temp))


@pytest.mark.parametrize("chunk_size", [1, 3, 17, 1024])
@pytest.mark.parametrize("include_sampled", [False, True])
def test_chunked_masses_and_gradients_match_dense_softmax(chunk_size, include_sampled):
    """Compare checkpointed chunks with a dense normalizer for the same fixed support."""
    n, vocab = 35, 7
    rng = torch.Generator().manual_seed(211)
    logits = torch.randn(n, vocab, generator=rng, dtype=torch.float64, requires_grad=True)
    labels = torch.randint(vocab, (n,), generator=rng)
    seed_grad = torch.randn(n, generator=rng, dtype=torch.float64)
    kept = torch.zeros(n, vocab, dtype=torch.bool)
    temperature = torch.linspace(0.7, 1.3, n, dtype=logits.dtype, requires_grad=True)
    mass, member = compute_vllm_truncation_mask_and_log_mass(
        logits.view(5, 7, vocab),
        labels.view(5, 7),
        0.83,
        5,
        0.12,
        chunk_size,
        include_sampled=include_sampled,
        temperature=temperature.view(5, 7),
    )
    mass, member = mass.flatten(), member.flatten()
    for row, scores in enumerate((logits.detach() / temperature.detach()[:, None]).tolist()):
        kept[row, _reference_support(scores, 0.83, 5, 0.12)] = True
    torch.testing.assert_close(member, kept[torch.arange(n), labels])
    if include_sampled:
        kept[torch.arange(n), labels] = True

    dense_logits = logits.detach().requires_grad_()
    dense_temp = temperature.detach().requires_grad_()
    reference = ((dense_logits / dense_temp[:, None]).softmax(dim=-1) * kept).sum(dim=-1).log()
    torch.testing.assert_close(mass, reference, atol=1e-12, rtol=1e-12)
    grad = torch.autograd.grad(mass, (logits, temperature), seed_grad)
    expected_grad = torch.autograd.grad(reference, (dense_logits, dense_temp), seed_grad)
    torch.testing.assert_close(grad, expected_grad, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_dtype_promotion_and_saved_vocabulary_workspace(dtype):
    """Check gradient precision and that backward retains no full-workspace copy."""
    # Flattening the transposed row axes here would copy the full input. Neither that copy nor
    # chunk-local softmaxes or sort results should be held by autograd until backward.
    n, b, vocab, chunk = 7, 5, 13, 3
    rng = torch.Generator().manual_seed(105)
    logits = torch.randn(b, n, vocab, generator=rng).to(dtype).transpose(0, 1).requires_grad_()
    labels = torch.randint(vocab, (n, b), generator=rng)
    input_storage = {t.untyped_storage().data_ptr() for t in (logits, labels)}
    saved_vocab_elements = []

    def pack(t):
        if t.ndim and t.shape[-1] == vocab and t.untyped_storage().data_ptr() not in input_storage:
            saved_vocab_elements.append(t.numel())
        return t

    def evaluate(scores):
        return compute_vllm_truncation_mask_and_log_mass(scores, labels, 0.79, 6, 0.1, chunk)

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        mass, member = evaluate(logits)
    assert sum(saved_vocab_elements) <= chunk * vocab
    assert mass.dtype == torch.float32
    grad = torch.autograd.grad(mass.sum(), logits)[0]
    reference = logits.detach().float().requires_grad_()
    ref_mass, ref_member = evaluate(reference)
    torch.testing.assert_close(mass, ref_mass)
    torch.testing.assert_close(member, ref_member)
    torch.testing.assert_close(grad, torch.autograd.grad(ref_mass.sum(), reference)[0].to(dtype))


def test_small_integer_ids_in_large_vocabulary():
    """Widen labels before comparing them with the vocabulary size."""
    logits = torch.zeros(1, 512)
    logits[0, :2] = 1
    label = torch.tensor([1], dtype=torch.uint8)
    mass, member = compute_vllm_truncation_mask_and_log_mass(logits, label, top_k=2)
    assert member.item()
    torch.testing.assert_close(mass, logits.softmax(-1)[:, :2].sum(-1).log())


def _trunc_pg_rollout_cfg(*overrides):
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    import verl

    config_dir = Path(verl.__file__).parent / "trainer/config"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        return compose(
            config_name="ppo_trainer",
            overrides=[
                "actor_rollout_ref.model.use_fused_kernels=false",
                "actor_rollout_ref.rollout.name=vllm",
                "actor_rollout_ref.rollout.n=4",
                "actor_rollout_ref.rollout.temperature=0.7",
                "actor_rollout_ref.rollout.min_p=0.1",
                "actor_rollout_ref.rollout.top_k=2",
                "actor_rollout_ref.rollout.top_p=0.8",
                "actor_rollout_ref.rollout.topk_log_probs=0",
                "data.max_prompt_length=4",
                "data.max_response_length=3",
                *overrides,
            ],
        )


@pytest.mark.parametrize("bypass", [False, True])
def test_trunc_pg_canonical_hydra_config(bypass):
    """Compose a training config without a sampled-token head and validate the actor mirror."""
    from omegaconf import OmegaConf

    from verl.trainer.utils.config import validate_config
    from verl.utils.misc.config import omega_conf_to_dataclass
    from verl.workers.config.rollout import RolloutConfig, SamplingConfig

    defaults = RolloutCorrectionConfig()
    assert (defaults.support_mode, defaults.support_target, defaults.recompute_include_sampled) == (
        "full",
        "truncated",
        False,
    )
    assert RolloutConfig(name="vllm").min_p == SamplingConfig().min_p == 0.0

    cfg = _trunc_pg_rollout_cfg(
        "actor_rollout_ref.actor.strategy=fsdp2",
        "actor_rollout_ref.actor.fsdp_config.batch_invariant=true",
        "algorithm.rollout_correction.support_mode=recompute",
        f"algorithm.rollout_correction.bypass_mode={str(bypass).lower()}",
    )
    validate_config(cfg, use_reference_policy=False, use_critic=False)
    policy = cfg.actor_rollout_ref.actor.policy_loss
    assert OmegaConf.is_interpolation(policy, "rollout_correction")
    assert policy.loss_mode == ("bypass_mode" if bypass else "vanilla")
    actor = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
    assert actor.policy_loss.rollout_correction["support_mode"] == "recompute"
    assert actor.policy_loss.rollout_correction["support_target"] == "truncated"


def test_trunc_pg_rejects_incompatible_configs():
    """Reject rules and worker configurations the dense actor cannot reconstruct."""
    from copy import deepcopy

    import pytest
    from omegaconf import OmegaConf

    from verl.trainer.utils.config import _validate_truncation_config
    from verl.workers.config.rollout import RolloutConfig, SamplingConfig

    for value in (-0.1, 1.01, float("nan")):
        with pytest.raises(ValueError, match="min_p"):
            RolloutConfig(name="vllm", min_p=value)
        with pytest.raises(ValueError, match="min_p"):
            SamplingConfig(min_p=value)
    rc = "algorithm.rollout_correction."
    actor = "actor_rollout_ref.actor."
    rollout = "actor_rollout_ref.rollout."
    base = _trunc_pg_rollout_cfg(rc + "support_mode=recompute")
    cases = [
        ({rc + "support_mode": "stale"}, "support_mode"),
        ({rc + "support_target": "sampled"}, "support_target"),
        ({rc + "support_mode": "full", rc + "recompute_include_sampled": True}, "recompute_include_sampled"),
        ({rc + "score_centering": True}, "score_centering"),
        ({actor + "policy_loss.rollout_correction.support_mode": "full"}, "must match"),
        ({actor + "policy_loss.rollout_correction.rollout_is": "token"}, "must match"),
        ({actor + "strategy": "megatron"}, "strategy"),
        ({"actor_rollout_ref.model.use_fused_kernels": True}, "use_fused_kernels"),
        ({"actor_rollout_ref.model.use_remove_padding": False}, "use_remove_padding"),
        ({actor + "fsdp_config.ulysses_sequence_parallel_size": 2}, "ulysses_sequence_parallel_size"),
        ({actor + "ulysses_sequence_parallel_size": 2}, "ulysses_sequence_parallel_size"),
        ({rollout + "name": "sglang"}, "vllm"),
        ({rollout + "calculate_log_probs": False}, "calculate_log_probs"),
        ({rollout + "logprobs_mode": "raw_logprobs"}, "processed_logprobs"),
        ({rollout + "engine_kwargs.vllm.logprobs-mode": "raw_logprobs"}, "processed_logprobs"),
        (
            {
                rollout + "disaggregation.enabled": True,
                rollout + "disaggregation.decode_engine_kwargs.logprobs_mode": "raw_logprobs",
            },
            "processed_logprobs",
        ),
        ({rollout + "temperature": 0}, "stochastic"),
        ({rollout + "temperature": 0.005}, "temperature >= 0.01"),
        ({rollout + "val_kwargs.min_p": 0.25}, "val_kwargs.temperature"),
        ({rollout + "do_sample": False}, "stochastic"),
        ({"algorithm.adv_estimator": "remax"}, "greedy"),
        ({rollout + "repetition_penalty": 1.1}, "repetition_penalty"),
        ({rollout + "topk_log_probs": -1}, "topk_log_probs"),
        ({"trainer.use_v1": False}, "use_v1"),
        ({"trainer.v1.trainer_mode": "colocate_async"}, "trainer_mode"),
        ({rollout + "agent.default_agent_loop": "tool_agent"}, "single_turn_agent"),
        ({rollout + "multi_turn.enable": True}, "single_turn_agent"),
        ({rc + "bypass_mode": True, "algorithm.use_kl_in_reward": True}, "use_kl_in_reward"),
        ({rollout + "engine_kwargs.vllm.logits_processors": ["custom"]}, "logits_processors"),
        ({rollout + "top_k": -2}, "top_k"),
        ({rollout + "top_p": 0}, "top_p"),
        ({rollout + "val_kwargs.min_p": -0.1}, "min_p"),
    ]
    for changes, reason in cases:
        cfg = deepcopy(base)
        for key, value in changes.items():
            OmegaConf.update(cfg, key, value, merge=False, force_add=True)
        with pytest.raises(ValueError, match=reason):
            _validate_truncation_config(cfg)


def test_trunc_pg_checks_effective_vllm_sampling_rule():
    """Check canonicalized top-k sentinels, sampler overrides and the sampled score request."""
    from types import SimpleNamespace

    from verl.workers.config.rollout import validate_support_sampling_params

    expected = dict(temperature=0.7, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0, logprobs=0)
    actual = SimpleNamespace(**expected)
    actual.top_k = 0
    validate_support_sampling_params(actual, expected)
    for key, value in (
        ("temperature", 0.01),
        ("top_p", 0.9),
        ("min_p", 0.1),
        ("logprobs", None),
        ("repetition_penalty", 1.1),
        ("frequency_penalty", 0.1),
        ("presence_penalty", 0.1),
        ("min_tokens", 2),
        ("allowed_token_ids", [1]),
        ("bad_words", ["a"]),
        ("structured_outputs", object()),
        ("thinking_token_budget", 0),
        ("trace_decode_token_ids", [1]),
        ("trace_decode_token_ids", []),
    ):
        actual = SimpleNamespace(**{**expected, key: value})
        with pytest.raises(ValueError, match=key):
            validate_support_sampling_params(actual, expected)


def _trunc_pg_forward_batch(pad_to_length=False, *, row=None, temperature=None):
    from types import SimpleNamespace

    import torch
    from tensordict import TensorDict

    from verl.utils.tensor.torch_functional import entropy_from_logits
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    offsets = torch.tensor([0, 4, 7])

    def jagged(values):
        return torch.nested.nested_tensor_from_jagged(values, offsets)

    # The first prompt has two tokens, the second has one. Both responses have two.
    ids = torch.tensor([4, 3, 1, 2, 3, 4, 0])
    if row is not None:
        ids = ids % len(row)
    batch = TensorDict(
        {
            "input_ids": jagged(ids),
            "position_ids": jagged(torch.tensor([0, 1, 2, 3, 0, 1, 2])),
            "temperature": torch.tensor([0.5, 2.0]),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(batch, use_remove_padding=True)
    if temperature is not None:
        tu.assign_non_tensor(batch, temperature=temperature)
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    engine.pad_to_length = pad_to_length
    engine.pad_to_length_bucket = 8
    engine.engine_config = SimpleNamespace(
        batch_invariant=False, entropy_checkpointing=False, entropy_from_logits_with_chunking=False
    )
    engine.compute_entropy_from_logits = entropy_from_logits
    inputs, args = engine.prepare_model_inputs(batch)

    valid = torch.arange(inputs["input_ids"].size(1)).unsqueeze(0) < 7
    if row is None:
        logits = torch.full((*valid.shape, 5), 37.0)
        scores = torch.arange(4, -1, -1, dtype=torch.float32)
        logits[valid] = torch.stack([scores.roll(2 * i) for i in range(7)])
    else:
        logits = row.expand(*valid.shape, -1).clone()
    return engine, batch, SimpleNamespace(logits=logits.requires_grad_()), args, valid


@pytest.mark.parametrize("static_pad", [False, True])
def test_fsdp_forward_and_backward_match_dense_scores(monkeypatch, static_pad):
    """Compare ordinary and statically padded packed actor predictions with an independent backward pass."""
    from functools import partial
    from unittest.mock import patch

    from verl.utils.tensor import trunc_support
    from verl.workers.engine.fsdp import transformer_impl

    monkeypatch.setenv("VERL_DISABLE_FLASH_ATTN_CE", "1")
    # Exercise multiple workspace chunks inside a single forward and backward.
    name = "compute_vllm_truncation_mask_and_log_mass"
    monkeypatch.setattr(trunc_support, name, partial(getattr(trunc_support, name), chunk_size=3))
    engine, batch, output, args, valid = _trunc_pg_forward_batch(static_pad)
    if static_pad:
        output.logits = output.logits.detach().to(torch.bfloat16).requires_grad_()
    with torch.no_grad():
        legacy = engine.prepare_model_outputs(output, args, batch, None)
    assert set(legacy) == {"log_probs"}
    truncation = dict(top_p=0.75, top_k=2, min_p=0.05, include_sampled=True)
    tu.assign_non_tensor(batch, truncation=truncation, calculate_entropy=True)
    with torch.no_grad():
        old = engine.prepare_model_outputs(output, args, batch, None)
    tu.assign_non_tensor(batch, calculate_entropy=False)
    with patch.object(transformer_impl, "logprobs_from_logits", wraps=transformer_impl.logprobs_from_logits) as ce:
        current = engine.prepare_model_outputs(output, args, batch, None)
    ce.assert_not_called()  # The in-place cross-entropy path must not overwrite logits needed by checkpointing.
    for key in ("log_support_mass", "in_support", "log_probs", "truncated_log_probs"):
        assert current[key].layout == torch.jagged
        assert current[key].shape == current["log_probs"].shape
        torch.testing.assert_close(current[key].offsets(), torch.tensor([0, 4, 7]))
        torch.testing.assert_close(current[key].values(), old[key].values())
    assert current["in_support"].dtype == torch.bool
    assert current["log_support_mass"].requires_grad and not old["log_support_mass"].requires_grad
    if output.logits.dtype == torch.float32:
        torch.testing.assert_close(current["log_probs"].values(), legacy["log_probs"].values())

    ref = output.logits.detach().clone().requires_grad_()
    scaled = ref[valid].float() / torch.tensor([0.5] * 4 + [2.0] * 3).unsqueeze(1)
    labels = torch.tensor([3, 1, 2, 3, 4, 0, 4])
    original = torch.zeros_like(scaled, dtype=torch.bool)
    # Nucleus after top-2 keeps one token at T=0.5 and two at T=2.
    original.scatter_(1, scaled.argmax(-1, keepdim=True), True)
    original[4:].scatter_(1, scaled[4:].topk(2).indices, True)
    effective = original.clone().scatter_(1, labels[:, None], True)
    target_lp = scaled.log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
    target_mass = scaled.masked_fill(~effective, -torch.inf).logsumexp(-1) - scaled.logsumexp(-1)
    full = current["log_probs"].values()
    mass = current["log_support_mass"].values()
    torch.testing.assert_close(full, target_lp)
    torch.testing.assert_close(mass, target_mass)
    torch.testing.assert_close(current["in_support"].values(), original.gather(1, labels[:, None]).squeeze(1))
    weights = torch.arange(1, 8, dtype=scaled.dtype)
    conditional = current["truncated_log_probs"].values()
    torch.testing.assert_close(conditional, target_lp - target_mass)
    (conditional * weights).sum().backward()
    ((target_lp - target_mass) * weights).sum().backward()
    torch.testing.assert_close(output.logits.grad, ref.grad)


def test_trunc_pg_fsdp_requires_dense_unsharded_prediction_rows():
    """Exercise the engine guard even when Hydra validation was bypassed."""
    from types import SimpleNamespace

    engine, batch, output, args, _ = _trunc_pg_forward_batch()
    tu.assign_non_tensor(batch, truncation={"top_p": 0.8}, use_fused_kernels=True)
    with pytest.raises(ValueError, match="dense vocabulary logits"):
        engine.prepare_model_outputs(output, args, batch, None)

    tu.assign_non_tensor(batch, use_fused_kernels=False)
    with pytest.raises(ValueError, match="dense vocabulary logits"):
        engine.prepare_model_outputs(SimpleNamespace(logits=None), args, batch, None)
    engine.use_ulysses_sp = True
    with pytest.raises(NotImplementedError, match="ulysses_sequence_parallel_size"):
        engine.prepare_model_outputs(output, args, batch, None)


@pytest.mark.parametrize("static_pad", [True, False])
@pytest.mark.parametrize("batch_invariant", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_fsdp_non_unit_temperature_matches_singleton_rollout(static_pad, batch_invariant, dtype):
    row = torch.tensor([8.0, 8.0625], dtype=dtype)
    engine, batch, output, args, _ = _trunc_pg_forward_batch(static_pad, row=row, temperature=0.7)
    engine.engine_config.batch_invariant = batch_invariant
    tu.assign_non_tensor(batch, truncation={"top_p": 0.52})
    result = engine.prepare_model_outputs(output, args, batch, None)
    labels = args["input_ids_rmpad_rolled"][: batch["input_ids"].values().numel()]
    member = result["in_support"].values()
    assert torch.equal(member, labels == 1)
    full = result["log_probs"].values()
    scores = row if dtype == torch.float64 else row.float()
    # prepare_model_inputs stores per-row temperatures in fp32.
    torch.testing.assert_close(full, (scores / torch.tensor(0.7)).log_softmax(-1)[labels])
    conditional = result["truncated_log_probs"].values()
    torch.testing.assert_close(conditional[member].exp(), torch.ones_like(full[member]), atol=1e-6, rtol=0)


@pytest.mark.parametrize("static_pad", [True, False])
@pytest.mark.parametrize("batch_invariant", [True, False])
def test_bf16_reference_uses_actor_precision_for_full_policy_kl(static_pad, batch_invariant):
    from verl.trainer.ppo.core_algos import kl_penalty

    row = torch.tensor([24.25, 24.375], dtype=torch.bfloat16)
    engine, batch, output, args, _ = _trunc_pg_forward_batch(static_pad, row=row, temperature=0.7)
    engine.engine_config.batch_invariant = batch_invariant
    tu.assign_non_tensor(batch, truncation={"top_k": 1})
    actor = engine.prepare_model_outputs(output, args, batch, None)["log_probs"].values()
    batch.pop("truncation")
    tu.assign_non_tensor(batch, sampler_precision=True)
    engine.engine_config.batch_invariant = False
    ref = engine.prepare_model_outputs(output, args, batch, None)
    assert set(ref) == {"log_probs"}
    ref_lp = ref["log_probs"].values()
    labels = args["input_ids_rmpad_rolled"][: actor.numel()]
    torch.testing.assert_close(ref_lp, (row.float() / 0.7).log_softmax(-1)[labels])
    assert torch.equal(actor, ref_lp)
    assert not kl_penalty(actor, ref_lp, "low_var_kl").any()


@pytest.mark.parametrize("row", [[-torch.inf, -torch.inf], [0.0, -torch.inf]])
def test_fsdp_empty_or_partially_masked_rows_have_finite_backward(row):
    engine, batch, output, args, _ = _trunc_pg_forward_batch(row=torch.tensor(row), temperature=0.7)
    tu.assign_non_tensor(
        batch, truncation={"include_sampled": True}, calculate_entropy=True, calculate_sum_pi_squared=True
    )
    result = engine.prepare_model_outputs(output, args, batch, None)
    member = result["in_support"].values()
    assert torch.equal(member, result["truncated_log_probs"].values().isfinite())
    entropy, sum_squared = result["entropy"].values(), result["sum_pi_squared"].values()
    assert not entropy.any()
    assert (sum_squared == float(row[0] == 0)).all()
    objective = entropy + sum_squared
    for key in ("log_probs", "log_support_mass", "truncated_log_probs"):
        objective = objective + result[key].values().masked_fill(~member, 0)
    assert objective.isfinite().all()
    assert not torch.autograd.grad(objective.sum(), output.logits)[0].any()


@pytest.mark.parametrize("static_pad", [True, False])
@pytest.mark.parametrize("vocab_size,image_token_id", [(2, 2), (2, None), (3, 2)])
def test_fsdp_provider_mask_preserves_full_policy_outputs(static_pad, vocab_size, image_token_id):
    from types import SimpleNamespace

    row = torch.tensor([0.5, 0.0, 1.5])
    engine, batch, output, args, _ = _trunc_pg_forward_batch(static_pad, row=row, temperature=1.0)
    engine.model_config = SimpleNamespace(
        tokenizer=range(vocab_size), processor=SimpleNamespace(image_token_id=image_token_id)
    )
    tu.assign_non_tensor(batch, truncation={"top_p": 0.8}, calculate_entropy=True, calculate_sum_pi_squared=True)
    result = engine.prepare_model_outputs(output, args, batch, None)
    labels = args["input_ids_rmpad_rolled"][: batch["input_ids"].values().numel()]
    member = result["in_support"].values()
    assert torch.equal(member, labels < 2)
    full = result["log_probs"].values()
    torch.testing.assert_close(full, row.log_softmax(-1)[labels])
    conditional = result["truncated_log_probs"].values()[member]
    rollout = row[:2].log_softmax(-1)[labels[member]]
    torch.testing.assert_close((conditional - rollout).exp(), torch.ones_like(rollout))
    probs = row.softmax(-1)
    torch.testing.assert_close(result["entropy"].values(), -(probs * probs.log()).sum().expand_as(full))
    torch.testing.assert_close(result["sum_pi_squared"].values(), probs.square().sum().expand_as(full))
    torch.testing.assert_close(output.logits, row.expand_as(output.logits))


def _actor_step(rc, batch, full, mass, membership, advantages, *, bypass=False, entropy=None, conditional=None):
    """One prompt token per row; the last model prediction is outside the response."""
    from tensordict import TensorDict

    from verl.workers.config.actor import ActorConfig, PolicyLossConfig
    from verl.workers.utils.losses import ppo_loss

    rows, length = full.shape
    data = TensorDict(dict(batch.batch.items()), batch_size=[rows])
    data.update(
        dict(
            prompts=torch.zeros(rows, 1, dtype=torch.long),
            responses=torch.zeros(rows, length, dtype=torch.long),
            attention_mask=torch.ones(rows, length + 1, dtype=torch.long),
            advantages=advantages,
        )
    )
    tu.assign_non_tensor(data, dp_size=1, global_batch_size=rows, batch_num_tokens=rows * length)

    def predictions(value):
        return torch.nn.functional.pad(value, (0, 1)).flatten()

    output = {
        name: predictions(value)
        for name, value in (("log_probs", full), ("log_support_mass", mass), ("in_support", membership))
    }
    if conditional is None:
        conditional = (full - mass).masked_fill(~membership, -torch.inf)
    output["truncated_log_probs"] = predictions(conditional)
    if entropy is not None:
        output["entropy"] = predictions(entropy)
    config = ActorConfig(
        strategy="fsdp",
        rollout_n=4,
        loss_agg_mode="token-sum",
        clip_ratio_high=1000.0,
        clip_ratio_low=1.0,
        entropy_coeff=0.2 if entropy is not None else 0.0,
        use_kl_loss="ref_log_prob" in data,
        kl_loss_type="kl",
        kl_loss_coef=1.0,
        policy_loss=PolicyLossConfig(loss_mode="bypass_mode" if bypass else "vanilla", rollout_correction=rc),
    )
    return ppo_loss(config, output, data)


@pytest.mark.parametrize("mode,acceptance", [("full", 0.0), ("recompute", 1.0)])
@pytest.mark.parametrize("bypass", [False, True])
def test_processed_nucleus_geo_rs_8020(mode, acceptance, bypass):
    """Use identical logits to isolate the full-vocabulary denominator mismatch in #8020."""
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

    p = torch.tensor([0.55, 0.27, 0.13, 0.05], dtype=torch.double)
    labels = torch.tensor([[0, 1], [1, 1]])
    logits = p.log().expand(*labels.shape, -1)
    full = p.log()[labels]
    processed = full - p[:2].sum().log()
    mask = torch.ones_like(labels)
    config = RolloutCorrectionConfig(
        support_mode=mode, bypass_mode=bypass, rollout_rs="seq_mean_k1", rollout_rs_threshold="0.999_1.001"
    )
    mass, membership = compute_vllm_truncation_mask_and_log_mass(logits, labels, top_p=0.8)
    batch = DataProto.from_dict(
        tensors=dict(old_log_probs=processed if bypass else full, rollout_log_probs=processed, response_mask=mask)
    )
    if bypass:
        _, metrics = _actor_step(config, batch, full, mass, membership, torch.ones_like(full), bypass=True)
        rejected = metrics["rollout_corr/rollout_rs_seq_masked_fraction"].aggregate()
    else:
        if mode == "recompute":
            batch.batch.update(
                dict(old_log_support_mass=mass, old_in_support=membership, old_truncated_log_probs=processed)
            )
        batch, metrics = compute_rollout_correction_and_add_to_batch(batch, config)
        assert batch.batch["response_mask"].float().mean().item() == acceptance
        rejected = metrics["rollout_corr/rollout_rs_seq_masked_fraction"]
    assert 1 - rejected == pytest.approx(acceptance)


@pytest.mark.parametrize("bypass", [False, True])
@pytest.mark.parametrize(
    "row,label,filters,accepted",
    [
        ([32768.0, 32770.0], 1, dict(top_k=1), True),
        ([0.0, 2.0], 0, dict(top_k=1), True),  # eligible miss, explicitly included
        ([0.0, 2.0], 1, dict(banned_token_ids=[1]), False),
        ([0.0, 2.0], 1, dict(banned_token_ids=[-1]), False),
        ([0.0, 2.0], 1, dict(valid_vocab_size=1), False),
        ([0.0, -torch.inf], 1, {}, False),
        ([-torch.inf, -torch.inf], 1, dict(valid_vocab_size=0), False),
    ],
)
def test_effective_support_reaches_correction_and_actor(bypass, row, label, filters, accepted):
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch
    from verl.utils.tensor.trunc_support import compute_full_policy_scores

    logits = torch.tensor([row], requires_grad=True)
    labels = torch.tensor([label])
    mass, member, conditional = compute_vllm_truncation_mask_and_log_mass(
        logits, labels, return_log_probs=True, include_sampled=True, **filters
    )
    full = compute_full_policy_scores(logits, labels)["log_probs"][:, None]
    # Only the included soft miss has two eligible actions. A sampled
    # hard exclusion must be vetoed even if its rollout score is finite.
    soft_miss = accepted and label == 0
    assert member.item() == (accepted and not soft_miss)
    assert conditional.isfinite().item() == accepted
    rollout = full.detach() if soft_miss else torch.zeros_like(full)
    if accepted:
        torch.testing.assert_close(conditional[:, None], rollout, atol=0, rtol=0)
    cfg = RolloutCorrectionConfig(
        support_mode="recompute",
        recompute_include_sampled=True,
        bypass_mode=bypass,
        rollout_is="token",
        rollout_rs="seq_mean_k1",
        rollout_rs_threshold="0.999_1.001",
    )
    batch = DataProto.from_dict(
        tensors=dict(
            old_log_probs=rollout if bypass else full.detach(),
            rollout_log_probs=rollout,
            response_mask=torch.ones_like(full),
        )
    )
    if not bypass:
        batch.batch.update(
            dict(
                old_truncated_log_probs=conditional.detach()[:, None],
                old_log_support_mass=mass.detach()[:, None],
                old_in_support=member[:, None],
            )
        )
        batch, metrics = compute_rollout_correction_and_add_to_batch(batch, cfg)
        assert batch.batch["response_mask"].item() == accepted
        assert batch.batch["rollout_is_weights"].item() == float(accepted)
        assert metrics["trunc_pg/rs_acceptance"] == float(accepted)
    loss, stats = _actor_step(
        cfg,
        batch,
        full,
        mass[:, None],
        member[:, None],
        torch.ones_like(full),
        bypass=bypass,
        conditional=conditional[:, None],
    )
    if bypass:
        assert stats["trunc_pg/_rs_acceptance"].aggregate() == float(accepted)
    assert loss.isfinite()
    assert all(math.isfinite(value.aggregate()) for value in stats.values())
    grad = torch.autograd.grad(loss, logits)[0]
    assert grad.isfinite().all() and grad.any().item() == soft_miss


@pytest.mark.parametrize("loss_type", ["decoupled", "reinforce", "ppo_clip"])
def test_policy_gradient_against_enumerated_truncated_objective(loss_type):
    """Enumerate the sample distribution after one action leaves the current support."""
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

    old = torch.tensor([0.60, 0.32, 0.08], dtype=torch.double)
    logits = torch.tensor([0.50, 0.20, 0.30], dtype=torch.double).log().requires_grad_()
    labels = torch.tensor([[0], [1]])
    reward = torch.tensor([[0.3], [1.1]], dtype=torch.double)
    behavior = old[:2] / old[:2].sum()

    def score(z):
        rows = z.expand(2, 1, -1)
        return compute_vllm_truncation_mask_and_log_mass(rows, labels, top_k=2, return_log_probs=True)

    old_mass, old_in, old_scores = score(old.log())
    bypass = loss_type != "decoupled"
    cfg = RolloutCorrectionConfig(
        support_mode="recompute",
        bypass_mode=bypass,
        loss_type=loss_type if bypass else "ppo_clip",
        rollout_is="token",
        rollout_is_threshold=100.0,
    )
    batch = DataProto.from_dict(
        tensors=dict(
            old_log_probs=behavior.log()[:, None] if bypass else old.log()[labels],
            rollout_log_probs=behavior.log()[:, None],
            response_mask=torch.ones_like(labels),
        )
    )
    if not bypass:
        batch.batch.update(
            dict(old_log_support_mass=old_mass, old_in_support=old_in, old_truncated_log_probs=old_scores)
        )
        batch, _ = compute_rollout_correction_and_add_to_batch(batch, cfg)
    mass, membership, conditional = score(logits)
    loss, metrics = _actor_step(
        cfg,
        batch,
        logits.log_softmax(-1)[labels],
        mass,
        membership,
        behavior[:, None] * reward,
        bypass=bypass,
        conditional=conditional,
    )
    # Token 1 left the target support and token 2 was absent from the sampler.
    support = torch.tensor([True, False, True])
    target = logits.masked_fill(~support, -torch.inf).softmax(-1)
    oracle = -(target[labels] * reward).sum()
    torch.testing.assert_close(
        torch.autograd.grad(loss, logits)[0], torch.autograd.grad(oracle, logits)[0], atol=1e-7, rtol=1e-7
    )
    assert metrics["trunc_pg/_out_of_support_token_frac"].aggregate() == 1
    assert metrics["trunc_pg/_tokens"].aggregate() == 2


def test_all_rejected_icepop_and_empty_policy_loss_are_finite():
    """An empty accepted set has zero effective sample size, loss and gradient."""
    from verl.trainer.ppo.core_algos import agg_loss
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_rejection_mask

    scores = torch.zeros(2, 3, requires_grad=True)
    weights, mask, metrics = compute_rollout_correction_and_rejection_mask(
        scores.detach(),
        scores.detach(),
        torch.ones_like(scores),
        rollout_is="sequence",
        rollout_is_threshold="2_3",
        rollout_rs="seq_mean_k1",
        rollout_rs_threshold="2_3",
    )
    assert not weights.batch["rollout_is_weights"].any() and not mask.any()
    assert metrics["rollout_corr/rollout_is_eff_sample_size"] == 0
    for aggregation in ("token-mean", "seq-mean-token-sum", "seq-mean-token-mean"):
        loss = agg_loss(scores, mask, aggregation)
        assert loss.item() == 0
        assert not torch.autograd.grad(loss, scores)[0].any()


@pytest.mark.parametrize("neither_sampled_nor_accepted", [False, True])
def test_bypass_zero_weight_and_regularizers_on_rejected_rows(neither_sampled_nor_accepted):
    """Mask policy and entropy gradients when every observed action is rejected."""

    cfg = RolloutCorrectionConfig(
        support_mode="recompute",
        rollout_is="token",
        loss_type="reinforce",
        bypass_mode=True,
        rollout_rs="seq_mean_k1",
        rollout_rs_threshold="0.999_1.001",
    )
    scores = torch.full((2, 2), -1.0, requires_grad=True)
    response = torch.full_like(scores, not neither_sampled_nor_accepted, dtype=torch.bool)
    batch = DataProto.from_dict(tensors=dict(old_log_probs=scores.detach(), response_mask=response))
    # Row 0 has no overlap and row 1 fails Geo-RS on otherwise valid actions.
    membership = torch.tensor([[False, False], [True, True]])
    loss, stats = _actor_step(
        cfg, batch, scores, scores * 0.25, membership, torch.ones_like(scores), bypass=True, entropy=-scores
    )
    assert loss.item() == 0 and not torch.autograd.grad(loss, scores)[0].any()
    assert stats["trunc_pg/_rs_acceptance"].aggregate() == 0
    assert all(math.isfinite(s.aggregate()) for s in stats.values())


@pytest.mark.parametrize("rollout_rs", ["seq_mean_k1", "token_k1, seq_mean_k1"])
def test_decoupled_sequence_rs_vetoes_current_support_miss(rollout_rs):
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

    sampled = torch.tensor([[True, True, False], [True, False, False]])
    old = torch.tensor([[0.0, 0.1, 0.0], [0.0, 0.0, 0.0]])
    cfg = RolloutCorrectionConfig(
        support_mode="recompute",
        rollout_is=None,
        rollout_rs=rollout_rs,
        rollout_rs_threshold="0.99_1.01,0.5_2" if "," in rollout_rs else "0.5_2",
    )
    batch = DataProto.from_dict(
        tensors=dict(
            old_log_probs=old,
            rollout_log_probs=torch.zeros_like(old),
            response_mask=sampled,
            old_in_support=sampled,
            old_truncated_log_probs=old,
            old_log_support_mass=torch.zeros_like(old),
        )
    )
    batch, _ = compute_rollout_correction_and_add_to_batch(batch, cfg)
    # In the chained case token RS already removed the second action, but it was sampled.
    assert batch.batch["response_mask"][0].tolist() == [True, "," not in rollout_rs, False]
    current = old.clone().requires_grad_()
    membership = torch.tensor([[True, False, False], [True, False, False]])
    loss, _ = _actor_step(cfg, batch, current, torch.zeros_like(old), membership, torch.ones_like(old))
    grad = torch.autograd.grad(loss, current)[0]
    torch.testing.assert_close(-grad, torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))


def test_bypass_acceptance_counts_support_only_veto_and_skips_padding():
    from verl.trainer.ppo.metric_utils import reduce_truncation_metrics

    cfg = RolloutCorrectionConfig(support_mode="recompute", bypass_mode=True, rollout_is=None, rollout_rs=None)
    sampled = torch.tensor([[True], [True], [False]])
    scores = torch.zeros(3, 1)
    batch = DataProto.from_dict(tensors=dict(old_log_probs=scores, response_mask=sampled))
    _, metrics = _actor_step(
        cfg, batch, scores, scores, torch.tensor([[False], [True], [False]]), torch.ones_like(scores), bypass=True
    )
    totals = {key: value.aggregate() for key, value in metrics.items() if key.startswith("trunc_pg/")}
    assert totals["trunc_pg/_rs_acceptance"] == 1 and totals["trunc_pg/_sequences"] == 2
    assert reduce_truncation_metrics(totals)["trunc_pg/rs_acceptance"] == 0.5


@pytest.mark.parametrize("count,accepted,expected", [(0.25, 0.125, 0.5), (0, 0, 0.0)])
def test_truncation_metrics_preserve_dp_mean_counts(count, accepted, expected):
    from verl.trainer.ppo.metric_utils import reduce_truncation_metrics

    totals = {
        "trunc_pg/_tokens": [count],
        "trunc_pg/_sequences": [count],
        "trunc_pg/_out_of_support_token_frac": [accepted],
        "trunc_pg/_rs_acceptance": [accepted],
    }
    assert reduce_truncation_metrics(totals) == {
        "trunc_pg/out_of_support_token_frac": expected,
        "trunc_pg/rs_acceptance": expected,
    }
    assert not totals


def test_support_metrics_weight_unequal_batches_and_exclude_empty_sequences():
    """Verify token and trajectory denominators across three unequal microbatches."""
    from verl.trainer.ppo.metric_utils import reduce_truncation_metrics

    cfg = RolloutCorrectionConfig(
        support_mode="recompute", bypass_mode=True, rollout_rs="seq_mean_k1", rollout_rs_threshold="0.999_1.001"
    )
    totals = {}
    for rows, length, inside in ((1, 1, False), (2, 3, True), (1, 0, False)):
        scores = torch.full((rows, 3), -1.0)
        mask = torch.arange(3).expand_as(scores) < length
        batch = DataProto.from_dict(tensors=dict(old_log_probs=scores, response_mask=mask))
        _, local = _actor_step(
            cfg,
            batch,
            scores,
            torch.zeros_like(scores),
            torch.full_like(mask, inside),
            torch.ones_like(scores),
            bypass=True,
        )
        for key, value in local.items():
            if key.startswith("trunc_pg/"):
                totals.setdefault(key, []).append(value.aggregate())
    metrics = reduce_truncation_metrics(totals)
    assert not totals
    assert metrics["trunc_pg/out_of_support_token_frac"] == pytest.approx(1 / 7)
    assert metrics["trunc_pg/out_of_support_seq_frac"] == pytest.approx(1 / 3)
    assert metrics["trunc_pg/rs_acceptance"] == pytest.approx(2 / 3)


def test_synthetic_padding_clears_frozen_and_packed_scores():
    from verl.trainer.ppo.padding_utils import construct_minimal_padding_template

    packed = ("truncated_log_probs", "log_support_mass", "in_support")
    frozen = ("old_truncated_log_probs", "old_log_support_mass", "old_in_support", "rollout_response_mask")
    source = {
        name: torch.ones(5, dtype=torch.bool if "in_support" in name or "mask" in name else torch.float32)
        for name in (*packed, *frozen)
    }
    row, tag = construct_minimal_padding_template(source, {}, eos_token_id=0)
    for name in (*packed, *frozen):
        assert row[name].shape == (row["input_ids"].shape if name in packed else row["responses"].shape)
        assert row[name].dtype == source[name].dtype
        assert not row[name].any() and source[name].all()
    assert tag["is_padding"] and not row["response_mask"].any()


@pytest.mark.parametrize("ref_in_actor", [True, False])
@pytest.mark.parametrize(
    "bypass,reject_all,reward_kl",
    [(False, False, False), (False, True, False), (True, False, False), (False, False, True)],
)
def test_trainer_transports_frozen_scores_and_original_mask(monkeypatch, bypass, reject_all, reward_kl, ref_in_actor):
    """Run the old, reference, advantage and update paths against an in-memory TransferQueue."""
    from unittest.mock import MagicMock

    from omegaconf import OmegaConf
    from tensordict import TensorDict

    from verl.trainer.ppo.v1 import trainer_base
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

    trainer = PPOTrainerSync.__new__(PPOTrainerSync)
    trainer.config = OmegaConf.create(
        {
            "trainer": {"v1": {}},
            "algorithm": {
                "rollout_correction": {
                    "support_mode": "recompute",
                    "support_target": "truncated",
                    "bypass_mode": bypass,
                    "rollout_rs": "seq_mean_k1",
                    "rollout_rs_threshold": "0.999_1.001",
                },
                "use_kl_in_reward": reward_kl,
                "kl_penalty": "low_var_kl",
                "adv_estimator": "grpo",
                "gamma": 1,
                "lam": 1,
            },
            "actor_rollout_ref": {
                "rollout": {
                    "n": 2,
                    "log_prob_use_dynamic_bsz": True,
                    "temperature": 1.0,
                    "top_p": 0.8,
                    "top_k": -1,
                    "calculate_log_probs": True,
                },
                "ref": {"log_prob_use_dynamic_bsz": True},
                "actor": {
                    "use_dynamic_bsz": True,
                    "calculate_entropy": False,
                    "entropy_coeff": 0.0,
                    "loss_agg_mode": "token-mean",
                    "loss_scale_factor": None,
                    "ppo_mini_batch_size": 1,
                    "ppo_epochs": 2,
                    "data_loader_seed": 1,
                    "shuffle": True,
                    "policy_loss": {},
                },
            },
        }
    )
    trainer.global_steps, trainer.local_trigger_step = 1, 0
    trainer.ref_in_actor = ref_in_actor
    trainer.kl_ctrl_in_reward = MagicMock(value=0.1)
    missed_log_prob = -torch.inf if reward_kl else -2.1
    missed_ref = -torch.inf if reward_kl and ref_in_actor else -3.0
    trainer.use_critic = False
    trainer.actor_rollout_wg = MagicMock()
    from types import SimpleNamespace

    trainer.actor_rollout_wg._dispatch_info = {"actor": [SimpleNamespace(dp_rank=0)]}
    trainer.ref_policy_wg = MagicMock()
    trainer.ref_policy_wg._dispatch_info = {"ref": [SimpleNamespace(dp_rank=0)]}

    class Batch:
        """Minimal TransferQueue batch metadata for the trainer calls."""

        partition_id = "train"
        fields = []
        tags = [{"min_global_steps": 0, "max_global_steps": 0, "seq_len": n} for n in (4, 2)]
        keys = [trainer_base.tq_schema.trajectory_key("prompt", i, 0) for i in range(2)]
        extra_info = {}

        def __len__(self):
            return len(self.keys)

    meta = Batch()

    def jagged(*rows):
        return torch.nested.as_nested_tensor([torch.as_tensor(row) for row in rows], layout=torch.jagged)

    fields = TensorDict(
        {
            "responses": jagged([1, 2], [1]),
            "response_mask": jagged([1, 1], [1]),
            "uid": torch.tensor([1, 1]),
            "rm_scores": jagged([0.0, 1.0], [0.0]),
            "rollout_log_probs": jagged([-0.8, -2.0], [-1.5 if reject_all else -0.5]),
        },
        batch_size=2,
    )

    def put(*, keys, partition_id, fields):
        storage.update(fields)
        return meta

    storage = fields
    monkeypatch.setattr(trainer_base.tq, "kv_batch_put", put)
    monkeypatch.setattr(
        trainer_base.tq,
        "kv_batch_get",
        lambda *, keys, partition_id, select_fields: storage.select(*select_fields, strict=False),
    )

    def infer(batch):
        if batch.extra_info.get("sampler_precision"):
            assert "truncation" not in batch.extra_info
            assert batch.extra_info.get("no_lora_adapter", False) == ref_in_actor
            storage["log_probs"] = jagged([-3.0, -3.0, missed_ref, 0.0], [-3.0, 0.0])
        else:
            assert batch.extra_info["truncation"]["top_p"] == 0.8
            storage.update(
                {
                    "log_probs": jagged([0.0, -1.0, missed_log_prob, 0.0], [-0.7, 0.0]),
                    "entropy": jagged([0.0, 0.7, 0.8, 0.0], [0.4, 0.0]),
                    "log_support_mass": jagged([0.0, -0.2, -0.1, 0.0], [-0.2, 0.0]),
                    "truncated_log_probs": jagged([0.0, -0.8, -torch.inf, 0.0], [-0.5, 0.0]),
                    "in_support": jagged([True, True, False, True], [True, True]),
                }
            )
        return batch

    trainer.actor_rollout_wg.compute_log_prob.side_effect = infer
    trainer.ref_policy_wg.compute_ref_log_prob.side_effect = infer
    metrics = {}
    trainer._compute_old_log_prob(meta, metrics)
    trainer._compute_ref_log_prob(meta, metrics)
    assert trainer.actor_rollout_wg.compute_log_prob.call_count == int(not bypass) + int(ref_in_actor)
    assert trainer.ref_policy_wg.compute_ref_log_prob.call_count == int(not ref_in_actor)
    torch.testing.assert_close(storage["ref_log_prob"].values(), torch.tensor([-3.0, missed_ref, -3.0]))
    trainer._compute_advantage(meta, metrics)
    if reward_kl:
        assert math.isfinite(metrics["actor/reward_kl_penalty"])
        rewards = storage["token_level_rewards"].values()
        assert rewards.isfinite().all()
        # Full-policy KL on a retained action, zero penalty on the invalid label.
        assert rewards[-1].item() == pytest.approx(-0.1 * (math.exp(-2.3) + 2.3 - 1))
        assert rewards[1].item() == 1.0
    if bypass:
        assert "old_in_support" not in storage
        torch.testing.assert_close(storage["old_log_probs"].values(), storage["rollout_log_probs"].values())
    else:
        torch.testing.assert_close(storage["old_log_probs"].values(), torch.tensor([-1.0, missed_log_prob, -0.7]))
        torch.testing.assert_close(storage["old_truncated_log_probs"].values(), torch.tensor([-0.8, -torch.inf, -0.5]))
        assert storage["old_in_support"].values().tolist() == [True, False, True]
        assert storage["rollout_response_mask"].values().tolist() == [True, True, True]
        assert storage["response_mask"].values().tolist() == [False, False, not reject_all]
        assert metrics["trunc_pg/rs_acceptance"] == pytest.approx(0.0 if reject_all else 0.5)
        if reject_all:
            assert not storage["advantages"].values().any()
            assert not storage["returns"].values().any()

    def update(batch):
        assert batch.extra_info["truncation"] == dict(top_p=0.8, top_k=-1, min_p=0.0, include_sampled=False)
        return {"metrics": {"mfu": 0.0}}

    trainer.actor_rollout_wg.update_actor.side_effect = update
    trainer._update_actor(meta, metrics)
    assert "truncation" not in meta.extra_info


@pytest.mark.asyncio
async def test_agent_loop_training_and_validation_sampling_rules(monkeypatch):
    """Carry the training rule and require one processed log-prob per observed action."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from verl.experimental.agent_loop import agent_loop
    from verl.trainer.ppo.v1.agent_loop_tq import apply_greedy_sampling_params
    from verl.workers.config.rollout import validate_support_sampling_params

    cfg = _trunc_pg_rollout_cfg(
        "algorithm.rollout_correction.support_mode=recompute",
        "actor_rollout_ref.rollout.val_kwargs.min_p=0.25",
        "actor_rollout_ref.rollout.val_kwargs.temperature=0.5",
    )
    worker = object.__new__(agent_loop.AgentLoopWorker)
    worker.config = cfg
    worker.rollout_config = cfg.actor_rollout_ref.rollout
    worker.tools = []
    worker.llm_client = worker.tokenizer = worker.processor = worker.hf_model_type = worker.dataset_cls = None
    output = SimpleNamespace(response_ids=[1], response_logprobs=[-0.1])
    run = AsyncMock(return_value=output)
    monkeypatch.setattr(agent_loop, "rollout_trace_attr", lambda **kwargs: nullcontext())
    monkeypatch.setattr(agent_loop.hydra.utils, "instantiate", lambda **kwargs: SimpleNamespace(run=run))
    worker._agent_loop_postprocess = AsyncMock(return_value=output)
    trajectory = {"step": 1, "sample_index": 0, "rollout_n": 0, "validate": False}
    train = agent_loop.get_rollout_sampling_params(worker.rollout_config, False)
    await worker._run_agent_loop(train, trajectory, agent_name="single_turn_agent")
    request = run.call_args.args[0]
    assert request["min_p"] == 0.1 and request["logprobs"]
    expected = request["_verl_support_rule"]
    validate_support_sampling_params(SimpleNamespace(**expected, logprobs=0), expected)
    assert "topk_log_probs" not in request

    val = agent_loop.get_rollout_sampling_params(worker.rollout_config, True)
    await worker._run_agent_loop(val, {**trajectory, "validate": True}, agent_name="single_turn_agent")
    assert val["min_p"] == 0.25 and "_verl_support_rule" not in run.call_args.args[0]
    apply_greedy_sampling_params(val)
    assert "min_p" not in val and val["temperature"] == 0

    output.response_logprobs = None
    with pytest.raises(ValueError, match="every sampled token"):
        await worker._run_agent_loop(train, trajectory, agent_name="single_turn_agent")

    output.response_logprobs = [-0.1]
    monkeypatch.setitem(agent_loop._agent_loop_registry, "single_turn_agent", {"_target_": "types.SimpleNamespace"})
    run.reset_mock()
    with pytest.raises(ValueError, match="built-in single_turn_agent"):
        await worker._run_agent_loop(train, trajectory, agent_name="single_turn_agent")
    run.assert_not_called()
    cfg.algorithm.rollout_correction.support_mode = "full"
    await worker._run_agent_loop(train, trajectory, agent_name="single_turn_agent")
    assert "_verl_support_rule" not in run.call_args.args[0]


def test_greedy_vllm_validation_cannot_discard_min_p():
    from verl.experimental.agent_loop.agent_loop import get_rollout_sampling_params
    from verl.trainer.utils.config import _validate_truncation_config
    from verl.workers.config.rollout import RolloutConfig, SamplingConfig

    cfg = _trunc_pg_rollout_cfg()
    rollout = cfg.actor_rollout_ref.rollout
    assert "min_p" not in get_rollout_sampling_params(rollout, True)
    rollout.val_kwargs.min_p = 0.25
    with pytest.raises(ValueError, match="val_kwargs.temperature"):
        _validate_truncation_config(cfg)
    with pytest.raises(ValueError, match="val_kwargs.temperature"):
        get_rollout_sampling_params(rollout, True)
    with pytest.raises(ValueError, match="val_kwargs.temperature"):
        RolloutConfig(name="vllm", val_kwargs=SamplingConfig(temperature=0, min_p=0.25))
    rollout.val_kwargs.temperature = 0.5
    _validate_truncation_config(cfg)
    assert get_rollout_sampling_params(rollout, True)["min_p"] == 0.25


@pytest.mark.asyncio
async def test_transferqueue_passes_independent_training_and_validation_min_p():
    """Inspect the sampling parameters passed by the TransferQueue scheduling entry point."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ
    from verl.utils.tensor.tensordict_utils import get_tensordict

    cfg = _trunc_pg_rollout_cfg(
        "actor_rollout_ref.rollout.val_kwargs.min_p=0.25", "actor_rollout_ref.rollout.val_kwargs.temperature=0.5"
    )
    run = AsyncMock()
    worker = SimpleNamespace(config=cfg, _run_prompt=run, background_tasks=set())
    generate = AgentLoopWorkerTQ.__ray_metadata__.modified_class.generate_sequences
    for validate, expected in ((False, 0.1), (True, 0.25)):
        batch = get_tensordict({"index": torch.tensor([0])}, non_tensor_dict={"validate": validate, "global_steps": 0})
        await generate(worker, batch)
        await asyncio.gather(*worker.background_tasks)
        assert run.call_args.args[1]["min_p"] == expected


def test_sequence_importance_weights_zero_the_whole_path_on_support_miss():
    """Padding is neutral and a sampled support miss makes the trajectory weight zero."""
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_rejection_mask

    sampled = torch.tensor([[True, True], [True, False]])
    valid = torch.tensor([[True, False], [True, False]])
    scores = torch.zeros_like(sampled, dtype=torch.float32)
    weights, mask, metrics = compute_rollout_correction_and_rejection_mask(
        scores, scores, sampled, rollout_is="sequence", in_support=valid
    )
    assert mask.tolist() == [[False, False], [True, False]]
    torch.testing.assert_close(weights.batch["rollout_is_weights"], mask.float())
    assert all(math.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize("validation", [False, True])
def test_speculative_min_p_guard_follows_vllm_version(monkeypatch, validation):
    vllm = pytest.importorskip("vllm")
    from verl.workers.config.rollout import RolloutConfig, SamplingConfig
    from verl.workers.rollout.vllm.vllm_async_server import _validate_speculative_min_p, build_mtp_speculative_config

    config = RolloutConfig(
        name="vllm", min_p=0.0 if validation else 0.1, val_kwargs=SamplingConfig(min_p=0.1 if validation else 0.0)
    )
    speculative = build_mtp_speculative_config("mtp", 2, None)
    monkeypatch.setattr(vllm, "__version__", "0.34.0")
    _validate_speculative_min_p(config, None)
    _validate_speculative_min_p(RolloutConfig(name="vllm"), speculative)
    with pytest.raises(ValueError, match="speculative decoding with min_p"):
        _validate_speculative_min_p(config, speculative)
    monkeypatch.setattr(vllm, "__version__", "0.35.0")
    _validate_speculative_min_p(config, speculative)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes,reason",
    [({"min_p": 0.0}, "expected min_p=0.1"), ({"trace_decode_token_ids": [1]}, "trace_decode_token_ids")],
)
async def test_vllm_checks_the_effective_rule_after_request_hooks(monkeypatch, changes, reason):
    """A changed sampler must fail before the server submits the request to its engine."""
    pytest.importorskip("vllm")
    from tests.workers.rollout.rollout_vllm.test_submitter_gate_on_cpu import _make_generating_server, _request_output
    from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer

    server = _make_generating_server(monkeypatch, vLLMHttpServer, [_request_output([1])])
    expected = dict(temperature=0.7, top_p=0.8, top_k=-1, min_p=0.1, repetition_penalty=1.0)
    monkeypatch.setattr(server, "_preprocess_sampling_params", lambda params: params.update(changes))
    with pytest.raises(ValueError, match=reason):
        await server.generate([1, 2], {**expected, "logprobs": True, "_verl_support_rule": expected}, "test")
    assert not server.engine.sampling_params


def test_actor_kl_and_entropy_use_full_scores_on_the_accepted_tokens():
    """Regularization uses full-policy logits and shares the support-aware policy mask."""

    config = RolloutCorrectionConfig(support_mode="recompute", bypass_mode=True, rollout_is=None)
    full = torch.tensor([[-0.8, -1.2]], requires_grad=True)
    mass = torch.tensor([[-0.2, -0.1]], requires_grad=True)
    entropy = torch.tensor([[0.5, 0.9]], requires_grad=True)
    batch = DataProto.from_dict(
        tensors=dict(
            old_log_probs=full.detach() - mass.detach(),
            ref_log_prob=torch.tensor([[-1.0, -1.5]]),
            response_mask=torch.ones_like(full, dtype=torch.bool),
        )
    )
    loss, metrics = _actor_step(
        config, batch, full, mass, torch.tensor([[True, False]]), torch.zeros_like(full), bypass=True, entropy=entropy
    )
    assert metrics["kl_loss"].aggregate() == pytest.approx(0.2)
    assert metrics["actor/entropy_loss"].aggregate() == pytest.approx(0.5)
    full_grad, mass_grad, entropy_grad = torch.autograd.grad(loss, (full, mass, entropy))
    torch.testing.assert_close(full_grad, torch.tensor([[1.0, 0.0]]))
    torch.testing.assert_close(mass_grad, torch.zeros_like(mass))
    torch.testing.assert_close(entropy_grad, torch.tensor([[-0.2, 0.0]]))
