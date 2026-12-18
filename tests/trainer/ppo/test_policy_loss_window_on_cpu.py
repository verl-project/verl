# Copyright 2026 Individual Contributor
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

"""Actual accumulated policy losses, gradients and optimizer steps over ragged windows."""

from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import get_policy_loss_fn
from verl.trainer.ppo.loss_window import (
    needs_current_policy,
    prepare_cov_loss_window,
    prepare_is_loss_window,
    prepare_policy_loss_window,
)
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config.actor import ActorConfig, PolicyLossConfig
from verl.workers.engine.utils import reduce_global_batch_counts
from verl.workers.utils.losses import get_loss_scale_factor, get_ppo_batch_prepare_fn, ppo_loss

LENGTHS = [7, 1, 4, 1, 2, 6]
MASK = torch.arange(7)[None, :] < torch.tensor([7, 1, 4, 0, 2, 6])[:, None]
MASK[0, 2] = False  # An observation inside an agentic response.
MODES = ["clip_cov", "kl_cov", "is_token", "is_sequence"]
PARTITIONS = [[list(range(6))], [[0], [3, 2, 5], [4, 1]], [[3], [5], [1], [4], [0], [2]]]


def _config(mode, aggregation="token-mean"):
    correction = (
        dict(
            loss_type="reinforce",
            rollout_is=mode.removeprefix("is_"),
            rollout_is_threshold=2.0,
            rollout_is_batch_normalize=True,
            rollout_rs="token_k1",
            rollout_rs_threshold="0.8_1.2",
        )
        if mode.startswith("is_")
        else None
    )
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=0.2,
        loss_agg_mode=aggregation,
        policy_loss=PolicyLossConfig(
            loss_mode="bypass_mode" if correction else mode,
            rollout_correction=correction,
            clip_cov_ratio=0.25,
            kl_cov_ratio=0.25,
            clip_cov_lb=-10.0,
            clip_cov_ub=10.0,
        ),
    )


def _nested(tensor, indices):
    return torch.nested.as_nested_tensor([tensor[i, : LENGTHS[i]] for i in indices], layout=torch.jagged)


def _data(indices, mask=MASK):
    old = torch.linspace(-1.2, -0.8, 42, dtype=torch.float64).reshape(6, 7)
    advantages = torch.linspace(-2, 3, 42, dtype=torch.float64).reshape(6, 7)
    return TensorDict(
        {
            "response_mask": _nested(mask, indices),
            "old_log_probs": _nested(old, indices),
            "advantages": _nested(advantages, indices),
            "loss_sample_id": torch.tensor(indices),
            "prompts": torch.nested.as_nested_tensor(
                [torch.zeros(3, dtype=torch.long) for _ in indices], layout=torch.jagged
            ),
            "responses": _nested(torch.zeros((6, 7), dtype=torch.long), indices),
        },
        batch_size=len(indices),
    )


def _model_output(logp, indices):
    return {
        "log_probs": torch.nested.as_nested_tensor(
            [torch.cat([logp.new_zeros(2), logp[i, : LENGTHS[i]], logp.new_zeros(1)]) for i in indices],
            layout=torch.jagged,
        )
    }


def _evaluate(mode, partitions, *, mask=MASK, dp_group=None, dp_size=1, shift=0.0, aggregation="token-mean"):
    config = _config(mode, aggregation)
    indices = [i for part in partitions for i in part]
    data = _data(indices, mask)
    leaf = torch.linspace(-1.35 + shift, -0.65 + shift, 42, dtype=torch.float64).reshape(6, 7).requires_grad_()
    theta = torch.nn.Parameter(torch.tensor(0.13, dtype=torch.float64))
    feature = torch.linspace(0.1, 1, 42, dtype=torch.float64).reshape(6, 7)
    logp = leaf + theta * feature
    if mode in ("clip_cov", "kl_cov"):
        info = prepare_cov_loss_window(
            data, _nested(logp.detach(), indices), config=config, dp_group=dp_group, dp_size=dp_size
        )
    else:
        info = prepare_is_loss_window(
            data, _nested(logp.detach(), indices), config=config, dp_group=dp_group, dp_size=dp_size
        )
    tokens, sequences = reduce_global_batch_counts(data["response_mask"], "cpu", dp_group, all_reduce=dp_size > 1)
    tu.assign_non_tensor(
        data,
        dp_size=dp_size,
        batch_num_tokens=tokens,
        global_batch_size=sequences,
        rollout_response_length=16,
        loss_batch_info=info,
    )
    losses, start = [], 0
    for part in partitions:
        micro = tu.index_select_tensor_dict(data, list(range(start, start + len(part))))
        loss, _ = ppo_loss(config, _model_output(logp, part), micro, dp_group)
        losses.append(loss)
        start += len(part)
    loss = torch.stack(losses).sum()
    loss.backward()
    if dp_size > 1:
        for value in (loss.detach(), theta.grad, leaf.grad):
            torch.distributed.all_reduce(value, group=dp_group)
            value.div_(dp_size)
    optimizer = torch.optim.AdamW([theta], lr=0.01)
    gradient, token_gradient = theta.grad.clone(), leaf.grad.clone()
    optimizer.step()
    return loss.detach(), gradient, token_gradient, theta.detach()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("partitions", PARTITIONS[1:])
@pytest.mark.parametrize("aggregation", ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum-norm"])
@pytest.mark.parametrize("empty", [False, True])
def test_actual_policy_loss_gradient_and_update_match(mode, partitions, aggregation, empty):
    mask = torch.zeros_like(MASK) if empty else MASK
    expected = _evaluate(mode, PARTITIONS[0], mask=mask, aggregation=aggregation)
    actual = _evaluate(mode, partitions, mask=mask, aggregation=aggregation)
    for got, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("level", ["token", "sequence"])
@pytest.mark.parametrize("threshold", [2.0, "0.5_1.2"])
def test_is_normalizer_matches_original_window_before_rejection(level, threshold):
    data = _data(list(range(6)))
    config = _config(f"is_{level}")
    config.policy_loss.rollout_correction["rollout_is_threshold"] = threshold
    old = torch.linspace(-1.2, -0.8, 42, dtype=torch.float64).reshape(6, 7)
    delta = torch.linspace(-1, 1, 42, dtype=torch.float64).reshape(6, 7)
    factor = prepare_is_loss_window(data, _nested(old + delta, list(range(6))), config=config)["rollout_is_norm_factor"]
    raw = (delta if level == "token" else (delta * MASK).sum(-1, keepdim=True)).clamp(-20, 20).exp()
    weights = raw.clamp(max=2) if threshold == 2.0 else torch.where((raw >= 0.5) & (raw <= 1.2), raw, 0)
    expected = (weights * MASK).sum() / MASK.sum() if level == "token" else weights[MASK.any(-1)].mean()
    assert factor == pytest.approx(expected.item(), rel=1e-12)


def test_cov_quota_ties_and_empty_rows_use_global_token_identity():
    for indices in (list(range(6)), [5, 3, 1, 0, 4, 2]):
        data = _data(indices)
        data["advantages"] = _nested(torch.ones((6, 7), dtype=torch.float64), indices)
        prepare_cov_loss_window(
            data, _nested(torch.zeros((6, 7), dtype=torch.float64), indices), config=_config("kl_cov")
        )
        selected = {i: row for i, row in zip(indices, data["cov_selected_mask"].unbind(), strict=True)}
        assert sum(int(row.sum()) for row in selected.values()) == 4
        torch.testing.assert_close(selected[0], torch.tensor([True, True, False, True, True, False, False]))
        assert not selected[3].any()


def test_missing_shared_inputs_fail_instead_of_local_fallback():
    for mode in ("clip_cov", "kl_cov", "is_token"):
        with pytest.raises(ValueError, match="optimizer window"):
            get_policy_loss_fn(_config(mode).policy_loss.loss_mode)(
                torch.zeros((1, 2)), torch.zeros((1, 2)), torch.ones((1, 2)), torch.ones((1, 2)), config=_config(mode)
            )


def test_clip_cov_seed_changes_selection_without_changing_quota():
    selections = []
    for seed in (0, 1):
        data = _data(list(range(6)))
        tu.assign_non_tensor(data, loss_selection_seed=seed)
        prepare_cov_loss_window(data, data["old_log_probs"], config=_config("clip_cov"))
        selected = data["cov_selected_mask"].values()
        assert selected.sum() == 4
        selections.append(selected)
    assert not torch.equal(*selections)


@pytest.mark.parametrize("factor", [0.25, 2.0])
def test_is_normalization_does_not_rescale_entropy_or_reference_kl(factor):
    indices = list(range(6))
    data = _data(indices)
    old = torch.linspace(-1.2, -0.8, 42, dtype=torch.float64).reshape(6, 7)
    data["ref_log_prob"] = _nested(old - 0.3, indices)
    tu.assign_non_tensor(
        data,
        dp_size=1,
        batch_num_tokens=int(MASK.sum()),
        global_batch_size=5,
        loss_batch_info={"rollout_is_norm_factor": factor},
    )
    config = _config("is_token")
    regularized = replace(config, entropy_coeff=0.2, use_kl_loss=True, kl_loss_coef=0.3, kl_loss_type="kl")
    output = _model_output(old + 0.1, indices)
    output["entropy"] = torch.nested.as_nested_tensor(
        [torch.full_like(row, 0.5) for row in output["log_probs"].unbind()], layout=torch.jagged
    )
    pg_loss, _ = ppo_loss(config, output, data)
    full_loss, _ = ppo_loss(regularized, output, data)
    torch.testing.assert_close(full_loss - pg_loss, torch.tensor(0.02, dtype=torch.float64))


def test_prepass_skips_statistics_on_pipeline_stages_without_outputs():
    class Engine:
        engine_config = SimpleNamespace(dynamic_context_parallel=False)
        model_config = SimpleNamespace(mtp=SimpleNamespace(enable=False))

        def infer_batch(self, data, loss_function):
            return {}

    assert prepare_policy_loss_window(_data([3]), config=_config("is_token"), engine=Engine(), dp_size=2) == {}


@pytest.mark.parametrize("feature", ["dynamic_context_parallel", "enable_routing_replay", "mtp"])
def test_unsupported_prepass_combinations_fail_before_forward(feature):
    engine = SimpleNamespace(
        engine_config=SimpleNamespace(dynamic_context_parallel=feature == "dynamic_context_parallel"),
        enable_routing_replay=feature == "enable_routing_replay",
        model_config=SimpleNamespace(mtp=SimpleNamespace(enable=feature == "mtp")),
    )
    with pytest.raises(ValueError):
        prepare_policy_loss_window(_data([0]), config=_config("is_token"), engine=engine)


def test_prepass_preserves_flags_rng_support_mass_and_training_budget():
    config = _config("is_token")
    data = _data(list(range(6)))
    old = torch.linspace(-1.2, -0.8, 42, dtype=torch.float64).reshape(6, 7)
    model_output = _model_output(old + 0.1, list(range(6)))
    model_output["sc_log_support_mass"] = torch.nested.as_nested_tensor(
        [torch.full_like(row, 0.1) for row in model_output["log_probs"].unbind()], layout=torch.jagged
    )
    tu.assign_non_tensor(data, calculate_entropy=True, max_token_len_per_gpu=73, micro_batch_size_per_gpu=2)

    class Engine:
        engine_config = SimpleNamespace(dynamic_context_parallel=False)
        model_config = SimpleNamespace(mtp=SimpleNamespace(enable=False))

        def infer_batch(self, inference_data, loss_function):
            assert not tu.get_non_tensor_data(inference_data, "calculate_entropy", None)
            assert tu.get_non_tensor_data(inference_data, "max_token_len_per_gpu", None) == 73
            assert tu.get_non_tensor_data(inference_data, "micro_batch_size_per_gpu", None) == 2
            assert not torch.is_grad_enabled()
            torch.rand(1)
            loss, metrics = loss_function(model_output=model_output, data=inference_data)
            assert loss == 0 and not metrics
            return {"model_output": model_output}

    state = torch.get_rng_state()
    info = prepare_policy_loss_window(data, config=config, engine=Engine())
    assert info["rollout_is_norm_factor"] == pytest.approx(1.0)
    torch.testing.assert_close(torch.get_rng_state(), state)
    assert tu.get_non_tensor_data(data, "calculate_entropy", None)


def test_plain_ppo_and_triage_keep_their_preparation_path():
    config = _config("vanilla")
    assert not needs_current_policy(config) and get_ppo_batch_prepare_fn(config) is None
    config = _config("triage")
    assert not needs_current_policy(config)
    assert not getattr(get_ppo_batch_prepare_fn(config), "needs_current_policy", False)


def test_drgrpo_uses_trainer_horizon_and_explicit_override():
    config = _config("vanilla", "seq-mean-token-sum-norm")
    data = _data([0])
    with pytest.raises(ValueError, match="rollout_response_length"):
        get_loss_scale_factor(config, data)
    tu.assign_non_tensor(data, rollout_response_length=256)
    assert get_loss_scale_factor(config, data) == 256
    config = replace(config, loss_scale_factor=19)
    assert get_loss_scale_factor(config, data) == 19


def _distributed_worker(rank, path):
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=4, timeout=timedelta(seconds=45)
    )
    try:
        groups = [torch.distributed.new_group([0, 1]), torch.distributed.new_group([2, 3])]
        group = groups[rank // 2]
        shift = 0.15 * (rank // 2)  # The other DP group must not enter this group's statistics.
        local = [[3]] if rank % 2 == 0 else [[5], [2, 4], [0, 1]]
        for mode in MODES:
            expected = _evaluate(mode, PARTITIONS[0], shift=shift)
            actual = _evaluate(mode, local, dp_group=group, dp_size=2, shift=shift)
            for got, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(got, reference, rtol=1e-12, atol=1e-12)
    finally:
        torch.distributed.destroy_process_group()


def test_real_gloo_dp_groups_uneven_windows_and_empty_rank(tmp_path):
    torch.multiprocessing.spawn(_distributed_worker, args=(str(tmp_path / "gloo_init"),), nprocs=4, join=True)
