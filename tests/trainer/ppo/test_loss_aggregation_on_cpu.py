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

"""CPU coverage for loss aggregation modes."""

import pytest
import torch
from tensordict import TensorDict
from torch.utils._python_dispatch import TorchDispatchMode

from verl.trainer.ppo.core_algos import PROMPT_LOSS_AGG_MODES, agg_loss, compute_row_loss_weights
from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType
from verl.workers.config import ActorConfig, CriticConfig
from verl.workers.utils.losses import ppo_loss, value_loss
from verl.workers.utils.padding import left_right_2_no_padding


def test_token_sum_masks_tokens_and_scales_for_dp():
    loss_mat = torch.tensor([[1.0, 2.0, 30.0], [4.0, 50.0, 6.0]])
    loss_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])

    loss = agg_loss(loss_mat, loss_mask, loss_agg_mode="token-sum", dp_size=4)

    assert loss.item() == pytest.approx((1.0 + 2.0 + 4.0 + 6.0) * 4)


@pytest.mark.parametrize("num_micro_batches", [1, 2, 4])
def test_token_sum_is_microbatch_invariant(num_micro_batches):
    loss_mat = torch.arange(1, 25, dtype=torch.float32).reshape(8, 3)
    loss_mask = torch.tensor([[1.0, 1.0, 0.0]] * 8)
    step = loss_mat.shape[0] // num_micro_batches

    accumulated = sum(
        agg_loss(loss_mat[i : i + step], loss_mask[i : i + step], loss_agg_mode="token-sum")
        for i in range(0, loss_mat.shape[0], step)
    )
    whole = agg_loss(loss_mat, loss_mask, loss_agg_mode="token-sum")

    torch.testing.assert_close(accumulated, whole)


@pytest.mark.parametrize("dp_size", [2, 4])
def test_token_sum_matches_global_sum_after_fsdp_mean_reduction(dp_size):
    loss_mat = torch.arange(1, 25, dtype=torch.float32).reshape(8, 3)
    loss_mask = torch.tensor([[1.0, 1.0, 0.0]] * 8)
    rank_step = loss_mat.shape[0] // dp_size

    rank_losses = [
        agg_loss(
            loss_mat[i : i + rank_step],
            loss_mask[i : i + rank_step],
            loss_agg_mode="token-sum",
            dp_size=dp_size,
        )
        for i in range(0, loss_mat.shape[0], rank_step)
    ]
    fsdp_reduced = torch.stack(rank_losses).mean()
    global_sum = agg_loss(loss_mat, loss_mask, loss_agg_mode="token-sum")

    torch.testing.assert_close(fsdp_reduced, global_sum)


def test_prompt_mean_and_session_mean_exact_multi_trajectory_formulas():
    """Verify exact weights and losses across prompts, sessions, multi-trajectory splits, and padding."""
    # Prompt A (uid="prompt_a", 2 active sessions, 1 masked unfinished session):
    #   session 0 splits into 2 trajectories:
    #     row 0 (prompt_a_0_0): 1 valid token  [10.0]
    #     row 1 (prompt_a_0_1): 3 valid tokens [20.0, 30.0, 40.0] -> session 0 total = 4 tokens, sum = 100.0
    #   session 1 has 1 trajectory:
    #     row 2 (prompt_a_1_0): 2 valid tokens [6.0, 14.0]        -> session 1 total = 2 tokens, sum = 20.0
    #   session 2 is unfinished & masked out:
    #     row 3 (prompt_a_2_0): 0 valid tokens                    -> ignored in active session count
    # Prompt B (uid="prompt_b", 1 active session):
    #   session 0 has 1 trajectory:
    #     row 4 (prompt_b_0_0): 2 valid tokens [100.0, 200.0]     -> session 0 total = 2 tokens, sum = 300.0
    # Synthetic padding prompt (uid="pad0", 0 valid tokens):
    #     row 5 (pad0_0_0):     0 valid tokens                    -> ignored in active prompt count
    batch_keys = [
        "prompt_a_0_0",
        "prompt_a_0_1",
        "prompt_a_1_0",
        "prompt_a_2_0",
        "prompt_b_0_0",
        "pad0_0_0",
    ]
    loss_mat = torch.tensor(
        [
            [10.0, 999.0, 999.0, 999.0],
            [20.0, 999.0, 30.0, 40.0],
            [6.0, 14.0, 999.0, 999.0],
            [777.0, 777.0, 777.0, 777.0],
            [100.0, 200.0, 999.0, 999.0],
            [888.0, 888.0, 888.0, 888.0],
        ],
        dtype=torch.float64,
    )
    loss_mask = torch.tensor(
        [
            [1, 0, 0, 0],
            [1, 0, 1, 1],
            [1, 1, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=torch.long,
    )

    # 1. prompt-mean-token-mean:
    #    Prompt A: (100 + 20) / 6 = 20.0; Prompt B: 300 / 2 = 150.0 -> mean = (20 + 150) / 2 = 85.0
    pm_weights = compute_row_loss_weights(loss_mask, "prompt-mean-token-mean", batch_keys=batch_keys)
    expected_pm_weights = torch.tensor([1 / 12, 1 / 12, 1 / 12, 0.0, 1 / 4, 0.0], dtype=torch.float64)
    torch.testing.assert_close(pm_weights, expected_pm_weights)
    pm_loss = agg_loss(loss_mat, loss_mask, loss_agg_mode="prompt-mean-token-mean", row_loss_weights=pm_weights)
    assert pm_loss.item() == pytest.approx(85.0)

    # 2. prompt-mean-session-mean-token-mean:
    #    Prompt A: 0.5 * (100 / 4 + 20 / 2) = 0.5 * (25 + 10) = 17.5
    #    Prompt B: 300 / 2 = 150.0
    #    Prompt mean = 0.5 * (17.5 + 150.0) = 83.75
    pmsm_weights = compute_row_loss_weights(loss_mask, "prompt-mean-session-mean-token-mean", batch_keys=batch_keys)
    expected_pmsm_weights = torch.tensor([1 / 16, 1 / 16, 1 / 8, 0.0, 1 / 4, 0.0], dtype=torch.float64)
    torch.testing.assert_close(pmsm_weights, expected_pmsm_weights)
    pmsm_loss = agg_loss(
        loss_mat, loss_mask, loss_agg_mode="prompt-mean-session-mean-token-mean", row_loss_weights=pmsm_weights
    )
    assert pmsm_loss.item() == pytest.approx(83.75)


@pytest.mark.parametrize("mode", PROMPT_LOSS_AGG_MODES)
def test_session_trajectory_splitting_is_partition_invariant(mode):
    """Splitting one Agent session into multiple trajectory rows does not alter the aggregated loss."""
    unsplit_keys = ["u0_0_0", "u0_1_0", "u1_0_0"]
    unsplit_loss = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [10.0, 20.0, 0.0, 0.0, 0.0],
            [6.0, 8.0, 10.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    unsplit_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
        ],
        dtype=torch.long,
    )

    # Split session u0_0 into 2 trajectories: [1.0, 2.0] and [3.0, 4.0, 5.0]
    split_keys = ["u0_0_0", "u0_0_1", "u0_1_0", "u1_0_0"]
    split_loss = torch.tensor(
        [
            [1.0, 2.0, 0.0],
            [3.0, 4.0, 5.0],
            [10.0, 20.0, 0.0],
            [6.0, 8.0, 10.0],
        ],
        dtype=torch.float64,
    )
    split_mask = torch.tensor(
        [
            [1, 1, 0],
            [1, 1, 1],
            [1, 1, 0],
            [1, 1, 1],
        ],
        dtype=torch.long,
    )

    w_unsplit = compute_row_loss_weights(unsplit_mask, mode, batch_keys=unsplit_keys)
    w_split = compute_row_loss_weights(split_mask, mode, batch_keys=split_keys)

    loss_unsplit = agg_loss(unsplit_loss, unsplit_mask, loss_agg_mode=mode, row_loss_weights=w_unsplit)
    loss_split = agg_loss(split_loss, split_mask, loss_agg_mode=mode, row_loss_weights=w_split)
    torch.testing.assert_close(loss_split, loss_unsplit)


@pytest.mark.parametrize("mode", PROMPT_LOSS_AGG_MODES)
@pytest.mark.parametrize("dp_size", [1, 2])
@pytest.mark.parametrize("num_micro_batches", [1, 2])
def test_prompt_loss_modes_are_dp_and_microbatch_invariant_with_autograd(mode, dp_size, num_micro_batches):
    """Sharding across DP ranks and accumulating across micro-batches matches global loss and gradients."""
    batch_keys = [
        "uid_a_0_0",
        "uid_a_0_1",
        "uid_a_1_0",
        "uid_a_2_0",
        "uid_b_0_0",
        "uid_b_1_0",
        "uid_c_0_0",
        "pad_0_0",
    ]
    g = torch.Generator().manual_seed(42)
    base_loss_mat = torch.randn(8, 6, dtype=torch.float64, generator=g)
    loss_mask = torch.tensor(
        [
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.float64,
    )
    weights = compute_row_loss_weights(loss_mask, mode, batch_keys=batch_keys)

    whole_mat = base_loss_mat.clone().requires_grad_(True)
    whole_loss = agg_loss(whole_mat, loss_mask, loss_agg_mode=mode, row_loss_weights=weights)
    whole_loss.backward()

    sharded_mat = base_loss_mat.clone().requires_grad_(True)
    rows_per_rank = 8 // dp_size
    mb_step = rows_per_rank // num_micro_batches
    rank_losses = []
    for rank in range(dp_size):
        rank_start = rank * rows_per_rank
        rank_accum = torch.tensor(0.0, dtype=torch.float64)
        for mb in range(num_micro_batches):
            s = rank_start + mb * mb_step
            e = s + mb_step
            mb_loss = agg_loss(
                sharded_mat[s:e],
                loss_mask[s:e],
                loss_agg_mode=mode,
                dp_size=dp_size,
                row_loss_weights=weights[s:e],
            )
            rank_accum = rank_accum + mb_loss
        rank_losses.append(rank_accum)

    # FSDP averages accumulated micro-batch gradients across DP ranks
    reduced_loss = torch.stack(rank_losses).mean()
    reduced_loss.backward()

    torch.testing.assert_close(reduced_loss, whole_loss)
    torch.testing.assert_close(sharded_mat.grad, whole_mat.grad)


@pytest.mark.parametrize("mode", PROMPT_LOSS_AGG_MODES)
def test_prompt_loss_modes_handle_all_zero_mask_and_uids_fallback(mode):
    """Fully masked batches yield finite zero loss/grad, and uids fallback works without batch_keys."""
    zero_mask = torch.zeros(4, 5, dtype=torch.long)
    loss_mat = torch.randn(4, 5, dtype=torch.float32, requires_grad=True)
    weights = compute_row_loss_weights(zero_mask, mode, batch_keys=["a_0_0", "a_0_1", "b_0_0", "b_1_0"])
    assert torch.count_nonzero(weights).item() == 0

    loss = agg_loss(loss_mat, zero_mask, loss_agg_mode=mode, row_loss_weights=weights, dp_size=2)
    loss.backward()
    assert loss.item() == 0.0
    assert loss_mat.grad is not None and torch.all(loss_mat.grad == 0)

    # uids fallback treats each row as a distinct single-trajectory session
    mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.long)
    uid_weights = compute_row_loss_weights(mask, mode, uids=["p0", "p0", "p1"])
    key_weights = compute_row_loss_weights(mask, mode, batch_keys=["p0_0_0", "p0_1_0", "p1_0_0"])
    torch.testing.assert_close(uid_weights, key_weights)

    with pytest.raises(ValueError, match="requires row_loss_weights"):
        agg_loss(loss_mat, zero_mask, loss_agg_mode=mode)


@pytest.mark.parametrize("mode", PROMPT_LOSS_AGG_MODES)
def test_ppo_loss_plumbs_row_loss_weights_across_pg_entropy_and_kl(mode):
    """ppo_loss forwards row_loss_weights to policy, entropy, and KL losses on nested inputs."""
    prompt_len = 2
    resp_len = 4
    seq_len = prompt_len + resp_len
    batch_keys = ["p0_0_0", "p0_0_1", "p1_0_0"]
    response_mask = torch.tensor(
        [
            [1, 0, 0, 0],
            [1, 1, 1, 0],
            [1, 1, 0, 0],
        ],
        dtype=torch.long,
    )
    old_log_probs = torch.tensor(
        [
            [-1.0, 0.0, 0.0, 0.0],
            [-1.2, -0.8, -1.5, 0.0],
            [-0.5, -0.7, 0.0, 0.0],
        ]
    )
    ref_log_probs = old_log_probs - 0.1
    advantages = torch.tensor(
        [
            [1.5, 0.0, 0.0, 0.0],
            [1.5, 1.5, 1.5, 0.0],
            [-1.0, -1.0, 0.0, 0.0],
        ]
    )
    row_weights = compute_row_loss_weights(response_mask, mode, batch_keys=batch_keys)

    data = TensorDict(
        {
            "prompts": torch.zeros(3, prompt_len, dtype=torch.long),
            "responses": torch.zeros(3, resp_len, dtype=torch.long),
            "input_ids": torch.zeros(3, seq_len, dtype=torch.long),
            "attention_mask": torch.ones(3, seq_len, dtype=torch.long),
            "position_ids": torch.arange(seq_len).unsqueeze(0).expand(3, -1),
            "response_mask": response_mask,
            "old_log_probs": old_log_probs,
            "ref_log_prob": ref_log_probs,
            "advantages": advantages,
            "row_loss_weights": row_weights,
        },
        batch_size=[3],
    )
    tu.assign_non_tensor(data, dp_size=2, batch_num_tokens=int(response_mask.sum()), global_batch_size=3)
    data = left_right_2_no_padding(data)

    log_prob_rows = []
    entropy_rows = []
    for i in range(3):
        lp_row = torch.zeros(seq_len)
        lp_row[prompt_len - 1 : prompt_len - 1 + resp_len] = old_log_probs[i] + 0.05
        log_prob_rows.append(lp_row)
        ent_row = torch.zeros(seq_len)
        ent_row[prompt_len - 1 : prompt_len - 1 + resp_len] = float(i + 1)
        entropy_rows.append(ent_row)

    model_output = {
        "log_probs": torch.nested.as_nested_tensor(log_prob_rows, layout=torch.jagged),
        "entropy": torch.nested.as_nested_tensor(entropy_rows, layout=torch.jagged),
    }
    config = ActorConfig(
        strategy="fsdp",
        rollout_n=2,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode=mode,
        entropy_coeff=0.01,
        use_kl_loss=True,
        kl_loss_coef=0.02,
    )

    class _BooleanIndexDetector(TorchDispatchMode):
        def __init__(self):
            self.dynamic_ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.index.Tensor:
                indices = args[1] if len(args) > 1 else ()
                if any(isinstance(idx, torch.Tensor) and idx.dtype == torch.bool for idx in indices):
                    self.dynamic_ops.append(func)
            elif func is torch.ops.aten.nonzero.default:
                self.dynamic_ops.append(func)
            return func(*args, **(kwargs or {}))

    with _BooleanIndexDetector() as detector:
        total_loss, metrics = ppo_loss(config, model_output, data)

    assert detector.dynamic_ops == []
    assert metrics["actor/pg_loss"].aggregation is AggregationType.SUM
    assert metrics["actor/entropy_loss"].aggregation is AggregationType.SUM
    assert metrics["kl_loss"].aggregation is AggregationType.SUM

    expected_entropy = agg_loss(
        torch.tensor([[1.0] * 4, [2.0] * 4, [3.0] * 4]),
        response_mask.bool(),
        loss_agg_mode=mode,
        dp_size=2,
        row_loss_weights=row_weights,
    )
    assert metrics["actor/entropy_loss"].aggregate() == pytest.approx(expected_entropy.item())
    assert torch.isfinite(total_loss)


def test_value_loss_prefers_critic_row_loss_weights_when_actor_and_critic_modes_differ():
    """value_loss reads critic_row_loss_weights when actor and critic select different prompt modes."""
    prompt_len = 2
    resp_len = 3
    seq_len = prompt_len + resp_len
    batch_keys = ["p0_0_0", "p0_0_1", "p0_1_0", "p1_0_0"]
    response_mask = torch.tensor(
        [
            [1, 0, 0],
            [1, 1, 1],
            [1, 1, 0],
            [1, 1, 0],
        ],
        dtype=torch.long,
    )
    actor_weights = compute_row_loss_weights(response_mask, "prompt-mean-token-mean", batch_keys=batch_keys)
    critic_weights = compute_row_loss_weights(
        response_mask, "prompt-mean-session-mean-token-mean", batch_keys=batch_keys
    )
    values = torch.zeros(4, resp_len)
    returns = torch.tensor(
        [
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 2.0],
            [4.0, 4.0, 0.0],
            [6.0, 6.0, 0.0],
        ]
    )
    data = TensorDict(
        {
            "prompts": torch.zeros(4, prompt_len, dtype=torch.long),
            "responses": torch.zeros(4, resp_len, dtype=torch.long),
            "input_ids": torch.zeros(4, seq_len, dtype=torch.long),
            "attention_mask": torch.ones(4, seq_len, dtype=torch.long),
            "position_ids": torch.arange(seq_len).unsqueeze(0).expand(4, -1),
            "response_mask": response_mask,
            "values": values,
            "returns": returns,
            "row_loss_weights": actor_weights,
            "critic_row_loss_weights": critic_weights,
        },
        batch_size=[4],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=int(response_mask.sum()), global_batch_size=4)
    data = left_right_2_no_padding(data)

    vpred_rows = [torch.zeros(seq_len) for _ in range(4)]
    model_output = {"values": torch.nested.as_nested_tensor(vpred_rows, layout=torch.jagged)}
    critic_cfg = CriticConfig(
        strategy="fsdp",
        ppo_micro_batch_size_per_gpu=1,
        cliprange_value=0.5,
        loss_agg_mode="prompt-mean-session-mean-token-mean",
    )

    vf_loss, metrics = value_loss(critic_cfg, model_output, data)
    expected = 0.5 * agg_loss(
        returns**2,
        response_mask.bool(),
        loss_agg_mode="prompt-mean-session-mean-token-mean",
        row_loss_weights=critic_weights,
    )
    torch.testing.assert_close(vf_loss, expected)
    assert metrics["critic/vf_loss"].aggregate() == pytest.approx(expected.item())
