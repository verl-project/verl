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
"""Native bypass-loss backward with synthetic V1 padding microbatches."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from verl.trainer.ppo.padding_utils import construct_minimal_padding_template
from verl.utils.logger.metric import Metric
from verl.utils.misc.py_functional import append_to_dict
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.torch_functional import allgather_dict_into_dict
from verl.workers.config.actor import ActorConfig, PolicyLossConfig
from verl.workers.config.rollout_correction import RolloutCorrectionConfig
from verl.workers.utils.losses import ppo_loss


def _config(loss_type, rollout_is, normalize=False, auxiliary=False, rollout_rs=None):
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode="token-mean",
        entropy_coeff=0.01 if auxiliary else 0.0,
        use_kl_loss=auxiliary,
        kl_loss_type="low_var_kl",
        policy_loss=PolicyLossConfig(
            loss_mode="bypass_mode",
            rollout_correction=RolloutCorrectionConfig(
                loss_type=loss_type,
                rollout_is=rollout_is,
                rollout_is_batch_normalize=normalize,
                rollout_rs=rollout_rs,
                rollout_rs_threshold="0.5_2.0" if rollout_rs is not None else None,
            ),
        ),
    )


def _microbatch(*, padding, dp_size=1):
    source = {
        "prompts": torch.tensor([11, 12]),
        "responses": torch.tensor([13, 14, 2]),
        "response_mask": torch.ones(3, dtype=torch.long),
    }
    if padding:
        source, tag = construct_minimal_padding_template(source, {}, eos_token_id=2)
        assert tag["is_padding"]
    response_length = source["responses"].numel()
    source["old_log_probs"] = torch.full((response_length,), -1.0)
    source["ref_log_prob"] = torch.full((response_length,), -1.1)
    source["advantages"] = torch.zeros(response_length) if padding else torch.tensor([1.0, -0.5, 0.7])
    fields = ("prompts", "responses", "response_mask", "old_log_probs", "ref_log_prob", "advantages")
    data = TensorDict(
        {key: torch.nested.as_nested_tensor([source[key]], layout=torch.jagged) for key in fields},
        batch_size=[1],
    )
    # The optimizer mini-batch has one real response and one synthetic padding row.
    tu.assign_non_tensor(data, dp_size=dp_size, batch_num_tokens=3, global_batch_size=2)
    sequence_length = source["prompts"].numel() + response_length
    log_probs = torch.linspace(-1.5, -0.5, sequence_length, requires_grad=True)
    entropy = torch.full((sequence_length,), 0.4, requires_grad=True)
    offsets = torch.tensor([0, sequence_length])
    outputs = {
        "log_probs": torch.nested.nested_tensor_from_jagged(log_probs, offsets=offsets),
        "entropy": torch.nested.nested_tensor_from_jagged(entropy, offsets=offsets),
    }
    return data, outputs, log_probs, entropy


@pytest.mark.parametrize("loss_type", ["reinforce", "ppo_clip"])
@pytest.mark.parametrize("rollout_is", [None, "token", "sequence"])
@pytest.mark.parametrize("auxiliary", [False, True])
@pytest.mark.parametrize("rollout_rs", [None, "token_k1", "seq_mean_k1"])
def test_padding_microbatch_has_zero_loss_and_gradients(loss_type, rollout_is, auxiliary, rollout_rs):
    config = _config(loss_type, rollout_is, auxiliary=auxiliary, rollout_rs=rollout_rs)
    data, outputs, log_probs, entropy = _microbatch(padding=True)
    loss, metrics = ppo_loss(config, outputs, data)
    assert loss.item() == 0.0
    loss.backward()
    torch.testing.assert_close(log_probs.grad, torch.zeros_like(log_probs))
    torch.testing.assert_close(entropy.grad, torch.zeros_like(entropy))

    # Accumulating the padding microbatch cannot change the real microbatch update.
    real_data, real_outputs, real_log_probs, real_entropy = _microbatch(padding=False)
    real_loss, real_metrics = ppo_loss(config, real_outputs, real_data)
    (real_loss + loss.detach()).backward()
    assert torch.isfinite(real_loss) and real_log_probs.grad.abs().sum() > 0
    assert torch.isfinite(real_entropy.grad).all()
    # Follow the engine's accumulation and the worker's DP metric reduction. A
    # padding microbatch must not fabricate KL/PPL/IS observations or extrema.
    full_rank, padded_rank = {}, {}
    append_to_dict(full_rank, real_metrics)
    append_to_dict(full_rank, real_metrics)
    append_to_dict(padded_rank, real_metrics)
    append_to_dict(padded_rank, metrics)
    for key, real_metric in real_metrics.items():
        if isinstance(real_metric, Metric):
            combined = Metric.aggregate_dp([full_rank[key], padded_rank[key]])
            assert torch.isfinite(torch.tensor(combined))
            if key.startswith("rollout_corr/"):
                assert key not in metrics
                assert combined == pytest.approx(real_metric.aggregate())


def _distributed_padding_worker(rank, rendezvous):
    cases = [(loss_type, level) for loss_type in ("reinforce", "ppo_clip") for level in ("token", "sequence")]
    references = []
    # Compute the single-rank reference before initializing the process group.
    for loss_type, level in cases:
        data, outputs, log_probs, entropy = _microbatch(padding=False)
        loss, metrics = ppo_loss(_config(loss_type, level, normalize=True, auxiliary=True), outputs, data)
        loss.backward()
        references.append((loss.detach(), log_probs.grad.clone(), entropy.grad.clone(), metrics))

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        for (loss_type, level), (expected_loss, expected_log_grad, expected_entropy_grad, expected_metrics) in zip(
            cases, references, strict=True
        ):
            accumulated = {}
            # Rank 0 has two real microbatches; rank 1 has one padding and one real.
            for padding in (rank == 1, False):
                data, outputs, log_probs, entropy = _microbatch(padding=padding, dp_size=2)
                tu.assign_non_tensor(data, batch_num_tokens=9, global_batch_size=4)
                loss, metrics = ppo_loss(_config(loss_type, level, normalize=True, auxiliary=True), outputs, data)
                loss.backward()
                if not padding:
                    # DDP averages local gradients; each real microbatch contributes
                    # one third of the global mini-batch's nine valid tokens.
                    torch.testing.assert_close(loss.detach() / 2, expected_loss / 3)
                    torch.testing.assert_close(log_probs.grad / 2, expected_log_grad / 3)
                    torch.testing.assert_close(entropy.grad / 2, expected_entropy_grad / 3)
                else:
                    assert loss.item() == 0.0
                    torch.testing.assert_close(log_probs.grad, torch.zeros_like(log_probs))
                    torch.testing.assert_close(entropy.grad, torch.zeros_like(entropy))
                assert "rollout_corr/rollout_is_batch_norm_factor" in metrics
                append_to_dict(accumulated, metrics)
            gathered = allgather_dict_into_dict(accumulated)
            for key, values in gathered.items():
                if key.startswith("rollout_corr/"):
                    assert Metric.aggregate_dp(values) == pytest.approx(expected_metrics[key].aggregate())
            # An all-padding normalization group must also finish its collectives
            # without contributing a placeholder normalization-factor observation.
            data, outputs, log_probs, entropy = _microbatch(padding=True, dp_size=2)
            loss, metrics = ppo_loss(_config(loss_type, level, normalize=True, auxiliary=True), outputs, data)
            loss.backward()
            assert loss.item() == 0.0
            torch.testing.assert_close(log_probs.grad, torch.zeros_like(log_probs))
            torch.testing.assert_close(entropy.grad, torch.zeros_like(entropy))
            assert not any(key.startswith("rollout_corr/") for key in metrics)
            # Both ranks must finish every normalization collective, backward and metric gather.
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_padding_rank_participates_in_is_normalization(tmp_path):
    mp.spawn(_distributed_padding_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True)
