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
"""CPU unit tests for distillation losses and metrics when a microbatch has no valid response tokens."""

import math
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl.trainer.distillation.losses import (
    compute_distillation_loss_range,
    compute_distillation_loss_reverse_kl_estimator,
    compute_forward_kl_topk,
    distillation_loss,
)
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.metric import Metric
from verl.workers.config import ActorConfig, DistillationLossConfig


def _assert_finite_metrics(metrics: dict) -> None:
    for key, value in metrics.items():
        if isinstance(value, Metric):
            agg = value.aggregate()
            assert math.isfinite(agg), f"{key} aggregated to non-finite {agg}"
        else:
            assert math.isfinite(value), f"{key} is non-finite {value}"


def _make_empty_mask_microbatch(bsz: int = 2, prompt_len: int = 2, resp_len: int = 4) -> tuple[TensorDict, int]:
    total_nnz = bsz * (prompt_len + resp_len)
    data = TensorDict(
        {
            "prompts": torch.zeros((bsz, prompt_len), dtype=torch.long),
            "responses": torch.zeros((bsz, resp_len), dtype=torch.long),
            "attention_mask": torch.ones((bsz, prompt_len + resp_len), dtype=torch.long),
            "response_mask": torch.zeros((bsz, resp_len), dtype=torch.bool),
            "old_log_probs": torch.full((bsz, resp_len), -1.0),
        },
        batch_size=[bsz],
    )
    tu.assign_non_tensor(
        data,
        pad_mode=DatasetPadMode.RIGHT,
        dp_size=1,
        batch_num_tokens=16,
        global_batch_size=bsz,
    )
    return data, total_nnz


def test_compute_distillation_loss_range_empty_mask():
    losses = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    mask = torch.zeros_like(losses, dtype=torch.bool)

    metrics = compute_distillation_loss_range(losses, mask)

    assert metrics["distillation/loss_min"].aggregate() == 0.0
    assert metrics["distillation/loss_max"].aggregate() == 0.0


@pytest.mark.parametrize("loss_mode", ["forward_kl_topk", "forward_kl_topk_tail"])
def test_compute_forward_kl_topk_empty_mask_returns_finite_metrics(loss_mode: str):
    data, total_nnz = _make_empty_mask_microbatch()
    model_output = {
        "distillation_losses": torch.full((total_nnz,), 0.5, requires_grad=True),
        "student_mass": torch.full((total_nnz,), 0.8),
        "teacher_mass": torch.full((total_nnz,), 0.9),
        "overlap_count": torch.full((total_nnz,), 2, dtype=torch.long),
        "overlap_token_advantage": torch.full((total_nnz,), -0.1),
    }
    if loss_mode == "forward_kl_topk_tail":
        model_output["tail_loss"] = torch.full((total_nnz,), 0.05)

    actor_cfg = ActorConfig(strategy="fsdp", rollout_n=1, ppo_micro_batch_size_per_gpu=1)
    loss_cfg_kwargs = {"loss_mode": loss_mode, "topk": 4, "use_policy_gradient": False}
    if loss_mode == "forward_kl_topk_tail":
        loss_cfg_kwargs["log_prob_min_clamp"] = None
    distill_cfg = SimpleNamespace(distillation_loss=DistillationLossConfig(**loss_cfg_kwargs))

    _, metrics = compute_forward_kl_topk(actor_cfg, distill_cfg, model_output, data)

    _assert_finite_metrics(metrics)
    assert metrics["distillation/student_mass"] == 0.0
    assert metrics["distillation/teacher_mass"] == 0.0
    assert metrics["distillation/student_mass_min"].aggregate() == 0.0
    assert metrics["distillation/student_mass_max"].aggregate() == 0.0
    assert metrics["distillation/overlap_ratio"] == 0.0
    if loss_mode == "forward_kl_topk_tail":
        assert metrics["distillation/topk_loss"] == 0.0
        assert metrics["distillation/tail_loss"] == 0.0


@pytest.mark.parametrize(
    ("loss_mode", "use_pg"),
    [("k1", True), ("k2", False)],
)
def test_reverse_kl_estimator_empty_mask_returns_finite_metrics_and_loss(loss_mode: str, use_pg: bool):
    bsz, prompt_len, resp_len = 2, 2, 4
    data, total_nnz = _make_empty_mask_microbatch(bsz=bsz, prompt_len=prompt_len, resp_len=resp_len)
    offsets = torch.tensor([0, prompt_len + resp_len, total_nnz], dtype=torch.long)
    data["teacher_logprobs"] = torch.nested.nested_tensor_from_jagged(
        torch.full((total_nnz, 1), -1.0),
        offsets=offsets,
    )
    log_probs = torch.full((total_nnz,), -1.2, requires_grad=True)
    model_output = {"log_probs": log_probs}

    actor_cfg = ActorConfig(strategy="fsdp", rollout_n=1, ppo_micro_batch_size_per_gpu=1)
    distill_cfg = SimpleNamespace(
        distillation_loss=DistillationLossConfig(loss_mode=loss_mode, use_policy_gradient=use_pg)
    )

    _, est_metrics = compute_distillation_loss_reverse_kl_estimator(actor_cfg, distill_cfg, model_output, data)
    _assert_finite_metrics(est_metrics)
    assert est_metrics["distillation/abs_loss"].aggregate() == 0.0

    loss, metrics = distillation_loss(actor_cfg, distill_cfg, model_output, data)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    _assert_finite_metrics(metrics)
    loss.backward()
    assert log_probs.grad is not None and torch.isfinite(log_probs.grad).all()
