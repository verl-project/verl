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


import os
from types import SimpleNamespace

import pytest
import torch

from verl.trainer.distillation import is_fused_teacher_enabled
from verl.workers.config.distillation import DistillationTrainerParallelismConfig
from verl.workers.engine_workers import FusedTeacherWorker, _tokenizers_share_token_ids


@pytest.fixture
def actor():
    return SimpleNamespace(
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=2,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=None,
        virtual_pipeline_model_parallel_size=None,
    )


def test_lite_layouts_inherit_without_mutating_actor(actor):
    dense = DistillationTrainerParallelismConfig(tensor_model_parallel_size=4)
    moe = DistillationTrainerParallelismConfig(tensor_model_parallel_size=8, expert_model_parallel_size=8)
    assert dense.resolve_lite(actor, 16) == dict(tp=4, pp=2, cp=1, ep=1, etp=1, vpp=1)
    assert moe.resolve_lite(actor, 16) == dict(tp=8, pp=2, cp=1, ep=8, etp=1, vpp=1)
    assert actor.tensor_model_parallel_size == 2 and actor.expert_tensor_parallel_size is None


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"context_parallel_size": 3}, "TP[*]PP[*]CP"),
        ({"expert_tensor_parallel_size": 2, "expert_model_parallel_size": 8}, "ETP[*]EP[*]PP"),
        ({"virtual_pipeline_model_parallel_size": 2}, "VPP"),
        ({"tensor_model_parallel_size": False}, "positive integer"),
    ],
)
def test_invalid_teacher_layout(actor, overrides, match):
    with pytest.raises(ValueError, match=match):
        DistillationTrainerParallelismConfig(**overrides).resolve_lite(actor, 16)


def test_failed_teacher_init_restores_actor_rng(monkeypatch):
    teacher = FusedTeacherWorker.__new__(FusedTeacherWorker)

    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.delenv("NVTE_FUSED_ATTN", raising=False)

    def fail_setup():
        os.environ.update(NVTE_FLASH_ATTN="1", NVTE_FUSED_ATTN="0")
        torch.rand(5)
        raise RuntimeError("missing checkpoint")

    monkeypatch.setattr(teacher, "_training_config", fail_setup)
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="missing checkpoint"):
        teacher.init_model()
    assert torch.equal(torch.get_rng_state(), before)

    assert os.environ["NVTE_FLASH_ATTN"] == "0"
    assert "NVTE_FUSED_ATTN" not in os.environ


def test_trainer_teacher_requires_enabled_distillation():
    assert not is_fused_teacher_enabled(None)
    assert not is_fused_teacher_enabled(SimpleNamespace(enabled=True))
    assert not is_fused_teacher_enabled(SimpleNamespace(enabled=False, teacher_execution="trainer"))
    assert is_fused_teacher_enabled(SimpleNamespace(enabled=True, teacher_execution="trainer"))


def test_teacher_requires_matching_token_ids():
    student = SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1}, eos_token_id=0)
    teacher = SimpleNamespace(get_vocab=student.get_vocab, eos_token_id=0)
    assert _tokenizers_share_token_ids(student, teacher)
    teacher.eos_token_id = 1
    assert not _tokenizers_share_token_ids(student, teacher)
    teacher.eos_token_id = 0
    teacher.get_vocab = lambda: {"a": 1, "b": 0}
    assert not _tokenizers_share_token_ids(student, teacher)


def test_teacher_forward_restores_actor_rng():
    teacher = FusedTeacherWorker.__new__(FusedTeacherWorker)

    def infer_batch(data):
        torch.rand(5)
        return data

    teacher.teacher = SimpleNamespace(infer_batch=infer_batch)
    before = torch.get_rng_state()
    assert teacher.compute_teacher_log_prob(data="tokens") == "tokens"
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize("padding", [False, True])
def test_single_response_token_and_padding_only_rank(padding):
    from tensordict import TensorDict

    from verl.trainer.distillation.losses import (
        compute_distillation_loss_range,
        compute_distillation_loss_reverse_kl_estimator,
    )
    from verl.utils.logger.metric import Metric

    data = TensorDict(
        {
            "prompts": torch.tensor([[1]]),
            "responses": torch.tensor([[2]]),
            "attention_mask": torch.ones(1, 2, dtype=torch.long),
            "response_mask": torch.tensor([[not padding]]),
            "teacher_logprobs": torch.nested.as_nested_tensor([torch.full((2, 1), -2.0)], layout=torch.jagged),
        },
        batch_size=[1],
    )
    loss, metrics = compute_distillation_loss_reverse_kl_estimator(
        None,
        SimpleNamespace(distillation_loss=SimpleNamespace(loss_mode="k1")),
        {"log_probs": torch.tensor([-1.0, 0.0])},
        data,
    )
    torch.testing.assert_close(loss, torch.ones(1, 1))
    metrics.update(compute_distillation_loss_range(loss, data["response_mask"]))
    for metric in metrics.values():
        assert metric.aggregate() == (0 if padding else 1)
        if padding:
            other = metric.init_list()
            other.append(3.0)
            assert Metric.aggregate_dp([metric, other]) == 3.0
