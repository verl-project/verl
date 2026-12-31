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

import sys
from types import SimpleNamespace

import torch

from verl.workers.config import FSDPOptimizerConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine


def _build_optimizer(module, rank=0, **optim):
    engine = object.__new__(FSDPEngine)
    engine.rank = rank
    engine.optimizer_config = FSDPOptimizerConfig(lr=1e-6, **optim)
    return engine._build_optimizer(module)


def test_adamw_on_bf16_parameters_loses_the_step_and_warns(caplog):
    module = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)
    torch.nn.init.constant_(module.weight, 0.02)
    before = module.weight.detach().clone()

    optimizer = _build_optimizer(module)
    for _ in range(100):
        module.weight.grad = torch.ones_like(module.weight)
        optimizer.step()

    assert torch.equal(module.weight, before)
    assert "stored in bf16" in caplog.text and "model_dtype=fp32" in caplog.text


def test_warning_names_the_learning_rate_of_the_optimizer(caplog):
    _build_optimizer(torch.nn.Linear(4, 4).to(torch.bfloat16), override_optimizer_config={"lr": 2.5e-4})
    assert "lr=0.00025 is rounded away on every weight above 0.128." in caplog.text


def test_only_rank_zero_warns(caplog):
    _build_optimizer(torch.nn.Linear(4, 4).to(torch.bfloat16), rank=1)
    assert not caplog.records


def test_fp32_adapter_on_a_frozen_bf16_base_does_not_warn(caplog):
    base = torch.nn.Linear(4, 4).to(torch.bfloat16).requires_grad_(False)
    _build_optimizer(torch.nn.Sequential(base, torch.nn.Linear(4, 4)))
    assert not caplog.records


def test_optimizer_outside_torch_optim_does_not_warn(caplog, monkeypatch):
    # torchao is not a dependency; its _AdamW rounds bf16 updates stochastically, so they are not lost.
    monkeypatch.setitem(sys.modules, "torchao.optim", SimpleNamespace(_AdamW=lambda params, **kwargs: kwargs))
    _build_optimizer(
        torch.nn.Linear(4, 4).to(torch.bfloat16),
        optimizer_impl="torchao.optim",
        optimizer="_AdamW",
        override_optimizer_config={"bf16_stochastic_round": True},
    )
    assert not caplog.records
