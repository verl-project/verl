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
"""Check optimizer selection at the FSDP boundary without requiring a CUDA device."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig
from verl.workers.engine.fsdp import transformer_impl as fsdp


def _engine(optim=None, **kwargs):
    engine = object.__new__(fsdp.FSDPEngine)
    engine.engine_config = FSDPEngineConfig(**kwargs)
    engine.optimizer_config = optim or FSDPOptimizerConfig(lr=1e-6)
    engine.scaler = None
    return engine


def _selected_config(engine, vendor="nvidia", device="cuda", dtype=torch.float32, deterministic=False):
    # Use metadata for the CUDA selection test. Do not construct fake accelerator optimizers.
    params = [
        SimpleNamespace(device=torch.device("cuda"), dtype=torch.float32),
        SimpleNamespace(device=torch.device(device), dtype=dtype),
    ]
    module = SimpleNamespace(parameters=lambda: iter(params))
    with (
        patch.object(fsdp, "get_vendor", return_value=vendor),
        patch.object(torch, "are_deterministic_algorithms_enabled", return_value=deterministic),
        patch("verl.workers.config.optimizer.build_optimizer") as build,
    ):
        engine._build_optimizer(module)
    parameters, config = build.call_args.args
    assert list(parameters) == params
    return config


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
def test_default_adamw_selects_fusion_without_mutating_config(strategy):
    engine = _engine(strategy=strategy)
    chosen = _selected_config(engine)
    assert chosen.override_optimizer_config == {"fused": True}
    assert chosen.lr == engine.optimizer_config.lr
    assert engine.optimizer_config.override_optimizer_config is None


@pytest.mark.parametrize(
    "overrides",
    [{"foreach": True}, {"foreach": False}, {"fused": False}, {"fused": True}, {"differentiable": True}, {"eps": 1e-7}],
)
def test_explicit_optimizer_options_win(overrides):
    config = FSDPOptimizerConfig(override_optimizer_config=overrides)
    assert _selected_config(_engine(config)) is config


@pytest.mark.parametrize(
    "engine_kwargs",
    [
        {"strategy": "fsdp_turbo"},
        {"full_determinism": True},
        {"batch_invariant": True},
        {"optimizer_offload": True},
        {"param_offload": True},
        {"offload_policy": True},
    ],
)
def test_special_engine_modes_keep_existing_optimizer(engine_kwargs):
    engine = _engine(**engine_kwargs)
    assert _selected_config(engine) is engine.optimizer_config


def test_skip_unsupported_optimizers_and_parameters():
    for config in (FSDPOptimizerConfig(optimizer="Adam"), FSDPOptimizerConfig(optimizer_impl="other.optim")):
        assert _selected_config(_engine(config)) is config
    engine = _engine()
    assert _selected_config(engine, vendor="amd") is engine.optimizer_config
    assert _selected_config(engine, device="cpu") is engine.optimizer_config
    assert _selected_config(engine, dtype=torch.bfloat16) is engine.optimizer_config
    assert _selected_config(engine, deterministic=True) is engine.optimizer_config
    engine.scaler = object()
    assert _selected_config(engine) is engine.optimizer_config


@pytest.mark.parametrize("saved_fused", [True, None])
def test_adamw_resume_respects_saved_parameter_group(saved_fused):
    """Resume either optimizer with the opposite construction default and compare the next update."""
    model = torch.nn.Linear(8, 2)
    fused_config = FSDPOptimizerConfig(override_optimizer_config={"fused": True})
    source = _engine(fused_config if saved_fused else None)._build_optimizer(model)
    assert source.param_groups[0]["fused"] is saved_fused
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    source.step()

    resumed = torch.nn.Linear(8, 2)
    resumed.load_state_dict(model.state_dict())
    target = _engine(None if saved_fused else fused_config)._build_optimizer(resumed)
    target.load_state_dict(deepcopy(source.state_dict()))
    assert target.param_groups[0]["fused"] is saved_fused
    for p, q in zip(model.parameters(), resumed.parameters(), strict=True):
        p.grad = q.grad = torch.full_like(p, -0.5)
    source.step()
    target.step()
    for p, q in zip(model.parameters(), resumed.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
        torch.testing.assert_close(source.state[p], target.state[q], atol=0, rtol=0)
