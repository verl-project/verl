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
"""What the VeOmni engine hands to VeOmni's ``build_optimizer`` and ``build_lr_scheduler``.

The VeOmni builders are patched to test argument mapping. LoGRA uses verl's
optimizer directly. ``veomni.*`` is stubbed as in
``test_router_replay_engine_helpers_on_cpu.py`` when VeOmni is not installed.
"""

import math
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

for _mod in (
    "veomni",
    "veomni.arguments",
    "veomni.distributed",
    "veomni.distributed.offloading",
    "veomni.distributed.torch_parallelize",
    "veomni.models",
    "veomni.models.auto",
    "veomni.models.checkpoint",
    "veomni.optim",
    "veomni.utils",
    "veomni.utils.moe_router_replay",
    "veomni.utils.seqlen_pos_transform_utils",
):
    sys.modules.setdefault(_mod, MagicMock())

from verl.workers.config import LoGRAConfig, VeOmniEngineConfig, VeOmniOptimizerConfig  # noqa: E402
from verl.workers.engine.veomni import transformer_impl  # noqa: E402
from verl.workers.engine.veomni.logra import LoGRALinear  # noqa: E402
from verl.workers.engine.veomni.transformer_impl import VeOmniEngine  # noqa: E402


@dataclass
class _VeOmniOptimizerArguments:
    """Stand-in for ``veomni.arguments.OptimizerConfig`` (veomni>=0.1.14 field set)."""

    type: str = "adamw"
    state_offload: str = "none"
    state_offload_device_memory_fraction: float = 0.8
    state_offload_pin_memory: bool = True


@dataclass
class _OldVeOmniOptimizerArguments:
    """``veomni.arguments.OptimizerConfig`` before state offload existed (veomni<=0.1.13)."""

    type: str = "adamw"


def _engine(optim_config, optimizer_offload=False, enable_fsdp_offload=False):
    engine = VeOmniEngine.__new__(VeOmniEngine)
    engine.optimizer_config = optim_config
    engine.engine_config = SimpleNamespace(optimizer_offload=optimizer_offload, enable_fsdp_offload=enable_fsdp_offload)
    engine.data_parallel_mode = "fsdp2"
    return engine


def _build_optimizer_kwargs(engine, veomni_arguments=_VeOmniOptimizerArguments):
    module = SimpleNamespace()  # no get_optimizer_pre_hook
    with (
        patch.object(transformer_impl, "build_optimizer") as build_optimizer,
        patch.object(sys.modules["veomni.arguments"], "OptimizerConfig", veomni_arguments, create=True),
    ):
        engine._build_optimizer(module)
    return build_optimizer.call_args.kwargs


def test_adamw_is_fused_by_default():
    kwargs = _build_optimizer_kwargs(_engine(VeOmniOptimizerConfig(lr=1e-5)))
    assert kwargs["optimizer_type"] == "adamw"
    assert kwargs["fused"] is True
    assert "optimizer_config" not in kwargs


def test_override_can_turn_fused_off():
    config = VeOmniOptimizerConfig(lr=1e-5, override_optimizer_config={"fused": False})
    assert _build_optimizer_kwargs(_engine(config))["fused"] is False


def test_state_offload_reaches_veomni():
    config = VeOmniOptimizerConfig(
        lr=1e-5, state_offload="cpu", state_offload_device_memory_fraction=0.25, state_offload_pin_memory=False
    )
    veomni_config = _build_optimizer_kwargs(_engine(config))["optimizer_config"]
    assert veomni_config.type == "adamw"
    assert veomni_config.state_offload == "cpu"
    assert veomni_config.state_offload_device_memory_fraction == 0.25
    assert veomni_config.state_offload_pin_memory is False


@pytest.mark.parametrize(
    "state_offload, override, warns",
    [
        ("cpu", {"fused": False}, True),
        ("cpu", {"fused": True}, True),
        ("cpu", {}, False),  # the default fused=True alone does not warn
        ("none", {"fused": False}, False),
    ],
)
def test_warns_that_fused_is_ignored_with_state_offload(state_offload, override, warns):
    config = VeOmniOptimizerConfig(lr=1e-5, state_offload=state_offload, override_optimizer_config=override)
    with patch.object(transformer_impl.logger, "warning") as warning:
        _build_optimizer_kwargs(_engine(config))
    assert warning.called is warns


def test_state_offload_needs_a_veomni_that_has_it():
    config = VeOmniOptimizerConfig(lr=1e-5, state_offload="cpu")
    with pytest.raises(ValueError, match="veomni>=0.1.14"):
        _build_optimizer_kwargs(_engine(config), veomni_arguments=_OldVeOmniOptimizerArguments)


@pytest.mark.parametrize("flag", ["optimizer_offload", "enable_fsdp_offload"])
def test_state_offload_rejects_other_optimizer_offload(flag):
    config = VeOmniOptimizerConfig(lr=1e-5, state_offload="cpu")
    with pytest.raises(ValueError, match=flag):
        _build_optimizer_kwargs(_engine(config, **{flag: True}))


@pytest.mark.parametrize(
    "config_kwargs",
    [
        {"optimizer": "muon"},
        # the effective optimizer type, after override_optimizer_config is merged in, is what counts
        {"override_optimizer_config": {"optimizer_type": "muon"}},
    ],
)
def test_state_offload_is_adamw_only(config_kwargs):
    config = VeOmniOptimizerConfig(lr=1e-5, state_offload="cpu", **config_kwargs)
    with pytest.raises(ValueError, match="only supported with AdamW"):
        _build_optimizer_kwargs(_engine(config))


def _warmup_ratio(lr_warmup_steps, total_steps, lr_warmup_steps_ratio=0.0):
    config = VeOmniOptimizerConfig(
        lr=1e-5,
        lr_warmup_steps=lr_warmup_steps,
        lr_warmup_steps_ratio=lr_warmup_steps_ratio,
        total_training_steps=total_steps,
    )
    with patch.object(transformer_impl, "build_lr_scheduler") as build_lr_scheduler:
        _engine(config)._build_lr_scheduler(optimizer=MagicMock())
    return build_lr_scheduler.call_args.kwargs["lr_warmup_ratio"]


@pytest.mark.parametrize("warmup, total", [(3, 7), (1, 3), (10, 100), (5, 7), (7, 7), (9, 7), (1, 1000003)])
def test_lr_warmup_steps_become_the_same_number_of_veomni_steps(warmup, total):
    ratio = _warmup_ratio(warmup, total)
    # VeOmni's build_lr_scheduler computes int(train_steps * lr_warmup_ratio).
    assert int(total * ratio) == min(warmup, total)


@pytest.mark.parametrize("warmup", [None, -1, 0])
def test_ratio_is_used_without_lr_warmup_steps(warmup):
    assert _warmup_ratio(warmup, 100, lr_warmup_steps_ratio=0.1) == 0.1


@pytest.mark.parametrize("optimizer,forward_only", [("adamw", False), ("logra", True)])
def test_logra_skipped_for_default_optimizer_and_inference(optimizer, forward_only):
    engine = _engine(VeOmniOptimizerConfig(optimizer=optimizer))
    engine.engine_config = VeOmniEngineConfig(forward_only=forward_only)
    model = nn.Sequential(nn.Linear(8, 6))
    engine._prepare_logra(model)
    assert type(model[0]) is nn.Linear


def test_logra_optimizer_step_skips_nonfinite_gradients():
    engine = _engine(VeOmniOptimizerConfig(optimizer="logra", logra=LoGRAConfig(rank=2), weight_decay=0.0))
    engine.engine_config = VeOmniEngineConfig(mixed_precision=True)
    engine.model_config = SimpleNamespace(lora_rank=0, model_type="language_model")
    engine.rank = 0
    model = nn.Sequential(nn.Linear(8, 6, bias=False))
    model.config = SimpleNamespace()
    engine.module = model
    hook = MagicMock(return_value=None)
    model.get_optimizer_pre_hook = MagicMock(return_value=hook)
    engine._prepare_logra(model)
    assert isinstance(model[0], LoGRALinear)
    with patch.object(engine, "get_data_parallel_group", return_value=None):
        engine.optimizer = engine._build_optimizer(model)

    weight = model[0].weight
    before = weight.detach().clone()
    model(torch.ones(2, 8)).sum().backward()
    assert weight.grad is None
    assert engine.optimizer_step() > 0
    assert not torch.equal(weight, before)
    engine.optimizer_zero_grad()
    before = weight.detach().clone()
    model(torch.full((2, 8), float("inf"))).sum().backward()
    assert not math.isfinite(engine.optimizer_step())
    torch.testing.assert_close(weight, before, rtol=0, atol=0)
    hook.assert_called_once()
