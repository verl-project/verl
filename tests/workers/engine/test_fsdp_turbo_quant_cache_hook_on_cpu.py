# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""CPU tests for the FSDP-Turbo optimizer-step quantization cache hook."""

import sys
import types
from types import SimpleNamespace

from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead


class _Optimizer:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1


def _install_cache(monkeypatch, *, hook=None, clear=None):
    cache_mod = types.ModuleType("fsdp_turbo.quantization.cache")
    if hook is not None:
        cache_mod.hook_optimizer_step = hook
    if clear is not None:
        cache_mod.clear_weight_cache = clear
    quant_mod = types.ModuleType("fsdp_turbo.quantization")
    quant_mod.cache = cache_mod
    turbo_mod = types.ModuleType("fsdp_turbo")
    turbo_mod.quantization = quant_mod
    monkeypatch.setitem(sys.modules, "fsdp_turbo", turbo_mod)
    monkeypatch.setitem(sys.modules, "fsdp_turbo.quantization", quant_mod)
    monkeypatch.setitem(sys.modules, "fsdp_turbo.quantization.cache", cache_mod)
    return cache_mod


def _engine(monkeypatch, *, turbo_config, base_optimizer):
    def _base_build_optimizer(self, module):
        return base_optimizer

    monkeypatch.setattr(transformer_impl.FSDPEngine, "_build_optimizer", _base_build_optimizer)
    engine = object.__new__(FSDPTurboEngineWithLMHead)
    engine.engine_config = SimpleNamespace(turbo_config=turbo_config)
    return engine


def test_build_optimizer_attaches_hook_only_when_quantized(monkeypatch):
    calls = []
    cache_mod = _install_cache(monkeypatch, hook=lambda model, optimizer: calls.append((model, optimizer)))
    optimizer = _Optimizer()
    engine = _engine(
        monkeypatch,
        turbo_config={"quantization": {"quantization_plan": {"quant_recipe": "mxfp8"}}},
        base_optimizer=optimizer,
    )
    module = object()
    assert engine._build_optimizer(module) is optimizer
    assert calls == [(module, optimizer)]
    assert cache_mod is sys.modules["fsdp_turbo.quantization.cache"]


def test_build_optimizer_skips_hook_without_quantization(monkeypatch):
    calls = []
    _install_cache(monkeypatch, hook=lambda model, optimizer: calls.append((model, optimizer)))
    optimizer = _Optimizer()
    engine = _engine(monkeypatch, turbo_config={}, base_optimizer=optimizer)
    module = object()
    assert engine._build_optimizer(module) is optimizer
    assert calls == []
    assert "step" not in optimizer.__dict__


def test_build_optimizer_skips_hook_with_null_recipe(monkeypatch):
    calls = []
    _install_cache(monkeypatch, hook=lambda model, optimizer: calls.append((model, optimizer)))
    optimizer = _Optimizer()
    engine = _engine(
        monkeypatch,
        turbo_config={"quantization": {"quantization_plan": {"quant_recipe": None, "converters": ["quantize.moe.mx"]}}},
        base_optimizer=optimizer,
    )
    assert engine._build_optimizer(object()) is optimizer
    assert calls == []


def test_build_optimizer_survives_missing_cache_hook(monkeypatch):
    _install_cache(monkeypatch)
    optimizer = _Optimizer()
    engine = _engine(
        monkeypatch,
        turbo_config={"quantization": {"quantization_plan": {"quant_recipe": "mxfp8"}}},
        base_optimizer=optimizer,
    )
    assert engine._build_optimizer(object()) is optimizer


def test_build_optimizer_survives_missing_quantization_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "fsdp_turbo", None)
    monkeypatch.setitem(sys.modules, "fsdp_turbo.quantization", None)
    monkeypatch.setitem(sys.modules, "fsdp_turbo.quantization.cache", None)
    optimizer = _Optimizer()
    engine = _engine(
        monkeypatch,
        turbo_config={"quantization": {"quantization_plan": {"quant_recipe": "mxfp8"}}},
        base_optimizer=optimizer,
    )
    assert engine._build_optimizer(object()) is optimizer


def test_second_optimizer_still_clears_cache_after_global_hook_guard(monkeypatch):
    cleared = []

    def hook(_model, optimizer):
        # Mimic FSDP-Turbo's module-global guard: only the first optimizer is wrapped.
        if optimizer.__dict__.get("_hooked_once"):
            return
        original_step = optimizer.step

        def wrapped_step():
            cleared.append("hook")
            return original_step()

        optimizer.__dict__["step"] = wrapped_step
        optimizer.__dict__["_hooked_once"] = True

    _install_cache(monkeypatch, hook=hook, clear=lambda: cleared.append("clear"))
    config = {"quantization": {"quantization_plan": {"quant_recipe": "mxfp8"}}}
    first = _Optimizer()
    second = _Optimizer()
    engine = _engine(monkeypatch, turbo_config=config, base_optimizer=first)
    engine._build_optimizer(object())
    engine = _engine(monkeypatch, turbo_config=config, base_optimizer=second)
    engine._build_optimizer(object())
    first.step()
    second.step()
    assert first.steps == 1
    assert second.steps == 1
    assert cleared == ["hook", "clear"]
