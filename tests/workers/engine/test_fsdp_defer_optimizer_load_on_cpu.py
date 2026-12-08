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
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from verl.workers.config import FSDPEngineConfig
from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine


def _make_stub_engine(
    engine_cls,
    *,
    param_offload: bool,
    optimizer_offload: bool,
    defer_optimizer_load: bool,
    events: list,
):
    engine = object.__new__(engine_cls)
    engine._is_offload_param = param_offload
    engine._is_offload_optimizer = optimizer_offload
    engine.engine_config = SimpleNamespace(defer_optimizer_load=defer_optimizer_load)
    engine.ulysses_parallel_group = None
    engine.mode = None
    engine.optimizer_config = SimpleNamespace(clip_grad=1.0)
    engine.module = torch.nn.Linear(4, 4, bias=False)

    class _StubOptimizer:
        def __init__(self):
            self.fail_on_step = False

        def step(self):
            events.append("optimizer.step")
            if self.fail_on_step:
                raise RuntimeError("boom during step")

        def zero_grad(self, set_to_none=True):
            events.append("optimizer.zero_grad")

    engine.optimizer = _StubOptimizer()

    def _record_to(device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        events.append(("to", device, model, optimizer, grad))

    engine.to = _record_to
    engine.optimizer_zero_grad = lambda: events.append("engine.optimizer_zero_grad")
    return engine


def _install_fake_clip_grad(monkeypatch, engine_cls, grad_norm_value: float, events: list):
    if engine_cls is FSDPTurboEngineWithLMHead:

        def _clip_grad_norm(model, max_norm):
            events.append(("clip_grad_norm", max_norm))
            return grad_norm_value

        clip_mod = types.ModuleType("fsdp_turbo.training.clip_grads")
        clip_mod.clip_grad_norm = _clip_grad_norm
        training_mod = types.ModuleType("fsdp_turbo.training")
        training_mod.clip_grads = clip_mod
        root_mod = types.ModuleType("fsdp_turbo")
        root_mod.training = training_mod
        monkeypatch.setitem(sys.modules, "fsdp_turbo", root_mod)
        monkeypatch.setitem(sys.modules, "fsdp_turbo.training", training_mod)
        monkeypatch.setitem(sys.modules, "fsdp_turbo.training.clip_grads", clip_mod)
    else:

        def _clip_grad_norm(params, max_norm):
            events.append(("clip_grad_norm", max_norm))
            return torch.tensor(grad_norm_value, dtype=torch.float32)

        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _clip_grad_norm)


def test_fsdp_engine_config_defaults_defer_optimizer_load_false():
    assert FSDPEngineConfig().defer_optimizer_load is False


@pytest.mark.parametrize("engine_cls", [FSDPEngine, FSDPTurboEngineWithLMHead])
def test_default_defer_optimizer_load_false_keeps_eager_train_mode_load(monkeypatch, engine_cls):
    events = []
    engine = _make_stub_engine(
        engine_cls,
        param_offload=True,
        optimizer_offload=True,
        defer_optimizer_load=False,
        events=events,
    )
    _install_fake_clip_grad(monkeypatch, engine_cls, 0.5, events)
    fake_device = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))

    with (
        patch.object(transformer_impl, "get_device_name", return_value="cuda"),
        patch.object(transformer_impl, "get_torch_device", return_value=fake_device),
        patch("verl.workers.engine.base.get_device_name", return_value="cuda"),
        patch("verl.workers.engine.fsdp.transformer_impl.get_ulysses_sequence_parallel_group", return_value=None),
        patch("verl.workers.engine.fsdp.transformer_impl.set_ulysses_sequence_parallel_group"),
    ):
        with engine.train_mode():
            events.append("forward_backward")
            grad_norm = engine.optimizer_step()
            assert grad_norm == pytest.approx(0.5)

    assert events == [
        ("to", "cuda", True, True, True),
        "forward_backward",
        ("clip_grad_norm", 1.0),
        "optimizer.step",
        "engine.optimizer_zero_grad",
        ("to", "cpu", True, True, True),
    ]


@pytest.mark.parametrize("engine_cls", [FSDPEngine, FSDPTurboEngineWithLMHead])
def test_defer_optimizer_load_stages_optimizer_only_around_step(monkeypatch, engine_cls):
    events = []
    engine = _make_stub_engine(
        engine_cls,
        param_offload=True,
        optimizer_offload=True,
        defer_optimizer_load=True,
        events=events,
    )
    _install_fake_clip_grad(monkeypatch, engine_cls, 0.5, events)
    fake_device = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))

    with (
        patch.object(transformer_impl, "get_device_name", return_value="cuda"),
        patch.object(transformer_impl, "get_torch_device", return_value=fake_device),
        patch("verl.workers.engine.base.get_device_name", return_value="cuda"),
        patch("verl.workers.engine.fsdp.transformer_impl.get_ulysses_sequence_parallel_group", return_value=None),
        patch("verl.workers.engine.fsdp.transformer_impl.set_ulysses_sequence_parallel_group"),
    ):
        for step in range(2):
            events.append(f"step_{step}_begin")
            with engine.train_mode():
                events.append("forward_backward")
                grad_norm = engine.optimizer_step()
                assert grad_norm == pytest.approx(0.5)

    expected_one_step = [
        ("to", "cuda", True, False, True),
        "forward_backward",
        ("clip_grad_norm", 1.0),
        "empty_cache",
        ("to", "cuda", False, True, False),
        "optimizer.step",
        ("to", "cpu", False, True, False),
        "empty_cache",
        "engine.optimizer_zero_grad",
        ("to", "cpu", True, True, True),
    ]
    assert events == ["step_0_begin", *expected_one_step, "step_1_begin", *expected_one_step]


def test_train_mode_skips_device_transfer_when_only_optimizer_offload_enabled():
    events = []
    engine = _make_stub_engine(
        FSDPEngine,
        param_offload=False,
        optimizer_offload=True,
        defer_optimizer_load=True,
        events=events,
    )

    with (
        patch.object(transformer_impl, "get_device_name", return_value="cuda"),
        patch("verl.workers.engine.base.get_device_name", return_value="cuda"),
        patch("verl.workers.engine.fsdp.transformer_impl.get_ulysses_sequence_parallel_group", return_value=None),
        patch("verl.workers.engine.fsdp.transformer_impl.set_ulysses_sequence_parallel_group"),
    ):
        with engine.train_mode():
            events.append("forward_backward")

    assert events == [
        "forward_backward",
        "engine.optimizer_zero_grad",
        ("to", "cpu", False, True, False),
    ]


@pytest.mark.parametrize("engine_cls", [FSDPEngine, FSDPTurboEngineWithLMHead])
def test_optimizer_step_skips_staging_on_nonfinite_grad_norm(monkeypatch, engine_cls):
    events = []
    engine = _make_stub_engine(
        engine_cls,
        param_offload=True,
        optimizer_offload=True,
        defer_optimizer_load=True,
        events=events,
    )
    _install_fake_clip_grad(monkeypatch, engine_cls, float("nan"), events)
    fake_device = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))

    with (
        patch.object(transformer_impl, "get_device_name", return_value="cuda"),
        patch.object(transformer_impl, "get_torch_device", return_value=fake_device),
    ):
        grad_norm = engine.optimizer_step()

    assert grad_norm != grad_norm  # NaN
    assert events == [("clip_grad_norm", 1.0), "optimizer.zero_grad"]


@pytest.mark.parametrize("engine_cls", [FSDPEngine, FSDPTurboEngineWithLMHead])
def test_optimizer_step_stages_around_grad_scaler(monkeypatch, engine_cls):
    events = []
    engine = _make_stub_engine(
        engine_cls,
        param_offload=True,
        optimizer_offload=True,
        defer_optimizer_load=True,
        events=events,
    )
    engine.scaler = SimpleNamespace(
        unscale_=lambda opt: events.append("scaler.unscale_"),
        step=lambda opt: events.append("scaler.step"),
        update=lambda: events.append("scaler.update"),
    )
    _install_fake_clip_grad(monkeypatch, engine_cls, float("inf"), events)
    fake_device = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))

    with (
        patch.object(torch, "isfinite", side_effect=AssertionError("torch.isfinite should not be called with scaler")),
        patch.object(transformer_impl, "get_device_name", return_value="cuda"),
        patch.object(transformer_impl, "get_torch_device", return_value=fake_device),
    ):
        engine.optimizer_step()

    assert events == [
        "scaler.unscale_",
        ("clip_grad_norm", 1.0),
        "empty_cache",
        ("to", "cuda", False, True, False),
        "scaler.step",
        "scaler.update",
        ("to", "cpu", False, True, False),
        "empty_cache",
    ]


def test_optimizer_step_offloads_in_finally_on_exception(monkeypatch):
    events = []
    engine = _make_stub_engine(
        FSDPEngine,
        param_offload=True,
        optimizer_offload=True,
        defer_optimizer_load=True,
        events=events,
    )
    engine.optimizer.fail_on_step = True
    _install_fake_clip_grad(monkeypatch, FSDPEngine, 0.25, events)
    fake_device = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))

    with (
        patch.object(transformer_impl, "get_device_name", return_value="cuda"),
        patch.object(transformer_impl, "get_torch_device", return_value=fake_device),
        pytest.raises(RuntimeError, match="boom during step"),
    ):
        engine.optimizer_step()

    assert events == [
        ("clip_grad_norm", 1.0),
        "empty_cache",
        ("to", "cuda", False, True, False),
        "optimizer.step",
        ("to", "cpu", False, True, False),
        "empty_cache",
    ]


def test_defer_optimizer_load_noop_when_optimizer_offload_disabled(monkeypatch):
    events = []
    engine = _make_stub_engine(
        FSDPEngine,
        param_offload=False,
        optimizer_offload=False,
        defer_optimizer_load=True,
        events=events,
    )
    _install_fake_clip_grad(monkeypatch, FSDPEngine, 0.75, events)
    fake_device = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))

    with (
        patch.object(transformer_impl, "get_device_name", return_value="cuda"),
        patch.object(transformer_impl, "get_torch_device", return_value=fake_device),
    ):
        grad_norm = engine.optimizer_step()

    assert grad_norm == pytest.approx(0.75)
    assert events == [("clip_grad_norm", 1.0), "optimizer.step"]


@pytest.mark.parametrize("engine_cls", [FSDPEngine, FSDPTurboEngineWithLMHead])
@pytest.mark.parametrize("defer_optimizer_load", [False, True])
@pytest.mark.parametrize("grad_norm_value", [0.5, float("nan")])
def test_optimizer_step_checks_isfinite_once_without_scaler(
    monkeypatch, engine_cls, defer_optimizer_load, grad_norm_value
):
    events = []
    engine = _make_stub_engine(
        engine_cls,
        param_offload=True,
        optimizer_offload=True,
        defer_optimizer_load=defer_optimizer_load,
        events=events,
    )
    _install_fake_clip_grad(monkeypatch, engine_cls, grad_norm_value, events)
    fake_device = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))

    orig_isfinite = torch.isfinite
    isfinite_calls = 0

    def _counting_isfinite(t):
        nonlocal isfinite_calls
        isfinite_calls += 1
        return orig_isfinite(t)

    with (
        patch.object(torch, "isfinite", side_effect=_counting_isfinite),
        patch.object(transformer_impl, "get_device_name", return_value="cuda"),
        patch.object(transformer_impl, "get_torch_device", return_value=fake_device),
    ):
        engine.optimizer_step()

    assert isfinite_calls == 1
    if grad_norm_value == 0.5:
        assert "optimizer.step" in events
        assert "optimizer.zero_grad" not in events
    else:
        assert "optimizer.zero_grad" in events
        assert "optimizer.step" not in events


def test_optimizer_step_tolerates_missing_offload_attr_on_subclass(monkeypatch):
    events = []
    engine = object.__new__(FSDPEngine)
    engine.optimizer_config = SimpleNamespace(clip_grad=1.0)
    engine.module = torch.nn.Linear(4, 4, bias=False)
    engine.optimizer = SimpleNamespace(
        step=lambda: events.append("optimizer.step"),
        zero_grad=lambda set_to_none=True: events.append("optimizer.zero_grad"),
    )
    _install_fake_clip_grad(monkeypatch, FSDPEngine, 0.5, events)

    grad_norm = engine.optimizer_step()
    assert grad_norm == pytest.approx(0.5)
    assert events == [("clip_grad_norm", 1.0), "optimizer.step"]
