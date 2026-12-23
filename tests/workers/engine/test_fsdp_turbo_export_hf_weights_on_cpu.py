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

import pytest
import torch

from verl.workers.engine.fsdp import fsdp_turbo_impl, transformer_impl
from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead


def _make_engine(turbo=None, quantizer=None):
    engine = object.__new__(FSDPTurboEngineWithLMHead)
    engine._turbo = turbo
    engine._rollout_weight_quantizer = quantizer
    engine._is_lora = False
    return engine


def test_get_per_tensor_param_delegates_to_turbo_export_hf_weights_lazily(monkeypatch):
    consumed = []

    def _raw_stream():
        for idx, (name, tensor) in enumerate(
            [
                ("model.layers.0.moe.gate_up_proj", torch.tensor([[1.0, 2.0], [3.0, 4.0]])),
                ("model.norm.weight", torch.tensor([5.0, 6.0])),
            ]
        ):
            consumed.append(idx)
            yield name, tensor

    class _StubTurbo:
        def export_hf_weights(self, weights):
            for name, tensor in weights:
                if name.endswith(".gate_up_proj"):
                    prefix = name[: -len(".gate_up_proj")]
                    gate, up = tensor.chunk(2, dim=0)
                    yield f"{prefix}.gate_proj.weight", gate.contiguous()
                    yield f"{prefix}.up_proj.weight", up.contiguous()
                else:
                    yield name, tensor

    monkeypatch.setattr(
        transformer_impl.FSDPEngineWithLMHead,
        "_get_per_tensor_param",
        lambda self, layered_summon=False, base_sync_done=False, **kw: (_raw_stream(), None),
    )

    engine = _make_engine(turbo=_StubTurbo())
    weights, peft_config = engine.get_per_tensor_param()
    assert peft_config is None
    assert not consumed

    first_name, first_tensor = next(weights)
    assert first_name == "model.layers.0.moe.gate_proj.weight"
    assert torch.equal(first_tensor, torch.tensor([[1.0, 2.0]]))
    assert consumed == [0]

    rest = dict(weights)
    assert set(rest) == {"model.layers.0.moe.up_proj.weight", "model.norm.weight"}
    assert torch.equal(rest["model.layers.0.moe.up_proj.weight"], torch.tensor([[3.0, 4.0]]))
    assert torch.equal(rest["model.norm.weight"], torch.tensor([5.0, 6.0]))


def test_export_hf_weights_runs_before_rollout_quantizer_and_for_hf_ckpt_export(monkeypatch):
    order = []

    class _StubTurbo:
        def export_hf_weights(self, weights):
            for name, tensor in weights:
                order.append(("export", name))
                yield f"hf.{name}", tensor

    def _quantizer(weights):
        for name, tensor in weights:
            order.append(("quantize", name))
            yield f"q.{name}", tensor

    monkeypatch.setattr(
        transformer_impl.FSDPEngineWithLMHead,
        "_get_per_tensor_param",
        lambda self, layered_summon=False, base_sync_done=False, **kw: (iter([("w", torch.ones(2))]), None),
    )

    engine = _make_engine(turbo=_StubTurbo(), quantizer=_quantizer)
    rollout_weights, _ = engine.get_per_tensor_param()
    assert [name for name, _ in rollout_weights] == ["q.hf.w"]
    assert order == [("export", "w"), ("quantize", "hf.w")]

    order.clear()
    ckpt_weights, _ = engine._get_hf_export_per_tensor_param()
    assert [name for name, _ in ckpt_weights] == ["hf.w"]
    assert order == [("export", "w")]


@pytest.mark.parametrize(("base_sync_done", "expect_export"), [(False, True), (True, False)])
def test_lora_sync_exports_only_when_base_sync_not_done(monkeypatch, base_sync_done, expect_export):
    called = []

    class _StubTurbo:
        def export_hf_weights(self, weights):
            called.append(True)
            return ((f"hf.{name}", tensor) for name, tensor in weights)

    monkeypatch.setattr(
        transformer_impl.FSDPEngineWithLMHead,
        "_get_per_tensor_param",
        lambda self, layered_summon=False, base_sync_done=False, **kw: (
            iter([("w", torch.ones(1))]),
            {"r": 8},
        ),
    )

    engine = _make_engine(turbo=_StubTurbo())
    engine._is_lora = True
    engine.module = SimpleNamespace(
        peft_config={"default": {}}, iter_hf_weights=lambda **kw: pytest.fail("PEFT must use the adapter export path")
    )
    weights, peft_config = engine.get_per_tensor_param(base_sync_done=base_sync_done)
    assert peft_config == {"r": 8}
    names = [name for name, _ in weights]
    assert bool(called) is expect_export
    assert names == (["hf.w"] if expect_export else ["w"])


@pytest.mark.parametrize("turbo", [None, SimpleNamespace(), SimpleNamespace(export_hf_weights="not-callable")])
def test_backward_compat_without_callable_export_hf_weights(monkeypatch, turbo):
    monkeypatch.setattr(
        transformer_impl.FSDPEngineWithLMHead,
        "_get_per_tensor_param",
        lambda self, layered_summon=False, base_sync_done=False, **kw: (iter([("w", torch.ones(1))]), None),
    )

    engine = _make_engine(turbo=turbo)
    weights, peft_config = engine.get_per_tensor_param()
    assert peft_config is None
    assert [name for name, _ in weights] == ["w"]


def test_build_fsdp_module_retains_turbo_instance(monkeypatch):
    created = []

    class _FakeFSDPTurbo:
        def __init__(self, cfg, model):
            self.cfg = cfg
            self.model = model
            created.append(self)

    fake_mod = types.ModuleType("fsdp_turbo.fsdp_turbo")
    fake_mod.FSDPTurbo = _FakeFSDPTurbo
    fake_root = types.ModuleType("fsdp_turbo")
    fake_root.fsdp_turbo = fake_mod
    monkeypatch.setitem(sys.modules, "fsdp_turbo", fake_root)
    monkeypatch.setitem(sys.modules, "fsdp_turbo.fsdp_turbo", fake_mod)
    monkeypatch.setattr(fsdp_turbo_impl, "supports_packed_cu_seqlens", lambda _m: False)
    loads = []
    monkeypatch.setattr(fsdp_turbo_impl, "fsdp2_load_full_state_dict", lambda *args: loads.append(args))

    engine = object.__new__(FSDPTurboEngineWithLMHead)
    engine.fsdp_turbo_config = object()
    engine.engine_config = SimpleNamespace(offload_policy=False, forward_only=False)
    module = torch.nn.Linear(2, 2)

    out = engine._build_fsdp_module(module)
    assert out is module
    assert len(created) == 1
    assert engine._turbo is created[0]
    assert len(loads) == 1
    torch.testing.assert_close(loads[0][1], module.state_dict())


def test_lora_hf_checkpoint_export_delegates_once_to_export_hf_weights(monkeypatch):
    calls = []

    class _StubTurbo:
        def export_hf_weights(self, weights):
            calls.append(True)
            for name, tensor in weights:
                yield f"hf.{name}", tensor

    monkeypatch.setattr(
        transformer_impl.FSDPEngineWithLMHead,
        "_merged_lora_per_tensor_param",
        lambda self: iter([("merged.w", torch.ones(2))]),
    )

    engine = _make_engine(turbo=_StubTurbo())
    engine._is_lora = True
    ckpt_weights, peft_config = engine._get_hf_export_per_tensor_param()
    assert peft_config is None
    assert [name for name, _ in ckpt_weights] == ["hf.merged.w"]
    assert len(calls) == 1


@pytest.mark.parametrize("option", ["use_fused_kernels", "use_liger"])
def test_standard_logits_model_rejects_incompatible_kernels(option):
    engine = _make_engine()
    engine.model_config = SimpleNamespace(use_fused_kernels=False, use_liger=False)
    setattr(engine.model_config, option, True)
    with pytest.raises(ValueError, match="standard logits forward"):
        engine._configure_model_loading(SimpleNamespace(requires_standard_logits=True))


def test_deferred_load_requires_model_support_unless_lora():
    engine = _make_engine()
    shared = SimpleNamespace(hf_config=SimpleNamespace(defer_weight_loading=True))
    engine.model_config = shared
    with pytest.raises(ValueError, match="load_sharded_hf_weights"):
        engine._configure_model_loading(object)

    engine._is_lora = True
    engine._configure_model_loading(object)
    assert not engine._defer_sharded_load
    assert engine.model_config.hf_config.defer_weight_loading is False
    assert shared.hf_config.defer_weight_loading is True


def test_fsdp_turbo_engine_delegates_sharded_load_and_iter_hf_weights(monkeypatch):
    calls = []

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.empty(2, 2, device="meta"))

        def state_dict(self, *args, **kwargs):
            raise AssertionError("Deferred loading must skip state_dict")

        def load_sharded_hf_weights(self, local_path, *, device, cpu_offload):
            calls.append(("load", local_path, device, cpu_offload))

        def iter_hf_weights(self, *, device):
            calls.append(("iter", device))
            yield ("w", torch.zeros(2, 2, dtype=torch.bfloat16))

    class DummyTurbo:
        def __init__(self, cfg, model):
            calls.append(("turbo_init",))
            self.model = model

        def export_hf_weights(self, weights):
            raise AssertionError("The model already exports HF weights")

    fake_mod = types.ModuleType("fsdp_turbo.fsdp_turbo")
    fake_mod.FSDPTurbo = DummyTurbo
    monkeypatch.setitem(sys.modules, "fsdp_turbo.fsdp_turbo", fake_mod)
    monkeypatch.setattr(fsdp_turbo_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(fsdp_turbo_impl, "supports_packed_cu_seqlens", lambda m: True)

    def _forbidden_full_load(*args, **kwargs):
        raise AssertionError("fsdp2_load_full_state_dict must not be called when defer_weight_loading=True")

    monkeypatch.setattr(fsdp_turbo_impl, "fsdp2_load_full_state_dict", _forbidden_full_load)

    engine = _make_engine()
    engine.model_config = SimpleNamespace(
        local_path="/tmp/checkpoint",
        hf_config=SimpleNamespace(defer_weight_loading=True),
    )
    engine.engine_config = SimpleNamespace(offload_policy=False, forward_only=False)
    engine.fsdp_turbo_config = SimpleNamespace(
        distributed=SimpleNamespace(fsdp_plan=SimpleNamespace(cpu_offload=False))
    )
    engine._is_offload_param = True
    engine._is_offload_optimizer = False

    engine._configure_model_loading(DummyModel)
    assert engine.model_config.hf_config.defer_weight_loading is True
    dummy = DummyModel()
    built = engine._build_fsdp_module(dummy)
    assert built is dummy
    engine.module = built
    weights_iter, peft_cfg = engine.get_per_tensor_param()
    assert peft_cfg is None
    exported = list(weights_iter)
    assert len(exported) == 1 and exported[0][0] == "w"
    assert calls == [
        ("turbo_init",),
        ("load", "/tmp/checkpoint", "cpu", True),
        ("iter", "cpu"),
    ]
