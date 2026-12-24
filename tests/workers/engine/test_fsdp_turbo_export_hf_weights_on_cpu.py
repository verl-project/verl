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
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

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


@pytest.mark.parametrize(("head_dtype", "expected"), [(None, torch.bfloat16), ("float32", torch.float32)])
def test_build_fsdp_module_retains_turbo_instance_and_head_dtype(monkeypatch, head_dtype, expected):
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
    plan = SimpleNamespace(output_dtype="bf16")
    engine.fsdp_turbo_config = SimpleNamespace(distributed=SimpleNamespace(fsdp_plan=plan))
    engine.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(head_dtype=head_dtype), override_config={}, use_fused_kernels=False
    )
    engine.engine_config = SimpleNamespace(offload_policy=False, forward_only=False)
    module = torch.nn.Module()
    module.lm_head = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)

    out = engine._build_fsdp_module(module)
    assert out is module
    assert len(created) == 1
    assert engine._turbo is created[0]
    assert len(loads) == 1
    torch.testing.assert_close(loads[0][1], module.state_dict())
    assert out.lm_head(torch.ones(1, 2, dtype=torch.bfloat16)).dtype == expected
    assert plan.output_dtype == (None if expected == torch.float32 else "bf16")


def test_fp32_projection_preserves_custom_head_and_weight():
    class CustomHead(torch.nn.Linear):
        def forward(self, hidden, loss=None):
            if loss is not None:
                return loss(hidden, self.weight)
            return super().forward(hidden), None

    model = torch.nn.Module()
    model.lm_head = CustomHead(4, 8, bias=False, dtype=torch.bfloat16)
    weight = model.lm_head.weight
    fsdp_turbo_impl._enable_fp32_projection(model)

    hidden = torch.randn(2, 4, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, loss = model.lm_head(hidden, loss=None)
        loss_output = model.lm_head(hidden, loss=torch.nn.functional.linear)
    assert loss is None
    assert loss_output.dtype == torch.bfloat16
    torch.testing.assert_close(logits, torch.nn.functional.linear(hidden.float(), weight.float()))
    logits.sum().backward()
    assert weight.grad is not None
    assert model.lm_head.weight is weight
    assert list(model.state_dict()) == ["lm_head.weight"]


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
        engine._init_language_model(SimpleNamespace(requires_standard_logits=True), torch.float32)


def test_fsdp_init_rejects_frozen_vocab_or_missing_shard_loader():
    engine = _make_engine()
    model_cls = SimpleNamespace(from_pretrained_for_fsdp=lambda: None)
    with pytest.raises(ValueError, match="load_sharded_hf_weights"):
        engine._init_language_model(model_cls, torch.float32)

    engine._freeze_vocab = True
    with pytest.raises(ValueError, match="frozen vocabulary"):
        engine._init_language_model(model_cls, torch.float32)


def test_fsdp_init_loads_base_weights_before_lora_wrapping():
    engine = _make_engine()
    engine._is_lora = True
    shared = SimpleNamespace(hf_config=object(), local_path="/tmp/checkpoint")
    engine.model_config = shared
    model_cls = SimpleNamespace(from_pretrained_for_fsdp=lambda **kwargs: kwargs)
    args = engine._init_language_model(model_cls, torch.bfloat16)
    assert args == {"config": shared.hf_config, "dtype": torch.bfloat16, "checkpoint_dir": shared.local_path}
    assert not engine._defer_sharded_load
    assert engine.model_config is shared


def test_fsdp_init_keeps_fused_overrides_local_to_engine(monkeypatch):
    pytest.importorskip("fsdp_turbo", exc_type=ModuleNotFoundError)
    engine = _make_engine()
    shared = SimpleNamespace(hf_config=SimpleNamespace(text_config=SimpleNamespace()))
    engine.model_config = shared
    engine.ulysses_sequence_parallel_size = 1
    engine.fsdp_turbo_config = SimpleNamespace(model=SimpleNamespace(use_fused_indexer_kl_loss=True))
    monkeypatch.setattr(transformer_impl.FSDPEngineWithLMHead, "_build_module", lambda self, model_cls: None)
    with patch("fsdp_turbo.ops.flash_attention.flash_attention.register_flash_attention"):
        engine._build_module(SimpleNamespace(from_pretrained_for_fsdp=lambda: None))
    assert engine.model_config.hf_config.text_config.use_fused_indexer_kl_loss
    assert not hasattr(shared.hf_config.text_config, "use_fused_indexer_kl_loss")


def test_shard_loader_alone_does_not_change_regular_hf_loading():
    engine = _make_engine()
    engine.model_config = SimpleNamespace(hf_config=object(), local_path="/tmp/checkpoint", trust_remote_code=False)
    model_cls = SimpleNamespace(from_pretrained=lambda **kwargs: kwargs, load_sharded_hf_weights=lambda: None)
    args = engine._init_language_model(model_cls, torch.float32)
    assert args["pretrained_model_name_or_path"] == engine.model_config.local_path
    assert args["config"] is engine.model_config.hf_config
    assert not engine._defer_sharded_load


def test_fsdp_turbo_engine_delegates_sharded_load_and_iter_hf_weights(monkeypatch):
    calls = []

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.empty(2, 2, device="meta"))

        @classmethod
        def from_pretrained_for_fsdp(cls, *, config, dtype, checkpoint_dir):
            calls.append(("init", config, dtype, checkpoint_dir))
            return cls()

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
        raise AssertionError("fsdp2_load_full_state_dict must not be called for deferred loading")

    monkeypatch.setattr(fsdp_turbo_impl, "fsdp2_load_full_state_dict", _forbidden_full_load)

    engine = _make_engine()
    engine.model_config = SimpleNamespace(local_path="/tmp/checkpoint", hf_config=SimpleNamespace())
    engine.engine_config = SimpleNamespace(offload_policy=False, forward_only=False)
    engine.fsdp_turbo_config = SimpleNamespace(
        distributed=SimpleNamespace(fsdp_plan=SimpleNamespace(cpu_offload=False))
    )
    engine._is_offload_param = True
    engine._is_offload_optimizer = False

    dummy = engine._init_language_model(DummyModel, torch.float32)
    assert engine._defer_sharded_load
    built = engine._build_fsdp_module(dummy)
    assert built is dummy
    engine.module = built
    weights_iter, peft_cfg = engine.get_per_tensor_param()
    assert peft_cfg is None
    exported = list(weights_iter)
    assert len(exported) == 1 and exported[0][0] == "w"
    assert calls == [
        ("init", engine.model_config.hf_config, torch.float32, None),
        ("turbo_init",),
        ("load", "/tmp/checkpoint", "cpu", True),
        ("iter", "cpu"),
    ]


def test_frozen_vocab_only_requested_for_standalone_hf_export(monkeypatch):
    calls = []

    def export(weights, *, include_frozen_vocab=False):
        calls.append(include_frozen_vocab)
        yield from weights
        if include_frozen_vocab:
            yield "table.weight", torch.ones(1)

    engine = _make_engine(turbo=SimpleNamespace(export_hf_weights=export))
    engine._freeze_vocab = True
    monkeypatch.setattr(
        transformer_impl.FSDPEngineWithLMHead,
        "_get_per_tensor_param",
        lambda *args, **kwargs: (iter([("buffer", torch.tensor([0, 6]))]), None),
    )
    assert [key for key, _ in engine.get_per_tensor_param()[0]] == ["buffer"]
    assert [key for key, _ in engine._get_hf_export_per_tensor_param()[0]] == ["buffer", "table.weight"]
    assert calls == [False, True]


def _hf_write_failure_worker(rank, tmp_path):
    from verl.workers.engine.fsdp.utils import checkpoint_manager

    def weights():
        for i in range(3):
            tensor = torch.ones(1)
            dist.all_reduce(tensor)
            yield f"layer_{i}.weight", tensor
        if rank == 0:
            yield "ngram_embedding.weight", torch.ones(1)

    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=(tmp_path / "rdzv").as_uri(), timeout=timedelta(seconds=30)
    )
    try:
        model = torch.nn.Module()
        model.get_expanded_tied_weights_keys = lambda **kwargs: {}
        manager = checkpoint_manager.FSDPCheckpointManager(
            model=model, optimizer=None, per_tensor_param_fn=lambda: (weights(), None)
        )
        with patch.object(checkpoint_manager, "save_file", side_effect=OSError("disk full")):
            # Fail before the last all-reduce, while consuming the frozen table, and on the final flush.
            for shard_bytes in (4, 12, 16):
                with pytest.raises(RuntimeError, match="disk full"):
                    manager._save_hf_weights_from_per_tensor_param(str(tmp_path), max_shard_bytes=shard_bytes)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_hf_writer_failure_reaches_both_ranks(tmp_path):
    torch.multiprocessing.spawn(_hf_write_failure_worker, args=(tmp_path,), nprocs=2)
