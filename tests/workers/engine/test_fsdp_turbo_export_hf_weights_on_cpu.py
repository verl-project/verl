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
    monkeypatch.setattr(fsdp_turbo_impl, "fsdp2_load_full_state_dict", lambda *a, **kw: None)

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


def test_frozen_host_vp_shard_is_excluded_from_sync_and_restored_for_hf(tmp_path, monkeypatch):
    """A local VP interval may cross file boundaries. Hash buffers belong to the ordinary state."""
    import json
    from contextlib import nullcontext

    from safetensors.torch import save_file

    from verl.workers.engine.fsdp.utils import host_vp

    prefix = "model.layers.1.ple.ple_embedding"
    table = f"{prefix}.ngram_embedding"
    full = torch.arange(24, dtype=torch.bfloat16).reshape(12, 2)
    files = {}
    # Neither the file order nor a uniform split can determine the row offsets.
    parts = full.split([3, 5, 4])
    for i in (2, 0, 1):
        key = f"{table}.shard_{i}.weight"
        files[key] = f"part-{2 - i}.safetensors"
        save_file({key: parts[i]}, tmp_path / files[key])
    buffer = f"{prefix}.ngram_heads_offsets"
    files[buffer] = "buffers.safetensors"
    save_file({buffer: torch.tensor([0, 6])}, tmp_path / files[buffer])
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))

    # Simulate the second VP rank, which owns rows [6, 12) of a 12-row table.
    embedding = torch.nn.Embedding(12, 2, dtype=torch.bfloat16).requires_grad_(False)
    embedding._vp_vocab_start_index = 6
    embedding.vp_prefetch = lambda ids: None
    local = embedding.weight.detach()[6:]
    monkeypatch.setattr(embedding.weight, "to_local", lambda: local, raising=False)
    monkeypatch.setattr(host_vp, "sync_checkpoint_errors", lambda stage: nullcontext())
    monkeypatch.setattr(host_vp.dist, "get_rank", lambda: 1)
    host_vp.load_host_vp_tables({f"{table}.weight": embedding}, tmp_path)
    torch.testing.assert_close(local, full[6:])
    assert not embedding.state_dict() and not list(embedding.parameters())

    engine = _make_engine()
    engine.engine_config = SimpleNamespace(freeze_ple_embeddings=True)
    engine.model_config = SimpleNamespace(local_path=tmp_path)
    monkeypatch.setattr(
        transformer_impl.FSDPEngineWithLMHead,
        "_get_per_tensor_param",
        lambda *args, **kwargs: (iter([(buffer, torch.tensor([0, 6]))]), None),
    )
    assert [key for key, _ in engine.get_per_tensor_param()[0]] == [buffer]

    # Non-writers still drain collective weights, even without access to the source checkpoint.
    engine.model_config.local_path = tmp_path / "unavailable"
    assert [key for key, _ in engine._get_hf_export_per_tensor_param()[0]] == [buffer]

    monkeypatch.setattr(host_vp.dist, "get_rank", lambda: 0)
    engine.model_config.local_path = tmp_path
    exported = list(engine._get_hf_export_per_tensor_param()[0])
    assert len(exported) == len(files)
    weights = dict(exported)
    torch.testing.assert_close(torch.cat([weights[f"{table}.shard_{i}.weight"] for i in range(3)]), full)


def _hf_write_failure_worker(rank, tmp_path):
    from verl.workers.engine.fsdp.utils import checkpoint_manager, host_vp

    def weights():
        for i in range(3):
            tensor = torch.ones(1)
            dist.all_reduce(tensor)
            yield f"layer_{i}.weight", tensor
        yield from host_vp.iter_frozen_weights(tmp_path)

    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=(tmp_path / "rdzv").as_uri(), timeout=timedelta(seconds=30)
    )
    try:
        model = torch.nn.Module()
        model.get_expanded_tied_weights_keys = lambda **kwargs: {}
        manager = checkpoint_manager.FSDPCheckpointManager(
            model=model, optimizer=None, per_tensor_param_fn=lambda: (weights(), None)
        )
        frozen = [[("ngram_embedding.weight", torch.ones(1))]]
        with (
            patch.object(host_vp, "iter_indexed_safetensors_batches", return_value=frozen),
            patch.object(checkpoint_manager, "save_file", side_effect=OSError("disk full")),
        ):
            # Fail before the last all-reduce, while consuming the frozen table, and on the final flush.
            for shard_bytes in (4, 12, 16):
                with pytest.raises(RuntimeError, match="disk full"):
                    manager._save_hf_weights_from_per_tensor_param(str(tmp_path), max_shard_bytes=shard_bytes)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_hf_writer_failure_reaches_both_ranks(tmp_path):
    torch.multiprocessing.spawn(_hf_write_failure_worker, args=(tmp_path,), nprocs=2)
