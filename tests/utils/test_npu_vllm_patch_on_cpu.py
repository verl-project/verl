# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def _load_npu_vllm_patch_module():
    module_path = Path(__file__).parents[2] / "verl" / "workers" / "rollout" / "vllm" / "patch" / "npu_patch.py"
    spec = importlib.util.spec_from_file_location("test_npu_vllm_patch", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


normalize_deepseek_v4_weight_names = _load_npu_vllm_patch_module().normalize_deepseek_v4_weight_names


def test_non_npu_does_not_install_npu_patches(monkeypatch):
    patch_module = _load_npu_vllm_patch_module()
    install = Mock()
    monkeypatch.setattr(patch_module, "is_torch_npu_available", lambda check_device=False: False)
    monkeypatch.setattr(patch_module, "patch_vllm030_rotary_emb", install)
    patch_module.apply_npu_vllm_patches()
    install.assert_not_called()


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("self_attn.q_a_proj.weight", "self_attn.wq_a.weight"),
        ("self_attn.kv_proj.weight", "self_attn.wkv.weight"),
        ("self_attn.kv_a_proj_with_mqa.weight", "self_attn.wkv.weight"),
        ("self_attn.q_b_proj.weight", "self_attn.wq_b.weight"),
        ("self_attn.o_a_proj.weight", "self_attn.wo_a.weight"),
        ("self_attn.o_b_proj.weight", "self_attn.wo_b.weight"),
        ("self_attn.q_a_norm.weight", "self_attn.q_norm.weight"),
        ("self_attn.sinks", "self_attn.attn_sink"),
        ("self_attn.compressor.kv_proj.weight", "self_attn.compressor.wkv.weight"),
        ("self_attn.compressor.gate_proj.weight", "self_attn.compressor.wgate.weight"),
        ("self_attn.compressor.kv_norm.weight", "self_attn.compressor.norm.weight"),
        ("self_attn.compressor.position_bias", "self_attn.compressor.ape"),
        ("self_attn.compressor.indexer.position_bias", "self_attn.indexer.compressor.ape"),
        ("self_attn.compressor.indexer.kv_proj.weight", "self_attn.indexer.compressor.wkv.weight"),
        ("self_attn.compressor.indexer.gate_proj.weight", "self_attn.indexer.compressor.wgate.weight"),
        ("self_attn.compressor.indexer.q_b_proj.weight", "self_attn.indexer.wq_b.weight"),
        ("self_attn.compressor.indexer.kv_norm.weight", "self_attn.indexer.compressor.norm.weight"),
        ("self_attn.compressor.indexer.extra.weight", "self_attn.indexer.extra.weight"),
        ("self_attn.indexer.scorer.weights_proj.weight", "self_attn.indexer.weights_proj.weight"),
        ("attn_hc.fn", "hc_attn_fn"),
        ("attn_hc.base", "hc_attn_base"),
        ("attn_hc.scale", "hc_attn_scale"),
        ("ffn_hc.fn", "hc_ffn_fn"),
        ("ffn_hc.base", "hc_ffn_base"),
        ("ffn_hc.scale", "hc_ffn_scale"),
        ("mlp.experts.0.gate_proj.weight", "mlp.experts.0.gate_proj.weight"),
    ],
)
def test_deepseek_v4_weight_name_mapping(source, target):
    model = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v4"))
    tensor = torch.ones(2)
    weights = [(f"model.layers.0.{source}", tensor)]

    normalized = list(normalize_deepseek_v4_weight_names(model, weights))

    assert normalized[0][0] == f"model.layers.0.{target}"
    assert normalized[0][1] is tensor
    assert weights[0][0] == f"model.layers.0.{source}"
    assert list(normalize_deepseek_v4_weight_names(model, normalized))[0][0] == normalized[0][0]


@pytest.mark.parametrize("prefix", ["", "model."])
@pytest.mark.parametrize("suffix", ["fn", "base", "scale"])
def test_deepseek_v4_hc_head_weight_name_mapping(prefix, suffix):
    model = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v4"))
    tensor = torch.ones(2)

    normalized = list(normalize_deepseek_v4_weight_names(model, [(f"{prefix}hc_head.hc_{suffix}", tensor)]))

    assert normalized[0][0] == f"{prefix}hc_head_{suffix}"
    assert normalized[0][1] is tensor


@pytest.mark.parametrize("model_type", [None, "deepseek_v3", "qwen3"])
def test_deepseek_v4_name_mapping_preserves_other_models(model_type):
    model = SimpleNamespace(config=SimpleNamespace(model_type=model_type))
    weights = [("model.layers.0.self_attn.q_a_proj.weight", torch.ones(2))]

    assert normalize_deepseek_v4_weight_names(model, weights) is weights
    assert normalize_deepseek_v4_weight_names(object(), weights) is weights


@pytest.mark.parametrize("weight_count", [0, 3])
def test_deepseek_v4_weight_name_mapping_consumes_weights_lazily(weight_count):
    model = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v4"))
    tensor = torch.ones(2)
    consumed = []

    def weights():
        for index in range(weight_count):
            consumed.append(index)
            yield f"model.layers.{index}.self_attn.q_a_proj.weight", tensor

    normalized = iter(normalize_deepseek_v4_weight_names(model, weights()))
    assert consumed == []
    for index in range(weight_count):
        name, normalized_tensor = next(normalized)
        assert consumed == list(range(index + 1))
        assert name == f"model.layers.{index}.self_attn.wq_a.weight"
        assert normalized_tensor is tensor
    with pytest.raises(StopIteration):
        next(normalized)


def test_deepseek_v4_load_weights_patch_is_idempotent_and_accepts_generators():
    patch_module = _load_npu_vllm_patch_module()
    observed = []

    class Model:
        config = SimpleNamespace(model_type="deepseek_v4")

        def load_weights(self, weights, **kwargs):
            observed.append((list(weights), kwargs))
            return {"loaded"}

    class OtherModel:
        def load_weights(self, weights):
            return weights

    other_loader = OtherModel.load_weights
    assert patch_module._patch_deepseek_v4_weight_loader(Model)
    assert not patch_module._patch_deepseek_v4_weight_loader(Model)
    tensor = torch.ones(2)
    weights = iter([("model.layers.0.self_attn.q_a_proj.weight", tensor)])
    assert Model().load_weights(weights, extra=True) == {"loaded"}
    assert len(observed) == 1
    assert observed[0][0][0][0] == "model.layers.0.self_attn.wq_a.weight"
    assert observed[0][0][0][1] is tensor
    assert observed[0][1] == {"extra": True}
    assert OtherModel.load_weights is other_loader


def test_deepseek_v4_load_weights_patch_preserves_lazy_consumption():
    patch_module = _load_npu_vllm_patch_module()
    consumed = []
    tensor = torch.ones(2)

    def weights():
        for index in range(3):
            consumed.append(index)
            yield f"model.layers.{index}.self_attn.q_a_proj.weight", tensor

    class Model:
        config = SimpleNamespace(model_type="deepseek_v4")

        def load_weights(self, weights):
            assert consumed == []
            name, loaded_tensor = next(iter(weights))
            assert consumed == [0]
            assert name == "model.layers.0.self_attn.wq_a.weight"
            assert loaded_tensor is tensor
            return {name}

    assert patch_module._patch_deepseek_v4_weight_loader(Model)
    assert Model().load_weights(weights()) == {"model.layers.0.self_attn.wq_a.weight"}
    assert consumed == [0]


@pytest.mark.parametrize("updatable_graph", [False, True], ids=["legacy", "updatable"])
def test_fia_decode_mask_patch_preserves_updatable_graph(monkeypatch, updatable_graph):
    patch_module = _load_npu_vllm_patch_module()

    class Backend:
        def full_graph_fia(self, attn_metadata):
            attn_mask = attn_metadata.attn_mask
            sparse_mode = 4 if self.sliding_window else 3 if attn_metadata.causal else 0
            return attn_mask, sparse_mode

        def forward_fused_infer_attention(self):
            pass

    ascend = ModuleType("vllm_ascend")
    attention = ModuleType("vllm_ascend.attention")
    attention_v1 = ModuleType("vllm_ascend.attention.attention_v1")
    attention_v1.AscendAttentionBackendImpl = Backend
    attention.attention_v1 = attention_v1
    if updatable_graph:
        attention_v1.FIAParamProvider = object
    for module in (ascend, ModuleType("vllm_ascend.ops"), attention, attention_v1):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    original = Backend.full_graph_fia

    patch_module.patch_vllm_ascend_v030_fia_decode_mask()

    assert (Backend.full_graph_fia is original) == updatable_graph


def test_apply_npu_vllm_patches_installs_every_patch(monkeypatch):
    patch_module = _load_npu_vllm_patch_module()
    monkeypatch.setattr(patch_module, "is_torch_npu_available", lambda check_device=False: True)
    patches = {}
    for name in (
        "patch_vllm_ascend_v030_sched_yield",
        "patch_vllm_ascend_v030_fia_decode_mask",
        "patch_vllm_ascend_deepseek_v4_weight_loader",
        "patch_vllm030_rotary_emb",
    ):
        patches[name] = Mock()
        monkeypatch.setattr(patch_module, name, patches[name])
    monkeypatch.setattr(patch_module, "_glm52_patch_enabled", lambda: False)
    vllm = ModuleType("vllm")
    vllm.__version__ = "0.30.0"
    monkeypatch.setitem(sys.modules, "vllm", vllm)

    patch_module.apply_npu_vllm_patches()

    for installed_patch in patches.values():
        installed_patch.assert_called_once_with()


@pytest.mark.parametrize("shape", [(2, 3, 3), (2, 4, 3)])
@pytest.mark.parametrize("live_contiguous", [False, True])
@pytest.mark.parametrize("postprocess", ["transpose_view", "contiguous_replace", "contiguous_copy"])
def test_ascend_moe_staging_preserves_values_and_live_storage(monkeypatch, shape, live_contiguous, postprocess):
    vocab = ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    vocab.VocabParallelEmbedding = type("VocabParallelEmbedding", (), {})
    monkeypatch.setitem(sys.modules, vocab.__name__, vocab)
    sanitize = ModuleType("vllm.model_executor.model_loader.reload.sanitize")
    sanitize.restore_layer_refs = lambda *args: None
    monkeypatch.setitem(sys.modules, sanitize.__name__, sanitize)
    path = Path(__file__).parents[2] / "verl/workers/rollout/vllm/patch/reload_patch.py"
    spec = importlib.util.spec_from_file_location("test_ascend_staging", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    checkpoint = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape)
    live_data = torch.zeros_like(checkpoint).transpose(1, 2)
    if live_contiguous:
        live_data = live_data.contiguous()
    elif shape == (2, 4, 3):
        assert live_data.shape == (2, 3, 4)
        assert live_data.stride() == (12, 1, 3)
    layer = torch.nn.Module()
    live = torch.nn.Parameter(live_data, requires_grad=False)
    live.weight_loader = Mock()
    layer.weight = live
    address, stride = live.data_ptr(), live.stride()

    def process(module):
        processed = module.weight.transpose(1, 2)
        # Model the view-returning implementation and the contiguous output
        # used by Ascend's replace_parameter(..., prefer_copy=True) path.
        if postprocess != "transpose_view":
            processed = processed.contiguous()
        if postprocess == "contiguous_copy" and processed.shape == module.weight.shape:
            module.weight.data.copy_(processed)
        else:
            module.weight = torch.nn.Parameter(processed, requires_grad=False)

    process.__module__ = "vllm_ascend.ops.fused_moe"
    layer.quant_method = SimpleNamespace(process_weights_after_loading=process)
    metadata = {"weight": torch.nn.Parameter(torch.empty_like(checkpoint))}
    for round_index in range(2):
        expected = checkpoint + 100 * round_index
        with module._stage_expert_layer(layer, metadata):
            assert layer.weight.is_contiguous()
            assert layer.weight.weight_loader is live.weight_loader
            # Model two buckets loading separate experts before post-processing.
            for expert in range(shape[0]):
                layer.weight.data[expert].copy_(expected[expert])
            torch.testing.assert_close(layer.weight, expected, rtol=0, atol=0)
            layer.quant_method.process_weights_after_loading(layer)
        assert layer.weight is live
        assert layer.weight.data_ptr() == address
        assert layer.weight.stride() == stride
        assert layer.quant_method.process_weights_after_loading is process
        torch.testing.assert_close(layer.weight, expected.transpose(1, 2), rtol=0, atol=0)
