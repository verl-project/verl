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
import inspect
import sys
from functools import wraps
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def _load_npu_vllm_patch_module():
    module_path = Path(__file__).parents[2] / "verl" / "utils" / "vllm" / "npu_vllm_patch.py"
    spec = importlib.util.spec_from_file_location("test_npu_vllm_patch", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


normalize_deepseek_v4_weight_names = _load_npu_vllm_patch_module().normalize_deepseek_v4_weight_names


@pytest.mark.parametrize("keyword", [False, True])
def test_ascend_delayed_loader_owns_reused_bucket(keyword):
    patch_module = _load_npu_vllm_patch_module()
    pending = []
    layer = torch.nn.Linear(2, 2, bias=False)
    info = SimpleNamespace(can_load=lambda: True)

    def weight_loader(param, loaded_weight, expert_id=None):
        pass

    def factory(layer, param_name):
        @wraps(weight_loader, assigned=("__doc__", "__annotations__"))
        def online_process_loader(*args, **kwargs):
            bound = inspect.signature(weight_loader).bind(*args, **kwargs)
            pending.append(bound.arguments)
            return "retained"

        return online_process_loader

    layerwise = SimpleNamespace(make_online_process_loader=factory, get_layerwise_info=lambda layer: info)
    patch_module._patch_layerwise_weight_loader(layerwise)
    patched_factory = layerwise.make_online_process_loader
    patch_module._patch_layerwise_weight_loader(layerwise)
    assert layerwise.make_online_process_loader is patched_factory
    loader = patched_factory(layer, "weight")
    assert loader.__name__ == "online_process_loader"
    assert inspect.unwrap(loader) is weight_loader
    bucket = torch.zeros(2, 2)
    for value in (1, 2):
        bucket.fill_(value)
        if keyword:
            result = loader(param=layer.weight, loaded_weight=bucket)
        else:
            result = loader(layer.weight, bucket)
        assert result == "retained"
    bucket.fill_(-999)
    for bound, value in zip(pending, (1, 2), strict=True):
        assert bound["param"] is layer.weight
        assert bound["loaded_weight"].data_ptr() != bucket.data_ptr()
        torch.testing.assert_close(bound["loaded_weight"], torch.full_like(bucket, value))


def test_ascend_delayed_loader_skips_copy_only_for_proven_remote_expert():
    patch_module = _load_npu_vllm_patch_module()
    layer = torch.nn.Linear(2, 2, bias=False)
    layer.routed_experts = SimpleNamespace(
        _map_global_expert_id_to_local_expert_id=lambda index: 0 if index == 1 else -1
    )
    info = SimpleNamespace(can_load=lambda: True)
    observed = []

    def loader(param, loaded_weight, expert_id=None):
        observed.append(loaded_weight)
        return expert_id != 0

    layerwise = SimpleNamespace(make_online_process_loader=lambda *args: loader, get_layerwise_info=lambda layer: info)
    patch_module._patch_layerwise_weight_loader(layerwise)
    wrapped = layerwise.make_online_process_loader(layer, "weight")
    source = torch.ones(2, 2)
    assert wrapped(layer.weight, source, expert_id=0) is False
    assert observed[-1] is source
    for expert_id in (1, None):
        assert wrapped(layer.weight, source, expert_id=expert_id) is True
        assert observed[-1].data_ptr() != source.data_ptr()
    info.can_load = lambda: False
    wrapped(layer.weight, source)
    assert observed[-1] is source


def test_non_npu_does_not_install_layerwise_patch(monkeypatch):
    patch_module = _load_npu_vllm_patch_module()
    install = Mock()
    monkeypatch.setattr(patch_module, "is_torch_npu_available", lambda check_device=False: False)
    monkeypatch.setattr(patch_module, "patch_vllm_ascend_layerwise_weight_loader", install)
    patch_module.apply_npu_vllm_patches()
    install.assert_not_called()


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_layerwise_patch_only_installed_on_ascend_platform(monkeypatch, device_type):
    patch_module = _load_npu_vllm_patch_module()
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(device_type=device_type)
    reload_module = ModuleType("vllm.model_executor.model_loader.reload")
    reload_module.layerwise = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, platforms.__name__, platforms)
    monkeypatch.setitem(sys.modules, reload_module.__name__, reload_module)
    install = Mock()
    monkeypatch.setattr(patch_module, "_patch_layerwise_weight_loader", install)
    patch_module.patch_vllm_ascend_layerwise_weight_loader()
    if device_type == "npu":
        install.assert_called_once_with(reload_module.layerwise)
    else:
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


def test_apply_npu_vllm_patches_installs_every_patch(monkeypatch):
    patch_module = _load_npu_vllm_patch_module()
    monkeypatch.setattr(patch_module, "is_torch_npu_available", lambda check_device=False: True)
    patches = {}
    for name in (
        "patch_vllm_ascend_layerwise_weight_loader",
        "patch_vllm_ascend_moe_reload",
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


def _model_with_processed_experts():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="deepseek_v4")
            self.model = torch.nn.Module()
            layer = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            layer.mlp.experts = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([layer])
            experts = layer.mlp.experts
            experts.w13_weight = torch.nn.Parameter(torch.zeros(2, 3, 4))
            experts.w2_weight = torch.nn.Parameter(torch.zeros(2, 4, 3))
            experts.weight_loader = Mock()

        def load_weights(self, weights):
            experts = self.model.layers[0].mlp.experts
            for name, value in weights:
                param = getattr(experts, name)
                param.weight_loader(param, value)
            return {"loaded"}

    return Model()


def test_deepseek_v4_restores_loaders_after_parameter_replacement():
    patch_module = _load_npu_vllm_patch_module()
    model = _model_with_processed_experts()
    experts = model.model.layers[0].mlp.experts
    existing_loader = Mock()
    experts.w2_weight.weight_loader = existing_loader
    patch_module._patch_deepseek_v4_weight_loader(type(model))
    value = torch.ones_like(experts.w13_weight)
    assert model.load_weights(iter([("w13_weight", value)])) == {"loaded"}
    experts.weight_loader.assert_called_once_with(experts.w13_weight, value)
    assert experts.w2_weight.weight_loader is existing_loader

    experts.w13_weight = torch.nn.Parameter(torch.zeros_like(value))
    experts.weight_loader.reset_mock()
    model.load_weights([("w13_weight", value)])
    experts.weight_loader.assert_called_once_with(experts.w13_weight, value)


def test_deepseek_v4_missing_expert_loader_fails_before_loading():
    patch_module = _load_npu_vllm_patch_module()
    model = _model_with_processed_experts()
    del model.model.layers[0].mlp.experts.weight_loader
    patch_module._patch_deepseek_v4_weight_loader(type(model))
    with pytest.raises(AttributeError, match="w13_weight.*no weight_loader"):
        model.load_weights([])


def test_deepseek_v4_loader_restore_preserves_other_parameters_and_models():
    patch_module = _load_npu_vllm_patch_module()
    model = _model_with_processed_experts()
    experts = model.model.layers[0].mlp.experts
    experts.other_weight = torch.nn.Parameter(torch.zeros(1))
    model.config.model_type = "other"
    patch_module._restore_deepseek_v4_expert_weight_loaders(model)
    assert not hasattr(experts.w13_weight, "weight_loader")
    model.config.model_type = "deepseek_v4"
    patch_module._restore_deepseek_v4_expert_weight_loaders(model)
    assert not hasattr(experts.other_weight, "weight_loader")


@pytest.mark.parametrize("shape", [(2, 3, 3), (2, 3, 4)])
@pytest.mark.parametrize("prefer_copy", [False, True])
def test_ascend_moe_view_patch_preserves_values_and_live_storage(monkeypatch, shape, prefer_copy):
    patch_module = _load_npu_vllm_patch_module()
    vocab = ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    vocab.VocabParallelEmbedding = type("VocabParallelEmbedding", (), {})
    monkeypatch.setitem(sys.modules, vocab.__name__, vocab)
    sanitize = ModuleType("vllm.model_executor.model_loader.reload.sanitize")
    sanitize.restore_layer_refs = lambda *args: None
    monkeypatch.setitem(sys.modules, sanitize.__name__, sanitize)
    path = Path(__file__).parents[2] / "verl/workers/rollout/vllm_rollout/weight_update_utils.py"
    spec = importlib.util.spec_from_file_location("test_ascend_staging", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module._stage_expert_layer
    assert patch_module._patch_ascend_moe_reload(module)
    assert module._stage_expert_layer is not original
    assert not patch_module._patch_ascend_moe_reload(module)

    checkpoint = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape)
    layer = torch.nn.Module()
    live = torch.nn.Parameter(torch.zeros_like(checkpoint.transpose(1, 2).contiguous()), requires_grad=False)
    layer.weight = live
    address = live.data_ptr()

    def process(module):
        processed = module.weight.transpose(1, 2).contiguous()
        if prefer_copy and processed.shape == module.weight.shape:
            module.weight.data.copy_(processed)
        else:
            module.weight = torch.nn.Parameter(processed, requires_grad=False)

    process.__module__ = "vllm_ascend.ops.fused_moe"
    layer.quant_method = SimpleNamespace(process_weights_after_loading=process)
    metadata = {"weight": torch.nn.Parameter(torch.empty_like(checkpoint))}
    with module._stage_expert_layer(layer, metadata):
        assert layer.weight.is_contiguous()
        layer.weight.data.copy_(checkpoint)
        layer.quant_method.process_weights_after_loading(layer)
    assert layer.weight is live
    assert layer.weight.data_ptr() == address
    torch.testing.assert_close(layer.weight, checkpoint.transpose(1, 2), rtol=0, atol=0)


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_moe_view_patch_only_installed_on_ascend_platform(monkeypatch, device_type):
    patch_module = _load_npu_vllm_patch_module()
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(device_type=device_type)
    rollout = ModuleType("verl.workers.rollout.vllm_rollout")
    rollout.weight_update_utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, platforms.__name__, platforms)
    monkeypatch.setitem(sys.modules, rollout.__name__, rollout)
    install = Mock()
    monkeypatch.setattr(patch_module, "_patch_ascend_moe_reload", install)
    patch_module.patch_vllm_ascend_moe_reload()
    if device_type == "npu":
        install.assert_called_once_with(rollout.weight_update_utils)
    else:
        install.assert_not_called()
