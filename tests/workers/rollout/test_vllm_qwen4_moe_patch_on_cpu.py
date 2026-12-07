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
"""The vLLM MoE patch must reach the Qwen4-Exp experts.

Without it a LoRA-wrapped MoE keeps ``lora_base_layer_prefix`` and base weights synced under plain
HF names do not resolve. vLLM is faked (module tree as in vLLM 0.34), so this runs without it.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
from torch import nn

import verl

MODEL_PATCH = Path(verl.__file__).parent / "workers" / "rollout" / "vllm" / "patch" / "model_patch.py"


def _moe_layer():
    """A decoder layer whose MoE is LoRA-wrapped: ``mlp.experts.base_layer.routed_experts``."""
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.experts = nn.Module()
    layer.mlp.experts.base_layer = nn.Module()
    layer.mlp.experts.base_layer.routed_experts = nn.Module()
    layer.mlp.experts.base_layer.routed_experts.lora_base_layer_prefix = "base_layer."
    return layer


def _decoder():
    decoder = nn.Module()
    decoder.layers = nn.ModuleList([_moe_layer(), _moe_layer()])
    return decoder


class Qwen4ExpForCausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _decoder()


class Qwen4ExpForConditionalGeneration(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = Qwen4ExpForCausalLM()


class Qwen4ExpMTP(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _decoder()


def _load_model_patch(monkeypatch, resolve):
    """Execute a private copy of model_patch.py against a fake ``vllm.models.qwen4_exp``."""
    for name in ("vllm", "vllm.models", "vllm.models.qwen4_exp"):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["vllm.models.qwen4_exp"].__getattr__ = resolve

    spec = importlib.util.spec_from_file_location("_model_patch_under_test", MODEL_PATCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_classes(name):
    classes = {"Qwen4ExpForCausalLM": Qwen4ExpForCausalLM, "Qwen4ExpMTP": Qwen4ExpMTP}
    if name not in classes:
        raise AttributeError(name)
    return classes[name]


@pytest.mark.parametrize("model_cls", [Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration, Qwen4ExpMTP])
def test_lora_prefix_is_cleared_on_every_qwen4_moe_layer(monkeypatch, model_cls):
    model_patch = _load_model_patch(monkeypatch, _resolve_classes)
    model = model_cls()

    model_patch.patch_vllm_moe_model_weight_loader(model)

    prefixes = [m.lora_base_layer_prefix for m in model.modules() if hasattr(m, "lora_base_layer_prefix")]
    assert prefixes == ["", ""]


def test_platform_without_qwen4_does_not_break_the_import(monkeypatch):
    """vLLM raises NotImplementedError, not ImportError, when it resolves these classes on XPU/TPU."""

    def unsupported(name):
        if name.startswith("Qwen4Exp"):
            raise NotImplementedError("Qwen4Exp currently supports CUDA and ROCm only")
        raise AttributeError(name)

    model_patch = _load_model_patch(monkeypatch, unsupported)

    assert not [cls for cls in model_patch.SUPPORTED_MOE_MODELS if cls.__name__.startswith("Qwen4")]
