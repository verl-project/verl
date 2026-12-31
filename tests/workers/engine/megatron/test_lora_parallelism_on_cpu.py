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
"""LoRA layouts that Megatron-Bridge silently gets wrong are rejected when the model is built."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from megatron.core import parallel_state

from verl.workers.engine.megatron.utils.megatron_utils import McoreModuleWrapperConfig, make_megatron_module

ATTENTION = "decoder.layers.1.self_attention.linear_qkv"
DENSE = "decoder.layers.0.mlp.linear_fc2"
GROUPED_EXPERTS = "decoder.layers.1.mlp.experts.linear_fc1"
SEQUENTIAL_EXPERT = "decoder.layers.1.mlp.experts.local_experts.0.linear_fc2"
SHARED_FC1 = "decoder.layers.1.mlp.shared_experts.linear_fc1"
SHARED_FC2 = "decoder.layers.1.mlp.shared_experts.linear_fc2"


class _Provider:
    """The part of a Megatron-Bridge provider that builds the model and runs the pre-wrap hooks."""

    fp16 = bf16 = sequence_parallel = False

    def __init__(self, overlap):
        self.config = SimpleNamespace(moe_shared_expert_overlap=overlap)
        self.hooks = []

    def register_pre_wrap_hook(self, hook):
        self.hooks.append(hook)

    def provide_distributed_model(self, **kwargs):
        model = torch.nn.Module()
        model.config = self.config
        for name in (ATTENTION, DENSE, GROUPED_EXPERTS, SEQUENTIAL_EXPERT, SHARED_FC1, SHARED_FC2):
            parent = model
            *path, leaf = name.split(".")
            for part in path:
                if not hasattr(parent, part):
                    parent.add_module(part, torch.nn.Module())
                parent = getattr(parent, part)
            parent.add_module(leaf, torch.nn.Linear(1, 1))
            getattr(parent, leaf).config = self.config
        models = [model]
        for hook in self.hooks:
            models = hook(models)
        return models


def _build(monkeypatch, target, tp=1, etp=1, ep=1, overlap=False):
    def create_peft_hook(peft, training):
        def hook(models):
            parent, leaf = target.rsplit(".", 1)
            wrapper = torch.nn.Module()
            wrapper.to_wrap = models[0].get_submodule(target)
            wrapper.adapter = torch.nn.Linear(1, 1)
            setattr(models[0].get_submodule(parent), leaf, wrapper)
            return models

        return hook

    stubs = {
        "megatron.bridge.peft.utils": {"create_peft_hook": create_peft_hook, "load_peft_adapter_checkpoint": None},
        "megatron.bridge.training.utils.config_utils": {"create_ddp_config": lambda **kwargs: None},
        "verl.workers.engine.megatron.models.bridge": {
            "freeze_moe_router": None,
            "make_value_model": lambda *args: None,
        },
    }
    for name, attributes in stubs.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(parallel_state, "get_expert_tensor_parallel_world_size", lambda: etp)
    monkeypatch.setattr(parallel_state, "get_expert_model_parallel_world_size", lambda: ep)
    return make_megatron_module(
        wrap_config=McoreModuleWrapperConfig(),
        hf_config=SimpleNamespace(hidden_size=1, rope_theta=10000.0),
        bridge=object(),
        provider=_Provider(overlap),
        peft_cls=object(),
        peft_config={},
    )


@pytest.mark.parametrize("target", [GROUPED_EXPERTS, SEQUENTIAL_EXPERT])
@pytest.mark.parametrize("tp", [1, 2])
def test_expert_lora_requires_unsplit_experts(monkeypatch, target, tp):
    with pytest.raises(NotImplementedError, match="expert_tensor_parallel_size=1"):
        _build(monkeypatch, target, tp=tp, etp=2)
    _build(monkeypatch, target, tp=tp, etp=1)


def test_shared_expert_lora_requires_overlap_off_under_tp(monkeypatch):
    with pytest.raises(NotImplementedError, match="moe_shared_expert_overlap=False"):
        _build(monkeypatch, SHARED_FC2, tp=2, overlap=True)
    _build(monkeypatch, SHARED_FC2, tp=2, etp=2, overlap=False)
    _build(monkeypatch, SHARED_FC2, tp=1, overlap=True)


def test_expert_parallel_lora_requires_grouped_experts(monkeypatch):
    with pytest.raises(NotImplementedError, match="moe_grouped_gemm=True"):
        _build(monkeypatch, SEQUENTIAL_EXPERT, tp=2, ep=2)
    _build(monkeypatch, GROUPED_EXPERTS, tp=2, ep=2)


@pytest.mark.parametrize("target", [ATTENTION, DENSE, SHARED_FC1])
def test_lora_on_unaffected_layers_accepts_every_layout(monkeypatch, target):
    _build(monkeypatch, target, tp=2, etp=2, ep=2, overlap=True)
