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
"""The TorchTitan engine trains the model that config.json describes, not the torchtitan flavor of its size.

torchtitan is not installed on the CPU runner, so the engine is constructed on a stub of it, whose flavors
have the fields and the pretraining values of torchtitan 0.3.0.
"""

import importlib
import importlib.abc
import importlib.machinery
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from transformers import DeepseekV3Config, GptOssConfig, LlamaConfig, Qwen3Config, Qwen3MoeConfig

from verl.workers.config import TorchtitanEngineConfig, TorchtitanOptimizerConfig
from verl.workers.engine import EngineRegistry


@dataclass
class RoPE:
    theta: float
    scaling: str = "none"
    scaling_factor: float = 8.0
    low_freq_factor: float = 1.0
    high_freq_factor: float = 4.0
    original_max_position_embeddings: int = 8192
    rope_factor: float = 1.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    original_seq_len: int = 4096
    truncate: bool = True


class Node(SimpleNamespace):
    def traverse(self, config_cls):
        for name, value in vars(self).items():
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, config_cls):
                    yield name, child, self, name
                elif isinstance(child, Node):
                    yield from child.traverse(config_cls)


class Norm(Node):
    pass


class MoE(Node):
    pass


def _flavor(rope, eps=1e-6, **router):
    def layer():
        moe = MoE(router=Node(**router), load_balance_coeff=1e-3) if router else None
        return Node(attention=Node(n_heads=4, rope=rope, mscale=1.0), attention_norm=Norm(eps=eps), moe=moe)

    return Node(dim=64, vocab_size=128, layers=[layer(), layer()], norm=Norm(eps=eps), enable_weight_tying=False)


_ROUTER = dict(top_k=8, route_norm=True, route_scale=1.0, num_expert_groups=None, num_limited_groups=None)
_FLAVORS = {
    "qwen3": lambda: _flavor(RoPE(1e6)),
    "qwen3_moe": lambda: _flavor(RoPE(1e6), **_ROUTER),
    "llama": lambda: _flavor(RoPE(5e5, "llama"), eps=1e-5),
    "deepseek_v3": lambda: _flavor(
        RoPE(1e4, "yarn", rope_factor=40.0),
        eps=1e-5,
        **(_ROUTER | dict(route_scale=2.5, num_expert_groups=8, num_limited_groups=4)),
    ),
}


class _TorchtitanStub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves every torchtitan module; names without a stand-in are mocks."""

    def __init__(self, flavor):
        data_loader = type("BaseDataLoader", (), {"Config": type("Config", (), {})})
        self.stand_ins = {
            "torchtitan.components.dataloader": {"BaseDataLoader": data_loader},
            "torchtitan.models.common.moe": {"MoE": SimpleNamespace(Config=MoE)},
            "torchtitan.models.common.nn_modules": {"RMSNorm": SimpleNamespace(Config=Norm)},
        }
        self.model = {
            "stub_configs": {"tiny": None},
            "model_registry": lambda name, attn_backend="flex": SimpleNamespace(model=flavor()),
        }

    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] == "torchtitan":
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__
        is_model = name.startswith("torchtitan.models.") and "common" not in name
        vars(module).update(self.model if is_model else self.stand_ins.get(name, {}))
        module.__getattr__ = lambda attr: MagicMock()


@pytest.fixture
def trained_model(monkeypatch):
    """The torchtitan model config that the engine hands to torchtitan's trainer for an HF config."""

    def forget(prefixes=("torchtitan", "verl.workers.engine.torchtitan")):
        return {n: sys.modules.pop(n) for n in list(sys.modules) if n.startswith(prefixes)}

    installed = forget()
    monkeypatch.setattr(EngineRegistry, "_engines", {})

    def build(hf_config):
        stub = _TorchtitanStub(_FLAVORS.get(hf_config.model_type))
        monkeypatch.setattr(sys, "meta_path", [stub, *sys.meta_path])
        engine = importlib.import_module("verl.workers.engine.torchtitan.transformer_impl")
        monkeypatch.setattr(engine.TorchTitanEngine, "_init_device_mesh", lambda self: None)
        engine.TorchTitanEngine(
            model_config=SimpleNamespace(use_remove_padding=True, path="unused", hf_config=hf_config),
            engine_config=TorchtitanEngineConfig(use_torch_compile=False),
            optimizer_config=TorchtitanOptimizerConfig(total_training_steps=1),
            checkpoint_config=None,
        )
        return engine.Trainer.Config.call_args.kwargs["model_spec"].model

    yield build
    forget()
    sys.modules.update(installed)


def _hf(config_cls, theta=1e6, rope_type="default", *, rope=None, **kwargs):
    size = dict(hidden_size=64, num_hidden_layers=2, vocab_size=128, num_attention_heads=4, tie_word_embeddings=False)
    return config_cls(**(size | kwargs), rope_parameters=dict(rope_theta=theta, rope_type=rope_type, **(rope or {})))


_LLAMA_32 = dict(factor=32.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=8192)
_YARN = dict(factor=8.0, original_max_position_embeddings=2048, beta_fast=16, mscale=1.0, mscale_all_dim=1.0)


@pytest.mark.parametrize(
    "hf_config, rope",
    [
        pytest.param(_hf(Qwen3Config, 5e6), RoPE(5e6), id="qwen3-4b-2507"),
        pytest.param(_hf(Qwen3MoeConfig, 1e7, norm_topk_prob=True), RoPE(1e7), id="qwen3-30b-a3b-2507"),
        pytest.param(_hf(LlamaConfig, 5e5), RoPE(5e5), id="llama-3"),
        pytest.param(
            _hf(LlamaConfig, 5e5, "llama3", rope=_LLAMA_32), RoPE(5e5, "llama", scaling_factor=32.0), id="llama-3.2"
        ),
        pytest.param(
            _hf(DeepseekV3Config, 5e4, "yarn", rope=_YARN),
            RoPE(5e4, "yarn", rope_factor=8.0, beta_fast=16, original_seq_len=2048),
            id="deepseek-v3",
        ),
    ],
)
def test_every_layer_uses_the_rope_of_the_hf_config(trained_model, hf_config, rope):
    assert [layer.attention.rope for layer in trained_model(hf_config).layers] == [rope, rope]


def test_yarn_scales_the_attention_scores_as_in_the_hf_config(trained_model):
    hf_config = _hf(DeepseekV3Config, 5e4, "yarn", rope=_YARN | dict(mscale=0.7, mscale_all_dim=0.7))
    assert [layer.attention.mscale for layer in trained_model(hf_config).layers] == [0.7, 0.7]


def test_norm_eps_and_weight_tying_follow_the_hf_config(trained_model):
    model = trained_model(_hf(Qwen3Config, rms_norm_eps=1e-3, tie_word_embeddings=True))

    assert {norm.eps for _, norm, _, _ in model.traverse(Norm)} == {1e-3}
    assert model.enable_weight_tying


@pytest.mark.parametrize(
    "hf_config, coeff",
    [
        pytest.param(_hf(Qwen3MoeConfig, norm_topk_prob=True), None, id="qwen3_moe"),
        pytest.param(_hf(DeepseekV3Config, 1e4), 1e-3, id="deepseek_v3"),
    ],
)
def test_routing_bias_is_kept_only_where_the_checkpoint_has_one(trained_model, hf_config, coeff):
    assert [layer.moe.load_balance_coeff for layer in trained_model(hf_config).layers] == [coeff, coeff]


@pytest.mark.parametrize(
    "hf_config, setting",
    [
        (
            _hf(Qwen3Config, rope_type="yarn", rope=dict(factor=4.0, original_max_position_embeddings=32768)),
            "rope_type",
        ),
        (_hf(LlamaConfig, 5e5, num_attention_heads=8), "num_attention_heads"),
        (_hf(LlamaConfig, 5e5, mlp_bias=True), "mlp_bias"),
        (_hf(Qwen3MoeConfig, norm_topk_prob=True, num_experts_per_tok=4), "num_experts_per_tok"),
        (_hf(DeepseekV3Config, 1e4, routed_scaling_factor=1.0), "routed_scaling_factor"),
        (_hf(DeepseekV3Config, 1e4, "yarn", rope=_YARN | dict(mscale_all_dim=0.5)), "attention_factor"),
        (GptOssConfig(), "gpt_oss"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_config_that_no_flavor_can_express_is_rejected(trained_model, hf_config, setting):
    with pytest.raises(ValueError, match=setting):
        trained_model(hf_config)
