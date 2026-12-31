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
"""The value head of a Megatron critic survives a checkpoint, with real megatron.core on one CPU process.

The CPU image has no Megatron-Bridge, so the few functions used here are replaced by small ones that follow
the same rules.
"""

import logging
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu
from megatron.core.dist_checkpointing import ShardedTensor
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.module import MegatronModule
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from verl.trainer.config import CheckpointConfig
from verl.workers.engine.megatron.utils import checkpoint_manager as cm
from verl.workers.engine.megatron.utils import megatron_utils as mu
from verl.workers.engine.megatron.utils.dist_checkpointing import load_dist_checkpointing, save_dist_checkpointing

HF_NAMES = {"decoder.base.weight": "model.decoder.weight", "output_layer.weight": "lm_head.weight"}


@pytest.fixture(scope="module", autouse=True)
def _init_distributed(tmp_path_factory):
    created = not dist.is_initialized()
    if created:
        store = tmp_path_factory.mktemp("dist") / "store"
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=0, world_size=1)
    initialized = not mpu.model_parallel_is_initialized()
    if initialized:
        mpu.initialize_model_parallel()
    yield
    if initialized:
        mpu.destroy_model_parallel()
    if created:
        dist.destroy_process_group()


class _LanguageModel(MegatronModule):
    def __init__(self):
        super().__init__(TransformerConfig(num_layers=1, hidden_size=4, num_attention_heads=1))
        self.decoder = torch.nn.ModuleDict({"base": torch.nn.Linear(4, 4, bias=False)})
        self.output_layer = torch.nn.Linear(4, 8, bias=False)


class _Provider:
    fp16 = bf16 = sequence_parallel = False

    def __init__(self):
        self.hooks = []

    def register_pre_wrap_hook(self, hook):
        self.hooks.append(hook)

    def provide_distributed_model(self, **kwargs):
        model = [_LanguageModel()]
        for hook in self.hooks:
            model = hook(model)
        return model


class _Peft:
    """Like Bridge's PEFT: freeze what exists, add adapters, and keep the trainable names for the checkpoint."""

    def __call__(self, model, training=True):
        model[0].requires_grad_(False)
        model[0].decoder["adapter"] = torch.nn.Linear(4, 4, bias=False)
        return model

    def set_params_to_save(self, model):
        self.params_to_save = {name for name, param in model[0].named_parameters() if param.requires_grad}

    def filter(self, state_dict):
        return {k: {n: v for n, v in sd.items() if n in self.params_to_save} for k, sd in state_dict.items()}


class _Bridge:
    """Like Bridge: with a base model, parameters that its files do not list are left out of an export."""

    def __init__(self, base=None):
        self.listed = _hf_keys(base) if base else None
        lookup = {name: SimpleNamespace(hf_param=hf_name) for name, hf_name in HF_NAMES.items()}.get
        self._model_bridge = SimpleNamespace(mapping_registry=lambda: SimpleNamespace(megatron_to_hf_lookup=lookup))

    @classmethod
    def from_hf_config(cls, config):
        return cls()

    def save_hf_weights(self, model, path, strict=True):
        state = model[0].state_dict()
        names = {name: hf_name for name, hf_name in HF_NAMES.items() if self.listed is None or hf_name in self.listed}
        save_file({hf_name: state[name] for name, hf_name in names.items()}, f"{path}/model.safetensors")

    def load_hf_weights(self, model, path):
        saved = load_file(f"{path}/model.safetensors")
        state = {name: saved[hf_name] for name, hf_name in HF_NAMES.items() if hf_name in saved}
        model[0].load_state_dict(state, strict=False)

    def save_hf_adapter(self, *args, **kwargs):
        pass


def _hf_keys(path):
    with safe_open(f"{path}/model.safetensors", "pt") as f:
        return list(f.keys())


def _sharded(name, state):
    return ShardedTensor.from_rank_offsets(name, state[name])


@pytest.fixture(autouse=True)
def _bridge_modules(monkeypatch):
    # megatron.core calls these in every save
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")

    def create_peft_hook(peft, training):
        def hook(model):
            model = peft(model, training=training)
            peft.set_params_to_save(model)
            return model

        return hook

    def load_peft_adapter_checkpoint(model, path, peft, strict):
        state = load_dist_checkpointing(peft.filter({"model": model[0].sharded_state_dict()}), str(path))
        model[0].load_state_dict(state["model"], strict=strict)

    def make_value_model(hidden_size, sequence_parallel):
        def hook(model):
            model[0].output_layer = torch.nn.Linear(hidden_size, 1, bias=False)
            return model

        return hook

    modules = {
        "megatron.bridge.peft.utils": dict(
            create_peft_hook=create_peft_hook, load_peft_adapter_checkpoint=load_peft_adapter_checkpoint
        ),
        "megatron.bridge.training.checkpointing": dict(
            apply_peft_adapter_filter_to_state_dict=lambda state_dict, peft: peft.filter(state_dict)
        ),
        "megatron.bridge.training.utils.config_utils": dict(create_ddp_config=lambda **kwargs: None),
        "megatron.bridge.models.hf_pretrained.state": dict(
            SafeTensorsStateSource=lambda path: SimpleNamespace(get_all_keys=lambda: _hf_keys(path))
        ),
        "verl.workers.engine.megatron.models.bridge": dict(
            AutoBridge=_Bridge, make_value_model=make_value_model, freeze_moe_router=lambda model: model
        ),
    }
    for name, members in modules.items():
        module = types.ModuleType(name)
        vars(module).update(members)
        monkeypatch.setitem(sys.modules, name, module)


def _build(value=True, peft=None, adapter_path=None):
    model, _ = mu.make_megatron_module(
        mu.McoreModuleWrapperConfig(is_value_model=value, wrap_with_ddp=False),
        SimpleNamespace(hidden_size=4, rope_theta=1e4),
        bridge=object(),
        provider=_Provider(),
        peft_cls=peft,
        peft_config={"adapter_path": adapter_path},
    )
    return model


@pytest.fixture
def critic(tmp_path):
    """Build a critic on a model with tied embeddings, whose files list no lm_head.weight, and its manager."""
    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.decoder.weight": torch.ones(4, 4)}, base / "model.safetensors")

    def build(lora, use_dist_checkpointing=False):
        peft = _Peft() if lora else None
        model = _build(peft=peft)
        manager = cm.MegatronCheckpointManager(
            config=SimpleNamespace(model=SimpleNamespace(path=str(base))),
            checkpoint_config=CheckpointConfig(save_contents=["model"], load_contents=["model"]),
            model_config=None,
            transformer_config=None,
            role="critic",
            model=model,
            arch="LlamaForCausalLM",
            hf_config=MagicMock(name_or_path=None),
            param_dtype=torch.float32,
            share_embeddings_and_output_weights=False,
            processing_class=None,
            optimizer=MagicMock(),
            optimizer_scheduler=None,
            use_distributed_optimizer=False,
            use_dist_checkpointing=use_dist_checkpointing,
            bridge=_Bridge(base),
            peft_cls=peft,
        )
        return model[0].state_dict(), manager

    return build


HEAD, ADAPTER = "output_layer.weight", "decoder.adapter.weight"


@pytest.mark.parametrize("use_dist_checkpointing", [False, True])
@pytest.mark.parametrize("lora", [False, True])
def test_checkpoint_restores_value_head(critic, tmp_path, lora, use_dist_checkpointing):
    trained, manager = critic(lora, use_dist_checkpointing)
    manager.save_checkpoint(str(tmp_path / "ckpt"))
    resumed, manager = critic(lora, use_dist_checkpointing)
    manager.load_checkpoint(str(tmp_path / "ckpt"))
    assert torch.equal(resumed[HEAD], trained[HEAD])


@pytest.mark.parametrize("lora", [False, True])
def test_checkpoint_without_value_head_loads_with_a_warning(critic, tmp_path, caplog, lora):
    """Checkpoints of older versions: everything else is restored and the new head stays."""
    trained, _ = critic(lora)
    path = tmp_path / "ckpt" / "model" / ("dist_ckpt" if lora else "huggingface")
    path.mkdir(parents=True)
    if lora:
        save_dist_checkpointing({"model": {ADAPTER: _sharded(ADAPTER, trained)}}, str(path))
    else:
        save_file({"model.decoder.weight": trained["decoder.base.weight"]}, path / "model.safetensors")

    resumed, manager = critic(lora)
    new_head = resumed[HEAD].clone()
    with caplog.at_level(logging.WARNING, logger=cm.logger.name):
        manager.load_checkpoint(str(tmp_path / "ckpt"))
    name = ADAPTER if lora else "decoder.base.weight"
    assert torch.equal(resumed[name], trained[name]) and torch.equal(resumed[HEAD], new_head)
    assert "no value head" in caplog.text


@pytest.mark.parametrize("from_critic", [True, False])
@pytest.mark.parametrize("lora", [False, True])
def test_warm_start_loads_value_head_only_from_a_critic(tmp_path, lora, from_critic):
    """``lora.adapter_path`` and ``dist_checkpointing_path`` accept a critic or a language model."""
    peft = _Peft() if lora else None
    source = _build(value=from_critic, peft=peft)[0]
    state = {"model": source.sharded_state_dict()}
    save_dist_checkpointing(peft.filter(state) if lora else state, str(tmp_path))

    if lora:
        peft = _Peft()
        model = _build(peft=peft, adapter_path=str(tmp_path))
        assert HEAD in peft.params_to_save
    else:
        model = _build()
        mu.load_mcore_dist_weights(model, str(tmp_path), is_value_model=True)
    name = ADAPTER if lora else "decoder.base.weight"
    assert torch.equal(model[0].state_dict()[name], source.state_dict()[name])
    if from_critic:
        assert torch.equal(model[0].output_layer.weight, source.output_layer.weight)


def test_warm_start_from_a_critic_with_a_key_prefix(tmp_path):
    source, model = _build()[0], _build()
    save_dist_checkpointing(source.sharded_state_dict(prefix="module."), str(tmp_path))
    mu.load_mcore_dist_weights(model, str(tmp_path), is_value_model=True, prefix="module.")
    assert torch.equal(model[0].output_layer.weight, source.output_layer.weight)
