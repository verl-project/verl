# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""Tests for the LoRA adapter export of scripts/legacy_model_merger.py.

The exported adapter is scaled by ``lora_alpha / r``; the script used to write a
hardcoded ``lora_alpha: 0`` into adapter_config.json, silently making the adapter
a no-op. These tests pin the new contract: exporting a checkpoint with LoRA
parameters requires a positive --lora_alpha, and the provided value is persisted.
"""

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "legacy_model_merger.py"


@pytest.fixture
def merger_module():
    spec = importlib.util.spec_from_file_location("legacy_model_merger_under_test", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _lora_state_dict():
    """PEFT-style LoRA keys as found in a verl LoRA checkpoint, plus one base weight."""
    return {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight": torch.zeros(8, 32),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight": torch.zeros(64, 8),
        "model.layers.0.self_attn.q_proj.base_layer.weight": torch.zeros(64, 32),
    }


def _make_merger(module, tmp_path, lora_alpha):
    # BaseModelMerger.__init__ loads the model config from hf_model_config_path via
    # AutoConfig.from_pretrained, so the checkpoint dir must contain a config.json
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "vocab_size": 128,
            }
        )
    )
    config = module.ModelMergerConfig(
        operation="merge",
        backend="fsdp",
        local_dir=str(ckpt),
        hf_model_config_path=str(ckpt),
        target_dir=str(tmp_path / "out"),
        lora_alpha=lora_alpha,
    )
    return module.FSDPModelMerger(config)


def test_missing_lora_alpha_raises_with_actionable_message(merger_module, tmp_path):
    merger = _make_merger(merger_module, tmp_path, lora_alpha=None)
    state_dict = _lora_state_dict()
    with pytest.raises(ValueError, match="--lora_alpha"):
        merger.save_lora_adapter(state_dict)
    # the rejected export left the caller's dict intact, so a corrected retry is possible
    assert any("lora_" in name for name in state_dict)


@pytest.mark.parametrize("alpha", [0, -4])
def test_non_positive_lora_alpha_raises(merger_module, tmp_path, alpha):
    # lora_alpha=0 reproduces the original silent no-op: PEFT scales the adapter delta by
    # lora_alpha / r, so a zero (or negative) alpha must be rejected the same as a missing one
    merger = _make_merger(merger_module, tmp_path, lora_alpha=alpha)
    state_dict = _lora_state_dict()
    with pytest.raises(ValueError, match="--lora_alpha"):
        merger.save_lora_adapter(state_dict)
    assert any("lora_" in name for name in state_dict)


def test_lora_alpha_is_persisted_and_base_keys_are_renamed(merger_module, tmp_path):
    merger = _make_merger(merger_module, tmp_path, lora_alpha=16)
    state_dict = _lora_state_dict()

    lora_path = merger.save_lora_adapter(state_dict)

    adapter_config = json.loads((Path(lora_path) / "adapter_config.json").read_text())
    assert adapter_config["lora_alpha"] == 16
    assert adapter_config["r"] == 8  # min(lora_A rows, lora_B cols)
    assert set(adapter_config["target_modules"]) == {"q_proj"}

    adapter_tensors = load_file(str(Path(lora_path) / "adapter_model.safetensors"))
    assert len(adapter_tensors) == 2
    # exact keys: the .default suffix must be stripped, and the base_model.model. prefix
    # is kept in the exported adapter keys (only the in-memory state dict is renamed)
    assert set(adapter_tensors) == {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
    }

    # the LoRA tensors are moved out of the base state dict, and base_layer names are stripped
    assert not any("lora_" in name for name in state_dict)
    assert "model.layers.0.self_attn.q_proj.weight" in state_dict


def test_no_lora_parameters_returns_none_without_requiring_alpha(merger_module, tmp_path):
    merger = _make_merger(merger_module, tmp_path, lora_alpha=None)
    assert merger.save_lora_adapter({"model.layers.0.self_attn.q_proj.weight": torch.zeros(64, 32)}) is None


def test_merge_and_save_raises_before_merging_shards(merger_module, tmp_path):
    # the alpha check must fire on the rank-zero keys before the expensive shard merge,
    # not only in save_lora_adapter once everything is merged
    merger = _make_merger(merger_module, tmp_path, lora_alpha=None)
    ckpt = tmp_path / "ckpt"
    for rank in range(2):
        torch.save(_lora_state_dict(), ckpt / f"model_world_size_2_rank_{rank}.pt")

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("_load_and_merge_state_dicts must not run before the lora_alpha check")

    merger._load_and_merge_state_dicts = _fail_if_called
    with pytest.raises(ValueError, match="--lora_alpha"):
        merger.merge_and_save()


def test_test_operation_does_not_require_lora_alpha(merger_module, tmp_path):
    # the test operation only compares tensors and its parser has no --lora_alpha flag,
    # so the early alpha guard must not fire on a LoRA-bearing checkpoint
    merger = _make_merger(merger_module, tmp_path, lora_alpha=None)
    merger.config.operation = "test"
    merger.config.test_hf_dir = None
    ckpt = tmp_path / "ckpt"
    for rank in range(2):
        torch.save(_lora_state_dict(), ckpt / f"model_world_size_2_rank_{rank}.pt")

    merger._load_and_merge_state_dicts = lambda *args, **kwargs: {"model.layers.0.weight": torch.zeros(2, 3)}
    # the run reaches the test branch (which complains about the missing reference dir)
    # instead of failing on the missing alpha
    with pytest.raises(ValueError, match="test_hf_dir"):
        merger.merge_and_save()
