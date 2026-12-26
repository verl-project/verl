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

"""Tests for scripts/veomni/moe_split.py.

The script depends on the optional ``veomni`` package, so the tests stub
``veomni.models`` before loading the script and drive main() end-to-end
against a real safetensors checkpoint directory.
"""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "veomni" / "moe_split.py"

NUM_EXPERTS = 4


def _expected_stacked(layer_index: int) -> torch.Tensor:
    """The stacked tensor _write_merged_checkpoint stores for a MoE layer."""
    return torch.arange(NUM_EXPERTS * 2, dtype=torch.float32).reshape(NUM_EXPERTS, 2) + layer_index


def _write_merged_checkpoint(path: Path, num_hidden_layers: int, first_k_dense_replace: int) -> Path:
    """A merged checkpoint in the format moe_merge.py produces."""
    tensors = {}
    for i in range(num_hidden_layers):
        if i < first_k_dense_replace:
            tensors[f"model.layers.{i}.mlp.gate_proj.weight"] = torch.zeros(2)
            continue
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tensors[f"model.layers.{i}.mlp.experts.{proj}"] = _expected_stacked(i)
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "model-00001-of-00001.safetensors"))
    return path


@pytest.fixture
def moe_split_module(monkeypatch):
    """Load scripts/veomni/moe_split.py with veomni.models stubbed out."""
    captured = {}
    models_stub = types.ModuleType("veomni.models")
    models_stub.build_tokenizer = lambda path: object()
    models_stub.save_model_weights = lambda out_dir, state_dict, model_assets=None: captured.update(
        path=out_dir, state_dict=state_dict
    )
    veomni_stub = types.ModuleType("veomni")
    veomni_stub.models = models_stub
    monkeypatch.setitem(sys.modules, "veomni", veomni_stub)
    monkeypatch.setitem(sys.modules, "veomni.models", models_stub)

    spec = importlib.util.spec_from_file_location("moe_split_under_test", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, captured


def _run_split(moe_split, captured, monkeypatch, tmp_path, config):
    merged_path = _write_merged_checkpoint(
        tmp_path / "merged", config.num_hidden_layers, getattr(config, "first_k_dense_replace", 0)
    )
    monkeypatch.setattr(moe_split, "AutoConfig", SimpleNamespace(from_pretrained=lambda path: config))
    # main() switches the process-wide default dtype to bfloat16; restore it in a
    # finally block (also covering the RuntimeError path) so the change cannot leak
    # into other tests running in the same pytest process.
    previous_dtype = torch.get_default_dtype()
    try:
        moe_split.main(str(merged_path), str(tmp_path / "split"))
    finally:
        torch.set_default_dtype(previous_dtype)
    return captured["state_dict"]


def test_split_supports_deepseek_style_config(moe_split_module, monkeypatch, tmp_path):
    moe_split, captured = moe_split_module
    config = SimpleNamespace(n_routed_experts=NUM_EXPERTS, num_hidden_layers=3, first_k_dense_replace=1)
    state_dict = _run_split(moe_split, captured, monkeypatch, tmp_path, config)

    # MoE layers (1, 2) are unstacked into per-expert weights
    for i in (1, 2):
        for j in range(NUM_EXPERTS):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                key = f"model.layers.{i}.mlp.experts.{j}.{proj}.weight"
                assert torch.equal(state_dict[key], _expected_stacked(i)[j])
        for proj in ("gate_proj", "up_proj", "down_proj"):
            assert f"model.layers.{i}.mlp.experts.{proj}" not in state_dict

    # the dense layer (0) passes through untouched
    assert torch.equal(state_dict["model.layers.0.mlp.gate_proj.weight"], torch.zeros(2))


def test_split_supports_qwen3moe_style_config(moe_split_module, monkeypatch, tmp_path):
    moe_split, captured = moe_split_module
    config = SimpleNamespace(num_experts=NUM_EXPERTS, num_hidden_layers=2)
    state_dict = _run_split(moe_split, captured, monkeypatch, tmp_path, config)

    for i in range(2):
        for j in range(NUM_EXPERTS):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                key = f"model.layers.{i}.mlp.experts.{j}.{proj}.weight"
                assert torch.equal(state_dict[key], _expected_stacked(i)[j])
        for proj in ("gate_proj", "up_proj", "down_proj"):
            assert f"model.layers.{i}.mlp.experts.{proj}" not in state_dict


def test_split_raises_on_unknown_config(moe_split_module, monkeypatch, tmp_path):
    moe_split, captured = moe_split_module
    config = SimpleNamespace(num_hidden_layers=1)
    with pytest.raises(RuntimeError, match="could not find how many experts"):
        _run_split(moe_split, captured, monkeypatch, tmp_path, config)
