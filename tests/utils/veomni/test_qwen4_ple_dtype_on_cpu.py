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

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

_UTILS_PATH = Path(__file__).parents[3] / "verl" / "workers" / "engine" / "veomni" / "utils" / "veomni_utils.py"
_SPEC = importlib.util.spec_from_file_location("_veomni_ple_dtype_utils", _UTILS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_UTILS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_UTILS)

patch_qwen4_exp_ple_output_dtype = _UTILS.patch_qwen4_exp_ple_output_dtype


class Qwen4ExpTextPLELayer(nn.Module):
    """Minimal stand-in reproducing FP32 promotion under autocast."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(4))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states.float() * self.scale


class _DummyQwen4Model(nn.Module):
    def __init__(self, model_type: str = "qwen4_exp"):
        super().__init__()
        self.config = SimpleNamespace(model_type=model_type)
        self.ple = Qwen4ExpTextPLELayer()


def test_patch_qwen4_exp_ple_output_dtype_casts_and_preserves_grad():
    model = _DummyQwen4Model("qwen4_exp")
    assert patch_qwen4_exp_ple_output_dtype(model) == 1
    # Idempotent: calling a second time does not register a duplicate hook.
    assert patch_qwen4_exp_ple_output_dtype(model) == 0

    x = torch.randn(2, 4, dtype=torch.bfloat16, requires_grad=True)
    out = model.ple(x)
    assert out.dtype == torch.bfloat16
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert model.ple.scale.grad is not None and torch.isfinite(model.ple.scale.grad).all()

    # Keyword hidden_states invocation is also handled.
    out_kw = model.ple(hidden_states=x.detach())
    assert out_kw.dtype == torch.bfloat16


def test_patch_qwen4_exp_ple_output_dtype_skips_other_models():
    model = _DummyQwen4Model("deepseek_v4")
    assert patch_qwen4_exp_ple_output_dtype(model) == 0
    x = torch.randn(2, 4, dtype=torch.bfloat16)
    assert model.ple(x).dtype == torch.float32
