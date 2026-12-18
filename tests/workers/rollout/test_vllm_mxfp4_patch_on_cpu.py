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

import torch

from verl.workers.rollout.vllm.patch import quant_patch


def test_mxfp4_mxfp8_patch_is_not_installed_on_rocm(monkeypatch):
    # vLLM's own compressed-tensors W4A8 MXFP4 method serves these experts on ROCm. A None entry in sys.modules makes
    # any vLLM import fail, so the patch must return before touching vLLM.
    monkeypatch.setattr(torch.version, "hip", "7.0.0")
    monkeypatch.setitem(sys.modules, "vllm", None)
    assert quant_patch.install_mxfp4_mxfp8_compressed_tensors_patch() is None
