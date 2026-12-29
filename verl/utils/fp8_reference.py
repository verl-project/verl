# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""Materialize Megatron's post-quantization stream for one startup check."""

import json
import shutil
from pathlib import Path


def write_reference(directory, source, weights):
    from safetensors.torch import save_file

    root = Path(directory)
    for item in Path(source).iterdir():
        if item.is_file() and item.suffix in {".json", ".py", ".model", ".txt", ".jinja", ".tiktoken"}:
            if not item.name.endswith(".index.json"):
                shutil.copyfile(item, root / item.name)

    weight_map = {}
    total_size = 0
    has_fp8 = False
    has_scale = False
    for name, tensor in weights:
        if name in weight_map:
            raise ValueError(f"Duplicate Megatron export: {name}")
        filename = f"model-{len(weight_map):06d}.safetensors"
        save_file({name: tensor.detach().cpu().contiguous()}, str(root / filename), metadata={"format": "pt"})
        weight_map[name] = filename
        total_size += tensor.numel() * tensor.element_size()
        has_fp8 |= str(tensor.dtype) == "torch.float8_e4m3fn"
        has_scale |= name.endswith(".weight_scale_inv")
    if not (has_fp8 and has_scale):
        raise ValueError("Expected native block FP8 weights and weight_scale_inv")
    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")


def replay_reference(directory, device):
    from safetensors import safe_open

    root = Path(directory)
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    for name, filename in index["weight_map"].items():
        with safe_open(str(root / filename), framework="pt", device="cpu") as shard:
            yield name, shard.get_tensor(name).to(device)
