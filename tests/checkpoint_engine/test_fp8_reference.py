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
import importlib.util
from pathlib import Path

import pytest
import torch

module_path = Path(__file__).parents[2] / "verl/utils/fp8_reference.py"
spec = importlib.util.spec_from_file_location("fp8_reference", module_path)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def test_replay_exact_export(tmp_path):
    from safetensors.torch import load_file

    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "model.safetensors.index.json").write_text("stale")
    (source / "model.safetensors").write_bytes(b"original")
    weights = {
        "proj.weight": torch.tensor([[1.0, -0.0, -3.5]]).to(torch.float8_e4m3fn),
        "proj.weight_scale_inv": torch.tensor([[0.125]]),
        "norm.weight": torch.ones(2, dtype=torch.bfloat16),
    }
    reference.write_reference(tmp_path, source, iter(weights.items()))
    assert not (tmp_path / "model.safetensors").exists()
    assert (tmp_path / "config.json").read_text() == "{}"
    loaded = {}
    for shard in tmp_path.glob("*.safetensors"):
        loaded.update(load_file(shard))
    replay = dict(reference.replay_reference(tmp_path, "cpu"))
    assert list(replay) == list(weights)
    for name, original in weights.items():
        for actual in (loaded[name], replay[name]):
            assert actual.dtype == original.dtype
            assert torch.equal(actual.view(torch.uint8), original.view(torch.uint8))


def test_reject_incomplete_export(tmp_path):
    with pytest.raises(ValueError, match="weight_scale_inv"):
        reference.write_reference(tmp_path, tmp_path, [("proj.weight", torch.ones(1))])
