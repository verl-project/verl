# Copyright 2026 Individual Contributor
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

import json
import weakref
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from verl.model_merger.fsdp_model_merger import FSDPModelMerger
from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.models.chunked_embedding import ChunkedEmbedding
from verl.workers.engine.fsdp.utils import checkpoint_manager
from verl.workers.engine.fsdp.utils.checkpoint_manager import FSDPCheckpointManager, FSDPConfig
from verl.workers.engine.fsdp.utils.embedding_checkpoint import (
    EmbeddingLayout,
    merge_embedding_state_dict,
    merge_embedding_stream,
    validate_embedding_resume,
)


def test_checkpoint_resume_and_export(tmp_path):
    def build_model():
        model = nn.Module()
        model.embed = ChunkedEmbedding(nn.Embedding(25, 4, padding_idx=1), 32)
        model._verl_chunked_embedding_path = "embed"
        model.other = nn.Module()
        model.other.chunks = nn.ModuleList([nn.Embedding(2, 3)])
        return model, torch.optim.AdamW(model.parameters(), lr=1e-3)

    def update(model, opt):
        opt.zero_grad()
        model.embed(torch.tensor([0, 1, 8, 20, 24])).square().sum().backward()
        opt.step()

    model, opt = build_model()
    update(model, opt)
    layout = EmbeddingLayout.from_model(model)
    path = tmp_path / "checkpoint.pt"
    torch.save((model.state_dict(), opt.state_dict()), path)
    restored, new_opt = build_model()
    state, optimizer_state = torch.load(path, weights_only=True)
    restored.load_state_dict(state)
    new_opt.load_state_dict(optimizer_state)
    update(restored, new_opt)
    update(model, opt)
    for expected, actual in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    # File order need not match row order, especially beyond index 9.
    state = dict(sorted(restored.state_dict().items()))
    merged = merge_embedding_state_dict(state, layout)
    assert set(merged) == {"embed.weight", "other.chunks.0.weight"}
    assert merged["other.chunks.0.weight"] is state["other.chunks.0.weight"]
    torch.testing.assert_close(merged["embed.weight"], model.embed(torch.arange(25)), rtol=0, atol=0)


def test_hf_stream_copies_reused_buffers_into_final_rows():
    layout = EmbeddingLayout("embed", 5, 3, 2)
    buffer = torch.empty(2, 3)

    def source():
        for i, count in ((1, 2), (0, 2), (2, 1)):
            yield f"model.embed.chunks.{i}.weight", buffer[:count].fill_(i)
        buffer.zero_()

    merged = dict(merge_embedding_stream(source(), layout, dtype=torch.bfloat16, rename=lambda key: f"model.{key}"))
    expected = (torch.arange(5) // 2)[:, None].expand(-1, 3).bfloat16()
    torch.testing.assert_close(merged["model.embed.weight"], expected, rtol=0, atol=0)


@pytest.mark.parametrize("head_first", [False, True])
def test_hf_export_releases_table_before_gathering_other_weights(tmp_path, monkeypatch, head_first):
    model = nn.Module()
    dense = nn.Embedding(5, 3)
    layers = [("embed", ChunkedEmbedding(dense, 24)), ("head", nn.Linear(3, 2, bias=False))]
    for name, layer in reversed(layers) if head_first else layers:
        model.add_module(name, layer)
    model._verl_chunked_embedding_path = "embed"
    model.get_expanded_tied_weights_keys = lambda **kwargs: {}
    engine = SimpleNamespace(
        module=model,
        model_config=SimpleNamespace(lora={}, hf_config=SimpleNamespace(model_type="llama")),
        _is_offload_param=False,
        _uses_fsdp2_cpu_offload_policy=False,
    )
    monkeypatch.setattr(transformer_impl, "fsdp_version", lambda _: 2)
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(transformer_impl, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    tensors, _ = transformer_impl.FSDPEngine._get_per_tensor_param(engine)
    saved = []
    save_file = checkpoint_manager.save_file

    def record(shard, *args, **kwargs):
        if "embed.weight" in shard:
            assert set(shard) == {"embed.weight"}
            saved.append(weakref.ref(shard["embed.weight"]))
        save_file(shard, *args, **kwargs)

    def stream():
        for _ in model.embed.chunks:
            yield next(tensors)
        assert len(saved) == 1 and saved[0]() is None
        yield from tensors

    monkeypatch.setattr(checkpoint_manager, "save_file", record)
    manager = FSDPCheckpointManager.__new__(FSDPCheckpointManager)
    manager.rank, manager.model, manager.hf_export_dtype = 0, model, torch.bfloat16
    manager.per_tensor_param_fn = lambda: (stream(), None)
    manager._save_hf_weights_from_per_tensor_param(str(tmp_path))
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    files = index["weight_map"]
    assert files["embed.weight"] != files["head.weight"]
    for key, param in [("embed.weight", dense.weight), ("head.weight", model.head.weight)]:
        torch.testing.assert_close(load_file(tmp_path / files[key])[key], param.bfloat16())


def test_requires_explicit_layout():
    model = nn.Module()
    model.chunks = nn.ModuleList([nn.Embedding(2, 3)])
    state = model.state_dict()
    assert merge_embedding_state_dict(state, EmbeddingLayout.from_model(model)) is state


@pytest.mark.parametrize("change", ["missing", "extra", "wrong_shape", "duplicate"])
def test_inconsistent_weights_fail(change):
    layout = EmbeddingLayout("embed", 5, 3, 3)
    state = {"embed.chunks.0.weight": torch.empty(3, 3), "embed.chunks.1.weight": torch.empty(2, 3)}
    if change == "missing":
        del state["embed.chunks.0.weight"]
    elif change == "extra":
        state["embed.chunks.2.weight"] = torch.empty(2, 3)
    elif change == "wrong_shape":
        state["embed.chunks.0.weight"] = torch.empty(4, 3)
    else:
        state["embed.weight"] = torch.empty(5, 3)
    with pytest.raises(ValueError):
        merge_embedding_state_dict(state, layout)


def test_validate_layout_before_loading_optimizer():
    layout = EmbeddingLayout("embed", 5, 3, 3)
    config = FSDPConfig(FSDP_version=2, world_size=2).to_dict(layout)
    validate_embedding_resume(config, layout, 2)
    with pytest.raises(ValueError):
        validate_embedding_resume(config, layout, 4)
    with pytest.raises(ValueError):
        validate_embedding_resume(config, EmbeddingLayout("embed", 5, 3, 4), 2)
    with pytest.raises(ValueError):
        validate_embedding_resume({"world_size": 2}, layout, 2)


def test_merger_requires_layout_aware_reader(tmp_path, monkeypatch):
    config = FSDPConfig(FSDP_version=2, world_size=1)
    assert config.to_dict() == {"FSDP_version": 2, "world_size": 1}
    layout = EmbeddingLayout("embed", 5, 3, 3)
    metadata = config.to_dict(layout)
    # Legacy mergers require this field before they can open the first shard.
    assert "world_size" not in metadata
    path = tmp_path / "fsdp_config.json"
    path.write_text(json.dumps(metadata))
    weight = torch.arange(15, dtype=torch.bfloat16).view(5, 3)
    torch.save({key: weight[rows] for key, rows in layout.chunks()}, tmp_path / "model_world_size_1_rank_0.pt")
    merger = FSDPModelMerger.__new__(FSDPModelMerger)
    merger.config = SimpleNamespace(local_dir=tmp_path, operation="merge", hf_upload=False)
    saved = {}
    monkeypatch.setattr(merger, "save_hf_model_and_tokenizer", saved.update)
    merger.merge_and_save()
    assert set(saved) == {"embed.weight"}
    torch.testing.assert_close(saved["embed.weight"], weight)

    saved.clear()
    metadata["chunked_embedding"]["version"] = 2
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Unsupported"):
        merger.merge_and_save()
    assert not saved
