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

"""Tests for the non-DTensor merge path of scripts/legacy_model_merger.py.

FSDP only wraps sharded parameters in DTensors; plain checkpoint entries
(buffers such as ``inv_freq``, unwrapped parameters) are replicated in full on
every rank. The legacy merger used to ``torch.cat`` them along dim 0, silently
writing world_size-times oversized tensors into the merged checkpoint (and
crashing outright for 0-d buffers). It must now reuse
``merge_non_dtensor_shards`` from the modern merger: keep one copy when the
rank copies agree, fail loudly when they do not.

The tests drive ``_load_and_merge_state_dicts`` through real rank files; that
method only reads ``model_world_size_N_rank_k.pt`` from disk, so no ray or
torch.distributed setup is needed. The merger converts every entry to bfloat16
before merging, so the merged outputs are compared against bfloat16 expectations.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "legacy_model_merger.py"


@pytest.fixture
def merger_module():
    spec = importlib.util.spec_from_file_location("legacy_model_merger_under_test", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_rank(ckpt_dir: Path, world_size: int, rank: int, state_dict: dict):
    torch.save(state_dict, ckpt_dir / f"model_world_size_{world_size}_rank_{rank}.pt")


def _make_merger(module, ckpt_dir: Path):
    merger = module.FSDPModelMerger.__new__(module.FSDPModelMerger)
    merger.config = SimpleNamespace(local_dir=str(ckpt_dir))
    return merger


def test_world_size_one_checkpoint_keeps_zero_dim_buffer(merger_module, tmp_path):
    # torch.cat raises on 0-d tensors even with a single shard
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    param = torch.arange(6.0).reshape(2, 3)
    inv_freq = torch.tensor(-6.375)
    _write_rank(ckpt, 1, 0, {"model.layers.0.weight": param, "model.rotary_emb.inv_freq": inv_freq})

    merger = _make_merger(merger_module, ckpt)
    merged = merger._load_and_merge_state_dicts(
        world_size=1, total_shards=1, mesh_shape=(1,), mesh_dim_names=("fsdp",)
    )

    # the merger converts entries to bfloat16 before merging, so expectations follow
    assert torch.equal(merged["model.rotary_emb.inv_freq"], inv_freq.bfloat16())
    assert torch.equal(merged["model.layers.0.weight"], param.bfloat16())


def test_replicated_entries_are_not_concatenated_across_ranks(merger_module, tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    inv_freq = torch.tensor([0.061])
    scalar_buffer = torch.tensor(-6.375)
    replicated_weight = torch.arange(6.0).reshape(2, 3)
    for rank in range(2):
        _write_rank(
            ckpt,
            2,
            rank,
            {
                "model.rotary_emb.inv_freq": inv_freq,
                "model.buffer.scalar": scalar_buffer,
                "model.layers.0.weight": replicated_weight,
            },
        )

    merger = _make_merger(merger_module, ckpt)
    merged = merger._load_and_merge_state_dicts(
        world_size=2, total_shards=2, mesh_shape=(2,), mesh_dim_names=("fsdp",)
    )

    # one copy each - the old code produced a 2x-inv_freq and crashed on the scalar.
    # The merger converts entries to bfloat16 before merging, so expectations follow
    # (0.061 is not bf16-exact; comparing to the float32 original would fail even on
    # a correct merge)
    assert torch.equal(merged["model.rotary_emb.inv_freq"], inv_freq.bfloat16())
    assert merged["model.rotary_emb.inv_freq"].numel() == 1
    assert merged["model.rotary_emb.inv_freq"].dtype == torch.bfloat16
    assert torch.equal(merged["model.buffer.scalar"], scalar_buffer.bfloat16())
    assert torch.equal(merged["model.layers.0.weight"], replicated_weight.bfloat16())


def test_ranks_disagreeing_on_a_plain_entry_fails_loudly(merger_module, tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _write_rank(ckpt, 2, 0, {"model.suspicious": torch.zeros(3)})
    _write_rank(ckpt, 2, 1, {"model.suspicious": torch.ones(3)})

    merger = _make_merger(merger_module, ckpt)
    with pytest.raises(ValueError, match="'model.suspicious'.*rank 1"):
        merger._load_and_merge_state_dicts(world_size=2, total_shards=2, mesh_shape=(2,), mesh_dim_names=("fsdp",))
