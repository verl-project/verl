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

import pytest
import torch

from verl.workers.engine.fsdp.utils import ulysses


def _patch_sp_rank(monkeypatch, sp_size: int, sp_rank: int, default_group=None):
    group_obj = object() if default_group is None else default_group
    monkeypatch.setattr(ulysses, "get_ulysses_sequence_parallel_group", lambda: group_obj)
    monkeypatch.setattr(ulysses.dist, "get_world_size", lambda group=None: sp_size)
    monkeypatch.setattr(ulysses.dist, "get_rank", lambda group=None: sp_rank)


def test_ulysses_pad_and_slice_inputs_3d_mrope_position_ids(monkeypatch):
    """3D MRoPE position_ids of shape (3/4, 1, seq_len) must be sliced along the sequence dim."""
    input_ids = torch.tensor([[10, 11, 12, 13, 14, 15]], dtype=torch.int64)
    # 3D MRoPE position_ids: shape (3, 1, 6)
    pos_3d = torch.stack(
        [
            torch.tensor([[0, 1, 2, 3, 4, 5]]),
            torch.tensor([[0, 1, 1, 2, 2, 3]]),
            torch.tensor([[0, 1, 2, 1, 2, 3]]),
        ],
        dim=0,
    )

    per_rank_ids = []
    per_rank_pos = []
    for rank in range(2):
        _patch_sp_rank(monkeypatch, sp_size=2, sp_rank=rank)
        sliced_ids, sliced_pos, pad_size = ulysses.ulysses_pad_and_slice_inputs(
            input_ids.clone(), pos_3d.clone(), sp_size=2
        )
        assert pad_size == 0
        assert sliced_ids.shape == (1, 3)
        assert sliced_pos.shape == (3, 1, 3)
        per_rank_ids.append(sliced_ids)
        per_rank_pos.append(sliced_pos)

    assert torch.equal(torch.cat(per_rank_ids, dim=1), input_ids)
    assert torch.equal(torch.cat(per_rank_pos, dim=-1), pos_3d)

    # Also verify 4-row MRoPE with non-divisible sequence length requiring padding.
    short_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64)
    short_pos_4d = torch.arange(20, dtype=torch.int64).reshape(4, 1, 5)
    _patch_sp_rank(monkeypatch, sp_size=2, sp_rank=1)
    _, sliced_pos_4d, pad_size = ulysses.ulysses_pad_and_slice_inputs(short_ids, short_pos_4d, sp_size=2)
    assert pad_size == 1
    assert sliced_pos_4d.shape == (4, 1, 3)
    padded_expected = torch.cat([short_pos_4d, torch.zeros((4, 1, 1), dtype=torch.int64)], dim=-1)
    assert torch.equal(sliced_pos_4d, padded_expected[:, :, 3:])

    # Verify 2D position_ids (1, seq_len) continues to slice cleanly.
    pos_2d = torch.arange(6, dtype=torch.int64).unsqueeze(0)
    _patch_sp_rank(monkeypatch, sp_size=2, sp_rank=1)
    _, sliced_pos_2d, pad_size = ulysses.ulysses_pad_and_slice_inputs(input_ids.clone(), pos_2d.clone(), sp_size=2)
    assert pad_size == 0
    assert sliced_pos_2d.shape == (1, 3)
    assert torch.equal(sliced_pos_2d, pos_2d[:, 3:])


def test_slice_input_tensor_uses_explicit_group_rank_and_noop_without_group(monkeypatch):
    """slice_input_tensor must query rank/size from the passed group and no-op when no SP group is active."""
    default_group = object()
    custom_group = object()

    monkeypatch.setattr(ulysses, "get_ulysses_sequence_parallel_group", lambda: default_group)
    monkeypatch.setattr(ulysses.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(ulysses.dist, "get_rank", lambda group=None: 1 if group is custom_group else 0)

    x = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    sliced = ulysses.slice_input_tensor(x, dim=1, padding=False, group=custom_group)
    assert torch.equal(sliced, torch.tensor([[2, 3]], dtype=torch.int64))

    # When no SP group is configured and none is passed, slice_input_tensor must return x unchanged.
    monkeypatch.setattr(ulysses, "get_ulysses_sequence_parallel_group", lambda: None)
    assert torch.equal(ulysses.slice_input_tensor(x, dim=1, padding=False), x)


@pytest.mark.parametrize("shape", [(1, 3), (3, 1, 3)])
def test_ulysses_pad_preserves_position_ids_dtype(shape):
    """ulysses_pad must preserve non-int64 position_ids dtype instead of promoting to int64."""
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    num_elements = 1
    for dim in shape:
        num_elements *= dim
    position_ids = torch.arange(num_elements, dtype=torch.int32).reshape(shape)

    padded_ids, padded_pos, pad_size = ulysses.ulysses_pad(input_ids, position_ids, sp_size=2)
    assert pad_size == 1
    assert padded_ids.shape == (1, 4)
    assert padded_pos.shape == (*shape[:-1], 4)
    assert padded_pos.dtype == torch.int32
