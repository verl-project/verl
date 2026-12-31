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

from verl.checkpoint_engine.delta_sync.sparse_gather import shard_delta_indices


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape,coords,offset",
    [
        ((4, 8), [(1, 3), (3, 6)], 10),
        ((2, 3, 4), [(0, 2, 1), (1, 1, 3)], 100),
    ],
)
def test_shard_delta_indices_multidim_shards(dtype, shape, coords, offset):
    """Multi-dimensional shards must return flat 1D global indices and scalar values."""
    snap = torch.arange(torch.tensor(shape).prod().item(), dtype=dtype).reshape(shape)
    new = snap.clone()
    expected_flat = []
    for idx in coords:
        new[idx] = new[idx] + 1.0
        expected_flat.append(offset + sum(i * s for i, s in zip(idx, snap.stride(), strict=True)))

    gidx, gval = shard_delta_indices(new, snap, offset)

    assert gidx.dtype == torch.int64
    assert gval.dtype == dtype
    assert gval.shape == (len(coords),)
    assert torch.equal(gidx, torch.tensor(expected_flat, dtype=torch.int64))

    flat_new = new.contiguous().reshape(-1)
    local_idx = gidx - offset
    int_dtype = torch.int16 if dtype == torch.bfloat16 else torch.int32
    assert torch.equal(gval.view(int_dtype), flat_new[local_idx].view(int_dtype))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_shard_delta_indices_non_contiguous_shards(dtype):
    """Non-contiguous (transposed and strided) shards must diff cleanly by logical flat position."""
    base_snap = torch.arange(24, dtype=dtype).reshape(4, 6)
    base_new = base_snap.clone()
    base_new[1, 2] = base_new[1, 2] + 2.0
    snap_t = base_snap.t()  # shape (6, 4), non-contiguous
    new_t = base_new.t()  # shape (6, 4), non-contiguous
    assert not snap_t.is_contiguous() and not new_t.is_contiguous()

    gidx, gval = shard_delta_indices(new_t, snap_t, offset=7)
    # Element (2, 1) in (6, 4) is logical flat index 2 * 4 + 1 = 9, value base_snap[1, 2] + 2 = 10.
    assert gval.shape == (1,)
    assert gidx.tolist() == [7 + 9]
    assert torch.equal(gval, new_t.contiguous().reshape(-1)[9:10])

    # Strided 1D non-contiguous slice.
    strided_snap = torch.arange(20, dtype=dtype)[::2]
    strided_new = strided_snap.clone()
    strided_new[4] = strided_new[4] + 3.0
    assert not strided_snap.is_contiguous()

    sgidx, sgval = shard_delta_indices(strided_new, strided_snap, offset=5)
    assert sgval.shape == (1,)
    assert sgidx.tolist() == [9]
    assert torch.equal(sgval, strided_new.contiguous()[4:5])


def test_shard_delta_indices_bytewise_nan_and_signed_zero_2d():
    """Bit-identical NaNs are unchanged while -0.0 vs +0.0 is detected on 2D shards."""
    snap = torch.tensor([[1.0, float("nan")], [-0.0, 2.0]], dtype=torch.float32)
    same = snap.clone()
    gidx_empty, gval_empty = shard_delta_indices(same, snap, offset=10)
    assert gidx_empty.numel() == 0
    assert gval_empty.numel() == 0

    new = snap.clone()
    new[1, 0] = 0.0
    gidx, gval = shard_delta_indices(new, snap, offset=10)
    assert gidx.tolist() == [12]
    assert gval.shape == (1,)
    assert gval.item() == 0.0


def test_shard_delta_indices_empty_shape_and_dtype_mismatch():
    """Empty shards return empty 1D results; shape or dtype mismatches raise ValueError."""
    empty_snap = torch.empty((0, 4), dtype=torch.bfloat16)
    empty_new = empty_snap.clone()
    gidx, gval = shard_delta_indices(empty_new, empty_snap, offset=16)
    assert gidx.shape == (0,) and gidx.dtype == torch.int64
    assert gval.shape == (0,) and gval.dtype == torch.bfloat16

    with pytest.raises(ValueError, match="shape"):
        shard_delta_indices(torch.zeros(2, 3), torch.zeros(3, 2), offset=0)

    with pytest.raises(ValueError, match="dtype"):
        shard_delta_indices(torch.zeros((2, 3), dtype=torch.bfloat16), torch.zeros((2, 3), dtype=torch.float16), 0)
