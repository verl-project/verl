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
"""Host-side THD sequence boundaries: the micro-batch upload records them, packing reads them without a sync."""

import itertools
import math

import pytest
import torch
from tensordict import TensorDict

from tests.utils.test_megatron_fp8_padding_on_cpu import _load_mcore_util_with_stubbed_megatron
from verl.utils.tensor import tensordict_utils as tu


def _nested(lengths):
    return torch.nested.nested_tensor([torch.arange(n) for n in lengths], layout=torch.jagged)


def test_upload_records_host_offsets_and_host_offsets_reads_them():
    ids = _nested([3, 5, 2])
    td = TensorDict({"input_ids": ids, "dense": torch.ones(3, 2)}, batch_size=[3])
    moved = tu.to_device_keep_host_offsets(td, "cpu")
    assert tu.host_offsets(moved["input_ids"]) == [0, 3, 8, 10]


def _reference_cu_padded(lengths, align, total_align=None, min_total=None, bucket=None):
    padded = [n + (-n) % align for n in lengths]
    cu = [0, *itertools.accumulate(padded)]
    if total_align is not None:
        cu[-1] += (-cu[-1]) % total_align
    if min_total is not None and cu[-1] < min_total:
        cu[-1] = min_total
    if bucket is not None:
        cu[-1] += (-cu[-1]) % bucket
    return cu


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("quant_align_size", [None, 16])
@pytest.mark.parametrize("pad_to_length_bucket", [None, 128])
def test_packing_boundaries_are_computed_on_the_host(monkeypatch, tp_size, quant_align_size, pad_to_length_bucket):
    util = _load_mcore_util_with_stubbed_megatron(monkeypatch, tp_size=tp_size)
    lengths = [7, 1, 33, 64]
    ids = _nested(lengths)
    _, params, _ = util.preprocess_thd_engine(
        ids, pre_process=True, quant_align_size=quant_align_size, pad_to_length_bucket=pad_to_length_bucket
    )
    align, total_align = tp_size, None
    if quant_align_size is not None:
        align, total_align = util._compute_quant_thd_align_size(tp_size, quant_align_size)
    bucket = pad_to_length_bucket
    if bucket is not None and total_align is not None:
        bucket = math.lcm(bucket, total_align)
    expected = _reference_cu_padded(lengths, align, total_align, None, bucket)
    assert params.cu_seqlens_q_padded.tolist() == expected
    assert params.cu_seqlens_q_padded.dtype == torch.int32
    # the host copy rides along for postprocess_thd_engine
    assert getattr(params.cu_seqlens_q_padded, tu.HOST_VALUES_ATTR) == expected
    assert params.max_seqlen_q == max(b - a for a, b in itertools.pairwise(expected))
