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

"""CPU tests for global valid token/sequence counting across training engines."""

import ast
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import verl
from verl.workers.engine.utils import reduce_global_batch_counts

ENGINE_DIR = Path(verl.__file__).parent / "workers" / "engine"


def _discover_forward_backward_engines():
    found = []
    for path in sorted(ENGINE_DIR.rglob("*.py")):
        if path.name == "base.py":
            continue
        tree = ast.parse(path.read_text())
        fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "forward_backward_batch"]
        if fns:
            found.append((path.relative_to(ENGINE_DIR).as_posix(), fns))
    return found


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool, torch.float32, torch.bfloat16])
def test_reduce_global_batch_counts_padded_and_jagged(dtype):
    padded = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]], dtype=dtype)
    tokens, seqs = reduce_global_batch_counts(padded, device="cpu", all_reduce=False)
    assert (tokens, seqs) == (6, 2) and type(seqs) is int

    jagged = torch.nested.as_nested_tensor(
        [
            torch.tensor([1, 0, 1], dtype=dtype),
            torch.tensor([0, 0], dtype=dtype),
            torch.tensor([], dtype=dtype),
            torch.tensor([1], dtype=dtype),
            torch.tensor([0], dtype=dtype),
        ],
        layout=torch.jagged,
    )
    tokens, seqs = reduce_global_batch_counts(jagged, device="cpu", all_reduce=False)
    assert (tokens, seqs) == (3, 2) and type(seqs) is int


def test_reduce_global_batch_counts_float32_jagged_does_not_drop_rows_past_2_24():
    # A float32 prefix sum loses precision past 2^24 (16777216.0 + 1.0 == 16777216.0) and would drop trailing rows.
    jagged = torch.nested.as_nested_tensor(
        [
            torch.tensor([16777216.0], dtype=torch.float32),
            torch.tensor([1.0], dtype=torch.float32),
            torch.tensor([0.0], dtype=torch.float32),
            torch.tensor([1e-4], dtype=torch.float32),
        ],
        layout=torch.jagged,
    )
    _, seqs = reduce_global_batch_counts(jagged, device="cpu", all_reduce=False)
    assert seqs == 3 and type(seqs) is int


def test_reduce_global_batch_counts_empty_and_all_zero():
    empty_rows = torch.nested.as_nested_tensor([torch.tensor([], dtype=torch.int64)], layout=torch.jagged)
    zero_rows = torch.nested.nested_tensor_from_jagged(torch.empty(0, dtype=torch.int64), offsets=torch.tensor([0]))
    all_zero_jagged = torch.nested.as_nested_tensor(
        [torch.zeros(2, dtype=torch.int64), torch.zeros(1, dtype=torch.int64)], layout=torch.jagged
    )
    for mask in (
        empty_rows,
        zero_rows,
        all_zero_jagged,
        torch.empty((0, 4), dtype=torch.int64),
        torch.zeros(3, 4, dtype=torch.int64),
    ):
        tokens, seqs = reduce_global_batch_counts(mask, device="cpu", all_reduce=False)
        assert (tokens, seqs) == (0, 0) and type(seqs) is int


def test_reduce_global_batch_counts_uses_single_all_reduce():
    # Simulate asymmetric DP ranks: rank 0 has 3 valid seqs (5 tokens), rank 1 is all-padding (0 tokens, 0 seqs).
    rank0_mask = torch.nested.as_nested_tensor(
        [torch.tensor([1, 1, 0]), torch.tensor([1, 1]), torch.tensor([1])],
        layout=torch.jagged,
    )
    rank1_mask = torch.nested.as_nested_tensor([torch.tensor([0, 0]), torch.tensor([0])], layout=torch.jagged)
    calls = []

    def make_fake_all_reduce(peer_counts):
        def _fake(tensor, op=None, group=None):
            calls.append((tensor.shape, op, group))
            tensor.add_(peer_counts)

        return _fake

    sentinel_group = object()
    with patch("torch.distributed.all_reduce", side_effect=make_fake_all_reduce(torch.tensor([0, 0]))):
        tokens0, seqs0 = reduce_global_batch_counts(rank0_mask, device="cpu", dp_group=sentinel_group, all_reduce=True)
    with patch("torch.distributed.all_reduce", side_effect=make_fake_all_reduce(torch.tensor([5, 3]))):
        tokens1, seqs1 = reduce_global_batch_counts(rank1_mask, device="cpu", dp_group=sentinel_group, all_reduce=True)

    assert calls == [((2,), torch.distributed.ReduceOp.SUM, sentinel_group)] * 2
    assert (tokens0, seqs0) == (5, 3) and type(seqs0) is int
    assert (tokens1, seqs1) == (5, 3) and type(seqs1) is int

    with patch("torch.distributed.all_reduce") as mock_reduce:
        local_tokens, local_seqs = reduce_global_batch_counts(rank0_mask, device="cpu", all_reduce=False)
    mock_reduce.assert_not_called()
    assert (local_tokens, local_seqs) == (5, 3)


def test_engines_assign_global_batch_size_via_reduce_global_batch_counts():
    """Ensure every concrete engine implementing forward_backward_batch updates global_batch_size."""
    engines = _discover_forward_backward_engines()
    assert len(engines) >= 5, f"expected at least 5 engines, found {[name for name, _ in engines]}"

    for relpath, fns in engines:
        for fn in fns:
            calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
            assert any(getattr(c.func, "id", None) == "reduce_global_batch_counts" for c in calls), (
                f"{relpath}:{fn.lineno}: forward_backward_batch must call reduce_global_batch_counts"
            )
            assert any(
                isinstance(c.func, ast.Attribute)
                and c.func.attr == "assign_non_tensor"
                and {"batch_num_tokens", "global_batch_size"}.issubset({kw.arg for kw in c.keywords})
                for c in calls
            ), f"{relpath}:{fn.lineno}: forward_backward_batch must assign batch_num_tokens and global_batch_size"
