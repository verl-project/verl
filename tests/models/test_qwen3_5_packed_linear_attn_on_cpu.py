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

from verl.models.transformers.qwen3_5 import _call_accepts_kwarg, _packed_chunk_gated_delta_rule


def _stateful_rule_with_var_kwargs(query, key, value, g=None, beta=None, **kwargs):
    """Pure-PyTorch stateful recurrence with **kwargs (like transformers' torch_chunk_gated_delta_rule)."""
    del key, g, beta, kwargs
    # Cumsum along seq_len leaks state from earlier samples if packed samples are not split.
    return torch.cumsum(query + value, dim=1), None


def test_call_accepts_kwarg_requires_explicit_parameter():
    assert not _call_accepts_kwarg(_stateful_rule_with_var_kwargs, "cu_seqlens")
    assert not _call_accepts_kwarg(_stateful_rule_with_var_kwargs, "cp_context")

    def fla_like(query, key, value, g=None, beta=None, cu_seqlens=None, cu_seqlens_cpu=None, **kwargs):
        return query, None

    assert _call_accepts_kwarg(fla_like, "cu_seqlens")
    assert _call_accepts_kwarg(fla_like, "cu_seqlens_cpu")
    assert not _call_accepts_kwarg(fla_like, "cp_context")


def test_packed_chunk_gated_delta_rule_splits_when_callee_only_has_var_kwargs():
    torch.manual_seed(0)
    l1, l2 = 5, 7
    total = l1 + l2
    q = torch.randn(1, total, 2, 4)
    k = torch.randn(1, total, 2, 4)
    v = torch.randn(1, total, 2, 4)
    g = torch.randn(1, total, 2)
    beta = torch.rand(1, total, 2)
    cu_seqlens = torch.tensor([0, l1, total], dtype=torch.long)

    packed_out, _ = _packed_chunk_gated_delta_rule(
        _stateful_rule_with_var_kwargs, q, k, v, g, beta, cu_seqlens, cu_seqlens
    )
    ref1, _ = _stateful_rule_with_var_kwargs(q[:, :l1], k[:, :l1], v[:, :l1], g=g[:, :l1], beta=beta[:, :l1])
    ref2, _ = _stateful_rule_with_var_kwargs(q[:, l1:], k[:, l1:], v[:, l1:], g=g[:, l1:], beta=beta[:, l1:])

    torch.testing.assert_close(packed_out[:, :l1], ref1)
    torch.testing.assert_close(packed_out[:, l1:], ref2)


def test_packed_chunk_gated_delta_rule_passes_explicit_cu_seqlens_directly():
    calls = []

    def fla_like(query, key, value, g=None, beta=None, cu_seqlens=None, cu_seqlens_cpu=None, **kwargs):
        calls.append((query.shape[1], cu_seqlens, cu_seqlens_cpu))
        return query, None

    q = torch.randn(1, 10, 2, 4)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    g = torch.randn(1, 10, 2)
    beta = torch.rand(1, 10, 2)
    cu_seqlens = torch.tensor([0, 4, 10], dtype=torch.long)

    _packed_chunk_gated_delta_rule(fla_like, q, k, v, g, beta, cu_seqlens, cu_seqlens)
    assert len(calls) == 1
    assert calls[0][0] == 10
    assert torch.equal(calls[0][1], cu_seqlens)


def test_packed_chunk_gated_delta_rule_rejects_cp_context_without_explicit_param():
    q = torch.randn(1, 6, 2, 4)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    g = torch.randn(1, 6, 2)
    beta = torch.rand(1, 6, 2)
    cu_seqlens = torch.tensor([0, 6], dtype=torch.long)

    with pytest.raises(NotImplementedError, match="cp_context"):
        _packed_chunk_gated_delta_rule(
            _stateful_rule_with_var_kwargs, q, k, v, g, beta, cu_seqlens, cu_seqlens, cp_context=object()
        )