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

import torch

from verl.utils.tensor import torch_functional
from verl.utils.tensor.torch_functional import logprobs_from_logits, logprobs_from_logits_v2

# more rows than one log_softmax chunk
_ROWS = 2100


def _reference(logits, labels, temperature=None):
    logits = logits.float()
    if temperature is not None:
        logits = logits / temperature.unsqueeze(-1)
    return torch.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def test_batch_invariant_formula_is_fp32_log_softmax_gather():
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 11, dtype=torch.bfloat16)
    labels = torch.randint(0, 11, (3, 5))
    out = logprobs_from_logits(logits, labels, batch_invariant=True)
    assert out.dtype == torch.float32
    assert out.shape == labels.shape
    assert torch.equal(out, _reference(logits, labels))


def test_batch_invariant_formula_differs_from_bf16_path():
    torch.manual_seed(0)
    logits = torch.randn(4, 64, dtype=torch.bfloat16) * 8
    labels = torch.randint(0, 64, (4,))
    native = logprobs_from_logits_v2(logits, labels)
    assert native.dtype == torch.bfloat16
    assert not torch.equal(native.float(), logprobs_from_logits(logits, labels, batch_invariant=True))


def test_chunked_rows_match_whole_tensor_bitwise():
    torch.manual_seed(0)
    logits = torch.randn(_ROWS, 256, dtype=torch.bfloat16) * 4
    labels = torch.randint(0, 256, (_ROWS,))
    assert torch.equal(logprobs_from_logits(logits, labels, batch_invariant=True), _reference(logits, labels))


def test_backward_matches_reference_without_keeping_fp32_log_softmax():
    torch.manual_seed(0)
    logits = (torch.randn(_ROWS, 256, dtype=torch.bfloat16) * 4).requires_grad_()
    labels = torch.randint(0, 256, (_ROWS,))
    ref_logits = logits.detach().clone().requires_grad_()
    grad_out = torch.randn(_ROWS)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append((t.dtype, tuple(t.shape))) or t, lambda t: t):
        out = logprobs_from_logits(logits, labels, batch_invariant=True)
    out.backward(grad_out)
    ref = _reference(ref_logits, labels)
    ref.backward(grad_out)
    assert torch.equal(out, ref.detach())
    assert torch.equal(logits.grad, ref_logits.grad)
    assert (torch.float32, (2048, 256)) not in saved, saved


def test_temperature_divides_the_fp32_logits_like_the_vllm_sampler():
    # vLLM casts the logits to fp32, then divides by the fp32 temperature.
    torch.manual_seed(0)
    logits = torch.randn(_ROWS, 256, dtype=torch.bfloat16) * 4
    labels = torch.randint(0, 256, (_ROWS,))
    temperature = torch.full((_ROWS,), 0.7)
    ref = _reference(logits, labels, temperature)
    assert torch.equal(logprobs_from_logits(logits, labels, batch_invariant=True, temperature=temperature), ref)
    bf16_scaled = logits / temperature.unsqueeze(-1).to(logits.dtype)
    assert not torch.equal(logprobs_from_logits(bf16_scaled, labels, batch_invariant=True), ref)


def test_greedy_temperature_reports_unscaled_log_probs_like_the_vllm_sampler():
    # vLLM samples greedily below a temperature of 1e-5 and reports the log-probs of the unscaled fp32 logits.
    torch.manual_seed(0)
    logits = torch.randn(6, 64, dtype=torch.bfloat16) * 4
    labels = torch.randint(0, 64, (6,))
    temperature = torch.tensor([0.0, 1e-6, 0.0, 1.0, 0.0, 0.0])
    out = logprobs_from_logits(logits, labels, batch_invariant=True, temperature=temperature)
    assert torch.equal(out, _reference(logits, labels))


def _v2_rowwise_reference(logits, labels):
    # The pre-#9374 implementation: one iteration per leading-dimension slice.
    if logits.dtype in [torch.float32, torch.float64]:
        logits_labels = torch.gather(logits, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        logsumexp_values = torch.stack([torch.logsumexp(logit, dim=-1) for logit in logits])
        return logits_labels - logsumexp_values
    return torch.stack(
        [
            torch.log_softmax(row_logits, dim=-1).gather(dim=-1, index=row_labels.unsqueeze(-1)).squeeze(-1)
            for row_logits, row_labels in zip(logits, labels, strict=True)
        ]
    )


def test_v2_chunked_rows_match_rowwise_reference(monkeypatch):
    # 64 elements per chunk over a 32-wide vocab forces 2-row chunks, so the
    # 2-D remove-padding shape and the 3-D shape both cross chunk boundaries.
    monkeypatch.setattr(torch_functional, "_LOGPROBS_V2_CHUNK_ELEMENTS", 64)
    torch.manual_seed(0)
    for dtype in [torch.bfloat16, torch.float32]:
        for shape in [(37, 32), (3, 5, 32)]:
            logits = torch.randn(shape, dtype=dtype) * 4
            labels = torch.randint(0, 32, shape[:-1])
            out = logprobs_from_logits_v2(logits, labels)
            assert out.shape == labels.shape
            assert out.dtype == dtype
            assert torch.equal(out, _v2_rowwise_reference(logits, labels))


def test_v2_chunked_backward_matches_rowwise_reference(monkeypatch):
    monkeypatch.setattr(torch_functional, "_LOGPROBS_V2_CHUNK_ELEMENTS", 64)
    torch.manual_seed(0)
    logits = (torch.randn(37, 32, dtype=torch.bfloat16) * 4).requires_grad_()
    labels = torch.randint(0, 32, (37,))
    ref_logits = logits.detach().clone().requires_grad_()
    grad_out = torch.randn(37, dtype=torch.bfloat16)
    logprobs_from_logits_v2(logits, labels).backward(grad_out)
    _v2_rowwise_reference(ref_logits, labels).backward(grad_out)
    assert torch.equal(logits.grad, ref_logits.grad)


def test_v2_empty_rows():
    logits = torch.empty(0, 32, dtype=torch.bfloat16)
    labels = torch.empty(0, dtype=torch.long)
    out = logprobs_from_logits_v2(logits, labels)
    assert out.shape == (0,)
    assert out.dtype == torch.bfloat16


def test_v2_non_contiguous_leading_slice_matches_reference(monkeypatch):
    # logits[:, 1:3, :] cannot flatten to a view, so the chunker must take
    # the leading-dim path instead of copying the whole slice up front.
    monkeypatch.setattr(torch_functional, "_LOGPROBS_V2_CHUNK_ELEMENTS", 64)
    torch.manual_seed(0)
    base_logits = torch.randn(3, 5, 32, dtype=torch.bfloat16) * 4
    base_labels = torch.randint(0, 32, (3, 5))
    logits = base_logits[:, 1:3, :]
    labels = base_labels[:, 1:3]
    out = logprobs_from_logits_v2(logits, labels)
    assert out.shape == labels.shape
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, _v2_rowwise_reference(logits, labels))


def test_v2_non_contiguous_backward_matches_reference(monkeypatch):
    monkeypatch.setattr(torch_functional, "_LOGPROBS_V2_CHUNK_ELEMENTS", 64)
    torch.manual_seed(0)
    base_logits = (torch.randn(3, 5, 32, dtype=torch.bfloat16) * 4).requires_grad_()
    base_labels = torch.randint(0, 32, (3, 5))
    logits = base_logits[:, 1:3, :]
    labels = base_labels[:, 1:3]
    ref_logits = logits.detach().clone().requires_grad_()
    grad_out = torch.randn(3, 2, dtype=torch.bfloat16)
    logprobs_from_logits_v2(logits, labels).backward(grad_out)
    _v2_rowwise_reference(ref_logits, labels).backward(grad_out)
    assert torch.equal(base_logits.grad[:, 1:3, :], ref_logits.grad)


def test_v2_empty_rows_backward():
    # (2, 0, 32) with requires_grad: sum().backward() must work and the
    # gradient must stay connected to logits (new_empty would detach it).
    logits = torch.empty(2, 0, 32, dtype=torch.bfloat16).requires_grad_()
    labels = torch.empty(2, 0, dtype=torch.long)
    out = logprobs_from_logits_v2(logits, labels)
    assert out.shape == (2, 0)
    assert out.dtype == torch.bfloat16
    out.sum().backward()
    assert logits.grad is not None
    assert logits.grad.shape == logits.shape


def test_v2_empty_rows_autocast_dtype():
    # Under autocast the non-empty bf16 path returns fp32 (log_softmax runs
    # in fp32); the empty result must match it instead of inheriting bf16.
    logits = torch.empty(2, 0, 32, dtype=torch.bfloat16)
    labels = torch.empty(2, 0, dtype=torch.long)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = logprobs_from_logits_v2(logits, labels)
        ref = logprobs_from_logits_v2(torch.randn(2, 3, 32, dtype=torch.bfloat16), torch.randint(0, 32, (2, 3)))
    assert out.shape == (2, 0)
    assert out.dtype == ref.dtype


def test_v2_chunks_never_exceed_chunk_rows(monkeypatch):
    # rows_per_first > chunk_rows: base (2, 10, 32) sliced [:, :7, :] is
    # non-contiguous with 7 rows per first-dim slice, while 64 chunk
    # elements over a 32-wide vocab allow only 2 rows per chunk. Splitting
    # along the first leading dim alone would yield whole 7-row slices;
    # every chunk must now hold at most chunk_rows rows.
    monkeypatch.setattr(torch_functional, "_LOGPROBS_V2_CHUNK_ELEMENTS", 64)
    torch.manual_seed(0)
    base_logits = torch.randn(2, 10, 32, dtype=torch.bfloat16) * 4
    base_labels = torch.randint(0, 32, (2, 10))
    logits = base_logits[:, :7, :]
    labels = base_labels[:, :7]
    chunk_rows = 64 // 32
    for chunk_logits, chunk_labels in torch_functional._iter_logprobs_v2_chunks(logits, labels, chunk_rows, 32):
        assert chunk_logits.numel() // 32 <= chunk_rows
        assert chunk_logits.shape[-1] == 32
        assert chunk_labels.shape == chunk_logits.shape[:-1]
    out = logprobs_from_logits_v2(logits, labels)
    assert out.shape == labels.shape
    assert torch.equal(out, _v2_rowwise_reference(logits, labels))


def test_v2_non_contiguous_fp32_chunks_share_storage_and_backward(monkeypatch):
    # fp32 takes the logsumexp path, which saves its input for backward.
    # Non-contiguous chunks must stay views of the caller's tensor:
    # flattening a chunk to 2-D would copy it and logsumexp would retain
    # every copy until backward, adding up to the whole selected slice.
    monkeypatch.setattr(torch_functional, "_LOGPROBS_V2_CHUNK_ELEMENTS", 64)
    torch.manual_seed(0)
    base_logits = (torch.randn(3, 5, 32, dtype=torch.float32) * 4).requires_grad_()
    base_labels = torch.randint(0, 32, (3, 5))
    logits = base_logits[:, 1:3, :]
    labels = base_labels[:, 1:3]
    for chunk_logits, _ in torch_functional._iter_logprobs_v2_chunks(logits, labels, 2, 32):
        assert chunk_logits.untyped_storage().data_ptr() == base_logits.untyped_storage().data_ptr()
    ref_logits = logits.detach().clone().requires_grad_()
    grad_out = torch.randn(3, 2, dtype=torch.float32)
    out = logprobs_from_logits_v2(logits, labels)
    assert torch.equal(out, _v2_rowwise_reference(logits, labels))
    out.backward(grad_out)
    _v2_rowwise_reference(ref_logits, labels).backward(grad_out)
    assert torch.equal(base_logits.grad[:, 1:3, :], ref_logits.grad)
