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
"""CPU regression guard for non-fused FSDP temperature scaling (verl#9086)."""

import types
from unittest.mock import patch

import pytest
import torch
from tensordict import TensorDict

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.torch_functional import (
    calculate_sum_pi_squared_from_logits,
    entropy_from_logits,
    entropy_from_logits_with_chunking,
    logprobs_from_logits,
)
from verl.workers.config.engine import FSDPEngineConfig
from verl.workers.engine.fsdp.transformer_impl import (
    FSDPEngineWithLMHead,
    _is_scalar_unit_temperature,
    _scale_logits_by_temperature,
)


@pytest.mark.parametrize("temperature", [1, 1.0])
def test_scalar_unit_temperature_is_detected(temperature):
    assert _is_scalar_unit_temperature(temperature) is True


@pytest.mark.parametrize("temperature", [0.7, 2.0, torch.tensor(1.0)])
def test_non_unit_or_tensor_temperature_uses_general_path(temperature):
    assert _is_scalar_unit_temperature(temperature) is False


def test_unit_temperature_preserves_logits_storage_and_gradient():
    base = torch.randn(1, 4, 8, requires_grad=True)
    logits_view = base.squeeze(0)

    scaled = _scale_logits_by_temperature(
        logits_view,
        torch.ones(4, 1),
        is_unit_temperature=True,
    )

    assert scaled is logits_view
    scaled.sum().backward()
    torch.testing.assert_close(base.grad, torch.ones_like(base))


def test_non_unit_temperature_is_out_of_place_and_has_correct_gradient():
    logits = torch.randn(4, 8, requires_grad=True)
    temperature = torch.full((4, 1), 0.5)

    scaled = _scale_logits_by_temperature(
        logits,
        temperature,
        is_unit_temperature=False,
    )

    assert scaled is not logits
    torch.testing.assert_close(scaled, logits * 2)
    scaled.sum().backward()
    torch.testing.assert_close(logits.grad, torch.full_like(logits, 2))


_ROWS = 2100


def _vllm_fp32_scale(logits: torch.Tensor, temperature: torch.Tensor | None) -> torch.Tensor:
    scaled = logits.float()
    if temperature is not None:
        safe_temp = torch.where(temperature < 1e-5, 1.0, temperature.float())
        scaled = scaled / safe_temp.unsqueeze(-1)
    return scaled


def _reference_log_probs(logits: torch.Tensor, labels: torch.Tensor, temperature: torch.Tensor | None) -> torch.Tensor:
    scaled = _vllm_fp32_scale(logits, temperature)
    return torch.log_softmax(scaled, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def _reference_entropy(logits: torch.Tensor, temperature: torch.Tensor | None) -> torch.Tensor:
    scaled = _vllm_fp32_scale(logits, temperature)
    pd = torch.nn.functional.softmax(scaled, dim=-1)
    return torch.logsumexp(scaled, dim=-1) - torch.sum(pd * scaled, dim=-1)


def _reference_sum_pi_squared(logits: torch.Tensor, temperature: torch.Tensor | None) -> torch.Tensor:
    scaled = _vllm_fp32_scale(logits, temperature)
    return torch.exp(torch.logsumexp(2.0 * scaled, dim=-1) - 2.0 * torch.logsumexp(scaled, dim=-1))


@pytest.mark.parametrize("temperature", [0.7, 0.6, 1e-6, 0.0])
def test_non_batch_invariant_logprobs_with_temperature_matches_vllm_fp32(temperature):
    torch.manual_seed(0)
    logits = torch.randn(_ROWS, 64, dtype=torch.bfloat16) * 4
    labels = torch.randint(0, 64, (_ROWS,))
    temp_tensor = torch.full((_ROWS,), float(temperature))

    out = logprobs_from_logits(logits, labels, batch_invariant=False, temperature=temp_tensor)
    ref = _reference_log_probs(logits, labels, temp_tensor)

    assert out.dtype == torch.float32
    assert torch.equal(out, ref)


def test_non_batch_invariant_3d_logprobs_with_temperature_chunks_cleanly():
    torch.manual_seed(1)
    bsz, seqlen, vocab = 2, 1100, 32
    logits = torch.randn(bsz, seqlen, vocab, dtype=torch.bfloat16) * 4
    labels = torch.randint(0, vocab, (bsz, seqlen))
    temp_tensor = torch.cat([torch.full((1, seqlen), 0.7), torch.full((1, seqlen), 0.6)], dim=0)

    out = logprobs_from_logits(logits, labels, batch_invariant=False, temperature=temp_tensor)
    ref = _reference_log_probs(logits, labels, temp_tensor)

    assert out.shape == (bsz, seqlen)
    assert out.dtype == torch.float32
    assert torch.equal(out, ref)


def test_non_batch_invariant_temperature_backward_does_not_save_full_fp32_chunks():
    torch.manual_seed(2)
    logits = (torch.randn(_ROWS, 128, dtype=torch.bfloat16) * 4).requires_grad_()
    labels = torch.randint(0, 128, (_ROWS,))
    temp_tensor = torch.full((_ROWS,), 0.7)
    ref_logits = logits.detach().clone().requires_grad_()
    grad_out = torch.randn(_ROWS)

    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append((t.dtype, tuple(t.shape))) or t, lambda t: t):
        out = logprobs_from_logits(logits, labels, batch_invariant=False, temperature=temp_tensor)
    out.backward(grad_out)

    ref = _reference_log_probs(ref_logits, labels, temp_tensor)
    ref.backward(grad_out)

    assert torch.equal(out, ref.detach())
    assert torch.equal(logits.grad, ref_logits.grad)
    assert (torch.float32, (2048, 128)) not in saved, saved


@pytest.mark.parametrize("temperature", [0.7, 0.6, 1.0])
@pytest.mark.parametrize("entropy_chunking", [False, True])
@pytest.mark.parametrize("entropy_checkpointing", [False, True])
def test_fsdp_prepare_model_outputs_non_fused_matches_vllm_fp32_reference(
    temperature, entropy_chunking, entropy_checkpointing
):
    torch.manual_seed(3)
    seq_lengths = torch.tensor([1100, 1000])
    total_nnz, vocab_size = int(seq_lengths.sum()), 64
    cu_seqlens = torch.cat([torch.tensor([0]), seq_lengths.cumsum(0)])
    input_ids = torch.nested.nested_tensor_from_jagged(torch.randint(0, vocab_size, (total_nnz,)), offsets=cu_seqlens)
    labels = torch.randint(0, vocab_size, (total_nnz,))
    logits_rmpad = torch.randn(total_nnz, vocab_size, dtype=torch.bfloat16) * 4

    output = types.SimpleNamespace(logits=logits_rmpad.unsqueeze(0))
    temp_rmpad = torch.full((total_nnz,), float(temperature), dtype=torch.float32)
    output_args = {
        "input_ids_rmpad_rolled": labels,
        "temperature_is_one": temperature == 1.0,
        "temperature_rmpad": temp_rmpad,
        "pad_size": 0,
    }
    micro_batch = TensorDict({"input_ids": input_ids}, batch_size=[])
    tu.assign_non_tensor(
        micro_batch,
        use_remove_padding=True,
        pad_mode=DatasetPadMode.NO_PADDING,
        calculate_entropy=True,
        calculate_sum_pi_squared=True,
    )

    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    engine.engine_config = FSDPEngineConfig(
        batch_invariant=False,
        entropy_from_logits_with_chunking=entropy_chunking,
        entropy_from_logits_chunk_size=1024,
        entropy_checkpointing=entropy_checkpointing,
    )
    engine.compute_entropy_from_logits = entropy_from_logits_with_chunking if entropy_chunking else entropy_from_logits

    model_output = FSDPEngineWithLMHead.prepare_model_outputs(engine, output, output_args, micro_batch, None)

    ref_lp = _reference_log_probs(logits_rmpad, labels, None if temperature == 1.0 else temp_rmpad)
    got_lp = model_output["log_probs"].values()
    if temperature != 1.0:
        assert got_lp.dtype == torch.float32
        assert torch.equal(got_lp, ref_lp)
        # Verify the buggy bf16-truncated temperature expression would have drifted
        old_bf16_lp = _reference_log_probs(logits_rmpad / temp_rmpad.unsqueeze(-1).to(torch.bfloat16), labels, None)
        assert not torch.equal(old_bf16_lp, ref_lp)

    ref_ent = _reference_entropy(
        logits_rmpad.float() if temperature == 1.0 else logits_rmpad,
        None if temperature == 1.0 else temp_rmpad,
    )
    got_ent = model_output["entropy"].values()
    if temperature != 1.0:
        assert torch.allclose(got_ent, ref_ent, atol=1e-5, rtol=1e-5)

    ref_pi2 = _reference_sum_pi_squared(
        logits_rmpad.float() if temperature == 1.0 else logits_rmpad, None if temperature == 1.0 else temp_rmpad
    )
    got_pi2 = model_output["sum_pi_squared"].values()
    if temperature != 1.0:
        assert torch.allclose(got_pi2, ref_pi2, atol=1e-5, rtol=1e-5)


def test_calculate_sum_pi_squared_and_entropy_with_per_sample_temperatures():
    torch.manual_seed(4)
    logits = torch.randn(_ROWS, 64, dtype=torch.bfloat16) * 2
    temp = torch.cat([torch.full((1050,), 0.7), torch.full((_ROWS - 1050,), 0.6)])

    ent = entropy_from_logits(logits, temperature=temp)
    ent_chunked = entropy_from_logits_with_chunking(logits, chunk_size=512, temperature=temp)
    ref_ent = _reference_entropy(logits, temp)
    assert torch.allclose(ent, ref_ent, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ent_chunked, ref_ent, atol=1e-5, rtol=1e-5)

    pi2 = calculate_sum_pi_squared_from_logits(logits, temperature=temp)
    ref_pi2 = _reference_sum_pi_squared(logits, temp)
    assert torch.allclose(pi2, ref_pi2, atol=1e-5, rtol=1e-5)


def test_score_centering_wiring_preserves_logits_dtype():
    seq_lengths = torch.tensor([3, 2])
    total_nnz, vocab_size = int(seq_lengths.sum()), 8
    cu_seqlens = torch.cat([torch.tensor([0]), seq_lengths.cumsum(0)])
    input_ids = torch.nested.nested_tensor_from_jagged(torch.randint(0, vocab_size, (total_nnz,)), offsets=cu_seqlens)
    raw_logits = torch.randn(total_nnz, vocab_size, dtype=torch.bfloat16) * 4
    output = types.SimpleNamespace(logits=raw_logits.unsqueeze(0))
    temp_rmpad = torch.full((total_nnz,), 0.7, dtype=torch.float32)
    output_args = {
        "input_ids_rmpad_rolled": torch.randint(0, vocab_size, (total_nnz,)),
        "temperature_is_one": False,
        "temperature_rmpad": temp_rmpad,
        "pad_size": 0,
    }
    micro_batch = TensorDict({"input_ids": input_ids}, batch_size=[])
    tu.assign_non_tensor(
        micro_batch,
        use_remove_padding=True,
        pad_mode=DatasetPadMode.NO_PADDING,
        score_centering=True,
    )
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    engine.pad_to_length = False
    engine.engine_config = types.SimpleNamespace(batch_invariant=False)

    captured = {}

    def logits_processor(student_logits, data):
        captured["student_logits"] = student_logits.squeeze(0)
        return {"sc_correction": torch.zeros(student_logits.shape[:2])}

    with patch(
        "verl.workers.engine.fsdp.transformer_impl.logprobs_from_logits", return_value=torch.zeros(total_nnz)
    ) as mock_logprobs:
        FSDPEngineWithLMHead.prepare_model_outputs(engine, output, output_args, micro_batch, logits_processor)

    assert mock_logprobs.call_args.kwargs.get("inplace_backward") is False
    assert torch.equal(mock_logprobs.call_args.kwargs["logits"], raw_logits)
    assert torch.equal(mock_logprobs.call_args.kwargs["temperature"], temp_rmpad)
    assert captured["student_logits"].dtype == raw_logits.dtype
    assert torch.equal(
        captured["student_logits"],
        raw_logits / temp_rmpad.unsqueeze(-1).clamp(min=1e-8).to(raw_logits.dtype),
    )


@pytest.mark.parametrize("use_chunking", [False, True])
def test_entropy_with_temperature_backward_does_not_save_fp32_chunks(use_chunking):
    torch.manual_seed(5)
    rows, vocab_size = 4096, 128
    logits = (torch.randn(rows, vocab_size, dtype=torch.bfloat16) * 4).requires_grad_()
    ref_logits = logits.detach().clone().requires_grad_()
    temp_tensor = torch.full((rows,), 0.7)
    grad_out = torch.randn(rows)

    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append((t.dtype, tuple(t.shape))) or t, lambda t: t):
        if use_chunking:
            out = entropy_from_logits_with_chunking(logits, chunk_size=2048, temperature=temp_tensor)
        else:
            out = entropy_from_logits(logits, temperature=temp_tensor)
    out.backward(grad_out)

    ref = _reference_entropy(ref_logits, temp_tensor)
    ref.backward(grad_out)

    assert out.dtype == torch.float32
    assert torch.allclose(out, ref.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(logits.grad, ref_logits.grad, atol=1e-3, rtol=1e-3)
    assert not any(dtype == torch.float32 and shape[-1] == vocab_size for dtype, shape in saved), saved


@pytest.mark.parametrize("entropy_checkpointing", [False, True])
def test_fsdp_prepare_model_outputs_entropy_backward_with_checkpointing(entropy_checkpointing):
    torch.manual_seed(6)
    seq_lengths = torch.tensor([1100, 1000])
    total_nnz, vocab_size = int(seq_lengths.sum()), 64
    cu_seqlens = torch.cat([torch.tensor([0]), seq_lengths.cumsum(0)])
    input_ids = torch.nested.nested_tensor_from_jagged(torch.randint(0, vocab_size, (total_nnz,)), offsets=cu_seqlens)
    labels = torch.randint(0, vocab_size, (total_nnz,))

    logits_rmpad = (torch.randn(total_nnz, vocab_size, dtype=torch.bfloat16) * 4).requires_grad_()
    ref_logits = logits_rmpad.detach().clone().requires_grad_()
    temp_rmpad = torch.full((total_nnz,), 0.7, dtype=torch.float32)

    output = types.SimpleNamespace(logits=logits_rmpad.unsqueeze(0))
    output_args = {
        "input_ids_rmpad_rolled": labels,
        "temperature_is_one": False,
        "temperature_rmpad": temp_rmpad,
        "pad_size": 0,
    }
    micro_batch = TensorDict({"input_ids": input_ids}, batch_size=[])
    tu.assign_non_tensor(
        micro_batch,
        use_remove_padding=True,
        pad_mode=DatasetPadMode.NO_PADDING,
        calculate_entropy=True,
        calculate_sum_pi_squared=False,
    )

    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    engine.engine_config = FSDPEngineConfig(
        batch_invariant=False,
        entropy_from_logits_with_chunking=False,
        entropy_from_logits_chunk_size=1024,
        entropy_checkpointing=entropy_checkpointing,
    )
    engine.compute_entropy_from_logits = entropy_from_logits

    model_output = FSDPEngineWithLMHead.prepare_model_outputs(engine, output, output_args, micro_batch, None)
    entropy_vals = model_output["entropy"].values()
    grad_out = torch.randn_like(entropy_vals)
    entropy_vals.backward(grad_out)

    ref_ent = _reference_entropy(ref_logits, temp_rmpad)
    ref_ent.backward(grad_out)

    assert entropy_vals.dtype == torch.float32
    assert torch.allclose(entropy_vals, ref_ent.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(logits_rmpad.grad, ref_logits.grad, atol=1e-3, rtol=1e-3)
