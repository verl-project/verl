# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0(the "License");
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

from verl.workers.engine.fsdp.transformer_impl import (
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


@pytest.mark.parametrize("temperature_value", [0.7, 0.6])
def test_bf16_temperature_scaling_preserves_fp32_precision(temperature_value):
    torch.manual_seed(0)
    logits = (torch.randn(16, 64, dtype=torch.bfloat16) * 4.0).requires_grad_()
    ref_logits = logits.detach().clone().requires_grad_()
    temperature = torch.full((16, 1), temperature_value, dtype=torch.float32)

    scaled = _scale_logits_by_temperature(logits, temperature, is_unit_temperature=False)
    ref = ref_logits.float() / temperature

    assert scaled.dtype == torch.float32
    assert torch.equal(scaled, ref)
    grad_out = torch.randn_like(scaled)
    scaled.backward(grad_out)
    ref.backward(grad_out)
    assert torch.equal(logits.grad, ref_logits.grad)


@pytest.mark.parametrize("temperature", [0.7, 0.6, [0.6, 0.7]])
@pytest.mark.parametrize("entropy_with_chunking", [False, True])
@pytest.mark.parametrize("entropy_checkpointing", [False, True])
def test_non_fused_prepare_model_outputs_uses_fp32_temperature_division(
    temperature, entropy_with_chunking, entropy_checkpointing
):
    import types

    from tensordict import TensorDict

    import verl.utils.tensor.torch_functional as verl_F
    from verl.utils.dataset.dataset_utils import DatasetPadMode
    from verl.utils.tensor import tensordict_utils as tu
    from verl.workers.config import FSDPEngineConfig
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    torch.manual_seed(0)
    seq_lengths = torch.tensor([4, 3])
    total_nnz, vocab_size = int(seq_lengths.sum()), 64
    cu_seqlens = torch.cat([torch.tensor([0]), seq_lengths.cumsum(0)])
    input_ids = torch.nested.nested_tensor_from_jagged(torch.randint(0, vocab_size, (total_nnz,)), offsets=cu_seqlens)
    labels = torch.randint(0, vocab_size, (total_nnz,))
    logits_rmpad = (torch.randn(total_nnz, vocab_size, dtype=torch.bfloat16) * 4.0).requires_grad_()

    if isinstance(temperature, list):
        temp_rmpad = torch.tensor([temperature[0]] * 4 + [temperature[1]] * 3, dtype=torch.float32)
    else:
        temp_rmpad = torch.full((total_nnz,), temperature, dtype=torch.float32)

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
        calculate_sum_pi_squared=True,
        score_centering=True,
    )

    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    engine.pad_to_length = False
    engine.engine_config = FSDPEngineConfig(
        batch_invariant=False,
        entropy_from_logits_with_chunking=entropy_with_chunking,
        entropy_from_logits_chunk_size=3,
        entropy_checkpointing=entropy_checkpointing,
    )
    engine.compute_entropy_from_logits = (
        verl_F.entropy_from_logits_with_chunking if entropy_with_chunking else verl_F.entropy_from_logits
    )

    seen_student_logits = {}

    def logits_processor(student_logits, data):
        seen_student_logits["logits"] = student_logits.squeeze(0)
        return {"sc_correction": student_logits.squeeze(0).sum(dim=-1, keepdim=False).unsqueeze(0) * 0.0}

    model_output = FSDPEngineWithLMHead.prepare_model_outputs(
        engine, output, output_args, micro_batch, logits_processor
    )

    ref_scaled = logits_rmpad.detach().float() / temp_rmpad.unsqueeze(-1)
    ref_log_probs = torch.log_softmax(ref_scaled, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    ref_entropy = verl_F.entropy_from_logits(ref_scaled)
    ref_pi2 = verl_F.calculate_sum_pi_squared_from_logits(ref_scaled)

    assert torch.equal(model_output["log_probs"].values(), ref_log_probs)
    torch.testing.assert_close(model_output["entropy"].values(), ref_entropy, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(model_output["sum_pi_squared"].values(), ref_pi2, atol=1e-5, rtol=1e-5)
    assert seen_student_logits["logits"].dtype == torch.float32
    assert torch.equal(seen_student_logits["logits"].detach(), ref_scaled)


def test_non_fused_logprobs_with_temperature_chunks_and_matches_vllm_without_saving_fp32():
    from verl.utils.tensor.torch_functional import logprobs_from_logits

    torch.manual_seed(0)
    rows, vocab_size = 2100, 128
    logits = (torch.randn(rows, vocab_size, dtype=torch.bfloat16) * 4.0).requires_grad_()
    ref_logits = logits.detach().clone().requires_grad_()
    labels = torch.randint(0, vocab_size, (rows,))
    temperature = torch.full((rows,), 0.7, dtype=torch.float32)

    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append((t.dtype, tuple(t.shape))) or t, lambda t: t):
        out = logprobs_from_logits(logits, labels, batch_invariant=False, temperature=temperature)

    grad_out = torch.randn(rows)
    out.backward(grad_out)

    ref = (
        torch.log_softmax(ref_logits.float() / temperature.unsqueeze(-1), dim=-1)
        .gather(-1, labels.unsqueeze(-1))
        .squeeze(-1)
    )
    ref.backward(grad_out)

    assert out.dtype == torch.float32
    assert torch.equal(out.detach(), ref.detach())
    assert torch.equal(logits.grad, ref_logits.grad)
    assert (torch.float32, (rows, vocab_size)) not in saved
    assert (torch.float32, (2048, vocab_size)) not in saved
