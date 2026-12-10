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
"""GPU regression coverage for FSDP language-model engine with ``pad_mode=NO_PADDING``."""

import warnings
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from verl.utils.distributed.device import get_device_name, is_device_available

if not is_device_available():
    pytest.skip("Requires an accelerator device", allow_module_level=True)


def _nested(rows: list[list[int]], device: str) -> torch.Tensor:
    return torch.nested.as_nested_tensor(
        [torch.tensor(row, device=device, dtype=torch.long) for row in rows],
        layout=torch.jagged,
    )


def _make_micro_batch(device: str, *, use_remove_padding: bool = True):
    from tensordict import TensorDict

    from verl.utils.dataset.dataset_utils import DatasetPadMode
    from verl.utils.tensor import tensordict_utils as tu

    input_ids = _nested([[11, 12, 13, 14, 15], [21, 22, 23]], device)
    position_ids = _nested([[0, 1, 2, 3, 4], [0, 1, 2]], device)
    prompts = _nested([[11, 12, 13], [21, 22]], device)
    responses = _nested([[14, 15], [23]], device)

    loss_mask = torch.nested.as_nested_tensor(
        [
            torch.ones(2, device=device, dtype=torch.int64),
            torch.ones(1, device=device, dtype=torch.int64),
        ],
        layout=torch.jagged,
    )

    micro_batch = TensorDict(
        {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "prompts": prompts,
            "responses": responses,
            "loss_mask": loss_mask,
            "temperature": torch.ones(2, device=device),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(
        micro_batch,
        use_remove_padding=use_remove_padding,
        use_fused_kernels=False,
        pad_mode=DatasetPadMode.NO_PADDING,
        pad_token_id=0,
        max_response_len=2,
        max_response_length=2,
    )
    return micro_batch


def _fsdp_engine_with_lm_head_cls():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="NPU not support router replay for now.", category=UserWarning)
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    return FSDPEngineWithLMHead


def test_prepare_model_inputs_rejects_disable_remove_padding_on_gpu():
    device = get_device_name()
    FSDPEngineWithLMHead = _fsdp_engine_with_lm_head_cls()
    engine = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine.pad_to_length = False
    micro_batch = _make_micro_batch(device, use_remove_padding=False)

    with pytest.raises(ValueError, match="use_remove_padding=True"):
        engine.prepare_model_inputs(micro_batch)


def test_prepare_model_inputs_passes_declared_packed_sequence_boundaries_on_gpu():
    device = get_device_name()
    FSDPEngineWithLMHead = _fsdp_engine_with_lm_head_cls()
    engine = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine.pad_to_length = False
    engine.use_ulysses_sp = False
    engine.pass_packed_cu_seqlens = True
    micro_batch = _make_micro_batch(device, use_remove_padding=True)

    model_inputs, output_args = engine.prepare_model_inputs(micro_batch)

    expected_cu_seqlens = torch.tensor([0, 5, 8], device=device, dtype=torch.long)
    torch.testing.assert_close(model_inputs["cu_seqlens"], expected_cu_seqlens)
    torch.testing.assert_close(model_inputs["cu_seqlens_cpu"], expected_cu_seqlens.cpu())
    assert model_inputs["input_ids"].shape == (1, 8)
    assert model_inputs["attention_mask"] is None
    assert output_args["input_ids_rmpad_rolled"].shape == (8,)


def test_prepare_model_outputs_can_be_sliced_back_to_response_shape_on_gpu():
    from verl.utils.tensor.padding import no_padding_2_padding
    from verl.utils.tensor.torch_functional import logprobs_from_logits

    device = get_device_name()
    FSDPEngineWithLMHead = _fsdp_engine_with_lm_head_cls()
    engine = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine.pad_to_length = False
    engine.use_ulysses_sp = False
    engine.engine_config = SimpleNamespace(batch_invariant=False)
    micro_batch = _make_micro_batch(device, use_remove_padding=True)
    _, output_args = engine.prepare_model_inputs(micro_batch)

    torch.manual_seed(0)
    vocab_size = 32
    total_nnz = 8
    logits = torch.randn(1, total_nnz, vocab_size, device=device)

    model_output = engine.prepare_model_outputs(
        output=SimpleNamespace(logits=logits.clone()),
        output_args=output_args,
        micro_batch=micro_batch,
        logits_processor_func=None,
    )
    padded_log_probs = no_padding_2_padding(model_output["log_probs"], micro_batch)

    expected_full_log_probs = logprobs_from_logits(logits.squeeze(0), output_args["input_ids_rmpad_rolled"])
    expected = torch.stack(
        [
            expected_full_log_probs[2:4],
            F.pad(expected_full_log_probs[6:7], (0, 1)),
        ],
        dim=0,
    )

    assert model_output["log_probs"].is_nested
    assert padded_log_probs.shape == (2, 2)
    torch.testing.assert_close(padded_log_probs, expected)
