# Copyright 2026 Amazon.com Inc and/or its affiliates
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
import random

import pytest
import torch
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import (
    build_attention_mask_from_nested,
    embeds_padding_2_no_padding,
    left_right_2_no_padding,
    no_padding_2_padding,
    response_from_nested,
    response_to_nested,
)


@pytest.mark.parametrize("num_components", [None, 3, 4], ids=["text", "mrope3", "mrope4"])
@pytest.mark.parametrize(
    "lengths",
    [(575,) * 8, (580,) * 8, (7, 11, 5), (575,), (8, 8)],
    ids=["equal575", "equal580", "unequal", "single", "square"],
)
def test_position_ids_sequence_axis_survives_microbatch_selection(num_components, lengths):
    """Unpadding and microbatch selection must preserve each sample's position IDs.

    Equal-length mRoPE samples must pack along the token axis, including the
    single-sample and square cases where inferring that axis is ambiguous.
    """
    batch_size = len(lengths)
    width = max(lengths) + 4
    input_ids = torch.arange(batch_size * width).reshape(batch_size, width)
    attention_mask = torch.zeros(batch_size, width, dtype=torch.long)
    for i, length in enumerate(lengths):
        start = 1 + i % 3
        attention_mask[i, start : start + length] = 1

    if num_components is None:
        position_ids = input_ids.clone()
    else:
        # Distinct values expose component/token transposes and sample reordering.
        position_ids = torch.arange(batch_size * num_components * width).reshape(batch_size, num_components, width)
    expected = [position_ids[i, ..., attention_mask[i].bool()].clone() for i in range(batch_size)]
    data = TensorDict(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "response_mask": attention_mask.clone(),
            "position_ids": position_ids,
        },
        batch_size=[batch_size],
    )

    data = left_right_2_no_padding(data)
    order = [batch_size - 1, 0, batch_size - 1]
    selected = tu.index_select_tensor_dict(data, order)
    for actual, index in zip(selected["position_ids"].unbind(), order, strict=True):
        torch.testing.assert_close(actual, expected[index])

    positions = data["position_ids"]
    assert positions.ndim == position_ids.ndim
    assert positions.shape[0] == batch_size
    if num_components is not None:
        assert positions.shape[1] == num_components
    assert positions.offsets().diff().tolist() == list(lengths)
    for actual, wanted in zip(positions.unbind(), expected, strict=True):
        torch.testing.assert_close(actual, wanted)


def test_padding_conversion_with_log_probs():
    """Test that log probability tensors remain in padded format after conversion

    This test verifies the fix for the bug where ratio values were ~451,728 instead of ~1.0.
    The key insight is that old_log_probs should STAY in padded format and be sliced
    in the loss computation to match log_prob from model output, rather than being
    converted to nested format.
    """
    batch_size = 4
    max_seq_len = 128
    max_response_len = 64

    # Create test data with varying sequence lengths
    input_ids = torch.randint(0, 1000, (batch_size, max_seq_len))

    # Create attention masks with different valid lengths per sample
    attention_mask = torch.zeros(batch_size, max_seq_len)
    valid_lens = [100, 120, 90, 128]  # Different lengths for each batch item
    for i, vlen in enumerate(valid_lens):
        attention_mask[i, :vlen] = 1

    # Create response masks aligned with the end of each sequence
    response_mask = torch.zeros(batch_size, max_response_len)
    response_lens = [50, 60, 45, 64]  # Different response lengths
    for i, rlen in enumerate(response_lens):
        response_mask[i, :rlen] = 1

    # Create position IDs
    position_ids = torch.arange(max_seq_len).unsqueeze(0).expand(batch_size, -1)

    # Add log probability tensors in padded format
    old_log_probs = torch.randn(batch_size, max_seq_len)
    ref_log_prob = torch.randn(batch_size, max_seq_len)
    advantages = torch.randn(batch_size, max_response_len)
    rollout_log_probs = torch.randn(batch_size, max_seq_len)

    data = TensorDict(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "position_ids": position_ids,
            "old_log_probs": old_log_probs,
            "ref_log_prob": ref_log_prob,
            "advantages": advantages,
            "rollout_log_probs": rollout_log_probs,
        }
    )

    # Convert to no-padding format
    data_converted = left_right_2_no_padding(data)

    # Verify input_ids and position_ids are nested tensors
    assert isinstance(data_converted["input_ids"], torch.Tensor)
    assert data_converted["input_ids"].is_nested
    assert data_converted["position_ids"].is_nested

    # Verify log probs REMAIN in padded format (NOT converted to nested)
    # They will be sliced in the loss computation to match log_prob format
    assert isinstance(data_converted["old_log_probs"], torch.Tensor)
    assert not data_converted["old_log_probs"].is_nested, "old_log_probs should remain in padded format"
    assert not data_converted["ref_log_prob"].is_nested, "ref_log_prob should remain in padded format"
    assert not data_converted["advantages"].is_nested, "advantages should remain in padded format"
    assert not data_converted["rollout_log_probs"].is_nested, "rollout_log_probs should remain in padded format"

    # Verify they maintain their original shapes
    assert data_converted["old_log_probs"].shape == (batch_size, max_seq_len)
    assert data_converted["ref_log_prob"].shape == (batch_size, max_seq_len)
    assert data_converted["advantages"].shape == (batch_size, max_response_len)
    assert data_converted["rollout_log_probs"].shape == (batch_size, max_seq_len)

    # Verify that nested tensors (input_ids, position_ids) have correct number of elements per batch item
    for i, vlen in enumerate(valid_lens):
        assert data_converted["input_ids"][i].numel() == vlen, (
            f"Batch {i}: input_ids should have {vlen} elements, got {data_converted['input_ids'][i].numel()}"
        )


def test_padding_conversion_without_log_probs():
    """Test that padding conversion works correctly when log prob tensors are not present"""
    batch_size = 4
    max_seq_len = 128
    max_response_len = 64

    # Create minimal test data
    input_ids = torch.randint(0, 1000, (batch_size, max_seq_len))
    attention_mask = torch.ones(batch_size, max_seq_len)
    response_mask = torch.ones(batch_size, max_response_len)
    position_ids = torch.arange(max_seq_len).unsqueeze(0).expand(batch_size, -1)

    data = TensorDict(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "position_ids": position_ids,
        }
    )

    # Convert to no-padding format
    data_converted = left_right_2_no_padding(data)

    # Verify basic conversion works
    assert data_converted["input_ids"].is_nested
    assert data_converted["position_ids"].is_nested
    assert "old_log_probs" not in data_converted
    assert "ref_log_prob" not in data_converted


def test_padding_roundtrip():
    """Test that converting from padding to nested and back preserves values in the response region"""
    batch_size = 2
    max_seq_len = 64
    max_response_len = 32
    prompt_len = max_seq_len - max_response_len  # 32

    # Create simple test data with known values
    input_ids = torch.arange(1, max_seq_len + 1).unsqueeze(0).expand(batch_size, -1).clone()
    attention_mask = torch.ones(batch_size, max_seq_len)
    response_mask = torch.ones(batch_size, max_response_len)
    position_ids = torch.arange(max_seq_len).unsqueeze(0).expand(batch_size, -1)

    # Create nested prompts and responses (required by no_padding_2_padding)
    prompt_list = [input_ids[i, :prompt_len] for i in range(batch_size)]
    response_list = [input_ids[i, prompt_len:] for i in range(batch_size)]
    prompts_nested = torch.nested.as_nested_tensor(prompt_list, layout=torch.jagged)
    responses_nested = torch.nested.as_nested_tensor(response_list, layout=torch.jagged)

    data = TensorDict(
        {
            "input_ids": input_ids,
            "prompts": prompts_nested,
            "responses": responses_nested,
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "position_ids": position_ids,
        }
    )

    # Convert to nested format
    data_nested = left_right_2_no_padding(data)

    # Verify input_ids is nested
    assert data_nested["input_ids"].is_nested

    # Convert back to padding format
    recovered = no_padding_2_padding(data_nested["input_ids"], data_nested)

    # Verify the shape is correct (response region only)
    assert recovered.shape == (batch_size, max_response_len)

    # Verify values are correct (left-shifted by 1 for log_probs alignment)
    # Response tokens are 33,34,...,64 -> left-shifted: 32,33,...,63
    expected = torch.arange(prompt_len, max_seq_len, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
    torch.testing.assert_close(recovered, expected)


@pytest.mark.parametrize("nested", [False, True])
def test_response_padding_keeps_predictions_and_gradients_in_their_own_row(nested):
    """Keep the last prompt prediction and exclude each row's final token, even for empty responses."""
    prompts = [2, 1, 4]
    responses = [2, 0, 3]
    width = 4
    offsets = torch.tensor([0, 4, 5, 12])
    raw = torch.arange(12 * 6, dtype=torch.float32).view(12, 2, 3)
    raw[[3, 4, 11]] = torch.nan
    values = raw.transpose(1, 2).requires_grad_()

    if nested:
        data = TensorDict(
            {
                "prompts": torch.nested.nested_tensor([torch.zeros(n) for n in prompts], layout=torch.jagged),
                "responses": torch.nested.nested_tensor([torch.zeros(n) for n in responses], layout=torch.jagged),
            },
            batch_size=[3],
        )
        tu.assign_non_tensor(data, max_response_len=width)
        packed = torch.nested.nested_tensor_from_jagged(values, offsets)
    else:
        prompt_mask = torch.arange(4) >= 4 - torch.tensor(prompts)[:, None]
        response_mask = torch.arange(width) < torch.tensor(responses)[:, None]
        data = TensorDict(
            {
                "prompts": torch.zeros(3, 4),
                "responses": torch.zeros(3, width),
                "attention_mask": torch.cat((prompt_mask, response_mask), dim=1),
            },
            batch_size=[3],
        )
        packed = values

    result = no_padding_2_padding(packed, data)
    expected = values.new_zeros(3, width, 3, 2)
    expected[0, :2] = values.detach()[1:3]
    expected[2, :3] = values.detach()[8:11]
    torch.testing.assert_close(result, expected, rtol=0, atol=0)

    grad = torch.arange(result.numel(), dtype=result.dtype).view_as(result)
    grad[1] = torch.nan
    result.backward(grad)
    expected_grad = torch.zeros_like(values)
    expected_grad[1:3] = grad[0, :2]
    expected_grad[8:11] = grad[2, :3]
    torch.testing.assert_close(values.grad, expected_grad, rtol=0, atol=0)


def test_response_padding_scalar_reads_do_not_scale_with_batch_size():
    """Device lengths used as Python slice bounds would synchronize every row."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class CountScalarReads(TorchDispatchMode):
        def __init__(self):
            self.count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._local_scalar_dense.default:
                self.count += 1
            return func(*args, **(kwargs or {}))

    def reads(batch_size):
        data = TensorDict(
            {
                "prompts": torch.zeros(batch_size, 2),
                "responses": torch.zeros(batch_size, 3),
                "attention_mask": torch.ones(batch_size, 5, dtype=torch.long),
            },
            batch_size=[batch_size],
        )
        packed = torch.zeros(batch_size * 5)
        with CountScalarReads() as counter:
            no_padding_2_padding(packed, data)
        return counter.count

    assert reads(32) <= reads(2)


def test_no_padding_2_padding_varying_lengths():
    """Test no_padding_2_padding with varied prompt/response lengths."""
    batch_size = 4
    max_seq_len = 100
    max_response_len = 50

    prompt_lens = [10, 30, 5, 40]
    response_lens = [40, 20, 45, 10]

    input_ids = torch.zeros(batch_size, max_seq_len, dtype=torch.long)
    for i in range(batch_size):
        total_len = prompt_lens[i] + response_lens[i]
        input_ids[i, :total_len] = torch.arange(1, total_len + 1)

    attention_mask = torch.zeros(batch_size, max_seq_len)
    for i in range(batch_size):
        attention_mask[i, : prompt_lens[i] + response_lens[i]] = 1

    response_mask = torch.zeros(batch_size, max_response_len)
    for i in range(batch_size):
        response_mask[i, : response_lens[i]] = 1

    position_ids = torch.arange(max_seq_len).unsqueeze(0).expand(batch_size, -1).clone()

    prompt_list = [input_ids[i, : prompt_lens[i]] for i in range(batch_size)]
    response_list = [input_ids[i, prompt_lens[i] : prompt_lens[i] + response_lens[i]] for i in range(batch_size)]

    prompts_nested = torch.nested.as_nested_tensor(prompt_list, layout=torch.jagged)
    responses_nested = torch.nested.as_nested_tensor(response_list, layout=torch.jagged)

    data = TensorDict(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "position_ids": position_ids,
            "prompts": prompts_nested,
            "responses": responses_nested,
        }
    )

    data_nested = left_right_2_no_padding(data)
    input_ids_nested = data_nested["input_ids"]
    log_probs_values = input_ids_nested.values().float()
    log_probs_nested = torch.nested.nested_tensor_from_jagged(log_probs_values, offsets=input_ids_nested.offsets())

    result_slice_response = no_padding_2_padding(log_probs_nested, data_nested)

    # Verify no_padding_2_padding produces correct values (left-shifted by 1)
    for i in range(batch_size):
        resp_len = response_lens[i]
        expected_start = prompt_lens[i]
        expected_values = torch.arange(expected_start, expected_start + resp_len, dtype=torch.float)
        torch.testing.assert_close(
            result_slice_response[i, :resp_len],
            expected_values,
            rtol=1e-5,
            atol=1e-6,
            msg=f"Batch {i} (prompt_len={prompt_lens[i]}, resp_len={resp_len}): values incorrect",
        )
    print("All varied length tests passed")


def test_build_attention_mask_from_nested_uses_full_sequence_lengths():
    input_ids = torch.nested.as_nested_tensor(
        [
            torch.tensor([11, 12, 13, 14, 15]),
            torch.tensor([21, 22, 23]),
        ],
        layout=torch.jagged,
    )

    attention_mask = build_attention_mask_from_nested(input_ids, max_seq_len=5)

    expected = torch.tensor(
        [
            [1, 1, 1, 1, 1],
            [1, 1, 1, 0, 0],
        ],
        dtype=torch.int32,
    )
    torch.testing.assert_close(attention_mask.cpu(), expected)


def test_embeds_padding_2_no_padding_varying_lengths():
    """Test that padding tokens are stripped correctly when sequences have different valid lengths."""
    batch_size = 3
    max_seq_len = 20
    dim = 16
    num_steps = 8

    # Simulate different valid lengths: 20, 15, 10 (rest are padding zeros)
    valid_lens = [20, 15, 10]
    prompt_embeds = torch.randn(batch_size, max_seq_len, dim)
    prompt_embeds_mask = torch.zeros(batch_size, max_seq_len, dtype=torch.int32)
    for i, vlen in enumerate(valid_lens):
        prompt_embeds_mask[i, :vlen] = 1
    response_mask = torch.ones(batch_size, num_steps)

    data = TensorDict(
        {
            "prompt_embeds": prompt_embeds,
            "prompt_embeds_mask": prompt_embeds_mask,
            "response_mask": response_mask,
        },
        batch_size=batch_size,
    )

    result = embeds_padding_2_no_padding(data)

    assert result["prompt_embeds"].is_nested

    # Each sample's nested embedding should have the correct stripped length
    embeds_nested = result["prompt_embeds"]
    for i, vlen in enumerate(valid_lens):
        sample_embed = embeds_nested[i]
        assert sample_embed.shape[0] == vlen, f"Sample {i}: expected {vlen} tokens, got {sample_embed.shape[0]}"
        # Values should match the original (unpadded portion)
        torch.testing.assert_close(sample_embed, prompt_embeds[i, :vlen, :])


def test_response_from_nested():
    batch_size = 10
    log_probs = [torch.rand(random.randint(2, 100)) for _ in range(batch_size)]
    log_probs_nt = torch.nested.as_nested_tensor(
        log_probs,
        layout=torch.jagged,
    )
    response_mask = [torch.ones(random.randint(1, log_probs[i].shape[0] - 1)) for i in range(batch_size)]
    response_mask_nt = torch.nested.as_nested_tensor(
        response_mask,
        layout=torch.jagged,
    )
    response_log_probs = response_from_nested(log_probs_nt, response_mask_nt)
    for i, tensor in enumerate(response_log_probs.unbind()):
        response_len = response_mask[i].shape[0]
        expected = log_probs[i][-response_len - 1 : -1]
        torch.testing.assert_close(tensor, expected)


def test_response_to_nested():
    batch_size = 10
    log_probs = torch.rand(batch_size, 100)
    response_mask = [torch.ones(random.randint(1, log_probs[i].shape[0] - 1)) for i in range(batch_size)]
    response_mask_nt = torch.nested.as_nested_tensor(
        response_mask,
        layout=torch.jagged,
    )
    log_probs_nt = response_to_nested(log_probs, response_mask_nt)
    for i, tensor in enumerate(log_probs_nt.unbind()):
        response_len = response_mask[i].shape[0]
        expected = log_probs[i, :response_len]
        torch.testing.assert_close(tensor, expected)


if __name__ == "__main__":
    test_padding_conversion_with_log_probs()
    test_padding_conversion_without_log_probs()
    test_padding_roundtrip()
    test_no_padding_2_padding_varying_lengths()
    test_embeds_padding_2_no_padding_varying_lengths()
    test_response_from_nested()
    test_response_to_nested()
    print("All padding conversion tests passed!")
