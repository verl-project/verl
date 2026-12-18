# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import contextlib
import copy
from dataclasses import dataclass

import pytest
import torch
import torch.distributed
import transformers
from packaging import version
from torch.distributed import init_device_mesh
from transformers import AutoModelForCausalLM, LlamaConfig, PretrainedConfig, Qwen2Config

from verl.protocol import DataProto
from verl.utils.distributed.device import get_device_name, get_torch_device
from verl.utils.distributed.distributed import initialize_global_process_group
from verl.utils.tensor.model import compute_position_id_with_mask, create_random_mask
from verl.utils.tensor.padding import index_first_axis, rearrange, unpad_input
from verl.workers.engine.fsdp.models.monkey_patch import apply_monkey_patch
from verl.workers.engine.fsdp.utils.ulysses import (
    FSDPUlyssesShardingManager,
    gather_outputs_and_unpad,
    get_ulysses_sequence_parallel_world_size,
    set_ulysses_sequence_parallel_group,
    ulysses_pad_and_slice_inputs,
)

# TODO(sgm): add more models for test
# we only need one scale for each model


@dataclass
class SequenceParallelConfig:
    config: PretrainedConfig
    sp_size: int
    is_valid: bool


def test_configs():
    configs = [
        SequenceParallelConfig(
            LlamaConfig(num_hidden_layers=2, num_attention_heads=32, num_key_value_heads=32), sp_size=8, is_valid=True
        ),
        SequenceParallelConfig(
            Qwen2Config(num_hidden_layers=2, num_attention_heads=28, num_key_value_heads=4, hidden_size=3584),
            sp_size=4,
            is_valid=True,
        ),
        SequenceParallelConfig(
            Qwen2Config(num_hidden_layers=2, num_attention_heads=28, num_key_value_heads=4, hidden_size=3584),
            sp_size=8,
            is_valid=False,
        ),
        SequenceParallelConfig(
            Qwen2Config(num_hidden_layers=2, num_attention_heads=32, num_key_value_heads=4), sp_size=4, is_valid=True
        ),
        SequenceParallelConfig(
            Qwen2Config(num_hidden_layers=2, num_attention_heads=32, num_key_value_heads=4), sp_size=8, is_valid=True
        ),
    ]

    if version.parse(transformers.__version__) >= version.parse("4.56.0"):
        from transformers import ApertusConfig

        configs.append(
            SequenceParallelConfig(
                ApertusConfig(num_hidden_layers=2, num_attention_heads=32, num_key_value_heads=32, hidden_size=4096),
                sp_size=8,
                is_valid=True,
            )
        )

    return configs


def sync_model_parameters_global(layer):
    # synchronize weights
    for p in layer.parameters():
        torch.distributed.broadcast(tensor=p.data, src=0)


@pytest.mark.parametrize("test_config", test_configs())
def test_hf_casual_fwd_bwd(test_config):
    if not torch.distributed.is_initialized():
        initialize_global_process_group()

    context = contextlib.nullcontext() if test_config.is_valid else pytest.raises(AssertionError)
    with context:
        world_size = torch.distributed.get_world_size()
        _hf_casual_fwd_bwd(test_config.config, test_config.sp_size, world_size // test_config.sp_size)

    # TODO: seems not work, will cause `socketStartConnect: Connect to xxx failed : Software caused connection abort`
    # torch.distributed.destroy_process_group()


def _hf_casual_fwd(config, sp_size, dp_size):
    assert get_torch_device().device_count() >= 2, "need at least 2 gpus for test"

    ulysses_device_mesh = init_device_mesh(
        device_type=get_device_name(), mesh_shape=(dp_size, sp_size), mesh_dim_names=("dp", "sp")
    )
    sharding_manager = FSDPUlyssesShardingManager(ulysses_device_mesh)

    batch_size = 1
    seqlen = 128
    # response_length = 127

    # patch before load
    with torch.device(get_device_name()):
        model = AutoModelForCausalLM.from_config(
            config=config, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
        apply_monkey_patch(model, sp_size)
        model = model.to(device=get_device_name())
        sync_model_parameters_global(model)

    # different rank will generate different input_ids following fsdp
    input_ids = torch.randint(low=0, high=config.vocab_size, size=(batch_size, seqlen), device=get_device_name())
    attention_mask = create_random_mask(
        input_ids=input_ids, max_ratio_of_left_padding=0, max_ratio_of_valid_token=0.9, min_ratio_of_valid_token=0.8
    )
    position_ids = compute_position_id_with_mask(
        attention_mask
    )  # TODO(sgm): we can construct the position_ids_rmpad here

    model_inputs = {
        "input_ids": input_ids.to(get_device_name()),
        "attention_mask": attention_mask.to(get_device_name()),
        "position_ids": position_ids.int().to(get_device_name()),
    }

    model_inputs = DataProto.from_dict(model_inputs)

    # 1. perform ulysses forward
    with sharding_manager:
        model_inputs = sharding_manager.preprocess_data(model_inputs)
        input_ids = model_inputs.batch["input_ids"]
        attention_mask = model_inputs.batch["attention_mask"]
        position_ids = model_inputs.batch["position_ids"]
        input_ids_rmpad, indices, *_ = unpad_input(
            input_ids.unsqueeze(-1), attention_mask
        )  # input_ids_rmpad (total_nnz, ...)
        input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)
        # unpad the position_ids to align the rotary
        position_ids_rmpad = index_first_axis(
            rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
        ).transpose(0, 1)

        # slice input tensor for ulysses
        # input_ids are padded and sliced
        # postition_ids are only padded but not sliced
        input_ids_rmpad_sliced, position_ids_rmpad_padded, pad_size = ulysses_pad_and_slice_inputs(
            input_ids_rmpad, position_ids_rmpad, sp_size=get_ulysses_sequence_parallel_world_size()
        )

        # input with input_ids_rmpad and postition_ids to enable flash attention varlen
        logits_split_in_seq = model(
            input_ids_rmpad_sliced, position_ids=position_ids_rmpad_padded, use_cache=False
        ).logits  # (1, total_nnz/n, vocab_size)

        # all_gather output
        logits_full = gather_outputs_and_unpad(logits_split_in_seq, gather_dim=1, unpad_dim=1, padding_size=pad_size)

    # 2. perform normal forward
    set_ulysses_sequence_parallel_group(None)
    logits_rmpad_local = model(
        input_ids_rmpad, position_ids=position_ids_rmpad, use_cache=False
    ).logits  # (1, total_nnz, vocab_size)

    mean_local = logits_rmpad_local.mean()
    mean_full = logits_full.mean()
    torch.testing.assert_close(mean_local, mean_full, rtol=1e-2, atol=1e-5)


def _hf_casual_fwd_bwd(config, sp_size, dp_size):
    assert get_torch_device().device_count() >= 2, "need at least 2 gpus for test"

    ulysses_device_mesh = init_device_mesh(
        device_type=get_device_name(), mesh_shape=(dp_size, sp_size), mesh_dim_names=("dp", "sp")
    )
    sharding_manager = FSDPUlyssesShardingManager(ulysses_device_mesh)

    batch_size = 1
    seqlen = 128
    # response_length = 127

    # patch before load
    with torch.device(get_device_name()):
        model = AutoModelForCausalLM.from_config(
            config=config, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
        apply_monkey_patch(model, sp_size)
        model = model.to(device=get_device_name())
        sync_model_parameters_global(model)

    # different rank will generate different input_ids following fsdp
    input_ids = torch.randint(low=0, high=config.vocab_size, size=(batch_size, seqlen), device=get_device_name())
    attention_mask = create_random_mask(
        input_ids=input_ids, max_ratio_of_left_padding=0, max_ratio_of_valid_token=0.9, min_ratio_of_valid_token=0.8
    )
    position_ids = compute_position_id_with_mask(
        attention_mask
    )  # TODO(sgm): we can construct the position_ids_rmpad here

    model_inputs = {
        "input_ids": input_ids.to(get_device_name()),
        "attention_mask": attention_mask.to(get_device_name()),
        "position_ids": position_ids.int().to(get_device_name()),
    }

    model_inputs = DataProto.from_dict(model_inputs)

    # 1. perform ulysses forward
    with sharding_manager:
        model_inputs = sharding_manager.preprocess_data(model_inputs)
        input_ids = model_inputs.batch["input_ids"]
        attention_mask = model_inputs.batch["attention_mask"]
        position_ids = model_inputs.batch["position_ids"]
        input_ids_rmpad, indices, *_ = unpad_input(
            input_ids.unsqueeze(-1), attention_mask
        )  # input_ids_rmpad (total_nnz, ...)
        input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)
        # unpad the position_ids to align the rotary
        position_ids_rmpad = index_first_axis(
            rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
        ).transpose(0, 1)

        # slice input tensor for ulysses
        # input_ids are padded and sliced
        # postition_ids are only padded but not sliced
        input_ids_rmpad_sliced, position_ids_rmpad_padded, pad_size = ulysses_pad_and_slice_inputs(
            input_ids_rmpad, position_ids_rmpad, sp_size=get_ulysses_sequence_parallel_world_size()
        )

        # input with input_ids_rmpad and postition_ids to enable flash attention varlen
        logits_split_in_seq = model(
            input_ids_rmpad_sliced, position_ids=position_ids_rmpad_padded, use_cache=False
        ).logits  # (1, total_nnz/n, vocab_size)

        # all_gather output
        logits_full = gather_outputs_and_unpad(logits_split_in_seq, gather_dim=1, unpad_dim=1, padding_size=pad_size)

    # 2. perform normal forward
    set_ulysses_sequence_parallel_group(None)
    input_ids_full = copy.deepcopy(input_ids_rmpad)
    position_ids_full = copy.deepcopy(position_ids_rmpad)
    model_no_sp = copy.deepcopy(model)
    logits_rmpad_local = model_no_sp(
        input_ids_full, position_ids=position_ids_full, use_cache=False
    ).logits  # (1, total_nnz, vocab_size)

    mean_local = logits_rmpad_local.mean()
    mean_full = logits_full.mean()

    mean_full.backward()
    mean_local.backward()

    # 3. check the gradients
    grad = model.model.layers[0].self_attn.q_proj.weight.grad
    grad_full = model_no_sp.model.layers[0].self_attn.q_proj.weight.grad
    torch.testing.assert_close(mean_local, mean_full, rtol=1e-2, atol=3e-5)
    # The check should be less strict because the gradient is not an averaged value.
    torch.testing.assert_close(grad, grad_full, rtol=1e-2, atol=1e-3)


def test_hf_causal_fwd_bwd_precomputed_varlen_no_all_gather():
    """Verify FSDPEngineWithLMHead precomputes varlen kwargs and eliminates per-layer position_ids all_gather."""
    if not torch.distributed.is_initialized():
        initialize_global_process_group()

    from tensordict import TensorDict

    from verl.utils.dataset.dataset_utils import DatasetPadMode
    from verl.utils.tensor import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    world_size = torch.distributed.get_world_size()
    assert world_size >= 2, "need at least 2 gpus for test"
    sp_size = min(world_size, 4)
    dp_size = world_size // sp_size

    ulysses_device_mesh = init_device_mesh(
        device_type=get_device_name(), mesh_shape=(dp_size, sp_size), mesh_dim_names=("dp", "sp")
    )
    sharding_manager = FSDPUlyssesShardingManager(ulysses_device_mesh)

    config = Qwen2Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
    )
    with torch.device(get_device_name()):
        model = AutoModelForCausalLM.from_config(
            config=config, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        apply_monkey_patch(model, sp_size)
        model = model.to(device=get_device_name())
        sync_model_parameters_global(model)

    model_fallback = copy.deepcopy(model)
    model_no_sp = copy.deepcopy(model)

    # Packed variable-length micro-batch whose total length (37) requires trailing SP padding.
    torch.manual_seed(1234)
    seq_lens = [13, 9, 15]
    input_ids_nested = torch.nested.as_nested_tensor(
        [torch.randint(low=1, high=config.vocab_size, size=(length,), device=get_device_name()) for length in seq_lens],
        layout=torch.jagged,
    )
    position_ids_nested = torch.nested.as_nested_tensor(
        [torch.arange(length, device=get_device_name(), dtype=torch.long) for length in seq_lens],
        layout=torch.jagged,
    )
    micro_batch = TensorDict(
        {
            "input_ids": input_ids_nested,
            "position_ids": position_ids_nested,
            "temperature": torch.ones(len(seq_lens), device=get_device_name()),
        },
        batch_size=[len(seq_lens)],
    )
    tu.assign_non_tensor(
        micro_batch,
        use_remove_padding=True,
        use_fused_kernels=False,
        pad_mode=DatasetPadMode.NO_PADDING,
    )

    engine = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine.module = model
    engine.pad_to_length = False
    engine.use_ulysses_sp = True
    engine.ulysses_sequence_parallel_size = sp_size
    engine.pass_packed_cu_seqlens = False

    orig_all_gather = torch.distributed.all_gather
    all_gather_calls = 0

    def _counted_all_gather(*args, **kwargs):
        nonlocal all_gather_calls
        all_gather_calls += 1
        return orig_all_gather(*args, **kwargs)

    with sharding_manager:
        model_inputs, output_args = engine.prepare_model_inputs(micro_batch)
        assert "cu_seq_lens_q" in model_inputs
        assert "cu_seq_lens_k" in model_inputs
        assert isinstance(model_inputs["max_length_q"], int)
        assert isinstance(model_inputs["max_length_k"], int)

        torch.distributed.all_gather = _counted_all_gather
        try:
            logits_split = model(**model_inputs, use_cache=False).logits
            logits_full = gather_outputs_and_unpad(
                logits_split, gather_dim=1, unpad_dim=1, padding_size=output_args["pad_size"]
            )
            logits_full.mean().backward()
            precomputed_all_gather_calls = all_gather_calls

            fallback_inputs = {
                key: value
                for key, value in model_inputs.items()
                if key not in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
            }
            all_gather_calls = 0
            logits_fallback_split = model_fallback(**fallback_inputs, use_cache=False).logits
            logits_fallback_full = gather_outputs_and_unpad(
                logits_fallback_split, gather_dim=1, unpad_dim=1, padding_size=output_args["pad_size"]
            )
            logits_fallback_full.mean().backward()
            fallback_all_gather_calls = all_gather_calls
        finally:
            torch.distributed.all_gather = orig_all_gather

    assert precomputed_all_gather_calls == 0, (
        f"Expected 0 position_ids all_gather calls, got {precomputed_all_gather_calls}"
    )
    assert fallback_all_gather_calls == 2 * config.num_hidden_layers

    # Exact bit-identity between precomputed varlen kwargs and the fallback all_gather path.
    torch.testing.assert_close(logits_full.detach(), logits_fallback_full.detach(), rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        model.model.layers[0].self_attn.q_proj.weight.grad,
        model_fallback.model.layers[0].self_attn.q_proj.weight.grad,
        rtol=0.0,
        atol=0.0,
    )

    # Also verify numerical agreement against SP=1 full-sequence forward.
    set_ulysses_sequence_parallel_group(None)
    input_ids_full = input_ids_nested.values().unsqueeze(0)
    position_ids_full = position_ids_nested.values().unsqueeze(0)
    logits_local = model_no_sp(input_ids=input_ids_full, position_ids=position_ids_full, use_cache=False).logits
    torch.testing.assert_close(logits_full.detach(), logits_local.detach(), rtol=1e-2, atol=2e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-svv"])
