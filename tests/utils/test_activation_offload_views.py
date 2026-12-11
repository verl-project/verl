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

import copy

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from transformers import Qwen2Config, Qwen2ForCausalLM

from verl.utils.distributed.device import get_device_name, get_nccl_backend, get_torch_device, is_device_available
from verl.workers.engine.fsdp.utils.activation_offload import (
    AsyncDoubleBufferGroupOffloadHandler,
    enable_activation_offloading,
    get_activation_offload_context,
)
from verl.workers.engine.fsdp.utils.fsdp_utils import apply_fsdp2

pytestmark = pytest.mark.skipif(not is_device_available(), reason="requires an accelerator for activation offloading")


@pytest.mark.parametrize("view", ["transpose", "reshape", "prefix", "strided", "expand", "same"])
def test_offload_restores_each_saved_view(view):
    source = torch.arange(16, device=get_device_name(), dtype=torch.float32).reshape(4, 4)
    other = {
        "transpose": source.t(),
        "reshape": source.reshape(2, 8),
        "prefix": source[:2],
        "strided": source[:, ::2],
        "expand": source[:1].expand_as(source),
        "same": source.view_as(source),
    }[view]
    handler = AsyncDoubleBufferGroupOffloadHandler(num_offload_group=1, num_model_group=1)
    tags = [handler.tensor_push(tensor) for tensor in (source, other)]
    handler.on_group_commit_forward()
    handler.on_group_commit_backward()
    recovered = [handler.tensor_pop(tag) for tag in tags]
    get_torch_device().synchronize()

    for actual, expected in zip(recovered, (source, other), strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    if view in ("same", "reshape"):
        # Identical views and contiguous reshapes should still share one restored copy.
        assert recovered[0].data_ptr() == recovered[1].data_ptr()


def test_offload_preserves_gradients_of_transposed_aliases():
    parameter = torch.nn.Parameter(torch.arange(16, device=get_device_name(), dtype=torch.float32).reshape(4, 4))
    reference = torch.nn.Parameter(parameter.detach().clone())
    coefficients = torch.arange(1, 17, device=parameter.device).reshape(4, 4)

    def loss(weight):
        return weight.square().sum() + (weight.t().square() * coefficients).sum()

    loss(reference).backward()
    context, commit = get_activation_offload_context()
    with context:
        output = loss(parameter)
    commit(output).backward()

    torch.testing.assert_close(parameter.grad, reference.grad, atol=0, rtol=0)


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_fsdp2_gradients_with_activation_offload(tmp_path, attention, checkpointing):
    device = get_device_name()
    dist.init_process_group(
        backend=get_nccl_backend(),
        init_method=f"file://{tmp_path / 'rdzv'}",
        rank=0,
        world_size=1,
    )
    try:
        torch.manual_seed(2026)
        config = Qwen2Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            use_cache=False,
            attention_dropout=0.0,
        )
        config._attn_implementation = attention
        model = Qwen2ForCausalLM(config).to(device=device, dtype=torch.bfloat16)
        reference = copy.deepcopy(model)
        mesh = init_device_mesh(device, (1,))
        apply_fsdp2(model, {"mesh": mesh}, {})
        enable_activation_offloading(model, strategy="fsdp2", enable_ckpt=checkpointing)
        input_ids = torch.arange(16, device=device).reshape(2, 8)

        reference_logits = reference(input_ids=input_ids).logits
        reference_logits.float().square().mean().backward()
        logits = model(input_ids=input_ids).logits
        logits.float().square().mean().backward()

        torch.testing.assert_close(logits, reference_logits, atol=0, rtol=0)
        for (name, parameter), (_, expected) in zip(
            model.named_parameters(), reference.named_parameters(), strict=True
        ):
            torch.testing.assert_close(
                parameter.grad.to_local(),
                expected.grad,
                atol=0,
                rtol=0,
                msg=lambda message, param_name=name: f"{param_name}\n{message}",
            )
    finally:
        dist.destroy_process_group()
