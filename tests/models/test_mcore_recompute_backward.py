# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""The recompute backward override must match the installed Megatron Core backward."""

import os

import pytest
import torch

pytest.importorskip("megatron.core")
if not torch.cuda.is_available():
    pytest.skip("Requires CUDA", allow_module_level=True)


def _checkpoint_module():
    try:
        from megatron.core.activation_policy.recompute import checkpointing
    except ImportError:
        import megatron.core.tensor_parallel.random as checkpointing
    return checkpointing


@pytest.fixture(scope="module")
def model_parallel():
    import torch.distributed as dist
    from megatron.core import parallel_state, tensor_parallel

    created = not dist.is_initialized()
    if created:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29517")
        dist.init_process_group("nccl", rank=0, world_size=1)
    parallel_state.initialize_model_parallel(1, 1)
    tensor_parallel.model_parallel_cuda_manual_seed(1234)
    yield
    parallel_state.destroy_model_parallel()
    if created:
        dist.destroy_process_group()


def _grads(autocast_dtype, distribute_saved_activations):
    """Run two checkpointed segments in a chain and return the input and weight grads."""
    from megatron.core import tensor_parallel

    checkpointing = _checkpoint_module()
    torch.manual_seed(0)
    layers = [torch.nn.Linear(64, 64, device="cuda") for _ in range(4)]
    dropout = torch.nn.Dropout(0.3)

    def segment(first, second):
        def run(hidden):
            with tensor_parallel.get_cuda_rng_tracker().fork():
                return second(dropout(torch.nn.functional.gelu(first(hidden))))

        return run

    tensor_parallel.model_parallel_cuda_manual_seed(1234)
    inputs = torch.randn(32, 64, device="cuda", generator=torch.Generator("cuda").manual_seed(7), requires_grad=True)
    with torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast_dtype != torch.float32):
        hidden = checkpointing.checkpoint(segment(layers[0], layers[1]), False, inputs)
        # The second segment saves its input split across the tensor-parallel group.
        hidden = checkpointing.checkpoint(segment(layers[2], layers[3]), distribute_saved_activations, hidden)
    # Backward runs outside the autocast context, as in Megatron's schedules.
    hidden.float().square().sum().backward()
    torch.cuda.synchronize()
    return [inputs.grad.clone()] + [param.grad.clone() for layer in layers for param in layer.parameters()]


@pytest.mark.parametrize("distribute_saved_activations", [False, True])
@pytest.mark.parametrize("autocast_dtype", [torch.float32, torch.bfloat16])
def test_recompute_backward_override_matches_megatron(model_parallel, autocast_dtype, distribute_saved_activations):
    from verl.workers.engine.megatron.patch.mcore_patch import apply_patch_megatron_recomputation_backward

    checkpointing = _checkpoint_module()
    if autocast_dtype != torch.float32 and not hasattr(checkpointing, "activation_recompute_context"):
        pytest.skip("Megatron Core before activation_policy does not replay the forward autocast policy")
    stock_backward = checkpointing.CheckpointFunction.__dict__["backward"]
    try:
        reference = _grads(autocast_dtype, distribute_saved_activations)
        apply_patch_megatron_recomputation_backward()
        assert checkpointing.CheckpointFunction.__dict__["backward"] is not stock_backward
        patched = _grads(autocast_dtype, distribute_saved_activations)
    finally:
        checkpointing.CheckpointFunction.backward = stock_backward

    for expected, actual in zip(reference, patched, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    if hasattr(checkpointing, "is_checkpointing"):
        assert not checkpointing.is_checkpointing()
