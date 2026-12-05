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
"""Run with torchrun --standalone --nproc-per-node=2 -m pytest -q <this file>."""

import os

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tensordict import TensorDict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.parallel import ColwiseParallel, loss_parallel, parallelize_module
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

pytest.importorskip("torchtitan")

from torchtitan.distributed.parallel_dims import ParallelDims
from torchtitan.distributed.utils import get_spmd_backend, get_spmd_context, set_spmd_backend
from torchtitan.trainer import Trainer

from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.torch_functional import entropy_from_logits
from verl.workers.config import TorchtitanEngineConfig
from verl.workers.engine.torchtitan.transformer_impl import TorchTitanEngineWithLMHead


class _GatherSizes(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.numel = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if "all_gather" in str(func) or "allgather" in str(func):
            leaves, _ = tree_flatten((args, kwargs))
            self.numel.extend(value.numel() for value in leaves if isinstance(value, torch.Tensor))
        return func(*args, **(kwargs or {}))


def _make_engine(model, parallel_dims, **config_kwargs):
    # Exercise real engine methods without checkpoint/tokenizer/optimizer setup.
    engine = object.__new__(TorchTitanEngineWithLMHead)
    engine.module = [model]
    engine.parallel_dims = parallel_dims
    engine.engine_config = TorchtitanEngineConfig(
        tensor_parallel_size=parallel_dims.tp,
        data_parallel_replicate_size=parallel_dims.dp_replicate,
        use_torch_compile=False,
        **config_kwargs,
    )
    engine.compute_entropy_from_logits = entropy_from_logits
    engine.trainer = object.__new__(Trainer)
    engine.trainer.train_context = get_spmd_context(parallel_dims=parallel_dims)
    return engine


@pytest.fixture(scope="module")
def tp_mesh():
    if "RANK" not in os.environ:
        pytest.skip("Launch with torchrun and two workers")
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    if device_type == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if device_type == "cuda" else "gloo")
    assert dist.get_world_size() == 2
    mesh = init_device_mesh(device_type, (2,), mesh_dim_names=("tp",))
    yield mesh
    dist.destroy_process_group()


@pytest.mark.parametrize("vocab_size,temperature", [(12, 0.7), (11, 1.4)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "use_remove_padding,calculate_entropy,shard_output,forward_only",
    [
        (True, False, True, False),
        (True, False, True, True),
        (True, True, True, False),
        (True, True, True, True),
        (False, False, True, True),
        (True, False, False, False),
        (True, False, False, True),
    ],
)
def test_torchtitan_logprobs_and_gradients(
    tp_mesh, vocab_size, temperature, dtype, forward_only, use_remove_padding, calculate_entropy, shard_output
):
    """Keep vocabulary sharded for packed log-probs, and preserve fallback values and gradients."""
    device = torch.device(tp_mesh.device_type, int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(23)
    lengths = [3, 5]
    hidden_size = 8
    weight = torch.randn(vocab_size, hidden_size, device=device, dtype=dtype)
    pad_size = int(vocab_size == 11 and use_remove_padding)
    hidden_shape = (1, sum(lengths) + pad_size, hidden_size) if use_remove_padding else (2, max(lengths), hidden_size)
    hidden = torch.randn(hidden_shape, device=device, dtype=dtype, requires_grad=True)
    labels = torch.arange(sum(lengths), device=device).mul(5).remainder(vocab_size)
    offsets = torch.tensor([0, lengths[0], sum(lengths)], device=device)
    input_ids = torch.nested.nested_tensor_from_jagged(labels, offsets)
    batch = TensorDict({"input_ids": input_ids}, batch_size=[2])
    tu.assign_non_tensor(
        batch,
        temperature=temperature,
        use_remove_padding=use_remove_padding,
        calculate_entropy=calculate_entropy,
    )
    output_args = {
        "labels": F.pad(labels, (0, pad_size)).unsqueeze(0) if use_remove_padding else labels,
        "pad_size": pad_size,
    }

    head = torch.nn.Linear(hidden_size, vocab_size, bias=False, device=device, dtype=dtype)
    head.weight.data.copy_(weight)
    head = parallelize_module(
        head,
        tp_mesh,
        ColwiseParallel(
            input_layouts=Replicate(),
            output_layouts=Shard(-1) if shard_output else Replicate(),
            use_local_output=False,
        ),
    )
    parallel_dims = ParallelDims(
        dp_replicate=1, dp_shard=1, cp=1, tp=2, pp=1, ep=1, world_size=2, spmd_backend="partial_dtensor"
    )
    engine = _make_engine(head, parallel_dims)

    upstream = torch.linspace(-0.4, 1.3, sum(lengths), device=device)
    with _GatherSizes() as communication, torch.set_grad_enabled(not forward_only), loss_parallel():
        logits = engine.model_forward_step(inputs=hidden, extra_inputs={}, extra_kwargs={})
        output = engine.prepare_model_outputs(logits, output_args, batch)
        log_probs = output["log_probs"].values()
        loss = (log_probs * upstream).sum()
        if calculate_entropy:
            loss = loss + 0.13 * output["entropy"].values().sum()
        if not forward_only:
            loss.backward()

    reference_hidden = hidden.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    reference_logits = F.linear(reference_hidden, reference_weight) / temperature
    if use_remove_padding:
        reference_logits = reference_logits.squeeze(0)[: sum(lengths)]
    else:
        reference_logits = torch.cat([reference_logits[i, :length] for i, length in enumerate(lengths)])
    reference_log_probs = F.log_softmax(reference_logits.float(), dim=-1)
    selected_log_probs = reference_log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    reference_loss = (selected_log_probs * upstream).sum()
    tolerance = {"rtol": 0.02, "atol": 0.05} if dtype == torch.bfloat16 else {"rtol": 1e-5, "atol": 2e-6}
    if calculate_entropy:
        reference_entropy = -(reference_log_probs.exp() * reference_log_probs).sum(-1)
        torch.testing.assert_close(output["entropy"].values(), reference_entropy, check_dtype=False, **tolerance)
        reference_loss = reference_loss + 0.13 * reference_entropy.sum()
    if not forward_only:
        reference_loss.backward()

    torch.testing.assert_close(log_probs, selected_log_probs, check_dtype=False, **tolerance)
    if not forward_only:
        tolerance = {"rtol": 0.02, "atol": 0.02} if dtype == torch.bfloat16 else {"rtol": 1e-5, "atol": 2e-6}
        torch.testing.assert_close(hidden.grad, reference_hidden.grad, **tolerance)
        torch.testing.assert_close(
            head.weight.grad.to_local(), reference_weight.grad.chunk(2)[dist.get_rank()], **tolerance
        )
    if use_remove_padding and not calculate_entropy and shard_output:
        # Fused TP CE may gather one FP32 log-sum-exp value per token per rank.
        # Gathering logits scales with the vocabulary instead and exceeds this bound.
        statistic_numel = tp_mesh.size() * (sum(lengths) + pad_size)
        assert all(numel <= statistic_numel for numel in communication.numel), (
            "Per-token log-probabilities must not gather the vocabulary: "
            f"all-gather sizes={communication.numel}, token-statistic limit={statistic_numel}"
        )


@pytest.mark.parametrize("forward_only", [False, True])
@pytest.mark.parametrize("disable_flash_ce", [False, True])
def test_torchtitan_batch_loss_parallel_context(tp_mesh, forward_only, disable_flash_ce, monkeypatch):
    """The production batch context must cover backward and every micro-batch."""
    if tp_mesh.device_type != "cuda":
        pytest.skip("Native TorchTitan varlen attention requires CUDA")
    if disable_flash_ce:
        monkeypatch.setenv("VERL_DISABLE_FLASH_ATTN_CE", "1")
    from torchtitan.models.qwen3 import model_registry
    from torchtitan.models.qwen3.sharding import set_qwen3_sharding_config

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    previous_backend = get_spmd_backend()
    set_spmd_backend("partial_dtensor")
    try:
        parallel_dims = ParallelDims(
            dp_replicate=1, dp_shard=1, cp=1, tp=2, pp=1, ep=1, world_size=2, spmd_backend="partial_dtensor"
        )
        parallel_dims.build_mesh()
        config = model_registry("debugmodel", attn_backend="varlen").model
        # Retain the native Qwen3 embedding, attention, MLP and tied LM head,
        # using one debug block to keep the regression test inexpensive.
        config.layers = config.layers[:1]
        set_qwen3_sharding_config(config, enable_sp=False, enable_ep=False)
        torch.manual_seed(29)
        with torch.device("meta"):
            model = config.build()
        model.parallelize(parallel_dims)
        model.to_empty(device=device)
        with torch.no_grad():
            model.init_states(buffer_device=device)
        assert model.tok_embeddings.weight is model.lm_head.weight
        with torch.device(device):
            reference = config.build()
            reference.init_states(buffer_device=device)
        # Match Trainer's sharding -> materialization -> initialization order:
        # init_states restores tied weights after parallelize replaces parameters.
        with torch.no_grad():
            reference.load_state_dict(
                {
                    name: value.full_tensor() if isinstance(value, DTensor) else value
                    for name, value in model.state_dict().items()
                }
            )
        assert reference.tok_embeddings.weight is reference.lm_head.weight
        engine = _make_engine(model, parallel_dims, attn_type="varlen", pad_to_length=True, pad_to_length_bucket=64)
        reference_dims = ParallelDims(
            dp_replicate=2, dp_shard=1, cp=1, tp=1, pp=1, ep=1, world_size=2, spmd_backend="partial_dtensor"
        )
        reference_dims.build_mesh()
        reference_engine = _make_engine(
            reference, reference_dims, attn_type="varlen", pad_to_length=True, pad_to_length_bucket=64
        )
        offsets = torch.tensor([0, 33, 80], device=device)
        ids = torch.arange(80, device=device).mul(11).remainder(config.vocab_size)
        positions = torch.cat([torch.arange(length, device=device) for length in (33, 47)])
        batch = TensorDict(
            {
                "input_ids": torch.nested.nested_tensor_from_jagged(ids, offsets),
                "position_ids": torch.nested.nested_tensor_from_jagged(positions, offsets),
                "loss_mask": torch.nested.nested_tensor_from_jagged(torch.ones_like(ids), offsets),
            },
            batch_size=[2],
        )
        tu.assign_non_tensor(
            batch,
            use_remove_padding=True,
            use_dynamic_bsz=False,
            micro_batch_size_per_gpu=1,
            temperature=0.7,
            calculate_entropy=False,
        )

        def objective(model_output, data, dp_group):
            return -model_output["log_probs"].values().float().sum() / 80, {}

        output = engine.forward_backward_batch(batch.clone(), objective, forward_only)
        expected = reference_engine.forward_backward_batch(batch.clone(), objective, forward_only)
        torch.testing.assert_close(
            output["model_output"]["log_probs"].values(),
            expected["model_output"]["log_probs"].values(),
            rtol=0.01,
            atol=0.025,
        )
        if not forward_only:
            expected_params = dict(reference.named_parameters())
            for name, parameter in model.named_parameters():
                assert parameter.grad is not None, name
                gradient = parameter.grad.full_tensor() if isinstance(parameter.grad, DTensor) else parameter.grad
                expected_gradient = expected_params[name].grad
                relative_error = (gradient - expected_gradient).float().norm()
                relative_error /= expected_gradient.float().norm().clamp_min(1e-8)
                assert relative_error < 0.04, (name, relative_error.item())
    finally:
        set_spmd_backend(previous_backend)
