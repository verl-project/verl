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
import math
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from verl.utils.distributed.device import (
    get_device_name,
    get_nccl_backend,
    get_torch_device,
    is_device_available,
)
from verl.utils.tensor.torch_functional import entropy_from_logits, logprobs_from_logits_v2
from verl.workers.config.model import resolve_fused_kernel_backend
from verl.workers.kernel.linear_cross_entropy import linear_cross_entropy

DEVICE_NAME = get_device_name()
if DEVICE_NAME == "npu":
    import megatron_adaptor  # noqa: F401

pytestmark = pytest.mark.skipif(
    DEVICE_NAME not in ("cuda", "npu") or not is_device_available(),
    reason="A supported accelerator (CUDA GPU or Ascend NPU) is required",
)


def _require_backend(impl_backend: str):
    if impl_backend == "tilelang":
        pytest.importorskip("tilelang")
        if resolve_fused_kernel_backend("auto") != "tilelang":
            pytest.skip("tilelang linear_cross_entropy backend is only supported on NVIDIA CUDA and Ascend 950")
    elif impl_backend == "triton":
        pytest.importorskip("triton")


# lce_asc builds target_logits in a separate kernel too and still subtracts row_lse unclamped,
# so the non-positive invariant only holds on the CUDA kernels this change touches.
_cuda_only = pytest.mark.skipif(DEVICE_NAME != "cuda", reason="the Ascend tilelang finalizers are not clamped")


@pytest.mark.parametrize("impl_backend", ["tilelang", "triton"])
@pytest.mark.parametrize("num_splits", [1, 5, 31, 32, 33, 297])
def test_local_reduce_matches_pytorch(impl_backend: str, num_splits: int):
    _require_backend(impl_backend)
    torch.manual_seed(num_splits)
    num_tokens = 65
    partial_max = torch.randn(
        num_tokens,
        num_splits,
        device=DEVICE_NAME,
        dtype=torch.float32,
    )
    partial_sum = torch.rand_like(partial_max)
    partial_weighted_sum = torch.randn_like(partial_max)
    actual_max = torch.empty(num_tokens, device=DEVICE_NAME)
    actual_sum = torch.empty_like(actual_max)
    actual_weighted_sum = torch.empty_like(actual_max)

    if impl_backend == "tilelang":
        from verl.workers.kernel.linear_cross_entropy.tilelang import _get_backend_kernels

        backend_kernels = _get_backend_kernels(DEVICE_NAME)
    else:
        if DEVICE_NAME != "npu":
            pytest.skip("Triton local_reduce helper is only exposed on NPU")
        from verl.workers.kernel.linear_cross_entropy.triton import _get_backend_kernels

        backend_kernels = _get_backend_kernels(DEVICE_NAME)

    kernel = backend_kernels.linear_cross_entropy_fwd_local_reduce(num_splits)
    for shift in (0.0, -25.0):
        shifted_partial_max = partial_max + shift
        kernel(
            shifted_partial_max,
            partial_sum,
            partial_weighted_sum,
            actual_max,
            actual_sum,
            actual_weighted_sum,
        )

        expected_max = shifted_partial_max.max(dim=-1).values
        coefficients = torch.exp(shifted_partial_max - expected_max[:, None])
        expected_sum = torch.sum(coefficients * partial_sum, dim=-1)
        expected_weighted_sum = torch.sum(
            coefficients * partial_weighted_sum,
            dim=-1,
        )
        torch.testing.assert_close(actual_max, expected_max)
        torch.testing.assert_close(actual_sum, expected_sum, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            actual_weighted_sum,
            expected_weighted_sum,
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize("impl_backend", ["tilelang", "triton"])
def test_linear_cross_entropy_forward_matches_pytorch(impl_backend: str):
    _require_backend(impl_backend)
    torch.manual_seed(0)
    num_tokens, vocab_size, hidden_size, topk = 1937, 152064, 3584, 4
    temperature = 1.3

    hidden = (
        torch.randn(
            num_tokens,
            hidden_size,
            device=DEVICE_NAME,
            dtype=torch.bfloat16,
        )
        * 0.1
    )
    linear = torch.nn.Linear(
        hidden_size,
        vocab_size,
        bias=False,
        device=DEVICE_NAME,
        dtype=torch.bfloat16,
    )
    labels = torch.randint(
        vocab_size,
        (num_tokens, topk),
        device=DEVICE_NAME,
    )
    labels[0, :] = labels[0, 0]

    actual_logprobs, actual_entropy = linear_cross_entropy(
        hidden,
        linear.weight,
        labels,
        temperature,
        impl_backend=impl_backend,
    )
    single_logprobs, single_entropy = linear_cross_entropy(
        hidden.unsqueeze(0),
        linear.weight,
        labels[None, :, 0],
        temperature,
        impl_backend=impl_backend,
    )

    logits = linear(hidden) / temperature
    expected_logprobs = torch.stack(
        [logprobs_from_logits_v2(logits, labels[:, i]) for i in range(topk)],
        dim=-1,
    )
    expected_entropy = entropy_from_logits(logits)

    assert actual_logprobs.dtype == torch.float32
    assert actual_entropy.dtype == torch.float32
    assert single_logprobs.shape == (1, num_tokens)
    assert single_entropy.shape == (1, num_tokens)
    torch.testing.assert_close(single_logprobs.squeeze(0), actual_logprobs[:, 0])
    torch.testing.assert_close(single_entropy.squeeze(0), actual_entropy)
    torch.testing.assert_close(
        actual_logprobs[0],
        actual_logprobs[0, 0].expand(topk),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        actual_logprobs,
        expected_logprobs.float(),
        atol=2e-2,
        rtol=5e-3,
    )
    torch.testing.assert_close(
        actual_entropy,
        expected_entropy.float(),
        atol=5e-2,
        rtol=5e-3,
    )

    logits_fp32 = logits.float()
    expected_logprobs_fp32 = F.log_softmax(logits_fp32, dim=-1).gather(-1, labels)
    probabilities_fp32 = F.softmax(logits_fp32, dim=-1)
    expected_entropy_fp32 = torch.logsumexp(logits_fp32, dim=-1) - torch.sum(
        probabilities_fp32 * logits_fp32,
        dim=-1,
    )
    torch.testing.assert_close(actual_logprobs, expected_logprobs_fp32, atol=2e-3, rtol=2e-4)
    torch.testing.assert_close(actual_entropy, expected_entropy_fp32, atol=2e-4, rtol=2e-5)


@_cuda_only
@pytest.mark.parametrize("temperature", [1.0, 1.3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_tilelang_confident_labels_have_non_positive_logprobs(temperature: float, dtype: torch.dtype):
    _require_backend("tilelang")
    torch.manual_seed(0)
    num_tokens, vocab_size, hidden_size = 512, 4096, 1024

    hidden = torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=dtype)
    weight = torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=dtype) / hidden_size**0.5
    labels = torch.randint(vocab_size, (num_tokens,), device=DEVICE_NAME)
    # Point every fourth label row along its hidden state so the label logit is also the row max.
    confident = torch.arange(0, num_tokens, 4, device=DEVICE_NAME)
    labels[confident] = confident
    weight[confident] = hidden[confident] * 4.0

    logprobs, _ = linear_cross_entropy(hidden, weight, labels[:, None], temperature, impl_backend="tilelang")

    num_positive = (logprobs > 0).sum().item()
    assert num_positive == 0, f"{num_positive} log-probs above 0, max {logprobs.max().item()}"
    logits_fp32 = hidden.float() @ weight.float().T / temperature
    expected = F.log_softmax(logits_fp32, dim=-1).gather(-1, labels[:, None])
    torch.testing.assert_close(logprobs, expected, atol=2e-3, rtol=2e-4)


@_cuda_only
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_tilelang_multi_label_logprobs_and_grads(dtype: torch.dtype):
    # topk > 1 takes the packed-ABI path, and the backward recomputes logits from lse rather than
    # reading target_logits, so the forward clamp must not move the gradients.
    _require_backend("tilelang")
    torch.manual_seed(0)
    num_tokens, vocab_size, hidden_size, topk = 256, 4096, 1024, 3

    hidden = torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=dtype, requires_grad=True)
    weight = torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=dtype) / hidden_size**0.5
    weight.requires_grad_(True)
    labels = torch.randint(vocab_size, (num_tokens, topk), device=DEVICE_NAME)
    confident = torch.arange(0, num_tokens, 4, device=DEVICE_NAME)
    labels[confident, 0] = confident
    weight.data[confident] = hidden.data[confident] * 4.0

    logprobs, _ = linear_cross_entropy(hidden, weight, labels, 1.0, impl_backend="tilelang")
    assert (logprobs <= 0).all(), f"max log-prob {logprobs.max().item()}"
    logprobs.sum().backward()

    hidden_ref = hidden.detach().float().requires_grad_(True)
    weight_ref = weight.detach().float().requires_grad_(True)
    expected = F.log_softmax(hidden_ref @ weight_ref.T, dim=-1).gather(-1, labels)
    torch.testing.assert_close(logprobs, expected, atol=2e-3, rtol=2e-4)
    expected.sum().backward()
    torch.testing.assert_close(hidden.grad.float(), hidden_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(weight.grad.float(), weight_ref.grad, atol=2e-2, rtol=2e-2)


@_cuda_only
@pytest.mark.parametrize("num_splits", [1, 7])
def test_tilelang_finalize_keeps_logprobs_non_positive(num_splits: int):
    # All three CUDA arch tiers share these two finalize kernels, so the invariant is pinned here as well.
    _require_backend("tilelang")
    from verl.workers.kernel.linear_cross_entropy.tilelang import _get_backend_kernels

    torch.manual_seed(0)
    num_tokens, topk = 64, 2
    partial_max = torch.randn(num_tokens, num_splits, device=DEVICE_NAME)
    partial_sum = torch.rand(num_tokens, num_splits, device=DEVICE_NAME) + 1.0
    partial_weighted_sum = torch.randn_like(partial_sum)
    global_max = partial_max.max(dim=-1).values
    target_logits = (global_max[:, None] + 1e-3).expand(num_tokens, topk).contiguous()

    kernels = _get_backend_kernels(DEVICE_NAME)
    logprobs = torch.empty(num_tokens, topk, device=DEVICE_NAME)
    entropy = torch.empty(num_tokens, device=DEVICE_NAME)
    lse = torch.empty_like(entropy)
    mean_logits = torch.empty_like(entropy)
    kernels.linear_cross_entropy_fwd_finalize_local(num_splits, topk)(
        partial_max,
        partial_sum,
        partial_weighted_sum,
        target_logits,
        logprobs,
        entropy,
        lse,
        mean_logits,
    )

    scale = torch.exp(partial_max - global_max[:, None])
    reduced_sum = (partial_sum * scale).sum(dim=-1)
    reduced = torch.cat(
        [reduced_sum[:, None], (partial_weighted_sum * scale).sum(dim=-1)[:, None], target_logits], dim=-1
    )
    tp_logprobs = torch.empty_like(logprobs)
    kernels.linear_cross_entropy_fwd_finalize(topk)(global_max, reduced, tp_logprobs, entropy, lse, mean_logits)

    expected = -torch.log(reduced_sum)[:, None].expand_as(logprobs)
    assert (logprobs <= 0).all(), f"local finalize max {logprobs.max().item()}"
    assert (tp_logprobs <= 0).all(), f"TP finalize max {tp_logprobs.max().item()}"
    torch.testing.assert_close(logprobs, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(tp_logprobs, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("impl_backend", ["tilelang", "triton"])
def test_single_label_batched_backward_preserves_shape(impl_backend: str):
    _require_backend(impl_backend)
    torch.manual_seed(1)
    batch_size, seq_len, vocab_size, hidden_size = 2, 17, 256, 128
    hidden = torch.randn(
        batch_size,
        seq_len,
        hidden_size,
        device=DEVICE_NAME,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    weight = torch.randn(
        vocab_size,
        hidden_size,
        device=DEVICE_NAME,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    labels = torch.randint(vocab_size, (batch_size, seq_len), device=DEVICE_NAME)

    logprobs, entropy = linear_cross_entropy(hidden, weight, labels, impl_backend=impl_backend)
    grad_hidden, grad_weight = torch.autograd.grad(
        (logprobs, entropy),
        (hidden, weight),
        (torch.ones_like(logprobs), torch.ones_like(entropy)),
    )

    assert logprobs.shape == labels.shape
    assert entropy.shape == hidden.shape[:-1]
    assert grad_hidden.shape == hidden.shape
    assert grad_weight.shape == weight.shape

    flat_labels = labels.reshape(-1).to(torch.int32)
    flat_logprobs, batched_entropy = linear_cross_entropy(hidden, weight, flat_labels, impl_backend=impl_backend)
    assert flat_logprobs.shape == flat_labels.shape
    assert batched_entropy.shape == hidden.shape[:-1]
    grad_hidden_flat, _ = torch.autograd.grad(flat_logprobs.sum(), (hidden, weight))
    assert grad_hidden_flat.shape == hidden.shape

    if impl_backend == "triton":
        for reduction in ("sum", "mean"):
            reduced_logprobs, reduced_entropy = linear_cross_entropy(
                hidden, weight, labels, reduction=reduction, impl_backend=impl_backend
            )
            assert reduced_logprobs.shape == ()
            assert reduced_entropy.shape == hidden.shape[:-1]
            grad_hidden_red, grad_weight_red = torch.autograd.grad(reduced_logprobs, (hidden, weight))
            assert grad_hidden_red.shape == hidden.shape
            assert grad_weight_red.shape == weight.shape

    with pytest.raises(ValueError, match="incompatible with hidden shape"):
        linear_cross_entropy(hidden, weight, labels.transpose(0, 1), impl_backend=impl_backend)


@pytest.mark.parametrize("impl_backend", ["tilelang", "triton"])
@pytest.mark.parametrize("use_entropy_grad", [False, True])
def test_linear_cross_entropy_backward_matches_pytorch(impl_backend: str, use_entropy_grad: bool):
    _require_backend(impl_backend)
    torch.manual_seed(1)
    num_tokens, vocab_size, hidden_size, topk = 1530, 32256, 2048, 4
    temperature = 0.8

    hidden = (
        torch.randn(
            num_tokens,
            hidden_size,
            device=DEVICE_NAME,
            dtype=torch.bfloat16,
        )
        * 0.1
    ).requires_grad_()
    weight = (
        torch.randn(
            vocab_size,
            hidden_size,
            device=DEVICE_NAME,
            dtype=torch.bfloat16,
        )
        * 0.1
    ).requires_grad_()
    labels = torch.randint(
        vocab_size,
        (num_tokens, topk),
        device=DEVICE_NAME,
    )
    labels[0, :] = labels[0, 0]
    grad_logprobs = torch.randn(num_tokens, topk, device=DEVICE_NAME)
    grad_entropy = torch.randn(num_tokens, device=DEVICE_NAME)

    hidden_actual = hidden.detach().reshape(1, num_tokens, hidden_size).requires_grad_()
    weight_actual = weight.detach().clone().requires_grad_()
    actual_logprobs, actual_entropy = linear_cross_entropy(
        hidden_actual,
        weight_actual,
        labels.unsqueeze(0),
        temperature,
        impl_backend=impl_backend,
    )
    assert actual_logprobs.shape == (1, num_tokens, topk)
    assert actual_entropy.shape == (1, num_tokens)
    actual_outputs = (actual_logprobs, actual_entropy) if use_entropy_grad else (actual_logprobs,)
    actual_output_grads = (
        (grad_logprobs.unsqueeze(0), grad_entropy.unsqueeze(0)) if use_entropy_grad else (grad_logprobs.unsqueeze(0),)
    )
    actual_grad_hidden, actual_grad_weight = torch.autograd.grad(
        actual_outputs,
        (hidden_actual, weight_actual),
        actual_output_grads,
    )

    hidden_ref = hidden.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    logits_ref = F.linear(hidden_ref, weight_ref) / temperature
    logprobs_ref = torch.stack(
        [logprobs_from_logits_v2(logits_ref, labels[:, i]) for i in range(topk)],
        dim=-1,
    )
    entropy_ref = entropy_from_logits(logits_ref)
    expected_outputs = (logprobs_ref, entropy_ref) if use_entropy_grad else (logprobs_ref,)
    expected_grad_hidden, expected_grad_weight = torch.autograd.grad(
        expected_outputs,
        (hidden_ref, weight_ref),
        (grad_logprobs, grad_entropy) if use_entropy_grad else (grad_logprobs,),
    )

    torch.testing.assert_close(
        actual_grad_hidden.reshape_as(expected_grad_hidden),
        expected_grad_hidden,
        atol=3e-2,
        rtol=1e-2,
    )
    torch.testing.assert_close(
        actual_grad_weight,
        expected_grad_weight,
        atol=1e-2,
        rtol=1e-2,
    )


@pytest.mark.parametrize("impl_backend", ["tilelang", "triton"])
@pytest.mark.parametrize("use_entropy_grad", [False, True])
def test_linear_cross_entropy_single_label_and_unaligned_vocab_boundaries(
    impl_backend: str,
    use_entropy_grad: bool,
):
    _require_backend(impl_backend)
    torch.manual_seed(7)
    # 9503 exercises partial forward splits (9503 % 512 != 0), multiple backward
    # chunks (> 8192), and partial tail tiles (9503 % 128 != 0).
    num_tokens, vocab_size, hidden_size = 131, 9503, 256
    temperature = 0.9

    hidden_base = torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.1
    weight_base = torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.1
    # Force strictly negative logits on early rows (spread across 32 channels so
    # weights stay O(0.3) in bf16) so out-of-bounds zero-padding or 0-initialized
    # row maxima would introduce large logsumexp errors.
    hidden_base[:8, :32] = -1.0
    weight_base[:, :32] = 0.35 * temperature
    weight_base[vocab_size - 1, :32] = 0.05 * temperature

    # Slice from a 2-column tensor so the 1D single-label input is non-contiguous.
    labels_pair = torch.randint(vocab_size, (num_tokens, 2), device=DEVICE_NAME)
    labels = labels_pair[:, 0]
    boundary_ids = [0, 511, 512, 8191, 8192, vocab_size - 1]
    for idx, tok_id in enumerate(boundary_ids):
        labels[idx] = tok_id

    grad_logprobs = torch.randn(num_tokens, device=DEVICE_NAME)
    grad_entropy = torch.randn(num_tokens, device=DEVICE_NAME)

    hidden_actual = hidden_base.detach().clone().requires_grad_()
    weight_actual = weight_base.detach().clone().requires_grad_()
    actual_logprobs, actual_entropy = linear_cross_entropy(
        hidden_actual,
        weight_actual,
        labels,
        temperature,
        impl_backend=impl_backend,
    )
    assert actual_logprobs.shape == (num_tokens,)
    assert actual_entropy.shape == (num_tokens,)

    hidden_ref = hidden_base.detach().clone().requires_grad_()
    weight_ref = weight_base.detach().clone().requires_grad_()
    logits_fp32 = (hidden_ref.float() @ weight_ref.float().T) / temperature
    expected_logprobs = -F.cross_entropy(logits_fp32, labels, reduction="none")
    probs_fp32 = F.softmax(logits_fp32, dim=-1)
    expected_entropy = torch.logsumexp(logits_fp32, dim=-1) - torch.sum(probs_fp32 * logits_fp32, dim=-1)

    torch.testing.assert_close(actual_logprobs, expected_logprobs, atol=2e-3, rtol=2e-4)
    torch.testing.assert_close(actual_entropy, expected_entropy, atol=2e-3, rtol=2e-4)

    actual_outputs = (actual_logprobs, actual_entropy) if use_entropy_grad else (actual_logprobs,)
    expected_outputs = (expected_logprobs, expected_entropy) if use_entropy_grad else (expected_logprobs,)
    upstream_grads = (grad_logprobs, grad_entropy) if use_entropy_grad else (grad_logprobs,)

    actual_grad_hidden, actual_grad_weight = torch.autograd.grad(
        actual_outputs,
        (hidden_actual, weight_actual),
        upstream_grads,
    )
    expected_grad_hidden, expected_grad_weight = torch.autograd.grad(
        expected_outputs,
        (hidden_ref, weight_ref),
        upstream_grads,
    )

    torch.testing.assert_close(actual_grad_hidden, expected_grad_hidden, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(actual_grad_weight, expected_grad_weight, atol=1.5e-2, rtol=1.5e-2)


def _run_tensor_parallel_test(rank: int, world_size: int, init_file: str, impl_backend: str):
    get_torch_device().set_device(rank)
    dist.init_process_group(
        backend=get_nccl_backend(),
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )

    from megatron.core import ModelParallelConfig
    from megatron.core import parallel_state as mpu
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    from verl.workers.engine.megatron.utils.tensor_parallel import (
        vocab_parallel_entropy,
        vocab_parallel_log_probs_from_logits,
    )

    mpu.initialize_model_parallel(tensor_model_parallel_size=world_size)
    tp_group = mpu.get_tensor_model_parallel_group()

    try:
        torch.manual_seed(1234)
        num_tokens, global_vocab_size, hidden_size, topk = 1937, 152064, 3584, 4
        local_vocab_size = global_vocab_size // world_size
        temperature = 1.3

        hidden = (
            torch.randn(
                num_tokens,
                hidden_size,
                device=get_device_name(),
                dtype=torch.bfloat16,
            )
            * 0.1
        )
        labels = torch.randint(
            global_vocab_size,
            (num_tokens, topk),
            device=hidden.device,
        )
        labels[0, :] = local_vocab_size + 7
        labels[1] = torch.tensor(
            [0, local_vocab_size - 1, local_vocab_size, global_vocab_size - 1],
            device=hidden.device,
        )
        dist.broadcast(hidden, src=0, group=tp_group)
        dist.broadcast(labels, src=0, group=tp_group)

        config = ModelParallelConfig(
            params_dtype=torch.bfloat16,
            use_cpu_initialization=False,
            perform_initialization=False,
            gradient_accumulation_fusion=False,
            sequence_parallel=False,
        )
        linear = ColumnParallelLinear(
            hidden_size,
            global_vocab_size,
            config=config,
            init_method=torch.nn.init.xavier_normal_,
            bias=False,
            gather_output=False,
            tp_group=tp_group,
        )
        torch.manual_seed(5678 + rank)
        with torch.no_grad():
            linear.weight.normal_(mean=0.0, std=0.02)
        local_logits, _ = linear(hidden)
        local_logits = local_logits / temperature

        expected_entropy = vocab_parallel_entropy(local_logits)
        expected_logprobs = torch.stack(
            [vocab_parallel_log_probs_from_logits(local_logits, labels[:, i]) for i in range(topk)],
            dim=-1,
        )
        actual_logprobs, actual_entropy = linear_cross_entropy(
            hidden,
            linear.weight,
            labels,
            temperature,
            dist_process_group=tp_group,
            impl_backend=impl_backend,
        )

        torch.testing.assert_close(
            actual_logprobs,
            expected_logprobs.float(),
            atol=2e-2,
            rtol=5e-3,
        )
        torch.testing.assert_close(
            actual_entropy,
            expected_entropy.float(),
            atol=5e-2,
            rtol=5e-3,
        )
        torch.testing.assert_close(
            actual_logprobs[0],
            actual_logprobs[0, 0].expand(topk),
            atol=0,
            rtol=0,
        )

        for use_entropy_grad in (False, True):
            torch.manual_seed(9102)
            grad_logprobs = torch.randn(num_tokens, topk, device=hidden.device)
            grad_entropy = torch.randn(num_tokens, device=hidden.device)
            dist.broadcast(grad_logprobs, src=0, group=tp_group)
            dist.broadcast(grad_entropy, src=0, group=tp_group)
            output_grads = (grad_logprobs, grad_entropy) if use_entropy_grad else (grad_logprobs,)

            hidden_ref = hidden.detach().clone().requires_grad_()
            local_logits_ref, _ = linear(hidden_ref)
            local_logits_ref = local_logits_ref / temperature
            entropy_ref = vocab_parallel_entropy(local_logits_ref)
            logprobs_ref = torch.stack(
                [
                    vocab_parallel_log_probs_from_logits(
                        local_logits_ref,
                        labels[:, i],
                    )
                    for i in range(topk)
                ],
                dim=-1,
            )
            outputs_ref = (logprobs_ref, entropy_ref) if use_entropy_grad else (logprobs_ref,)
            expected_grad_hidden, expected_grad_weight = torch.autograd.grad(
                outputs_ref,
                (hidden_ref, linear.weight),
                output_grads,
            )

            hidden_actual = hidden.detach().clone().requires_grad_()
            weight_actual = linear.weight.detach().clone().requires_grad_()
            logprobs_actual, entropy_actual = linear_cross_entropy(
                hidden_actual,
                weight_actual,
                labels,
                temperature,
                dist_process_group=tp_group,
                impl_backend=impl_backend,
            )
            outputs_actual = (logprobs_actual, entropy_actual) if use_entropy_grad else (logprobs_actual,)
            actual_grad_hidden, actual_grad_weight = torch.autograd.grad(
                outputs_actual,
                (hidden_actual, weight_actual),
                output_grads,
            )
            dist.all_reduce(actual_grad_hidden, group=tp_group)

            torch.testing.assert_close(
                actual_grad_hidden,
                expected_grad_hidden,
                atol=1e-2,
                rtol=1e-2,
            )
            torch.testing.assert_close(
                actual_grad_weight,
                expected_grad_weight,
                atol=1e-2,
                rtol=1e-2,
            )
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize("impl_backend", ["tilelang", "triton"])
def test_linear_cross_entropy_matches_tensor_parallel_pytorch(impl_backend: str):
    _require_backend(impl_backend)
    world_size = 2
    if get_torch_device().device_count() < world_size:
        pytest.skip(f"TP test requires at least {world_size} accelerator devices")

    with tempfile.TemporaryDirectory() as temp_dir:
        init_file = f"{temp_dir}/distributed_init"
        mp.spawn(
            _run_tensor_parallel_test,
            args=(world_size, init_file, impl_backend),
            nprocs=world_size,
            join=True,
        )


def _reference_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    bias: torch.Tensor | None = None,
    softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw_logits = hidden.float() @ weight.float().T
    if bias is not None:
        raw_logits = raw_logits + bias.float()
    if softcap is not None:
        raw_logits = torch.tanh(raw_logits / softcap) * softcap
    logits = raw_logits / temperature
    if labels.ndim == 2:
        logprobs = F.log_softmax(logits, dim=-1).gather(-1, labels.to(torch.int64))
    else:
        logprobs = -F.cross_entropy(logits, labels.to(torch.int64), reduction="none")
    probs = F.softmax(logits, dim=-1)
    entropy = torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)
    return logprobs, entropy


@pytest.mark.parametrize("impl_backend", ["tilelang", "triton"])
@pytest.mark.parametrize(
    ("use_bias", "softcap"),
    [
        (True, None),
        (False, 10.0),
        (True, 10.0),
    ],
)
@pytest.mark.parametrize(
    ("topk", "use_entropy_grad"),
    [
        (1, True),
        (4, False),
        (12, True),
    ],
)
def test_linear_cross_entropy_bias_and_softcap_matches_pytorch(
    impl_backend: str,
    use_bias: bool,
    softcap: float | None,
    topk: int,
    use_entropy_grad: bool,
):
    _require_backend(impl_backend)

    torch.manual_seed(42)
    # Unaligned vocab size exercises partial tiles and multi-chunk backward.
    num_tokens, vocab_size, hidden_size = 139, 9503, 256
    temperature = 0.7

    # Scale hidden/weight so raw logits reach ~[-20, 20], strongly saturating tanh(raw / 10).
    hidden_base = torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.5
    weight_base = torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.5
    bias_base = torch.randn(vocab_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 1.2 if use_bias else None

    if topk == 1:
        labels = torch.randint(vocab_size, (num_tokens,), device=DEVICE_NAME)
        labels[0] = 0
        labels[1] = vocab_size - 1
        grad_logprobs = torch.randn(num_tokens, device=DEVICE_NAME)
    else:
        labels = torch.randint(vocab_size, (num_tokens, topk), device=DEVICE_NAME)
        labels[0, :] = labels[0, 0]
        labels[1, 0] = 0
        labels[1, -1] = vocab_size - 1
        grad_logprobs = torch.randn(num_tokens, topk, device=DEVICE_NAME) / math.sqrt(topk)
    grad_entropy = torch.randn(num_tokens, device=DEVICE_NAME)

    hidden_actual = hidden_base.detach().clone().requires_grad_()
    weight_actual = weight_base.detach().clone().requires_grad_()
    bias_actual = bias_base.detach().clone().requires_grad_() if use_bias else None
    actual_logprobs, actual_entropy = linear_cross_entropy(
        hidden_actual,
        weight_actual,
        labels,
        temperature,
        bias=bias_actual,
        softcap=softcap,
        impl_backend=impl_backend,
    )

    hidden_ref = hidden_base.detach().clone().requires_grad_()
    weight_ref = weight_base.detach().clone().requires_grad_()
    bias_ref = bias_base.detach().clone().requires_grad_() if use_bias else None
    expected_logprobs, expected_entropy = _reference_linear_cross_entropy(
        hidden_ref,
        weight_ref,
        labels,
        temperature,
        bias=bias_ref,
        softcap=softcap,
    )

    torch.testing.assert_close(actual_logprobs, expected_logprobs, atol=5e-3, rtol=1e-3)
    torch.testing.assert_close(actual_entropy, expected_entropy, atol=5e-3, rtol=1e-3)

    actual_outputs = (actual_logprobs, actual_entropy) if use_entropy_grad else (actual_logprobs,)
    expected_outputs = (expected_logprobs, expected_entropy) if use_entropy_grad else (expected_logprobs,)
    upstream_grads = (grad_logprobs, grad_entropy) if use_entropy_grad else (grad_logprobs,)

    actual_inputs = (hidden_actual, weight_actual, bias_actual) if use_bias else (hidden_actual, weight_actual)
    ref_inputs = (hidden_ref, weight_ref, bias_ref) if use_bias else (hidden_ref, weight_ref)
    actual_grads = torch.autograd.grad(actual_outputs, actual_inputs, upstream_grads)
    expected_grads = torch.autograd.grad(expected_outputs, ref_inputs, upstream_grads)

    torch.testing.assert_close(actual_grads[0], expected_grads[0], atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(actual_grads[1], expected_grads[1], atol=3e-2, rtol=2e-2)
    if use_bias:
        assert actual_grads[2].dtype == bias_actual.dtype
        torch.testing.assert_close(actual_grads[2], expected_grads[2], atol=3e-2, rtol=2e-2)

        # Also verify frozen bias (requires_grad=False) works cleanly.
        h_frozen = hidden_base.detach().clone().requires_grad_()
        w_frozen = weight_base.detach().clone().requires_grad_()
        b_frozen = bias_base.detach().clone()
        lp_f, ent_f = linear_cross_entropy(
            h_frozen, w_frozen, labels, temperature, bias=b_frozen, softcap=softcap, impl_backend=impl_backend
        )
        gh_f, gw_f = torch.autograd.grad(
            (lp_f, ent_f) if use_entropy_grad else (lp_f,),
            (h_frozen, w_frozen),
            upstream_grads,
        )
        torch.testing.assert_close(gh_f, actual_grads[0], atol=0, rtol=0)
        torch.testing.assert_close(gw_f, actual_grads[1], atol=0, rtol=0)


@pytest.mark.parametrize("impl_backend", ["tilelang", "triton"])
def test_linear_cross_entropy_strongly_negative_logits_no_nan(impl_backend: str):
    """Regression test for all-negative logit rows avoiding 0-initialized max underflow."""
    _require_backend(impl_backend)

    torch.manual_seed(11)
    num_tokens, vocab_size, hidden_size = 64, 4096, 256
    temperature = 1.0
    hidden = torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.1
    weight = torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.1
    bias = torch.full((vocab_size,), -120.0, device=DEVICE_NAME, dtype=torch.float32)
    bias += torch.randn(vocab_size, device=DEVICE_NAME, dtype=torch.float32) * 0.5
    labels = torch.randint(vocab_size, (num_tokens,), device=DEVICE_NAME)

    hidden_a = hidden.detach().clone().requires_grad_()
    weight_a = weight.detach().clone().requires_grad_()
    bias_a = bias.detach().clone().requires_grad_()
    lp_a, ent_a = linear_cross_entropy(
        hidden_a,
        weight_a,
        labels,
        temperature,
        bias=bias_a,
        impl_backend=impl_backend,
    )
    assert torch.isfinite(lp_a).all()
    assert torch.isfinite(ent_a).all()
    gh_a, gw_a, gb_a = torch.autograd.grad((lp_a.sum() + ent_a.sum()), (hidden_a, weight_a, bias_a))
    assert torch.isfinite(gh_a).all()
    assert torch.isfinite(gw_a).all()
    assert torch.isfinite(gb_a).all()

    hidden_r = hidden.detach().clone().requires_grad_()
    weight_r = weight.detach().clone().requires_grad_()
    bias_r = bias.detach().clone().requires_grad_()
    lp_r, ent_r = _reference_linear_cross_entropy(hidden_r, weight_r, labels, temperature, bias=bias_r)
    gh_r, gw_r, gb_r = torch.autograd.grad((lp_r.sum() + ent_r.sum()), (hidden_r, weight_r, bias_r))

    torch.testing.assert_close(lp_a, lp_r, atol=5e-3, rtol=1e-3)
    torch.testing.assert_close(ent_a, ent_r, atol=5e-3, rtol=1e-3)
    torch.testing.assert_close(gh_a, gh_r, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(gw_a, gw_r, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(gb_a, gb_r, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("backward_mode", ["split_n", "separate", "fuse_mn"])
def test_triton_all_backward_modes_bias_and_softcap(backward_mode: str):
    _require_backend("triton")

    from verl.workers.kernel.linear_cross_entropy.triton import _get_backend_kernels

    lce_backend = _get_backend_kernels(DEVICE_NAME)

    mode_map = {
        "split_n": lce_backend.BackwardEnum._Split_Dlogits_N,
        "separate": lce_backend.BackwardEnum._Total_Separate,
        "fuse_mn": lce_backend.BackwardEnum._Total_Fuse_MN,
    }
    prev_mode = lce_backend._config._backward
    lce_backend.set_backward_method(mode_map[backward_mode])
    try:
        torch.manual_seed(17)
        num_tokens, vocab_size, hidden_size, topk = 67, 2048, 256, 3
        temperature, softcap = 0.8, 25.0
        hidden_base = torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.7
        weight_base = torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.7
        bias_base = torch.randn(vocab_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 1.2
        labels = torch.randint(vocab_size, (num_tokens, topk), device=DEVICE_NAME)
        g_lp = torch.randn(num_tokens, topk, device=DEVICE_NAME)
        g_ent = torch.randn(num_tokens, device=DEVICE_NAME)

        h_a = hidden_base.detach().clone().requires_grad_()
        w_a = weight_base.detach().clone().requires_grad_()
        b_a = bias_base.detach().clone().requires_grad_()
        lp_a, ent_a = linear_cross_entropy(
            h_a, w_a, labels, temperature, bias=b_a, softcap=softcap, impl_backend="triton"
        )
        gh_a, gw_a, gb_a = torch.autograd.grad((lp_a, ent_a), (h_a, w_a, b_a), (g_lp, g_ent))

        h_r = hidden_base.detach().clone().requires_grad_()
        w_r = weight_base.detach().clone().requires_grad_()
        b_r = bias_base.detach().clone().requires_grad_()
        lp_r, ent_r = _reference_linear_cross_entropy(h_r, w_r, labels, temperature, bias=b_r, softcap=softcap)
        gh_r, gw_r, gb_r = torch.autograd.grad((lp_r, ent_r), (h_r, w_r, b_r), (g_lp, g_ent))

        torch.testing.assert_close(lp_a, lp_r, atol=5e-3, rtol=1e-3)
        torch.testing.assert_close(ent_a, ent_r, atol=5e-3, rtol=1e-3)
        torch.testing.assert_close(gh_a.to(gh_r.dtype), gh_r, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(gw_a.to(gw_r.dtype), gw_r, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(gb_a.to(gb_r.dtype), gb_r, atol=3e-2, rtol=2e-2)
    finally:
        lce_backend.set_backward_method(prev_mode)


@pytest.mark.parametrize("impl_backend", ["tilelang", "triton"])
def test_linear_cross_entropy_bias_and_softcap_validation(impl_backend: str):
    _require_backend(impl_backend)

    hidden = torch.randn(4, 128, device=DEVICE_NAME, dtype=torch.bfloat16)
    weight = torch.randn(256, 128, device=DEVICE_NAME, dtype=torch.bfloat16)
    labels = torch.randint(256, (4,), device=DEVICE_NAME)

    for bad_softcap in (0.0, -10.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="softcap must be a positive finite float"):
            linear_cross_entropy(hidden, weight, labels, softcap=bad_softcap, impl_backend=impl_backend)

    with pytest.raises(ValueError, match="bias must have shape"):
        linear_cross_entropy(
            hidden,
            weight,
            labels,
            bias=torch.zeros(128, device=DEVICE_NAME, dtype=torch.bfloat16),
            impl_backend=impl_backend,
        )

    with pytest.raises(ValueError, match="floating-point dtype"):
        linear_cross_entropy(
            hidden,
            weight,
            labels,
            bias=torch.zeros(256, device=DEVICE_NAME, dtype=torch.int32),
            impl_backend=impl_backend,
        )

    with pytest.raises(NotImplementedError, match="bias"):
        linear_cross_entropy(
            hidden,
            weight,
            labels,
            bias=torch.zeros(256, device=DEVICE_NAME, dtype=torch.bfloat16),
            impl_backend="liger",
        )

    with pytest.raises(NotImplementedError, match="softcap"):
        linear_cross_entropy(
            hidden,
            weight,
            labels,
            softcap=30.0,
            impl_backend="liger",
        )


def _run_tp_bias_softcap_test(rank: int, world_size: int, init_file: str, impl_backend: str):
    get_torch_device().set_device(rank)
    dist.init_process_group(
        backend=get_nccl_backend(),
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )

    from megatron.core import ModelParallelConfig
    from megatron.core import parallel_state as mpu
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    from verl.workers.engine.megatron.utils.tensor_parallel import (
        vocab_parallel_entropy,
        vocab_parallel_log_probs_from_logits,
    )

    mpu.initialize_model_parallel(tensor_model_parallel_size=world_size)
    tp_group = mpu.get_tensor_model_parallel_group()

    try:
        device = torch.device(f"{get_device_name()}:{rank}")
        torch.manual_seed(2026)
        num_tokens, global_vocab_size, hidden_size, topk = 131, 4096, 256, 4
        local_vocab_size = global_vocab_size // world_size
        temperature, softcap = 0.7, 4.0

        hidden = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16) * 0.5
        labels = torch.randint(global_vocab_size, (num_tokens, topk), device=device)
        labels[0] = torch.tensor([0, local_vocab_size - 1, local_vocab_size, global_vocab_size - 1], device=device)
        dist.broadcast(hidden, src=0, group=tp_group)
        dist.broadcast(labels, src=0, group=tp_group)

        config = ModelParallelConfig(
            params_dtype=torch.bfloat16,
            use_cpu_initialization=False,
            perform_initialization=False,
            gradient_accumulation_fusion=False,
            sequence_parallel=False,
        )
        linear = ColumnParallelLinear(
            hidden_size,
            global_vocab_size,
            config=config,
            init_method=torch.nn.init.xavier_normal_,
            bias=True,
            skip_bias_add=False,
            gather_output=False,
            tp_group=tp_group,
        )
        torch.manual_seed(5678 + rank)
        with torch.no_grad():
            linear.weight.normal_(mean=0.0, std=0.15)
            linear.bias.normal_(mean=0.0, std=0.5)

        local_logits, _ = linear(hidden)
        local_logits = torch.tanh(local_logits.float() / softcap) * (softcap / temperature)
        expected_entropy = vocab_parallel_entropy(local_logits)
        expected_logprobs = torch.stack(
            [vocab_parallel_log_probs_from_logits(local_logits.clone(), labels[:, i]) for i in range(topk)],
            dim=-1,
        )

        actual_lp, actual_ent = linear_cross_entropy(
            hidden,
            linear.weight,
            labels,
            temperature,
            dist_process_group=tp_group,
            bias=linear.bias,
            softcap=softcap,
            impl_backend=impl_backend,
        )

        torch.testing.assert_close(actual_lp, expected_logprobs.float(), atol=2e-2, rtol=5e-3)
        torch.testing.assert_close(actual_ent, expected_entropy.float(), atol=5e-2, rtol=5e-3)

        for use_entropy_grad in (False, True):
            torch.manual_seed(9102)
            grad_logprobs = torch.randn(num_tokens, topk, device=device)
            grad_entropy = torch.randn(num_tokens, device=device)
            dist.broadcast(grad_logprobs, src=0, group=tp_group)
            dist.broadcast(grad_entropy, src=0, group=tp_group)
            output_grads = (grad_logprobs, grad_entropy) if use_entropy_grad else (grad_logprobs,)

            hidden_ref = hidden.detach().clone().requires_grad_()
            local_logits_ref, _ = linear(hidden_ref)
            local_logits_ref = torch.tanh(local_logits_ref.float() / softcap) * (softcap / temperature)
            entropy_ref = vocab_parallel_entropy(local_logits_ref)
            logprobs_ref = torch.stack(
                [vocab_parallel_log_probs_from_logits(local_logits_ref.clone(), labels[:, i]) for i in range(topk)],
                dim=-1,
            )
            outputs_ref = (logprobs_ref, entropy_ref) if use_entropy_grad else (logprobs_ref,)
            gh_ref, gw_ref, gb_ref = torch.autograd.grad(
                outputs_ref,
                (hidden_ref, linear.weight, linear.bias),
                output_grads,
            )

            hidden_actual = hidden.detach().clone().requires_grad_()
            weight_actual = linear.weight.detach().clone().requires_grad_()
            bias_actual = linear.bias.detach().clone().requires_grad_()
            lp_actual, ent_actual = linear_cross_entropy(
                hidden_actual,
                weight_actual,
                labels,
                temperature,
                dist_process_group=tp_group,
                bias=bias_actual,
                softcap=softcap,
                impl_backend=impl_backend,
            )
            outputs_actual = (lp_actual, ent_actual) if use_entropy_grad else (lp_actual,)
            gh_actual, gw_actual, gb_actual = torch.autograd.grad(
                outputs_actual,
                (hidden_actual, weight_actual, bias_actual),
                output_grads,
            )
            dist.all_reduce(gh_actual, group=tp_group)

            torch.testing.assert_close(gh_actual, gh_ref, atol=3e-2, rtol=2e-2)
            torch.testing.assert_close(gw_actual, gw_ref, atol=3e-2, rtol=2e-2)
            torch.testing.assert_close(gb_actual, gb_ref, atol=3e-2, rtol=2e-2)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize("impl_backend", ["tilelang", "triton"])
def test_linear_cross_entropy_tp_bias_and_softcap(impl_backend: str):
    _require_backend(impl_backend)
    world_size = 2
    if get_torch_device().device_count() < world_size:
        pytest.skip(f"TP test requires at least {world_size} accelerator devices")

    with tempfile.TemporaryDirectory() as temp_dir:
        init_file = f"{temp_dir}/distributed_init"
        mp.spawn(
            _run_tp_bias_softcap_test,
            args=(world_size, init_file, impl_backend),
            nprocs=world_size,
            join=True,
        )


@pytest.mark.parametrize("bias_shift", [-120.0, 120.0])
@pytest.mark.parametrize("backward_mode", ["fuse_mn", "separate", "split_n"])
def test_triton_backward_unaligned_vocab_and_extreme_bias_finite(bias_shift: float, backward_mode: str):
    """Unaligned num_tokens/vocab_size with extreme biases must not produce inf*0=NaN on padded tiles."""
    _require_backend("triton")
    if DEVICE_NAME != "cuda":
        pytest.skip("CUDA Triton backward mode regression test")

    from verl.workers.kernel.linear_cross_entropy.triton import lce_cuda

    mode_map = {
        "fuse_mn": lce_cuda.BackwardEnum._Total_Fuse_MN,
        "separate": lce_cuda.BackwardEnum._Total_Separate,
        "split_n": lce_cuda.BackwardEnum._Split_Dlogits_N,
    }
    prev_mode = lce_cuda._config._backward
    lce_cuda.set_backward_method(mode_map[backward_mode])
    try:
        torch.manual_seed(123)
        num_tokens, hidden_size, vocab_size = 17, 128, 129
        hidden = (torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.2).requires_grad_()
        weight = (torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.1).requires_grad_()
        bias = (torch.randn(vocab_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.5 + bias_shift).requires_grad_()
        labels = torch.randint(0, vocab_size, (num_tokens,), device=DEVICE_NAME)
        grad_lp = torch.randn(num_tokens, device=DEVICE_NAME, dtype=torch.float32)
        grad_ent = torch.randn(num_tokens, device=DEVICE_NAME, dtype=torch.float32)

        lp, ent = linear_cross_entropy(hidden, weight, labels, 1.0, bias=bias, impl_backend="triton")
        gh, gw, gb = torch.autograd.grad((lp, ent), (hidden, weight, bias), (grad_lp, grad_ent))

        assert torch.isfinite(lp).all() and torch.isfinite(ent).all()
        assert torch.isfinite(gh).all() and torch.isfinite(gw).all() and torch.isfinite(gb).all()

        hidden_ref = hidden.detach().clone().requires_grad_()
        weight_ref = weight.detach().clone().requires_grad_()
        bias_ref = bias.detach().clone().requires_grad_()
        logits_ref = hidden_ref.float() @ weight_ref.float().T + bias_ref.float()
        lp_ref = -F.cross_entropy(logits_ref, labels, reduction="none")
        probs_ref = F.softmax(logits_ref, dim=-1)
        ent_ref = torch.logsumexp(logits_ref, dim=-1) - torch.sum(probs_ref * logits_ref, dim=-1)
        gh_ref, gw_ref, gb_ref = torch.autograd.grad(
            (lp_ref, ent_ref), (hidden_ref, weight_ref, bias_ref), (grad_lp, grad_ent)
        )

        torch.testing.assert_close(gh.float(), gh_ref.float(), atol=2e-2, rtol=3e-2)
        torch.testing.assert_close(gw.float(), gw_ref.float(), atol=2e-2, rtol=3e-2)
        torch.testing.assert_close(gb.float(), gb_ref.float(), atol=2e-2, rtol=3e-2)
    finally:
        lce_cuda.set_backward_method(prev_mode)
