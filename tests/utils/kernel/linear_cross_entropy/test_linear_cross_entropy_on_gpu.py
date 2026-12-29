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
import ctypes
import math
import tempfile
from unittest.mock import patch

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
    elif impl_backend == "rocm_gluon":
        _require_rocm_gluon()


def _require_rocm_gluon():
    """Skip unless impl_backend="triton" dispatches to the Gluon implementation (ROCm gfx950)."""
    pytest.importorskip("triton.experimental.gluon")
    if DEVICE_NAME != "cuda" or torch.version.hip is None:
        pytest.skip("the Gluon linear_cross_entropy implementation is only used on ROCm GPUs")
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
        pytest.skip("the Gluon linear_cross_entropy implementation is only used on AMD gfx950 GPUs")


@pytest.fixture(autouse=True)
def _triton_kernels_for_triton_tests(request, monkeypatch):
    """``test_triton_*`` cover the Triton kernels (lce_cuda); on gfx950 keep them off the Gluon dispatch."""
    if request.node.name.startswith("test_triton_"):
        monkeypatch.setenv("VERL_LCE_TRITON_ROCM_GLUON", "0")


@pytest.fixture
def rocm_gluon_calls(monkeypatch):
    """Count calls into the Gluon implementation made by impl_backend="triton"."""
    from verl.workers.kernel.linear_cross_entropy.triton import lce_rocm_kernel_gfx950

    calls = []
    original = lce_rocm_kernel_gfx950.linear_cross_entropy

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(lce_rocm_kernel_gfx950, "linear_cross_entropy", spy)
    return calls


@pytest.fixture
def ieee_matmul():
    original_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(original_precision)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("selected_only", [False, True])
def test_liger_selected_queries_match_pytorch(monkeypatch, ieee_matmul, dtype, selected_only):
    if DEVICE_NAME != "cuda" or torch.version.hip:
        pytest.skip("Liger per-token selected IDs require NVIDIA CUDA")
    if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (10, 3)):
        pytest.skip("Liger per-token selected IDs require supported Hopper/Blackwell GPUs")
    monkeypatch.delenv("LIGER_KERNEL_IMPL", raising=False)
    monkeypatch.delenv("LIGER_ENABLE_CUTILE_SCALED_CE", raising=False)
    pytest.importorskip("liger_kernel")
    pytest.importorskip("cuda.tile")
    # Force multiple token chunks without allocating a large reference logits tensor.
    monkeypatch.setenv("LIGER_CUTILE_SCALED_CE_WORKSPACE_MB", "1")
    torch.manual_seed(42)
    hidden = (torch.randn(2, 137, 64, device=DEVICE_NAME, dtype=dtype) * 0.1).requires_grad_()
    weight = (torch.randn(4096, 64, device=DEVICE_NAME, dtype=dtype) * 0.1).requires_grad_()
    labels = torch.randint(4096, (2, 137, 6), device=DEVICE_NAME)[..., ::2]
    labels[..., -1, 1] = labels[..., -1, 0]
    labels[..., 2] = labels[..., 1]
    labels[0, 0, 0] = -100
    temperature = 0.7

    log_probs, entropy = linear_cross_entropy(hidden, weight, labels, temperature, impl_backend="liger")

    ref_hidden = hidden.detach().float().requires_grad_()
    ref_weight = weight.detach().float().requires_grad_()
    logits = (ref_hidden @ ref_weight.T) / temperature
    full_log_probs = logits.log_softmax(-1)
    valid = labels[..., 0] != -100
    expected_log_probs = full_log_probs.gather(-1, labels.clamp_min(0)) * valid.unsqueeze(-1)
    expected_entropy = -(full_log_probs.exp() * full_log_probs).sum(-1) * valid
    assert log_probs.dtype == entropy.dtype == torch.float32
    torch.testing.assert_close(log_probs, expected_log_probs, atol=2e-3, rtol=2e-4)
    torch.testing.assert_close(entropy, expected_entropy, atol=2e-3, rtol=2e-4)

    if selected_only:
        grads = torch.randn_like(log_probs[..., 1:]) / entropy.numel()
        actual_grads = torch.autograd.grad(log_probs[..., 1:], (hidden, weight), grads)
        expected_grads = torch.autograd.grad(expected_log_probs[..., 1:], (ref_hidden, ref_weight), grads)
    else:
        grads = (torch.randn_like(log_probs) / entropy.numel(), torch.randn_like(entropy) / entropy.numel())
        actual_grads = torch.autograd.grad((log_probs, entropy), (hidden, weight), grads)
        expected_grads = torch.autograd.grad((expected_log_probs, expected_entropy), (ref_hidden, ref_weight), grads)
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual.float(), expected, atol=1e-5, rtol=3e-2 if dtype == torch.bfloat16 else 1e-4)
        relative_error = (actual.float() - expected).norm() / expected.norm().clamp_min(1e-8)
        assert relative_error < (0.03 if dtype == torch.bfloat16 else 1e-4)


@pytest.mark.parametrize("impl_backend", ["tilelang", "triton", "rocm_gluon"])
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
    elif impl_backend == "rocm_gluon":
        from verl.workers.kernel.linear_cross_entropy.triton.lce_rocm_kernel_gfx950 import _get_backend_kernels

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
        if impl_backend == "rocm_gluon":
            # Gluon keeps every weighted sum relative to its own max (sum p * (z - max)), so merging
            # re-bases each split onto the merged max.
            expected_weighted_sum = torch.sum(
                coefficients * (partial_weighted_sum + (shifted_partial_max - expected_max[:, None]) * partial_sum),
                dim=-1,
            )
        else:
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


@pytest.mark.parametrize(
    "backward_mode, vocab_size",
    [
        ("split_n", 2048),
        pytest.param(
            "split_n",
            2 * 9504 + 7,
            marks=pytest.mark.skipif(DEVICE_NAME != "cuda", reason="CUDA split-N workspace"),
        ),
        ("separate", 2048),
        ("fuse_mn", 2048),
    ],
)
def test_triton_all_backward_modes_bias_and_softcap(backward_mode: str, vocab_size: int):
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
        num_tokens, hidden_size, topk = 67, 256, 3
        temperature, softcap = 0.8, 25.0
        hidden_base = torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.7
        weight_base = torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.7
        bias_base = torch.randn(vocab_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 1.2
        labels = torch.randint(vocab_size, (num_tokens, topk), device=DEVICE_NAME)
        if vocab_size > 2 * 9504:
            # Exercise both sides of the final split boundary and the last column.
            labels[0] = torch.tensor([2 * 9504 - 1, 2 * 9504, vocab_size - 1], device=DEVICE_NAME)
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


@pytest.mark.parametrize("topk", [33, 34, 129])
def test_triton_wide_query_gradients(ieee_matmul, topk):
    """Check repeated actions, incomplete query groups and the last token/vocab tiles."""
    _require_backend("triton")
    if DEVICE_NAME != "cuda":
        pytest.skip("CUDA Triton multi-label backward test")

    torch.manual_seed(42)
    num_tokens, hidden_size, vocab_size = 129, 256, 9505
    hidden = torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16)
    weight = torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) / math.sqrt(hidden_size)
    bias = torch.randn(vocab_size, device=DEVICE_NAME)
    labels = torch.randint(vocab_size, (num_tokens, topk), device=DEVICE_NAME)
    labels[0] = vocab_size - 1
    labels[1, :4] = torch.tensor([0, 255, 256, 0], device=DEVICE_NAME)
    labels[1, -2:] = 0
    labels[-1, -1] = vocab_size - 1

    inputs = tuple(t.requires_grad_() for t in (hidden, weight, bias))
    actual = linear_cross_entropy(hidden, weight, labels, 1.3, bias=bias, softcap=30.0, impl_backend="triton")
    expected = _reference_linear_cross_entropy(hidden, weight, labels, 1.3, bias=bias, softcap=30.0)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-4)
    grads = tuple(torch.randn_like(t) / math.sqrt(num_tokens) for t in expected)
    actual_grads = torch.autograd.grad(actual, inputs, grads)
    expected_grads = torch.autograd.grad(expected, inputs, grads)
    torch.testing.assert_close(actual_grads, expected_grads, atol=1e-2, rtol=2e-2)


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


@pytest.mark.parametrize(
    ("topk", "dtype", "softcap", "entropy_only"),
    [(9, torch.float16, None, False), (33, torch.bfloat16, 10.0, True), (129, torch.bfloat16, 10.0, False)],
)
def test_tilelang_generic_multilabel_tiles(topk, dtype, softcap, entropy_only, ieee_matmul):
    """Queries may repeat, cross vocabulary chunks and leave a partial last row block."""
    _require_backend("tilelang")
    if DEVICE_NAME != "cuda":
        pytest.skip("Requires the generic CUDA kernel")
    import verl.workers.kernel.linear_cross_entropy.tilelang.lce_kernel as lce_kernel

    torch.manual_seed(57)
    rows, vocab, width = 67, 33025, 128
    h = torch.randn(rows, width, device=DEVICE_NAME, dtype=dtype).requires_grad_()
    w = (torch.randn(vocab, width, device=DEVICE_NAME, dtype=dtype) / math.sqrt(width)).requires_grad_()
    bias = torch.randn(vocab, device=DEVICE_NAME, requires_grad=True)
    ids = torch.randint(vocab, (rows, topk), device=DEVICE_NAME, dtype=torch.int32)
    ids[:3] = 127
    ids[-1, :6] = ids.new_tensor([0, 127, 128, 16383, 16384, vocab - 1])
    ids[:, -1] = ids[:, 0]
    with patch.object(lce_kernel, "_cuda_arch_tier", return_value="generic"):
        actual = linear_cross_entropy(h, w, ids, 0.8, bias=bias, softcap=softcap, impl_backend="tilelang")
        expected = _reference_linear_cross_entropy(h, w, ids, 0.8, bias, softcap)
        torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-4)
        outputs = slice(1, None) if entropy_only else slice(None)
        upstream = tuple(torch.randn_like(t) / math.sqrt(topk) for t in expected[outputs])
        actual_grads = torch.autograd.grad(actual[outputs], (h, w, bias), upstream)
        expected_grads = torch.autograd.grad(expected[outputs], (h, w, bias), upstream)
        torch.testing.assert_close(actual_grads, expected_grads, atol=3e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("rows", "topk", "dtype", "softcap", "entropy_only"),
    [
        (67, 9, torch.float16, None, False),
        (129, 33, torch.bfloat16, 10.0, True),
        (257, 129, torch.bfloat16, 10.0, False),
    ],
)
def test_tilelang_sm100_multilabel_tiles(rows, topk, dtype, softcap, entropy_only, ieee_matmul):
    """SM100 2-CTA fwd/bwd handle odd row blocks, repeated queries, and partial tail chunks."""
    _require_backend("tilelang")
    if DEVICE_NAME != "cuda" or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 tcgen05 kernel requires compute capability 10.x")

    torch.manual_seed(73)
    vocab, width = 33025, 128
    h = torch.randn(rows, width, device=DEVICE_NAME, dtype=dtype).requires_grad_()
    w = (torch.randn(vocab, width, device=DEVICE_NAME, dtype=dtype) / math.sqrt(width)).requires_grad_()
    bias = torch.randn(vocab, device=DEVICE_NAME, requires_grad=True)
    ids = torch.randint(vocab, (rows, topk), device=DEVICE_NAME, dtype=torch.int32)
    ids[:3] = 255
    ids[-1, :6] = ids.new_tensor([0, 255, 256, 16383, 16384, vocab - 1])
    ids[:, -1] = ids[:, 0]

    actual = linear_cross_entropy(h, w, ids, 0.8, bias=bias, softcap=softcap, impl_backend="tilelang")
    expected = _reference_linear_cross_entropy(h, w, ids, 0.8, bias, softcap)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-4)
    outputs = slice(1, None) if entropy_only else slice(None)
    upstream = tuple(torch.randn_like(t) / math.sqrt(topk) for t in expected[outputs])
    actual_grads = torch.autograd.grad(actual[outputs], (h, w, bias), upstream)
    expected_grads = torch.autograd.grad(expected[outputs], (h, w, bias), upstream)
    torch.testing.assert_close(actual_grads, expected_grads, atol=3e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("rows", "topk", "dtype", "softcap", "entropy_only"),
    [
        (67, 9, torch.float16, None, False),
        (129, 33, torch.bfloat16, 10.0, True),
        (257, 129, torch.bfloat16, 10.0, False),
    ],
)
def test_tilelang_sm90_multilabel_tiles(rows, topk, dtype, softcap, entropy_only, ieee_matmul):
    """SM90 3-WG ping-pong fwd/bwd handle odd row blocks, repeated queries, and partial tail chunks."""
    _require_backend("tilelang")
    if DEVICE_NAME != "cuda" or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("SM90 WGMMA kernel requires compute capability 9.x")

    torch.manual_seed(79)
    vocab, width = 33025, 128
    h = torch.randn(rows, width, device=DEVICE_NAME, dtype=dtype).requires_grad_()
    w = (torch.randn(vocab, width, device=DEVICE_NAME, dtype=dtype) / math.sqrt(width)).requires_grad_()
    bias = torch.randn(vocab, device=DEVICE_NAME, requires_grad=True)
    ids = torch.randint(vocab, (rows, topk), device=DEVICE_NAME, dtype=torch.int32)
    ids[:3] = 511
    ids[-1, :6] = ids.new_tensor([0, 127, 128, 16383, 16384, vocab - 1])
    ids[:, -1] = ids[:, 0]

    actual = linear_cross_entropy(h, w, ids, 0.8, bias=bias, softcap=softcap, impl_backend="tilelang")
    expected = _reference_linear_cross_entropy(h, w, ids, 0.8, bias, softcap)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-4)
    outputs = slice(1, None) if entropy_only else slice(None)
    upstream = tuple(torch.randn_like(t) / math.sqrt(topk) for t in expected[outputs])
    actual_grads = torch.autograd.grad(actual[outputs], (h, w, bias), upstream)
    expected_grads = torch.autograd.grad(expected[outputs], (h, w, bias), upstream)
    torch.testing.assert_close(actual_grads, expected_grads, atol=3e-2, rtol=2e-2)


@pytest.mark.parametrize("arch_tier", ["sm100", "sm90", "generic"])
@pytest.mark.parametrize("topk", [1, 12])
def test_tilelang_confident_labels_non_positive_logprobs(arch_tier: str, topk: int):
    """Target logits come from the same GEMM tile as max/sum, so log-probs are <= 0 by construction."""
    _require_backend("tilelang")
    if arch_tier in ("sm100", "sm90"):
        if DEVICE_NAME != "cuda":
            pytest.skip(f"{arch_tier} kernel requires CUDA")
        major, _ = torch.cuda.get_device_capability()
        if arch_tier == "sm100" and major != 10:
            pytest.skip("SM100 tcgen05 kernel requires compute capability 10.x")
        if arch_tier == "sm90" and major < 9:
            pytest.skip("SM90 TMA kernel requires compute capability 9.0+")

    import verl.workers.kernel.linear_cross_entropy.tilelang.lce_kernel as lce_kernel

    torch.manual_seed(0)
    num_tokens, vocab_size, hidden_size = 512, 4096, 1024
    temperature = 1.3

    hidden = torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16)
    weight = torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) / math.sqrt(hidden_size)
    # Make every even row strongly confident with large positive target logit (~40).
    confident = torch.arange(0, num_tokens, 2, device=DEVICE_NAME)
    weight[confident] = hidden[confident] * 0.04

    if topk == 1:
        labels = torch.randint(vocab_size, (num_tokens,), device=DEVICE_NAME)
        labels[confident] = confident
    else:
        labels = torch.randint(vocab_size, (num_tokens, topk), device=DEVICE_NAME)
        labels[confident, 0] = confident
        labels[0, :] = labels[0, 0]  # duplicate labels in one row

    with patch.object(lce_kernel, "_cuda_arch_tier", return_value=arch_tier):
        actual_logprobs, actual_entropy = linear_cross_entropy(
            hidden,
            weight,
            labels,
            temperature,
            impl_backend="tilelang",
        )

    assert (actual_logprobs <= 0).all(), f"Found positive logprobs: max={actual_logprobs.max().item():.3e}"
    if topk > 1:
        torch.testing.assert_close(actual_logprobs[0], actual_logprobs[0, 0].expand(topk), atol=0, rtol=0)

    expected_logprobs, expected_entropy = _reference_linear_cross_entropy(hidden, weight, labels, temperature)
    torch.testing.assert_close(actual_logprobs, expected_logprobs, atol=2e-3, rtol=2e-4)
    torch.testing.assert_close(actual_entropy, expected_entropy, atol=2e-3, rtol=2e-4)


def _run_tilelang_tp_confident_labels_test(rank: int, world_size: int, init_file: str):
    get_torch_device().set_device(rank)
    dist.init_process_group(
        backend=get_nccl_backend(),
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    tp_group = dist.group.WORLD
    device = torch.device(f"{get_device_name()}:{rank}")
    try:
        num_tokens, global_vocab_size, hidden_size = 512, 8192, 1024
        local_vocab_size = global_vocab_size // world_size
        temperature = 1.3

        torch.manual_seed(42)
        hidden = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)
        weight_full = torch.randn(global_vocab_size, hidden_size, device=device, dtype=torch.bfloat16) / math.sqrt(
            hidden_size
        )
        bias_full = torch.randn(global_vocab_size, device=device, dtype=torch.bfloat16) * 0.5
        labels_1d = torch.randint(global_vocab_size, (num_tokens,), device=device)

        conf0 = torch.arange(0, num_tokens // 2, 2, device=device)
        conf1 = torch.arange(num_tokens // 2, num_tokens, 2, device=device)
        labels_1d[conf0] = conf0
        weight_full[conf0] = hidden[conf0] * 0.04
        labels_1d[conf1] = local_vocab_size + conf1
        weight_full[local_vocab_size + conf1] = hidden[conf1] * 0.04

        weight_local = weight_full[rank * local_vocab_size : (rank + 1) * local_vocab_size].contiguous()
        bias_local = bias_full[rank * local_vocab_size : (rank + 1) * local_vocab_size].contiguous()

        for topk, use_bias, softcap in ((1, False, None), (12, True, 30.0)):
            if topk == 1:
                labels = labels_1d
            else:
                torch.manual_seed(100 + topk)
                labels = torch.randint(global_vocab_size, (num_tokens, topk), device=device)
                labels[:, 0] = labels_1d
                labels[0, :] = labels[0, 0]
                labels[1, :] = local_vocab_size + 7

            actual_lp, actual_ent = linear_cross_entropy(
                hidden,
                weight_local,
                labels,
                temperature,
                dist_process_group=tp_group,
                bias=bias_local if use_bias else None,
                softcap=softcap,
                impl_backend="tilelang",
            )
            assert (actual_lp <= 0).all(), f"rank={rank} topk={topk} max={actual_lp.max().item():.3e}"
            expected_lp, expected_ent = _reference_linear_cross_entropy(
                hidden,
                weight_full,
                labels,
                temperature,
                bias=bias_full if use_bias else None,
                softcap=softcap,
            )
            torch.testing.assert_close(actual_lp, expected_lp, atol=2e-3, rtol=2e-4)
            torch.testing.assert_close(actual_ent, expected_ent, atol=2e-3, rtol=2e-4)
    finally:
        dist.destroy_process_group()


def test_tilelang_tp_confident_labels_non_positive_logprobs():
    """TP TileLang forward extracts target logits from the GEMM tile and avoids LSE cancellation."""
    _require_backend("tilelang")
    world_size = 2
    if get_torch_device().device_count() < world_size:
        pytest.skip(f"TP test requires at least {world_size} accelerator devices")

    with tempfile.TemporaryDirectory() as temp_dir:
        init_file = f"{temp_dir}/distributed_init"
        mp.spawn(
            _run_tilelang_tp_confident_labels_test,
            args=(world_size, init_file),
            nprocs=world_size,
            join=True,
        )


def test_tilelang_tp_finalize_avoids_large_max_cancellation():
    """TP finalize must subtract global_max before log(sum) so tiny negative log-probs are preserved."""
    _require_backend("tilelang")

    from verl.workers.kernel.linear_cross_entropy.tilelang import _get_backend_kernels

    num_tokens, topk = 64, 2
    global_max = torch.full((num_tokens,), 40.0, device=DEVICE_NAME, dtype=torch.float32)
    eps = 1e-6
    reduced_sum = torch.full((num_tokens, 1), 1.0 + eps, device=DEVICE_NAME, dtype=torch.float32)
    reduced_wsum = global_max[:, None] * reduced_sum
    target_logits = global_max[:, None].expand(num_tokens, topk).contiguous()
    reduced = torch.cat([reduced_sum, reduced_wsum, target_logits], dim=-1).contiguous()

    logprobs = torch.empty((num_tokens, topk), device=DEVICE_NAME, dtype=torch.float32)
    entropy = torch.empty((num_tokens,), device=DEVICE_NAME, dtype=torch.float32)
    sum_exp = torch.empty_like(entropy)
    mean_logits = torch.empty_like(entropy)

    kernels = _get_backend_kernels(DEVICE_NAME)
    kernels.linear_cross_entropy_fwd_finalize(topk)(global_max, reduced, logprobs, entropy, sum_exp, mean_logits)

    expected = -torch.log(reduced_sum).expand(num_tokens, topk)
    assert (logprobs < 0).all()
    torch.testing.assert_close(logprobs, expected, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(sum_exp, reduced_sum.squeeze(-1), atol=0, rtol=0)


@pytest.mark.parametrize("impl_backend", ["tilelang", "triton"])
def test_linear_cross_entropy_large_logit_offset_avoids_cancellation(impl_backend: str):
    """Separating max and sum_exp preserves small log-probs and target gradients under large offsets."""
    _require_backend(impl_backend)

    torch.manual_seed(0)
    num_tokens, vocab_size, hidden_size = 512, 8192, 1024
    hidden = torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16)
    weight = torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) / math.sqrt(hidden_size)
    labels = torch.arange(num_tokens, device=DEVICE_NAME)
    weight[labels] = hidden * 0.020
    bias = torch.full((vocab_size,), 500.0, device=DEVICE_NAME, dtype=torch.bfloat16)

    bias_actual = bias.clone().detach().requires_grad_()
    actual_lp, _ = linear_cross_entropy(hidden, weight, labels, 1.0, bias=bias_actual, impl_backend=impl_backend)
    actual_lp.sum().backward()

    # Compute exact FP64 reference on CPU because some accelerators (e.g., Ascend NPU)
    # silently downcast torch.float64 ops to float32, which would introduce cancellation in
    # the reference itself.
    labels_cpu = labels.cpu()
    logits_f64 = hidden.cpu().double() @ weight.cpu().double().T + bias.cpu().double()
    expected_lp = logits_f64[torch.arange(num_tokens), labels_cpu] - torch.logsumexp(logits_f64, dim=-1)
    probs_f64 = torch.softmax(logits_f64, dim=-1)
    expected_dbias = -probs_f64.sum(dim=0)
    expected_dbias[labels_cpu] += 1.0

    assert (actual_lp < 0).all(), f"{impl_backend}: found non-negative logprobs max={actual_lp.max().item():.3e}"
    torch.testing.assert_close(actual_lp.cpu().double(), expected_lp, atol=5e-6, rtol=1e-2)
    torch.testing.assert_close(
        bias_actual.grad[:num_tokens].cpu().double(),
        expected_dbias[:num_tokens],
        atol=5e-6,
        rtol=0.15,
    )


@pytest.mark.parametrize("topk", [1, 12])
def test_triton_confident_labels_non_positive_logprobs(topk: int):
    """Triton forward extracts target logits from the GEMM tile, keeping log-probs <= 0."""
    _require_backend("triton")

    torch.manual_seed(0)
    num_tokens, vocab_size, hidden_size = 512, 4096, 1024
    temperature = 1.3

    hidden = torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16)
    weight = torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) / math.sqrt(hidden_size)
    confident = torch.arange(0, num_tokens, 2, device=DEVICE_NAME)
    weight[confident] = hidden[confident] * 0.04

    if topk == 1:
        labels = torch.randint(vocab_size, (num_tokens,), device=DEVICE_NAME)
        labels[confident] = confident
    else:
        labels = torch.randint(vocab_size, (num_tokens, topk), device=DEVICE_NAME)
        labels[confident, 0] = confident
        labels[0, :] = labels[0, 0]

    actual_logprobs, actual_entropy = linear_cross_entropy(
        hidden,
        weight,
        labels,
        temperature,
        impl_backend="triton",
    )

    assert (actual_logprobs <= 0).all(), f"Found positive logprobs: max={actual_logprobs.max().item():.3e}"
    if topk > 1:
        torch.testing.assert_close(actual_logprobs[0], actual_logprobs[0, 0].expand(topk), atol=0, rtol=0)

    expected_logprobs, expected_entropy = _reference_linear_cross_entropy(hidden, weight, labels, temperature)
    torch.testing.assert_close(actual_logprobs, expected_logprobs, atol=2e-3, rtol=2e-4)
    torch.testing.assert_close(actual_entropy, expected_entropy, atol=2e-3, rtol=2e-4)


def _run_triton_tp_confident_labels_test(rank: int, world_size: int, init_file: str):
    get_torch_device().set_device(rank)
    dist.init_process_group(
        backend=get_nccl_backend(),
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    tp_group = dist.group.WORLD
    device = torch.device(f"{get_device_name()}:{rank}")
    try:
        num_tokens, global_vocab_size, hidden_size = 512, 8192, 1024
        local_vocab_size = global_vocab_size // world_size
        temperature = 1.3

        torch.manual_seed(42)
        hidden = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)
        weight_full = torch.randn(global_vocab_size, hidden_size, device=device, dtype=torch.bfloat16) / math.sqrt(
            hidden_size
        )
        bias_full = torch.randn(global_vocab_size, device=device, dtype=torch.bfloat16) * 0.5
        labels_1d = torch.randint(global_vocab_size, (num_tokens,), device=device)

        conf0 = torch.arange(0, num_tokens // 2, 2, device=device)
        conf1 = torch.arange(num_tokens // 2, num_tokens, 2, device=device)
        labels_1d[conf0] = conf0
        weight_full[conf0] = hidden[conf0] * 0.04
        labels_1d[conf1] = local_vocab_size + conf1
        weight_full[local_vocab_size + conf1] = hidden[conf1] * 0.04

        weight_local = weight_full[rank * local_vocab_size : (rank + 1) * local_vocab_size].contiguous()
        bias_local = bias_full[rank * local_vocab_size : (rank + 1) * local_vocab_size].contiguous()

        for topk, use_bias, softcap in ((1, False, None), (12, True, 30.0)):
            if topk == 1:
                labels = labels_1d
            else:
                torch.manual_seed(100 + topk)
                labels = torch.randint(global_vocab_size, (num_tokens, topk), device=device)
                labels[:, 0] = labels_1d
                labels[0, :] = labels[0, 0]
                labels[1, :] = local_vocab_size + 7

            actual_lp, actual_ent = linear_cross_entropy(
                hidden,
                weight_local,
                labels,
                temperature,
                dist_process_group=tp_group,
                bias=bias_local if use_bias else None,
                softcap=softcap,
                impl_backend="triton",
            )
            assert (actual_lp <= 0).all(), f"rank={rank} topk={topk} max={actual_lp.max().item():.3e}"
            expected_lp, expected_ent = _reference_linear_cross_entropy(
                hidden,
                weight_full,
                labels,
                temperature,
                bias=bias_full if use_bias else None,
                softcap=softcap,
            )
            torch.testing.assert_close(actual_lp, expected_lp, atol=2e-3, rtol=2e-4)
            torch.testing.assert_close(actual_ent, expected_ent, atol=2e-3, rtol=2e-4)
    finally:
        dist.destroy_process_group()


def test_triton_tp_confident_labels_non_positive_logprobs():
    """TP Triton forward extracts target logits from the GEMM tile and avoids LSE cancellation."""
    _require_backend("triton")
    world_size = 2
    if get_torch_device().device_count() < world_size:
        pytest.skip(f"TP test requires at least {world_size} accelerator devices")

    with tempfile.TemporaryDirectory() as temp_dir:
        init_file = f"{temp_dir}/distributed_init"
        mp.spawn(
            _run_triton_tp_confident_labels_test,
            args=(world_size, init_file),
            nprocs=world_size,
            join=True,
        )


def test_triton_does_not_grow_cuda_stack_limit():
    """Triton LCE kernels must stay within the default 1024 B CUDA per-thread stack limit."""
    _require_backend("triton")
    if DEVICE_NAME != "cuda" or torch.version.hip:
        pytest.skip("CUDA driver stack limit check requires NVIDIA CUDA")

    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        pytest.skip("libcuda.so.1 is not available")

    cu_limit_stack_size = 0
    default_stack_limit = 1024

    def _get_stack_limit() -> int:
        val = ctypes.c_size_t()
        rc = libcuda.cuCtxGetLimit(ctypes.byref(val), cu_limit_stack_size)
        assert rc == 0, f"cuCtxGetLimit failed with error code {rc}"
        return val.value

    # Ensure the primary CUDA context is active before querying or setting limits.
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    prev_limit = _get_stack_limit()
    if prev_limit != default_stack_limit:
        rc = libcuda.cuCtxSetLimit(cu_limit_stack_size, ctypes.c_size_t(default_stack_limit))
        assert rc == 0, f"cuCtxSetLimit failed with error code {rc}"

    try:
        torch.manual_seed(0)
        num_tokens, vocab_size, hidden_size = 512, 4096, 512
        cases = [
            (torch.bfloat16, 1, False, None),
            (torch.bfloat16, 1, True, 30.0),
            (torch.bfloat16, 32, True, 30.0),
            (torch.float32, 1, True, 30.0),
        ]
        for dtype, topk, use_bias, softcap in cases:
            hidden = torch.randn(num_tokens, hidden_size, device="cuda", dtype=dtype, requires_grad=True)
            weight = (
                torch.randn(vocab_size, hidden_size, device="cuda", dtype=dtype) / math.sqrt(hidden_size)
            ).requires_grad_()
            bias = torch.randn(vocab_size, device="cuda", dtype=dtype, requires_grad=True) if use_bias else None
            labels = (
                torch.randint(vocab_size, (num_tokens,), device="cuda")
                if topk == 1
                else torch.randint(vocab_size, (num_tokens, topk), device="cuda")
            )

            logprobs, entropy = linear_cross_entropy(
                hidden,
                weight,
                labels,
                temperature=1.0,
                bias=bias,
                softcap=softcap,
                impl_backend="triton",
            )
            (logprobs.sum() + entropy.sum()).backward()
            torch.cuda.synchronize()

            after_limit = _get_stack_limit()
            assert after_limit <= default_stack_limit, (
                f"CUDA stack limit grew to {after_limit} B (> {default_stack_limit} B) "
                f"for dtype={dtype}, topk={topk}, use_bias={use_bias}, softcap={softcap}"
            )
    finally:
        if prev_limit > default_stack_limit:
            torch.cuda.synchronize()
            libcuda.cuCtxSetLimit(cu_limit_stack_size, ctypes.c_size_t(prev_limit))


@pytest.mark.parametrize("impl_backend", ["triton", "tilelang"])
@pytest.mark.parametrize("topk", [1, 5])
def test_linear_cross_entropy_ignore_index_skips_observation_tokens(impl_backend: str, topk: int):
    """Verify ignore_index skips non-active (prompt/observation/padding) tokens in forward and backward."""
    _require_backend(impl_backend)
    torch.manual_seed(123 + topk)
    num_tokens, hidden_size, vocab_size = 517, 128, 2053
    hidden = (torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.2).requires_grad_()
    weight = (torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.2).requires_grad_()
    bias = (torch.randn(vocab_size, device=DEVICE_NAME, dtype=torch.float32) * 0.1).requires_grad_()

    label_shape = (num_tokens,) if topk == 1 else (num_tokens, topk)
    raw_labels = torch.randint(0, vocab_size, label_shape, device=DEVICE_NAME, dtype=torch.int64)
    # Simulate multi-turn agentic trajectory: ~10% active response tokens interspersed with observation spans.
    active_mask = torch.zeros(num_tokens, dtype=torch.bool, device=DEVICE_NAME)
    active_mask[64:83] = True
    active_mask[210:235] = True
    active_mask[440:455] = True
    labels = raw_labels.clone()
    if topk == 1:
        labels[~active_mask] = -100
    else:
        labels[~active_mask, 0] = -100

    lp, ent = linear_cross_entropy(
        hidden,
        weight,
        labels,
        0.8,
        bias=bias,
        softcap=25.0,
        ignore_index=-100,
        impl_backend=impl_backend,
    )

    h_ref = hidden.detach().float().requires_grad_()
    w_ref = weight.detach().float().requires_grad_()
    b_ref = bias.detach().float().requires_grad_()
    ref_lp, ref_ent = _reference_linear_cross_entropy(h_ref, w_ref, raw_labels, 0.8, bias=b_ref, softcap=25.0)
    ref_lp = ref_lp * (active_mask if topk == 1 else active_mask.unsqueeze(-1))
    ref_ent = ref_ent * active_mask

    torch.testing.assert_close(lp, ref_lp, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ent, ref_ent, atol=2e-2, rtol=2e-2)
    assert torch.all(lp[~active_mask] == 0)
    assert torch.all(ent[~active_mask] == 0)

    # Pass non-zero upstream gradients even on ignored positions to ensure kernel ignores them.
    dlp = torch.randn_like(lp) * 0.1
    dent = torch.randn_like(ent) * 0.1
    dh, dw, db = torch.autograd.grad((lp, ent), (hidden, weight, bias), (dlp, dent))
    ref_dh, ref_dw, ref_db = torch.autograd.grad((ref_lp, ref_ent), (h_ref, w_ref, b_ref), (dlp, dent))

    assert torch.all(dh[~active_mask] == 0)
    torch.testing.assert_close(dh.float(), ref_dh, atol=2e-2, rtol=3e-2)
    torch.testing.assert_close(dw.float(), ref_dw, atol=2e-2, rtol=3e-2)
    torch.testing.assert_close(db.float(), ref_db, atol=2e-2, rtol=3e-2)

    # All-ignored edge case (e.g., prompt-only Context-Parallel / Sequence-Parallel shard)
    all_ignored = torch.full_like(labels, -100)
    lp_zero, ent_zero = linear_cross_entropy(
        hidden, weight, all_ignored, 0.8, bias=bias, softcap=25.0, impl_backend=impl_backend
    )
    assert torch.all(lp_zero == 0) and torch.all(ent_zero == 0)
    dh_z, dw_z, db_z = torch.autograd.grad(
        (lp_zero, ent_zero), (hidden, weight, bias), (torch.ones_like(lp_zero), torch.ones_like(ent_zero))
    )
    assert torch.all(dh_z == 0) and torch.all(dw_z == 0) and torch.all(db_z == 0)


@pytest.mark.parametrize(
    "num_tokens,hidden_size,topk",
    [(300, 64, 1), (300, 96, 3), (257, 200, 1), (512, 1000, 12), (40000, 2880, 1)],
)
def test_gluon_unaligned_hidden_size_matches_pytorch(rocm_gluon_calls, num_tokens: int, hidden_size: int, topk: int):
    """Gluon zero-pads an unaligned H to its 128-wide K slices; results and grads must match PyTorch.

    M=40000 > 32768 also covers the large-M backward plan (7168-wide vocab chunks).
    """
    _require_rocm_gluon()
    torch.manual_seed(0)
    vocab_size, temperature = 4000, 0.9
    hidden = (torch.randn(num_tokens, hidden_size, device=DEVICE_NAME) / hidden_size**0.25).to(torch.bfloat16)
    weight = (torch.randn(vocab_size, hidden_size, device=DEVICE_NAME) / hidden_size**0.25).to(torch.bfloat16)
    bias = (torch.randn(vocab_size, device=DEVICE_NAME) * 0.5).to(torch.bfloat16)
    labels = torch.randint(vocab_size, (num_tokens, topk) if topk > 1 else (num_tokens,), device=DEVICE_NAME)
    g_lp = torch.randn(labels.shape, device=DEVICE_NAME) * 0.1
    g_ent = torch.randn(num_tokens, device=DEVICE_NAME) * 0.1

    def run(fn):
        x, w, b = (t.detach().clone().requires_grad_(True) for t in (hidden, weight, bias))
        lp, ent = fn(x, w, b)
        dx, dw, db = torch.autograd.grad((lp.float(), ent.float()), (x, w, b), (g_lp, g_ent))
        return lp.float(), ent.float(), dx.float(), dw.float(), db.float()

    out = run(
        lambda x, w, b: linear_cross_entropy(x, w, labels, temperature, bias=b, softcap=30.0, impl_backend="triton")
    )
    ref = run(lambda x, w, b: _reference_linear_cross_entropy(x, w, labels, temperature, bias=b, softcap=30.0))
    assert rocm_gluon_calls, "impl_backend='triton' did not dispatch to the Gluon implementation on gfx950"
    assert out[2].shape == hidden.shape and out[3].shape == weight.shape
    for name, a, r, tol in zip(("lp", "ent", "dX", "dW", "db"), out, ref, (1e-5, 1e-5, 5e-3, 5e-3, 5e-3), strict=True):
        rel = ((a - r).norm() / r.norm().clamp_min(1e-30)).item()
        assert torch.isfinite(a).all() and rel <= tol, f"{name}: RelL2 {rel:.3e} > {tol:.0e}"


def test_rocm_gluon_dispatch_selection(monkeypatch):
    """impl_backend="triton" uses Gluon on gfx950 for bf16 + reduction="none" only; everything else -> Triton."""
    _require_rocm_gluon()
    from verl.workers.kernel.linear_cross_entropy.triton import lce_rocm_kernel_gfx950

    bf16 = torch.empty(4, 128, device=DEVICE_NAME, dtype=torch.bfloat16)
    assert lce_rocm_kernel_gfx950.use_rocm_gluon(bf16, bf16, "none")
    assert lce_rocm_kernel_gfx950.use_rocm_gluon(bf16, bf16, None)
    assert not lce_rocm_kernel_gfx950.use_rocm_gluon(bf16, bf16, "mean")
    assert not lce_rocm_kernel_gfx950.use_rocm_gluon(bf16, bf16, "sum")
    assert not lce_rocm_kernel_gfx950.use_rocm_gluon(bf16.float(), bf16.float(), "none")
    assert not lce_rocm_kernel_gfx950.use_rocm_gluon(bf16.half(), bf16.half(), "none")
    with monkeypatch.context() as m:
        m.setenv(lce_rocm_kernel_gfx950.GLUON_ENV, "0")
        assert not lce_rocm_kernel_gfx950.use_rocm_gluon(bf16, bf16, "none")
    with monkeypatch.context() as m:
        m.setattr(lce_rocm_kernel_gfx950, "_arch", lambda device: "gfx942:sramecc+:xnack-")
        assert not lce_rocm_kernel_gfx950.use_rocm_gluon(bf16, bf16, "none")


@pytest.mark.parametrize(
    ("dtype", "reduction", "env"),
    [
        (torch.float32, "none", None),
        (torch.bfloat16, "mean", None),
        (torch.bfloat16, "sum", None),
        (torch.bfloat16, "none", "0"),
    ],
)
def test_rocm_gluon_unsupported_inputs_fall_back_to_triton(rocm_gluon_calls, monkeypatch, dtype, reduction, env):
    """On gfx950, inputs the Gluon implementation does not support (or the opt-out) run the Triton kernels."""
    _require_rocm_gluon()
    if env is not None:
        monkeypatch.setenv("VERL_LCE_TRITON_ROCM_GLUON", env)
    torch.manual_seed(0)
    hidden = (torch.randn(64, 256, device=DEVICE_NAME) / 4).to(dtype)
    weight = (torch.randn(512, 256, device=DEVICE_NAME) / 4).to(dtype)
    labels = torch.randint(512, (64,), device=DEVICE_NAME)
    logprobs, entropy = linear_cross_entropy(hidden, weight, labels, 1.0, reduction, impl_backend="triton")
    assert not rocm_gluon_calls
    expected_lp, expected_ent = _reference_linear_cross_entropy(hidden, weight, labels, 1.0)
    if reduction == "sum":
        expected_lp = expected_lp.sum()
    elif reduction == "mean":
        expected_lp = expected_lp.mean()
    torch.testing.assert_close(logprobs.float(), expected_lp.float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(entropy.float(), expected_ent.float(), atol=2e-3, rtol=2e-3)


def test_rocm_gluon_direct_call_guards(monkeypatch):
    """The Gluon implementation itself rejects non-bf16 inputs and non-gfx950 devices before any launch."""
    _require_rocm_gluon()
    from verl.workers.kernel.linear_cross_entropy.triton import lce_rocm_kernel_gfx950

    hidden = torch.randn(64, 256, device=DEVICE_NAME, dtype=torch.bfloat16)
    weight = torch.randn(512, 256, device=DEVICE_NAME, dtype=torch.bfloat16)
    labels = torch.randint(512, (64,), device=DEVICE_NAME)
    with pytest.raises(ValueError, match="requires bfloat16"):
        lce_rocm_kernel_gfx950.linear_cross_entropy(hidden.float(), weight.float(), labels, 1.0, None, None, None)
    monkeypatch.setattr(lce_rocm_kernel_gfx950, "_arch", lambda device: "gfx942:sramecc+:xnack-")
    with pytest.raises(RuntimeError, match="requires an AMD gfx950 GPU"):
        lce_rocm_kernel_gfx950.linear_cross_entropy(hidden, weight, labels, 1.0, None, None, None)


@pytest.mark.parametrize("chunk", [7000, 0])
def test_gluon_rejects_misaligned_large_m_bwd_chunk(rocm_gluon_calls, monkeypatch, chunk: int):
    """VERL_LCE_GLUON_BWD_CHUNK must be a positive multiple of the backward vocab tile (large-M plan)."""
    _require_rocm_gluon()
    from verl.workers.kernel.linear_cross_entropy.triton import lce_rocm_kernel_gfx950 as lce_kernel

    monkeypatch.setattr(lce_kernel, "_LARGE_M_VOCAB_CHUNK", chunk)
    num_tokens = 32769  # > 32768 selects the large-M backward plan
    hidden = torch.randn(num_tokens, 128, device=DEVICE_NAME, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(1024, 128, device=DEVICE_NAME, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(1024, (num_tokens,), device=DEVICE_NAME)
    logprobs, entropy = linear_cross_entropy(hidden, weight, labels, 1.0, impl_backend="triton")
    assert rocm_gluon_calls
    with pytest.raises(ValueError, match="VERL_LCE_GLUON_BWD_CHUNK must be a positive multiple"):
        (logprobs.sum() + entropy.sum()).backward()


@pytest.mark.parametrize("topk", [1, 12])
def test_gluon_confident_labels_non_positive_logprobs(rocm_gluon_calls, topk: int):
    """Gluon captures target logits from the same fp32 GEMM tile as max/sum, keeping log-probs <= 0."""
    _require_rocm_gluon()

    torch.manual_seed(0)
    num_tokens, vocab_size, hidden_size = 512, 4096, 1024
    temperature = 1.3

    hidden = torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16)
    weight = torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) / math.sqrt(hidden_size)
    confident = torch.arange(0, num_tokens, 2, device=DEVICE_NAME)
    weight[confident] = hidden[confident] * 0.04

    if topk == 1:
        labels = torch.randint(vocab_size, (num_tokens,), device=DEVICE_NAME)
        labels[confident] = confident
    else:
        labels = torch.randint(vocab_size, (num_tokens, topk), device=DEVICE_NAME)
        labels[confident, 0] = confident
        labels[0, :] = labels[0, 0]

    actual_logprobs, actual_entropy = linear_cross_entropy(
        hidden,
        weight,
        labels,
        temperature,
        impl_backend="triton",
    )

    assert rocm_gluon_calls, "impl_backend='triton' did not dispatch to the Gluon implementation on gfx950"
    assert (actual_logprobs <= 0).all(), f"Found positive logprobs: max={actual_logprobs.max().item():.3e}"
    if topk > 1:
        torch.testing.assert_close(actual_logprobs[0], actual_logprobs[0, 0].expand(topk), atol=0, rtol=0)

    expected_logprobs, expected_entropy = _reference_linear_cross_entropy(hidden, weight, labels, temperature)
    torch.testing.assert_close(actual_logprobs, expected_logprobs, atol=2e-3, rtol=2e-4)
    torch.testing.assert_close(actual_entropy, expected_entropy, atol=2e-3, rtol=2e-4)


def _run_gluon_tp_confident_labels_test(rank: int, world_size: int, init_file: str):
    get_torch_device().set_device(rank)
    dist.init_process_group(
        backend=get_nccl_backend(),
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    tp_group = dist.group.WORLD
    device = torch.device(f"{get_device_name()}:{rank}")
    try:
        num_tokens, global_vocab_size, hidden_size = 512, 8192, 1024
        local_vocab_size = global_vocab_size // world_size
        temperature = 1.3

        torch.manual_seed(42)
        hidden = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)
        weight_full = torch.randn(global_vocab_size, hidden_size, device=device, dtype=torch.bfloat16) / math.sqrt(
            hidden_size
        )
        bias_full = torch.randn(global_vocab_size, device=device, dtype=torch.bfloat16) * 0.5
        labels_1d = torch.randint(global_vocab_size, (num_tokens,), device=device)

        conf0 = torch.arange(0, num_tokens // 2, 2, device=device)
        conf1 = torch.arange(num_tokens // 2, num_tokens, 2, device=device)
        labels_1d[conf0] = conf0
        weight_full[conf0] = hidden[conf0] * 0.04
        labels_1d[conf1] = local_vocab_size + conf1
        weight_full[local_vocab_size + conf1] = hidden[conf1] * 0.04

        weight_local = weight_full[rank * local_vocab_size : (rank + 1) * local_vocab_size].contiguous()
        bias_local = bias_full[rank * local_vocab_size : (rank + 1) * local_vocab_size].contiguous()

        for topk, use_bias, softcap in ((1, False, None), (12, True, 30.0)):
            if topk == 1:
                labels = labels_1d
            else:
                torch.manual_seed(100 + topk)
                labels = torch.randint(global_vocab_size, (num_tokens, topk), device=device)
                labels[:, 0] = labels_1d
                labels[0, :] = labels[0, 0]
                labels[1, :] = local_vocab_size + 7

            actual_lp, actual_ent = linear_cross_entropy(
                hidden,
                weight_local,
                labels,
                temperature,
                dist_process_group=tp_group,
                bias=bias_local if use_bias else None,
                softcap=softcap,
                impl_backend="triton",
            )
            assert (actual_lp <= 0).all(), f"rank={rank} topk={topk} max={actual_lp.max().item():.3e}"
            expected_lp, expected_ent = _reference_linear_cross_entropy(
                hidden,
                weight_full,
                labels,
                temperature,
                bias=bias_full if use_bias else None,
                softcap=softcap,
            )
            torch.testing.assert_close(actual_lp, expected_lp, atol=2e-3, rtol=2e-4)
            torch.testing.assert_close(actual_ent, expected_ent, atol=2e-3, rtol=2e-4)
    finally:
        dist.destroy_process_group()


def test_gluon_tp_confident_labels_non_positive_logprobs():
    """TP Gluon forward captures target logits from the GEMM tile (global labels) and avoids LSE cancellation."""
    _require_rocm_gluon()
    world_size = 2
    if get_torch_device().device_count() < world_size:
        pytest.skip(f"TP test requires at least {world_size} accelerator devices")

    with tempfile.TemporaryDirectory() as temp_dir:
        init_file = f"{temp_dir}/distributed_init"
        mp.spawn(
            _run_gluon_tp_confident_labels_test,
            args=(world_size, init_file),
            nprocs=world_size,
            join=True,
        )


def test_gluon_tp_finalize_avoids_large_max_cancellation():
    """Gluon TP finalize keeps (global_max, sum_exp) separate so tiny negative log-probs are preserved."""
    _require_rocm_gluon()

    from verl.workers.kernel.linear_cross_entropy.triton.lce_rocm_kernel_gfx950 import _get_backend_kernels

    num_tokens, topk = 64, 2
    global_max = torch.full((num_tokens,), 40.0, device=DEVICE_NAME, dtype=torch.float32)
    eps = 1e-6
    reduced_sum = torch.full((num_tokens, 1), 1.0 + eps, device=DEVICE_NAME, dtype=torch.float32)
    # Gluon's weighted sum is relative to the max: sum p * (z - max) (all mass at z = max here).
    reduced_wsum = torch.zeros_like(reduced_sum)
    target_logits = global_max[:, None].expand(num_tokens, topk).contiguous()
    reduced = torch.cat([reduced_sum, reduced_wsum, target_logits], dim=-1).contiguous()

    logprobs = torch.empty((num_tokens, topk), device=DEVICE_NAME, dtype=torch.float32)
    entropy = torch.empty((num_tokens,), device=DEVICE_NAME, dtype=torch.float32)
    sum_exp = torch.empty_like(entropy)
    mean_shift = torch.empty_like(entropy)

    kernels = _get_backend_kernels(DEVICE_NAME)
    kernels.linear_cross_entropy_fwd_finalize(topk)(global_max, reduced, logprobs, entropy, sum_exp, mean_shift)

    expected = -torch.log(reduced_sum).expand(num_tokens, topk)
    assert (logprobs < 0).all()
    torch.testing.assert_close(logprobs, expected, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(sum_exp, reduced_sum.squeeze(-1), atol=0, rtol=0)
    torch.testing.assert_close(entropy, torch.log(reduced_sum).squeeze(-1), atol=1e-7, rtol=1e-5)
