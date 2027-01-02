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

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from verl.utils.distributed.device import get_device_name, get_nccl_backend, get_torch_device
from verl.utils.tensor.torch_functional import (
    calculate_sum_pi_squared_from_logits,
    distributed_masked_mean,
    distributed_mean_max_min_std,
    expand_as_nested,
    masked_mean,
)


def _worker_mean(rank: int, world_size: int, rendezvous_file: str):
    # 1) set GPU and init NCCL
    get_torch_device().set_device(rank)
    dist.init_process_group(
        backend=get_nccl_backend(),
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    # each rank holds tensor [rank+1]
    local = torch.tensor([float(rank + 1)], device=f"{get_device_name()}:{rank}")
    mean, gmax, gmin, gstd = distributed_mean_max_min_std(local, True, True, True)

    values = [float(i + 1) for i in range(world_size)]
    exp_mean = sum(values) / len(values)
    exp_max = max(values)
    exp_min = min(values)
    var = sum((x - exp_mean) ** 2 for x in values) / (len(values) - 1)
    exp_std = var**0.5

    # all ranks should see the same result
    assert torch.allclose(mean.cpu(), torch.tensor(exp_mean)), f"mean@{rank}"
    assert torch.allclose(gmax.cpu(), torch.tensor(exp_max)), f"max@{rank}"
    assert torch.allclose(gmin.cpu(), torch.tensor(exp_min)), f"min@{rank}"
    assert torch.allclose(gstd.cpu(), torch.tensor(exp_std)), f"std@{rank}"

    dist.destroy_process_group()


@pytest.mark.parametrize(
    "value,mask,gt",
    [
        ([1.0, 2.0, 3.0, 4.0], [1, 0, 0, 1], 2.5),
        ([1.0, 2.0, float("nan"), 4.0], [1, 0, 0, 1], 2.5),
        ([1.0, 2.0, float("nan"), 4.0], [1, 0, 1, 0], float("nan")),
    ],
)
def test_masked_mean(value, mask, gt):
    res = masked_mean(torch.tensor(value), torch.tensor(mask))
    gt = torch.tensor(gt)
    assert torch.allclose(res, gt) or (torch.isnan(res) and torch.isnan(gt))


@pytest.mark.parametrize("world_size", [2, 4])
def test_distributed_mean_max_min_std(world_size, tmp_path):
    rendezvous_file = str(tmp_path / "rdzv_mean")
    os.makedirs(os.path.dirname(rendezvous_file), exist_ok=True)

    mp.spawn(
        fn=_worker_mean,
        args=(world_size, rendezvous_file),
        nprocs=world_size,
        join=True,
    )


def _worker_mask(rank: int, world_size: int, rendezvous_file: str):
    get_torch_device().set_device(rank)
    dist.init_process_group(
        backend=get_nccl_backend(),
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )

    # build per‐rank tensor and mask
    local_tensor = torch.tensor([rank * 2 + 1.0, rank * 2 + 2.0], device=f"{get_device_name()}:{rank}")
    if rank == 0:
        mask = torch.tensor([1, 0], device=f"{get_device_name()}:{rank}", dtype=torch.float32)
    else:
        mask = torch.tensor([0, 1], device=f"{get_device_name()}:{rank}", dtype=torch.float32)

    gmean = distributed_masked_mean(local_tensor, mask)

    valid_values = [1.0] + [2 * i + 2.0 for i in range(1, world_size)]
    expected_mean = sum(valid_values) / len(valid_values)
    assert torch.allclose(gmean.cpu(), torch.tensor(expected_mean)), f"masked_mean@{rank}"

    dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_distributed_masked_mean(world_size, tmp_path):
    rendezvous_file = str(tmp_path / "rdzv_mask")
    os.makedirs(os.path.dirname(rendezvous_file), exist_ok=True)

    mp.spawn(
        fn=_worker_mask,
        args=(world_size, rendezvous_file),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.parametrize("shape", [(8, 17), (3, 5, 32), (1, 1024)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_calculate_sum_pi_squared_from_logits(shape, dtype):
    """Σπ² must match high-precision softmax-then-square across half and full dtypes."""
    torch.manual_seed(0)
    logits = torch.randn(*shape, dtype=dtype) * 5.0  # broaden range to expose numerical issues

    actual = calculate_sum_pi_squared_from_logits(logits)
    expected_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    expected = torch.softmax(logits.to(expected_dtype), dim=-1).pow(2).sum(dim=-1)

    assert actual.shape == expected.shape
    assert actual.dtype == expected_dtype
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    # Σπ² is always in (0, 1] for any non-empty distribution.
    assert torch.all(actual > 0)
    assert torch.all(actual <= 1.0 + 1e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_calculate_sum_pi_squared_from_logits_extreme_values(dtype):
    """Stable under large-magnitude logits without overflow or cancellation."""
    if dtype == torch.float16:
        logits = torch.tensor([[40000.0, 39999.0, 39998.0], [-40000.0, -39999.0, -39998.0]], dtype=dtype)
    else:
        logits = torch.tensor([[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -998.0]], dtype=dtype)
    actual = calculate_sum_pi_squared_from_logits(logits)
    ref_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    expected = torch.softmax(logits.to(ref_dtype), dim=-1).pow(2).sum(dim=-1)
    assert torch.isfinite(actual).all()
    tol = 1e-10 if dtype == torch.float64 else 1e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


def test_calculate_sum_pi_squared_bfloat16_nonnegative_otb_weights():
    """In bfloat16 with peaked LLM logits, OTB path-variance weight 1 - 2π_t + Σπ² stays non-negative."""
    torch.manual_seed(0)
    logits = torch.randn(64, 1024, dtype=torch.bfloat16) * 2.0
    top = 25.0 + torch.rand(64, dtype=torch.bfloat16) * 5.0
    logits[:, 0] = top
    logits[:, 1] = top - 2.0 - torch.rand(64, dtype=torch.bfloat16) * 2.0

    sum_pi2 = calculate_sum_pi_squared_from_logits(logits)
    pi_0 = torch.softmax(logits.float(), dim=-1)[:, 0]
    w_t = 1.0 - 2.0 * pi_0 + sum_pi2
    assert torch.all(w_t >= -1e-6), f"Negative OTB variance weight: min={w_t.min().item()}"
    expected_sum_pi2 = torch.softmax(logits.double(), dim=-1).pow(2).sum(dim=-1).float()
    torch.testing.assert_close(sum_pi2, expected_sum_pi2, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_calculate_sum_pi_squared_from_logits_chunking_and_edge_cases(dtype):
    """Chunked computation matches unchunked, preserves input data, and handles empty/masked shapes."""
    torch.manual_seed(42)
    logits = (torch.randn(11, 29, dtype=dtype) * 4.0).transpose(0, 1)[:, :19]  # non-contiguous view
    pre_call = logits.clone()

    res_small_chunk = calculate_sum_pi_squared_from_logits(logits, chunk_size=3)
    res_large_chunk = calculate_sum_pi_squared_from_logits(logits, chunk_size=2048)
    chunk_tol = 1e-13 if dtype == torch.float64 else 1e-6
    torch.testing.assert_close(res_small_chunk, res_large_chunk, atol=chunk_tol, rtol=chunk_tol)
    torch.testing.assert_close(logits, pre_call, atol=0.0, rtol=0.0)

    # Masked -inf tokens
    masked = torch.tensor([[2.0, 1.0, float("-inf"), float("-inf")]], dtype=dtype)
    expected_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    expected_masked = torch.softmax(masked.to(expected_dtype), dim=-1).square().sum(dim=-1)
    torch.testing.assert_close(calculate_sum_pi_squared_from_logits(masked), expected_masked, atol=1e-5, rtol=1e-5)

    # Empty batch and empty vocabulary
    empty_batch = torch.empty((0, 8), dtype=dtype, requires_grad=True)
    out_empty_batch = calculate_sum_pi_squared_from_logits(empty_batch)
    assert out_empty_batch.shape == (0,) and out_empty_batch.dtype == expected_dtype
    out_empty_batch.sum().backward()
    assert empty_batch.grad is not None and empty_batch.grad.shape == (0, 8)

    empty_vocab = torch.empty((3, 0), dtype=dtype, requires_grad=True)
    out_empty_vocab = calculate_sum_pi_squared_from_logits(empty_vocab)
    assert out_empty_vocab.shape == (3,) and torch.isnan(out_empty_vocab).all()


def test_calculate_sum_pi_squared_from_logits_autograd():
    """Chunked custom autograd passes float64 gradcheck and matches reference in half precision."""
    torch.manual_seed(7)
    logits_f64 = (torch.randn(7, 5, dtype=torch.float64) * 3.0).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda z: calculate_sum_pi_squared_from_logits(z, chunk_size=3), (logits_f64,))

    for dtype in (torch.bfloat16, torch.float16):
        z = (torch.randn(9, 32, dtype=dtype) * 2.0).detach().requires_grad_(True)
        grad_out = torch.linspace(-1.0, 1.5, 9, dtype=torch.float32)
        out = calculate_sum_pi_squared_from_logits(z, chunk_size=4)
        (out * grad_out).sum().backward()

        z_ref = z.detach().double().requires_grad_(True)
        out_ref = torch.softmax(z_ref, dim=-1).square().sum(dim=-1)
        (out_ref * grad_out.double()).sum().backward()
        tol = 2e-2 if dtype == torch.bfloat16 else 2e-3
        torch.testing.assert_close(z.grad.float(), z_ref.grad.float(), atol=tol, rtol=tol)


def _worker_vocab_parallel_sum_pi_squared_gloo(rank: int, world_size: int, rendezvous_file: str):
    import importlib.util
    import sys
    import types
    from contextlib import ExitStack
    from unittest.mock import patch

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        with ExitStack() as stack:
            if importlib.util.find_spec("megatron") is None or importlib.util.find_spec("megatron.core") is None:
                megatron_mod = types.ModuleType("megatron")
                core_mod = types.ModuleType("megatron.core")
                mpu_stub = types.SimpleNamespace(get_tensor_model_parallel_group=lambda: dist.group.WORLD)
                core_mod.parallel_state = mpu_stub
                megatron_mod.core = core_mod
                stack.enter_context(
                    patch.dict(
                        sys.modules,
                        {"megatron": megatron_mod, "megatron.core": core_mod, "megatron.core.parallel_state": mpu_stub},
                    )
                )
            import verl.workers.engine.megatron.utils.tensor_parallel as tp_utils

            stack.enter_context(
                patch.object(tp_utils.mpu, "get_tensor_model_parallel_group", return_value=dist.group.WORLD)
            )
            for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
                torch.manual_seed(123)
                vocab_size = 64 * world_size
                v_local = vocab_size // world_size
                tol = 1e-10 if dtype == torch.float64 else 1e-5
                gtol = 2e-2 if dtype == torch.bfloat16 else (2e-3 if dtype == torch.float16 else 1e-5)

                # Forward stability under saturated cross-rank peaks (rank 0 on rows 0..2, rank 1 on rows 3..6)
                full_peaked = torch.randn(7, vocab_size, dtype=dtype) * 3.0
                full_peaked[:3, 0] = 28.0
                full_peaked[3:, vocab_size - 1] = 28.0
                shard_peaked = full_peaked[:, rank * v_local : (rank + 1) * v_local].clone()
                shard_peaked_pre = shard_peaked.clone()
                out_peaked_tp = tp_utils.vocab_parallel_sum_pi_squared(shard_peaked, chunk_size=3)
                out_peaked_ref = calculate_sum_pi_squared_from_logits(full_peaked, chunk_size=3)
                torch.testing.assert_close(out_peaked_tp, out_peaked_ref, atol=tol, rtol=tol)
                torch.testing.assert_close(shard_peaked, shard_peaked_pre, atol=0.0, rtol=0.0)

                # Forward + multi-chunk backward on moderate cross-rank peaks so every row on both ranks
                # has large gradients (positive on the peak rank, negative on the competing rank)
                full = torch.randn(7, vocab_size, dtype=dtype) * 0.5
                full[:3, 0] = 5.8
                full[:3, vocab_size - 1] = 4.3
                full[3:, 0] = 4.3
                full[3:, vocab_size - 1] = 5.8
                shard = full[:, rank * v_local : (rank + 1) * v_local].clone().requires_grad_(True)
                shard_pre = shard.detach().clone()

                grad_out = torch.linspace(
                    0.5, 1.75, 7, dtype=torch.float64 if dtype == torch.float64 else torch.float32
                )
                out_tp = tp_utils.vocab_parallel_sum_pi_squared(shard, chunk_size=3)
                (out_tp * grad_out).sum().backward()

                full_ref = full.detach().clone().requires_grad_(True)
                out_ref = calculate_sum_pi_squared_from_logits(full_ref, chunk_size=3)
                (out_ref * grad_out).sum().backward()

                torch.testing.assert_close(out_tp, out_ref, atol=tol, rtol=tol)
                torch.testing.assert_close(shard.detach(), shard_pre, atol=0.0, rtol=0.0)
                ref_grad_shard = full_ref.grad[:, rank * v_local : (rank + 1) * v_local]
                # Ensure every chunk row has gradient magnitude above gtol so zero/truncated backward fails
                assert (ref_grad_shard.abs().amax(dim=-1) > gtol).all()
                torch.testing.assert_close(shard.grad, ref_grad_shard, atol=gtol, rtol=gtol)

            # Large-vocabulary float16 (152,064 > 65,504) must not overflow local or global exp sums
            v_big = 152064 // world_size
            shard_fp16_big = torch.zeros((2, v_big), dtype=torch.float16)
            out_big = tp_utils.vocab_parallel_sum_pi_squared(shard_fp16_big)
            assert torch.isfinite(out_big).all()
            torch.testing.assert_close(
                out_big, torch.full((2,), 1.0 / 152064, dtype=torch.float32), atol=1e-7, rtol=1e-4
            )
    finally:
        dist.destroy_process_group()


def test_vocab_parallel_sum_pi_squared_cpu_gloo(tmp_path):
    rendezvous_file = str(tmp_path / "rdzv_vp_sum_pi2")
    mp.spawn(
        fn=_worker_vocab_parallel_sum_pi_squared_gloo,
        args=(2, rendezvous_file),
        nprocs=2,
        join=True,
    )


def test_expand_as_nested():
    a = torch.randn(2)
    b = torch.randn(3)
    c = torch.randn(4)
    nested_tensor = torch.nested.as_nested_tensor([a, b, c], layout=torch.jagged)
    tensor = torch.tensor([1, 2, 3])

    output = expand_as_nested(tensor, nested_tensor)

    assert output.values().tolist() == [1, 1, 2, 2, 2, 3, 3, 3, 3]
    assert torch.all(output.offsets() == nested_tensor.offsets()).item()

    # test exceptions
    with pytest.raises(AssertionError):
        expand_as_nested(tensor, tensor)

    other_tensor = torch.tensor([1, 2, 3, 4])

    with pytest.raises(AssertionError):
        expand_as_nested(other_tensor, nested_tensor)

    other_tensor = torch.tensor([[1, 2, 3]])

    with pytest.raises(AssertionError):
        expand_as_nested(other_tensor, nested_tensor)

    with pytest.raises(AssertionError):
        expand_as_nested(tensor, nested_tensor.unsqueeze(-1))
