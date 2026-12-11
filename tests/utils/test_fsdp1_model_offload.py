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
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp._runtime_utils import _lazy_init
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from verl.utils.distributed.device import get_device_name, get_nccl_backend, get_torch_device
from verl.workers.engine.fsdp.utils.fsdp_utils import load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu

# Use string checks to avoid initializing CUDA in the main pytest process,
# which would break subsequent spawned workers.
HAS_ACCELERATOR = get_device_name() != "cpu"


def _device_memory_allocated() -> int:
    device_mod = get_torch_device()
    device_mod.synchronize()
    return device_mod.memory_allocated()


def _init_worker_pg(rank: int, world_size: int, rendezvous_file: str) -> torch.device:
    get_torch_device().set_device(rank)
    dist.init_process_group(
        backend=get_nccl_backend(),
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    return torch.device(f"{get_device_name()}:{rank}")


def _assert_all_module_views_on_device(model: FSDP, expected_device_type: str) -> None:
    for handle in model._all_handles:
        assert handle.flat_param.device.type == expected_device_type
        for param_name, module, _ in handle.flat_param._param_infos:
            view = getattr(module, param_name)
            assert view.device.type == expected_device_type, (
                f"{param_name} stayed on {view.device.type}, expected {expected_device_type}"
            )


def _worker_1rank_use_orig_params_false(
    rank: int,
    world_size: int,
    rendezvous_file: str,
    use_mixed_precision: bool,
    auto_wrap: bool,
) -> None:
    device = _init_worker_pg(rank, world_size, rendezvous_file)
    try:
        torch.manual_seed(42)
        base_model = nn.Sequential(*[nn.Linear(1024, 1024) for _ in range(4)])  # ~16 MiB fp32
        ref_model = copy.deepcopy(base_model).to(device)
        ref_opt = torch.optim.SGD(ref_model.parameters(), lr=1e-2)

        mp_cfg = (
            MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.float32)
            if use_mixed_precision
            else None
        )
        wrap_policy = ModuleWrapPolicy({nn.Linear}) if auto_wrap else None
        model = FSDP(
            base_model,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=device,
            use_orig_params=False,
            mixed_precision=mp_cfg,
            auto_wrap_policy=wrap_policy,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)

        # Measure after ref_model + model wrap; track delta around offload/load relative to ref_mem.
        ref_mem = sum(p.numel() * p.element_size() for p in ref_model.parameters())
        after_wrap_mem = _device_memory_allocated()
        # Model params are ~16 MiB (same as ref_model), so after_wrap_mem >= 2 * ref_mem.
        assert after_wrap_mem >= 2 * ref_mem * 0.95

        # 1. Offload immediately after wrap (before any forward): parameter memory must drop.
        offload_fsdp_model_to_cpu(model)
        after_init_offload_mem = _device_memory_allocated()
        assert after_wrap_mem - after_init_offload_mem >= ref_mem * 0.95
        _assert_all_module_views_on_device(model, "cpu")

        # 2. Load back to GPU: must allocate exactly one copy (no duplicate GPU allocation).
        load_fsdp_model_to_gpu(model)
        after_reload_mem = _device_memory_allocated()
        assert after_reload_mem <= after_wrap_mem * 1.05
        _assert_all_module_views_on_device(model, device.type)

        # 3. Simulate rollout weight-sync (state_dict -> offload): parameter memory must drop again.
        sd = model.state_dict()
        del sd
        offload_fsdp_model_to_cpu(model)
        after_sync_offload_mem = _device_memory_allocated()
        assert after_wrap_mem - after_sync_offload_mem >= ref_mem * 0.95
        _assert_all_module_views_on_device(model, "cpu")

        # 4. Reload and run forward + backward + optimizer step, checking parity with reference.
        load_fsdp_model_to_gpu(model)
        assert _device_memory_allocated() <= after_wrap_mem * 1.05
        _assert_all_module_views_on_device(model, device.type)

        x = torch.randn(4, 1024, device=device)
        if use_mixed_precision:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                ref_loss = ref_model(x).sum()
        else:
            ref_loss = ref_model(x).sum()
        ref_loss.backward()
        ref_opt.step()
        ref_opt.zero_grad(set_to_none=True)

        fsdp_loss = model(x).sum()
        fsdp_loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        atol = 5e-2 if use_mixed_precision else 1e-4
        rtol = 1e-2 if use_mixed_precision else 1e-4
        torch.testing.assert_close(fsdp_loss.float(), ref_loss.float(), rtol=rtol, atol=atol)

        # 5. Offload after forward/backward: must release parameter memory even without MixedPrecision.
        mem_before_post_bwd_offload = _device_memory_allocated()
        offload_fsdp_model_to_cpu(model)
        mem_after_post_bwd_offload = _device_memory_allocated()
        assert mem_before_post_bwd_offload - mem_after_post_bwd_offload >= ref_mem * 0.95
        _assert_all_module_views_on_device(model, "cpu")

        # 6. Reload again and verify second step forward/backward parity after updated weights.
        load_fsdp_model_to_gpu(model)
        _assert_all_module_views_on_device(model, device.type)
        x2 = torch.randn(4, 1024, device=device)
        if use_mixed_precision:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                ref_loss2 = ref_model(x2).sum()
        else:
            ref_loss2 = ref_model(x2).sum()
        fsdp_loss2 = model(x2).sum()
        torch.testing.assert_close(fsdp_loss2.float(), ref_loss2.float(), rtol=rtol, atol=atol)
    finally:
        dist.destroy_process_group()


def _worker_fsdp1_offload(
    rank: int,
    world_size: int,
    rendezvous_file: str,
    use_orig_params: bool,
    use_mixed_precision: bool,
) -> None:
    device = _init_worker_pg(rank, world_size, rendezvous_file)
    try:
        torch.manual_seed(7)
        base_model = nn.Sequential(*[nn.Linear(1024, 1024) for _ in range(4)])
        mp_cfg = (
            MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.float32)
            if use_mixed_precision
            else None
        )
        model = FSDP(
            base_model,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=device,
            use_orig_params=use_orig_params,
            mixed_precision=mp_cfg,
        )
        _lazy_init(model, model)
        shard_bytes = sum(h.flat_param.numel() * h.flat_param.element_size() for h in model._all_handles)
        after_wrap_mem = _device_memory_allocated()
        assert after_wrap_mem >= shard_bytes * 0.95

        offload_fsdp_model_to_cpu(model)
        after_offload_mem = _device_memory_allocated()
        assert after_wrap_mem - after_offload_mem >= shard_bytes * 0.95

        load_fsdp_model_to_gpu(model)
        after_reload_mem = _device_memory_allocated()
        assert after_reload_mem <= after_wrap_mem * 1.05

        x = torch.randn(4, 1024, device=device)
        model(x).sum().backward()
        model.zero_grad(set_to_none=True)

        # On 1-rank NO_SHARD + use_orig_params=True without MixedPrecision, PyTorch's
        # _use_sharded_views() returns early without clearing flat_param._tensors after backward.
        if use_mixed_precision or world_size > 1:
            mem_before_offload = _device_memory_allocated()
            offload_fsdp_model_to_cpu(model)
            mem_after_offload = _device_memory_allocated()
            assert mem_before_offload - mem_after_offload >= shard_bytes * 0.95
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not HAS_ACCELERATOR, reason="Requires an accelerator")
@pytest.mark.parametrize("use_mixed_precision", [True, False])
@pytest.mark.parametrize("auto_wrap", [False, True])
def test_fsdp1_offload_1rank_use_orig_params_false(tmp_path, use_mixed_precision, auto_wrap):
    rendezvous_file = str(tmp_path / f"rdzv_1rank_mp{int(use_mixed_precision)}_wrap{int(auto_wrap)}")
    mp.spawn(
        _worker_1rank_use_orig_params_false,
        args=(1, rendezvous_file, use_mixed_precision, auto_wrap),
        nprocs=1,
        join=True,
    )


@pytest.mark.skipif(not HAS_ACCELERATOR, reason="Requires an accelerator")
@pytest.mark.parametrize("use_mixed_precision", [True, False])
def test_fsdp1_offload_1rank_use_orig_params_true(tmp_path, use_mixed_precision):
    rendezvous_file = str(tmp_path / f"rdzv_1rank_orig_mp{int(use_mixed_precision)}")
    mp.spawn(
        _worker_fsdp1_offload,
        args=(1, rendezvous_file, True, use_mixed_precision),
        nprocs=1,
        join=True,
    )


@pytest.mark.skipif(
    not HAS_ACCELERATOR or get_torch_device().device_count() < 2,
    reason="Requires at least 2 accelerators",
)
@pytest.mark.parametrize("use_orig_params", [False, True])
def test_fsdp1_offload_2rank_full_shard(tmp_path, use_orig_params):
    rendezvous_file = str(tmp_path / f"rdzv_2rank_orig{int(use_orig_params)}")
    mp.spawn(
        _worker_fsdp1_offload,
        args=(2, rendezvous_file, use_orig_params, True),
        nprocs=2,
        join=True,
    )
