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

import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy

from verl.workers.engine.fsdp.utils import fsdp_utils


def test_refresh_fsdp1_unsharded_views_calls_only_unsharded_non_orig():
    handle = Mock()
    handle._use_orig_params = False
    handle.flat_param = torch.zeros(4)
    handle.is_sharded.return_value = False

    fsdp_utils._refresh_fsdp1_unsharded_views(handle)

    handle.is_sharded.assert_called_once_with(handle.flat_param)
    handle._use_unsharded_views.assert_called_once_with(as_params=False)


def test_refresh_fsdp1_unsharded_views_skips_when_sharded_or_orig_params():
    sharded_handle = Mock()
    sharded_handle._use_orig_params = False
    sharded_handle.flat_param = torch.zeros(4)
    sharded_handle.is_sharded.return_value = True

    fsdp_utils._refresh_fsdp1_unsharded_views(sharded_handle)
    sharded_handle._use_unsharded_views.assert_not_called()

    orig_handle = Mock()
    orig_handle._use_orig_params = True
    orig_handle.flat_param = torch.zeros(4)
    orig_handle.is_sharded.return_value = False

    fsdp_utils._refresh_fsdp1_unsharded_views(orig_handle)
    orig_handle.is_sharded.assert_not_called()
    orig_handle._use_unsharded_views.assert_not_called()


@pytest.mark.parametrize(
    "handle",
    [
        SimpleNamespace(),
        SimpleNamespace(_use_orig_params=False),
        SimpleNamespace(_use_orig_params=False, flat_param=torch.zeros(4)),
        SimpleNamespace(_use_orig_params=False, flat_param=torch.zeros(4), is_sharded=lambda t: False),
        SimpleNamespace(
            _use_orig_params=False, flat_param=torch.zeros(4), is_sharded=None, _use_unsharded_views=Mock()
        ),
    ],
)
def test_refresh_fsdp1_unsharded_views_missing_attrs_safe(handle):
    fsdp_utils._refresh_fsdp1_unsharded_views(handle)


def _make_mock_handle(*, use_orig_params: bool, is_sharded: bool, offload_params: bool = False):
    flat_param = torch.zeros(4)
    # Create a distinct Tensor object with the same storage so id(_local_shard) != id(data)
    flat_param._local_shard = flat_param.data.view_as(flat_param.data)
    handle = Mock()
    handle._offload_params = offload_params
    handle._use_orig_params = use_orig_params
    handle.flat_param = flat_param
    handle.is_sharded.return_value = is_sharded

    def _flat_param_to(device, **kwargs):
        flat_param.data = torch.zeros(4)

    handle.flat_param_to.side_effect = _flat_param_to
    return handle


def test_offload_and_load_fsdp1_refresh_views_per_handle(monkeypatch):
    class FakeFSDP:
        _is_root = True

        def __init__(self, handles):
            self._all_handles = handles

    unsharded = _make_mock_handle(use_orig_params=False, is_sharded=False)
    sharded = _make_mock_handle(use_orig_params=False, is_sharded=True)
    orig = _make_mock_handle(use_orig_params=True, is_sharded=False)
    offloaded = _make_mock_handle(use_orig_params=False, is_sharded=False, offload_params=True)

    model = FakeFSDP([unsharded, sharded, orig, offloaded])
    device_module = Mock()
    monkeypatch.setattr(fsdp_utils, "FSDP", FakeFSDP)
    monkeypatch.setattr(fsdp_utils, "fsdp_version", lambda m: 1)
    monkeypatch.setattr(fsdp_utils, "_lazy_init", lambda m, r: None)
    monkeypatch.setattr(fsdp_utils, "get_torch_device", lambda: device_module)
    monkeypatch.setattr(fsdp_utils, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(fsdp_utils, "get_device_id", lambda: 0)

    fsdp_utils.offload_fsdp_model_to_cpu(model, empty_cache=False)
    unsharded._use_unsharded_views.assert_called_once_with(as_params=False)
    sharded._use_unsharded_views.assert_not_called()
    orig._use_unsharded_views.assert_not_called()
    offloaded.flat_param_to.assert_not_called()

    fsdp_utils.load_fsdp_model_to_gpu(model)
    assert unsharded._use_unsharded_views.call_count == 2
    unsharded._use_unsharded_views.assert_called_with(as_params=False)
    sharded._use_unsharded_views.assert_not_called()
    orig._use_unsharded_views.assert_not_called()
    offloaded.flat_param_to.assert_not_called()


def _gloo_unsharded_views_worker(rank, world_size, rendezvous_file, sharding_strategy):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
        fsdp_model = FSDP(
            model,
            sharding_strategy=sharding_strategy,
            use_orig_params=False,
            device_id=torch.device("cpu"),
        )
        handle = fsdp_model._handle

        if world_size == 1 or sharding_strategy == ShardingStrategy.NO_SHARD:
            assert not handle.is_sharded(handle.flat_param)
            old_storage_ref = weakref.ref(fsdp_model.module[0].weight.untyped_storage())
            handle.flat_param_to(torch.device("cpu"), copy=True)
            fsdp_utils._refresh_fsdp1_unsharded_views(handle)
            # Re-pointing the plain-tensor views drops the old storage reference.
            assert old_storage_ref() is None
            assert fsdp_model.module[0].weight.untyped_storage().data_ptr() == (
                handle.flat_param.untyped_storage().data_ptr()
            )
        else:
            assert handle.is_sharded(handle.flat_param)
            before_ptr = fsdp_model.module[0].weight.untyped_storage().data_ptr()
            handle.flat_param_to(torch.device("cpu"), copy=True)
            fsdp_utils._refresh_fsdp1_unsharded_views(handle)
            assert fsdp_model.module[0].weight.untyped_storage().data_ptr() == before_ptr
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("world_size", "sharding_strategy"),
    [
        (1, ShardingStrategy.FULL_SHARD),
        (2, ShardingStrategy.NO_SHARD),
        (2, ShardingStrategy.FULL_SHARD),
    ],
)
def test_refresh_fsdp1_unsharded_views_with_gloo_handles(tmp_path, world_size, sharding_strategy):
    rendezvous_file = str(tmp_path / f"rdzv_{world_size}_{sharding_strategy.name}")
    mp.spawn(
        _gloo_unsharded_views_worker,
        args=(world_size, rendezvous_file, sharding_strategy),
        nprocs=world_size,
        join=True,
    )
