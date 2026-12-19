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

from unittest.mock import MagicMock, patch

import pytest
import torch

from verl.workers.engine.fsdp.utils import fsdp_utils


class _FakeHandle:
    def __init__(self, *, use_orig_params: bool, sharded: bool):
        self._offload_params = False
        self._use_orig_params = use_orig_params
        self._sharded = sharded
        self.flat_param = torch.nn.Parameter(torch.zeros(8))
        self.flat_param._local_shard = self.flat_param.data
        self.moved_to = []
        self.repointed_as_params = []

    def flat_param_to(self, device, non_blocking=False):
        self.moved_to.append((device, non_blocking))
        # Simulate moving storage to a new tensor object.
        self.flat_param.data = self.flat_param.data.clone()

    def is_sharded(self, flat_param):
        return self._sharded

    def _use_unsharded_views(self, as_params: bool):
        self.repointed_as_params.append(as_params)


class _FakeFSDPModel(fsdp_utils.FSDP):
    def __init__(self, handle: _FakeHandle):
        # Bypass real FSDP.__init__ so this unit test runs on CPU without a process group.
        torch.nn.Module.__init__(self)
        self._is_root = True
        self._all_handles = [handle]


@pytest.mark.parametrize(
    "use_orig_params,sharded,expect_repoint",
    [
        (False, False, True),
        (True, False, False),
        (False, True, False),
        (True, True, False),
    ],
)
def test_fsdp1_offload_and_load_repoints_unsharded_views(use_orig_params, sharded, expect_repoint):
    handle = _FakeHandle(use_orig_params=use_orig_params, sharded=sharded)
    model = _FakeFSDPModel(handle)

    with (
        patch.object(fsdp_utils, "fsdp_version", return_value=1),
        patch.object(fsdp_utils, "_lazy_init"),
        patch.object(fsdp_utils, "get_torch_device", return_value=MagicMock()),
        patch.object(fsdp_utils, "get_device_name", return_value="cuda"),
        patch.object(fsdp_utils, "get_device_id", return_value=0),
    ):
        fsdp_utils.offload_fsdp_model_to_cpu(model, empty_cache=False)
        fsdp_utils.load_fsdp_model_to_gpu(model)

    expected = [False, False] if expect_repoint else []
    assert handle.repointed_as_params == expected
