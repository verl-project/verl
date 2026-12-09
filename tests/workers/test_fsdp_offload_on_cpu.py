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

from types import SimpleNamespace

import pytest
import torch

from verl.workers.engine.fsdp.utils import fsdp_utils


def _fake_fsdp(flat_param, calls):
    def flat_param_to(device, non_blocking):
        calls.append((device, non_blocking))
        flat_param.data = flat_param.data.to(device)

    handle = SimpleNamespace(_offload_params=False, flat_param=flat_param, flat_param_to=flat_param_to)
    return SimpleNamespace(_is_root=True, _all_handles=[handle])


def test_offload_fsdp1_refreshes_stale_local_shard_alias(monkeypatch):
    calls = []
    flat_param = SimpleNamespace(data=torch.ones(4), _local_shard=torch.zeros(4))
    model = _fake_fsdp(flat_param, calls)

    monkeypatch.setattr(fsdp_utils, "FSDP", type(model))
    monkeypatch.setattr(fsdp_utils, "_lazy_init", lambda *_: None)

    fsdp_utils.offload_fsdp_model_to_cpu(model, empty_cache=False)

    assert calls == [(torch.device("cpu"), True)]
    assert flat_param._local_shard.data_ptr() == flat_param.data.data_ptr()


def test_offload_fsdp1_rejects_unsharded_parameter(monkeypatch):
    flat_param = SimpleNamespace(data=torch.ones(4), _local_shard=torch.ones(2))
    model = _fake_fsdp(flat_param, [])

    monkeypatch.setattr(fsdp_utils, "FSDP", type(model))
    monkeypatch.setattr(fsdp_utils, "_lazy_init", lambda *_: None)

    with pytest.raises(RuntimeError, match="Cannot offload an unsharded FSDP parameter"):
        fsdp_utils.offload_fsdp_model_to_cpu(model, empty_cache=False)
