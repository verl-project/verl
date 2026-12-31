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

from types import SimpleNamespace

import pytest

from verl.utils.distributed import ray_utils


def test_create_nccl_communicator_raises_after_retries(monkeypatch):
    collective = SimpleNamespace(NcclCommunicator=object, get_unique_id=lambda: None)
    monkeypatch.setattr(ray_utils, "_get_collective_module", lambda: collective)
    monkeypatch.setattr(ray_utils, "get_nccl_id_store_by_name", lambda name: None)
    sleep_calls = []
    monkeypatch.setattr(ray_utils.time, "sleep", lambda seconds: sleep_calls.append(seconds))

    with pytest.raises(RuntimeError) as excinfo:
        ray_utils.create_nccl_communicator_in_ray(rank=1, world_size=2, group_name="g", max_retries=2, interval_s=0)

    assert "g" in str(excinfo.value)
    assert "2" in str(excinfo.value)
    assert len(sleep_calls) == 2
