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
from unittest.mock import Mock

from verl.single_controller.ray import base
from verl.single_controller.ray.base import RayResourcePool, RayWorkerGroup


def test_worker_group_keeps_the_master_address_and_port_it_is_given(monkeypatch):
    """WorkerGroup.__init__ resets both values, so restore the supplied pair after it."""
    pool = RayResourcePool(process_on_nodes=[1], use_gpu=False)
    pool.pgs = [SimpleNamespace(bundle_count=1)]
    worker_cls = Mock(fused_worker_used=False)
    monkeypatch.setattr(base, "sort_placement_group_by_node_ip", lambda pgs: pgs)
    monkeypatch.setattr(base.ray, "get", lambda refs, timeout: None)
    monkeypatch.setattr(RayWorkerGroup, "_bind_worker_method", lambda *args: None)
    allocate = Mock(side_effect=AssertionError("unexpected master store allocation"))
    monkeypatch.setattr(RayWorkerGroup, "_create_master_store_worker", allocate)
    group = RayWorkerGroup(
        resource_pool=pool, ray_cls_with_init=worker_cls, master_addr="master.example.org", master_port=29500
    )

    assert (group._master_addr, group._master_port) == ("master.example.org", 29500)
    env = worker_cls.update_options.call_args.args[0]["runtime_env"]["env_vars"]
    assert (env["MASTER_ADDR"], env["MASTER_PORT"]) == ("master.example.org", "29500")
    assert env["WG_MASTER_ENDPOINT_CONFIG"] == ""
    allocate.assert_not_called()
