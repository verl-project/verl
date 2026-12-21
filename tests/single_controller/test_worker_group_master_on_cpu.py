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

import pytest
from torch.distributed import default_pg_timeout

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


@pytest.mark.parametrize("use_subpool", [False, True], ids=["resource-pool", "subresource-pool"])
@pytest.mark.parametrize(
    "options, expected_timeout",
    [({}, default_pg_timeout.total_seconds() + 300), ({"ray_worker_init_timeout": 45}, 45)],
    ids=["direct-caller", "override"],
)
def test_worker_init_timeout_is_independent_of_endpoint_discovery(monkeypatch, use_subpool, options, expected_timeout):
    """A short discovery timeout must not cut short initialization, including for direct callers like SFT."""
    pool = RayResourcePool([2], use_gpu=False)
    pool.pgs = [SimpleNamespace(bundle_count=2)]
    if use_subpool:
        pool = base.split_resource_pool(pool, 1)[1]
    monkeypatch.setattr(base, "sort_placement_group_by_node_ip", lambda groups: groups)
    monkeypatch.setattr(base, "MasterEndpointMetadata", Mock())
    monkeypatch.setattr(base.ray, "get_runtime_context", lambda: SimpleNamespace(namespace="test"))
    monkeypatch.setattr(RayWorkerGroup, "_bind_worker_method", lambda *args: None)
    waits = []

    def wait(refs, *, num_returns, timeout):
        waits.append(("discovery", timeout))
        return refs[:num_returns], refs[num_returns:]

    def get(ref, **kwargs):
        if isinstance(ref, list):
            waits.append(("constructors", kwargs["timeout"]))
        return "localhost", "12345"

    monkeypatch.setattr(base.ray, "wait", wait)
    monkeypatch.setattr(base.ray, "get", get)
    RayWorkerGroup(
        resource_pool=pool,
        ray_cls_with_init=Mock(fused_worker_used=False),
        ray_wait_register_center_timeout=3,
        **options,
    )
    assert waits == [("discovery", 3), ("constructors", expected_timeout)]


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True, "invalid"])
def test_invalid_worker_init_timeout_fails_before_allocating_workers(timeout):
    """Reject invalid deadlines before requesting a placement group."""
    pool = Mock()
    with pytest.raises(ValueError, match="ray_worker_init_timeout"):
        RayWorkerGroup(resource_pool=pool, ray_worker_init_timeout=timeout)
    pool.get_placement_groups.assert_not_called()
