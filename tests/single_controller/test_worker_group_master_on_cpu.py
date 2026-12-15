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

from verl.single_controller.ray import base
from verl.single_controller.ray.base import RayResourcePool, RayWorkerGroup


def test_worker_group_keeps_the_master_address_and_port_it_is_given(monkeypatch):
    """``WorkerGroup.__init__`` resets both values, so a pair supplied by the
    caller is set again after it and the group's blocking lookup is skipped."""
    lookups = []
    monkeypatch.setattr(
        base,
        "get_master_addr_port",
        SimpleNamespace(
            options=lambda **options: SimpleNamespace(remote=lambda **kwargs: lookups.append(kwargs) or "ref")
        ),
    )
    monkeypatch.setattr(
        RayWorkerGroup, "_init_with_resource_pool", lambda self, **kwargs: self._get_master_addr_port(pg=None)
    )

    group = RayWorkerGroup(
        resource_pool=RayResourcePool(process_on_nodes=[1]), master_addr="10.0.0.1", master_port=29500
    )

    assert (group._master_addr, group._master_port) == ("10.0.0.1", 29500)
    assert lookups == []


@pytest.mark.parametrize("executable", [None, "/opt/verl/.venv-rollout/bin/python"])
def test_new_workers_keep_per_rank_options(monkeypatch, executable):
    monkeypatch.setattr(RayWorkerGroup, "_init_with_resource_pool", lambda self, **kwargs: None)
    pool = RayResourcePool(process_on_nodes=[2], use_gpu=False)
    profiler = {"capture-range-end": "stop"}
    group = RayWorkerGroup(
        resource_pool=pool,
        worker_py_executable=executable,
        master_addr="10.0.0.1",
        master_port="29500",
        profile_steps=[1],
        worker_nsight_options=profiler,
    )
    template = Mock()
    for rank in range(2):
        group._create_worker(rank, 0, None, rank, pool, template, {"ROLE": "rollout"}, False)

    envs = [call.args[0]["runtime_env"] for call in template.update_options.call_args_list]
    assert [env["env_vars"]["RANK"] for env in envs] == ["0", "1"]
    for env in envs:
        assert env["env_vars"]["ROLE"] == "rollout"
        assert env["env_vars"]["MASTER_PORT"] == "29500"
        assert env["nsight"] == profiler
        if executable is None:
            assert "py_executable" not in env
        else:
            assert env["py_executable"] == executable


@pytest.mark.parametrize("existing", [{"worker_names": ["worker"]}, {"worker_handles": [object()]}])
def test_interpreter_override_rejects_existing_workers(existing):
    with pytest.raises(ValueError, match="existing workers"):
        RayWorkerGroup(worker_py_executable="/opt/verl/.venv-rollout/bin/python", **existing)
