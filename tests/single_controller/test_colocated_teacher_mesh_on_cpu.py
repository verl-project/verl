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

import os
from types import SimpleNamespace
from unittest.mock import patch

import ray
import torch
from tensordict import TensorDict

from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import make_nd_compute_dataproto_dispatch_fn, register
from verl.single_controller.ray.base import RayClassWithInitArgs, RayWorkerGroup, create_colocated_worker_cls
from verl.utils.distributed import ray_utils


@ray.remote
class _Teacher(Worker):
    def __init__(self, pp_size):
        super().__init__()
        self._register_dispatch_collect_info(
            mesh_name="teacher",
            dp_rank=self.rank // pp_size,
            is_collect=self.rank % pp_size == pp_size - 1,
            is_mp_src=self.rank % pp_size == 0,
        )

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="teacher"))
    def compute_teacher_log_prob(self, data):
        if not self.query_collect_info("teacher").is_collect:
            return None
        return TensorDict({"row": data["row"], "rank": torch.full_like(data["row"], self.rank)}, data.batch_size)


class _LocalHandle:
    def __init__(self, worker):
        self.worker = worker

    def __getattr__(self, name):
        return SimpleNamespace(remote=getattr(self.worker, name))


def test_colocated_teacher_meshes(monkeypatch):
    # Keep the real role binding and dispatch path while running Ray calls in process.
    monkeypatch.setattr(ray, "get", lambda value: value)
    monkeypatch.setattr(ray_utils, "parallel_put", lambda data, max_workers: data)
    monkeypatch.setattr(ray_utils, "ray_noset_visible_devices", lambda: False)
    roles = {
        "teacher:0": RayClassWithInitArgs(cls=_Teacher, pp_size=2),
        "teacher:1": RayClassWithInitArgs(cls=_Teacher, pp_size=1),
    }
    colocated = create_colocated_worker_cls(roles)
    handles = []
    with patch.dict(os.environ, WORLD_SIZE="2", MASTER_ADDR="localhost", MASTER_PORT="12345"):
        for rank in range(2):
            os.environ["RANK"] = str(rank)
            handles.append(_LocalHandle(colocated.cls.__ray_actor_class__()))

    group = RayWorkerGroup(ray_cls_with_init=colocated, worker_handles=handles)
    views = group.spawn(prefix_set=roles.keys())
    first, second = views["teacher:0"], views["teacher:1"]
    assert first.workers is second.workers is group.workers

    batch = TensorDict({"row": torch.arange(4)}, batch_size=[4])
    for view, ranks in [(first, [1, 1, 1, 1]), (second, [0, 0, 1, 1]), (first, [1, 1, 1, 1])]:
        output = view.compute_teacher_log_prob(batch)
        assert output["row"].tolist() == [0, 1, 2, 3]
        assert output["rank"].tolist() == ranks
    assert [info.dp_rank for info in first._dispatch_info["teacher"]] == [0, 0]
    assert [info.dp_rank for info in second._dispatch_info["teacher"]] == [0, 1]
    assert [info.is_collect for info in first._collect_info["teacher"]] == [False, True]
    assert [info.is_collect for info in second._collect_info["teacher"]] == [True, True]
