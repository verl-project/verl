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
import threading
from unittest.mock import patch

import ray

from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.single_controller.base.worker_group import WorkerGroup
from verl.single_controller.ray.base import (
    RayClassWithInitArgs,
    RayWorkerGroup,
    create_colocated_worker_cls_fused,
)


class _DummyWorkerGroup(WorkerGroup):
    def _is_worker_alive(self, worker):
        return True


class _SlottedWorkerGroup(_DummyWorkerGroup):
    __slots__ = ("slot_data", "__private_slot", "_unset_slot")

    def __init__(self, slot_data, private_slot):
        super().__init__(resource_pool=None)
        self.slot_data = slot_data
        self.__private_slot = private_slot

    def get_private_slot(self):
        return self.__private_slot


class _IteratorSlottedWorkerGroup(_DummyWorkerGroup):
    __slots__ = iter(("slot_data", "__private_slot", "_unset_slot", "_checker_thread"))

    def __init__(self, slot_data, private_slot):
        super().__init__(resource_pool=None)
        self.slot_data = slot_data
        self.__private_slot = private_slot

    def get_private_slot(self):
        return self.__private_slot


class _FakeRemoteMethod:
    def __init__(self, rank, calls):
        self._rank = rank
        self._calls = calls

    def remote(self, *args, **kwargs):
        self._calls.append((self._rank, args, kwargs))
        return (self._rank, args)


class _FakeWorkerHandle:
    def __init__(self, rank):
        self.rank = rank
        self.calls = []
        self._fuw_execute = _FakeRemoteMethod(rank, self.calls)


@ray.remote
class _FusedActor(Worker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def add(self, x):
        return x + self.rank


@ray.remote
class _FusedCritic(Worker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def sub(self, x):
        return x - self.rank


def _make_waiter(started: threading.Event, stop: threading.Event):
    def _fake_check_workers_alive(workers, is_alive, gap_time=1):
        started.set()
        stop.wait(timeout=5)

    return _fake_check_workers_alive


def test_worker_group_deepcopy_with_active_checker_thread():
    started = threading.Event()
    stop = threading.Event()
    wg = _DummyWorkerGroup(resource_pool=None)
    wg._workers = ["w0", "w1"]
    wg._worker_names = ["worker_0", "worker_1"]
    wg._dispatch_info = {"actor": [0, 1]}
    wg._collect_info = {"actor": [True, False]}
    wg.self_ref = wg

    with patch(
        "verl.single_controller.base.worker_group.check_workers_alive",
        side_effect=_make_waiter(started, stop),
    ):
        wg.start_worker_aliveness_check(every_n_seconds=1)
        try:
            assert started.wait(timeout=2)
            orig_thread = wg._checker_thread
            assert orig_thread is not None and orig_thread.is_alive()

            copied = copy.deepcopy(wg)

            assert copied is not wg
            assert copied._checker_thread is None
            assert wg._checker_thread is orig_thread
            assert orig_thread.is_alive()
            assert copied.self_ref is copied

            copied._workers.append("w2")
            copied._dispatch_info["actor"].append(2)
            assert wg._workers == ["w0", "w1"]
            assert wg._dispatch_info == {"actor": [0, 1]}
        finally:
            stop.set()
            if wg._checker_thread is not None:
                wg._checker_thread.join(timeout=5)


def test_ray_worker_group_spawn_fused_with_active_checker_thread():
    started = threading.Event()
    stop = threading.Event()

    cls_dict = {
        "actor": RayClassWithInitArgs(cls=_FusedActor),
        "critic": RayClassWithInitArgs(cls=_FusedCritic),
    }
    ray_cls_with_init = create_colocated_worker_cls_fused(cls_dict)
    handles = [_FakeWorkerHandle(0), _FakeWorkerHandle(1)]
    wg = RayWorkerGroup(
        resource_pool=None,
        ray_cls_with_init=ray_cls_with_init,
        worker_handles=handles,
    )

    with (
        patch.object(wg, "_is_worker_alive", return_value=True),
        patch(
            "verl.single_controller.base.worker_group.check_workers_alive",
            side_effect=_make_waiter(started, stop),
        ),
        patch("verl.single_controller.ray.base.ray.get", side_effect=lambda x: x),
    ):
        wg.start_worker_aliveness_check(every_n_seconds=1)
        try:
            assert started.wait(timeout=2)
            orig_thread = wg._checker_thread
            assert orig_thread is not None and orig_thread.is_alive()

            spawned = wg.spawn(prefix_set={"actor", "critic"})

            assert set(spawned.keys()) == {"actor", "critic"}
            assert wg.sub_cls_name == ""
            assert wg._checker_thread is orig_thread
            assert orig_thread.is_alive()

            actor_wg = spawned["actor"]
            critic_wg = spawned["critic"]
            assert actor_wg.sub_cls_name == "actor"
            assert critic_wg.sub_cls_name == "critic"
            assert actor_wg._checker_thread is None
            assert critic_wg._checker_thread is None
            assert hasattr(actor_wg, "add") and not hasattr(actor_wg, "sub")
            assert hasattr(critic_wg, "sub") and not hasattr(critic_wg, "add")

            assert actor_wg.add(5) == [(0, ("actor_fwmn_add", 5)), (1, ("actor_fwmn_add", 5))]
            assert critic_wg.sub(3) == [(0, ("critic_fwmn_sub", 3)), (1, ("critic_fwmn_sub", 3))]
        finally:
            stop.set()
            if wg._checker_thread is not None:
                wg._checker_thread.join(timeout=5)


def test_ray_worker_group_fuse_with_active_checker_thread():
    started = threading.Event()
    stop = threading.Event()

    cls_dict = {
        "actor": RayClassWithInitArgs(cls=_FusedActor),
        "critic": RayClassWithInitArgs(cls=_FusedCritic),
    }
    ray_cls_with_init = create_colocated_worker_cls_fused(cls_dict)
    wg = RayWorkerGroup(
        resource_pool=None,
        ray_cls_with_init=ray_cls_with_init,
        worker_handles=[_FakeWorkerHandle(0)],
    )

    with (
        patch.object(wg, "_is_worker_alive", return_value=True),
        patch(
            "verl.single_controller.base.worker_group.check_workers_alive",
            side_effect=_make_waiter(started, stop),
        ),
    ):
        wg.start_worker_aliveness_check(every_n_seconds=1)
        try:
            assert started.wait(timeout=2)
            orig_thread = wg._checker_thread
            assert orig_thread is not None and orig_thread.is_alive()

            wg.fuse(prefix_set={"actor", "critic"})

            assert wg._checker_thread is orig_thread
            assert orig_thread.is_alive()
            assert wg.actor.sub_cls_name == "actor"
            assert wg.critic.sub_cls_name == "critic"
            assert wg.actor._checker_thread is None
            assert wg.critic._checker_thread is None
        finally:
            stop.set()
            if wg._checker_thread is not None:
                wg._checker_thread.join(timeout=5)


def test_worker_group_subclass_with_slots_deepcopy():
    started = threading.Event()
    stop = threading.Event()
    wg = _SlottedWorkerGroup(slot_data={"k": [1, 2]}, private_slot=["secret"])

    with patch(
        "verl.single_controller.base.worker_group.check_workers_alive",
        side_effect=_make_waiter(started, stop),
    ):
        wg.start_worker_aliveness_check(every_n_seconds=1)
        try:
            assert started.wait(timeout=2)
            copied = copy.deepcopy(wg)

            assert copied._checker_thread is None
            assert copied.slot_data == {"k": [1, 2]}
            assert copied.slot_data is not wg.slot_data
            assert copied.get_private_slot() == ["secret"]
            assert copied.get_private_slot() is not wg.get_private_slot()
            assert not hasattr(copied, "_unset_slot")
        finally:
            stop.set()
            if wg._checker_thread is not None:
                wg._checker_thread.join(timeout=5)


def test_worker_group_subclass_with_iterator_slots_deepcopy():
    started = threading.Event()
    stop = threading.Event()
    wg = _IteratorSlottedWorkerGroup(slot_data={"k": [1, 2]}, private_slot=["secret"])

    with patch(
        "verl.single_controller.base.worker_group.check_workers_alive",
        side_effect=_make_waiter(started, stop),
    ):
        wg.start_worker_aliveness_check(every_n_seconds=1)
        try:
            assert started.wait(timeout=2)
            orig_thread = wg._checker_thread
            assert orig_thread is not None and orig_thread.is_alive()
            assert "_checker_thread" not in wg.__dict__

            copied = copy.deepcopy(wg)

            assert copied._checker_thread is None
            assert wg._checker_thread is orig_thread
            assert orig_thread.is_alive()
            assert copied.slot_data == {"k": [1, 2]}
            assert copied.slot_data is not wg.slot_data
            assert copied.get_private_slot() == ["secret"]
            assert copied.get_private_slot() is not wg.get_private_slot()
            assert not hasattr(copied, "_unset_slot")
        finally:
            stop.set()
            if wg._checker_thread is not None:
                wg._checker_thread.join(timeout=5)
