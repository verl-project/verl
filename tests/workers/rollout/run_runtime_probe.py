# Copyright 2026 Individual Contributor: ZihaoW123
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


"""Exercise the rollout runtime contract with two Python environments and CPU-only Ray actors."""

import argparse
import importlib.util
import json
import os
import subprocess
import sys

import ray

from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.utils.distributed.device import get_device_name
from verl.workers.config import RolloutRuntimeConfig
from verl.workers.rollout import RolloutMode, RolloutRuntimePlan
from verl.workers.rollout.replica import RolloutServerLauncher


class Probe:
    def inspect(self, modules):
        child = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import importlib.util as u, json, sys\n"
                "print(json.dumps([sys.executable, [u.find_spec(m) is not None for m in sys.argv[1:]]]))",
                *modules,
            ],
            text=True,
            timeout=30,
        )
        visible = [importlib.util.find_spec(m) is not None for m in modules]
        assert json.loads(child) == [sys.executable, visible]
        return os.getpid(), sys.executable, visible, os.getenv("RANK"), os.getenv("PROBE_ROLE")


def check_actor(actor, role, python, modules, *, rollout, rank=None):
    pid, executable, visible, worker_rank, label = ray.get(actor.inspect.remote(modules), timeout=90)
    print(f"{role} pid={pid} executable={executable} modules={dict(zip(modules, visible, strict=True))}", flush=True)
    assert executable == python
    assert visible == [rollout] * len(modules)
    assert worker_rank == rank
    assert label == role


def run(rollout_python, modules):
    config = RolloutRuntimeConfig(py_executable=rollout_python)
    inherited = {"py_executable": sys.executable}
    ray.init(
        address="local",
        include_dashboard=False,
        num_cpus=2,
        num_gpus=0,
        object_store_memory=100 * 1024**2,
        runtime_env=inherited,
    )
    try:
        probe_cls = ray.remote(num_cpus=0)(Probe)
        trainer = probe_cls.options(runtime_env={"env_vars": {"PROBE_ROLE": "trainer"}}).remote()
        check_actor(trainer, "trainer", sys.executable, modules, rollout=False)
        for mode in (RolloutMode.HYBRID, RolloutMode.STANDALONE):
            plan = RolloutRuntimePlan.for_replica(config, mode, inherited_runtime_env=inherited)
            if mode == RolloutMode.HYBRID:
                assert plan.worker_py_executable is None
            else:
                group = RayWorkerGroup(
                    resource_pool=RayResourcePool(process_on_nodes=[1], use_gpu=False, max_colocate_count=1),
                    ray_cls_with_init=RayClassWithInitArgs(probe_cls),
                    worker_py_executable=plan.worker_py_executable,
                    worker_env={"PROBE_ROLE": "receiver"},
                    device_name=get_device_name(),
                    master_addr="127.0.0.1",
                    master_port="29500",
                )
                check_actor(group.workers[0], "receiver", rollout_python, modules, rollout=True, rank="0")
            role = f"{mode.value}-server"
            env = plan.server_runtime_env({"env_vars": {"PROBE_ROLE": role}})
            launcher = RolloutServerLauncher.options(runtime_env=env).remote()
            server = ray.get(
                launcher.launch.remote(
                    "tests.workers.rollout.run_runtime_probe", "Probe", {"num_cpus": 0, "runtime_env": env}, {}
                ),
                timeout=90,
            )
            check_actor(server, role, rollout_python, modules, rollout=True)
        check_actor(trainer, "trainer", sys.executable, modules, rollout=False)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-python", required=True)
    parser.add_argument("--rollout-only-modules", nargs="+", default=["vllm", "vllm_ascend"])
    args = parser.parse_args()
    run(args.rollout_python, args.rollout_only_modules)
