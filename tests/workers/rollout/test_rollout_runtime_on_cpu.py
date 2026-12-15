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
"""Contracts for standalone vLLM interpreter isolation (no inference package required)."""

import asyncio
import os
import subprocess
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from verl.workers.config import CheckpointEngineConfig, RolloutConfig


def test_runtime_is_disabled_by_default():
    config = RolloutConfig(name="vllm")
    assert hasattr(config, "runtime")
    assert config.runtime.py_executable is None


def test_runtime_config_coerces_hydra_mapping():
    config = RolloutConfig(name="vllm", runtime=OmegaConf.create({"py_executable": "/opt/rollout/bin/python"}))
    assert config.runtime.py_executable == "/opt/rollout/bin/python"
    assert config.runtime.env_vars == {}


@pytest.mark.parametrize("path", ["python", "./venv/bin/python", "", "uv run python"])
def test_runtime_requires_absolute_executable(path):
    with pytest.raises(ValueError, match="absolute"):
        RolloutConfig(name="vllm", runtime={"py_executable": path})


@pytest.mark.parametrize("name", ["sglang", "trtllm", "hf"])
def test_runtime_rejects_unsupported_backend(name):
    with pytest.raises(ValueError, match="vllm"):
        RolloutConfig(name=name, runtime={"py_executable": "/opt/rollout/bin/python"})


def test_runtime_rejects_pd():
    with pytest.raises(ValueError, match="disaggregation"):
        RolloutConfig(
            name="vllm",
            runtime={"py_executable": "/opt/rollout/bin/python"},
            disaggregation={"enabled": True},
        )


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_runtime_requires_finite_positive_timeout(timeout):
    with pytest.raises(ValueError, match="timeout"):
        RolloutConfig(name="vllm", runtime={"py_executable": "/opt/rollout/bin/python", "startup_timeout": timeout})


@pytest.mark.parametrize("key", ["CUDA_VISIBLE_DEVICES", "RANK", "MASTER_ADDR", "WG_PREFIX"])
def test_runtime_cannot_override_device_or_rank(key):
    with pytest.raises(ValueError, match="protected"):
        RolloutConfig(name="vllm", runtime={"py_executable": "/opt/python", "env_vars": {key: "0"}})


def test_runtime_merge_preserves_inherited_options_without_mutation():
    from verl.workers.rollout.runtime import resolve_rollout_runtime_env

    inherited = {
        "working_dir": "/work",
        "py_modules": ["gcs://code.zip"],
        "py_executable": "/opt/train/python",
        "env_vars": {"A": "inherited", "B": "keep"},
        "nsight": {"trace": "cuda"},
    }
    before = deepcopy(inherited)
    runtime = RolloutConfig(
        name="vllm", runtime={"py_executable": "/opt/rollout/python", "env_vars": {"A": "role"}}
    ).runtime
    resolved = resolve_rollout_runtime_env(runtime, inherited, {"RANK": "3"})
    assert resolved["py_executable"] == "/opt/rollout/python"
    assert resolved["env_vars"] == {"A": "role", "B": "keep", "RANK": "3"}
    assert resolved["working_dir"] == "/work"
    assert resolved["py_modules"] == ["gcs://code.zip"]
    assert resolved["nsight"] == {"trace": "cuda"}
    assert inherited == before


@pytest.mark.parametrize("manager", ["pip", "conda", "uv"])
def test_runtime_merge_rejects_inherited_package_managers(manager):
    from verl.workers.rollout.runtime import resolve_rollout_runtime_env

    runtime = RolloutConfig(name="vllm", runtime={"py_executable": "/opt/rollout/python"}).runtime
    with pytest.raises(ValueError, match=manager):
        resolve_rollout_runtime_env(runtime, {manager: ["some-package"]})


def test_disabled_runtime_does_not_change_existing_runtime():
    from verl.workers.rollout.runtime import resolve_rollout_runtime_env

    inherited = {"pip": ["a"], "env_vars": {"A": "a"}}
    resolved = resolve_rollout_runtime_env(RolloutConfig(name="vllm").runtime, inherited, {"RANK": "0"})
    assert resolved == {"pip": ["a"], "env_vars": {"A": "a", "RANK": "0"}}
    assert inherited == {"pip": ["a"], "env_vars": {"A": "a"}}


def test_controller_import_and_construction_do_not_import_vllm():
    code = """
import importlib.abc
import sys
from types import SimpleNamespace
class BlockVllm(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'vllm' or fullname.startswith('vllm.'):
            raise AssertionError('vLLM imported on controller: ' + fullname)
sys.meta_path.insert(0, BlockVllm())
from verl.workers.config import RolloutConfig
from verl.workers.rollout.replica import get_rollout_replica_class
cls = get_rollout_replica_class('vllm')
config = RolloutConfig(name='vllm', runtime={'py_executable': sys.executable})
replica = cls(0, config, SimpleNamespace(), gpus_per_node=1)
assert replica.server_class is None
assert not any(k == 'vllm' or k.startswith('vllm.') for k in sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("field", ["python", "ray", "torch", "verl_source"])
def test_preflight_rejects_core_or_source_mismatch(field):
    from verl.workers.rollout.runtime import check_runtime_identity

    expected = {"python": "3.12.3", "ray": "2.59.0", "torch": "2.13.0", "verl_source": "abc"}
    actual = {**expected, "node": "rollout-node", field: "different"}
    with pytest.raises(ValueError, match=field):
        check_runtime_identity(actual, expected)


def test_preflight_allows_different_executable_with_matching_core():
    from verl.workers.rollout.runtime import check_runtime_identity, runtime_identity

    expected = runtime_identity()
    actual = {**expected, "executable": "/opt/rollout/python", "pid": os.getpid() + 1}
    check_runtime_identity(actual, expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["init_hybrid", "init_hybrid_colocated", "init_colocated"])
async def test_runtime_rejects_shared_gpu_modes_before_startup(mode):
    from verl.workers.rollout.vllm_replica import vLLMReplica

    config = RolloutConfig(name="vllm", runtime={"py_executable": sys.executable})
    replica = vLLMReplica(0, config, SimpleNamespace(), gpus_per_node=1)
    args = (None, None) if mode == "init_hybrid_colocated" else (None,)
    with pytest.raises(ValueError, match="standalone"):
        await getattr(replica, mode)(*args)


@pytest.mark.asyncio
async def test_preflight_preserves_checkpoint_worker_device_visibility(monkeypatch):
    from verl.workers.rollout import vllm_replica

    config = RolloutConfig(
        name="vllm", runtime={"py_executable": sys.executable}, checkpoint_engine=CheckpointEngineConfig(backend="nccl")
    )
    replica = vllm_replica.vLLMReplica(0, config, SimpleNamespace(), gpus_per_node=1)
    replica.resource_pool = SimpleNamespace(world_size=1, get_placement_groups=lambda **kwargs: ["pg"])
    monkeypatch.setattr(vllm_replica.ray, "get_runtime_context", lambda: SimpleNamespace(runtime_env={}))
    monkeypatch.setattr(
        vllm_replica.ray.util, "placement_group_table", lambda pg: {"bundles_to_node_id": {0: "a" * 56}}
    )
    monkeypatch.setattr(vllm_replica, "runtime_identity", lambda: {})

    class Probe:
        def options(self, **kwargs):
            return self

        async def remote(self, *args):
            return {}

    monkeypatch.setattr(vllm_replica, "probe_rollout_runtime", Probe())
    await replica._preflight_standalone()
    replica.resource_pool = SimpleNamespace(
        world_size=1, start_bundle_index=4, store=[2, 3, 2], get_placement_groups=lambda **kwargs: ["a", "b", "c"]
    )
    queried = []

    def table(pg):
        queried.append(pg)
        return {"bundles_to_node_id": dict.fromkeys(range(3 if pg == "b" else 2), pg * 56)}

    monkeypatch.setattr(vllm_replica.ray.util, "placement_group_table", table)
    await replica._preflight_standalone()
    assert queried == ["c"]
    # Checkpoint workers need Ray's normal per-actor CUDA visibility: the
    # NCCL collective store key includes the process-local device index.
    env = replica._get_worker_runtime_env().get("env_vars", {})
    assert "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES" not in env


@pytest.mark.asyncio
async def test_startup_failure_cleans_up_only_replica_actors(monkeypatch):
    from verl.workers.rollout import vllm_replica
    from verl.workers.rollout.replica import RolloutReplica

    config = RolloutConfig(name="vllm", runtime={"py_executable": sys.executable})
    replica = vllm_replica.vLLMReplica(0, config, SimpleNamespace(), gpus_per_node=1)
    killed = []
    monkeypatch.setattr(vllm_replica, "get_platform", lambda: SimpleNamespace(device_name="cuda"))
    monkeypatch.setattr(vllm_replica.ray, "kill", lambda actor, **kwargs: killed.append(actor))

    async def fail(self, pool, *, startup_deadline):
        assert startup_deadline > 0
        self.workers = ["checkpoint-worker"]
        self.servers = ["server"]
        self._server_launchers = ["launcher"]
        raise RuntimeError("server startup failed")

    monkeypatch.setattr(RolloutReplica, "init_standalone", fail)
    with pytest.raises(RuntimeError, match="server startup failed"):
        await replica.init_standalone(SimpleNamespace())
    assert killed == ["server", "checkpoint-worker", "launcher"]
    assert replica.workers == replica.servers == replica._server_launchers == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage,borrowed",
    [
        ("placement groups", False),
        ("worker group master address and port", False),
        ("worker group master address and port", True),
    ],
)
async def test_runtime_bounds_blocking_ray_stages_and_cleans_up(monkeypatch, stage, borrowed):
    from verl.single_controller.ray import base
    from verl.workers.rollout import replica as replica_module
    from verl.workers.rollout import vllm_replica

    pg = SimpleNamespace(ready=lambda: "pg-ready", bundle_count=1)
    pool = base.RayResourcePool(process_on_nodes=[1], use_gpu=False, max_colocate_count=1)
    if borrowed:
        pool.pgs = [pg]

    class PoolManager:
        def __init__(self, resource_pool_spec, **kwargs):
            self.resource_pool_dict = dict.fromkeys(resource_pool_spec, pool)

        def create_resource_pool(self):
            pass

    class PendingMasterAddress:
        def options(self, **kwargs):
            return self

        def remote(self, **kwargs):
            return "master-address"

    class Probe:
        def options(self, **kwargs):
            return self

        async def remote(self, *args):
            return {}

    removed = []
    cancelled = []
    stages = []

    def get(ref, timeout=None):
        assert 0 < timeout <= 2.0, "blocking startup wait must observe the original deadline"
        stages.append((ref, timeout))
        if ref == "master-address" or stage == "placement groups":
            raise base.ray.exceptions.GetTimeoutError()

    def no_checkpoint_worker(*args, **kwargs):
        pytest.fail("checkpoint worker created after an earlier startup stage timed out")

    monkeypatch.setattr(base, "placement_group", lambda **kwargs: pg)
    monkeypatch.setattr(base, "sort_placement_group_by_node_ip", lambda groups: groups)
    monkeypatch.setattr(base, "PlacementGroupSchedulingStrategy", dict)
    monkeypatch.setattr(base, "get_master_addr_port", PendingMasterAddress())
    monkeypatch.setattr(base.ray, "get", get)
    monkeypatch.setattr(base.ray, "cancel", lambda ref, **kwargs: cancelled.append(ref))
    monkeypatch.setattr(base.ray.util, "remove_placement_group", removed.append)
    monkeypatch.setattr(base.ray.util, "placement_group_table", lambda pg: {"bundles_to_node_id": {0: "a" * 56}})
    monkeypatch.setattr(base.RayWorkerGroup, "_create_worker", no_checkpoint_worker)
    monkeypatch.setattr(replica_module, "ResourcePoolManager", PoolManager)
    monkeypatch.setattr(vllm_replica, "get_platform", lambda: SimpleNamespace(device_name="cuda"))
    monkeypatch.setattr(vllm_replica, "runtime_identity", lambda: {})
    monkeypatch.setattr(vllm_replica, "probe_rollout_runtime", Probe())
    monkeypatch.setattr(base.ray, "get_runtime_context", lambda: SimpleNamespace(runtime_env={}))

    config = RolloutConfig(
        name="vllm",
        runtime={"py_executable": sys.executable, "startup_timeout": 2.0},
        checkpoint_engine=CheckpointEngineConfig(backend="nccl"),
    )
    replica = vllm_replica.vLLMReplica(0, config, SimpleNamespace(), gpus_per_node=1)
    monkeypatch.setattr(replica, "get_ray_class_with_init_args", lambda: SimpleNamespace(fused_worker_used=False))

    with pytest.raises(TimeoutError, match=stage):
        await replica.init_standalone(pool if borrowed else None)

    assert replica.workers == replica.servers == replica._server_launchers == []
    if stage == "placement groups":
        assert pool.pgs is None
        assert [ref for ref, _ in stages] == [["pg-ready"]]
        assert not cancelled
    elif borrowed:
        assert pool.pgs == [pg]
        assert [ref for ref, _ in stages] == ["master-address"]
        assert cancelled == ["master-address"]
    else:
        assert [ref for ref, _ in stages] == [["pg-ready"], "master-address"]
        assert stages[1][1] <= stages[0][1]
        assert cancelled == ["master-address"]
    assert removed == ([] if borrowed else [pg])


@pytest.mark.asyncio
@pytest.mark.parametrize("subpool", [False, True])
async def test_worker_group_startup_rolls_back_partial_allocation(monkeypatch, subpool):
    from verl.single_controller.ray import base
    from verl.workers.rollout import replica as replica_module
    from verl.workers.rollout import vllm_replica

    pg = SimpleNamespace(bundle_count=3 if subpool else 2)
    if subpool:
        pool = base.SubRayResourcePool(
            placement_groups=[pg], start_bundle_index=1, subgroup_world_size=2, process_on_nodes=[3], use_gpu=False
        )
    else:
        pool = base.RayResourcePool(process_on_nodes=[2], use_gpu=False)
        pool.pgs = [pg]

    submitted, killed, removed = [], [], []
    existing_worker, new_worker = object(), object()
    workers_in_pool = {existing_worker}
    failure = RuntimeError("second worker submission failed")

    class WorkerFactory:
        cls = object
        fused_worker_used = False

        def update_options(self, options):
            pass

        def __call__(self, *, placement_group, placement_group_bundle_idx, **kwargs):
            assert placement_group is pg
            submitted.append(placement_group_bundle_idx)
            if len(submitted) == 2:
                raise failure
            workers_in_pool.add(new_worker)
            return new_worker

    async def preflight(**kwargs):
        pass

    def kill(actor, *, no_restart):
        assert no_restart
        killed.append(actor)
        workers_in_pool.remove(actor)

    platform = SimpleNamespace(device_name="cuda", supports_colocated_worker_groups=lambda: False)
    config = RolloutConfig(name="vllm", runtime={"py_executable": sys.executable})
    replica = vllm_replica.vLLMReplica(0, config, SimpleNamespace(), gpus_per_node=2)
    monkeypatch.setattr(vllm_replica, "get_platform", lambda: platform)
    monkeypatch.setattr(replica_module, "get_platform", lambda: platform)
    monkeypatch.setattr(replica, "_preflight_standalone", preflight)
    monkeypatch.setattr(replica, "get_ray_class_with_init_args", WorkerFactory)
    monkeypatch.setattr(base.RayWorkerGroup, "_get_master_addr_port", lambda *args, **kwargs: None)
    monkeypatch.setattr(base, "sort_placement_group_by_node_ip", lambda groups: groups)
    monkeypatch.setattr(base.ray, "kill", kill)
    monkeypatch.setattr(base.ray.util, "remove_placement_group", removed.append)

    with pytest.raises(RuntimeError, match="second worker submission failed") as error:
        await replica.init_standalone(pool)

    assert error.value is failure
    assert submitted == ([1, 2] if subpool else [0, 1])
    assert killed == [new_worker]
    assert workers_in_pool == {existing_worker}
    assert removed == [] and pool.pgs == [pg]
    assert replica.workers == replica.servers == replica._server_launchers == []


def test_unready_ray_placement_group_is_removed_after_real_deadline(monkeypatch):
    monkeypatch.setenv("RAY_ADDRESS", "invalid-ray-address")
    code = r"""
import time
import ray
from verl.single_controller.ray import base

ray.init(address="local", num_cpus=1, include_dashboard=False)
created = []
create = base.placement_group

def record(**kwargs):
    group = create(**kwargs)
    created.append(group)
    return group

base.placement_group = record
try:
    # One two-CPU bundle cannot be allocated on a one-CPU Ray node.
    pool = base.RayResourcePool(process_on_nodes=[1], use_gpu=False, max_colocate_count=2)
    start = time.monotonic()
    try:
        pool.get_placement_groups(device_name="cpu", startup_deadline=start + 0.4)
    except TimeoutError as error:
        assert "placement groups" in str(error)
    else:
        raise AssertionError("unschedulable group did not time out")
    assert time.monotonic() - start < 5
    assert pool.pgs is None and len(created) == 1
    end = time.monotonic() + 5
    while time.monotonic() < end and ray.util.placement_group_table(created[0])["state"] != "REMOVED":
        time.sleep(0.05)
    assert ray.util.placement_group_table(created[0])["state"] == "REMOVED"
finally:
    ray.shutdown()
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_checkpoint_worker_creation_preserves_role_python_and_rank_options(monkeypatch):
    from verl.single_controller.ray import base

    class WorkerFactory:
        cls = object()

        def __init__(self):
            self.options = {}

        def update_options(self, options):
            self.options.update(options)

        def __call__(self, **kwargs):
            return "worker"

    monkeypatch.setenv(base.TRAINING_WORKER_OMP_NUM_THREADS_ENV, "8")
    worker_group = object.__new__(base.RayWorkerGroup)
    worker_group._master_addr = "127.0.0.1"
    worker_group._master_port = "12345"
    worker_group.name_prefix = "isolated-worker"
    worker_group.use_gpu = False
    worker_group.profile_steps = None
    worker_group.device_name = "cpu"
    worker_group.worker_runtime_env = {
        "py_executable": "/opt/rollout/bin/python",
        "env_vars": {"SHARED": "retained", "RANK": "overridden-by-worker", "OMP_NUM_THREADS": "2"},
    }
    worker_group._workers = []
    worker_group._worker_names = []
    factory = WorkerFactory()
    worker_group._create_worker(
        rank=0,
        pg_idx=0,
        pg=None,
        local_rank=0,
        resource_pool=base.RayResourcePool(process_on_nodes=[1], use_gpu=False),
        ray_cls_with_init=factory,
        worker_env={},
        detached=False,
    )
    runtime_env = factory.options["runtime_env"]
    assert runtime_env["py_executable"] == "/opt/rollout/bin/python"
    assert runtime_env["env_vars"]["OMP_NUM_THREADS"] == "2"
    assert runtime_env["env_vars"]["SHARED"] == "retained"
    assert runtime_env["env_vars"]["RANK"] == "0"
    assert runtime_env["env_vars"]["MASTER_ADDR"] == "127.0.0.1"
    assert runtime_env["env_vars"]["MASTER_PORT"] == "12345"
    assert worker_group._workers == ["worker"]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
async def test_launcher_failure_or_cancellation_kills_only_its_owner(monkeypatch, error):
    from verl.workers.rollout import vllm_replica

    config = RolloutConfig(name="vllm", runtime={"py_executable": sys.executable})
    replica = vllm_replica.vLLMReplica(0, config, SimpleNamespace(), gpus_per_node=1)
    replica.runtime_env = {"py_executable": sys.executable}
    replica.runtime_expected = {}
    killed = []

    async def fail(*args):
        raise error("actor creation failed")

    launcher = SimpleNamespace(create=SimpleNamespace(remote=fail))

    class LauncherClass:
        def options(self, **kwargs):
            assert kwargs["lifetime"] == "non_detached"
            return self

        def remote(self, expected):
            return launcher

    def reject_name_lookup(name):
        raise AssertionError("cleanup must not touch an existing named actor")

    monkeypatch.setattr(vllm_replica.ray, "remote", lambda cls: LauncherClass())
    monkeypatch.setattr(vllm_replica.ray, "get_actor", reject_name_lookup)
    monkeypatch.setattr(vllm_replica.ray, "kill", lambda actor, **kwargs: killed.append(actor))
    with pytest.raises(error, match="actor creation failed"):
        await replica._create_server(
            {"name": "vllm_server_0_0", "scheduling_strategy": "test", "runtime_env": {"env_vars": {}}}, {}
        )
    assert killed == [launcher]
    assert replica._server_launchers == []


def _trainer_config(**updates):
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {"strategy": "fsdp2"},
                "hybrid_engine": True,
                "rollout": {"runtime": {"py_executable": "/opt/rollout/python"}},
            },
            "trainer": {
                "use_v1": True,
                "v1": {
                    "trainer_mode": "separate_async",
                    "separate_async": {"hybrid_rollout": {"enable_switch": False}},
                },
            },
        }
    )
    for path, value in updates.items():
        OmegaConf.update(config, path, value)
    return config


@pytest.mark.parametrize(
    "path,value,match",
    [
        ("trainer.use_v1", False, "V1"),
        ("trainer.v1.trainer_mode", "sync", "separate_async"),
        ("actor_rollout_ref.actor.strategy", "megatron", "fsdp2"),
        ("trainer.v1.separate_async.hybrid_rollout.enable_switch", True, "enable_switch"),
    ],
)
def test_trainer_rejects_unsupported_runtime_topologies(path, value, match):
    from verl.trainer.utils.config import _validate_rollout_runtime_config

    with pytest.raises(ValueError, match=match):
        _validate_rollout_runtime_config(_trainer_config(**{path: value}))


@pytest.mark.parametrize("hybrid_engine", [False, True])
def test_trainer_requires_switch_disabled_regardless_of_hybrid_engine(hybrid_engine):
    from verl.trainer.utils.config import _validate_rollout_runtime_config

    config = _trainer_config(**{"actor_rollout_ref.hybrid_engine": hybrid_engine})
    _validate_rollout_runtime_config(config)

    config.trainer.v1.separate_async.hybrid_rollout.enable_switch = True
    with pytest.raises(ValueError, match="hybrid_rollout.enable_switch=False"):
        _validate_rollout_runtime_config(config)

    config.actor_rollout_ref.rollout.runtime.py_executable = None
    _validate_rollout_runtime_config(config)


def test_selected_interpreter_runs_in_real_virtualenv(tmp_path, monkeypatch):
    monkeypatch.setenv("RAY_ADDRESS", "invalid-ray-address")
    # Run a separate Ray job so this test owns its processes and shutdown.
    code = r"""
import json
import os
from pathlib import Path
import sys
import sysconfig
import venv
import ray
from verl.workers.config import RolloutConfig
from verl.workers.rollout.runtime import resolve_rollout_runtime_env

target = Path(sys.argv[1]) / 'rollout with spaces'
venv.EnvBuilder(with_pip=False, system_site_packages=True, symlinks=True).create(target)
site = target / 'lib' / ('python' + '.'.join(map(str, sys.version_info[:2]))) / 'site-packages'
(site / 'test_dependencies.pth').write_text(sysconfig.get_path('purelib') + '\n')
(site / 'rollout_runtime_marker.py').write_text('VALUE = "rollout-only"\n')

@ray.remote
def inspect_runtime():
    import rollout_runtime_marker
    return sys.prefix, rollout_runtime_marker.VALUE, os.environ['ROLE_VALUE'], os.environ['BASE_VALUE']

ray.init(address="local", num_cpus=2, include_dashboard=False, runtime_env={'env_vars': {'BASE_VALUE': 'inherited'}})
try:
    runtime = RolloutConfig(name='vllm', runtime={
        'py_executable': str(target / 'bin/python'), 'env_vars': {'ROLE_VALUE': 'overridden'},
    }).runtime
    options = resolve_rollout_runtime_env(runtime, ray.get_runtime_context().runtime_env)
    prefix, marker, role, base = ray.get(inspect_runtime.options(runtime_env=options).remote(), timeout=90)
    assert prefix == str(target), (prefix, target)
    assert prefix != sys.prefix
    assert (marker, role, base) == ('rollout-only', 'overridden', 'inherited')
    print(json.dumps({'prefix': prefix, 'marker': marker, 'role': role, 'base': base}))
finally:
    ray.shutdown()
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=150)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"marker": "rollout-only"' in result.stdout


def test_runtime_opt_in_does_not_shift_positional_args():
    import inspect

    assert inspect.signature(RolloutConfig).parameters["runtime"].kind == inspect.Parameter.KEYWORD_ONLY
    assert RolloutConfig(name="vllm", runtime={"startup_timeout": 0}).runtime.py_executable is None


def test_registration_stops_at_deadline(monkeypatch):
    from verl.single_controller.ray import base

    pool = base.RayResourcePool(process_on_nodes=[1, 1], use_gpu=False)
    created, removed = [], []
    monkeypatch.setattr(base, "time", SimpleNamespace(monotonic=lambda: len(created)))
    monkeypatch.setattr(base, "placement_group", lambda **kw: created.append(kw) or "first")
    monkeypatch.setattr(base.ray.util, "remove_placement_group", removed.append)
    with pytest.raises(TimeoutError, match="placement groups"):
        pool.request_placement_groups(startup_deadline=0.5)
    assert len(created) == 1
    assert removed == ["first"]
