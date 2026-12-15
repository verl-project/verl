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

from copy import deepcopy

import pytest
from omegaconf import OmegaConf

from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config import RolloutRuntimeConfig
from verl.workers.rollout import RolloutMode, RolloutRuntimePlan

TRAIN = "/opt/verl/.venv-train/bin/python"
ROLLOUT = "/opt/verl/.venv-rollout/bin/python"


def test_require_resolved_replica_mode():
    with pytest.raises(ValueError, match="RolloutMode"):
        RolloutRuntimePlan.for_replica(RolloutRuntimeConfig(py_executable=ROLLOUT), None, inherited_runtime_env={})


@pytest.mark.parametrize("make_config", [dict, OmegaConf.create])
def test_config_mapping_uses_the_same_defaults_and_validation(make_config):
    def resolve(values):
        return RolloutRuntimePlan.for_replica(make_config(values), RolloutMode.HYBRID, inherited_runtime_env={})

    assert resolve({}).server_runtime_env({}) == {}
    assert resolve({"py_executable": ROLLOUT}).server_py_executable == ROLLOUT
    with pytest.raises(ValueError, match="py_executable"):
        resolve({"py_executable": "/bin/python -s"})


@pytest.mark.parametrize("mode", list(RolloutMode))
def test_default_leaves_ray_inheritance_alone(mode):
    inherited = {"pip": ["example"], "py_executable": TRAIN}
    actor = {"env_vars": {"RANK": "2"}}
    plan = RolloutRuntimePlan.for_replica(RolloutRuntimeConfig(), mode, inherited_runtime_env=inherited)
    assert plan.worker_py_executable is None
    assert plan.server_runtime_env(actor) == actor


@pytest.mark.parametrize(
    "mode, worker_override",
    [(RolloutMode.HYBRID, None), (RolloutMode.STANDALONE, ROLLOUT), (RolloutMode.COLOCATED, ROLLOUT)],
)
def test_only_replica_owned_processes_change_interpreter(mode, worker_override):
    cfg = OmegaConf.create({"_target_": "verl.workers.config.RolloutRuntimeConfig", "py_executable": ROLLOUT})
    runtime = omega_conf_to_dataclass(cfg)
    inherited = {"py_executable": TRAIN, "working_dir": "/driver/project"}
    actor = {"env_vars": {"ASCEND_RT_VISIBLE_DEVICES": "2,3"}, "nsight": {"t": "osrt"}}
    original = deepcopy(actor)
    plan = RolloutRuntimePlan.for_replica(runtime, mode, inherited_runtime_env=inherited)
    assert plan.worker_py_executable == worker_override
    assert plan.server_runtime_env(actor) == {**original, "py_executable": ROLLOUT}
    assert actor == original
    assert inherited == {"py_executable": TRAIN, "working_dir": "/driver/project"}


@pytest.mark.parametrize("key", ["pip", "conda", "uv"])
def test_reject_package_install_at_inheritance_or_actor_boundary(key):
    runtime = RolloutRuntimeConfig(py_executable=ROLLOUT)
    with pytest.raises(ValueError, match=f"runtime_env.{key}"):
        RolloutRuntimePlan.for_replica(runtime, RolloutMode.HYBRID, inherited_runtime_env={key: "conflict"})
    plan = RolloutRuntimePlan.for_replica(runtime, RolloutMode.STANDALONE, inherited_runtime_env={})
    with pytest.raises(ValueError, match=f"runtime_env.{key}"):
        plan.server_runtime_env({key: "conflict"})


@pytest.mark.parametrize("path", ["", "python", "./python", "/bin/python -s", "/bin/$PYTHON", "/bin/python\n"])
def test_require_single_absolute_executable(path):
    with pytest.raises(ValueError, match="py_executable"):
        RolloutRuntimeConfig(py_executable=path)


def test_keep_venv_symlink_and_defer_node_local_checks(tmp_path):
    target = tmp_path / "base-python"
    target.touch()
    executable = tmp_path / "venv-python"
    executable.symlink_to(target)
    assert RolloutRuntimeConfig(py_executable=str(executable)).py_executable == str(executable)
    remote_path = str(tmp_path / "only-on-rollout-node")
    assert RolloutRuntimeConfig(py_executable=remote_path).py_executable == remote_path
