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

import json
import os
from unittest.mock import patch

from omegaconf import OmegaConf
from ray._private.runtime_env.constants import RAY_JOB_CONFIG_JSON_ENV_VAR

from verl.single_controller.ray.base import TRAINING_WORKER_OMP_NUM_THREADS_ENV
from verl.trainer.constants_ppo import (
    BATCH_INVARIANT_ENV,
    NVTX_INJECTION_ENV,
    batch_invariant_requested,
    export_batch_invariant_env,
    get_ppo_ray_runtime_env,
)
from verl.utils.distributed.ray_utils import LOOP_WORKER_NODE_RESOURCE_ENV

_INHERITED = "/usr/local/cuda/lib64/libcupti.so"


def _config(tool):
    return OmegaConf.create({"global_profiler": {"tool": tool}})


def test_torch_profiling_overrides_inherited_nvtx_injection():
    """An image-level NVTX injection into libcupti steals the CUPTI slot Kineto needs."""
    with patch.dict(os.environ, {NVTX_INJECTION_ENV: _INHERITED}, clear=True):
        env_vars = get_ppo_ray_runtime_env(_config("torch"))["env_vars"]

    # Overridden rather than dropped, and non-empty so a startup hook using setdefault
    # cannot put libcupti back.
    assert env_vars[NVTX_INJECTION_ENV] not in ("", _INHERITED)


def test_other_tools_leave_nvtx_injection_untouched():
    with patch.dict(os.environ, {NVTX_INJECTION_ENV: _INHERITED}, clear=True):
        env_vars = get_ppo_ray_runtime_env(_config("nsys"))["env_vars"]

    assert NVTX_INJECTION_ENV not in env_vars


def test_nvtx_injection_override_can_be_opted_out():
    env = {NVTX_INJECTION_ENV: _INHERITED, "VERL_KEEP_NVTX_INJECTION": "1"}
    with patch.dict(os.environ, env, clear=True):
        env_vars = get_ppo_ray_runtime_env(_config("torch"))["env_vars"]

    assert NVTX_INJECTION_ENV not in env_vars


def test_omp_num_threads_default_goes_to_training_workers_only():
    """Every Ray worker reads the job-wide env, so the default must not be OMP_NUM_THREADS itself."""
    config = OmegaConf.create({"trainer": {"n_gpus_per_node": 8}})
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("verl.trainer.constants_ppo.available_physical_cores", return_value=64),
    ):
        env_vars = get_ppo_ray_runtime_env(config)["env_vars"]

    assert env_vars[TRAINING_WORKER_OMP_NUM_THREADS_ENV] == "8"
    assert "OMP_NUM_THREADS" not in env_vars


def test_inherited_omp_num_threads_is_not_overridden():
    with patch.dict(os.environ, {"OMP_NUM_THREADS": "3"}, clear=True):
        env_vars = get_ppo_ray_runtime_env(OmegaConf.create({"trainer": {"n_gpus_per_node": 8}}))["env_vars"]

    assert "OMP_NUM_THREADS" not in env_vars
    assert TRAINING_WORKER_OMP_NUM_THREADS_ENV not in env_vars


def test_batch_invariant_env_is_forwarded_to_workers():
    with patch.dict(os.environ, {}, clear=True):
        export_batch_invariant_env()
        env_vars = get_ppo_ray_runtime_env(_config(None))["env_vars"]

    for key, value in BATCH_INVARIANT_ENV.items():
        assert env_vars[key] == value
    assert env_vars["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    for key in ("NCCL_ALGO", "NCCL_PROTO", "NCCL_NTHREADS", "NCCL_MIN_NCHANNELS", "NCCL_P2P_NET_DISABLE"):
        assert key not in env_vars


def _trainer_config(actor=None, ref=None, critic=None):
    return OmegaConf.create(
        {
            "actor_rollout_ref": {"actor": {"fsdp_config": actor}, "ref": {"fsdp_config": ref}},
            "critic": {"fsdp": critic},
        }
    )


def test_batch_invariant_requested_by_any_fsdp_engine():
    off = {"batch_invariant": False}
    on = {"batch_invariant": True}

    assert batch_invariant_requested(_trainer_config(off, off, off)) is False
    assert batch_invariant_requested(_trainer_config(on, off, off)) is True
    assert batch_invariant_requested(_trainer_config(off, on, off)) is True
    assert batch_invariant_requested(_trainer_config(off, off, on)) is True
    assert batch_invariant_requested(_trainer_config(None, None, {})) is False


def test_loop_worker_node_resource_reaches_the_task_runner_only_when_set():
    with patch.dict(os.environ, {LOOP_WORKER_NODE_RESOURCE_ENV: "job_group"}, clear=True):
        assert get_ppo_ray_runtime_env(_config(None))["env_vars"][LOOP_WORKER_NODE_RESOURCE_ENV] == "job_group"
    with patch.dict(os.environ, {}, clear=True):
        assert LOOP_WORKER_NODE_RESOURCE_ENV not in get_ppo_ray_runtime_env(_config(None))["env_vars"]


def test_loop_worker_node_resource_from_the_ray_job_runtime_env_is_not_forwarded_again():
    job_config = json.dumps({"runtime_env": {"env_vars": {LOOP_WORKER_NODE_RESOURCE_ENV: "job_group"}}})
    env = {LOOP_WORKER_NODE_RESOURCE_ENV: "job_group", RAY_JOB_CONFIG_JSON_ENV_VAR: job_config}
    with patch.dict(os.environ, env, clear=True):
        assert LOOP_WORKER_NODE_RESOURCE_ENV not in get_ppo_ray_runtime_env(_config(None))["env_vars"]
