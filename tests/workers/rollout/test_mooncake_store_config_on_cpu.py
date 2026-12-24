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
"""Exercise the external Store recipe through the public cache-pool interface."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from verl.workers.config import RolloutConfig
from verl.workers.rollout.llm_server import LLMServerManager


def test_external_store_recipe():
    root = Path(__file__).resolve().parents[3]
    with initialize_config_dir(version_base=None, config_dir=str(root / "verl/trainer/config")):
        cfg = compose(
            config_name="ppo_trainer",
            overrides=[
                f"hydra.searchpath=[{(root / 'examples').as_uri()}]",
                "+kv_offload=mooncake_store",
                "actor_rollout_ref.rollout.kv_cache_pool.mooncake_store.config_path=/worker/store.json",
            ],
        )
    rollout = cfg.actor_rollout_ref.rollout
    assert rollout.external_kv_cache_invalidation == "salt"
    assert rollout.enable_prefix_caching and not rollout.disable_log_stats
    assert rollout.kv_cache_pool.enabled and not rollout.kv_cache_pool.mooncake_master.auto_start
    assert rollout.kv_cache_pool.mooncake_store.config_path == "/worker/store.json"
    assert not rollout.engine_kwargs.vllm.get("kv_transfer_config")
    assert "MOONCAKE_CONFIG_PATH" not in cfg.ray_kwargs.ray_init.runtime_env.env_vars


@pytest.mark.parametrize(
    "mode,replicas,dp,existing",
    [("colocate_async", 1, 1, False), ("sync", 2, 1, False), ("sync", 1, 2, False), ("sync", 1, 1, True)],
)
def test_shared_gpu_pool_requires_salt(monkeypatch, mode, replicas, dp, existing):
    from verl.utils.distributed import device

    manager = SimpleNamespace(
        config=OmegaConf.create({"trainer": {"v1": {"trainer_mode": mode}}}),
        _taken_ranks=lambda: {0} if existing else set(),
    )

    def check(platform, policy):
        monkeypatch.setattr(device, "get_device_name", lambda: platform)
        rollout = RolloutConfig(
            name="vllm", kv_cache_pool={"enabled": True}, data_parallel_size=dp, external_kv_cache_invalidation=policy
        )
        LLMServerManager._check_store_ownership(manager, rollout, replicas)

    check("npu", "reset")
    check("cuda", "salt")
    with pytest.raises(ValueError, match="requires external_kv_cache_invalidation='salt'"):
        check("cuda", "reset")
