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
"""MooncakeStoreConnector configuration, example overrides and shared cache safety."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.workers.config import RolloutConfig
from verl.workers.config.rollout import is_mooncake_store_enabled


def _store(**extra):
    return {
        "vllm": {"kv_transfer_config": {"kv_connector": "MooncakeStoreConnector", "kv_connector_extra_config": extra}}
    }


def test_is_mooncake_store_enabled():
    assert is_mooncake_store_enabled({"kv_transfer_config": {"kv_connector": "MooncakeStoreConnector"}})
    assert is_mooncake_store_enabled({"vllm": {"kv_transfer_config": {"kv_connector": "MooncakeStoreConnector"}}})
    assert is_mooncake_store_enabled(
        {
            "kv_transfer_config": {
                "kv_connector": "MultiConnector",
                "kv_connector_extra_config": {
                    "connectors": [
                        {"kv_connector": "MooncakeConnector"},
                        {"kv_connector": "MooncakeStoreConnector"},
                    ]
                },
            }
        }
    )
    assert not is_mooncake_store_enabled({"kv_transfer_config": {"kv_connector": "MooncakeConnector"}})
    assert not is_mooncake_store_enabled(SimpleNamespace(kv_transfer_config=None))


def test_rollout_config_mooncake_store_salted_passthrough():
    kv_transfer_cfg = {
        "kv_connector": "MooncakeStoreConnector",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "recompute",
        "kv_connector_extra_config": {
            "save_decode_cache": True,
            "load_async": True,
            "lookup_async": True,
            "lookup_prefetch_limit": 64,
            "lookup_prefetch_ttl_s": 30.0,
            "lookup_timeout_s": 5.0,
        },
    }
    cfg = RolloutConfig(
        name="vllm",
        mode="async",
        external_kv_cache_invalidation="salt",
        engine_kwargs={"vllm": {"kv_transfer_config": json.dumps(kv_transfer_cfg)}},
    )
    assert cfg.external_kv_cache_invalidation == "salt"


def test_rollout_config_rejects_unsalted_connector_under_salt_mode():
    with pytest.raises(ValueError, match="external_kv_cache_invalidation='salt'"):
        RolloutConfig(
            name="vllm",
            mode="async",
            external_kv_cache_invalidation="salt",
            engine_kwargs={"vllm": {"kv_transfer_config": '{"kv_connector": "LMCacheConnectorV1"}'}},
        )


def _compose(*overrides):
    root = Path(__file__).resolve().parents[3]
    with initialize_config_dir(version_base=None, config_dir=str(root / "verl/trainer/config")):
        return compose(
            config_name="ppo_trainer", overrides=[f"hydra.searchpath=[{(root / 'examples').as_uri()}]", *overrides]
        )


def test_mooncake_example_is_opt_in():
    default = _compose("actor_rollout_ref.rollout.name=vllm")
    assert not is_mooncake_store_enabled(default.actor_rollout_ref.rollout.engine_kwargs)
    assert "MOONCAKE_CONFIG_PATH" not in default.ray_kwargs.ray_init.runtime_env.get("env_vars", {})
    cfg = _compose("+kv_offload=mooncake_store")
    rollout = cfg.actor_rollout_ref.rollout
    assert rollout.name == "vllm"
    assert rollout.enable_prefix_caching is True
    assert rollout.disable_log_stats is False
    assert rollout.external_kv_cache_invalidation == "salt"
    kv_cfg = rollout.engine_kwargs.vllm.kv_transfer_config
    assert kv_cfg.kv_connector == "MooncakeStoreConnector"
    assert kv_cfg.kv_role == "kv_both"
    assert kv_cfg.kv_load_failure_policy == "recompute"
    assert kv_cfg.kv_connector_extra_config.save_decode_cache is True
    assert kv_cfg.kv_connector_extra_config.load_async is True
    assert kv_cfg.kv_connector_extra_config.lookup_async is True
    assert kv_cfg.kv_connector_extra_config.lookup_prefetch_limit == 64
    assert kv_cfg.kv_connector_extra_config.lookup_prefetch_ttl_s == 30.0
    assert kv_cfg.kv_connector_extra_config.lookup_timeout_s == 5.0
    assert cfg.ray_kwargs.ray_init.runtime_env.env_vars == {
        "PYTHONHASHSEED": "0",
        "MOONCAKE_CONFIG_PATH": "/etc/mooncake/store.json",
        "MC_ENABLE_DEST_DEVICE_AFFINITY": "1",
    }


def test_mooncake_example_cli_overrides(monkeypatch):
    monkeypatch.setenv("MC_MTU", "4096")
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", "/driver/store.json")
    extra = "actor_rollout_ref.rollout.engine_kwargs.vllm.kv_transfer_config.kv_connector_extra_config"
    env = "ray_kwargs.ray_init.runtime_env.env_vars"
    cfg = _compose(
        "+kv_offload=mooncake_store",
        f"{extra}.lookup_timeout_s=10.0",
        f"{extra}.save_decode_cache=false",
        f"{extra}.lookup_prefetch_limit=0",
        f"~{extra}.lookup_prefetch_ttl_s",
        f"++{extra}.enable_lookup=true",
        f"{env}.MOONCAKE_CONFIG_PATH=/worker/store.json",
        f'++{env}.MC_USE_IPV6="1"',
        f'++{env}.MC_ENABLE_PARALLEL_REG_MR="1"',
    )
    assert OmegaConf.select(cfg, extra) == {
        "lookup_timeout_s": 10.0,
        "save_decode_cache": False,
        "lookup_prefetch_limit": 0,
        "enable_lookup": True,
        "load_async": True,
        "lookup_async": True,
    }
    env_vars = cfg.ray_kwargs.ray_init.runtime_env.env_vars
    assert env_vars.MOONCAKE_CONFIG_PATH == "/worker/store.json"
    assert env_vars.MC_USE_IPV6 == env_vars.MC_ENABLE_PARALLEL_REG_MR == "1"
    assert "MC_MTU" not in env_vars
    assert {"MC_MTU", "MOONCAKE_CONFIG_PATH"}.isdisjoint(get_ppo_ray_runtime_env(cfg)["env_vars"])


@pytest.mark.parametrize("policy", ["salt", "reset"])
def test_store_cannot_be_overwritten_by_pd(policy):
    with pytest.raises(ValueError, match="PD disaggregation"):
        RolloutConfig(
            name="vllm",
            disaggregation={"enabled": True},
            engine_kwargs=_store(),
            external_kv_cache_invalidation=policy,
        )


def test_store_rejects_incompatible_backend_and_sleep_pool():
    with pytest.raises(ValueError, match="requires rollout.name=vllm"):
        RolloutConfig(name="sglang", engine_kwargs=_store())
    with pytest.raises(ValueError, match="custom_mem_pool"):
        RolloutConfig(name="vllm", engine_kwargs=_store(custom_mem_pool="BAREX"))
    with pytest.raises(ValueError, match="salt"):
        RolloutConfig(name="vllm", nnodes=2, engine_kwargs=_store())


@pytest.mark.parametrize(("mode", "replicas", "dp"), [("colocate_async", 1, 1), ("sync", 2, 1), ("sync", 1, 2)])
def test_store_requires_salt_for_multiple_owners(mode, replicas, dp):
    from verl.workers.rollout.llm_server import LLMServerManager

    manager = SimpleNamespace(config=OmegaConf.create({"trainer": {"v1": {"trainer_mode": mode}}}), _reserved_ranks={})
    cfg = RolloutConfig(name="vllm", engine_kwargs=_store(), data_parallel_size=dp)
    with pytest.raises(ValueError, match="salt"):
        LLMServerManager._check_store_ownership(manager, cfg, replicas)
    cfg = RolloutConfig(
        name="vllm", engine_kwargs=_store(), data_parallel_size=dp, external_kv_cache_invalidation="salt"
    )
    LLMServerManager._check_store_ownership(manager, cfg, replicas)
