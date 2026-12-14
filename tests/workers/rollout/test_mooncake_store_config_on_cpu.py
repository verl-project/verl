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
"""CPU unit tests for MooncakeStoreConnector rollout config, YAML preset, and Ray runtime_env forwarding."""

import json
import os
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.workers.config import RolloutConfig
from verl.workers.config.rollout import is_mooncake_store_enabled, normalize_mooncake_ipv6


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


def test_kv_offload_mooncake_hydra_preset():
    config_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../verl/trainer/config"))
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        default = compose(config_name="ppo_trainer", overrides=["actor_rollout_ref.rollout.name=vllm"])
        cfg = compose(config_name="ppo_trainer", overrides=["+kv_offload=mooncake"])
    assert not is_mooncake_store_enabled(default.actor_rollout_ref.rollout.engine_kwargs)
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
    env_vars = cfg.ray_kwargs.ray_init.runtime_env.env_vars
    assert env_vars.PYTHONHASHSEED == "0"
    assert env_vars.MC_ENABLE_DEST_DEVICE_AFFINITY == "1"


def test_ppo_ray_runtime_env_forwards_mooncake_vars(monkeypatch):
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", "/tmp/mooncake_config.json")
    monkeypatch.setenv("MC_MTU", "4096")
    monkeypatch.setenv("VLLM_MOONCAKE_LOAD_RECV_THREADS", "2")
    private_keys = ("MOONCAKE_HOST_ID", "MC_TCP_BIND_ADDRESS", "MOONCAKE_REQUESTER_LOCAL_HOSTNAME", "MC_OTHER")
    for key in private_keys:
        monkeypatch.setenv(key, "driver-only")
    config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"name": "vllm", "engine_kwargs": _store()}}})
    env_vars = get_ppo_ray_runtime_env(config)["env_vars"]
    assert env_vars["MOONCAKE_CONFIG_PATH"] == "/tmp/mooncake_config.json"
    assert env_vars["MC_MTU"] == "4096"
    assert env_vars["VLLM_MOONCAKE_LOAD_RECV_THREADS"] == "2"
    assert set(private_keys).isdisjoint(env_vars)
    assert "MOONCAKE_CONFIG_PATH" not in get_ppo_ray_runtime_env()["env_vars"]
    config.actor_rollout_ref.rollout.name = "sglang"
    assert "MC_MTU" not in get_ppo_ray_runtime_env(config)["env_vars"]
    config.actor_rollout_ref.rollout.name = "vllm"
    config.actor_rollout_ref.rollout.engine_kwargs = {}
    assert "MOONCAKE_CONFIG_PATH" not in get_ppo_ray_runtime_env(config)["env_vars"]


@pytest.mark.parametrize("flag, expected", [("0", None), ("", None), ("false", None), ("1", "1"), ("True", "1")])
def test_store_ipv6_flag_in_ray_and_inherited_env(monkeypatch, flag, expected):
    monkeypatch.setenv("MC_USE_IPV6", flag)
    cfg = OmegaConf.create({"actor_rollout_ref": {"rollout": {"name": "vllm", "engine_kwargs": _store()}}})
    forwarded = get_ppo_ray_runtime_env(cfg)["env_vars"]
    assert forwarded.get("MC_USE_IPV6") == expected
    assert os.environ["MC_USE_IPV6"] == flag  # Forwarding must not mutate the driver.
    normalize_mooncake_ipv6(os.environ)
    assert os.environ.get("MC_USE_IPV6") == expected


def test_store_rejects_ambiguous_ipv6_flag():
    with pytest.raises(ValueError, match="MC_USE_IPV6"):
        normalize_mooncake_ipv6({"MC_USE_IPV6": "auto"})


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
