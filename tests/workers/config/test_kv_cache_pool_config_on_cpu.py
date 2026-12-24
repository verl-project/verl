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
import pytest

from verl.workers.config import RolloutConfig
from verl.workers.config.kv_cache_pool import KVCachePoolConfig


def test_nested_dict_coercion():
    cfg = KVCachePoolConfig(
        mooncake_master={"auto_start": False, "address": "10.0.0.1:50051"},
        mooncake_store={"global_segment_size": "8GB"},
    )
    assert cfg.mooncake_master.address == "10.0.0.1:50051"
    assert cfg.mooncake_store.global_segment_size == "8GB"


def test_auto_start_conflicts_with_config_path():
    with pytest.raises(ValueError, match="config_path"):
        KVCachePoolConfig(
            enabled=True,
            mooncake_master={"auto_start": True},
            mooncake_store={"config_path": "/tmp/mooncake.json"},
        )


def test_auto_start_false_requires_address_or_config_path():
    with pytest.raises(ValueError, match="address"):
        KVCachePoolConfig(enabled=True, mooncake_master={"auto_start": False})


def test_auto_start_false_with_config_path_ok():
    KVCachePoolConfig(
        enabled=True,
        mooncake_master={"auto_start": False},
        mooncake_store={"config_path": "/tmp/mooncake.json"},
    )


@pytest.mark.parametrize("port", [-1, 65536])
def test_enabled_rejects_negative_master_port(port):
    with pytest.raises(ValueError, match="port"):
        KVCachePoolConfig(enabled=True, mooncake_master={"port": port})


@pytest.mark.parametrize("port", [0, 65535])
def test_enabled_allows_master_port_zero(port):
    KVCachePoolConfig(enabled=True, mooncake_master={"port": port})


def test_enabled_rejects_unknown_store_protocol():
    with pytest.raises(ValueError, match="protocol"):
        KVCachePoolConfig(enabled=True, mooncake_store={"protocol": "nvlink"})


def test_disabled_allows_negative_master_port():
    KVCachePoolConfig(enabled=False, mooncake_master={"port": -1})


def test_rollout_cache_pool_default_disabled():
    cfg = RolloutConfig(name="vllm")
    assert cfg.kv_cache_pool.enabled is False
    assert cfg.kv_cache_pool.kv_connector.save_decode_cache is True


def test_rollout_cache_pool_rejects_nixl_transfer():
    with pytest.raises(ValueError, match="mooncake"):
        RolloutConfig(
            name="vllm",
            disaggregation={"enabled": True, "transfer_backend": "nixl"},
            kv_cache_pool={"enabled": True},
        )


def test_rollout_cache_pool_rejects_sglang():
    with pytest.raises(ValueError, match="vllm"):
        RolloutConfig(
            name="sglang",
            disaggregation={"enabled": True, "transfer_backend": "mooncake"},
            kv_cache_pool={"enabled": True},
        )


def test_rollout_cache_pool_requires_prefix_caching():
    with pytest.raises(ValueError, match="enable_prefix_caching"):
        RolloutConfig(
            name="vllm",
            enable_prefix_caching=False,
            disaggregation={"enabled": True, "transfer_backend": "mooncake"},
            kv_cache_pool={"enabled": True},
        )


@pytest.mark.parametrize("key", ["kv_transfer_config", "kv-transfer-config"])
def test_rollout_cache_pool_rejects_user_kv_transfer_config(key):
    with pytest.raises(ValueError, match="engine_kwargs.vllm.kv_transfer_config conflicts with kv_cache_pool.enabled"):
        RolloutConfig(
            name="vllm",
            kv_cache_pool={"enabled": True},
            engine_kwargs={"vllm": {key: {"kv_connector": "MooncakeStoreConnector"}}},
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"engine_kwargs": {"vllm": {"enable_prefix_caching": False}}},
        {
            "disaggregation": {"enabled": True, "transfer_backend": "mooncake"},
            "engine_kwargs": {"vllm": {"enable_prefix_caching": False}},
        },
        {
            "disaggregation": {
                "enabled": True,
                "transfer_backend": "mooncake",
                "prefill_engine_kwargs": {"enable_prefix_caching": False},
            }
        },
        {
            "disaggregation": {
                "enabled": True,
                "transfer_backend": "mooncake",
                "decode_engine_kwargs": {"enable-prefix-caching": False},
            }
        },
    ],
)
def test_rollout_cache_pool_rejects_prefix_caching_override(overrides):
    with pytest.raises(ValueError, match="enable_prefix_caching"):
        RolloutConfig(name="vllm", kv_cache_pool={"enabled": True}, **overrides)


def test_rollout_cache_pool_rejects_extra_save_decode_cache_on_pd():
    with pytest.raises(ValueError, match="extra_config cannot set save_decode_cache"):
        RolloutConfig(
            name="vllm",
            disaggregation={"enabled": True, "transfer_backend": "mooncake"},
            kv_cache_pool={
                "enabled": True,
                "kv_connector": {"save_decode_cache": False},
                "extra_config": {"save_decode_cache": True},
            },
        )


def test_rollout_cache_pool_allows_missing_or_empty_kv_transfer_config():
    RolloutConfig(name="vllm", kv_cache_pool={"enabled": True}, engine_kwargs=None)
    RolloutConfig(name="vllm", kv_cache_pool={"enabled": True}, engine_kwargs={"vllm": {"kv_transfer_config": {}}})


def test_rollout_cache_pool_disabled_allows_user_kv_transfer_config():
    RolloutConfig(
        name="vllm",
        engine_kwargs={"vllm": {"kv_transfer_config": {"kv_connector": "MooncakeStoreConnector"}}},
    )
