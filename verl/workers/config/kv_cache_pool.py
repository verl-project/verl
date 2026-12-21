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

from dataclasses import dataclass, field
from typing import Any, Optional

from verl.base_config import BaseConfig

__all__ = [
    "KVCachePoolConfig",
    "MooncakeMasterConfig",
    "MooncakeStoreConfig",
    "KVConnectorConfig",
]


def _coerce(value, cls):
    if isinstance(value, cls):
        return value
    return cls(**dict(value))


@dataclass
class MooncakeMasterConfig(BaseConfig):
    """Mooncake master lifecycle settings for the job-level KV cache pool."""

    auto_start: bool = True
    address: Optional[str] = None
    port: Optional[int] = None
    eviction_high_watermark_ratio: Optional[float] = 0.9
    eviction_ratio: Optional[float] = 0.1
    default_kv_lease_ttl: Optional[int] = 60000
    client_ttl: Optional[int] = 120
    log_output: bool = False


@dataclass
class MooncakeStoreConfig(BaseConfig):
    """Mooncake store JSON settings for the job-level KV cache pool."""

    config_path: Optional[str] = None
    protocol: Optional[str] = None
    global_segment_size: str = "4GB"
    local_buffer_size: str = "4GB"
    device_name: str = ""


@dataclass
class KVConnectorConfig(BaseConfig):
    """Store sub-connector extra_config fields for MultiConnector."""

    load_async: Optional[bool] = None
    save_decode_cache: bool = True


@dataclass
class KVCachePoolConfig(BaseConfig):
    """KV cache pool knobs for vLLM PD MultiConnector and non-PD Store."""

    enabled: bool = False
    extra_config: dict[str, Any] = field(default_factory=dict)
    mooncake_master: MooncakeMasterConfig = field(default_factory=MooncakeMasterConfig)
    mooncake_store: MooncakeStoreConfig = field(default_factory=MooncakeStoreConfig)
    kv_connector: KVConnectorConfig = field(default_factory=KVConnectorConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "mooncake_master", _coerce(self.mooncake_master, MooncakeMasterConfig))
        object.__setattr__(self, "mooncake_store", _coerce(self.mooncake_store, MooncakeStoreConfig))
        object.__setattr__(self, "kv_connector", _coerce(self.kv_connector, KVConnectorConfig))
        if not self.enabled:
            return
        if self.mooncake_master.auto_start and self.mooncake_store.config_path:
            raise ValueError(
                "kv_cache_pool.mooncake_master.auto_start=True is incompatible with mooncake_store.config_path"
            )
        if (
            not self.mooncake_master.auto_start
            and not self.mooncake_master.address
            and not self.mooncake_store.config_path
        ):
            raise ValueError(
                "kv_cache_pool.mooncake_master.auto_start=False requires mooncake_master.address "
                "or mooncake_store.config_path"
            )
        if self.mooncake_master.port is not None and (
            not isinstance(self.mooncake_master.port, int)
            or isinstance(self.mooncake_master.port, bool)
            or not 0 <= self.mooncake_master.port <= 65535
        ):
            raise ValueError(
                f"kv_cache_pool.mooncake_master.port={self.mooncake_master.port!r} "
                "must be None, 0 (auto), or an integer port in 1..65535"
            )
        protocol = self.mooncake_store.protocol
        if protocol is not None and protocol not in ("rdma", "tcp"):
            raise ValueError(
                f"kv_cache_pool.mooncake_store.protocol={protocol!r} must be null, 'rdma', or 'tcp'"
            )
