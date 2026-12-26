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

__all__ = ["DisaggregationConfig"]

_ALLOWED_BACKENDS = ("nixl", "mooncake", "ascend", "mori", "fake")
_ALLOWED_MOONCAKE_PROTOCOLS = ("nvlink", "local", "rdma", "tcp")
_ALLOWED_DEPLOYMENTS = ("replica", "separated")


@dataclass
class DisaggregationConfig(BaseConfig):
    """Prefill-Decode disaggregation knobs."""

    enabled: bool = False
    prefill_replicas: int = 1
    decode_replicas: int = 1
    decode_tensor_model_parallel_size: Optional[int] = None
    prefill_gpu_memory_utilization: Optional[float] = None
    decode_gpu_memory_utilization: Optional[float] = None
    prefill_engine_kwargs: dict[str, Any] = field(default_factory=dict)
    decode_engine_kwargs: dict[str, Any] = field(default_factory=dict)
    transfer_backend: str = "nixl"
    bootstrap_port: Optional[int] = None
    ib_device: Optional[str] = None
    mooncake_protocol: str = "nvlink"
    # replica: one replica holds every P and D engine on one node.
    # separated: each P / D engine is its own replica on its own cards.
    deployment: str = "replica"
    # Seconds a separated PD pool may take to quiesce before a weight update is refused.
    quiesce_timeout_s: float = 300.0
    # Whole-segment timeout in seconds for a client-orchestrated separated P -> D generation.
    request_timeout_s: float = 1800.0

    def __post_init__(self) -> None:
        if not self.enabled:
            return
        deployment = getattr(self, "deployment", "replica")
        if deployment not in _ALLOWED_DEPLOYMENTS:
            raise ValueError(f"disaggregation.deployment={deployment!r} not in {_ALLOWED_DEPLOYMENTS}")
        if getattr(self, "quiesce_timeout_s", 300.0) <= 0:
            raise ValueError("disaggregation.quiesce_timeout_s must be positive")
        if getattr(self, "request_timeout_s", 1800.0) <= 0:
            raise ValueError("disaggregation.request_timeout_s must be positive")
        if self.transfer_backend not in _ALLOWED_BACKENDS:
            raise ValueError(f"disaggregation.transfer_backend={self.transfer_backend!r} not in {_ALLOWED_BACKENDS}")
        if self.prefill_replicas < 1 or self.decode_replicas < 1:
            raise ValueError(
                f"disaggregation requires >=1 prefill and >=1 decode replica "
                f"(got prefill_replicas={self.prefill_replicas}, decode_replicas={self.decode_replicas})"
            )
        if self.decode_tensor_model_parallel_size is not None and self.decode_tensor_model_parallel_size < 1:
            raise ValueError("disaggregation.decode_tensor_model_parallel_size must be positive")
        for role in ("prefill", "decode"):
            utilization = getattr(self, f"{role}_gpu_memory_utilization")
            if utilization is not None and not 0 < utilization <= 1:
                raise ValueError(f"disaggregation.{role}_gpu_memory_utilization must be in (0, 1]")
            overrides = getattr(self, f"{role}_engine_kwargs")
            topology_keys = {
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "data_parallel_size_local",
                "data_parallel_start_rank",
                "kv_transfer_config",
                "worker_extension_cls",
            }
            conflicting = sorted(
                key for key, value in overrides.items() if value is not None and key.replace("-", "_") in topology_keys
            )
            if conflicting:
                raise ValueError(f"disaggregation.{role}_engine_kwargs cannot override PD topology: {conflicting}")
        if self.bootstrap_port is not None and not (0 < self.bootstrap_port < 65536):
            raise ValueError(f"bootstrap_port out of range: {self.bootstrap_port}")
        if self.transfer_backend == "mooncake" and self.mooncake_protocol not in _ALLOWED_MOONCAKE_PROTOCOLS:
            raise ValueError(
                f"disaggregation.mooncake_protocol={self.mooncake_protocol!r} not in {_ALLOWED_MOONCAKE_PROTOCOLS}"
            )

    def effective_decode_tp(self, prefill_tp: int) -> int:
        """Resolve decode TP (defaults to ``prefill_tp``). Test-only helper; runtime paths
        must inline this because OmegaConf/Ray serialization drops dataclass methods."""
        if self.decode_tensor_model_parallel_size is not None:
            return self.decode_tensor_model_parallel_size
        return prefill_tp
