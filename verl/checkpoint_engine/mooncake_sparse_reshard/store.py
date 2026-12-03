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
"""Explicit Mooncake client construction shared by trainer and rollout workers."""

from __future__ import annotations

import time
from typing import Any, Mapping


def create_store_and_transfer(options: Mapping[str, Any]):
    """Create one process-local Store client from public engine configuration."""

    from mooncake.store import MooncakeDistributedStore
    from mooncake.structured_object_store import MooncakeBundleTransfer

    config = dict(options)
    mode = str(config.pop("client_mode", "real"))
    retries = int(config.pop("max_retries", 10))
    retry_seconds = float(config.pop("retry_seconds", 2.0))
    if retries <= 0 or retry_seconds < 0:
        raise ValueError("Mooncake retry settings are invalid")
    if mode == "dummy":
        required = ("segment_size", "local_buffer_size", "real_client_addr")
        allowed = set(required)
    elif mode == "real":
        required = (
            "storage_host",
            "storage_port",
            "master_host",
            "master_port",
            "segment_size",
            "local_buffer_size",
        )
        allowed = {*required, "node_addr", "protocol", "interface"}
    else:
        raise ValueError("Mooncake client_mode must be 'real' or 'dummy'")
    missing = [name for name in required if name not in config]
    if missing:
        raise ValueError(f"Mooncake {mode} client options are missing: {missing}")
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"unknown Mooncake {mode} client options: {unknown}")

    status = None
    for attempt in range(retries):
        store = MooncakeDistributedStore()
        if mode == "dummy":
            status = store.setup_dummy(
                int(config["segment_size"]),
                int(config["local_buffer_size"]),
                str(config["real_client_addr"]),
            )
        else:
            node_addr = config.get("node_addr")
            if not node_addr:
                import ray

                node_addr = ray.util.get_node_ip_address().strip("[]")
            status = store.setup(
                str(node_addr),
                f"http://{config['storage_host']}:{int(config['storage_port'])}/metadata",
                int(config["segment_size"]),
                int(config["local_buffer_size"]),
                str(config.get("protocol", "rdma")),
                str(config.get("interface", "")),
                f"{config['master_host']}:{int(config['master_port'])}",
            )
        if status in (None, 0):
            return store, MooncakeBundleTransfer(store)
        if attempt + 1 < retries:
            time.sleep(retry_seconds)
    raise RuntimeError(f"Mooncake Store setup failed with status {status}")


__all__ = ["create_store_and_transfer"]
