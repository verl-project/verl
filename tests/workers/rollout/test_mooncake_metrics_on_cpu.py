# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""CPU unit tests for Mooncake Store registration & RDMA bandwidth telemetry."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

from verl.workers.rollout.vllm.mooncake_metrics import (
    _InstrumentedMooncakeStore,
    _MooncakeStoreTracker,
    aggregate_mooncake_metrics,
    is_mooncake_store_enabled,
)


class _FakeMooncakeStore:
    def setup(
        self,
        local_hostname,
        metadata_server,
        global_segment_size,
        local_buffer_size,
        protocol,
        device_name,
        master_server_address,
    ):
        time.sleep(0.01)
        return 0

    def register_buffer(self, buffer, size):
        time.sleep(0.005)
        return 0

    def unregister_buffer(self, buffer):
        time.sleep(0.002)
        return 0

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, replicate_config=None):
        time.sleep(0.01)
        # First key succeeds, second fails
        return [0 if i == 0 else -200 for i in range(len(keys))]

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        time.sleep(0.01)
        return [sum(s) for s in sizes]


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


def test_instrumented_store_lifecycle_and_bandwidth(tmp_path):
    tracker = _MooncakeStoreTracker()
    store = _InstrumentedMooncakeStore(_FakeMooncakeStore(), tracker)

    # 1. Init CPU pinned registration
    assert store.setup("host", "P2PHANDSHAKE", 0, 512 * 1024 * 1024, "rdma", "mlx5_bond_3", "[::1]:50051") == 0

    # 2. Init GPU KV registration (2 segments)
    assert store.register_buffer(0x1000, 10 * 1024**3) == 0
    assert store.register_buffer(0x2000, 10 * 1024**3) == 0

    init_snap = tracker.snapshot(reset_step_counters=False)
    assert init_snap["init_cpu_pinned_reg_s"] > 0.005
    assert init_snap["init_cpu_local_buffer_bytes"] == 512 * 1024 * 1024
    assert init_snap["init_gpu_kv_reg_s"] > 0.005
    assert init_snap["init_gpu_kv_reg_bytes"] == 20 * 1024**3
    assert init_snap["init_gpu_kv_reg_segments"] == 2
    assert init_snap["wakeup_reg_cycles"] == 0

    # 3. Rollout batch_put & batch_get RDMA transfers
    put_res = store.batch_put_from_multi_buffers(
        ["k1", "k2"],
        [[0x1000], [0x2000]],
        [[100_000_000], [50_000_000]],
    )
    assert put_res == [0, -200]
    get_res = store.batch_get_into_multi_buffers(
        ["k1", "k2"],
        [[0x1000], [0x2000]],
        [[100_000_000], [100_000_000]],
    )
    assert get_res == [100_000_000, 100_000_000]

    # 4. Sleep (unregister) -> Train -> Wake-up (re-register GPU KV)
    assert store.unregister_buffer(0x1000) == 0
    assert store.unregister_buffer(0x2000) == 0
    assert store.register_buffer(0x1000, 10 * 1024**3) == 0
    assert store.register_buffer(0x2000, 10 * 1024**3) == 0

    step1_snap = tracker.snapshot(reset_step_counters=True)
    assert step1_snap["wakeup_reg_cycles"] == 1
    assert step1_snap["last_wakeup_gpu_kv_reg_s"] > 0.005
    assert step1_snap["last_wakeup_gpu_kv_reg_bytes"] == 20 * 1024**3
    assert step1_snap["last_sleep_gpu_kv_dereg_s"] > 0.002
    assert step1_snap["put_ok_keys"] == 1
    assert step1_snap["put_failed_keys"] == 1
    assert step1_snap["put_bytes"] == 100_000_000
    assert step1_snap["get_ok_keys"] == 2
    assert step1_snap["get_bytes"] == 200_000_000

    # Step counters reset cleanly after snapshot(reset_step_counters=True)
    after_reset = tracker.snapshot(reset_step_counters=False)
    assert after_reset["put_calls"] == 0
    assert after_reset["get_calls"] == 0
    assert after_reset["init_gpu_kv_reg_bytes"] == 20 * 1024**3

    # 5. Aggregate with daemon init JSON
    daemon_json = tmp_path / "daemon_metrics.json"
    daemon_json.write_text(
        json.dumps(
            {
                "daemons": [
                    {"host": "n0", "numa": 0, "reg_s": 1.2, "segment_bytes": 32 * 1024**3},
                    {"host": "n0", "numa": 1, "reg_s": 1.4, "segment_bytes": 32 * 1024**3},
                ]
            }
        )
    )
    import os

    os.environ["MOONCAKE_DAEMON_METRICS_FILE"] = str(daemon_json)
    try:
        agg = aggregate_mooncake_metrics(
            [{"replica_rank": 0, "wakeup_kv_cache_wall_s": 0.25, "workers": [step1_snap]}],
            include_init=True,
            include_daemon_init=True,
        )
    finally:
        os.environ.pop("MOONCAKE_DAEMON_METRICS_FILE", None)

    import pytest

    assert agg["mooncake/init/daemon_cpu_pinned_reg_s_max"] == pytest.approx(1.4)
    assert agg["mooncake/init/daemon_cpu_pinned_reg_s_mean"] == pytest.approx(1.3)
    assert agg["mooncake/init/cpu_pinned_reg_s_max"] > 0
    assert agg["mooncake/init/gpu_kv_reg_s_max"] > 0
    assert agg["mooncake/step/wakeup_gpu_kv_reg_s_max"] > 0
    assert agg["mooncake/step/wakeup_kv_cache_wall_s_max"] == 0.25
    assert agg["mooncake/rdma/put_bw_gbps_per_worker_mean"] > 0
    assert agg["mooncake/rdma/get_bw_gbps_per_worker_mean"] > 0
    assert agg["mooncake/rdma/put_total_gb"] == 0.1
    assert agg["mooncake/rdma/get_total_gb"] == 0.2
