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
"""CPU-only regression tests for Mooncake Store API telemetry."""

import json
import sys
from collections import UserDict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from verl.workers.rollout.vllm import mooncake_metrics as mc


def test_store_detection_requires_an_active_connector():
    transfer = {
        "kv_connector": "MultiConnector",
        "kv_connector_extra_config": {
            "connectors": [{"kv_connector": "MooncakeConnector"}, {"kv_connector": "MooncakeStoreConnector"}]
        },
    }
    assert mc.is_mooncake_store_enabled(OmegaConf.create({"vllm": {"kv-transfer-config": transfer}}))
    assert mc.is_mooncake_store_enabled(UserDict({"kv-transfer-config": json.dumps(transfer)}))
    assert mc.is_mooncake_store_enabled(SimpleNamespace(kv_transfer_config=SimpleNamespace(**transfer)))
    transfer["kv_connector_extra_config"]["connectors"].pop()
    assert not mc.is_mooncake_store_enabled({"kv_transfer_config": transfer})
    assert not mc.is_mooncake_store_enabled({"kv_transfer_config": '{"kv_connector":"MooncakeStoreConnector"'})
    assert not mc.is_mooncake_store_enabled(None)


def test_reset_consumes_step_timings_but_preserves_registration_phase():
    tracker = mc._MooncakeStoreTracker()
    tracker.record_register(1, 32)
    tracker.record_unregister(2)
    tracker.record_unregister(3)
    assert tracker.snapshot()["last_sleep_gpu_kv_dereg_s"] == 5

    # Wakeup may happen after the previous step's counters have been drained.
    tracker.record_register(4, 16)
    tracker.record_register(5, 16)
    peek = tracker.snapshot(reset_step_counters=False)
    assert peek == tracker.snapshot()
    assert peek["last_sleep_gpu_kv_dereg_s"] == 0
    assert peek["last_wakeup_gpu_kv_reg_s"] == 9
    assert peek["last_wakeup_gpu_kv_reg_bytes"] == 32
    assert peek["last_wakeup_gpu_kv_reg_segments"] == 2
    idle = tracker.snapshot()
    assert idle["init_gpu_kv_reg_bytes"] == 32
    assert idle["last_wakeup_gpu_kv_reg_segments"] == 0
    assert mc.aggregate_mooncake_metrics([{"workers": [idle]}], include_init=False) == {
        "rollout/telemetry/mooncake_worker_coverage": 1
    }
    tracker.record_unregister(1)
    tracker.record_register(2, 32)
    assert tracker.snapshot()["wakeup_reg_cycles"] == 2


@pytest.mark.parametrize("op,method", [("get", "batch_get_into"), ("put", "batch_put_from")])
@pytest.mark.parametrize("multi", [False, True])
def test_batch_exception_records_all_failed_keys_and_reraises(monkeypatch, op, method, multi):
    if multi:
        method += "_multi_buffers"
    error = RuntimeError("store unavailable")
    inner = SimpleNamespace(**{method: Mock(side_effect=error)})
    tracker = mc._MooncakeStoreTracker()
    call = getattr(mc._InstrumentedMooncakeStore(inner, tracker), method)
    monkeypatch.setattr(mc, "time", SimpleNamespace(perf_counter=Mock(side_effect=[1.0, 1.25])))
    with pytest.raises(RuntimeError) as exc:
        if multi:
            call(["a", "b"], [[1], [2]], [[10], [20]])
        else:
            call(keys=["a", "b"], addrs=[1, 2], sizes=[10, 20])
    assert exc.value is error
    snap = tracker.snapshot()
    assert snap[f"{op}_calls"] == 1
    assert snap[f"{op}_duration_s"] == 0.25
    assert snap[f"{op}_failed_keys"] == 2
    assert snap[f"{op}_ok_keys"] == snap[f"{op}_bytes"] == 0
    assert tracker.snapshot()[f"{op}_calls"] == 0


def test_batch_payload_counts_only_successes_and_checks_result_length():
    inner = SimpleNamespace(batch_get_into=Mock(return_value=[3, -1]), batch_put_from=Mock(return_value=[0]))
    tracker = mc._MooncakeStoreTracker()
    store = mc._InstrumentedMooncakeStore(inner, tracker)
    assert store.batch_get_into(["a", "b"], [1, 2], [20, 30]) == [3, -1]
    assert store.batch_put_from(["a", "b"], [1, 2], [20, 30]) == [0]
    snap = tracker.snapshot()
    assert snap["get_bytes"] == 3
    assert snap["get_failed_keys"] == 1
    assert snap["put_bytes"] == 0
    assert snap["put_failed_keys"] == 2


def test_hook_and_worker_merge(monkeypatch):
    module = SimpleNamespace(MooncakeDistributedStore=object)
    monkeypatch.setitem(sys.modules, "mooncake", SimpleNamespace(store=module))
    monkeypatch.setitem(sys.modules, "mooncake.store", module)
    monkeypatch.setattr(mc, "_HOOK_INSTALLED", False)
    monkeypatch.setattr(mc, "_TRACKERS", [])
    assert mc.collect_mooncake_worker_metrics() == {}
    assert mc.install_mooncake_telemetry_hooks()
    assert mc.install_mooncake_telemetry_hooks()
    for seconds in (1, 2):
        tracker = module.MooncakeDistributedStore()._tracker
        tracker.record_setup(seconds, 0, 100)
        tracker.record_unregister(1)
        tracker.record_register(2, 50)
        tracker.record_put(seconds, 1, 0, 1_000_000_000)
    snap = mc.collect_mooncake_worker_metrics(reset_step_counters=False)
    assert snap == mc.collect_mooncake_worker_metrics()
    assert snap["init_store_setup_s"] == 3
    assert snap["wakeup_reg_cycles"] == 1
    assert snap["last_wakeup_gpu_kv_reg_bytes"] == 100
    assert snap["put_calls"] == 2
    assert snap["put_duration_s"] == 3
    assert snap["put_call_gbps_max"] == 1
    idle = mc.collect_mooncake_worker_metrics()
    assert mc.aggregate_mooncake_metrics([{"workers": [idle]}], include_init=False) == {
        "rollout/telemetry/mooncake_worker_coverage": 1
    }


def test_api_gigabytes_per_second_weighted_by_all_call_time():
    a, b = mc._MooncakeStoreTracker(), mc._MooncakeStoreTracker()
    a.record_get(1, 1, 0, 4_000_000_000)
    a.record_get(1, 0, 2, 0)
    b.record_get(3, 1, 0, 1_000_000_000)
    result = mc.aggregate_mooncake_metrics([{"workers": [a.snapshot()]}, None, {"workers": [UserDict(b.snapshot())]}])
    assert result["mooncake/transfer/get_api_calls"] == 3
    assert result["mooncake/transfer/get_api_failed_keys"] == 2
    assert result["mooncake/transfer/get_api_ok_gb"] == 5
    assert result["mooncake/transfer/get_api_duration_s_total"] == 5
    assert result["mooncake/transfer/get_api_duration_weighted_GBps"] == 1
    assert result["mooncake/transfer/get_api_worker_max_GBps"] == 2
    assert result["mooncake/transfer/get_api_call_max_GBps"] == 4
    assert not any("cluster_agg" in key for key in result)


def test_setup_and_daemon_readiness_are_not_registration_times(monkeypatch, tmp_path):
    path = tmp_path / "daemons.json"
    path.write_text(json.dumps({"daemons": [{"ready_s": 0, "reg_s": 99}, {"reg_s": 4}]}))
    monkeypatch.setenv("MOONCAKE_DAEMON_METRICS_FILE", str(path))
    tracker = mc._MooncakeStoreTracker()
    tracker.record_setup(3, 0, 512)
    result = mc.aggregate_mooncake_metrics([{"workers": [tracker.snapshot()]}], include_daemon_init=True)
    assert result["mooncake/init/store_setup_s_max"] == 3
    assert result["mooncake/init/daemon_ready_s_mean"] == 2
    assert result["mooncake/init/daemon_ready_s_max"] == 4
    assert not any("pinned_reg" in key for key in result)
