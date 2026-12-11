# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn


@pytest.fixture
def trace_module():
    path = Path(__file__).parents[2] / "verl/utils/actor_memory_trace.py"
    spec = importlib.util.spec_from_file_location("actor_memory_trace_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Memory:
    def __init__(self):
        self.calls = []

    def _record_memory_history(self, **kwargs):
        self.calls.append(kwargs)

    def _snapshot(self):
        return {
            "segments": [
                {
                    "device": 0,
                    "address": 1000,
                    "total_size": 192,
                    "blocks": [
                        {
                            "address": 1000,
                            "size": 128,
                            "requested_size": 120,
                            "state": "active_allocated",
                            "frames": [],
                        },
                        {"address": 1128, "size": 64, "requested_size": 64, "state": "inactive", "frames": []},
                    ],
                }
            ],
            "device_traces": [[{"action": "alloc", "size": 120, "addr": 1000}]],
        }


class API:
    def __init__(self):
        self.memory = Memory()
        self.resets = 0
        self.syncs = 0

    def memory_allocated(self):
        return 128

    def memory_reserved(self):
        return 192

    def max_memory_allocated(self):
        return 144

    def max_memory_reserved(self):
        return 192

    def current_device(self):
        return 0

    def memory_stats(self):
        return {"allocated_bytes.all.current": 128}

    def mem_get_info(self):
        return 1024, 2048

    def reset_peak_memory_stats(self):
        self.resets += 1

    def synchronize(self):
        self.syncs += 1


class Engine:
    def __init__(self):
        self.module = nn.Module()
        self.module.language_model = nn.Module()
        self.module.language_model.lm_head = nn.Linear(4, 2)
        self.optimizer = torch.optim.Adam(self.module.parameters(), lr=0.01)
        self.engine_config = SimpleNamespace(forward_only=False)
        self.model_config = SimpleNamespace(model_type="language_model")


def test_inventory_deduplicates_storage_and_does_not_hold_tensor_values(trace_module):
    engine = Engine()
    p = engine.module.language_model.lm_head.weight
    engine.module.register_buffer("shared_weight_view", p.detach().view(-1))
    report = trace_module.inventory_engines(engine)
    rows = report["tensors"]
    parameter = next(r for r in rows if r["name"] == "language_model.lm_head.weight")
    alias = next(r for r in rows if r["name"] == "shared_weight_view")
    assert parameter["storage_address"] == alias["storage_address"]
    assert report["unique_known_storage_bytes_by_device"]["cpu"] == sum(
        p.untyped_storage().nbytes() for p in engine.module.parameters()
    )
    assert all(not isinstance(value, torch.Tensor) for r in rows for value in r.values())


def test_allocation_ownership_counts_shared_blocks_once(trace_module):
    rows = [
        {
            "device": "npu:0",
            "storage_address": 1000,
            "data_address": 1000,
            "storage_bytes": 128,
            "name": "weight",
            "role": "actor",
            "kind": "parameter",
        },
        {
            "device": "npu:0",
            "storage_address": 1000,
            "data_address": 1024,
            "storage_bytes": 128,
            "name": "view",
            "role": "actor",
            "kind": "parameter",
        },
    ]
    report = trace_module.allocation_ownership(Memory()._snapshot(), {"tensors": rows})
    assert sum(report["bytes_by_block_ownership"].values()) == 192
    assert report["bytes_by_block_ownership"]["device0/active_allocated/actor/parameter"] == 128
    assert len(report["blocks"][0]["owners"]) == 2


def test_detailed_capture_writes_native_pickle_inventory_and_restores_hooks(trace_module, tmp_path):
    engine, api = Engine(), API()
    layer = engine.module.language_model.lm_head
    original_pre = len(layer._forward_pre_hooks)
    with trace_module.ActorMemoryTrace(engine, tmp_path, 1, True, api=api) as trace:
        x = torch.randn(3, 4)
        trace.mark("before_forward", data={"input": x})
        loss = layer(x).square().mean()
        trace.mark("after_forward")
        trace.phase = "backward"
        loss.backward()
        trace.mark("after_backward")
        engine.optimizer.step()
        trace.mark("after_optimizer")
    assert engine._actor_memory_trace is None
    assert len(layer._forward_pre_hooks) == original_pre
    assert api.memory.calls[0]["enabled"] == "all"
    assert api.memory.calls[-1]["enabled"] is None
    assert api.syncs == 0
    files = list(tmp_path.rglob("*.pickle"))
    assert len(files) == 6
    for path in files:
        with path.open("rb") as f:
            snapshot = pickle.load(f)
        assert set(snapshot) == {"segments", "device_traces"}
    summary = json.loads(next(tmp_path.rglob("summary.json")).read_text())
    assert summary["capture_error"] is None
    assert summary["capture_errors"] == []
    events = next(tmp_path.rglob("events.jsonl")).read_text()
    assert "module_pre_first" in events and "module_post_last" in events


def test_light_capture_has_counters_without_history_or_snapshots(trace_module, tmp_path):
    api = API()
    with trace_module.ActorMemoryTrace(Engine(), tmp_path, 2, False, api=api) as trace:
        trace.mark("after_forward")
    assert not list(tmp_path.rglob("*.pickle"))
    assert api.memory.calls == []
    assert api.resets == 1
    assert list(tmp_path.rglob("summary.json"))


def test_training_exception_is_preserved_and_recording_stops(trace_module, tmp_path):
    engine, api = Engine(), API()
    with pytest.raises(ValueError, match="training failure"):
        with trace_module.ActorMemoryTrace(engine, tmp_path, 1, True, api=api):
            raise ValueError("training failure")
    assert api.memory.calls[-1]["enabled"] is None
    assert engine._actor_memory_trace is None
    summary = json.loads(next(tmp_path.rglob("summary.json")).read_text())
    assert summary["training_exception"] == "training failure"


def test_default_disabled_and_nested_capture_do_not_start_another_window(trace_module, monkeypatch, tmp_path):
    engine = Engine()
    monkeypatch.delenv("VERL_ACTOR_MEMORY_TRACE_DIR", raising=False)
    with trace_module.actor_memory_capture(engine):
        pass
    assert not hasattr(engine, "_actor_memory_update_count")
    monkeypatch.setenv("VERL_ACTOR_MEMORY_TRACE_DIR", str(tmp_path))
    first = trace_module.actor_memory_capture(engine)
    second = trace_module.actor_memory_capture(engine)
    assert first.detailed and not second.detailed
    engine._actor_memory_trace = first
    with trace_module.actor_memory_capture(engine):
        pass
    assert engine._actor_memory_update_count == 2
