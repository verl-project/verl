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

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from verl.workers.config.engine import FSDPEngineConfig
from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine


def test_dp_ref_yaml_defaults_preserve_layerwise_offload():
    fsdp_defaults = OmegaConf.load(Path("verl/trainer/config/engine/fsdp.yaml"))
    dp_ref = OmegaConf.load(Path("verl/trainer/config/ref/dp_ref.yaml"))

    merged = OmegaConf.merge({"fsdp_config": fsdp_defaults}, {"fsdp_config": dp_ref.fsdp_config})
    assert merged.fsdp_config.forward_only is True
    assert merged.fsdp_config.param_offload is True
    assert merged.fsdp_config.offload_policy is True


def _make_stub_engine(engine_config: FSDPEngineConfig) -> FSDPEngine:
    engine = object.__new__(FSDPEngine)
    engine.engine_config = engine_config
    engine.model_config = SimpleNamespace(lora_rank=0, enable_activation_offload=False)
    engine.device_mesh = None
    engine.ulysses_parallel_group = None
    engine.optimizer = None
    engine.mode = None
    engine._is_offload_param = engine_config.param_offload
    engine._is_offload_optimizer = engine_config.optimizer_offload
    engine._uses_fsdp1_cpu_offload = False
    engine._uses_fsdp2_cpu_offload_policy = False
    return engine


def _patch_fsdp_builders(monkeypatch):
    captured = {}

    class DummyFSDP:
        def __init__(self, module, **kwargs):
            captured["fsdp_kwargs"] = kwargs
            self.module = module

    def fake_apply_fsdp2(module, fsdp_kwargs, engine_config):
        captured["fsdp2_kwargs"] = fsdp_kwargs

    monkeypatch.setattr(transformer_impl, "FSDP", DummyFSDP)
    monkeypatch.setattr(transformer_impl, "apply_fsdp2", fake_apply_fsdp2)
    monkeypatch.setattr(transformer_impl, "fsdp2_load_full_state_dict", lambda *args, **kwargs: None)
    monkeypatch.setattr(transformer_impl, "get_fsdp_wrap_policy", lambda **kwargs: None)
    monkeypatch.setattr(transformer_impl, "get_sharding_strategy", lambda *args, **kwargs: "FULL_SHARD")
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: 0)
    monkeypatch.setattr(transformer_impl, "fsdp_version", lambda m: 2)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    return captured


@pytest.mark.parametrize(
    "strategy,forward_only,offload_policy,param_offload,expected_native,expected_stage",
    [
        # Layer-wise native FSDP1/FSDP2 CPU offload
        ("fsdp", True, True, True, True, False),
        ("fsdp2", True, True, True, True, False),
        # Stage-level offload: offloads in initialize()/eval_mode() instead of per-layer
        ("fsdp", True, False, True, False, True),
        ("fsdp2", True, False, True, False, True),
        # GPU-resident: neither native CPU offload nor stage-level offload
        ("fsdp", True, False, False, False, False),
        ("fsdp2", True, False, False, False, False),
        # FSDP1 training keeps CPUOffload disabled even when offload_policy=True
        ("fsdp", False, True, True, False, True),
    ],
)
def test_build_fsdp_module_respects_forward_only_offload_configs(
    monkeypatch, strategy, forward_only, offload_policy, param_offload, expected_native, expected_stage
):
    captured = _patch_fsdp_builders(monkeypatch)
    cfg = FSDPEngineConfig(
        strategy=strategy,
        forward_only=forward_only,
        offload_policy=offload_policy,
        param_offload=param_offload,
    )
    engine = _make_stub_engine(cfg)
    engine._build_fsdp_module(torch.nn.Linear(4, 4))

    if strategy == "fsdp":
        cpu_offload = captured["fsdp_kwargs"]["cpu_offload"]
        assert (cpu_offload is not None) is expected_native
        assert engine._uses_fsdp1_cpu_offload is expected_native
    else:
        fsdp2_offload = captured["fsdp2_kwargs"]["offload_policy"]
        assert (fsdp2_offload is not None) is expected_native
        assert engine._uses_fsdp2_cpu_offload_policy is expected_native

    assert engine.is_param_offload_enabled is expected_stage


def test_to_and_eval_mode_dispatch_for_forward_only_modes(monkeypatch):
    calls = []
    monkeypatch.setattr(transformer_impl, "get_device_name", lambda: "cuda")
    monkeypatch.setattr(transformer_impl, "load_fsdp_model_to_gpu", lambda m: calls.append("load"))
    monkeypatch.setattr(transformer_impl, "offload_fsdp_model_to_cpu", lambda m: calls.append("offload"))
    monkeypatch.setattr(transformer_impl, "get_ulysses_sequence_parallel_group", lambda: None)
    monkeypatch.setattr(transformer_impl, "set_ulysses_sequence_parallel_group", lambda g: None)

    # 1. Stage-level offload: eval_mode loads on enter and offloads on exit
    stage_engine = _make_stub_engine(
        FSDPEngineConfig(strategy="fsdp2", forward_only=True, offload_policy=False, param_offload=True)
    )
    stage_engine.module = SimpleNamespace(eval=lambda: None)
    with stage_engine.eval_mode():
        assert calls == ["load"]
    assert calls == ["load", "offload"]

    # 2. GPU-resident: eval_mode triggers zero transfers
    calls.clear()
    resident_engine = _make_stub_engine(
        FSDPEngineConfig(strategy="fsdp2", forward_only=True, offload_policy=False, param_offload=False)
    )
    resident_engine.module = SimpleNamespace(eval=lambda: None)
    with resident_engine.eval_mode():
        pass
    assert calls == []

    # 3. Native FSDP1/FSDP2 CPU offload: direct to() calls are no-ops
    for flag in ("_uses_fsdp1_cpu_offload", "_uses_fsdp2_cpu_offload_policy"):
        calls.clear()
        native_engine = _make_stub_engine(
            FSDPEngineConfig(strategy="fsdp2", forward_only=True, offload_policy=True, param_offload=False)
        )
        setattr(native_engine, flag, True)
        native_engine.to("cuda", model=True, optimizer=False, grad=False)
        native_engine.to("cpu", model=True, optimizer=False, grad=False)
        assert calls == []
