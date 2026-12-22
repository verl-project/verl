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

"""Driver planning is explicitly enabled by the engine that runs the splitter."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.batch_plan import MICRO_PLAN_KEY, BatchPlanSpec, plan_micro_batches
from verl.workers.engine.base import BaseEngine, EngineRegistry
from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead, FSDPEngineWithValueHead
from verl.workers.engine.utils import prepare_micro_batches
from verl.workers.engine_workers import TrainingWorker


def test_external_engine_registered_under_megatron_defaults_to_legacy(monkeypatch):
    monkeypatch.setattr(EngineRegistry, "_engines", {})
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "cpu")
    monkeypatch.setenv("VERL_ENGINE_VENDOR", "custom")

    @EngineRegistry.register(model_type="external_model", backend="megatron", device="cpu", vendor="custom")
    class ExternalEngine(BaseEngine):
        def get_data_parallel_rank(self):
            return 0

    worker = TrainingWorker.__new__(TrainingWorker)
    worker.engine = EngineRegistry.get_engine_cls("external_model", "megatron")()
    worker.engine_config = SimpleNamespace(strategy="megatron", dynamic_context_parallel=False)
    reply = worker.get_batch_plan_spec()
    assert reply["dp_rank"] == 0 and reply["spec"] is None
    assert "ExternalEngine" in reply["reason"]


def test_subclass_of_builtin_must_opt_in_again():
    class CustomSplitter(FSDPEngineWithLMHead):
        def forward_backward_batch(self, data, loss_function, forward_only=False):
            return prepare_micro_batches(data, same_micro_num_in_dp=False)

    engine = CustomSplitter.__new__(CustomSplitter)
    assert engine.get_batch_plan_spec()[0] is None

    class CompatiblePlugin(FSDPEngineWithLMHead):
        _driver_batch_plan_builder = FSDPEngineWithLMHead._driver_batch_plan_builder

    engine = CompatiblePlugin.__new__(CompatiblePlugin)
    engine.engine_config = SimpleNamespace(use_dynamic_bsz=False, micro_batch_size_per_gpu=4)
    engine.ulysses_sequence_parallel_size = 1
    spec, reason = engine.get_batch_plan_spec()
    assert reason is None
    assert spec == BatchPlanSpec(use_dynamic_bsz=False, micro_batch_size=4)


@pytest.mark.parametrize("engine_cls", [FSDPEngineWithLMHead, FSDPEngineWithValueHead])
def test_fsdp_uses_the_requested_mode_budget(engine_cls):
    engine = engine_cls.__new__(engine_cls)
    engine.ulysses_sequence_parallel_size = 2
    engine.engine_config = SimpleNamespace(
        use_dynamic_bsz=True,
        max_token_len_per_gpu=32,
        infer_max_token_len_per_gpu=64,
    )
    assert engine.get_batch_plan_spec()[0].max_token_len == 64
    assert engine.get_batch_plan_spec(forward_only=True)[0].max_token_len == 128
    assert engine.engine_config.max_token_len_per_gpu == 32


@pytest.mark.parametrize("cp_size", [1, 2])
@pytest.mark.parametrize("forward_only", [False, True])
def test_turbo_driver_plan_matches_runtime_cp_size(cp_size, forward_only):
    config = SimpleNamespace(
        strategy="fsdp_turbo",
        use_dynamic_bsz=True,
        ulysses_sequence_parallel_size=1,
        max_token_len_per_gpu=32,
        infer_max_token_len_per_gpu=64,
        infer_micro_batch_size_per_gpu=None,
    )
    engine = FSDPTurboEngineWithLMHead.__new__(FSDPTurboEngineWithLMHead)
    engine.engine_config = config
    engine.ulysses_sequence_parallel_size = config.ulysses_sequence_parallel_size
    engine.model_config = SimpleNamespace(hf_config=SimpleNamespace())
    engine._parallel_state = SimpleNamespace(get_cp_group_size=lambda: cp_size, get_cp_group=lambda: None)
    if engine._is_cp_enabled():
        engine._process_cp_config()
    spec, reason = engine.get_batch_plan_spec(forward_only=forward_only)
    assert reason is None

    token_budget = config.infer_max_token_len_per_gpu if forward_only else config.max_token_len_per_gpu
    lengths = [token_budget * 3 // 4] * 2
    (indices,) = plan_micro_batches([lengths], spec)
    data = TensorDict({"row": torch.arange(len(lengths))}, batch_size=[len(lengths)])
    tu.assign_non_tensor(
        data, use_dynamic_bsz=True, max_token_len_per_gpu=token_budget, sp_size=engine.ulysses_sequence_parallel_size
    )
    tu.assign_non_tensor_data(data, MICRO_PLAN_KEY, {"spec": asdict(spec), "indices": indices})

    micro_batches, actual_indices = prepare_micro_batches(data)
    assert actual_indices == indices
    assert len(micro_batches) == 2 // cp_size
    assert config.ulysses_sequence_parallel_size == 1


@pytest.fixture
def megatron_engine(monkeypatch):
    backend = pytest.importorskip("verl.workers.engine.megatron.transformer_impl")
    monkeypatch.setattr(backend.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(backend.mpu, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(backend.mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(backend, "unwrap_model", lambda module: module)
    engine = backend.MegatronEngineWithLMHead.__new__(backend.MegatronEngineWithLMHead)
    engine.module = [SimpleNamespace(config=SimpleNamespace())]
    engine.tf_config = SimpleNamespace(microbatch_group_size_per_vp_stage=4)
    engine.engine_config = SimpleNamespace(
        use_dynamic_bsz=True,
        max_token_len_per_gpu=1024,
        infer_max_token_len_per_gpu=2048,
        dynamic_context_parallel=False,
        context_parallel_size=2,
        use_remove_padding=True,
        pad_to_length=True,
        pad_to_length_bucket=128,
        use_fused_kernels=False,
    )
    return engine


@pytest.mark.parametrize("contiguous", [False, True])
def test_megatron_cp_vpp_and_padding_constraints(contiguous, megatron_engine):
    # The unwrapped model config determines the real CP layout, not the TransformerConfig.
    megatron_engine.module[0].config.experimental_attention_variant = "dsv4_hybrid" if contiguous else None
    spec, reason = megatron_engine.get_batch_plan_spec()
    assert reason is None
    assert spec.max_token_len == 2048
    assert spec.num_batches_divided_by == 4
    assert spec.sequence_length_alignment == (8 if contiguous else 16)
    assert spec.batch_length_alignment == 128


@pytest.mark.parametrize("precision", [{"fp8": "hybrid"}, {"fp4": "e2m1"}])
def test_dynamic_quantized_megatron_publishes_constraints_but_keeps_worker_splitter(precision, megatron_engine):
    megatron_engine.engine_config.dynamic_context_parallel = True
    spec, reason = megatron_engine.get_batch_plan_spec()
    assert spec is None and "DCP" in reason
    megatron_engine.engine_config.dynamic_context_parallel = False
    vars(megatron_engine.tf_config).update(precision)
    for forward_only, capacity in [(False, 2048), (True, 4096)]:
        spec, reason = megatron_engine.get_batch_plan_spec(forward_only=forward_only)
        assert "low-precision" in reason
        assert spec.max_token_len == capacity
        assert spec.num_batches_divided_by == 4
        assert spec.sequence_length_alignment == 16
        assert spec.batch_length_alignment == 2048

    megatron_engine.engine_config.use_dynamic_bsz = False
    megatron_engine.engine_config.infer_micro_batch_size_per_gpu = 2
    spec, reason = megatron_engine.get_batch_plan_spec(forward_only=True)
    assert reason is None
    assert spec == BatchPlanSpec(use_dynamic_bsz=False, micro_batch_size=2, num_batches_divided_by=4)


def test_veomni_publishes_runtime_ulysses_size(monkeypatch):
    backend = pytest.importorskip("verl.workers.engine.veomni.transformer_impl")
    monkeypatch.setattr(backend.parallel_state, "get_parallel_state", lambda: SimpleNamespace(ulysses_size=4))
    for cls in (backend.VeOmniEngineWithLMHead, backend.VeOmniEngineWithValueHead):
        engine = cls.__new__(cls)
        engine.engine_config = SimpleNamespace(use_dynamic_bsz=True, max_token_len_per_gpu=32, ulysses_parallel_size=1)
        assert engine.get_batch_plan_spec()[0].max_token_len == 128
