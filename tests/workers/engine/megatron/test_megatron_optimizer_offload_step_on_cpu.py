# Copyright 2026 Individual Contributor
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
"""CPU unit tests for per-step optimizer state offloading in MegatronEngine."""

from __future__ import annotations

import importlib
import importlib.machinery
import sys
import types
from types import SimpleNamespace

import pytest


def _has_real_megatron_core() -> bool:
    try:
        import megatron.core.parallel_state as _mpu  # noqa: F401

        return hasattr(_mpu, "get_tensor_model_parallel_world_size")
    except Exception:
        return False


@pytest.fixture(scope="module")
def ti_mod():
    """Import ``verl.workers.engine.megatron.transformer_impl``, stubbing optional megatron packages on CPU-only CI."""
    saved_modules: dict[str, object] = {}
    _missing = object()

    def _ensure_stub(name: str, attrs: dict | None = None):
        existing = sys.modules.get(name, _missing)
        if existing is not _missing and existing is not None:
            return existing
        saved_modules.setdefault(name, existing)
        mod = types.ModuleType(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        if attrs:
            for k, v in attrs.items():
                setattr(mod, k, v)
        sys.modules[name] = mod
        return mod

    if not _has_real_megatron_core():
        mpu = _ensure_stub(
            "megatron.core.parallel_state",
            {
                "is_initialized": lambda: True,
                "get_data_parallel_rank": lambda: 0,
                "get_data_parallel_world_size": lambda **kw: 1,
                "get_data_parallel_group": lambda **kw: None,
                "get_model_parallel_group": lambda: None,
                "get_context_parallel_group": lambda: None,
                "get_context_parallel_rank": lambda: 0,
                "get_context_parallel_world_size": lambda: 1,
                "get_tensor_model_parallel_rank": lambda: 0,
                "get_tensor_model_parallel_world_size": lambda: 1,
                "get_tensor_model_parallel_group": lambda: None,
                "get_pipeline_model_parallel_rank": lambda: 0,
                "get_pipeline_model_parallel_world_size": lambda: 1,
                "get_expert_model_parallel_rank": lambda: 0,
                "get_expert_model_parallel_world_size": lambda: 1,
                "get_virtual_pipeline_model_parallel_world_size": lambda: None,
                "is_pipeline_last_stage": lambda **kw: True,
                "get_global_memory_buffer": lambda: SimpleNamespace(buffer={}),
            },
        )
        pkg_info = _ensure_stub("megatron.core.package_info", {"__version__": "0.17.1"})
        pp_sched = _ensure_stub(
            "megatron.core.pipeline_parallel.schedules", {"get_schedule_table": lambda *a, **kw: []}
        )
        pp = _ensure_stub(
            "megatron.core.pipeline_parallel",
            {"get_forward_backward_func": lambda: None, "schedules": pp_sched},
        )
        tp_mappings = _ensure_stub(
            "megatron.core.tensor_parallel.mappings",
            {
                "gather_from_sequence_parallel_region": lambda x, tensor_parallel_output_grad=True, group=None: x,
                "scatter_to_sequence_parallel_region": lambda x, group=None: x,
                "copy_to_tensor_model_parallel_region": lambda x, group=None: x,
                "gather_from_tensor_model_parallel_region": lambda x, group=None: x,
            },
        )
        tp_mod = _ensure_stub(
            "megatron.core.tensor_parallel",
            {
                "ColumnParallelLinear": object,
                "RowParallelLinear": object,
                "VocabParallelEmbedding": object,
                "mappings": tp_mappings,
                "gather_from_sequence_parallel_region": tp_mappings.gather_from_sequence_parallel_region,
                "scatter_to_sequence_parallel_region": tp_mappings.scatter_to_sequence_parallel_region,
                "copy_to_tensor_model_parallel_region": tp_mappings.copy_to_tensor_model_parallel_region,
            },
        )
        tp_rand = _ensure_stub(
            "megatron.core.tensor_parallel.random",
            {"get_cuda_rng_tracker": lambda: None, "model_parallel_cuda_manual_seed": lambda s: None},
        )
        tp_mod.random = tp_rand
        ddp_cls = type("DistributedDataParallel", (), {})
        ddp_mod = _ensure_stub(
            "megatron.core.distributed.distributed_data_parallel",
            {"DistributedDataParallel": ddp_cls},
        )
        dist_mod = _ensure_stub(
            "megatron.core.distributed",
            {
                "DistributedDataParallel": ddp_cls,
                "DistributedDataParallelConfig": type("DistributedDataParallelConfig", (), {}),
                "distributed_data_parallel": ddp_mod,
            },
        )
        dist_ckpt_map = _ensure_stub("megatron.core.dist_checkpointing.mapping", {"ShardedObject": object})
        dist_ckpt_fp = _ensure_stub(
            "megatron.core.dist_checkpointing.strategies.fully_parallel",
            {
                "FullyParallelLoadStrategyWrapper": object,
                "FullyParallelSaveStrategyWrapper": object,
            },
        )
        dist_ckpt_torch = _ensure_stub(
            "megatron.core.dist_checkpointing.strategies.torch",
            {
                "TorchDistLoadShardedStrategy": object,
                "TorchDistSaveShardedStrategy": object,
                "get_default_load_sharded_strategy": lambda *a, **kw: None,
                "get_default_save_sharded_strategy": lambda *a, **kw: None,
            },
        )
        dist_ckpt_strat = _ensure_stub(
            "megatron.core.dist_checkpointing.strategies",
            {"fully_parallel": dist_ckpt_fp, "torch": dist_ckpt_torch},
        )
        dist_ckpt = _ensure_stub(
            "megatron.core.dist_checkpointing",
            {"mapping": dist_ckpt_map, "strategies": dist_ckpt_strat},
        )
        opt_mod = _ensure_stub(
            "megatron.core.optimizer",
            {
                "ChainedOptimizer": type("ChainedOptimizer", (), {}),
                "OptimizerConfig": object,
                "get_megatron_optimizer": lambda *a, **kw: None,
            },
        )
        opt_sched = _ensure_stub(
            "megatron.core.optimizer_param_scheduler",
            {"OptimizerParamScheduler": object},
        )
        tf_module = _ensure_stub("megatron.core.transformer.module", {"Float16Module": type("Float16Module", (), {})})
        tf_cfg = _ensure_stub("megatron.core.transformer.transformer_config", {"TransformerConfig": object})
        tf_layer = _ensure_stub(
            "megatron.core.transformer.transformer_layer",
            {"get_transformer_layer_offset": lambda *a, **kw: 0},
        )
        tf_mtp = _ensure_stub(
            "megatron.core.transformer.multi_token_prediction",
            {
                "MTPLossAutoScaler": object,
                "MTPLossLoggingHelper": object,
                "roll_tensor": lambda x, shifts=-1, dims=-1, **kw: (x, 0),
            },
        )
        tf_enums = _ensure_stub(
            "megatron.core.transformer.enums",
            {
                "AttnBackend": SimpleNamespace(
                    flash="flash", fused="fused", unfused="unfused", local="local", auto="auto"
                )
            },
        )
        tf_moe_router = _ensure_stub("megatron.core.transformer.moe.router", {"TopKRouter": type("TopKRouter", (), {})})
        tf_moe = _ensure_stub("megatron.core.transformer.moe", {"router": tf_moe_router})
        tf_mod = _ensure_stub(
            "megatron.core.transformer",
            {
                "TransformerConfig": object,
                "MLATransformerConfig": object,
                "module": tf_module,
                "transformer_config": tf_cfg,
                "transformer_layer": tf_layer,
                "multi_token_prediction": tf_mtp,
                "enums": tf_enums,
                "moe": tf_moe,
            },
        )
        cfg_log = _ensure_stub(
            "megatron.core.config_logger",
            {"has_config_logger_enabled": lambda *a, **kw: False, "log_config_to_disk": lambda *a, **kw: None},
        )
        inf_ctx = _ensure_stub("megatron.core.inference.contexts", {"BaseInferenceContext": object})
        inf_mod = _ensure_stub("megatron.core.inference", {"contexts": inf_ctx})
        psc = _ensure_stub("megatron.core.packed_seq_params", {"PackedSeqParams": type("PackedSeqParams", (), {})})
        par_grid = _ensure_stub("megatron.core.hyper_comm_grid", {"HyperCommGrid": object})
        mcore_utils = _ensure_stub(
            "megatron.core.utils",
            {
                "get_model_config": lambda m: None,
                "get_attr_wrapped_model": lambda m, attr, **kw: getattr(m, attr, None),
                "deprecate_inference_params": lambda *a, **kw: None,
                "unwrap_model": lambda m: m,
            },
        )
        gpt_mod = _ensure_stub("megatron.core.models.gpt.gpt_model", {"GPTModel": type("GPTModel", (), {})})
        gpt_pkg = _ensure_stub("megatron.core.models.gpt", {"gpt_model": gpt_mod})
        models_pkg = _ensure_stub("megatron.core.models", {"gpt": gpt_pkg})
        mcore = _ensure_stub(
            "megatron.core",
            {
                "__version__": "0.17.1",
                "parallel_state": mpu,
                "mpu": mpu,
                "package_info": pkg_info,
                "pipeline_parallel": pp,
                "tensor_parallel": tp_mod,
                "distributed": dist_mod,
                "dist_checkpointing": dist_ckpt,
                "optimizer": opt_mod,
                "optimizer_param_scheduler": opt_sched,
                "transformer": tf_mod,
                "config_logger": cfg_log,
                "inference": inf_mod,
                "models": models_pkg,
                "packed_seq_params": psc,
                "hyper_comm_grid": par_grid,
                "utils": mcore_utils,
                "get_global_memory_buffer": mpu.get_global_memory_buffer,
            },
        )
        _ensure_stub("megatron", {"core": mcore})

    mod = importlib.import_module("verl.workers.engine.megatron.transformer_impl")
    try:
        yield mod
    finally:
        if saved_modules:
            from verl.workers.engine.base import EngineRegistry

            for model_map in EngineRegistry._engines.values():
                model_map.pop("megatron", None)
            for k in list(sys.modules):
                if k.startswith("verl.workers.engine.megatron"):
                    sys.modules.pop(k, None)
            for k, prev in reversed(list(saved_modules.items())):
                if prev is _missing:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = prev


class _DummyChunk:
    def __init__(self, events: list[str]):
        self._events = events
        self.training = False

    def train(self):
        self.training = True
        self._events.append("chunk.train")

    def eval(self):
        self.training = False
        self._events.append("chunk.eval")

    def zero_grad_buffer(self):
        self._events.append("chunk.zero_grad_buffer")


class _DummyOptimizer:
    def __init__(self, events: list[str], *, fail: bool = False):
        self._events = events
        self._fail = fail

    def zero_grad(self):
        self._events.append("opt.zero_grad")

    def step(self):
        self._events.append("opt.step")
        if self._fail:
            raise RuntimeError("simulated optimizer failure")
        return True, 1.25, 0


def _make_stub_engine(
    ti_mod,
    monkeypatch,
    *,
    param_offload: bool,
    optimizer_offload: bool,
    optimizer_offload_step: bool,
    fail_step: bool = False,
):
    events: list[str] = []

    monkeypatch.setattr(ti_mod, "get_device_name", lambda: "cuda")
    monkeypatch.setattr(
        ti_mod,
        "get_torch_device",
        lambda: SimpleNamespace(
            empty_cache=lambda: events.append("device.empty_cache"),
            synchronize=lambda: events.append("device.synchronize"),
        ),
    )
    import verl.workers.engine.base as base_mod

    monkeypatch.setattr(base_mod, "get_device_name", lambda: "cuda")
    monkeypatch.setattr(
        ti_mod,
        "load_megatron_model_to_gpu",
        lambda mod, load_grad=True, **kw: events.append(f"load_model(grad={load_grad})"),
    )
    monkeypatch.setattr(ti_mod, "offload_megatron_model_to_cpu", lambda mod: events.append("offload_model"))
    monkeypatch.setattr(ti_mod, "load_megatron_optimizer", lambda opt: events.append("load_opt"))
    monkeypatch.setattr(ti_mod, "offload_megatron_optimizer", lambda opt: events.append("offload_opt"))

    engine = ti_mod.MegatronEngine.__new__(ti_mod.MegatronEngine)
    engine._is_offload_param = param_offload
    engine._is_offload_optimizer = optimizer_offload
    engine._is_offload_optimizer_step = optimizer_offload_step
    engine._step_offload_train_ctx_depth = 0
    engine._distillation_use_topk_active = False
    engine.mode = None
    engine.module = [_DummyChunk(events)]
    engine.optimizer = _DummyOptimizer(events, fail=fail_step)
    return engine, events


def test_default_optimizer_offload_loads_on_context_entry(ti_mod, monkeypatch):
    engine, events = _make_stub_engine(
        ti_mod, monkeypatch, param_offload=True, optimizer_offload=True, optimizer_offload_step=False
    )

    with engine.train_mode():
        assert events == ["load_model(grad=True)", "load_opt", "chunk.train"]
        events.clear()
        grad_norm = engine.optimizer_step()
        assert grad_norm == 1.25
        assert events == ["opt.step"]
        events.clear()

    assert events == ["opt.zero_grad", "chunk.zero_grad_buffer", "offload_model", "offload_opt"]


def test_optimizer_offload_step_brackets_each_update_and_keeps_fwd_bwd_clear(ti_mod, monkeypatch):
    engine, events = _make_stub_engine(
        ti_mod, monkeypatch, param_offload=True, optimizer_offload=True, optimizer_offload_step=True
    )

    with engine.train_mode():
        # Optimizer state must NOT be loaded onto the device before forward/backward runs.
        assert events == ["load_model(grad=True)", "chunk.train"]
        assert engine._step_offload_train_ctx_depth == 1

        # Mini-batch 1 update (nested manual context must inherit outer automatic step-offload policy)
        events.clear()
        with engine.train_mode(disable_auto_offload=True):
            assert engine.optimizer_step() == 1.25
        assert events[:6] == [
            "chunk.train",
            "device.empty_cache",
            "load_opt",
            "opt.step",
            "offload_opt",
            "device.synchronize",
        ]

        # Mini-batch 2 update also brackets optimizer load/offload cleanly
        events.clear()
        assert engine.optimizer_step() == 1.25
        assert events == [
            "device.empty_cache",
            "load_opt",
            "opt.step",
            "offload_opt",
            "device.synchronize",
            "device.empty_cache",
        ]
        events.clear()

    assert engine._step_offload_train_ctx_depth == 0
    assert events == ["opt.zero_grad", "chunk.zero_grad_buffer", "offload_model", "offload_opt"]


def test_optimizer_offload_step_respects_caller_managed_disable_auto_offload(ti_mod, monkeypatch):
    engine, events = _make_stub_engine(
        ti_mod, monkeypatch, param_offload=True, optimizer_offload=True, optimizer_offload_step=True
    )

    # Explicit manual to() + disable_auto_offload=True leaves residency under caller control.
    engine.to("cuda", model=True, optimizer=True, grad=True)
    assert events == ["load_model(grad=True)", "load_opt"]
    events.clear()

    with engine.train_mode(disable_auto_offload=True):
        assert engine._step_offload_train_ctx_depth == 0
        assert engine.optimizer_step() == 1.25

    assert events == ["chunk.train", "opt.step", "opt.zero_grad", "chunk.zero_grad_buffer"]


def test_optimizer_offload_step_offloads_in_finally_on_step_exception(ti_mod, monkeypatch):
    engine, events = _make_stub_engine(
        ti_mod, monkeypatch, param_offload=False, optimizer_offload=True, optimizer_offload_step=True, fail_step=True
    )

    with pytest.raises(RuntimeError, match="simulated optimizer failure"):
        with engine.train_mode():
            assert "load_opt" not in events
            engine.optimizer_step()

    assert engine._step_offload_train_ctx_depth == 0
    assert "load_opt" in events
    assert events.index("offload_opt") > events.index("opt.step")


def test_optimizer_offload_step_offloads_in_finally_on_load_exception(ti_mod, monkeypatch):
    engine, events = _make_stub_engine(
        ti_mod, monkeypatch, param_offload=False, optimizer_offload=True, optimizer_offload_step=True
    )

    def _failing_load_opt(_opt):
        events.append("partial_load_opt")
        raise RuntimeError("simulated OOM midway through optimizer load")

    monkeypatch.setattr(ti_mod, "load_megatron_optimizer", _failing_load_opt)

    with pytest.raises(RuntimeError, match="simulated OOM midway through optimizer load"):
        with engine.train_mode():
            engine.optimizer_step()

    assert "partial_load_opt" in events
    assert "opt.step" not in events
    assert events.index("offload_opt") > events.index("partial_load_opt")
