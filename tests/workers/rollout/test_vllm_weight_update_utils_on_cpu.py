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

import importlib.util
import sys
import types
from collections import namedtuple
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_weight_update_utils():
    module_path = _REPO_ROOT / "verl/workers/rollout/vllm/utils/weight_update_utils.py"
    spec = importlib.util.spec_from_file_location("weight_update_utils", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_model_patch():
    module_path = _REPO_ROOT / "verl/workers/rollout/vllm/patch/model_patch.py"
    spec = importlib.util.spec_from_file_location("model_patch", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_rocm_patch():
    module_path = _REPO_ROOT / "verl/workers/rollout/vllm/patch/rocm_patch.py"
    spec = importlib.util.spec_from_file_location("rocm_patch", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


_weight_update_utils = _load_weight_update_utils()
_model_patch = _load_model_patch()
_rocm_patch = _load_rocm_patch()
apply_buffer_updates = _weight_update_utils.apply_buffer_updates
split_buffer_updates = _weight_update_utils.split_buffer_updates


def _load_vllm_rollout_utils():
    """Load vllm/utils/vllm_utils.py with heavyweight deps stubbed.

    Injected ``sys.modules`` entries are restored afterwards so the fakes do not
    leak into other tests; the loaded module keeps working since it binds the
    names it needs at import time.
    """
    module_name = "verl.workers.rollout.vllm.utils.vllm_utils"
    module_path = _REPO_ROOT / "verl/workers/rollout/vllm/utils/vllm_utils.py"

    fake_outputs = types.ModuleType("vllm.outputs")

    class _FakeRequestOutput:
        pass

    fake_outputs.RequestOutput = _FakeRequestOutput
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.outputs = fake_outputs

    fake_vllm_rollout_pkg = types.ModuleType("verl.workers.rollout.vllm")
    fake_vllm_rollout_pkg.__path__ = [str(_REPO_ROOT / "verl/workers/rollout/vllm")]

    fake_vllm_rollout_patch_pkg = types.ModuleType("verl.workers.rollout.vllm.patch")
    fake_vllm_rollout_patch_pkg.__path__ = [str(_REPO_ROOT / "verl/workers/rollout/vllm/patch")]

    fake_vllm_rollout_utils_pkg = types.ModuleType("verl.workers.rollout.vllm.utils")
    fake_vllm_rollout_utils_pkg.__path__ = [str(_REPO_ROOT / "verl/workers/rollout/vllm/utils")]

    fake_vllm_lora = types.ModuleType("verl.workers.rollout.vllm.patch.lora_patch")

    class _FakeTensorLoRARequest:
        pass

    class _FakeVLLMHijack:
        @staticmethod
        def hijack():
            return None

    fake_vllm_lora.TensorLoRARequest = _FakeTensorLoRARequest
    fake_vllm_lora.VLLMHijack = _FakeVLLMHijack
    fake_vllm_lora.resolve_weight_name = lambda model, name, names: name

    fake_vllm_patch = types.ModuleType("verl.workers.rollout.vllm.patch.model_patch")
    fake_vllm_patch.patch_vllm_moe_model_weight_loader = lambda model: None
    fake_vllm_patch.monkey_patch_compute_logits = lambda *args, **kwargs: None
    fake_vllm_patch.drop_tied_alias_updates = _model_patch.drop_tied_alias_updates

    fake_vllm_quant_patch = types.ModuleType("verl.workers.rollout.vllm.patch.quant_patch")
    fake_vllm_quant_patch.apply_vllm_quant_patches = lambda: None
    fake_vllm_quant_patch.configure_fp8_ignored_layers_match_mode = lambda config: None
    fake_vllm_quant_patch.is_quantized_model = lambda config: False
    fake_vllm_quant_patch.reset_uncalibrated_kv_cache_scales = lambda model: None

    fake_rocm_patch = _rocm_patch

    fake_bucketed_transfer = types.ModuleType("verl.workers.rollout.vllm.utils.bucketed_weight_transfer")
    fake_bucketed_transfer.BucketedWeightReceiver = None

    # NOTE: deliberately do NOT stub verl.plugin.platform. It is lightweight and
    # imports fine on CPU. verl.utils.distributed.device binds `get_platform` at import time, so
    # a `lambda: None` stub gets baked into verl.utils.distributed.device during this window;
    # because only the keys in `fakes` below are restored, that fake would leak
    # process-wide and later tests would crash in get_device_name() with
    # "'NoneType' object has no attribute 'device_name'".

    fakes = {
        "vllm": fake_vllm,
        "vllm.outputs": fake_outputs,
        "verl.workers.rollout.vllm": fake_vllm_rollout_pkg,
        "verl.workers.rollout.vllm.patch": fake_vllm_rollout_patch_pkg,
        "verl.workers.rollout.vllm.patch.lora_patch": fake_vllm_lora,
        "verl.workers.rollout.vllm.patch.model_patch": fake_vllm_patch,
        "verl.workers.rollout.vllm.patch.quant_patch": fake_vllm_quant_patch,
        "verl.workers.rollout.vllm.patch.rocm_patch": fake_rocm_patch,
        "verl.workers.rollout.vllm.utils": fake_vllm_rollout_utils_pkg,
        "verl.workers.rollout.vllm.utils.bucketed_weight_transfer": fake_bucketed_transfer,
        "verl.workers.rollout.vllm.utils.weight_update_utils": _weight_update_utils,
    }

    saved = {name: sys.modules.get(name) for name in fakes}
    try:
        sys.modules.update(fakes)
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
    return module


_vllm_rollout_utils = _load_vllm_rollout_utils()
vLLMColocateWorkerExtension = _vllm_rollout_utils.vLLMColocateWorkerExtension


class _ToyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4, bias=False)
        self.register_buffer("e_score_correction_bias", torch.zeros(4, dtype=torch.float32))


class _ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_ToyBlock()])


class _FakeVllmConfig:
    def __init__(self, speculative_config=None):
        self.speculative_config = speculative_config
        self.quant_config = None


class _FakeModelRunner:
    def __init__(self, inner_model, speculative_config=None):
        self.model = inner_model
        self.vllm_config = _FakeVllmConfig(speculative_config=speculative_config)


def test_split_buffer_updates_routes_registered_buffers():
    model = _ToyModel()
    weights = [
        ("model.layers.0.linear.weight", torch.ones(4, 4, dtype=torch.float32)),
        ("model.layers.0.e_score_correction_bias", torch.arange(4, dtype=torch.float32)),
    ]

    param_updates, buffer_updates, named_buffers = split_buffer_updates(model, weights)

    assert [name for name, _ in param_updates] == ["model.layers.0.linear.weight"]
    assert [name for name, _ in buffer_updates] == ["model.layers.0.e_score_correction_bias"]
    assert "model.layers.0.e_score_correction_bias" in named_buffers


def test_apply_buffer_updates_copies_buffer_values():
    model = _ToyModel()
    updates = [("model.layers.0.e_score_correction_bias", torch.arange(4, dtype=torch.float32) + 1)]

    loaded = apply_buffer_updates(model, updates)

    assert loaded == 1
    torch.testing.assert_close(
        model.model.layers[0].e_score_correction_bias, torch.tensor([1, 2, 3, 4], dtype=torch.float32)
    )


def test_apply_buffer_updates_ignores_non_buffer_weights():
    model = _ToyModel()
    weights = [("model.layers.0.linear.weight", torch.ones(4, 4, dtype=torch.float32))]

    loaded = apply_buffer_updates(model, weights)

    assert loaded == 0
    assert torch.count_nonzero(model.model.layers[0].e_score_correction_bias) == 0


def test_vllm_update_weights_loads_params_and_buffers():
    model = _ToyModel()
    loaded_param_names = []
    apply_named_buffers = []

    def _fake_load_weights(weights):
        loaded_param_names.extend(name for name, _ in weights)

    model.load_weights = _fake_load_weights

    original_apply_buffer_updates = _vllm_rollout_utils.apply_buffer_updates

    def _spy_apply_buffer_updates(inner_model, buffer_updates, named_buffers=None):
        apply_named_buffers.append(named_buffers)
        return original_apply_buffer_updates(inner_model, buffer_updates, named_buffers=named_buffers)

    _vllm_rollout_utils.apply_buffer_updates = _spy_apply_buffer_updates

    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.model_runner = _FakeModelRunner(model)

    weights = [
        ("model.layers.0.linear.weight", torch.ones(4, 4, dtype=torch.float32)),
        ("model.layers.0.e_score_correction_bias", torch.arange(4, dtype=torch.float32) + 5),
    ]

    try:
        worker._update_weights(weights, peft_config=None, base_sync_done=False)
    finally:
        _vllm_rollout_utils.apply_buffer_updates = original_apply_buffer_updates

    assert loaded_param_names == ["model.layers.0.linear.weight"]
    assert apply_named_buffers and apply_named_buffers[0] is not None
    torch.testing.assert_close(
        model.model.layers[0].e_score_correction_bias, torch.tensor([5, 6, 7, 8], dtype=torch.float32)
    )


@pytest.mark.parametrize("owner_attr", ["drafter", "speculator"])
def test_vllm_update_weights_syncs_buffers_to_mtp_drafter(owner_attr):
    """MTP buffers must stay in sync with either the V1 or V2 draft-model owner."""
    main_model = _ToyModel()
    drafter_model = _ToyModel()
    main_model.load_weights = lambda weights: None
    drafter_model.load_weights = lambda weights: None

    class _SpecConfig:
        method = "mtp"
        draft_model_config = object()

    class _Drafter:
        def __init__(self, m):
            self.model = m

    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.model_runner = _FakeModelRunner(main_model, speculative_config=_SpecConfig())
    setattr(worker.model_runner, owner_attr, _Drafter(drafter_model))

    weights = [
        ("model.layers.0.linear.weight", torch.ones(4, 4, dtype=torch.float32)),
        ("model.layers.0.e_score_correction_bias", torch.arange(4, dtype=torch.float32) + 5),
    ]

    worker._update_weights(weights, peft_config=None, base_sync_done=False)

    expected = torch.tensor([5, 6, 7, 8], dtype=torch.float32)
    torch.testing.assert_close(main_model.model.layers[0].e_score_correction_bias, expected)
    torch.testing.assert_close(drafter_model.model.layers[0].e_score_correction_bias, expected)


@pytest.mark.parametrize("is_npu", [False, True])
@pytest.mark.parametrize("fail_receive", [False, True])
def test_bucketed_transfer_is_bracketed_by_vllm_reload(monkeypatch, fail_receive, is_npu):
    events = []
    _install_fake_reload(monkeypatch, events, is_npu=is_npu)

    class Receiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, on_bucket_received):
            on_bucket_received([], False)
            if fail_receive:
                raise RuntimeError("transfer failed")
            on_bucket_received([], True)

    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", Receiver)
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    worker.model_runner = _FakeModelRunner(_ToyModel())
    monkeypatch.setattr(worker, "_iter_all_models", lambda: [worker.model_runner.model])
    monkeypatch.setattr(worker, "_iter_all_models_with_config", lambda: [(worker.model_runner.model, None)])
    monkeypatch.setattr(worker, "_get_zmq_handle", lambda: "unused")
    monkeypatch.setattr(worker, "_update_weights", lambda *args, **kwargs: events.append("bucket"))

    if fail_receive:
        with pytest.raises(RuntimeError, match="transfer failed"):
            worker.update_weights_from_ipc()
        assert events == ["start_reload", "bucket"]
    else:
        worker.update_weights_from_ipc()
        assert events == ["start_reload", "bucket", "bucket", "finish_reload"]


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("scheme", ["compressed-tensors", "ascend"])
def test_ascend_resets_mxfp8_guard_before_each_reload(monkeypatch, direct, scheme):
    events = []
    _install_fake_reload(monkeypatch, events, is_npu=True, direct=direct)
    target, draft = _ToyModel(), _ToyModel()
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    worker.model_runner = _FakeModelRunner(target, types.SimpleNamespace(method="mtp", draft_model_config=object()))
    worker.model_runner.drafter = types.SimpleNamespace(model=draft)
    config = worker.model_runner.vllm_config
    config.model_config = object()
    config.quant_config = types.SimpleNamespace(get_name=lambda: scheme)

    @contextmanager
    def set_current_vllm_config(actual):
        assert actual is config
        events.append("enter")
        yield
        events.append("exit")

    def start_reload(model):
        assert model.model.layers[0].linear._mxfp8_transformed is False
        assert not hasattr(model, "_mxfp8_transformed")
        events.append(model)

    monkeypatch.setattr(sys.modules["vllm.config"], "set_current_vllm_config", set_current_vllm_config)
    monkeypatch.setattr(sys.modules["vllm.model_executor.model_loader.reload"], "start_reload", start_reload)
    for _ in range(2):
        events.clear()
        for model in (target, draft):
            model.model.layers[0].linear._mxfp8_transformed = True
        with worker._weight_reload_context() as copy_bucket_views:
            assert copy_bucket_views is not direct
            events.append("load")
        assert events == ["enter", target, draft, "load", "finish_reload", "finish_reload", "exit"]


def test_modelslim_restores_only_unloaded_rmsnorm_bias(monkeypatch):
    _install_fake_reload(monkeypatch, [], is_npu=True)

    class Norm(torch.nn.Module):
        def __init__(self, loaded=False):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.ones(4), requires_grad=False)
            self.bias_loaded = loaded

    class AscendRMSNorm(Norm):
        pass

    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.layernorm", types.SimpleNamespace(AscendRMSNorm=AscendRMSNorm))
    norms = torch.nn.ModuleList([AscendRMSNorm(), AscendRMSNorm(loaded=True), Norm()])
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    worker.model_runner = _FakeModelRunner(norms)
    worker.model_runner.vllm_config.model_config = object()
    worker.model_runner.vllm_config.quant_config = types.SimpleNamespace(get_name=lambda: "ascend")
    with worker._weight_reload_context():
        torch.testing.assert_close(norms[0].bias, torch.zeros(4))
        torch.testing.assert_close(norms[1].bias, torch.ones(4))
        torch.testing.assert_close(norms[2].bias, torch.ones(4))


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_ascend_mxfp4_reuses_packed_buffers(monkeypatch, direct, split):
    """Exercise both vLLM copy policies and Ascend's deregistered expert lists."""
    _install_fake_reload(monkeypatch, [], is_npu=True, direct=direct)
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    layer = torch.nn.Module()
    worker.model_runner = _FakeModelRunner(layer)
    worker.model_runner.vllm_config.model_config = object()
    worker.model_runner.vllm_config.quant_config = object()
    shapes = {"weight": (2, 4), "weight_scale": (2, 2)}
    layer._mxfp4_original_shapes = shapes

    def materialize(shape):
        return torch.nn.Parameter(torch.zeros(shape), requires_grad=False)

    def repack(module):
        assert not module._mxfp4_transformed
        module.weight.data = module.weight.data.clone().T
        module.weight_scale.data = module.weight_scale.data.clone()
        if split:
            for name in shapes:
                setattr(module, name + "_list", [v.clone() for v in getattr(module, name).unbind()])
                delattr(module, name)
        module._mxfp4_transformed = True

    method = layer.quant_method = types.SimpleNamespace(process_weights_after_loading=repack)
    layer._mxfp4_transformed = False
    for name, shape in shapes.items():
        setattr(layer, name, materialize(shape))
    repack(layer)
    original = {name: getattr(layer, name) for name in (["weight_list", "weight_scale_list"] if split else shapes)}

    def pointers():
        return [t.data_ptr() for value in original.values() for t in (value if split else [value])]

    initial = pointers()
    info = types.SimpleNamespace(restore_device=worker.device, restore_metadata=(shapes, {}))
    prefix = "vllm.model_executor.model_loader.reload"
    monkeypatch.setitem(sys.modules, prefix + ".layerwise", types.SimpleNamespace(get_layerwise_info=lambda _: info))
    monkeypatch.setitem(sys.modules, prefix + ".meta", types.SimpleNamespace(materialize_meta_tensor=materialize))
    monkeypatch.setitem(sys.modules, prefix + ".sanitize", types.SimpleNamespace(restore_layer_refs=lambda t, _: t))

    def start(module):
        if not direct:
            for name, shape in shapes.items():
                setattr(module, name, materialize(shape))

    def finish(module, *_):
        module.quant_method.process_weights_after_loading(module)
        if not direct and not split:
            for name, param in original.items():
                src = getattr(module, name)
                assert param.is_contiguous() and src.is_contiguous()
                param.data.copy_(src)
                setattr(module, name, param)

    monkeypatch.setattr(sys.modules[prefix], "start_reload", start)
    monkeypatch.setattr(sys.modules[prefix], "finish_reload", finish)
    for offset in (3, 9, 3):
        expected = torch.arange(8).reshape(2, 4).float() + offset
        with worker._weight_reload_context():
            layer.weight.data.copy_(expected)
            layer.weight_scale.data.fill_(offset)
        assert layer.quant_method is method
        assert pointers() == initial
        for name, value in original.items():
            assert getattr(layer, name) is value
            actual = torch.stack(value) if split else value
            target = torch.full_like(actual, offset) if "scale" in name else expected.T
            torch.testing.assert_close(actual, target, check_stride=not split)

    with pytest.raises(RuntimeError, match="transfer failed"), worker._weight_reload_context():
        raise RuntimeError("transfer failed")
    assert layer.quant_method is method
    if not split:
        for name, value in original.items():
            assert getattr(layer, name) is value


@pytest.mark.parametrize("direct", [False, True])
def test_ascend_mxfp8_list_experts_restore_only_for_direct(monkeypatch, direct):
    events = []
    _install_fake_reload(monkeypatch, events, is_npu=True, direct=direct)
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    model = _ToyModel()
    worker.model_runner = _FakeModelRunner(model)
    config = worker.model_runner.vllm_config
    config.model_config = object()
    config.quant_config = types.SimpleNamespace(get_name=lambda: "compressed-tensors")
    experts = model.model.layers[0]
    experts._mxfp8_moe_parameters = {"w2_weight": torch.nn.Parameter(torch.ones(2, 4))}

    def restore(layer):
        assert layer._mxfp8_transformed
        layer.w2_weight = layer._mxfp8_moe_parameters["w2_weight"]
        layer._mxfp8_transformed = False
        events.append("restore")

    scheme = types.SimpleNamespace(restore_weights_for_rl_loading=restore)
    experts.quant_method = types.SimpleNamespace(quant_method=scheme)
    for _ in range(2):
        events.clear()
        experts._mxfp8_transformed = True
        with worker._weight_reload_context():
            assert not experts._mxfp8_transformed
            if direct:
                assert experts.w2_weight is experts._mxfp8_moe_parameters["w2_weight"]
                del experts.w2_weight
            else:
                assert not hasattr(experts, "w2_weight")
        assert events == (["restore"] if direct else []) + ["start_reload", "finish_reload"]


@pytest.mark.parametrize("direct", [False, True])
def test_ascend_weight_reload_adapts_e8m0_scale_loaders(monkeypatch, direct):
    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    if e8m0_dtype is None:
        pytest.skip("PyTorch build does not support float8_e8m0fnu")

    events = []
    _install_fake_reload(monkeypatch, events, is_npu=True, direct=direct)
    seen: list[tuple[torch.dtype, torch.dtype]] = []

    def strict_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        seen.append((param.dtype, loaded_weight.dtype))
        if not param.is_meta:
            assert param.dtype == loaded_weight.dtype
            param.data.view(torch.uint8).copy_(loaded_weight.view(torch.uint8))

    layer = torch.nn.Module()
    layer.dense_scale = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.float32), requires_grad=False)
    layer.dense_scale.weight_loader = strict_loader
    layer.expert_scale = torch.nn.Parameter(
        torch.zeros((2, 2), dtype=torch.uint8).view(e8m0_dtype), requires_grad=False
    )
    layer.expert_scale.weight_loader = strict_loader

    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    worker.model_runner = _FakeModelRunner(layer)
    worker.model_runner.vllm_config.model_config = object()
    worker.model_runner.vllm_config.quant_config = object()

    prefix = "vllm.model_executor.model_loader.reload"
    orig_get_original = lambda tensor: getattr(tensor, "weight_loader", strict_loader)  # noqa: E731
    layerwise_mod = types.SimpleNamespace(_get_original_loader=orig_get_original)
    monkeypatch.setitem(sys.modules, prefix + ".layerwise", layerwise_mod)

    e8m0_bytes = torch.tensor([[127, 128], [126, 0]], dtype=torch.uint8)
    e8m0_src = e8m0_bytes.view(e8m0_dtype)
    expert_u8_src = torch.tensor([[120, 127], [130, 131]], dtype=torch.uint8)

    with worker._weight_reload_context():
        dense_loader = (
            layer.dense_scale.weight_loader if direct else layerwise_mod._get_original_loader(layer.dense_scale)
        )
        expert_loader = (
            layer.expert_scale.weight_loader if direct else layerwise_mod._get_original_loader(layer.expert_scale)
        )

        # Meta dry-run (CopyCounter) must not allocate/convert before materialization.
        meta_dense = torch.empty((2, 2), dtype=torch.float32, device="meta")
        dense_loader(meta_dense, e8m0_src)
        assert seen[-1] == (torch.float32, e8m0_dtype)

        # Materialized float32 param receives unpacked float32 whose exponent bits round-trip to e8m0_bytes.
        dense_loader(layer.dense_scale, e8m0_src)
        assert seen[-1] == (torch.float32, torch.float32)
        roundtrip = ((layer.dense_scale.data.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
        assert torch.equal(roundtrip, e8m0_bytes)

        # Materialized E8M0 param receives uint8 reinterpreted as float8_e8m0fnu.
        expert_loader(layer.expert_scale, expert_u8_src)
        assert seen[-1] == (e8m0_dtype, e8m0_dtype)
        assert torch.equal(layer.expert_scale.data.view(torch.uint8), expert_u8_src)

    # All patched hooks are cleanly restored upon exiting reload context.
    assert layer.dense_scale.weight_loader is strict_loader
    assert layer.expert_scale.weight_loader is strict_loader
    assert layerwise_mod._get_original_loader is orig_get_original


@pytest.mark.parametrize("is_npu", [False, True])
def test_weight_reload_context_rejects_dynamic_eplb(monkeypatch, is_npu):
    events = []
    _install_fake_reload(monkeypatch, events, is_npu=is_npu)
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    runner = worker.model_runner = _FakeModelRunner(_ToyModel())
    runner.vllm_config.model_config = object()

    runner.eplb_state = types.SimpleNamespace(static_mode=False)
    with pytest.raises(NotImplementedError, match="Dynamic EPLB"), worker._weight_reload_context():
        pass
    assert events == []

    runner.eplb_state.static_mode = True
    with worker._weight_reload_context():
        events.append("load")
    assert events == ["start_reload", "load", "finish_reload"]


@pytest.mark.parametrize("is_npu", [False, True])
def test_weight_reload_context_resolves_device_and_restores_rocm_maps(monkeypatch, is_npu):
    """_weight_reload_context is self-contained for direct callers: resolves unset device and runs ROCm hooks."""
    events = []
    seen_devices = []
    model = _ToyModel()
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = None
    worker.local_rank = 0
    worker.model_runner = _FakeModelRunner(model)
    worker.model_runner.vllm_config.model_config = object()

    monkeypatch.setattr(_vllm_rollout_utils, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(_vllm_rollout_utils, "is_quantized_model", lambda _cfg: False)
    monkeypatch.setattr(_rocm_patch, "restore_moe_expert_maps", lambda _m: events.append("restore_rocm_maps"))
    monkeypatch.setattr(
        _rocm_patch, "refresh_rocm_attention_weight_caches", lambda _m: events.append("refresh_rocm_caches")
    )
    monkeypatch.setattr(torch.version, "hip", "6.2.0" if not is_npu else None)

    _install_fake_reload(monkeypatch, events, is_npu=is_npu)
    reload_mod = sys.modules["vllm.model_executor.model_loader.reload"]
    reload_mod.finish_reload = lambda _m, _cfg, dev: (
        seen_devices.append(dev),
        events.append("finish_reload"),
    )

    with worker._weight_reload_context():
        events.append("load")

    assert worker.device == torch.device("cpu:0")
    assert seen_devices == [torch.device("cpu:0")]
    expected = ["start_reload", "load", "finish_reload"]
    assert events == (expected if is_npu else ["restore_rocm_maps", *expected, "refresh_rocm_caches"])


def _install_fake_direct_reload(monkeypatch, *, direct=True):
    mod = types.ModuleType("vllm.model_executor.model_loader.reload.direct")
    mod.direct_reload_enabled = lambda: direct
    mod.direct_reload_active = lambda model: direct
    monkeypatch.setitem(sys.modules, mod.__name__, mod)


def _install_fake_reload(monkeypatch, events, *, is_npu=False, direct=True):
    """Record vLLM's reload lifecycle calls (start_reload / finish_reload)."""
    monkeypatch.setattr(_vllm_rollout_utils, "is_npu_available", is_npu)
    reload = types.ModuleType("vllm.model_executor.model_loader.reload")
    reload.start_reload = lambda model: events.append("start_reload")
    reload.finish_reload = lambda model, model_config, device: events.append("finish_reload")
    monkeypatch.setitem(sys.modules, reload.__name__, reload)
    _install_fake_direct_reload(monkeypatch, direct=direct)
    config = types.ModuleType("vllm.config")
    config.set_current_vllm_config = lambda cfg: nullcontext()
    monkeypatch.setitem(sys.modules, config.__name__, config)


@pytest.fixture
def ipc_plan(monkeypatch):
    events = []
    _install_fake_reload(monkeypatch, events)
    monkeypatch.setattr(_vllm_rollout_utils, "is_cuda_available", True)
    monkeypatch.setattr(torch.version, "hip", None)
    reload = sys.modules["vllm.model_executor.model_loader.reload"]
    reload.check_plannable = Mock()
    direct = sys.modules[reload.__name__ + ".direct"]
    direct.loadable_tensors = lambda model: model.named_parameters()
    base = types.ModuleType("vllm.distributed.weight_transfer.base")
    base.ParamMeta = namedtuple("ParamMeta", "name dtype shape")
    monkeypatch.setitem(sys.modules, base.__name__, base)

    model = _ToyModel()
    for name in ("a", "b"):
        model.register_parameter(name, torch.nn.Parameter(torch.zeros(2)))
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    worker.model_runner = _FakeModelRunner(model)
    config = worker.model_runner.vllm_config
    config.model_config = None
    config.additional_config = {"use_load_plan": True}
    monkeypatch.setattr(worker, "_get_zmq_handle", lambda: "unused")
    state = types.SimpleNamespace(value=1, dtype=torch.float32, shape=(2,), events=events)

    def trace(target, metadata):
        events.append("trace")
        assert list(metadata) == [base.ParamMeta(n, state.dtype, state.shape) for n in ("a", "b")]
        return {n: getattr(target, n).detach() for n in ("a", "b")}

    def copy(weights, plan=None):
        events.append("normal" if plan is None else "planned")
        for name, tensor in weights:
            dest = getattr(model, name).detach() if plan is None else plan[name]
            dest.copy_(tensor.flatten())

    model.load_weights = copy
    reload.plan_loads = Mock(side_effect=trace)
    reload.load_planned = lambda model, plan, weights: copy(weights, plan)

    def receive(on_bucket_received):
        bucket = torch.full(state.shape, state.value, dtype=state.dtype)
        on_bucket_received([("a", bucket)], False)
        buffer = ("model.layers.0.e_score_correction_bias", torch.full((4,), float(state.value)))
        on_bucket_received([("b", bucket.fill_(-state.value)), buffer], True)
        bucket.zero_()  # The sender can overwrite the buffer after the callback.
        events.append("drained")

    receiver = types.SimpleNamespace(receive_weights=receive)
    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", lambda **kwargs: receiver)
    return worker, reload, state


def test_ipc_plan_reuses_live_views_only_for_ipc(ipc_plan):
    worker, _, state = ipc_plan
    model = worker.model_runner.model
    for i in range(1, 5):
        if i == 4:
            model.a.data = model.a.data.clone()
        state.value = i
        state.events.clear()
        worker.update_weights_from_ipc()
        trace = ["trace"] if i in (2, 4) else []
        copies = ["normal" if i == 1 else "planned"] * 2
        assert state.events == ["start_reload", *trace, *copies, "drained", "finish_reload"]
        torch.testing.assert_close(model.a, torch.full_like(model.a, i))
        torch.testing.assert_close(model.b, torch.full_like(model.b, -i))
        assert model.model.layers[0].e_score_correction_bias.tolist() == [i] * 4

    worker._update_weights([("a", torch.zeros(2))], peft_config=None, base_sync_done=False)
    assert state.events[-1] == "normal"


@pytest.mark.parametrize("change", [{"dtype": torch.float16}, {"shape": (1, 2)}])
def test_ipc_plan_relearns_changed_metadata(ipc_plan, change):
    worker, reload, state = ipc_plan
    worker.update_weights_from_ipc()
    worker.update_weights_from_ipc()
    vars(state).update(change)
    state.events.clear()
    worker.update_weights_from_ipc()
    assert state.events.count("normal") == 2
    worker.update_weights_from_ipc()
    worker.update_weights_from_ipc()
    assert reload.plan_loads.call_count == 2
    assert state.events[-4:] == ["planned", "planned", "drained", "finish_reload"]


@pytest.mark.parametrize("stage", ["disabled", "layerwise", "check", "trace"])
def test_ipc_plan_falls_back_without_repeated_probes(ipc_plan, stage):
    worker, reload, state = ipc_plan
    if stage == "disabled":
        worker.model_runner.vllm_config.additional_config.clear()
    elif stage == "layerwise":
        sys.modules[reload.__name__ + ".direct"].direct_reload_active = lambda model: False
    elif stage == "check":
        reload.check_plannable.side_effect = RuntimeError("load plan: EPLB is not supported (layer)")
    else:
        reload.plan_loads.side_effect = RuntimeError("load plan: 1 fallback names write nothing themselves (e.g. x)")
    for _ in range(3):
        worker.update_weights_from_ipc()
    assert state.events.count("normal") == 6
    assert reload.plan_loads.call_count == int(stage == "trace")
    if stage == "check":
        reload.check_plannable.assert_called_once()
    elif stage != "trace":
        reload.check_plannable.assert_not_called()


def test_ipc_plan_unexpected_trace_error_drains_then_disables(ipc_plan):
    worker, reload, state = ipc_plan
    worker.update_weights_from_ipc()
    reload.plan_loads.side_effect = RuntimeError(
        "load plan: tracing load_weights failed: RuntimeError('1 fallback names write nothing themselves')"
    )
    state.events.clear()
    with pytest.raises(RuntimeError, match="tracing load_weights failed"):
        worker.update_weights_from_ipc()
    assert state.events == ["start_reload", "drained"]
    worker.update_weights_from_ipc()
    assert state.events.count("normal") == 2
    reload.plan_loads.assert_called_once()


def test_ipc_plan_not_cached_after_finish_failure(ipc_plan, monkeypatch):
    worker, reload, _ = ipc_plan
    worker.update_weights_from_ipc()
    with monkeypatch.context() as patch:
        patch.setattr(reload, "finish_reload", Mock(side_effect=RuntimeError("incomplete update")))
        with pytest.raises(RuntimeError, match="incomplete update"):
            worker.update_weights_from_ipc()
    worker.update_weights_from_ipc()
    worker.update_weights_from_ipc()
    assert reload.plan_loads.call_count == 2


@pytest.mark.parametrize("scheme", ["compressed-tensors", "fp8"])
@pytest.mark.parametrize("direct", [False, True])
def test_ascend_quantized_reload_preserves_weight_and_scale_across_buckets(monkeypatch, scheme, direct):
    from verl.workers.rollout.vllm.utils import bucketed_weight_transfer as transfer

    events = []
    _install_fake_reload(monkeypatch, events, is_npu=True, direct=direct)
    model = _ToyModel()
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    worker.model_runner = _FakeModelRunner(model)
    config = worker.model_runner.vllm_config
    config.model_config = object()
    config.quant_config = types.SimpleNamespace(get_name=lambda: scheme)
    monkeypatch.setattr(worker, "_get_zmq_handle", lambda: "unused")
    monkeypatch.setattr(_vllm_rollout_utils, "is_quantized_model", lambda _: scheme == "fp8")

    # A layerwise loader retains the weight until its scale arrives in a later bucket.
    storage = torch.empty(4, dtype=torch.uint8)
    loaded = {}

    def load_weights(weights):
        for name, tensor in weights:
            events.append(name)
            if direct:
                assert tensor.data_ptr() == storage.data_ptr()
            loaded[name] = tensor.clone() if direct else tensor

    def recv():
        name, dtype, value = next(shards)
        storage.fill_(value)
        meta = {"shape": storage.shape, "dtype": dtype, "offset": 0, "handle": None}
        return {"bucket_meta": {name: meta}, "is_last": name == "weight_scale"}

    class Receiver(transfer.BucketedWeightReceiver):
        def _init_socket(self):
            self.socket = Mock(recv_pyobj=recv)

        def _init_buffer(self):
            self.buffer = storage

    model.load_weights = load_weights
    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", Receiver)
    monkeypatch.setattr(transfer, "get_torch_device", Mock)
    monkeypatch.setattr(transfer, "is_support_ipc", lambda: False)
    for weight, scale in [(3, 7), (5, 9), (3, 7)]:
        events.clear()
        loaded.clear()
        shards = iter([("weight", torch.float8_e4m3fn, weight), ("weight_scale", torch.uint8, scale)])
        worker.update_weights_from_ipc()
        storage.zero_()
        assert events == ["start_reload", "weight", "weight_scale", "finish_reload"]
        assert loaded["weight"].dtype == torch.float8_e4m3fn
        torch.testing.assert_close(loaded["weight"].view(torch.uint8), torch.full_like(storage, weight))
        torch.testing.assert_close(loaded["weight_scale"], torch.full_like(storage, scale))


@pytest.mark.parametrize("is_npu", [False, True])
@pytest.mark.parametrize("quantized", [False, True])
def test_mtp_accepts_target_bucket_before_draft_weights(monkeypatch, is_npu, quantized):
    target, draft = _ToyModel(), _ToyModel()
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    worker.model_runner = _FakeModelRunner(target, types.SimpleNamespace(method="mtp", draft_model_config=object()))
    worker.model_runner.drafter = types.SimpleNamespace(model=draft)
    config = worker.model_runner.vllm_config
    if quantized:
        config.quant_config = types.SimpleNamespace(get_name=lambda: "compressed-tensors")
    config.model_config = object()
    events = []
    _install_fake_reload(monkeypatch, events, is_npu=is_npu)

    @contextmanager
    def active_config(actual):
        assert actual is config
        events.append("enter")
        yield
        events.append("exit")

    def receive(on_bucket_received):
        on_bucket_received([("model.layers.0.linear.weight", torch.ones(4, 4))], False)
        on_bucket_received([("mtp.linear.weight", torch.ones(4, 4))], True)

    draft.load_weights = lambda weights: events.extend(name for name, _ in weights if name.startswith("mtp."))
    target.load_weights = lambda weights: events.extend(name for name, _ in weights if not name.startswith("mtp."))
    monkeypatch.setattr(sys.modules["vllm.config"], "set_current_vllm_config", active_config)
    receiver = types.SimpleNamespace(receive_weights=receive)
    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", lambda **kwargs: receiver)
    monkeypatch.setattr(worker, "_get_zmq_handle", lambda: "unused")

    worker.update_weights_from_ipc()
    assert events == [
        "enter",
        "start_reload",
        "start_reload",
        "model.layers.0.linear.weight",
        "mtp.linear.weight",
        "finish_reload",
        "finish_reload",
        "exit",
    ]


def test_engram_key_matching():
    from verl.workers.rollout.vllm.utils.engram import is_engram_safetensors_key, is_engram_table_param

    # Qwen4-Exp PLE n-gram shards & buffers
    assert is_engram_table_param("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")
    assert is_engram_table_param("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight")
    assert is_engram_table_param("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale")
    assert is_engram_safetensors_key("model.language_model.layers.1.ple.ple_embedding.layer_multipliers")
    assert is_engram_safetensors_key("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets")
    assert is_engram_safetensors_key("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes")

    # DeepSeek-V4.1 Engram lookup table & companion scale
    assert is_engram_table_param("layers.1.engram.embed.weight")
    assert is_engram_table_param("layers.1.engram.embed.scale")
    assert is_engram_table_param("language_model.model.layers.14.engram.embed_tokens.weight")
    assert is_engram_table_param("language_model.model.layers.14.engram.embed_tokens.weight_scale_inv")

    # Trainable PLE / Engram projections & ordinary token embeddings must NEVER match
    for non_table_key in (
        "model.language_model.layers.1.ple.key_proj.weight",
        "model.language_model.layers.1.ple.value_proj.weight",
        "model.language_model.layers.1.ple.kv_proj.weight",
        "model.language_model.layers.1.ple.norm_key.weight",
        "model.language_model.layers.1.ple.conv1d.weight",
        "layers.1.engram.q_weight",
        "layers.1.engram.k_weight",
        "layers.1.engram.wkv.weight",
        "layers.1.engram.wkv.scale",
        "embed.weight",
        "model.embed_tokens.weight",
    ):
        assert not is_engram_table_param(non_table_key), non_table_key
        assert not is_engram_safetensors_key(non_table_key), non_table_key


def _write_sharded_engram_checkpoint(ckpt_dir: Path) -> tuple[Path, Path]:
    import json

    from safetensors.torch import save_file

    # Shard 1 holds layer 1 Engram FP8 weight + ue8m0 scale; Shard 2 holds Qwen4-Exp PLE shard + hash buffer.
    # Shard 0 is listed in index.json for non-Engram weights and intentionally NOT created on disk to prove
    # rollout streaming never opens non-Engram safetensors shards.
    shard1 = ckpt_dir / "model-00001-of-00002.safetensors"
    shard2 = ckpt_dir / "model-00002-of-00002.safetensors"

    save_file(
        {
            "layers.1.engram.embed.weight": torch.full((4, 8), 2.0, dtype=torch.float8_e4m3fn),
            "layers.1.engram.embed.scale": torch.full((4, 1), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
            "layers.1.engram.q_weight": torch.full((4, 8), 9.0, dtype=torch.bfloat16),
        },
        str(shard1),
    )
    save_file(
        {
            "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.full(
                (4, 8), 3.0, dtype=torch.bfloat16
            ),
            "model.language_model.layers.2.ple.ple_embedding.layer_multipliers": torch.tensor(
                [3, 5, 7, 11], dtype=torch.int64
            ),
        },
        str(shard2),
    )
    index = {
        "weight_map": {
            "layers.0.attn.wq.weight": "model-00000-of-00002.safetensors",
            "layers.1.engram.embed.weight": shard1.name,
            "layers.1.engram.embed.scale": shard1.name,
            "layers.1.engram.q_weight": shard1.name,
            "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight": shard2.name,
            "model.language_model.layers.2.ple.ple_embedding.layer_multipliers": shard2.name,
        }
    }
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps(index))
    return shard1, shard2


class _FakeEngramRolloutModel(torch.nn.Module):
    def __init__(self, *, include_layer1: bool = True, include_layer2: bool = True):
        super().__init__()
        self.loaded_batches: list[list[tuple[str, torch.Tensor]]] = []
        self.layers = torch.nn.ModuleDict()
        if include_layer1:
            l1 = torch.nn.Module()
            l1.engram = torch.nn.Module()
            l1.engram.embed_tokens = torch.nn.Module()
            l1.engram.embed_tokens.weight = torch.nn.Parameter(
                torch.zeros((4, 8), dtype=torch.float8_e4m3fn), requires_grad=False
            )
            l1.engram.embed_tokens.weight_scale_inv = torch.nn.Parameter(
                torch.zeros((4, 1), dtype=torch.uint8), requires_grad=False
            )
            l1.engram.q_weight = torch.nn.Parameter(torch.zeros((4, 8), dtype=torch.bfloat16), requires_grad=False)
            self.layers["1"] = l1
        if include_layer2:
            l2 = torch.nn.Module()
            l2.ple = torch.nn.Module()
            l2.ple.ple_embedding = torch.nn.Module()
            l2.ple.ple_embedding.ngram_embedding = torch.nn.Module()
            l2.ple.ple_embedding.ngram_embedding.weight = torch.nn.Parameter(
                torch.zeros((4, 8), dtype=torch.bfloat16), requires_grad=False
            )
            l2.ple.ple_embedding.register_buffer("layer_multipliers", torch.zeros(4, dtype=torch.int64))
            self.layers["2"] = l2

    def load_weights(self, weights):
        batch = list(weights)
        self.loaded_batches.append(batch)
        for name, tensor in batch:
            if name == "layers.1.engram.embed.weight" and "1" in self.layers:
                self.layers["1"].engram.embed_tokens.weight.data.copy_(tensor)
            elif name == "layers.1.engram.embed.scale" and "1" in self.layers:
                self.layers["1"].engram.embed_tokens.weight_scale_inv.data.copy_(tensor.view(torch.uint8))
            elif name == "layers.1.engram.q_weight" and "1" in self.layers:
                self.layers["1"].engram.q_weight.data.copy_(tensor)
            elif name.endswith("ngram_embedding.shard_0.weight") and "2" in self.layers:
                self.layers["2"].ple.ple_embedding.ngram_embedding.weight.data.copy_(tensor)
            elif name.endswith("ple_embedding.layer_multipliers") and "2" in self.layers:
                self.layers["2"].ple.ple_embedding.layer_multipliers.copy_(tensor)


def _make_engram_worker(
    model: torch.nn.Module,
    ckpt_dir: Path,
    *,
    load_format: str = "dummy",
    architecture: str = "Qwen4ExpForConditionalGeneration",
):
    class _BaseWorker:
        def sleep(self, level: int = 1):
            self.sleep_levels.append(level)
            return level

    class _ComposedWorker(_BaseWorker, vLLMColocateWorkerExtension):
        pass

    model_cfg = types.SimpleNamespace(
        model=str(ckpt_dir),
        model_weights=None,
        revision=None,
        architectures=(architecture,),
        enable_sleep_mode=True,
        sleep_preserve_parameter_names=(),
    )
    load_cfg = types.SimpleNamespace(load_format=load_format, download_dir=None)
    vllm_cfg = types.SimpleNamespace(
        model_config=model_cfg,
        load_config=load_cfg,
        speculative_config=None,
        weight_transfer_config=None,
    )
    worker = _ComposedWorker.__new__(_ComposedWorker, vllm_config=vllm_cfg)
    assert getattr(_ComposedWorker.sleep, "_verl_engram_sleep_hooked", False)
    worker.sleep_levels = []
    worker.device = torch.device("cpu")
    worker.local_rank = 0
    worker.model_runner = types.SimpleNamespace(model=model, vllm_config=vllm_cfg)
    worker._get_zmq_handle = lambda: "unused"
    return worker


@pytest.mark.parametrize(
    "architecture",
    ["DeepseekV41ForCausalLM", "Qwen4ExpForConditionalGeneration"],
)
def test_engram_model_architectures_enable_weight_tracking(tmp_path, architecture):
    worker = _make_engram_worker(
        _FakeEngramRolloutModel(),
        tmp_path,
        architecture=architecture,
    )
    assert worker._is_engram_model is True


def test_non_engram_model_skips_name_matching_and_parameter_scan(monkeypatch, tmp_path):
    _install_fake_reload(monkeypatch, [])

    class _Receiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, on_bucket_received):
            on_bucket_received([], True)

    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", _Receiver)
    worker = _make_engram_worker(
        _FakeEngramRolloutModel(),
        tmp_path,
        architecture="LlamaForCausalLM",
    )
    assert worker._is_engram_model is False

    def _unexpected(*args, **kwargs):
        raise AssertionError("non-Engram models must not enter Engram matching")

    monkeypatch.setattr(_vllm_rollout_utils, "is_engram_table_param", _unexpected)
    monkeypatch.setattr(_vllm_rollout_utils, "sync_engram_weights", _unexpected)
    worker.sleep(level=2)
    worker.update_weights_from_ipc()


def test_rollout_streams_engram_once_for_cpu_offload_and_skips_non_engram_shards(monkeypatch, tmp_path):
    _write_sharded_engram_checkpoint(tmp_path)
    reload_events: list[str] = []
    _install_fake_reload(monkeypatch, reload_events)

    ipc_payload: list[tuple[str, torch.Tensor]] = [
        ("layers.1.engram.q_weight", torch.full((4, 8), 5.0, dtype=torch.bfloat16))
    ]

    class _Receiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, on_bucket_received):
            on_bucket_received(ipc_payload, True)

    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", _Receiver)

    model = _FakeEngramRolloutModel()
    worker = _make_engram_worker(model, tmp_path, load_format="dummy")
    assert worker._engram_weights_loaded is False

    # Initial sync under dummy format loads IPC trainable weights + streams Engram/PLE from safetensors.
    worker.update_weights_from_ipc()
    assert worker._engram_weights_loaded is True
    loaded_names = [name for batch in model.loaded_batches for name, _ in batch]
    assert loaded_names == [
        "layers.1.engram.q_weight",
        "layers.1.engram.embed.weight",
        "layers.1.engram.embed.scale",
        "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.layers.2.ple.ple_embedding.layer_multipliers",
    ]
    assert torch.all(model.layers["1"].engram.embed_tokens.weight_scale_inv == 127)
    assert torch.all(model.layers["2"].ple.ple_embedding.ngram_embedding.weight == 3.0)
    assert model.layers["2"].ple.ple_embedding.layer_multipliers.tolist() == [3, 5, 7, 11]
    assert reload_events == ["start_reload", "finish_reload"]

    # CPU-offloaded Engram/PLE (param.is_cpu == True) is not cleared by sleep(level=2):
    # subsequent weight syncs must NOT re-read safetensors.
    model.loaded_batches.clear()
    worker.sleep(level=2)
    assert worker._engram_weights_loaded is True
    worker.update_weights_from_ipc()
    assert [name for batch in model.loaded_batches for name, _ in batch] == ["layers.1.engram.q_weight"]


def test_rollout_reloads_device_resident_engram_only_when_level2_sleep_clears(monkeypatch, tmp_path):
    _write_sharded_engram_checkpoint(tmp_path)
    _install_fake_reload(monkeypatch, [])

    class _Receiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, on_bucket_received):
            on_bucket_received([], True)

    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", _Receiver)

    # Simulate device-resident Engram/PLE parameters on CPU CI by overriding Tensor.is_cpu -> False on the PLE weight.
    class _DeviceResidentFakeParam(torch.nn.Parameter):
        @property
        def is_cpu(self):
            return False

    model = _FakeEngramRolloutModel(include_layer1=False, include_layer2=True)
    model.layers["2"].ple.ple_embedding.ngram_embedding.weight = _DeviceResidentFakeParam(
        torch.zeros((4, 8), dtype=torch.bfloat16), requires_grad=False
    )

    # With load_format="safetensors", no sleep and level-1 sleep preserve device weights.
    worker = _make_engram_worker(model, tmp_path, load_format="safetensors")
    assert worker._engram_weights_loaded is True
    # Even if vLLM later mutates load_config.load_format at runtime, initial load_format stays "safetensors".
    worker.model_runner.vllm_config.load_config.load_format = "dummy"
    worker.update_weights_from_ipc()
    assert model.loaded_batches == []

    worker.sleep(level=1)
    assert worker._engram_weights_loaded is True
    worker.update_weights_from_ipc()
    assert model.loaded_batches == []

    # Level-2 sleep clears unpreserved device weights -> the next sync reloads local layer 2.
    # (Also verifies PP layer filtering: shard 1 for missing layer 1 is NOT opened.)
    (tmp_path / "model-00001-of-00002.safetensors").unlink()
    worker.sleep(level=2)
    assert worker._engram_weights_loaded is False
    worker.update_weights_from_ipc()
    expected_layer2 = [
        "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.layers.2.ple.ple_embedding.layer_multipliers",
    ]
    assert [name for batch in model.loaded_batches for name, _ in batch] == expected_layer2
    assert worker._engram_weights_loaded is True

    model.loaded_batches.clear()
    worker.sleep(level=2)
    worker.update_weights_from_ipc()
    assert [name for batch in model.loaded_batches for name, _ in batch] == expected_layer2

    # When sleep_preserve_parameter_names preserves the Engram/PLE parameter across level-2 sleep,
    # the loaded state remains true and no safetensors reload occurs.
    model.loaded_batches.clear()
    worker.model_runner.vllm_config.model_config.sleep_preserve_parameter_names = ("*ngram_embedding.weight",)
    worker.sleep(level=2)
    assert worker._engram_weights_loaded is True
    worker.update_weights_from_ipc()
    assert model.loaded_batches == []

    # Under load_format="dummy" with sleep_preserve_parameter_names set, safetensors loads once on initial sync
    # and skips subsequent syncs.
    dummy_worker = _make_engram_worker(model, tmp_path, load_format="dummy")
    dummy_worker.model_runner.vllm_config.model_config.sleep_preserve_parameter_names = ("*ngram_embedding.weight",)
    dummy_worker.update_weights_from_ipc()
    assert [name for batch in model.loaded_batches for name, _ in batch] == expected_layer2
    model.loaded_batches.clear()
    dummy_worker.sleep(level=2)
    dummy_worker.update_weights_from_ipc()
    assert model.loaded_batches == []


def test_rollout_does_not_overwrite_trainable_engram_sent_over_ipc(monkeypatch, tmp_path):
    shard1, shard2 = _write_sharded_engram_checkpoint(tmp_path)
    # Remove checkpoint shards to prove safetensors is never opened when received_engram_from_ipc is True.
    shard1.unlink()
    shard2.unlink()
    _install_fake_reload(monkeypatch, [])

    trained_ple = torch.full((4, 8), 42.0, dtype=torch.bfloat16)

    class _Receiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, on_bucket_received):
            on_bucket_received(
                [("model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight", trained_ple)],
                True,
            )

    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", _Receiver)

    class _DeviceResidentFakeParam(torch.nn.Parameter):
        @property
        def is_cpu(self):
            return False

    model = _FakeEngramRolloutModel(include_layer1=False, include_layer2=True)
    model.layers["2"].ple.ple_embedding.ngram_embedding.weight = _DeviceResidentFakeParam(
        torch.zeros((4, 8), dtype=torch.bfloat16), requires_grad=False
    )
    worker = _make_engram_worker(model, tmp_path, load_format="dummy")
    assert worker._engram_weights_loaded is False
    worker.update_weights_from_ipc()

    assert worker._engram_weights_loaded is True
    assert torch.all(model.layers["2"].ple.ple_embedding.ngram_embedding.weight == 42.0)


def test_rollout_streams_engram_via_bound_checkpoint_loader_after_reload(monkeypatch, tmp_path):
    events: list[str] = []
    _install_fake_reload(monkeypatch, events)

    ipc_payload: list[tuple[str, torch.Tensor]] = [
        ("layers.1.engram.q_weight", torch.full((4, 8), 5.0, dtype=torch.bfloat16))
    ]

    class _Receiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, on_bucket_received):
            on_bucket_received(ipc_payload, True)

    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", _Receiver)

    model = _FakeEngramRolloutModel(include_layer1=True, include_layer2=False)
    embed = model.layers["1"].engram.embed_tokens
    embed._checkpoint_path = str(tmp_path)
    embed._checkpoint_key = "layers.1.engram.embed.weight"
    load_calls: list[tuple[str, str]] = []

    def _load_checkpoint(path: str, key: str) -> None:
        events.append("load_checkpoint")
        load_calls.append((path, key))

    embed.load_checkpoint = _load_checkpoint

    worker = _make_engram_worker(model, tmp_path, load_format="dummy")
    assert worker._engram_weights_loaded is False

    # Initial sync runs bound streaming checkpoint load AFTER finish_reload without opening safetensors shards.
    worker.update_weights_from_ipc()
    assert worker._engram_weights_loaded is True
    assert load_calls == [(str(tmp_path), "layers.1.engram.embed.weight")]
    assert events == ["start_reload", "finish_reload", "load_checkpoint"]

    # Subsequent sleep(level=2) + refit preserves CPU-offloaded Engram tables without reloading.
    events.clear()
    load_calls.clear()
    worker.sleep(level=2)
    assert worker._engram_weights_loaded is True
    worker.update_weights_from_ipc()
    assert load_calls == []
    assert events == ["start_reload", "finish_reload"]


def test_engram_safetensors_requires_local_index_json(tmp_path):
    from safetensors.torch import save_file

    from verl.workers.rollout.vllm.utils.engram import iter_engram_safetensors_batches

    # Remote repo ID or missing local directory must fail explicitly without downloading from HuggingFace Hub.
    with pytest.raises(FileNotFoundError, match="local checkpoint directory"):
        list(iter_engram_safetensors_batches("org/nonexistent-engram-repo"))

    # Local directory with .safetensors shard(s) but missing model.safetensors.index.json must fail explicitly.
    save_file(
        {"layers.1.engram.embed.weight": torch.ones((4, 8), dtype=torch.bfloat16)},
        str(tmp_path / "model.safetensors"),
    )
    with pytest.raises(FileNotFoundError, match="model.safetensors.index.json"):
        list(iter_engram_safetensors_batches(str(tmp_path)))


@pytest.mark.parametrize("is_npu", [False, True])
@pytest.mark.parametrize("rank_local", [False, True])
def test_rank_local_weights_use_vllm_reload_lifecycle(monkeypatch, rank_local, is_npu):
    """A refit loads baked TP slices and full tensors inside vLLM's reload lifecycle."""
    from verl.workers.rollout import rank_local_bake as bake

    events = []
    _install_fake_reload(monkeypatch, events, is_npu=is_npu)
    model = _ToyModel()
    param = model.model.layers[0].linear.weight
    original_layout = (param.data_ptr(), param.shape, param.stride(), param.dtype)
    param.data.zero_()
    name = "model.layers.0.linear.weight"
    shape = (2, 4) if rank_local else (4, 4)
    weights = [
        (name, torch.ones(shape)),
        ("model.layers.0.e_score_correction_bias", torch.arange(4, dtype=torch.float32)),
    ]

    def load_weights(updates):
        events.append("load_full")
        for key, tensor in updates:
            assert key == name and tensor.shape == (4, 4)
            param.data.copy_(tensor)

    model.load_weights = load_weights

    class Receiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, on_bucket_received):
            on_bucket_received(weights, True)

    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", Receiver)
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    worker.model_runner = _FakeModelRunner(model)
    worker.model_runner.vllm_config.model_config = None
    worker._rank_local_plan = bake.RankLocalPlan(scatters={name: bake.Scatter(name, 0, (2, 4), (4, 1))})
    monkeypatch.setattr(worker, "_get_zmq_handle", lambda: "unused")
    worker.update_weights_from_ipc()

    expected = torch.ones(4, 4)
    if rank_local:
        expected[2:] = 0
    param = model.model.layers[0].linear.weight
    assert (param.data_ptr(), param.shape, param.stride(), param.dtype) == original_layout
    torch.testing.assert_close(param, expected)
    torch.testing.assert_close(model.model.layers[0].e_score_correction_bias, torch.arange(4, dtype=torch.float32))
    assert events == (
        ["start_reload", "finish_reload"] if rank_local else ["start_reload", "load_full", "finish_reload"]
    )


def test_get_weight_ownership_rejects_eplb():
    """EPLB maps ``expert_map`` to physical slots and rebalances them at runtime; reject it rather
    than treating physical slot indices as logical checkpoint expert IDs."""
    import pytest

    class _FakeMoe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # 4 logical + 2 redundant physical slots; EP rank 1 holds physical slots [3, 4, 5]
            self.expert_map = torch.tensor([-1, -1, -1, 0, 1, 2], dtype=torch.int32)
            self.ep_size = 2
            self.ep_rank = 1

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    layer0 = torch.nn.Module()
    layer0.mlp = _FakeMoe()
    model.model.layers = torch.nn.ModuleList([layer0])

    fake_dist = types.ModuleType("vllm.distributed")
    fake_ps = types.ModuleType("vllm.distributed.parallel_state")
    fake_ps.get_tensor_model_parallel_rank = lambda: 0
    fake_ps.get_pp_group = lambda: types.SimpleNamespace(rank_in_group=0)
    fake_dist.parallel_state = fake_ps
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.distributed = fake_dist

    def _make_worker(*, enable_eplb: bool):
        pc = types.SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            enable_expert_parallel=True,
            enable_eplb=enable_eplb,
        )
        worker = object.__new__(vLLMColocateWorkerExtension)
        worker._rank_local_plan = None
        worker.model_runner = types.SimpleNamespace(
            model=model,
            vllm_config=types.SimpleNamespace(parallel_config=pc),
        )
        return worker

    saved = {k: sys.modules.get(k) for k in ("vllm", "vllm.distributed", "vllm.distributed.parallel_state")}
    try:
        sys.modules["vllm"] = fake_vllm
        sys.modules["vllm.distributed"] = fake_dist
        sys.modules["vllm.distributed.parallel_state"] = fake_ps

        with pytest.raises(NotImplementedError, match="EPLB"):
            _make_worker(enable_eplb=True).get_weight_ownership()

        ownership = _make_worker(enable_eplb=False).get_weight_ownership()
        assert ownership["local_experts"] == {0: [3, 4, 5]}
        assert (ownership["ep_size"], ownership["ep_rank"]) == (2, 1)

        # Newer vLLM with an AITER kernel: the module's expert_map is the 0/1 expert_mask (with a
        # trailing sentinel), and only the manager holds the canonical -1/local-slot map.
        canonical = layer0.mlp.expert_map
        layer0.mlp.expert_map = torch.tensor([0, 0, 0, 1, 1, 1, 0], dtype=torch.int32)
        layer0.mlp.expert_map_manager = types.SimpleNamespace(expert_map=canonical, ep_size=2, ep_rank=1)
        ownership = _make_worker(enable_eplb=False).get_weight_ownership()
        assert ownership["local_experts"] == {0: [3, 4, 5]}

        # include_rank_local=False preserves EP ownership without invoking _get_rank_local_plan().
        w_no_rl = _make_worker(enable_eplb=False)
        w_no_rl._get_rank_local_plan = lambda: (_ for _ in ()).throw(AssertionError("should not bake"))
        ownership_no_rl = w_no_rl.get_weight_ownership(include_rank_local=False)
        assert ownership_no_rl["local_experts"] == {0: [3, 4, 5]}
        assert "slices" not in ownership_no_rl
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def test_bucketed_base_weight_sync_loads_fused_shards_across_buckets(monkeypatch):
    events = []
    _install_fake_reload(monkeypatch, events)

    class _FusedShardModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fused = torch.nn.Parameter(torch.zeros(2, 4), requires_grad=False)
            self.calls = 0

        def load_weights(self, weights):
            self.calls += 1
            seen = set()
            for name, tensor in weights:
                idx = 0 if name == "q_proj.weight" else 1
                self.fused[idx].copy_(tensor)
                seen.add(name)
            events.extend(seen)
            return seen

    model = _FusedShardModel()

    class _TwoBucketReceiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, on_bucket_received):
            on_bucket_received([("q_proj.weight", torch.ones(4))], False)
            on_bucket_received([("k_proj.weight", torch.full((4,), 2.0))], True)

    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", _TwoBucketReceiver)
    monkeypatch.setattr(_vllm_rollout_utils, "is_quantized_model", lambda _: False)

    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    worker._rank_local_plan = None
    worker.model_runner = _FakeModelRunner(model)
    worker.model_runner.vllm_config.model_config = None
    worker.model_runner.vllm_config.speculative_config = None
    monkeypatch.setattr(worker, "_get_zmq_handle", lambda: "unused")

    worker.update_weights_from_ipc()
    assert model.calls == 2
    torch.testing.assert_close(model.fused[0], torch.ones(4))
    torch.testing.assert_close(model.fused[1], torch.full((4,), 2.0))
    assert events == ["start_reload", "q_proj.weight", "k_proj.weight", "finish_reload"]

    def _boom(weights):
        raise RuntimeError("bad weight")

    monkeypatch.setattr(model, "load_weights", _boom)
    with pytest.raises(RuntimeError, match="bad weight"):
        worker.update_weights_from_ipc()
    assert events[-1] == "start_reload"


def _load_vllm_async_server():
    """Load vllm/vllm_async_server.py with vLLM dependencies stubbed so it runs on CPU CI."""
    module_name = "verl.workers.rollout.vllm.vllm_async_server"
    module_path = _REPO_ROOT / "verl/workers/rollout/vllm/vllm_async_server.py"

    def _stub(name, **attrs):
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    fake_serve = _stub("vllm.entrypoints.cli.serve", run_headless=lambda *a, **kw: None)
    fake_cli = _stub("vllm.entrypoints.cli", serve=fake_serve)
    fake_api_server = _stub(
        "vllm.entrypoints.openai.api_server",
        build_app=lambda *a, **kw: None,
        init_app_state=lambda *a, **kw: None,
    )
    fake_harmony = _stub("vllm.entrypoints.openai.parser.harmony_utils", get_encoding=lambda *a, **kw: None)
    fake_parser = _stub("vllm.entrypoints.openai.parser", harmony_utils=fake_harmony)
    fake_openai = _stub("vllm.entrypoints.openai", api_server=fake_api_server, parser=fake_parser)
    fake_entrypoints = _stub("vllm.entrypoints", cli=fake_cli, openai=fake_openai)
    fake_outputs = _stub("vllm.outputs", STREAM_FINISHED=object(), RequestOutput=type("RequestOutput", (), {}))
    fake_sampling_params = _stub(
        "vllm.sampling_params",
        RequestOutputKind=type("RequestOutputKind", (), {"CUMULATIVE": 0, "DELTA": 1, "FINAL_ONLY": 2}),
    )
    fake_vllm = _stub(
        "vllm",
        __version__="0.34.0",
        SamplingParams=type("SamplingParams", (), {}),
        entrypoints=fake_entrypoints,
        outputs=fake_outputs,
        sampling_params=fake_sampling_params,
    )

    fake_vllm_rollout_pkg = _stub("verl.workers.rollout.vllm")
    fake_vllm_rollout_pkg.__path__ = [str(_REPO_ROOT / "verl/workers/rollout/vllm")]
    fake_vllm_rollout_utils_pkg = _stub("verl.workers.rollout.vllm.utils")
    fake_vllm_rollout_utils_pkg.__path__ = [str(_REPO_ROOT / "verl/workers/rollout/vllm/utils")]

    fakes = {
        "vllm": fake_vllm,
        "vllm.engine": _stub("vllm.engine"),
        "vllm.engine.arg_utils": _stub("vllm.engine.arg_utils", AsyncEngineArgs=type("AsyncEngineArgs", (), {})),
        "vllm.entrypoints": fake_entrypoints,
        "vllm.entrypoints.cli": fake_cli,
        "vllm.entrypoints.cli.serve": fake_serve,
        "vllm.entrypoints.openai": fake_openai,
        "vllm.entrypoints.openai.api_server": fake_api_server,
        "vllm.entrypoints.openai.parser": fake_parser,
        "vllm.entrypoints.openai.parser.harmony_utils": fake_harmony,
        "vllm.inputs": _stub("vllm.inputs", TokensPrompt=type("TokensPrompt", (), {})),
        "vllm.lora": _stub("vllm.lora"),
        "vllm.lora.request": _stub("vllm.lora.request", LoRARequest=type("LoRARequest", (), {})),
        "vllm.outputs": fake_outputs,
        "vllm.sampling_params": fake_sampling_params,
        "vllm.usage": _stub("vllm.usage"),
        "vllm.usage.usage_lib": _stub("vllm.usage.usage_lib", UsageContext=type("UsageContext", (), {})),
        "vllm.utils": _stub("vllm.utils"),
        "vllm.utils.argparse_utils": _stub(
            "vllm.utils.argparse_utils", FlexibleArgumentParser=type("FlexibleArgumentParser", (), {})
        ),
        "vllm.v1": _stub("vllm.v1"),
        "vllm.v1.engine": _stub("vllm.v1.engine"),
        "vllm.v1.engine.async_llm": _stub("vllm.v1.engine.async_llm", AsyncLLM=type("AsyncLLM", (), {})),
        "vllm.v1.engine.exceptions": _stub(
            "vllm.v1.engine.exceptions", EngineDeadError=type("EngineDeadError", (Exception,), {})
        ),
        "vllm.v1.metrics": _stub("vllm.v1.metrics"),
        "vllm.v1.metrics.loggers": _stub(
            "vllm.v1.metrics.loggers", PrometheusStatLogger=type("PrometheusStatLogger", (), {})
        ),
        "verl.workers.rollout.vllm": fake_vllm_rollout_pkg,
        "verl.workers.rollout.vllm.utils": fake_vllm_rollout_utils_pkg,
        "verl.workers.rollout.vllm.utils.vllm_utils": _vllm_rollout_utils,
    }

    saved = {name: sys.modules.get(name) for name in fakes}
    try:
        sys.modules.update(fakes)
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
    return module


def test_vllm_http_server_collective_rpc_flattens_all_dp_engines():
    """With DP > 1, vLLMHttpServer.collective_rpc aggregates results across all DP EngineCores."""
    import asyncio

    vLLMHttpServer = _load_vllm_async_server().vLLMHttpServer

    class _FakeMultiDPEngineCore:
        core_engines = [b"\x00\x00", b"\x01\x00"]

        def __init__(self):
            self.calls = []

        async def call_utility_all_async(self, util_name, method, timeout, args, kwargs):
            self.calls.append((util_name, method, timeout, args, kwargs))
            return [
                [{"dp_rank": 0, "tp_rank": 0}, {"dp_rank": 0, "tp_rank": 1}],
                [{"dp_rank": 1, "tp_rank": 0}, {"dp_rank": 1, "tp_rank": 1}],
            ]

    class _FakeEngine:
        def __init__(self, engine_core):
            self.engine_core = engine_core
            self.direct_calls = []

        async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
            self.direct_calls.append((method, timeout, args, kwargs))
            return [{"dp_rank": 0, "tp_rank": 0}]

    # Multi-DP case: uses call_utility_all_async and flattens all DP * TP workers in order
    server = object.__new__(vLLMHttpServer)
    dp_core = _FakeMultiDPEngineCore()
    server.engine = _FakeEngine(dp_core)
    res = asyncio.run(server.collective_rpc("get_weight_ownership"))
    assert res == [
        {"dp_rank": 0, "tp_rank": 0},
        {"dp_rank": 0, "tp_rank": 1},
        {"dp_rank": 1, "tp_rank": 0},
        {"dp_rank": 1, "tp_rank": 1},
    ]
    assert len(dp_core.calls) == 1
    assert dp_core.calls[0] == ("collective_rpc", "get_weight_ownership", None, (), None)
    assert server.engine.direct_calls == []

    # Single-DP case: falls back to engine.collective_rpc directly
    class _FakeSingleDPEngineCore:
        core_engines = [b"\x00\x00"]

    server_single = object.__new__(vLLMHttpServer)
    server_single.engine = _FakeEngine(_FakeSingleDPEngineCore())
    res_single = asyncio.run(server_single.collective_rpc("get_weight_ownership", timeout=5.0))
    assert res_single == [{"dp_rank": 0, "tp_rank": 0}]
    assert server_single.engine.direct_calls == [("get_weight_ownership", 5.0, (), None)]


def test_rank_local_bake_scatters_full_moe_experts_and_fused_3d(tmp_path):
    """Full-tensor experts (including unsqueeze/unbind and expanded 3-D fused MoE checkpoints)
    land in ``plan.scatters`` without bloating ``plan.slices``."""
    from safetensors.torch import save_file

    from verl.workers.rollout import rank_local_bake as bake

    class _MoeToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # TP-sliced dense projection: local rank holds second half [2, 4] of [4, 4]
            self.q_proj = torch.nn.Parameter(torch.zeros((2, 4), dtype=torch.bfloat16))
            # Unsliced norm
            self.norm = torch.nn.Parameter(torch.zeros((4,), dtype=torch.bfloat16))
            # Norm with math transform (must NOT enter scatters)
            self.gemma_norm = torch.nn.Parameter(torch.zeros((4,), dtype=torch.bfloat16))
            # Local EP rank owns 2 of 4 logical experts: logical {1 -> slot 0, 3 -> slot 1}
            self.w13 = torch.nn.Parameter(torch.zeros((2, 4, 4), dtype=torch.bfloat16))
            self.w2 = torch.nn.Parameter(torch.zeros((2, 4, 2), dtype=torch.bfloat16))
            self.expert_map = {1: 0, 3: 1}

        def load_weights(self, weights):
            for name, w in weights:
                if name == "q_proj.weight":
                    self.q_proj.data.copy_(w.narrow(0, 2, 2))
                elif name == "norm.weight":
                    self.norm.data.copy_(w)
                elif name == "gemma_norm.weight":
                    self.gemma_norm.data.copy_(w + 1)
                elif ".mlp.experts." in name and name.endswith(".weight"):
                    parts = name.split(".")
                    eid = int(parts[-3])
                    proj = parts[-2]
                    # Mirror vLLM routed_experts.py: unsqueeze(0).unbind() + narrow + copy_
                    for idx, lw in enumerate(w.unsqueeze(0).unbind(), start=eid):
                        local_id = self.expert_map.get(idx)
                        if local_id is None:
                            continue
                        if proj == "gate_proj":
                            self.w13.data[local_id, :2, :].copy_(lw.narrow(0, 0, 2))
                        elif proj == "up_proj":
                            self.w13.data[local_id, 2:, :].copy_(lw.narrow(0, 0, 2))
                        elif proj == "down_proj":
                            self.w2.data[local_id].copy_(lw.narrow(1, 0, 2))
                elif name.endswith(".mlp.experts.gate_up_proj"):
                    # Direct 3-D unbind fails _BoxFake so bake() falls back to expanded 2-D names
                    for _ in w.unbind(0):
                        pass

    save_file(
        {
            "q_proj.weight": torch.zeros((4, 4), dtype=torch.bfloat16),
            "norm.weight": torch.zeros((4,), dtype=torch.bfloat16),
            "gemma_norm.weight": torch.zeros((4,), dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.gate_up_proj": torch.zeros((4, 4, 4), dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.down_proj": torch.zeros((4, 4, 2), dtype=torch.bfloat16),
        },
        str(tmp_path / "model.safetensors"),
    )

    model = _MoeToyModel()
    plan = bake.bake(model, str(tmp_path))

    # Only the strict TP sub-box is advertised in plan.slices
    assert list(plan.slices.keys()) == ["q_proj.weight"]

    # Local scatters include TP slice, unsliced norm, and ONLY this rank's local expanded experts
    expected_scatters = {
        "q_proj.weight",
        "norm.weight",
        "model.layers.0.mlp.experts.1.gate_proj.weight",
        "model.layers.0.mlp.experts.1.up_proj.weight",
        "model.layers.0.mlp.experts.1.down_proj.weight",
        "model.layers.0.mlp.experts.3.gate_proj.weight",
        "model.layers.0.mlp.experts.3.up_proj.weight",
        "model.layers.0.mlp.experts.3.down_proj.weight",
    }
    assert set(plan.scatters.keys()) == expected_scatters
    assert "gemma_norm.weight" not in plan.scatters

    # Verify apply() copies bit-exactly and returns only non-scattered weights
    q_slice = torch.arange(8, dtype=torch.bfloat16).view(2, 4)
    norm_val = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)
    e1_gate = torch.full((2, 4), 11.0, dtype=torch.bfloat16)
    e1_up = torch.full((2, 4), 12.0, dtype=torch.bfloat16)
    e1_down = torch.full((4, 2), 13.0, dtype=torch.bfloat16)
    e3_gate = torch.full((2, 4), 31.0, dtype=torch.bfloat16)
    gemma_val = torch.full((4,), 2.0, dtype=torch.bfloat16)

    rest = bake.apply(
        model,
        plan,
        [
            ("q_proj.weight", q_slice),
            ("norm.weight", norm_val),
            ("model.layers.0.mlp.experts.1.gate_proj.weight", e1_gate),
            ("model.layers.0.mlp.experts.1.up_proj.weight", e1_up),
            ("model.layers.0.mlp.experts.1.down_proj.weight", e1_down),
            ("model.layers.0.mlp.experts.3.gate_proj.weight", e3_gate),
            ("gemma_norm.weight", gemma_val),
        ],
    )
    assert [n for n, _ in rest] == ["gemma_norm.weight"]
    assert torch.equal(model.q_proj.data, q_slice)
    assert torch.equal(model.norm.data, norm_val)
    assert torch.equal(model.w13.data[0, :2, :], e1_gate)
    assert torch.equal(model.w13.data[0, 2:, :], e1_up)
    assert torch.equal(model.w2.data[0], e1_down)
    assert torch.equal(model.w13.data[1, :2, :], e3_gate)
    assert plan._params_cache is not None and plan._params_cache[0] == id(model)


def test_rank_local_bake_single_pass_tainted_and_recovery():
    """Verify single-pass streaming (1 load_weights call even with tainted ops),
    mid-stream exception recovery, and buffered-ahead fallback."""
    from verl.workers.rollout import rank_local_bake as bake

    class _StreamingModel(torch.nn.Module):
        def __init__(self, *, raise_on: str | None = None, buffer_ahead: bool = False):
            super().__init__()
            self.a = torch.nn.Parameter(torch.zeros((2, 4), dtype=torch.bfloat16))
            self.b = torch.nn.Parameter(torch.zeros((4,), dtype=torch.bfloat16))
            self.c = torch.nn.Parameter(torch.zeros((4,), dtype=torch.bfloat16))
            self.raise_on = raise_on
            self.buffer_ahead = buffer_ahead
            self.load_calls = 0

        def load_weights(self, weights):
            self.load_calls += 1
            items = list(weights) if self.buffer_ahead else weights
            for name, w in items:
                if name == self.raise_on:
                    raise RuntimeError("boom")
                if name == "a.weight":
                    self.a.data.copy_(w.narrow(0, 0, 2))
                elif name == "b.weight":
                    self.b.data.copy_(w + 1)  # tainted meta op: should NOT abort stream
                elif name == "c.weight":
                    self.c.data.copy_(w)
                elif name == "skip.weight":
                    continue

    manifest = {
        "a.weight": [4, 4],
        "b.weight": [4],
        "c.weight": [4],
        "skip.weight": [4],
    }

    # 1. Single-pass streaming with tainted op completes in 1 load_weights() call
    m1 = _StreamingModel()
    p1 = bake.bake(m1, manifest)
    assert m1.load_calls == 1
    assert set(p1.slices) == {"a.weight"}
    assert set(p1.scatters) == {"a.weight", "c.weight"}
    assert "skip.weight" in p1.skip
    assert "b.weight" in p1.errors

    # 2. Mid-stream exception skips only the failing entry and finishes remaining entries
    m2 = _StreamingModel(raise_on="b.weight")
    p2 = bake.bake(m2, manifest)
    assert m2.load_calls == 2
    assert set(p2.scatters) == {"a.weight", "c.weight"}
    assert "b.weight" in p2.errors

    # 3. Buffered-ahead loader with exception falls back cleanly to per-entry attribution
    m3 = _StreamingModel(raise_on="b.weight", buffer_ahead=True)
    p3 = bake.bake(m3, manifest)
    assert set(p3.scatters) == {"a.weight", "c.weight"}
    assert "b.weight" in p3.errors


def test_checkpoint_layout_for_bake_restores_transposed_views():
    pytest.importorskip("vllm.model_executor.model_loader.reload.direct")
    from vllm.model_executor.model_loader.reload.direct import record_checkpoint_layout

    from verl.workers.rollout import rank_local_bake as bake
    from verl.workers.rollout.vllm.utils.vllm_utils import _checkpoint_layout_for_bake

    class _TransposedMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Checkpoint layout: [2, 6, 4]; PWAL will transpose to [2, 4, 6].
            self.w2 = torch.nn.Parameter(torch.arange(48, dtype=torch.bfloat16).reshape(2, 6, 4))

        def load_weights(self, weights):
            for name, w in weights:
                if name == "e0.down":
                    self.w2.data[0].copy_(w)

    model = _TransposedMoE()
    record_checkpoint_layout(model)
    # Simulate vllm-ascend PWAL transposing the parameter storage in place.
    transposed = model.w2.data.transpose(-2, -1).contiguous()
    model.w2.data = transposed
    assert tuple(model.w2.shape) == (2, 4, 6)

    # Without _checkpoint_layout_for_bake, dry-run against transposed shape misses scatter.
    p_transposed = bake.bake(model, {"e0.down": [6, 4]})
    assert "e0.down" not in p_transposed.scatters

    # With _checkpoint_layout_for_bake, standalone bake sees checkpoint layout [2, 6, 4]
    # and restores runtime layout [2, 4, 6] upon exit.
    with _checkpoint_layout_for_bake(model):
        assert tuple(model.w2.shape) == (2, 6, 4)
        p_ckpt = bake.bake(model, {"e0.down": [6, 4]})
    assert "e0.down" in p_ckpt.scatters
    assert tuple(model.w2.shape) == (2, 4, 6)

    # When direct_reload_active is True, _checkpoint_layout_for_bake is a no-op.
    model._direct_reload_begun = True
    with _checkpoint_layout_for_bake(model):
        assert tuple(model.w2.shape) == (2, 4, 6)


def test_rank_local_bake_keeps_gpt_oss_fused_3d_unexpanded(tmp_path):
    """gpt_oss keeps 3-D fused MoE weights unexpanded, so rank_local_bake must not expand them."""
    import json
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from verl.workers.rollout import rank_local_bake as bake

    class _GptOssToyModel(torch.nn.Module):
        def __init__(self, *, with_config: bool = False):
            super().__init__()
            if with_config:
                self.config = SimpleNamespace(model_type="gpt_oss")
            self.gate_up = torch.nn.Parameter(torch.zeros(2, 8, 4, dtype=torch.bfloat16))
            self.down = torch.nn.Parameter(torch.zeros(2, 4, 4, dtype=torch.bfloat16))
            self.q = torch.nn.Parameter(torch.zeros(2, 4, dtype=torch.bfloat16))
            self.seen_names: list[str] = []

        def load_weights(self, weights):
            for name, w in weights:
                self.seen_names.append(name)
                if name == "model.layers.0.self_attn.q_proj.weight":
                    self.q.data.copy_(w.narrow(0, 0, 2))
                elif name == "model.layers.0.mlp.experts.gate_up_proj":
                    self.gate_up.data.copy_(w)
                elif name == "model.layers.0.mlp.experts.down_proj":
                    self.down.data.copy_(w)
                else:
                    raise KeyError(f"unexpected weight {name!r}")

    manifest = {
        "model.layers.0.self_attn.q_proj.weight": [4, 4],
        "model.layers.0.mlp.experts.gate_up_proj": [2, 8, 4],
        "model.layers.0.mlp.experts.down_proj": [2, 4, 4],
    }

    # 1) Explicit model_type="gpt_oss" skips 3-D expansion (no bogus per-expert KeyErrors).
    m1 = _GptOssToyModel()
    p1 = bake.bake(m1, manifest, model_type="gpt_oss")
    assert p1.errors == {}
    assert set(p1.slices) == {"model.layers.0.self_attn.q_proj.weight"}
    assert not any(".0.gate_proj" in n for n in m1.seen_names)

    # 2) Auto-detected from model.config.model_type when model_type is omitted.
    m2 = _GptOssToyModel(with_config=True)
    p2 = bake.bake(m2, manifest)
    assert p2.errors == {}
    assert set(p2.slices) == {"model.layers.0.self_attn.q_proj.weight"}

    # 3) Auto-detected from config.json inside checkpoint directory.
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.gate_up_proj": torch.zeros(2, 8, 4, dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.down_proj": torch.zeros(2, 4, 4, dtype=torch.bfloat16),
        },
        str(tmp_path / "model.safetensors"),
    )
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt_oss"}), encoding="utf-8")
    m3 = _GptOssToyModel()
    p3 = bake.bake(m3, str(tmp_path))
    assert p3.errors == {}
    assert set(p3.slices) == {"model.layers.0.self_attn.q_proj.weight"}
