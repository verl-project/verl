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
    monkeypatch.setattr(_vllm_rollout_utils, "find_model_engram_parameters", _unexpected)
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
    plan = bake.RankLocalPlan(scatters={name: bake.Scatter(name, 0, (2, 4), (4, 1))})
    direct = sys.modules["vllm.model_executor.model_loader.reload.direct"]
    direct.mark_loaded = Mock()
    cfg = worker.model_runner.vllm_config
    cfg.model_config = types.SimpleNamespace(model=str(_REPO_ROOT))
    cfg.parallel_config = types.SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=1)
    cfg.lora_config = None
    monkeypatch.setattr(bake, "bake", lambda *_: plan)
    assert worker._get_box_source() is None  # Ordinary IPC must not prevent a later bake.
    assert worker._get_box_source(for_layout=True) is not None
    worker._rank_local_names = frozenset([name])
    monkeypatch.setattr(worker, "_get_zmq_handle", lambda: "unused")
    worker.update_weights_from_ipc()

    expected = torch.ones(4, 4)
    if rank_local:
        direct.mark_loaded.assert_called_once_with(model, name)
        expected[2:] = 0
    else:
        direct.mark_loaded.assert_not_called()
    param = model.model.layers[0].linear.weight
    assert (param.data_ptr(), param.shape, param.stride(), param.dtype) == original_layout
    torch.testing.assert_close(param, expected)
    torch.testing.assert_close(model.model.layers[0].e_score_correction_bias, torch.arange(4, dtype=torch.float32))
    assert events == (
        ["start_reload", "finish_reload"] if rank_local else ["start_reload", "load_full", "finish_reload"]
    )


@pytest.mark.parametrize("warmup_slices", [False, True])
def test_ipc_load_plan_switches_to_native_slices(monkeypatch, tmp_path, warmup_slices):
    """Learn full metadata from either baked TP slices or a whole-tensor stream."""
    events = []
    _install_fake_reload(monkeypatch, events)
    monkeypatch.setattr(_vllm_rollout_utils.vllm_box_source, "is_cuda_available", True)
    monkeypatch.setattr(_vllm_rollout_utils.vllm_box_source, "is_npu_available", False)
    monkeypatch.setattr(torch.version, "hip", None)
    reload = sys.modules["vllm.model_executor.model_loader.reload"]
    reload.check_plannable = Mock()
    direct = sys.modules[reload.__name__ + ".direct"]
    direct.loadable_tensors = lambda model: model.named_parameters()
    direct.mark_loaded = Mock()
    base = types.ModuleType("vllm.distributed.weight_transfer.base")
    base.ParamMeta = namedtuple("ParamMeta", "name dtype shape")
    monkeypatch.setitem(sys.modules, base.__name__, base)
    ps = types.SimpleNamespace(get_tensor_model_parallel_rank=lambda: 2)
    monkeypatch.setitem(sys.modules, "vllm.distributed", types.SimpleNamespace(parallel_state=ps))

    model = _ToyModel()
    model.register_parameter("a", torch.nn.Parameter(torch.zeros(2)))
    model.register_parameter("b", torch.nn.Parameter(torch.zeros(2)))
    buffer = "model.layers.0.e_score_correction_bias"
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    worker.model_runner = _FakeModelRunner(model)
    cfg = worker.model_runner.vllm_config
    cfg.model_config = None
    cfg.additional_config = {"use_load_plan": True}
    cfg.parallel_config = types.SimpleNamespace(tensor_parallel_size=3, pipeline_parallel_size=1)
    if warmup_slices:
        from verl.workers.rollout import rank_local_bake

        cfg.model_config = types.SimpleNamespace(model=str(tmp_path))
        baked = rank_local_bake.RankLocalPlan(
            slices={"a": {"full_shape": [6], "box": [[4, 2]]}},
            scatters={"a": rank_local_bake.Scatter("a", 0, (2,), (1,))},
        )
        monkeypatch.setattr(rank_local_bake, "bake", Mock(return_value=baked))
    monkeypatch.setattr(worker, "_get_zmq_handle", lambda: "unused")

    def plan_loads(target, metadata):
        events.append("plan")
        assert list(metadata) == [base.ParamMeta("a", torch.float32, (6,)), base.ParamMeta("b", torch.float32, (2,))]
        box = ((4, 6),)  # half-open, with a nonzero offset
        view = target.a.detach()
        return types.SimpleNamespace(
            get_boxes=lambda name: (box,) if name == "a" else (((0, 2),),),
            get_dest=lambda name: [(box, view)] if name == "a" else None,
            entries={"a": types.SimpleNamespace(writes=[types.SimpleNamespace(module="", tensor="a")])},
        )

    def copy_full(weights):
        for name, tensor in weights:
            getattr(model, name).data.copy_(tensor[4:] if name == "a" else tensor)

    def load_planned(target, plan, weights):
        events.append("planned")
        copy_full(weights)

    def load_weights(weights):
        events.append("normal")
        copy_full(weights)

    model.load_weights = load_weights
    reload.plan_loads = plan_loads
    reload.load_planned = load_planned

    class Receiver:
        def __init__(self, **kwargs):
            assert not kwargs["copy_bucket_views"]

        def receive_weights(self, on_bucket_received):
            bucket = torch.arange(6, dtype=dtype) + value
            on_bucket_received([("a", bucket[4:] if sliced else bucket)], False)
            on_bucket_received([("b", bucket[:2].fill_(-value)), (buffer, torch.ones(4))], True)
            bucket.zero_()

    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", Receiver)
    dtype = torch.float32
    if warmup_slices:
        worker.get_weight_ownership()
        with pytest.raises(RuntimeError, match="Unexpected warm-up shape for a"):
            worker._box_source.apply([("a", torch.zeros(3))])
        direct.mark_loaded.assert_not_called()
    for value, expected in enumerate(
        [
            ["normal"] if warmup_slices else ["normal", "normal"],
            ["plan", "planned"] if warmup_slices else ["plan", "planned", "planned"],
            ["planned"],
            ["plan", "planned"],
            ["planned", "planned"],  # trainer negotiated whole tensors
        ],
        start=1,
    ):
        layout = worker.get_weight_ownership()
        assert layout.get("slices_pending", False) == (value <= 2)
        if value <= 2 and not warmup_slices:
            assert "slices" not in layout
        else:
            assert layout["slices"] == {"a": {"full_shape": [6], "box": [[4, 2]]}}
        sliced = "slices" in layout and value != 5
        if value == 4:
            model.a.data = model.a.data.clone()
        events.clear()
        worker.update_weights_from_ipc()
        assert events == ["start_reload", *expected, "finish_reload"]
        torch.testing.assert_close(model.a, torch.arange(4, 6, dtype=torch.float32) + value)
        torch.testing.assert_close(model.b, torch.full_like(model.b, -value))
        torch.testing.assert_close(model.get_buffer(buffer), torch.ones(4))
    # The sender can now rely on the advertised slices. Neither an incompatible
    # slice nor a changed full weight can safely replace that manifest.
    dtype = torch.float16
    for sliced, reason in [(True, "slice a has dtype"), (False, "metadata changed for a")]:
        events.clear()
        with pytest.raises(RuntimeError, match=reason):
            worker.update_weights_from_ipc()
        assert events == ["start_reload"]  # No later loads or finish_reload.
    if warmup_slices:
        rank_local_bake.bake.assert_called_once_with(model, str(tmp_path))
    assert direct.mark_loaded.call_count == (4 if warmup_slices else 2)
    direct.mark_loaded.assert_called_with(model, "a")


def test_plan_loads_source_with_explicit_metadata(monkeypatch):
    """A pull receiver can supply a manifest without IPC or a warm-up update."""
    _install_fake_reload(monkeypatch, [])
    reload = sys.modules["vllm.model_executor.model_loader.reload"]
    direct = sys.modules[reload.__name__ + ".direct"]
    direct.loadable_tensors = lambda model: model.named_parameters()
    model = _ToyModel()
    target = model.model.layers[0].linear.weight.detach()
    box = ((0, 4), (4, 8))
    parts = {"skip": None, "fallback": (box,), "multi": (box,), "col": (box,), "reshape": (box,)}
    dest = {
        "fallback": None,
        "multi": [(box, target), (box, target)],
        "col": [(box, target)],
        "reshape": [(box, torch.empty(2, 8).t())],
    }
    reload.plan_loads = Mock(return_value=types.SimpleNamespace(get_boxes=parts.get, get_dest=dest.get))
    metadata = [types.SimpleNamespace(name=n, shape=(4, 8), dtype=torch.float32) for n in parts]
    source = _vllm_rollout_utils.vllm_box_source.PlanLoadsSource(model, metadata)
    assert source.pending and not source.slices
    parts["col"] = None
    source.begin()
    # The first reload failed before end(). A retry may discover a new box.
    parts["col"] = (box,)
    source.begin()
    assert source.pending
    assert source.boxes == {"skip": None, "col": ((0, 4), (4, 4))}
    assert source.slices == {"col": {"full_shape": [4, 8], "box": [[0, 4], [4, 4]]}}
    assert source.targets()["col"].data_ptr() == target.data_ptr()
    source.end()
    assert not source.pending

    # A trainer may still be sending the original offsets.
    model.model.layers[0].linear.weight.data = target.clone()
    parts["col"] = None
    with pytest.raises(RuntimeError, match="slices changed"):
        source.begin()


def test_load_plan_slice_validates_checkpoint_dtype_before_copy(monkeypatch):
    _install_fake_reload(monkeypatch, [])
    reload = sys.modules["vllm.model_executor.model_loader.reload"]
    direct = sys.modules[reload.__name__ + ".direct"]
    direct.loadable_tensors = lambda model: model.named_parameters()
    direct.mark_loaded = Mock()
    model = torch.nn.Linear(2, 1, bias=False)
    target = torch.zeros(2, dtype=torch.uint8)
    box = ((0, 2),)
    reload.plan_loads = Mock(
        return_value=types.SimpleNamespace(
            get_boxes=lambda _: (box,),
            get_dest=lambda _: [(box, target)],
            entries={"proj": types.SimpleNamespace(writes=[types.SimpleNamespace(module="", tensor="weight")])},
        )
    )
    metadata = [types.SimpleNamespace(name="proj", shape=(4,), dtype=torch.int8)]
    source = _vllm_rollout_utils.vllm_box_source.PlanLoadsSource(model, metadata)
    source.begin()
    with pytest.raises(RuntimeError, match="proj.*torch.int32.*torch.int8"):
        source.apply([("proj", torch.tensor([256, 257], dtype=torch.int32))])
    direct.mark_loaded.assert_not_called()
    assert target.tolist() == [0, 0]
    # The planned destination may legitimately differ from the checkpoint.
    assert source.apply([("proj", torch.tensor([2, 3], dtype=torch.int8))]) == []
    assert target.tolist() == [2, 3]
    direct.mark_loaded.assert_called_once_with(model, "weight")


def test_ipc_load_plan_failure_does_not_publish_cache(monkeypatch):
    events = []
    _install_fake_reload(monkeypatch, events)
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.device = torch.device("cpu")
    worker.model_runner = _FakeModelRunner(_ToyModel())
    worker.model_runner.vllm_config.model_config = None
    loader = Mock()
    monkeypatch.setattr(worker, "_get_box_source", lambda *_: loader)
    monkeypatch.setattr(worker, "_get_zmq_handle", lambda: "unused")

    def receive_weights(on_bucket_received):
        for last in (False, True):
            on_bucket_received([("weight", torch.ones(1))], last)
            events.append("ack")

    receiver = Mock()
    receiver.receive_weights.side_effect = receive_weights
    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", Mock(return_value=receiver))
    reload = sys.modules["vllm.model_executor.model_loader.reload"]
    reload.finish_reload = Mock(side_effect=RuntimeError("incomplete update"))
    with pytest.raises(RuntimeError, match="incomplete update"):
        worker.update_weights_from_ipc()
    loader.end.assert_not_called()
    assert loader.load_weights.call_count == 2

    events.clear()
    loader.begin.side_effect = RuntimeError("trace failed")
    with pytest.raises(RuntimeError, match="trace failed"):
        worker.update_weights_from_ipc()
    assert events == ["start_reload", "ack", "ack"]
    assert loader.load_weights.call_count == 2
    loader.end.assert_not_called()

    receiver.receive_weights.side_effect = RuntimeError("sender aborted")
    with pytest.raises(RuntimeError, match="trace failed"):
        worker.update_weights_from_ipc()
    loader.end.assert_not_called()


def test_load_plan_retry_traces_again_and_relearns_changed_manifest(monkeypatch):
    _install_fake_reload(monkeypatch, [])
    reload = sys.modules["vllm.model_executor.model_loader.reload"]
    direct = sys.modules[reload.__name__ + ".direct"]
    direct.loadable_tensors = lambda model: model.named_parameters()
    base = types.ModuleType("vllm.distributed.weight_transfer.base")
    base.ParamMeta = namedtuple("ParamMeta", "name dtype shape")
    monkeypatch.setitem(sys.modules, base.__name__, base)
    model = torch.nn.Linear(2, 1, bias=False)
    model.load_weights = Mock()
    source = _vllm_rollout_utils.vllm_box_source.PlanLoadsSource(model)
    weights = [("proj", torch.arange(4, dtype=torch.float32))]
    reload.load_planned = Mock()

    def plan_loads(target, metadata):
        box = ((offset, offset + 2),)
        return types.SimpleNamespace(get_boxes=lambda _: (box,), get_dest=lambda _: [(box, target.weight)])

    reload.plan_loads = Mock(side_effect=plan_loads)
    source.begin()
    source.load_weights(weights)
    source.end()
    offset = 0
    source.begin()
    source.load_weights(weights)
    # finish_reload failed. No end(), and the retry has the same backing storage.
    assert source.pending and not source.slices
    offset = 2
    source.begin()
    assert reload.plan_loads.call_count == 2
    assert source.boxes["proj"] == ((2, 2),)
    changed = [("proj", weights[0][1].half())]
    source.load_weights(changed)
    source.end()
    assert source.pending and not source.slices
    source.begin()
    assert source.metadata["proj"].dtype == torch.float16
    source.load_weights(changed)
    source.end()
    assert not source.pending and source.slices["proj"]["box"] == [[2, 2]]

    # No slices have been published. A late change during a storage rebind
    # must discard that plan and learn a complete stream on the next update.
    model.weight.data = model.weight.data.clone()
    source.begin()
    source.load_weights(changed)
    source.load_weights([("new", torch.ones(2))])
    source.end()
    assert source.pending and source.plan is None and not source.slices
    updated = changed + [("new", torch.ones(2))]
    for _ in range(2):
        source.begin()
        source.load_weights(updated)
        source.end()
    assert not source.pending and set(source.metadata) == {"proj", "new"}
    reload.load_planned.assert_called_with(model, source.plan, updated)


def test_ipc_load_plan_eligibility(monkeypatch):
    _install_fake_reload(monkeypatch, [])
    monkeypatch.setattr(_vllm_rollout_utils.vllm_box_source, "is_cuda_available", True)
    monkeypatch.setattr(torch.version, "hip", None)
    reload = sys.modules["vllm.model_executor.model_loader.reload"]
    reload.check_plannable = Mock(side_effect=RuntimeError("requires direct reload"))
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.model_runner = _FakeModelRunner(_ToyModel())
    cfg = worker.model_runner.vllm_config
    cfg.parallel_config = types.SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=1)
    cfg.model_config = types.SimpleNamespace(model=str(_REPO_ROOT))
    create = _vllm_rollout_utils.vllm_box_source.create_box_source

    def select():
        return create(worker.model_runner.model, cfg, for_layout=False, is_engram=False)

    assert select() is None
    cfg.additional_config = {"use_load_plan": True}
    cfg.lora_config = object()
    assert select() is None
    cfg.lora_config = None
    monkeypatch.setattr(_vllm_rollout_utils.vllm_box_source, "is_npu_available", True)
    assert select() is None
    reload.check_plannable.assert_not_called()

    # Even with a local TP checkpoint, a rejected plan must not fall through to bake.
    monkeypatch.setattr(_vllm_rollout_utils.vllm_box_source, "is_npu_available", False)
    assert worker._get_box_source(for_layout=True) is None
    assert worker._get_box_source(for_layout=True) is None
    assert worker._get_box_source() is None
    reload.check_plannable.assert_called_once_with(worker.model_runner.model)
    worker.model_runner.model = _ToyModel()
    assert worker._get_box_source() is None
    assert worker._get_box_source() is None
    assert reload.check_plannable.call_count == 2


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
