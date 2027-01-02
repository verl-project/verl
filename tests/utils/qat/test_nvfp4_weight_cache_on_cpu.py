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

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from verl.workers.config.engine import McoreEngineConfig, QATEngineConfig
from verl.workers.qat.nvfp4_cache import NVFP4WeightCache


def test_cache_is_opt_in_and_nvfp4_only():
    assert not QATEngineConfig(enable=True, mode="nvfp4").cache_weight_quantization
    for enable, mode in ((False, "nvfp4"), (True, "fp8"), (True, "mxfp4")):
        with pytest.raises(ValueError, match="cache_weight_quantization"):
            QATEngineConfig(enable=enable, mode=mode, cache_weight_quantization=True)
    cfg = QATEngineConfig(enable=True, mode="nvfp4", cache_weight_quantization=True)
    with pytest.raises(ValueError, match="Megatron DDP"):
        McoreEngineConfig(qat=cfg, use_megatron_fsdp=True)


def test_views_versions_and_independent_backwards():
    layer = torch.nn.Linear(16, 16, bias=False)
    cache = NVFP4WeightCache([layer])
    left, right = layer.weight.chunk(2)
    qdq = Mock(side_effect=lambda x: x.round())
    with torch.no_grad():
        cache.quantize(left, qdq)
    for weight in (left, right, left):
        value = cache.quantize(weight, qdq)
        assert torch.equal(value, weight.round())
        value.sum().backward()
    assert qdq.call_count == 2
    assert (layer.weight.grad[:8] == 2).all() and (layer.weight.grad[8:] == 1).all()
    with torch.no_grad():
        layer.weight.add_(1)
    view = layer.weight[:8]
    assert torch.equal(cache.quantize(view, qdq), view.round())
    assert qdq.call_count == 3


def test_temporary_inference_and_compiled_weights_are_not_cached(monkeypatch):
    layer = torch.nn.Linear(16, 16, bias=False)
    cache = NVFP4WeightCache([layer])
    qdq = Mock(side_effect=torch.round)
    cache.quantize(layer.weight.t().contiguous(), qdq)
    with torch.inference_mode():
        cache.quantize(layer.weight, qdq)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    cache.quantize(layer.weight, qdq)
    assert qdq.call_count == 3 and not cache.entries


@pytest.fixture
def qat(monkeypatch):
    pytest.importorskip("modelopt.torch.quantization")
    from verl.workers.qat import modelopt
    from verl.workers.qat.kernel import nvfp4

    # Exercise ModelOpt's real backend dispatch and STE. Only the device kernels are substituted.
    monkeypatch.setattr(nvfp4, "fake_quantize_nvfp4", Mock(side_effect=lambda x, scale: (x * 16).round() / 16))
    monkeypatch.setattr(nvfp4, "fake_quantize_nvfp4_per_token", lambda x: (x * 8).round() / 8)
    return modelopt


@pytest.fixture
def expert(qat):
    model = torch.nn.Module()
    model.mlp = torch.nn.Module()
    model.mlp.experts = torch.nn.ModuleList([torch.nn.Linear(16, 16, bias=False)])
    qat.apply_qat(model, "nvfp4")
    return model.mlp.experts[0]


@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_two_updates_match_uncached(qat, expert, dtype, recompute):
    from verl.workers.qat.kernel import nvfp4

    expert.to(dtype)
    initial = expert.weight.detach().clone()
    inputs = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(42), dtype=dtype)

    def run(enabled):
        with torch.no_grad():
            expert.weight.copy_(initial)
        optimizer = torch.optim.AdamW(expert.parameters(), lr=0.01, eps=1e-4)
        results = []
        for _ in range(2):
            optimizer.zero_grad()
            nvfp4.fake_quantize_nvfp4.reset_mock()
            with qat.cache_nvfp4_weights([expert]) if enabled else nullcontext():
                for batch in inputs:
                    x = batch.detach().requires_grad_()
                    y = checkpoint(expert, x, use_reentrant=True) if recompute else expert(x)
                    y.float().square().sum().backward()
                    results.extend([y.detach(), x.grad, expert.weight.grad.clone()])
                assert nvfp4.fake_quantize_nvfp4.call_count == (1 if enabled else 2 * (1 + recompute))
                assert expert.input_quantizer._quantizer_cache is None
            assert expert.weight_quantizer._quantizer_cache is None
            optimizer.step()
            results.append(expert.weight.detach().clone())
        return results

    for baseline, cached in zip(run(False), run(True), strict=True):
        assert torch.isfinite(cached).all()
        assert torch.equal(baseline.contiguous().view(torch.int16), cached.contiguous().view(torch.int16))


def test_packed_weights_keep_per_expert_scales(qat, expert):
    from verl.workers.qat.kernel import nvfp4

    w = torch.nn.Parameter(torch.stack([torch.ones(16, 16), torch.full((16, 16), 4.0)]))
    expert.register_parameter("packed", w)
    with qat.cache_nvfp4_weights([expert]):
        for _ in range(2):
            qat._nvfp4_weight_backend(w, expert.weight_quantizer).sum().backward()
    assert [call.args[1].item() for call in nvfp4.fake_quantize_nvfp4.call_args_list] == [2688.0, 672.0]
    assert torch.equal(w.grad, torch.full_like(w, 2))


def test_cache_ownership_and_cleanup(qat, expert):
    q = expert.weight_quantizer
    with pytest.raises(RuntimeError, match="interrupted"):
        with qat.cache_nvfp4_weights([expert, expert]) as cache:
            q(expert.weight)
            assert cache.entries
            with qat.cache_nvfp4_weights([expert]):
                assert q._quantizer_cache is cache
            raise RuntimeError("interrupted")
    assert q._quantizer_cache is None and not cache.entries and not cache.storages
    replacement = object()
    with qat.cache_nvfp4_weights([expert]):
        q._quantizer_cache = replacement
    assert q._quantizer_cache is replacement


@torch.no_grad()
def test_output_hook_cannot_mutate_a_cached_weight(qat, expert):
    q = expert.weight_quantizer
    expected = q(expert.weight)
    with qat.cache_nvfp4_weights([expert]):
        assert torch.equal(q(expert.weight), expected)
        with q.register_forward_hook(lambda module, args, out: out.add_(1)):
            assert torch.equal(q(expert.weight), expected + 1)
        assert torch.equal(q(expert.weight), expected)


@pytest.mark.parametrize("enabled,forward_only", [(False, False), (True, False), (True, True)])
def test_megatron_schedule_boundary(monkeypatch, qat, expert, enabled, forward_only):
    pytest.importorskip("megatron.core")
    from verl.workers.engine.megatron import transformer_impl as impl

    def schedule(**kwargs):
        assert kwargs["forward_only"] == forward_only
        assert (expert.weight_quantizer._quantizer_cache is not None) == (enabled and not forward_only)
        raise RuntimeError("schedule interrupted")

    monkeypatch.setattr(impl, "get_forward_backward_func", lambda: schedule)
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(impl, "_check_dcp_unsupported_features", lambda *a, **kw: None)
    monkeypatch.setattr(impl, "prepare_micro_batches", lambda **kw: ([{}], None))
    monkeypatch.setattr(impl.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None)
    monkeypatch.setattr(impl.tu, "get_non_tensor_data", lambda data, key, default: default)
    monkeypatch.setattr(impl.tu, "assign_non_tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    engine = SimpleNamespace(
        module=[expert],
        tf_config=None,
        model_config=None,
        forward_step=lambda: None,
        engine_config=SimpleNamespace(
            context_parallel_size=1, use_remove_padding=False, dynamic_context_parallel=False
        ),
        postprocess_micro_batch_func=lambda: None,
        get_data_parallel_group=lambda: None,
        get_data_parallel_size=lambda: 1,
        _qat_enabled=True,
        _qat_config=QATEngineConfig(enable=True, mode="nvfp4", cache_weight_quantization=enabled),
    )
    with pytest.raises(RuntimeError, match="schedule interrupted"):
        impl.MegatronEngine.forward_backward_batch(engine, {"loss_mask": torch.ones(1)}, None, forward_only)
    assert expert.weight_quantizer._quantizer_cache is None
