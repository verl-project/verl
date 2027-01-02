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

import copy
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
    assert not QATEngineConfig().grouped_weight_scales
    with pytest.raises(ValueError, match="grouped_weight_scales"):
        QATEngineConfig(enable=True, mode="nvfp4", grouped_weight_scales=True)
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


@pytest.fixture
def grouped(qat, expert, monkeypatch):
    from verl.workers.qat.kernel import nvfp4, nvfp4_scale

    class Linear(torch.nn.Module):
        num_gemms = 2

    layer = Linear()
    # Neither value is on the fake QDQ grid: returning raw weights must fail.
    layer.params = torch.nn.ParameterList(
        [torch.nn.Parameter(torch.full((16, 16), v, dtype=torch.bfloat16)) for v in (1.015625, 4.03125)]
    )
    layer.weight_quantizer = qat.GroupedQuantizer(*(copy.deepcopy(expert.weight_quantizer) for _ in layer.params))
    layer.reduce = Mock(side_effect=lambda ws: torch.cat([nvfp4.nvfp4_global_scale(w) for w in ws]))
    monkeypatch.setattr(qat, "_grouped_linear_type", lambda: Linear)
    monkeypatch.setattr(nvfp4_scale, "supported", lambda weights: True)
    monkeypatch.setattr(nvfp4_scale, "grouped_global_scales", layer.reduce)
    return layer


def test_grouped_fill_then_native_hits(qat, grouped):
    from verl.workers.qat.kernel import nvfp4

    left, right = grouped.params
    with pytest.raises(RuntimeError, match="interrupted"):
        with qat.cache_nvfp4_weights([grouped], grouped_scales=True) as cache:
            loop = grouped._compiled_weight_quantizer_loop
            first = loop(left, right)
            with qat.cache_nvfp4_weights([grouped], grouped_scales=True):
                assert grouped._compiled_weight_quantizer_loop is loop
            second = loop(left, right)
            for raw, cold, hit in zip(grouped.params, first, second, strict=True):
                assert not torch.equal(cold, raw) and torch.equal(cold, hit)
            assert first[0].grad_fn is not second[0].grad_fn
            (first[0].sum() + 2 * second[0].sum()).backward()
            assert (left.grad == 3).all() and right.grad is None
            assert all(not value.requires_grad for _, value in cache.entries.values())
            with torch.no_grad():
                right.mul_(2)
            updated = loop(left, right)
            assert torch.equal(updated[0], first[0]) and not torch.equal(updated[1], first[1])
            scales = [call.args[1].item() for call in nvfp4.fake_quantize_nvfp4.call_args_list]
            assert scales == [nvfp4.nvfp4_global_scale(w).item() for w in (left, right / 2, right)]
            grouped.reduce.assert_called_once()
            raise RuntimeError("interrupted")
    assert not hasattr(grouped, "_compiled_weight_quantizer_loop")
    assert all(q._quantizer_cache is None for q in grouped.weight_quantizer)


@pytest.mark.parametrize(
    "case", ["disabled", "hook", "duplicate", "partial", "copy", "inference", "replace", "backend"]
)
def test_grouped_fallback_uses_live_quantizers(qat, grouped, monkeypatch, case):
    from modelopt.torch.quantization.nn.modules import tensor_quantizer

    weights = list(grouped.params)
    qs = grouped.weight_quantizer
    replacement = copy.deepcopy(qs) if case == "replace" else None
    with qat.cache_nvfp4_weights([grouped], grouped_scales=True):
        if case == "disabled":
            qs[0].disable()
        elif case == "hook":
            qs[0].register_forward_hook(lambda module, args, out: out + 1)
        elif case == "duplicate":
            weights[1] = weights[0]
        elif case == "partial":
            qs[0](weights[0])
        elif case == "copy":
            weights[1] = weights[1].clone()
        elif case == "replace":
            grouped.weight_quantizer = replacement
            replacement[0].disable()
        elif case == "backend":
            monkeypatch.setitem(tensor_quantizer._QUANT_FUNCTIONAL_BACKENDS, qs[0].backend, lambda x, q: x + 3)
        with torch.inference_mode() if case == "inference" else nullcontext():
            out = grouped._compiled_weight_quantizer_loop(*weights)
    grouped.reduce.assert_not_called()
    for q, w, value in zip(grouped.weight_quantizer, weights, out, strict=True):
        assert torch.equal(value, q(w))


def test_grouped_respects_existing_loop_and_cache(qat, grouped):
    q = grouped.weight_quantizer[0]
    owner = q._quantizer_cache = object()
    with qat.cache_nvfp4_weights([grouped], grouped_scales=True):
        assert not hasattr(grouped, "_compiled_weight_quantizer_loop")
    assert q._quantizer_cache is owner
    q._quantizer_cache = None
    original = grouped._compiled_weight_quantizer_loop = object()
    with qat.cache_nvfp4_weights([grouped], grouped_scales=True):
        assert grouped._compiled_weight_quantizer_loop is original
    assert grouped._compiled_weight_quantizer_loop is original


@pytest.mark.parametrize(
    "enabled,scales,forward_only",
    [(False, False, False), (True, False, False), (True, True, False), (True, True, True)],
)
def test_megatron_schedule_boundary(monkeypatch, qat, expert, grouped, enabled, scales, forward_only):
    pytest.importorskip("megatron.core")
    from verl.workers.engine.megatron import transformer_impl as impl

    def schedule(**kwargs):
        assert kwargs["forward_only"] == forward_only
        assert (expert.weight_quantizer._quantizer_cache is not None) == (enabled and not forward_only)
        assert hasattr(grouped, "_compiled_weight_quantizer_loop") == (scales and not forward_only)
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
        module=[expert, grouped],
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
        _qat_config=QATEngineConfig(
            enable=True, mode="nvfp4", cache_weight_quantization=enabled, grouped_weight_scales=scales
        ),
    )
    with pytest.raises(RuntimeError, match="schedule interrupted"):
        impl.MegatronEngine.forward_backward_batch(engine, {"loss_mask": torch.ones(1)}, None, forward_only)
    assert expert.weight_quantizer._quantizer_cache is None
    assert not hasattr(grouped, "_compiled_weight_quantizer_loop")
