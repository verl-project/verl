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
"""Unit tests for Megatron LM-head logits peak-memory optimizations.

Verifies two invariant-preserving memory fixes in ``MegatronEngineWithLMHead``:
1. Scalar unit temperature (``1`` / ``1.0``) skips creating/packing a dummy
   nested temperature tensor and skips ``logits.div_(1.0)``, avoiding an
   out-of-place ``[1, T_local, V_local]`` ``DivBackward0`` allocation in backward.
2. ``calculate_entropy=True`` skips ``logits.clone()`` when autograd does not
   need saved logits for backward (e.g. ``torch.no_grad()`` in ``compute_log_prob``),
   while still cloning ``logits`` whenever ``logits.requires_grad`` is enabled so
   in-place cross-entropy shifting does not corrupt entropy backward gradients.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tensordict import TensorDict

from verl.workers.engine.megatron.transformer_impl import (
    MegatronEngineWithLMHead,
    _is_scalar_unit_temperature,
    _scale_logits_by_temperature_inplace,
)


def _make_engine_stub(*, chunking: bool = False, chunk_size: int = 4) -> MegatronEngineWithLMHead:
    eng = object.__new__(MegatronEngineWithLMHead)
    eng.engine_config = SimpleNamespace(
        entropy_from_logits_with_chunking=chunking,
        entropy_from_logits_chunk_size=chunk_size,
    )
    eng.tf_config = SimpleNamespace(fp8=None)
    return eng


def _single_rank_entropy(vocab_parallel_logits: torch.Tensor) -> torch.Tensor:
    """Single-rank equivalent of ``_VocabParallelEntropy`` (non-destructive forward, saves logits for backward)."""

    class _EntropyFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits: torch.Tensor) -> torch.Tensor:
            logits_max = logits.max(dim=-1, keepdim=True).values
            normalized = logits - logits_max
            exp_logits = normalized.exp_()
            sum_exp = exp_logits.sum(dim=-1, keepdim=True)
            softmax = exp_logits.div_(sum_exp)
            sum_softmax_logits = (softmax * logits).sum(dim=-1, keepdim=True)
            entropy = logits_max + sum_exp.log() - sum_softmax_logits
            ctx.save_for_backward(logits, softmax, sum_softmax_logits)
            return entropy.squeeze(-1)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
            logits, softmax, sum_softmax_logits = ctx.saved_tensors
            grad = softmax * (logits - sum_softmax_logits)
            return -grad * grad_output.unsqueeze(-1)

    return _EntropyFn.apply(vocab_parallel_logits)


def _single_rank_shifting_log_probs(vocab_parallel_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Single-rank equivalent of Megatron's ``vocab_parallel_cross_entropy`` (mutates logits in place in forward)."""

    class _ShiftingLogProbsFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
            logits_max = logits.max(dim=-1, keepdim=True).values
            # Mirrors megatron.core.tensor_parallel.cross_entropy: shifts fp32 logits in place.
            logits.sub_(logits_max)
            exp_logits = logits.exp()
            sum_exp = exp_logits.sum(dim=-1, keepdim=True)
            target_logits = logits.gather(dim=-1, index=label.unsqueeze(-1)).squeeze(-1)
            log_probs = target_logits - sum_exp.squeeze(-1).log()
            softmax = exp_logits.div_(sum_exp)
            ctx.save_for_backward(softmax, label)
            return log_probs

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
            softmax, label = ctx.saved_tensors
            grad = -softmax.clone()
            grad.scatter_add_(-1, label.unsqueeze(-1), torch.ones_like(label, dtype=grad.dtype).unsqueeze(-1))
            return grad * grad_output.unsqueeze(-1), None

    return _ShiftingLogProbsFn.apply(vocab_parallel_logits, target)


@pytest.mark.parametrize("temperature", [1, 1.0])
def test_megatron_scalar_unit_temperature_is_detected(temperature):
    assert _is_scalar_unit_temperature(temperature) is True


@pytest.mark.parametrize("temperature", [True, False, 0.7, 2.0, torch.tensor(1.0)])
def test_megatron_non_unit_bool_or_tensor_temperature_uses_general_path(temperature):
    assert _is_scalar_unit_temperature(temperature) is False


def test_megatron_unit_temperature_skips_div_backward_and_preserves_gradients():
    proj = torch.nn.Linear(6, 12, bias=False)
    x = torch.randn(1, 5, 6, requires_grad=True)
    logits = proj(x)
    orig_grad_fn = logits.grad_fn

    scaled = _scale_logits_by_temperature_inplace(logits, None, is_unit_temperature=True)

    assert scaled is logits
    assert scaled.grad_fn is orig_grad_fn
    assert "DivBackward" not in type(scaled.grad_fn).__name__
    scaled.sum().backward()

    x_ref = x.detach().clone().requires_grad_(True)
    (proj(x_ref) / 1.0).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad)


def test_megatron_non_unit_temperature_clamps_non_positive_and_scales_gradients():
    x = torch.randn(1, 4, 8, requires_grad=True)
    logits = x * 1.0
    temperature = torch.tensor([[0.5, 2.0, 0.0, -1.0]])

    scaled = _scale_logits_by_temperature_inplace(logits, temperature.clone(), is_unit_temperature=False)

    assert "DivBackward" in type(scaled.grad_fn).__name__
    expected_temp = torch.tensor([[0.5, 2.0, 1e-8, 1e-8]]).unsqueeze(-1)
    torch.testing.assert_close(scaled, x / expected_temp)
    scaled.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x) / expected_temp)


def test_megatron_missing_temperature_tensor_raises_when_not_unit():
    logits = torch.randn(1, 4, 8)
    with pytest.raises(ValueError, match="temperature tensor is required"):
        _scale_logits_by_temperature_inplace(logits, None, is_unit_temperature=False)


def test_megatron_no_grad_entropy_skips_logits_clone_and_matches_values():
    eng = _make_engine_stub(chunking=False)
    base_logits = torch.randn(1, 7, 16, dtype=torch.float32)
    label = torch.randint(0, 16, (1, 7))
    clone_calls = 0
    orig_clone = torch.Tensor.clone

    def counting_clone(self: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        nonlocal clone_calls
        if self.shape == base_logits.shape:
            clone_calls += 1
        return orig_clone(self, *args, **kwargs)

    with (
        torch.no_grad(),
        patch(
            "verl.workers.engine.megatron.transformer_impl.vocab_parallel_entropy",
            side_effect=_single_rank_entropy,
        ),
        patch(
            "verl.workers.engine.megatron.transformer_impl.vocab_parallel_log_probs_from_logits",
            side_effect=_single_rank_shifting_log_probs,
        ),
        patch.object(torch.Tensor, "clone", counting_clone),
    ):
        ret = eng._lm_head_logits_processor(
            orig_clone(base_logits),
            label,
            None,
            calculate_sum_pi_squared=False,
            calculate_entropy=True,
            distillation_use_topk=False,
            distillation_only=False,
            score_centering=False,
            logits_processor_func=lambda **_kw: {},
            batch=TensorDict({}, batch_size=[]),
            data_format="thd",
            is_unit_temperature=True,
        )

    assert clone_calls == 0
    ref_probs = torch.softmax(base_logits, dim=-1)
    ref_log_probs_all = torch.log_softmax(base_logits, dim=-1)
    ref_entropy = -(ref_probs * ref_log_probs_all).sum(dim=-1)
    ref_log_probs = ref_log_probs_all.gather(dim=-1, index=label.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(ret["entropy"], ref_entropy, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(ret["log_probs"], ref_log_probs, atol=1e-6, rtol=1e-5)


def test_megatron_with_grad_entropy_still_clones_logits_and_preserves_exact_backward():
    eng = _make_engine_stub(chunking=False)
    raw = torch.randn(1, 7, 16, dtype=torch.float32, requires_grad=True)
    logits = raw * 1.0
    label = torch.randint(0, 16, (1, 7))

    with (
        patch(
            "verl.workers.engine.megatron.transformer_impl.vocab_parallel_entropy",
            side_effect=_single_rank_entropy,
        ),
        patch(
            "verl.workers.engine.megatron.transformer_impl.vocab_parallel_log_probs_from_logits",
            side_effect=_single_rank_shifting_log_probs,
        ),
    ):
        ret = eng._lm_head_logits_processor(
            logits,
            label,
            torch.full((1, 7), 0.8),
            calculate_sum_pi_squared=False,
            calculate_entropy=True,
            distillation_use_topk=False,
            distillation_only=False,
            score_centering=False,
            logits_processor_func=lambda **_kw: {},
            batch=TensorDict({}, batch_size=[]),
            data_format="thd",
            is_unit_temperature=False,
        )
        loss = ret["log_probs"].sum() + 0.3 * ret["entropy"].sum()
        loss.backward()

    raw_ref = raw.detach().clone().requires_grad_(True)
    scaled_ref = raw_ref / 0.8
    ref_log_probs_all = torch.log_softmax(scaled_ref, dim=-1)
    ref_entropy = -(torch.softmax(scaled_ref, dim=-1) * ref_log_probs_all).sum(dim=-1)
    ref_log_probs = ref_log_probs_all.gather(dim=-1, index=label.unsqueeze(-1)).squeeze(-1)
    (ref_log_probs.sum() + 0.3 * ref_entropy.sum()).backward()

    torch.testing.assert_close(ret["entropy"].detach(), ref_entropy.detach(), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(ret["log_probs"].detach(), ref_log_probs.detach(), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(raw.grad, raw_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("temperature, expected_unit", [(1.0, True), (0.7, False), (torch.ones(2), False)])
def test_megatron_forward_step_omits_nested_temperature_packing_only_for_scalar_unit_temp(temperature, expected_unit):
    eng = object.__new__(MegatronEngineWithLMHead)
    eng.engine_config = SimpleNamespace(
        use_fused_kernels=False,
        pad_to_length=False,
        pad_to_length_bucket=None,
        use_remove_padding=True,
        dynamic_context_parallel=False,
    )
    eng.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(),
        tokenizer=SimpleNamespace(pad_token_id=0),
        mtp=SimpleNamespace(enable=False, enable_train=False),
    )
    eng.tf_config = SimpleNamespace(fp8=None)
    eng.enable_routing_replay = False

    input_ids = torch.nested.as_nested_tensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])], layout=torch.jagged)
    loss_mask = torch.nested.as_nested_tensor([torch.ones(3), torch.ones(2)], layout=torch.jagged)
    batch = TensorDict({"input_ids": input_ids, "loss_mask": loss_mask}, batch_size=[2])
    if isinstance(temperature, torch.Tensor):
        batch["temperature"] = temperature
    else:
        from verl.utils.tensor import tensordict_utils as tu

        tu.assign_non_tensor(batch, temperature=temperature)

    model = SimpleNamespace(config=SimpleNamespace(experimental_attention_variant=None))
    captured: dict = {}

    def forward_fn(*_args, **kwargs):
        captured.update(kwargs)
        return {}

    with (
        patch("verl.workers.engine.megatron.transformer_impl.get_device_id", return_value="cpu"),
        patch("verl.workers.engine.megatron.models.get_mcore_engine_forward_fn", return_value=forward_fn),
    ):
        eng.forward_step(iter([batch]), model, lambda **_kw: {}, lambda *_a, **_k: None)

    assert captured["logits_processor"].keywords["is_unit_temperature"] is expected_unit
    assert ("temperature" not in captured["logits_processor_args"]) is expected_unit
