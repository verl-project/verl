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

import contextlib
import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F
from tensordict import TensorDict

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import no_padding_2_padding, response_from_nested
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.engine.fused_lm_head import (
    FUSED_LCE_IGNORE_INDEX,
    build_masked_target_nested_ids,
    build_masked_unrolled_targets,
    fused_linear_cross_entropy_forward,
)
from verl.workers.kernel.linear_cross_entropy import linear_cross_entropy
from verl.workers.kernel.linear_cross_entropy.tilelang import lce_kernel as tilelang_lce_mod
from verl.workers.kernel.linear_cross_entropy.triton import lce_kernel as triton_lce_mod


def _install_cpu_reference_triton_backend(monkeypatch):
    """Install an exact PyTorch CPU reference backend under triton.lce_kernel._get_backend_kernels."""
    calls = {"fwd_rows": [], "bwd_rows": []}

    def get_entropy_reduction_enum_number(reduction: str) -> int:
        mapping = {"none": 0, "sum": 1, "mean": 2}
        if reduction not in mapping:
            raise ValueError(f"Invalid reduction: {reduction}")
        return mapping[reduction]

    def efficient_entropy_forward(
        hidden,
        weight,
        labels,
        reduction_enum,
        temperature,
        dist_process_group,
        bias_fp32,
        softcap,
    ):
        del dist_process_group
        calls["fwd_rows"].append(hidden.shape[0])
        logits = hidden.float() @ weight.float().T
        if bias_fp32 is not None:
            logits = logits + bias_fp32.unsqueeze(0)
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        logits = logits / temperature

        maximum = logits.max(dim=-1).values
        exp_shifted = torch.exp(logits - maximum.unsqueeze(-1))
        accumulate = exp_shifted.sum(dim=-1)
        lse = maximum + torch.log(accumulate)
        probs = exp_shifted / accumulate.unsqueeze(-1)
        entropy_b = (probs * logits).sum(dim=-1)
        entropy = lse - entropy_b

        selected = logits.gather(-1, labels.long()) - lse.unsqueeze(-1)
        if reduction_enum == 0:
            logprobs = selected.squeeze(-1) if labels.shape[1] == 1 else selected
        elif reduction_enum == 1:
            logprobs = selected.sum()
        else:
            logprobs = selected.mean()
        return logprobs, entropy, maximum, accumulate, entropy_b

    def efficient_entropy_backward(
        dlogprobs,
        dentropy,
        hidden,
        weight,
        labels,
        maximum,
        accumulate,
        entropy_b,
        reduction_enum,
        should_return_fp32_grad,
        temperature,
        dist_process_group,
        bias_fp32,
        softcap,
        bias_dtype,
        compute_bias_grad,
    ):
        del maximum, accumulate, entropy_b, should_return_fp32_grad, dist_process_group
        calls["bwd_rows"].append(hidden.shape[0])
        with torch.enable_grad():
            h_ref = hidden.detach().float().requires_grad_(True)
            w_ref = weight.detach().float().requires_grad_(True)
            b_ref = bias_fp32.detach().float().requires_grad_(True) if bias_fp32 is not None else None

            raw = h_ref @ w_ref.T
            if b_ref is not None:
                raw = raw + b_ref.unsqueeze(0)
            scaled = (torch.tanh(raw / softcap) * softcap if softcap is not None else raw) / temperature
            lse = torch.logsumexp(scaled, dim=-1)
            probs = torch.softmax(scaled, dim=-1)
            ent = lse - (probs * scaled).sum(dim=-1)
            sel = scaled.gather(-1, labels.long()) - lse.unsqueeze(-1)
            if reduction_enum == 0:
                lp = sel
            elif reduction_enum == 1:
                lp = sel.sum()
            else:
                lp = sel.mean()

            inputs = (h_ref, w_ref, b_ref) if (b_ref is not None and compute_bias_grad) else (h_ref, w_ref)
            grads = torch.autograd.grad((lp, ent), inputs, (dlogprobs.float(), dentropy.float()))
        d_hidden = grads[0].to(hidden.dtype)
        d_weight = grads[1].to(weight.dtype)
        d_bias = grads[2].to(bias_dtype or hidden.dtype) if len(grads) == 3 else None
        return d_hidden, d_weight, d_bias

    stub = SimpleNamespace(
        get_entropy_reduction_enum_number=get_entropy_reduction_enum_number,
        efficient_entropy_forward=efficient_entropy_forward,
        efficient_entropy_backward=efficient_entropy_backward,
    )
    monkeypatch.setattr(triton_lce_mod, "_get_backend_kernels", lambda _dev: stub)
    monkeypatch.setattr(
        triton_lce_mod,
        "get_platform",
        lambda: SimpleNamespace(nvtx_range=lambda _msg: contextlib.nullcontext()),
    )
    return calls


def test_ignore_index_type_validation():
    hidden = torch.randn(4, 8)
    weight = torch.randn(16, 8)
    labels = torch.zeros(4, dtype=torch.long)
    for bad_ignore in (True, False, 1.5, "-100", None):
        for backend in ("triton", "liger", "tilelang"):
            with pytest.raises(TypeError, match="ignore_index"):
                linear_cross_entropy(hidden, weight, labels, ignore_index=bad_ignore, impl_backend=backend)


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("ignore_index", [-100, -1])
def test_triton_lce_compacts_active_rows_and_matches_pytorch(monkeypatch, reduction, ignore_index):
    calls = _install_cpu_reference_triton_backend(monkeypatch)
    torch.manual_seed(7)
    hidden = torch.randn(3, 6, 16, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(29, 16, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(29, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, 29, (3, 6), dtype=torch.long)
    # Mask out prompt and multi-turn tool-observation spans (13 of 18 tokens ignored -> 5 active).
    active_mask = torch.tensor(
        [
            [False, False, True, False, False, True],
            [False, False, False, False, False, False],
            [False, True, True, False, True, False],
        ]
    )
    labels = torch.where(active_mask, labels, torch.full_like(labels, ignore_index))

    logprobs, entropy = linear_cross_entropy(
        hidden,
        weight,
        labels,
        temperature=0.8,
        reduction=reduction,
        bias=bias,
        softcap=20.0,
        ignore_index=ignore_index,
        impl_backend="triton",
    )
    assert calls["fwd_rows"] == [int(active_mask.sum().item())]

    # Reference computation
    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)
    raw = h_ref @ w_ref.T + b_ref
    scaled = (torch.tanh(raw / 20.0) * 20.0) / 0.8
    ref_nll = F.cross_entropy(
        scaled.reshape(-1, 29), labels.reshape(-1), ignore_index=ignore_index, reduction=reduction
    )
    ref_lp = -ref_nll.reshape_as(labels) if reduction == "none" else -ref_nll
    probs = torch.softmax(scaled, dim=-1)
    ref_ent = (torch.logsumexp(scaled, dim=-1) - (probs * scaled).sum(dim=-1)) * active_mask

    torch.testing.assert_close(logprobs, ref_lp, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(entropy, ref_ent, atol=1e-5, rtol=1e-5)

    # Deliberately feed non-zero upstream gradients on ignored rows when reduction == "none":
    # ignored rows must still produce strictly zero hidden/weight/bias gradient contributions.
    if reduction == "none":
        dlp = torch.randn_like(logprobs)
        dent = torch.randn_like(entropy)
        ref_dlp = dlp * active_mask
        ref_dent = dent * active_mask
    else:
        dlp = torch.tensor(0.75)
        dent = torch.randn_like(entropy)
        ref_dlp = dlp
        ref_dent = dent * active_mask

    dh, dw, db = torch.autograd.grad((logprobs, entropy), (hidden, weight, bias), (dlp, dent))
    ref_dh, ref_dw, ref_db = torch.autograd.grad((ref_lp, ref_ent), (h_ref, w_ref, b_ref), (ref_dlp, ref_dent))

    assert calls["bwd_rows"] == [int(active_mask.sum().item())]
    assert torch.all(dh[~active_mask] == 0)
    torch.testing.assert_close(dh, ref_dh, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dw, ref_dw, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(db, ref_db, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_triton_lce_all_ignored_skips_kernels_completely(monkeypatch, reduction):
    calls = _install_cpu_reference_triton_backend(monkeypatch)
    hidden = torch.randn(2, 4, 16, requires_grad=True)
    weight = torch.randn(19, 16, requires_grad=True)
    bias = torch.randn(19, requires_grad=True)
    labels = torch.full((2, 4), -100, dtype=torch.long)

    logprobs, entropy = linear_cross_entropy(
        hidden,
        weight,
        labels,
        reduction=reduction,
        bias=bias,
        impl_backend="triton",
    )
    assert calls["fwd_rows"] == []
    assert torch.all(entropy == 0)
    if reduction == "none":
        assert logprobs.shape == (2, 4) and torch.all(logprobs == 0)
    elif reduction == "sum":
        assert logprobs.ndim == 0 and logprobs.item() == 0.0
    else:
        assert logprobs.ndim == 0 and torch.isnan(logprobs)

    dlp = torch.ones_like(logprobs)
    dent = torch.ones_like(entropy)
    dh, dw, db = torch.autograd.grad((logprobs, entropy), (hidden, weight, bias), (dlp, dent))
    assert calls["bwd_rows"] == []
    assert torch.all(dh == 0)
    assert torch.all(dw == 0)
    assert torch.all(db == 0)


def test_triton_lce_multilabel_topk_compaction_and_dense_fast_path(monkeypatch):
    calls = _install_cpu_reference_triton_backend(monkeypatch)
    torch.manual_seed(11)
    hidden = torch.randn(2, 5, 16, requires_grad=True)
    weight = torch.randn(23, 16, requires_grad=True)
    target_labels = torch.tensor([[1, -100, 4, -100, 7], [-100, 2, -100, -100, 9]], dtype=torch.long)
    topk_labels = torch.randint(0, 23, (2, 5, 3), dtype=torch.long)

    lp, topk_lp, ent = fused_linear_cross_entropy_forward(
        hidden,
        weight,
        target_labels,
        0.9,
        "triton",
        topk_labels=topk_labels,
    )
    assert calls["fwd_rows"] == [5]
    valid = target_labels != -100
    assert torch.all(lp[~valid] == 0)
    assert torch.all(topk_lp[~valid] == 0)
    assert torch.all(ent[~valid] == 0)

    loss = lp.sum() + 0.3 * topk_lp.sum() + 0.1 * ent.sum()
    loss.backward()
    assert calls["bwd_rows"] == [5]
    assert torch.all(hidden.grad[~valid] == 0)

    # Dense fast path (no ignored tokens): executes all 10 rows with zero compaction overhead.
    calls["fwd_rows"].clear()
    dense_targets = torch.randint(0, 23, (2, 5), dtype=torch.long)
    linear_cross_entropy(hidden.detach(), weight.detach(), dense_targets, impl_backend="triton")
    assert calls["fwd_rows"] == [10]


def test_tilelang_lce_compaction_and_all_ignored_on_cpu(monkeypatch):
    calls = {"fwd_rows": [], "bwd_rows": []}

    def make_fwd_mainloop(*_args, **_kwargs):
        def _run(
            hidden,
            weight,
            labels,
            bias_fp32,
            inv_temp,
            inv_softcap,
            softcap_val,
            vocab_start,
            partial_max,
            partial_sum,
            partial_weighted_sum,
            target_logits,
        ):
            del vocab_start
            calls["fwd_rows"].append(hidden.shape[0])
            raw = hidden.float() @ weight.float().T
            if bias_fp32.numel() == weight.shape[0]:
                raw = raw + bias_fp32.unsqueeze(0)
            if softcap_val > 0.0:
                raw = torch.tanh(raw * inv_softcap) * softcap_val
            scaled = raw * inv_temp
            partial_max.fill_(-float("inf"))
            partial_sum.zero_()
            partial_weighted_sum.zero_()
            mx = scaled.max(dim=-1).values
            ex = torch.exp(scaled - mx.unsqueeze(-1))
            partial_max[:, 0] = mx
            partial_sum[:, 0] = ex.sum(dim=-1)
            partial_weighted_sum[:, 0] = (ex * scaled).sum(dim=-1)
            target_logits.copy_(scaled.gather(-1, labels))

        return _run

    def make_fwd_finalize_local(*_args, **_kwargs):
        def _run(
            partial_max,
            partial_sum,
            partial_weighted_sum,
            target_logits,
            logprobs,
            entropy,
            max_logits,
            sum_exp,
            mean_logits,
        ):
            mx = partial_max[:, 0]
            se = partial_sum[:, 0]
            ws = partial_weighted_sum[:, 0]
            lse = mx + torch.log(se)
            ml = ws / se
            max_logits.copy_(mx)
            sum_exp.copy_(se)
            mean_logits.copy_(ml)
            entropy.copy_(lse - ml)
            logprobs.copy_(target_logits - lse.unsqueeze(-1))

        return _run

    def make_bwd_dlogits(*_args, **_kwargs):
        def _run(
            hidden,
            weight,
            labels,
            bias_fp32,
            max_logits,
            sum_exp,
            mean_logits,
            grad_logprobs,
            grad_entropy,
            inv_temp,
            inv_softcap,
            softcap_val,
            vocab_start,
            vocab_offset,
            dlogits_valid,
        ):
            del vocab_start
            calls["bwd_rows"].append(hidden.shape[0])
            valid_v = dlogits_valid.shape[1]
            w_slice = weight[vocab_offset : vocab_offset + valid_v].float()
            raw = hidden.float() @ w_slice.T
            if bias_fp32.numel() == weight.shape[0]:
                raw = raw + bias_fp32[vocab_offset : vocab_offset + valid_v].unsqueeze(0)
            pre_tanh = raw * inv_softcap if softcap_val > 0.0 else None
            if softcap_val > 0.0:
                raw = torch.tanh(pre_tanh) * softcap_val
            scaled = raw * inv_temp
            probs = torch.exp(scaled - max_logits.unsqueeze(-1)) / sum_exp.unsqueeze(-1)
            dl = -grad_logprobs.sum(dim=-1, keepdim=True) * probs
            for k in range(labels.shape[1]):
                in_chunk = (labels[:, k] >= vocab_offset) & (labels[:, k] < vocab_offset + valid_v)
                if in_chunk.any():
                    rows = torch.nonzero(in_chunk, as_tuple=False).squeeze(-1)
                    cols = labels[rows, k] - vocab_offset
                    dl[rows, cols] += grad_logprobs[rows, k]
            dl = dl + grad_entropy.unsqueeze(-1) * probs * (mean_logits.unsqueeze(-1) - scaled)
            dl = dl * inv_temp
            if softcap_val > 0.0:
                dl = dl * (1.0 - torch.tanh(pre_tanh) ** 2)
            dlogits_valid.copy_(dl.to(dlogits_valid.dtype))

        return _run

    stub = SimpleNamespace(
        linear_cross_entropy_fwd_mainloop=make_fwd_mainloop,
        linear_cross_entropy_fwd_finalize_local=make_fwd_finalize_local,
        linear_cross_entropy_bwd_dlogits=make_bwd_dlogits,
    )
    orig_addmm = torch.addmm

    def _cpu_addmm(inp, mat1, mat2, *, beta=1, alpha=1, out_dtype=None, out=None):
        del out_dtype
        return orig_addmm(inp, mat1, mat2, beta=beta, alpha=alpha, out=out)

    monkeypatch.setattr(tilelang_lce_mod, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(tilelang_lce_mod, "_cuda_arch_tier", lambda *_a, **_kw: "generic")
    monkeypatch.setattr(tilelang_lce_mod, "_get_backend_kernels", lambda _dev: stub)
    monkeypatch.setattr(torch, "addmm", _cpu_addmm)

    torch.manual_seed(23)
    hidden = torch.randn(2, 5, 16, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(21, 16, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(21, dtype=torch.float32, requires_grad=True)
    labels = torch.tensor([[3, -100, 7, -100, 11], [-100, -100, 5, -100, -100]], dtype=torch.long)

    lp, ent = tilelang_lce_mod.linear_cross_entropy(
        hidden,
        weight,
        labels,
        0.85,
        None,
        bias,
        15.0,
        -100,
    )
    assert calls["fwd_rows"] == [4]
    active_mask = labels != -100

    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)
    scaled = torch.tanh((h_ref @ w_ref.T + b_ref) / 15.0) * 15.0 / 0.85
    ref_lp = -F.cross_entropy(scaled.reshape(-1, 21), labels.reshape(-1), ignore_index=-100, reduction="none").view(
        2, 5
    )
    probs = torch.softmax(scaled, dim=-1)
    ref_ent = (torch.logsumexp(scaled, dim=-1) - (probs * scaled).sum(dim=-1)) * active_mask

    torch.testing.assert_close(lp, ref_lp, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ent, ref_ent, atol=1e-5, rtol=1e-5)

    dlp = torch.randn_like(lp)
    dent = torch.randn_like(ent)
    dh, dw, db = torch.autograd.grad((lp, ent), (hidden, weight, bias), (dlp, dent))
    ref_dh, ref_dw, ref_db = torch.autograd.grad(
        (ref_lp, ref_ent), (h_ref, w_ref, b_ref), (dlp * active_mask, dent * active_mask)
    )
    assert calls["bwd_rows"] == [4]
    assert torch.all(dh[~active_mask] == 0)
    torch.testing.assert_close(dh, ref_dh, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dw, ref_dw, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(db, ref_db, atol=1e-5, rtol=1e-5)

    # All-ignored fast path: zero kernel calls, zero outputs, zero grads.
    calls["fwd_rows"].clear()
    calls["bwd_rows"].clear()
    all_ign = torch.full((2, 5), -100, dtype=torch.long)
    lp0, ent0 = tilelang_lce_mod.linear_cross_entropy(hidden, weight, all_ign, 1.0, None, bias, None, -100)
    assert calls["fwd_rows"] == []
    assert torch.all(lp0 == 0) and torch.all(ent0 == 0)
    dh0, dw0, db0 = torch.autograd.grad(
        (lp0, ent0), (hidden, weight, bias), (torch.ones_like(lp0), torch.ones_like(ent0))
    )
    assert calls["bwd_rows"] == []
    assert torch.all(dh0 == 0) and torch.all(dw0 == 0) and torch.all(db0 == 0)


def test_build_masked_targets_and_fsdp_veomni_shift_labels_align_with_losses(monkeypatch):
    veomni_mods = (
        "veomni",
        "veomni.arguments",
        "veomni.distributed",
        "veomni.distributed.offloading",
        "veomni.distributed.torch_parallelize",
        "veomni.models",
        "veomni.models.auto",
        "veomni.models.checkpoint",
        "veomni.optim",
        "veomni.utils",
        "veomni.utils.moe_router_replay",
        "veomni.utils.seqlen_pos_transform_utils",
    )
    preloaded_ckpt = sys.modules.get("veomni.models.checkpoint")
    preloaded_root = sys.modules.get("veomni")
    if isinstance(preloaded_ckpt, MagicMock) or isinstance(preloaded_root, MagicMock):
        has_veomni = False
    else:
        try:
            has_veomni = importlib.util.find_spec("veomni.models.checkpoint") is not None
        except (ModuleNotFoundError, ValueError):
            has_veomni = False
    if not has_veomni:
        for _mod in veomni_mods:
            if _mod not in sys.modules:
                monkeypatch.setitem(sys.modules, _mod, MagicMock())
    from verl.workers.engine.veomni.transformer_impl import VeOmniEngineWithLMHead

    # Sample 0: prompt_len=2 ([10, 11]), response_len=4 ([12, 13, 14, 15]) with multi-turn mask [1, 0, 0, 1]
    # Sample 1: prompt_len=3 ([20, 21, 22]), response_len=2 ([23, 24]) with mask [0, 1]
    s0 = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long)
    s1 = torch.tensor([20, 21, 22, 23, 24], dtype=torch.long)
    input_ids = torch.nested.as_nested_tensor([s0, s1], layout=torch.jagged)
    pos_ids = torch.nested.as_nested_tensor([torch.arange(6), torch.arange(5)], layout=torch.jagged)
    prompts = torch.nested.as_nested_tensor([s0[:2], s1[:3]], layout=torch.jagged)
    responses = torch.nested.as_nested_tensor([s0[2:], s1[3:]], layout=torch.jagged)

    # 1. Jagged response-only loss_mask
    jagged_resp_mask = torch.nested.as_nested_tensor(
        [torch.tensor([1, 0, 0, 1]), torch.tensor([0, 1])],
        layout=torch.jagged,
    )
    # 2. 2D padded response-only loss_mask
    padded_resp_mask = torch.tensor([[1, 0, 0, 1], [0, 1, 0, 0]], dtype=torch.long)

    for loss_mask in (jagged_resp_mask, padded_resp_mask):
        data = TensorDict(
            {
                "input_ids": input_ids,
                "position_ids": pos_ids,
                "prompts": prompts,
                "responses": responses,
                "loss_mask": loss_mask,
            },
            batch_size=[2],
        )
        tu.assign_non_tensor(
            data,
            temperature=1.0,
            use_remove_padding=True,
            pad_mode=DatasetPadMode.NO_PADDING,
            use_fused_kernels=True,
            max_response_len=4,
        )

        engine = object.__new__(FSDPEngineWithLMHead)
        engine.pad_to_length = True
        engine.pad_to_length_bucket = 16
        engine.use_ulysses_sp = False
        engine.pass_packed_cu_seqlens = False

        model_inputs, output_args = engine.prepare_model_inputs(data)
        shift_labels = model_inputs["shift_labels"].squeeze(0)
        assert shift_labels.shape == (16,)
        # Trailing static pad_to_length suffix (11..15) is -100
        assert torch.all(shift_labels[11:] == FUSED_LCE_IGNORE_INDEX)
        # Unfused rolled labels in output_args remain non-negative for unfused callers
        assert torch.all(output_args["input_ids_rmpad_rolled"] >= 0)

        # Verify exact alignment with response_from_nested & no_padding_2_padding:
        # Active hidden states must carry the exact target token IDs predicted at active response slots!
        valid_shifted = shift_labels[:11]
        active_expected = torch.tensor(
            [
                -100,  # h0 -> predicts s0[1] (prompt)
                12,  # h1 -> predicts s0[2] (resp[0], mask=1)
                -100,  # h2 -> predicts s0[3] (resp[1] tool obs, mask=0)
                -100,  # h3 -> predicts s0[4] (resp[2] tool obs, mask=0)
                15,  # h4 -> predicts s0[5] (resp[3], mask=1)
                -100,  # h5 -> end of s0
                -100,  # h6 -> predicts s1[1] (prompt)
                -100,  # h7 -> predicts s1[2] (prompt)
                -100,  # h8 -> predicts s1[3] (resp[0] tool obs, mask=0)
                24,  # h9 -> predicts s1[4] (resp[1], mask=1)
                -100,  # h10 -> end of s1
            ],
            dtype=torch.long,
        )
        assert torch.equal(valid_shifted, active_expected)

        # Verify response_from_nested and no_padding_2_padding extract [12, -100, -100, 15] and [-100, 24]
        nested_shifted = torch.nested.nested_tensor_from_jagged(valid_shifted, offsets=input_ids.offsets())
        sliced_nested = response_from_nested(nested_shifted, jagged_resp_mask)
        assert torch.equal(sliced_nested.values(), torch.tensor([12, -100, -100, 15, -100, 24]))
        sliced_padded = no_padding_2_padding(nested_shifted, data)
        assert torch.equal(sliced_padded[0], torch.tensor([12, -100, -100, 15]))
        assert torch.equal(sliced_padded[1, :2], torch.tensor([-100, 24]))

        # VeOmniEngineWithLMHead must preserve the masked shift_labels from super().prepare_model_inputs
        ve_engine = object.__new__(VeOmniEngineWithLMHead)
        ve_engine.pad_to_length = True
        ve_engine.pad_to_length_bucket = 16
        ve_engine.use_ulysses_sp = False
        ve_engine.pass_packed_cu_seqlens = False
        ve_engine._router_replay = None
        with patch.object(VeOmniEngineWithLMHead, "_apply_veomni_input_transforms", lambda *_a, **_kw: None):
            ve_inputs, _ = ve_engine.prepare_model_inputs(data)
        assert torch.equal(ve_inputs["shift_labels"].squeeze(0), shift_labels)

    # 3. Full-sequence MultiTurnSFTDataset jagged loss_mask (including active first token on sample 1:
    #    FSDPEngineWithLMHead must still set sample-end wrap positions to FUSED_LCE_IGNORE_INDEX).
    sft_mask = torch.nested.as_nested_tensor(
        [torch.tensor([0, 0, 1, 0, 0, 1]), torch.tensor([1, 0, 0, 1, 1])],
        layout=torch.jagged,
    )
    masked_sft_flat, is_resp = build_masked_unrolled_targets(input_ids, sft_mask)
    assert is_resp is False
    sft_data = TensorDict(
        {
            "input_ids": input_ids,
            "position_ids": pos_ids,
            "loss_mask": sft_mask,
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(
        sft_data,
        temperature=1.0,
        use_remove_padding=True,
        pad_mode=DatasetPadMode.NO_PADDING,
        use_fused_kernels=True,
    )
    sft_inputs, _ = engine.prepare_model_inputs(sft_data)
    sft_shift = sft_inputs["shift_labels"].squeeze(0)
    # Sample 0 ends at index 5 and sample 1 ends at index 10: both sample-end wrap slots must be -100!
    assert sft_shift[5].item() == FUSED_LCE_IGNORE_INDEX
    assert sft_shift[10].item() == FUSED_LCE_IGNORE_INDEX
    assert torch.all(sft_shift[11:] == FUSED_LCE_IGNORE_INDEX)

    masked_nested = build_masked_target_nested_ids(input_ids, jagged_resp_mask, data=data)
    assert masked_nested.is_nested
    assert torch.equal(
        masked_nested.values(),
        torch.tensor([-100, -100, 12, -100, -100, 15, -100, -100, -100, -100, 24]),
    )


def test_megatron_thd_preprocess_and_forward_step_mask_observation_and_padding_tokens(monkeypatch):
    import importlib.machinery
    import sys

    # Ensure tests pass both on macOS (without megatron-core) and Linux CPU CI (with real megatron-core).
    try:
        import megatron.core.parallel_state  # noqa: F401
    except ImportError:
        for mod_name in (
            "megatron",
            "megatron.core",
            "megatron.core.parallel_state",
            "megatron.core.packed_seq_params",
        ):
            if mod_name not in sys.modules:
                stub = type(sys)(mod_name)
                stub.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader=None)
                sys.modules[mod_name] = stub

        class _PackedSeqParams:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        sys.modules["megatron.core.packed_seq_params"].PackedSeqParams = _PackedSeqParams
        sys.modules["megatron.core"].parallel_state = sys.modules["megatron.core.parallel_state"]

    from verl.workers.engine.megatron.models import util as thd_util

    monkeypatch.setattr(thd_util.mpu, "get_tensor_model_parallel_world_size", lambda: 2, raising=False)
    monkeypatch.setattr(thd_util.mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(thd_util.mpu, "get_context_parallel_rank", lambda: 0, raising=False)
    monkeypatch.setattr(thd_util.mpu, "get_context_parallel_group", lambda: None, raising=False)

    # Sample 0: len=5 (padded to 6 for tp=2 -> 1 alignment pad), prompt=2, resp=3 with mask [1, 0, 1]
    # Sample 1: len=3 (padded to 4 for tp=2 + bucket=16 -> trailing pads), prompt=1, resp=2 with mask [0, 1]
    s0 = torch.tensor([101, 102, 103, 104, 105], dtype=torch.long)
    s1 = torch.tensor([201, 202, 203], dtype=torch.long)
    input_ids = torch.nested.as_nested_tensor([s0, s1], layout=torch.jagged)
    resp_mask = torch.nested.as_nested_tensor(
        [torch.tensor([1, 0, 1]), torch.tensor([0, 1])],
        layout=torch.jagged,
    )
    masked_targets = build_masked_target_nested_ids(input_ids, resp_mask)

    rolled_thd, packed_params, _ = thd_util.preprocess_thd_engine(
        masked_targets,
        pre_process=True,
        need_roll=True,
        pad_to_length_bucket=16,
        cp_layout="zigzag",
        pad_value=FUSED_LCE_IGNORE_INDEX,
    )
    assert rolled_thd.shape == (1, 16)
    # Only 3 active tokens exist across the entire 16-row padded THD buffer: 103, 105, 203!
    active_vals = rolled_thd[rolled_thd != FUSED_LCE_IGNORE_INDEX]
    assert torch.equal(active_vals, torch.tensor([103, 105, 203], dtype=torch.long))

    unpacked = thd_util.postprocess_thd_engine(
        rolled_thd,
        packed_params,
        input_ids,
        batch_size=2,
        post_process=True,
        cp_layout="zigzag",
    )
    sliced_resp = response_from_nested(unpacked, resp_mask)
    assert torch.equal(sliced_resp.values(), torch.tensor([103, -100, 105, -100, 203], dtype=torch.long))

    # Verify unpadded sample-end boundary (cp_size=1, tp=1) and zigzag/contiguous cp_size=2 padding rows
    # stay at FUSED_LCE_IGNORE_INDEX even when every sample's first token is unmasked!
    all_active = torch.nested.as_nested_tensor(
        [torch.tensor([11, 12, 13]), torch.tensor([21, 22])],
        layout=torch.jagged,
    )
    monkeypatch.setattr(thd_util.mpu, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    rolled_cp1, _, _ = thd_util.preprocess_thd_engine(
        all_active,
        pre_process=True,
        need_roll=True,
        cp_layout="zigzag",
        pad_value=FUSED_LCE_IGNORE_INDEX,
    )
    # Expected rolled targets for [11, 12, 13] + [21, 22]: [12, 13, -100, 22, -100]
    assert torch.equal(rolled_cp1.squeeze(0), torch.tensor([12, 13, -100, 22, -100], dtype=torch.long))

    monkeypatch.setattr(thd_util.mpu, "get_tensor_model_parallel_world_size", lambda: 2, raising=False)
    monkeypatch.setattr(thd_util.mpu, "get_context_parallel_world_size", lambda: 2, raising=False)
    if not getattr(thd_util, "_PACKED_SEQ_PARAMS_HAS_CP_PARTITION_MODE", False):
        monkeypatch.setattr(thd_util, "PackedSeqParams", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(thd_util, "_PACKED_SEQ_PARAMS_HAS_CP_PARTITION_MODE", True, raising=False)
    for layout in ("zigzag", "contiguous"):
        active_across_ranks = []
        for rank in (0, 1):
            monkeypatch.setattr(thd_util.mpu, "get_context_parallel_rank", lambda _r=rank: _r, raising=False)
            shard, _, _ = thd_util.preprocess_thd_engine(
                all_active,
                pre_process=True,
                need_roll=True,
                cp_layout=layout,
                pad_value=FUSED_LCE_IGNORE_INDEX,
            )
            active_across_ranks.extend(shard[shard != FUSED_LCE_IGNORE_INDEX].tolist())
        # Across both CP shards, ONLY the 3 real next-token targets (12, 13, 22) may be active!
        assert sorted(active_across_ranks) == [12, 13, 22]


@pytest.mark.parametrize("topk", [1, 4])
def test_rocm_gluon_wrapper_compacts_ignore_index_and_handles_all_ignored(topk: int):
    from verl.workers.kernel.linear_cross_entropy import _call_rocm_gluon_with_ignore_index

    seen_rows: list[int] = []

    def fake_rocm_gluon_lce(hidden, weight, labels, temperature, dist_process_group, bias, softcap):
        del dist_process_group
        seen_rows.append(hidden.shape[0])
        raw = hidden.float() @ weight.float().T
        if bias is not None:
            raw = raw + bias.float().unsqueeze(0)
        scaled = (torch.tanh(raw / softcap) * softcap if softcap is not None else raw) / temperature
        lse = torch.logsumexp(scaled, dim=-1)
        probs = torch.softmax(scaled, dim=-1)
        ent = lse - (probs * scaled).sum(dim=-1)
        if labels.ndim == 1:
            lp = scaled.gather(-1, labels.long().unsqueeze(-1)).squeeze(-1) - lse
        else:
            lp = scaled.gather(-1, labels.long()) - lse.unsqueeze(-1)
        return lp, ent

    torch.manual_seed(31 + topk)
    hidden = torch.randn(2, 5, 12, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(23, 12, dtype=torch.bfloat16, requires_grad=True)
    bias = torch.randn(23, dtype=torch.bfloat16, requires_grad=True)
    raw_labels = torch.randint(0, 23, (2, 5) if topk == 1 else (2, 5, topk), dtype=torch.long)
    active_mask = torch.tensor([[False, True, False, False, True], [True, False, False, True, False]])
    labels = raw_labels.clone()
    if topk == 1:
        labels[~active_mask] = -100
    else:
        labels[~active_mask, 0] = -100

    lp, ent = _call_rocm_gluon_with_ignore_index(
        fake_rocm_gluon_lce, hidden, weight, labels, 0.9, None, bias, 15.0, -100
    )
    assert seen_rows == [4]
    assert torch.all(lp[~active_mask] == 0)
    assert torch.all(ent[~active_mask] == 0)

    dlp = torch.randn_like(lp) * 0.2
    dent = torch.randn_like(ent) * 0.2
    dh, dw, db = torch.autograd.grad((lp, ent), (hidden, weight, bias), (dlp, dent))

    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)
    lp_ref, ent_ref = fake_rocm_gluon_lce(
        h_ref.reshape(10, 12),
        w_ref,
        raw_labels.reshape(10) if topk == 1 else raw_labels.reshape(10, topk),
        0.9,
        None,
        b_ref,
        15.0,
    )
    mask_lp = active_mask if topk == 1 else active_mask.unsqueeze(-1)
    lp_ref = lp_ref.reshape_as(lp) * mask_lp
    ent_ref = ent_ref.reshape_as(ent) * active_mask
    dh_ref, dw_ref, db_ref = torch.autograd.grad((lp_ref, ent_ref), (h_ref, w_ref, b_ref), (dlp, dent))

    torch.testing.assert_close(lp, lp_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ent, ent_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dh, dh_ref, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(dw, dw_ref, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(db, db_ref, atol=1e-3, rtol=1e-3)

    # All-ignored shard produces finite zero outputs and zero gradients without invoking kernel,
    # even when uninitialized padding hidden states contain NaN/Inf.
    seen_rows.clear()
    hidden_nan = hidden.detach().clone()
    hidden_nan[0, 0, 0] = float("nan")
    hidden_nan[0, 0, 1] = float("inf")
    hidden_nan.requires_grad_(True)
    all_ignored = torch.full_like(labels, -100)
    lp_z, ent_z = _call_rocm_gluon_with_ignore_index(
        fake_rocm_gluon_lce, hidden_nan, weight, all_ignored, 0.9, None, bias, 15.0, -100
    )
    assert seen_rows == []
    assert torch.all(lp_z == 0) and torch.all(ent_z == 0)
    dh_z, dw_z, db_z = torch.autograd.grad(
        (lp_z, ent_z), (hidden_nan, weight, bias), (torch.ones_like(lp_z), torch.ones_like(ent_z))
    )
    assert torch.all(dh_z == 0) and torch.all(dw_z == 0) and torch.all(db_z == 0)
