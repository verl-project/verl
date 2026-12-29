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

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from verl.utils.distributed.device import get_device_name, is_device_available
from verl.workers.config.model import resolve_fused_kernel_backend
from verl.workers.engine.fsdp.models.fused_kernel import patch_forward_with_backends
from verl.workers.engine.fused_lm_head import (
    LMHeadPostprocessSpec,
    fused_linear_cross_entropy_forward,
    resolve_and_validate_fused_backend,
    resolve_effective_lce_params,
    resolve_hf_lm_head_postprocess,
    resolve_megatron_lm_head_postprocess,
    resolve_megatron_output_bias,
    validate_fused_backend_for_head,
)
from verl.workers.engine.veomni.utils.fused_kernel import patch_veomni_forward_with_backends

DEVICE_NAME = get_device_name()
if DEVICE_NAME == "npu":
    import megatron_adaptor  # noqa: F401


def _require_backend(backend: str) -> None:
    if DEVICE_NAME not in ("cuda", "npu") or not is_device_available():
        pytest.skip("A supported accelerator (CUDA GPU or Ascend NPU) is required")
    if backend == "tilelang":
        pytest.importorskip("tilelang")
        if resolve_fused_kernel_backend("auto") != "tilelang":
            pytest.skip("tilelang linear_cross_entropy backend is only supported on NVIDIA CUDA and Ascend 950")
    elif backend == "triton":
        pytest.importorskip("triton")


def _make_dummy_hf_model(
    *,
    vocab_size: int = 256,
    hidden_size: int = 128,
    bias: bool = False,
    model_type: str = "llama",
    vlm: bool = False,
    **config_kwargs,
) -> nn.Module:
    text_cfg = SimpleNamespace(model_type=model_type, vocab_size=vocab_size, hidden_size=hidden_size, **config_kwargs)
    if vlm:
        cfg = SimpleNamespace(
            model_type=f"{model_type}_vl",
            text_config=text_cfg,
            get_text_config=lambda: text_cfg,
        )
    else:
        cfg = SimpleNamespace(
            model_type=model_type,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            get_text_config=lambda: text_cfg,
            **config_kwargs,
        )

    class _BackboneTuple(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_size)
            self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
            if "lm_head_multiplier" in config_kwargs:
                self.lm_head_multiplier = config_kwargs["lm_head_multiplier"]

        def forward(self, input_ids=None, **_kwargs):
            h = self.proj(self.embed(input_ids))
            return (h,)

    class _DummyCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = cfg
            self.model = _BackboneTuple()
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=bias)
            if "logit_scale" in config_kwargs:
                self.logit_scale = config_kwargs["logit_scale"]

        def forward(self, input_ids=None, **_kwargs):
            h = self.model(input_ids=input_ids)[0]
            logits = self.lm_head(h)
            if "logit_scale" in config_kwargs:
                logits = logits * self.logit_scale
            if "lm_head_multiplier" in config_kwargs:
                logits = logits * self.model.lm_head_multiplier
            if "output_multiplier" in config_kwargs:
                logits = logits * config_kwargs["output_multiplier"]
            if "logits_scaling" in config_kwargs:
                if model_type in ("granite", "granite4_vision", "minicpm3"):
                    logits = logits / config_kwargs["logits_scaling"]
                elif model_type in ("hyperclovax", "hyperclovax_vision_v2"):
                    logits = logits * config_kwargs["logits_scaling"]
            softcap = config_kwargs.get("final_logit_softcapping")
            if softcap is not None:
                logits = torch.tanh(logits / softcap) * softcap
            return SimpleNamespace(logits=logits)

    return _DummyCausalLM()


def test_resolve_and_validate_fused_backend():
    assert resolve_and_validate_fused_backend("triton") == "triton"
    assert resolve_and_validate_fused_backend("TileLang") == "tilelang"
    assert resolve_and_validate_fused_backend("triton", use_liger=True) == "liger"
    assert resolve_and_validate_fused_backend("auto") in ("triton", "tilelang")
    assert resolve_and_validate_fused_backend(None) in ("triton", "tilelang")
    with pytest.raises(ValueError, match="Unsupported fused_kernels_backend"):
        resolve_and_validate_fused_backend("torch")


def test_resolve_hf_lm_head_postprocess_variants():
    # Plain Llama
    assert resolve_hf_lm_head_postprocess(_make_dummy_hf_model()) == LMHeadPostprocessSpec()

    # Gemma VLM (final_logit_softcapping on text_config)
    gemma_vlm = _make_dummy_hf_model(model_type="gemma4_text", vlm=True, final_logit_softcapping=30.0)
    assert resolve_hf_lm_head_postprocess(gemma_vlm) == LMHeadPostprocessSpec(softcap=30.0)

    # Cohere2 logit_scale
    cohere = _make_dummy_hf_model(model_type="cohere2", logit_scale=0.0625)
    assert resolve_hf_lm_head_postprocess(cohere) == LMHeadPostprocessSpec(pre_logit_scale=0.0625)

    # Falcon-H1 lm_head_multiplier
    falcon = _make_dummy_hf_model(model_type="falcon_h1", lm_head_multiplier=0.5)
    assert resolve_hf_lm_head_postprocess(falcon) == LMHeadPostprocessSpec(pre_logit_scale=0.5)

    # Granite / MiniCPM3 divide by logits_scaling
    granite = _make_dummy_hf_model(model_type="granite", logits_scaling=16.0)
    assert resolve_hf_lm_head_postprocess(granite) == LMHeadPostprocessSpec(pre_logit_scale=1.0 / 16.0)
    minicpm3 = _make_dummy_hf_model(model_type="minicpm3", logits_scaling=8.0)
    assert resolve_hf_lm_head_postprocess(minicpm3) == LMHeadPostprocessSpec(pre_logit_scale=1.0 / 8.0)

    # HyperCLOVA X multiplies by logits_scaling
    hyperclova = _make_dummy_hf_model(model_type="hyperclovax", logits_scaling=0.25)
    assert resolve_hf_lm_head_postprocess(hyperclova) == LMHeadPostprocessSpec(pre_logit_scale=0.25)

    # MuseGlimmer combines output_multiplier + final_logit_softcapping
    muse = _make_dummy_hf_model(
        model_type="muse_glimmer", vlm=True, output_multiplier=0.2, final_logit_softcapping=20.0
    )
    assert resolve_hf_lm_head_postprocess(muse) == LMHeadPostprocessSpec(pre_logit_scale=0.2, softcap=20.0)


def test_resolve_hf_lm_head_postprocess_fail_closed():
    # Unknown model_type with non-unit logits_scaling must fail closed
    unknown = _make_dummy_hf_model(model_type="mystery_llm", logits_scaling=4.0)
    with pytest.raises(NotImplementedError, match="Ambiguous `logits_scaling"):
        resolve_hf_lm_head_postprocess(unknown)

    # Unit logits_scaling is a no-op even on unknown model_type
    unknown_unit = _make_dummy_hf_model(model_type="mystery_llm", logits_scaling=1.0)
    assert resolve_hf_lm_head_postprocess(unknown_unit) == LMHeadPostprocessSpec()

    # Learnable tensor logit_scale
    dory_like = _make_dummy_hf_model(model_type="dory", logit_scale=nn.Parameter(torch.tensor(1.0)))
    with pytest.raises(NotImplementedError, match="tensor/learnable logit_scale"):
        resolve_hf_lm_head_postprocess(dory_like)

    # final_logits_bias
    seq2seq_like = _make_dummy_hf_model()
    seq2seq_like.final_logits_bias = torch.zeros(1, 256)
    with pytest.raises(NotImplementedError, match="final_logits_bias"):
        resolve_hf_lm_head_postprocess(seq2seq_like)

    # LoRA-wrapped lm_head
    lora_like = _make_dummy_hf_model()
    lora_like.lm_head.lora_A = nn.ModuleDict()
    with pytest.raises(NotImplementedError, match="LoRA-wrapped"):
        resolve_hf_lm_head_postprocess(lora_like)


def test_resolve_megatron_lm_head_postprocess_and_bias():
    assert (
        resolve_megatron_lm_head_postprocess(
            output_layer=SimpleNamespace(weight=torch.randn(8, 4)),
            config=SimpleNamespace(sequence_parallel=False),
        )
        == LMHeadPostprocessSpec()
    )

    # MuP only activates when use_mup is True, and applies post-softcap
    assert (
        resolve_megatron_lm_head_postprocess(config=SimpleNamespace(use_mup=False, mup_output_mult=0.25))
        == LMHeadPostprocessSpec()
    )
    assert resolve_megatron_lm_head_postprocess(
        config=SimpleNamespace(use_mup=True, mup_output_mult=0.25)
    ) == LMHeadPostprocessSpec(post_logit_scale=0.25)

    # MuP + final_logit_softcapping keeps MuP in post_logit_scale
    assert resolve_megatron_lm_head_postprocess(
        config=SimpleNamespace(use_mup=True, mup_output_mult=0.5, final_logit_softcapping=30.0)
    ) == LMHeadPostprocessSpec(pre_logit_scale=1.0, softcap=30.0, post_logit_scale=0.5)

    # Falcon-H1 and MuseGlimmer
    assert resolve_megatron_lm_head_postprocess(
        config=SimpleNamespace(lm_head_multiplier=0.5)
    ) == LMHeadPostprocessSpec(pre_logit_scale=0.5)
    assert resolve_megatron_lm_head_postprocess(
        config=SimpleNamespace(output_multiplier=0.2, final_logit_softcapping=20.0)
    ) == LMHeadPostprocessSpec(pre_logit_scale=0.2, softcap=20.0)

    # Bridge treats softcap == 0.0 as disabled
    assert (
        resolve_megatron_lm_head_postprocess(config=SimpleNamespace(final_logit_softcapping=0.0))
        == LMHeadPostprocessSpec()
    )

    # Bias resolution respects skip_bias_add
    bias_tensor = torch.randn(8)
    assert resolve_megatron_output_bias(SimpleNamespace(bias=bias_tensor, skip_bias_add=False)) is bias_tensor
    assert resolve_megatron_output_bias(SimpleNamespace(bias=bias_tensor, skip_bias_add=True)) is None

    # Fail-closed checks
    with pytest.raises(NotImplementedError, match="inkling2_unpadded_vocab_size"):
        resolve_megatron_lm_head_postprocess(
            config=SimpleNamespace(inkling2_final_logit_softcap=30.0, inkling2_unpadded_vocab_size=32000)
        )

    class _Ernie55MultimaxOutputLayer(nn.Module):
        pass

    with pytest.raises(NotImplementedError, match="_Ernie55MultimaxOutputLayer"):
        resolve_megatron_lm_head_postprocess(output_layer=_Ernie55MultimaxOutputLayer())


def test_validate_fused_backend_for_head_and_effective_lce_params():
    with pytest.raises(NotImplementedError, match="bias"):
        validate_fused_backend_for_head("liger", has_bias=True, spec=LMHeadPostprocessSpec())
    with pytest.raises(NotImplementedError, match="final_logit_softcapping"):
        validate_fused_backend_for_head("liger", has_bias=False, spec=LMHeadPostprocessSpec(softcap=30.0))

    # Liger still supports pure multiplicative logit scaling (folded into temperature)
    validate_fused_backend_for_head("liger", has_bias=False, spec=LMHeadPostprocessSpec(pre_logit_scale=0.5))

    # Pure pre-scale without softcap folds into temperature
    t_out, sc_out = resolve_effective_lce_params(0.8, LMHeadPostprocessSpec(pre_logit_scale=0.5))
    assert t_out == pytest.approx(1.6)
    assert sc_out is None

    # Pre-scale + softcap folds purely into (effective_temperature, effective_softcap)
    t_out, sc_out = resolve_effective_lce_params(0.8, LMHeadPostprocessSpec(pre_logit_scale=0.25, softcap=20.0))
    assert t_out == pytest.approx(3.2)
    assert sc_out == pytest.approx(80.0)

    # Pre-scale + softcap + post-scale (e.g. MuseGlimmer + Megatron MuP)
    t_out, sc_out = resolve_effective_lce_params(
        0.8,
        LMHeadPostprocessSpec(pre_logit_scale=0.2, softcap=20.0, post_logit_scale=0.5),
    )
    assert t_out == pytest.approx(8.0)
    assert sc_out == pytest.approx(100.0)


@pytest.mark.parametrize("backend", ["tilelang", "triton"])
def test_fused_linear_cross_entropy_pre_and_post_scale_with_softcap(backend):
    """Verify scalar folding matches eager `post * c * tanh((pre * (h @ W.T + b)) / c) / T` forward & backward."""
    _require_backend(backend)
    torch.manual_seed(42)
    num_tokens, hidden_size, vocab_size = 32, 128, 384
    pre_scale, softcap, post_scale, temperature = 0.25, 12.0, 0.4, 0.7

    hidden = (torch.randn(num_tokens, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.6).requires_grad_()
    weight = (torch.randn(vocab_size, hidden_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.2).requires_grad_()
    bias = (torch.randn(vocab_size, device=DEVICE_NAME, dtype=torch.bfloat16) * 0.5).requires_grad_()
    labels = torch.randint(0, vocab_size, (num_tokens,), device=DEVICE_NAME)
    topk_labels = torch.randint(0, vocab_size, (num_tokens, 4), device=DEVICE_NAME)

    spec = LMHeadPostprocessSpec(pre_logit_scale=pre_scale, softcap=softcap, post_logit_scale=post_scale)
    log_probs, topk_log_probs, entropy = fused_linear_cross_entropy_forward(
        hidden,
        weight,
        labels,
        temperature,
        backend,
        bias=bias,
        topk_labels=topk_labels,
        head_spec=spec,
    )

    hidden_ref = hidden.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    bias_ref = bias.detach().clone().requires_grad_()
    logits = (hidden_ref.float() @ weight_ref.float().T + bias_ref.float()) * pre_scale
    logits = torch.tanh(logits / softcap) * softcap
    logits = (logits * post_scale) / temperature
    ref_full = logits.log_softmax(-1)
    ref_lp = ref_full.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    ref_topk = ref_full.gather(-1, topk_labels)
    ref_ent = logits.logsumexp(-1) - (logits.softmax(-1) * logits).sum(-1)

    torch.testing.assert_close(log_probs.float(), ref_lp, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(topk_log_probs.float(), ref_topk, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(entropy.float(), ref_ent, atol=2e-2, rtol=2e-2)

    loss = -log_probs.mean() - 0.3 * topk_log_probs.mean() + 0.1 * entropy.mean()
    ref_loss = -ref_lp.mean() - 0.3 * ref_topk.mean() + 0.1 * ref_ent.mean()
    loss.backward()
    ref_loss.backward()

    torch.testing.assert_close(hidden.grad.float(), hidden_ref.grad.float(), atol=2e-2, rtol=3e-2)
    torch.testing.assert_close(weight.grad.float(), weight_ref.grad.float(), atol=2e-2, rtol=3e-2)
    torch.testing.assert_close(bias.grad.float(), bias_ref.grad.float(), atol=2e-2, rtol=3e-2)


@pytest.mark.parametrize("backend", ["tilelang", "triton"])
@pytest.mark.parametrize(
    ("model_type", "vlm", "bias", "extra_cfg"),
    [
        ("phi", False, True, {}),
        ("gemma4_text", True, False, {"final_logit_softcapping": 12.0}),
        ("granite", False, False, {"logits_scaling": 4.0}),
        ("hyperclovax", False, False, {"logits_scaling": 0.5}),
        ("muse_glimmer", True, True, {"output_multiplier": 0.25, "final_logit_softcapping": 15.0}),
    ],
)
def test_fsdp_patch_forward_with_backends_postprocess_matches_eager(backend, model_type, vlm, bias, extra_cfg):
    _require_backend(backend)
    torch.manual_seed(0)
    vocab_size, hidden_size = 384, 128
    model = _make_dummy_hf_model(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        bias=bias,
        model_type=model_type,
        vlm=vlm,
        **extra_cfg,
    ).to(DEVICE_NAME, dtype=torch.bfloat16)
    reference = _make_dummy_hf_model(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        bias=bias,
        model_type=model_type,
        vlm=vlm,
        **extra_cfg,
    ).to(DEVICE_NAME, dtype=torch.bfloat16)
    reference.load_state_dict(model.state_dict())

    patch_forward_with_backends(model, use_fused_kernels=True, fused_kernels_backend=backend)

    input_ids = torch.randint(0, vocab_size, (2, 16), device=DEVICE_NAME)
    shift_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    topk_labels = torch.randint(0, vocab_size, (2, 16, 4), device=DEVICE_NAME)
    temperature = 0.7

    out = model(input_ids=input_ids, shift_labels=shift_labels, topk_labels=topk_labels, temperature=temperature)
    ref_logits = (reference(input_ids=input_ids).logits.float()) / temperature
    ref_log_probs_full = ref_logits.log_softmax(-1)
    ref_log_probs = ref_log_probs_full.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    ref_topk_log_probs = ref_log_probs_full.gather(-1, topk_labels)
    ref_entropy = ref_logits.logsumexp(-1) - (ref_logits.softmax(-1) * ref_logits).sum(-1)

    torch.testing.assert_close(out.log_probs.float(), ref_log_probs, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out.topk_log_probs.float(), ref_topk_log_probs, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out.entropy.float(), ref_entropy, atol=2e-2, rtol=2e-2)

    loss = -out.log_probs.mean() - 0.2 * out.topk_log_probs.mean() + 0.05 * out.entropy.mean()
    ref_loss = -ref_log_probs.mean() - 0.2 * ref_topk_log_probs.mean() + 0.05 * ref_entropy.mean()
    loss.backward()
    ref_loss.backward()

    for (name, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        assert param.grad is not None, name
        torch.testing.assert_close(param.grad.float(), ref_param.grad.float(), atol=2e-2, rtol=3e-2, msg=name)


@pytest.mark.parametrize("backend", ["tilelang", "triton"])
def test_veomni_patch_forward_bias_scale_softcap_and_requires_hidden_states(backend):
    _require_backend(backend)
    torch.manual_seed(0)
    vocab_size, hidden_size = 384, 128
    softcap = 15.0
    output_multiplier = 0.3

    class _DummyVeOmniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                model_type="gemma3",
                final_logit_softcapping=softcap,
                output_multiplier=output_multiplier,
            )
            self.embed = nn.Embedding(vocab_size, hidden_size)
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=True)
            self.loss_function = None

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids=None, labels=None, **kwargs):
            h = self.embed(input_ids)
            if labels is not None and self.loss_function is not None:
                _, _, fused_linear_aux = self.loss_function(
                    logits=None, labels=labels, hidden_states=h, weights=self.lm_head.weight, **kwargs
                )
                return SimpleNamespace(
                    log_probs=fused_linear_aux.log_probs,
                    entropy=fused_linear_aux.entropy,
                    fused_linear_aux=fused_linear_aux,
                    topk_log_probs=None,
                )
            logits = self.lm_head(h) * output_multiplier
            logits = torch.tanh(logits / softcap) * softcap
            return SimpleNamespace(logits=logits)

    model = _DummyVeOmniModel().to(DEVICE_NAME, dtype=torch.bfloat16)
    reference = _DummyVeOmniModel().to(DEVICE_NAME, dtype=torch.bfloat16)
    reference.load_state_dict(model.state_dict())

    patch_veomni_forward_with_backends(model, use_fused_kernels=True, fused_kernels_backend=backend)

    # VeOmni fused path requires hidden_states to be provided
    with pytest.raises(AssertionError, match="hidden_states must be provided"):
        model.loss_function(
            logits=torch.zeros((2, 16, vocab_size), device=DEVICE_NAME),
            labels=torch.zeros((2, 16), dtype=torch.long, device=DEVICE_NAME),
            return_log_probs=True,
        )

    input_ids = torch.randint(0, vocab_size, (2, 16), device=DEVICE_NAME)
    shift_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    topk_labels = torch.randint(0, vocab_size, (2, 16, 4), device=DEVICE_NAME)
    temperature = 0.7

    out = model(
        input_ids=input_ids,
        labels=input_ids,
        shift_labels=shift_labels,
        topk_labels=topk_labels,
        temperature=temperature,
        return_log_probs=True,
    )
    ref_logits = reference(input_ids=input_ids).logits.float() / temperature
    ref_log_probs_full = ref_logits.log_softmax(-1)
    ref_log_probs = ref_log_probs_full.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    ref_topk_log_probs = ref_log_probs_full.gather(-1, topk_labels)
    ref_entropy = ref_logits.logsumexp(-1) - (ref_logits.softmax(-1) * ref_logits).sum(-1)

    torch.testing.assert_close(out.log_probs.float(), ref_log_probs, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out.topk_log_probs.float(), ref_topk_log_probs, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out.entropy.float(), ref_entropy, atol=2e-2, rtol=2e-2)

    loss = -out.log_probs.mean() - 0.2 * out.topk_log_probs.mean() + 0.05 * out.entropy.mean()
    ref_loss = -ref_log_probs.mean() - 0.2 * ref_topk_log_probs.mean() + 0.05 * ref_entropy.mean()
    loss.backward()
    ref_loss.backward()

    for (name, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        assert param.grad is not None, name
        torch.testing.assert_close(param.grad.float(), ref_param.grad.float(), atol=2e-2, rtol=3e-2, msg=name)
