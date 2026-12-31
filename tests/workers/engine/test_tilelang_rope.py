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
"""Numerical and dispatch checks for packed TileLang RoPE."""

from unittest.mock import patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from verl.workers.engine.fsdp.models import rope


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "tokens,q_heads,k_heads,dim", [(1, 4, 1, 64), (257, 16, 8, 128), (129, 8, 8, 64), (33, 4, 1, 256)]
)
def test_tilelang_rope(tokens, q_heads, k_heads, dim):
    pytest.importorskip("tilelang")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16")
    torch.manual_seed(29)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    # Independent halves catch incorrectly treating the adjoint as a rotation by -theta.
    cos, sin = rand(1, tokens, dim), rand(1, tokens, dim)
    q, k = (rand(1, tokens, h, dim).transpose(1, 2).requires_grad_() for h in (q_heads, k_heads))
    assert rope._supported(q, k, cos, sin)
    assert not rope._supported(q, k, cos, sin.detach().requires_grad_())
    assert not rope._supported(q, k, cos[..., : dim // 2], sin[..., : dim // 2])
    assert not rope._supported(q.float(), k, cos, sin)
    expected = apply_rotary_pos_emb(q, k, cos, sin)
    actual = checkpoint(rope._RotaryQK.apply, q, k, cos, sin, use_reentrant=False)
    # Exercise a BHSD gradient and a broadcasted gradient.
    grads = (rand(*q.shape), rand(1).expand_as(k))
    ref = torch.autograd.grad(expected, (q, k), grads)
    got = torch.autograd.grad(actual, (q, k), grads, retain_graph=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    higher = torch.autograd.grad(actual, (q, k), grads, create_graph=True)
    torch.testing.assert_close(higher, ref, rtol=0, atol=0)


@pytest.mark.parametrize("cfg,cls", [(LlamaConfig, LlamaForCausalLM), (Qwen3Config, Qwen3ForCausalLM)])
def test_rope_scoped_to_one_model(cfg, cls, monkeypatch):
    import sys

    config = cfg(
        hidden_size=64,
        intermediate_size=128,
        head_dim=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=64,
        use_cache=False,
    )
    a, b = cls(config), cls(config)
    b.load_state_dict(a.state_dict())
    module = sys.modules[cls.__module__]
    monkeypatch.setattr(module, "apply_rotary_pos_emb", module.apply_rotary_pos_emb)
    rope.patch_tilelang_rope(a)
    rope.patch_tilelang_rope(a)
    a.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ids = torch.arange(8).unsqueeze(0)
    with patch.object(rope, "_supported", return_value=False) as check:
        ref = b(ids).logits
        check.assert_not_called()
        out = a(ids).logits
        out.sum().backward()
        assert check.call_count == 2
        assert not rope._ACTIVE.get()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
