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

"""Explicit varlen ``FlashAttentionKwargs`` for packed micro-batches in the FSDP engine.

``build_flash_attn_varlen_kwargs`` must describe exactly the segmentation that transformers would
otherwise re-derive from ``position_ids`` in every attention layer, so these tests compare it with
``prepare_fa_kwargs_from_position_ids`` on the same packed layout, including the right-pad segment
appended by ``pad_packed_inputs``.

The ``veomni.*`` imports done by ``transformer_impl`` at module load are stubbed with ``MagicMock``
as in ``test_packed_pad_to_length_on_cpu.py``.
"""

import sys
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from transformers.modeling_flash_attention_utils import prepare_fa_kwargs_from_position_ids

for _mod in (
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
):
    sys.modules.setdefault(_mod, MagicMock())

from verl.workers.engine.fsdp.models.fused_kernel import fused_causal_lm_forward  # noqa: E402
from verl.workers.engine.fsdp.transformer_impl import _supports_flash_attn_varlen_kwargs  # noqa: E402
from verl.workers.engine.utils import build_flash_attn_varlen_kwargs, pad_packed_inputs  # noqa: E402


def _packed_position_ids(seqlens: list[int]) -> torch.Tensor:
    """Build packed 1D position IDs restarting from 0 for each sequence."""
    return torch.cat([torch.arange(n) for n in seqlens]).unsqueeze(0)


def _cu_seqlens(seqlens: list[int]) -> torch.Tensor:
    """Build cumulative sequence-length offsets from individual sequence lengths."""
    return torch.tensor([0, *seqlens]).cumsum(0)


@pytest.mark.parametrize(
    "seqlens, pad_size",
    [
        ([5, 3], 0),
        ([5, 3], 4),
        ([1, 7, 1, 2], 0),
        ([1, 7, 1, 2], 9),
        ([16], 0),
        ([16], 3),
    ],
)
def test_matches_boundaries_derived_from_position_ids(seqlens, pad_size):
    """Explicit varlen kwargs must match transformers' position_ids-derived boundaries."""
    input_ids = torch.ones(1, sum(seqlens), dtype=torch.long)
    _, position_ids = pad_packed_inputs(input_ids, _packed_position_ids(seqlens), pad_size)
    (ref_cu_q, ref_cu_k), (ref_max_q, ref_max_k) = prepare_fa_kwargs_from_position_ids(position_ids)

    kwargs = build_flash_attn_varlen_kwargs(_cu_seqlens(seqlens), pad_size=pad_size)

    assert kwargs["cu_seq_lens_q"].dtype == torch.int32
    assert torch.equal(kwargs["cu_seq_lens_q"], ref_cu_q)
    assert torch.equal(kwargs["cu_seq_lens_k"], ref_cu_k)
    # Python ints, so neither transformers nor flash-attn needs a device sync to read them.
    assert type(kwargs["max_length_q"]) is int and type(kwargs["max_length_k"]) is int
    assert kwargs["max_length_q"] == kwargs["max_length_k"] == int(ref_max_q) == int(ref_max_k)


def test_empty_micro_batch_passes_nothing():
    """An empty micro-batch should emit no varlen flash-attention kwargs."""
    assert build_flash_attn_varlen_kwargs(torch.zeros(1, dtype=torch.long)) == {}


def _kwargs_forward(input_ids=None, **kwargs):
    """Dummy forward accepting arbitrary keyword arguments."""
    return input_ids, kwargs


def _explicit_varlen_forward(
    input_ids=None,
    cu_seq_lens_q=None,
    cu_seq_lens_k=None,
    max_length_q=None,
    max_length_k=None,
):
    """Dummy forward accepting all four explicit varlen flash-attention kwargs."""
    return input_ids, cu_seq_lens_q, cu_seq_lens_k, max_length_q, max_length_k


def _strict_forward(input_ids=None, position_ids=None):
    """Dummy forward rejecting extra keyword arguments."""
    return input_ids, position_ids


def _module(attn_implementation, forward=_kwargs_forward, inner_forward=None, **config_kwargs):
    """Build a minimal fake module with configurable attention implementation and forward signatures."""
    attrs = {
        "config": SimpleNamespace(_attn_implementation=attn_implementation, **config_kwargs),
        "forward": forward,
    }
    if inner_forward is not None:
        attrs["model"] = SimpleNamespace(forward=inner_forward)
    return SimpleNamespace(**attrs)


@pytest.mark.parametrize("attn_implementation", ["flash_attention_2", "flash_attention_3"])
def test_enabled_for_text_models_on_flash_attention(attn_implementation):
    """Text models on flash_attention_2/3 with compatible forwards should be enabled."""
    assert _supports_flash_attn_varlen_kwargs(_module(attn_implementation))


def test_enabled_when_forward_accepts_explicit_varlen_kwargs():
    """Models declaring all four varlen parameters explicitly should be enabled."""
    assert _supports_flash_attn_varlen_kwargs(_module("flash_attention_2", forward=_explicit_varlen_forward))


@pytest.mark.parametrize("attn_implementation", ["sdpa", "eager", "flex_attention", None])
def test_disabled_for_other_attention_implementations(attn_implementation):
    """Non-flash-attention implementations should remain disabled."""
    assert not _supports_flash_attn_varlen_kwargs(_module(attn_implementation))


def test_disabled_for_vision_language_models():
    """Vision-language models with vision_config should remain disabled."""
    assert not _supports_flash_attn_varlen_kwargs(_module("flash_attention_2", vision_config=SimpleNamespace()))


def test_disabled_without_a_config():
    """Modules without a config object should remain disabled."""
    assert not _supports_flash_attn_varlen_kwargs(SimpleNamespace(forward=_kwargs_forward))


def test_disabled_when_forward_rejects_varlen_kwargs():
    """Custom models whose forward does not accept **kwargs or the varlen keys should be disabled."""
    assert not _supports_flash_attn_varlen_kwargs(_module("flash_attention_2", forward=_strict_forward))


def test_disabled_when_forward_missing_or_uninspectable():
    """Modules without a callable or inspectable forward should be disabled."""
    assert not _supports_flash_attn_varlen_kwargs(_module("flash_attention_2", forward=None))
    assert not _supports_flash_attn_varlen_kwargs(_module("flash_attention_2", forward=int))


def test_fused_forward_checks_underlying_model_signature():
    """Fused forwards accept **kwargs themselves, so gating must inspect the inner model forward."""
    compat_mod = _module("flash_attention_2", inner_forward=_kwargs_forward)
    compat_mod.forward = MethodType(fused_causal_lm_forward, compat_mod)
    assert _supports_flash_attn_varlen_kwargs(compat_mod)

    incompat_mod = _module("flash_attention_2", inner_forward=_strict_forward)
    incompat_mod.forward = MethodType(fused_causal_lm_forward, incompat_mod)
    assert not _supports_flash_attn_varlen_kwargs(incompat_mod)

    no_inner_mod = _module("flash_attention_2")
    no_inner_mod.forward = MethodType(fused_causal_lm_forward, no_inner_mod)
    assert not _supports_flash_attn_varlen_kwargs(no_inner_mod)


def test_unfused_wrapper_checks_underlying_model_signature():
    """Standard wrappers with an inner model whose forward rejects varlen kwargs should be disabled."""
    assert not _supports_flash_attn_varlen_kwargs(
        _module("flash_attention_2", forward=_kwargs_forward, inner_forward=_strict_forward)
    )
    assert _supports_flash_attn_varlen_kwargs(
        _module("flash_attention_2", forward=_kwargs_forward, inner_forward=_explicit_varlen_forward)
    )
