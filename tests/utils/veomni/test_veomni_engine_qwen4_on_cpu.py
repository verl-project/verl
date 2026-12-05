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
"""VeOmni engine knobs Qwen4-Exp RL needs: batch invariance and the QAT / QSA kernel selectors."""

import dataclasses
import types

import pytest
import torch

pytest.importorskip("veomni")

from veomni.arguments import OpsImplementationConfig  # noqa: E402

from verl.workers.config.engine import VeOmniEngineConfig  # noqa: E402
from verl.workers.engine.veomni import transformer_impl  # noqa: E402

_NEW_SELECTORS = ("kv_round_implementation", "qsa_indexer_implementation", "linear_implementation")


def _model_config(use_fused_kernels=False):
    return types.SimpleNamespace(use_fused_kernels=use_fused_kernels)


def test_batch_invariant_installs_overrides_before_full_determinism(monkeypatch):
    calls = []
    monkeypatch.setattr(transformer_impl, "enable_batch_invariance", lambda: calls.append("bi"))
    monkeypatch.setattr(transformer_impl, "enable_full_determinism", lambda seed: calls.append(("fd", seed)))

    config = VeOmniEngineConfig(batch_invariant=True, full_determinism=True, seed=7)
    transformer_impl._apply_determinism_settings(config, _model_config())

    assert calls == ["bi", ("fd", 7)]


def test_batch_invariant_off_installs_nothing(monkeypatch):
    monkeypatch.setattr(transformer_impl, "enable_batch_invariance", lambda: pytest.fail("installed"))
    transformer_impl._apply_determinism_settings(VeOmniEngineConfig(), _model_config())


def test_batch_invariant_rejects_fused_kernels(monkeypatch):
    monkeypatch.setattr(transformer_impl, "enable_batch_invariance", lambda: pytest.fail("installed"))
    with pytest.raises(ValueError, match="use_fused_kernels"):
        transformer_impl._apply_determinism_settings(
            VeOmniEngineConfig(batch_invariant=True), _model_config(use_fused_kernels=True)
        )


def test_lm_head_engine_reuses_the_batch_invariant_log_prob_path():
    # VeOmniEngineWithLMHead.prepare_model_outputs only adds routing replay on top of super(); the next class in its
    # MRO that defines the method must be FSDPEngineWithLMHead, whose log-probs honour batch_invariant.
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    mro = transformer_impl.VeOmniEngineWithLMHead.__mro__
    owners = [cls for cls in mro[1:] if "prepare_model_outputs" in vars(cls)]
    assert owners[0] is FSDPEngineWithLMHead


@pytest.mark.parametrize(
    "field,value",
    [
        ("kv_round_implementation", "eager"),
        ("kv_round_implementation", "triton"),
        ("qsa_indexer_implementation", "eager"),
        ("linear_implementation", "eager"),
    ],
)
def test_qwen4_selectors_reach_veomni(field, value):
    accepted = {f.name for f in dataclasses.fields(OpsImplementationConfig)}
    if field not in accepted:
        pytest.skip(f"installed VeOmni has no {field}")
    ops = transformer_impl._build_ops_implementation_config(VeOmniEngineConfig(**{field: value}))
    assert getattr(ops, field) == value


def test_default_selectors_keep_veomni_defaults():
    ops = transformer_impl._build_ops_implementation_config(VeOmniEngineConfig())
    defaults = OpsImplementationConfig()
    for field in _NEW_SELECTORS:
        if hasattr(defaults, field):
            assert getattr(ops, field) == getattr(defaults, field)


def test_explicit_selector_unknown_to_veomni_is_rejected(monkeypatch):
    @dataclasses.dataclass
    class OldOpsConfig:
        attn_implementation: str = "flash_attention_2"

    monkeypatch.setattr(transformer_impl, "OpsImplementationConfig", OldOpsConfig)
    # Left at the verl default, an unknown selector is skipped ...
    transformer_impl._build_ops_implementation_config(VeOmniEngineConfig())
    # ... but asking for FP4 KV rounding on a VeOmni that cannot do it must fail loudly.
    with pytest.raises(ValueError, match="kv_round_implementation"):
        transformer_impl._build_ops_implementation_config(VeOmniEngineConfig(kv_round_implementation="triton"))


def _model_with_attention(model_type, kv_round_op):
    module = torch.nn.Module()
    module.config = types.SimpleNamespace(model_type=model_type)
    module.self_attn = torch.nn.Module()
    if kv_round_op:
        # How a VeOmni with the Qwen4-Exp patch holds its rounding op handle.
        module.self_attn.veomni_kv_round_fp4 = types.SimpleNamespace(op="kv_round")
    return module


@pytest.mark.parametrize("model_type", ["qwen4_exp", "qwen4_moe"])
@pytest.mark.parametrize("kv_round", ["eager", "triton"])
def test_kv_round_without_a_kv_round_op_in_qwen4_is_rejected(kv_round, model_type):
    config = VeOmniEngineConfig(kv_round_implementation=kv_round)
    with pytest.raises(ValueError, match="would be ignored"):
        transformer_impl._check_kv_round_is_applied(config, _model_with_attention(model_type, kv_round_op=False))


@pytest.mark.parametrize(
    "kv_round,model_type,kv_round_op",
    [("triton", "qwen4_exp", True), ("none", "qwen4_exp", False), ("triton", "deepseek_v4", False)],
)
def test_kv_round_check_accepts_wired_disabled_and_other_models(kv_round, model_type, kv_round_op):
    config = VeOmniEngineConfig(kv_round_implementation=kv_round)
    transformer_impl._check_kv_round_is_applied(config, _model_with_attention(model_type, kv_round_op))
