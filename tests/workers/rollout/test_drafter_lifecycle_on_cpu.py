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
"""0-GPU CPU tests for the standalone drafter lifecycle contract and state machine."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType, ModuleType, SimpleNamespace

import pytest

_OPTIONAL_RUNTIME_DEPS = frozenset({"transformers", "vllm", "ray", "sglang", "tensordict", "torch"})
_MODULE_NAME = "verl.workers.rollout.drafter_lifecycle"
_STANDALONE_NAME = "_standalone_drafter_lifecycle"
_MODULE_PATH = Path(__file__).resolve().parents[3] / "verl" / "workers" / "rollout" / "drafter_lifecycle.py"


def _load_drafter_lifecycle() -> ModuleType:
    """Import via package path, falling back to a private file load when optional deps are missing."""
    try:
        return importlib.import_module(_MODULE_NAME)
    except ModuleNotFoundError as exc:
        root_dep = (exc.name or "").split(".")[0]
        if root_dep not in _OPTIONAL_RUNTIME_DEPS or importlib.util.find_spec(root_dep) is not None:
            raise
    spec = importlib.util.spec_from_file_location(_STANDALONE_NAME, _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[_STANDALONE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(_STANDALONE_NAME, None)
        raise
    return module


_dl = _load_drafter_lifecycle()

DrafterKind = _dl.DrafterKind
DrafterLifecycleStateMachine = _dl.DrafterLifecycleStateMachine
DrafterLifecycleTransitionError = _dl.DrafterLifecycleTransitionError
DrafterTransitionRecord = _dl.DrafterTransitionRecord
DrafterWeightState = _dl.DrafterWeightState
NonMtpPolicy = _dl.NonMtpPolicy
ReloadModePolicy = _dl.ReloadModePolicy
SleepPolicy = _dl.SleepPolicy
SpeculationActivation = _dl.SpeculationActivation
SyncScope = _dl.SyncScope
_pattern_covers = _dl._pattern_covers
_patterns_cover_required = _dl._patterns_cover_required
actor_syncs_drafter = _dl.actor_syncs_drafter
build_speculation_activation = _dl.build_speculation_activation
get_drafter_lifecycle = _dl.get_drafter_lifecycle
is_speculation_active = _dl.is_speculation_active
parse_speculative_config = _dl.parse_speculative_config
resolve_drafter_kind = _dl.resolve_drafter_kind
resolve_drafter_plan = _dl.resolve_drafter_plan
resolve_effective_draft_load_format = _dl.resolve_effective_draft_load_format
resolve_effective_speculative_config = _dl.resolve_effective_speculative_config


def test_module_uses_stdlib_imports_only():
    tree = ast.parse(_MODULE_PATH.read_text(encoding="utf-8"), filename=str(_MODULE_PATH))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_roots.add(node.module.split(".")[0])

    non_stdlib = sorted(imported_roots - sys.stdlib_module_names)
    assert non_stdlib == []


def test_none_disabled_plan():
    plan = resolve_drafter_plan(rollout_load_format="dummy")
    assert plan.kind == DrafterKind.NONE
    assert plan.speculation_active is False
    assert plan.lifecycle.allow_dummy_load is True
    assert plan.lifecycle.sleep_policy == SleepPolicy.LEVEL_2_OK
    assert plan.lifecycle.sync_scope == SyncScope.NONE
    assert plan.lifecycle.reload_mode_policy == ReloadModePolicy.DIRECT_OK
    assert plan.lifecycle.external_update_entrypoint is None
    assert plan.lifecycle.require_spec_decode_metrics is False
    assert plan.resolved_sleep_level == 2
    assert plan.recommended_reload_mode == "direct"
    assert plan.enable_vllm_per_request_metrics is False
    assert plan.enable_sglang_draft_backup is False


@pytest.mark.parametrize("method", ["ngram", "ngram_gpu", "suffix", "prompt_lookup"])
def test_weightless_proposers(method: str):
    plan = resolve_drafter_plan(
        engine_kwargs={"vllm": {"speculative_config": {"method": method, "num_speculative_tokens": 3}}},
        rollout_load_format="dummy",
        actor_strategy="fsdp",
    )
    assert plan.kind == DrafterKind.WEIGHTLESS
    assert plan.speculation_active is True
    assert plan.lifecycle.allow_dummy_load is True
    assert plan.lifecycle.sleep_policy == SleepPolicy.LEVEL_2_OK
    assert plan.lifecycle.sync_scope == SyncScope.NONE
    assert plan.lifecycle.reload_mode_policy == ReloadModePolicy.DIRECT_OK
    assert plan.lifecycle.require_spec_decode_metrics is True
    assert plan.resolved_sleep_level == 2
    assert plan.recommended_reload_mode == "direct"
    assert plan.enable_vllm_per_request_metrics is True
    assert plan.enable_sglang_draft_backup is False


def test_weightless_on_sglang_skips_draft_backup():
    plan = resolve_drafter_plan(
        engine_kwargs={"sglang": {"speculative_config": {"method": "ngram"}}},
        backend="sglang",
        rollout_load_format="dummy",
    )
    assert plan.kind == DrafterKind.WEIGHTLESS
    assert plan.enable_vllm_per_request_metrics is False
    assert plan.enable_sglang_draft_backup is False
    assert plan.recommended_reload_mode is None


def test_mtp_training_only_stays_inactive():
    activation = build_speculation_activation(
        rollout_mtp={"enable": True, "enable_rollout": False, "method": "mtp"},
        backend="vllm",
    )
    assert activation.active is False
    assert activation.kind == DrafterKind.NONE
    assert activation.source == "none"
    assert is_speculation_active(rollout_mtp={"enable": True, "enable_rollout": False}) is False


def test_eagle3_defaults_mode_a_rejects_dummy():
    with pytest.raises(ValueError, match=r"rollout\.load_format=auto") as exc_info:
        resolve_drafter_plan(
            engine_kwargs={"vllm": {"speculative_config": {"method": "eagle3", "model": "/models/eagle3"}}},
            rollout_load_format="dummy",
            actor_strategy="fsdp",
            non_mtp_policy=NonMtpPolicy.MANAGE,
        )
    message = str(exc_info.value)
    assert "standalone" in message
    assert "rollout.load_format" in message
    assert "draft_load_config.load_format=auto" in message


def test_eagle3_preserve_only_without_real_load_still_rejected():
    with pytest.raises(ValueError, match="dummy"):
        resolve_drafter_plan(
            engine_kwargs={
                "vllm": {
                    "speculative_config": {"method": "eagle3"},
                    "sleep_preserve_parameter_names": ["draft.*"],
                }
            },
            rollout_load_format="dummy",
        )


def test_eagle3_load_only_and_working_auto_with_preserve():
    plan = resolve_drafter_plan(
        engine_kwargs={"vllm": {"speculative_config": {"method": "eagle3"}}},
        rollout_load_format="auto",
        actor_strategy="fsdp",
        supports_sleep_preserve_params=True,
    )
    assert plan.kind == DrafterKind.STANDALONE
    assert plan.lifecycle.sync_scope == SyncScope.EXTERNAL_HOOK
    assert plan.lifecycle.external_update_entrypoint == "start_draft_weight_update"
    assert plan.resolved_sleep_level == 2
    assert plan.resolved_sleep_preserve_patterns == ("draft.*",)
    assert plan.recommended_reload_mode == "layerwise"
    assert plan.enable_vllm_per_request_metrics is True
    assert plan.warnings == ()


def test_eagle3_mode_b_reject_unmanaged_keeps_mtp_and_weightless():
    with pytest.raises(ValueError, match="REJECT_UNMANAGED") as exc_info:
        resolve_drafter_plan(
            engine_kwargs={"vllm": {"speculative_config": {"method": "eagle3", "model": "/models/eagle3"}}},
            rollout_load_format="auto",
            non_mtp_policy=NonMtpPolicy.REJECT_UNMANAGED,
        )
    assert "eagle3" in str(exc_info.value)
    assert "verl-SpeCo" in str(exc_info.value)

    mtp_plan = resolve_drafter_plan(
        rollout_mtp={"enable": True, "enable_rollout": True, "method": "mtp"},
        actor_strategy="fsdp",
        rollout_load_format="auto",
        non_mtp_policy=NonMtpPolicy.REJECT_UNMANAGED,
    )
    assert mtp_plan.kind == DrafterKind.MTP

    weightless_plan = resolve_drafter_plan(
        engine_kwargs={"vllm": {"speculative_config": {"method": "ngram"}}},
        rollout_load_format="dummy",
        non_mtp_policy=NonMtpPolicy.REJECT_UNMANAGED,
    )
    assert weightless_plan.kind == DrafterKind.WEIGHTLESS


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2", "veomni", "torchtitan"])
@pytest.mark.parametrize("load_format", ["dummy", "dummy_dtensor"])
def test_non_megatron_mtp_rejects_dummy_variants(strategy: str, load_format: str):
    assert actor_syncs_drafter(DrafterKind.MTP, strategy) is False
    with pytest.raises(ValueError, match=strategy):
        resolve_drafter_plan(
            rollout_mtp={"enable": True, "enable_rollout": True, "method": "mtp"},
            actor_strategy=strategy,
            rollout_load_format=load_format,
        )


def test_fsdp_mtp_auto_direct_conflict_vs_layerwise_working():
    with pytest.raises(ValueError, match="VLLM_RELOAD_MODE=layerwise"):
        resolve_drafter_plan(
            rollout_mtp={"enable": True, "enable_rollout": True, "method": "mtp"},
            actor_strategy="fsdp",
            rollout_load_format="auto",
            explicit_reload_mode="direct",
        )

    plan = resolve_drafter_plan(
        rollout_mtp={"enable": True, "enable_rollout": True, "method": "mtp"},
        actor_strategy="fsdp",
        rollout_load_format="auto",
    )
    assert plan.kind == DrafterKind.MTP
    assert plan.lifecycle.actor_syncs_drafter is False
    assert plan.lifecycle.sync_scope == SyncScope.FROZEN_PRETRAINED
    assert plan.recommended_reload_mode == "layerwise"
    assert plan.resolved_sleep_level == 2
    assert plan.resolved_sleep_preserve_patterns == ("draft.*",)
    assert plan.enable_vllm_per_request_metrics is True


def test_megatron_mtp_allows_dummy_and_syncs_from_actor():
    assert actor_syncs_drafter(DrafterKind.MTP, "megatron") is True
    assert actor_syncs_drafter(DrafterKind.STANDALONE, "megatron") is False
    plan = resolve_drafter_plan(
        rollout_mtp={"enable": True, "enable_rollout": True, "method": "mtp"},
        actor_strategy="Megatron",
        rollout_load_format="dummy",
    )
    assert plan.lifecycle.actor_syncs_drafter is True
    assert plan.lifecycle.allow_dummy_load is True
    assert plan.lifecycle.sleep_policy == SleepPolicy.SLEEP_LEVEL_1
    assert plan.lifecycle.sync_scope == SyncScope.ACTOR_SYNCED
    assert plan.lifecycle.reload_mode_policy == ReloadModePolicy.DIRECT_OK
    assert plan.resolved_sleep_level == 1
    assert plan.recommended_reload_mode == "direct"


def test_get_drafter_lifecycle_rejects_actor_sync_for_non_mtp():
    with pytest.raises(ValueError, match="DrafterKind.MTP"):
        get_drafter_lifecycle(DrafterKind.STANDALONE, True)


def test_composable_phase0_speculation_activation_injection_and_immutability():
    nested_cfg = {"method": "eagle3", "draft_load_config": {"load_format": "auto"}, "tags": ["a"]}
    injected = SpeculationActivation(
        active=True,
        kind=DrafterKind.STANDALONE,
        speculative_config=nested_cfg,
        source="phase0_shared_predicate",
    )
    nested_cfg["draft_load_config"]["load_format"] = "dummy"
    nested_cfg["tags"].append("mutated")
    assert isinstance(injected.speculative_config, MappingProxyType)
    assert injected.speculative_config["draft_load_config"]["load_format"] == "auto"
    assert injected.speculative_config["tags"] == ("a",)

    plan = resolve_drafter_plan(
        activation=injected,
        rollout_load_format="dummy",
        actor_strategy="fsdp",
    )
    assert plan.kind == DrafterKind.STANDALONE
    assert plan.speculation_active is True
    assert plan.effective_draft_load_format == "auto"
    assert plan.draft_load_format_source == "speculative_config.draft_load_config.load_format"

    with pytest.raises(ValueError, match="Inconsistent SpeculationActivation"):
        SpeculationActivation(active=True, kind=DrafterKind.NONE)
    with pytest.raises(ValueError, match="Inconsistent SpeculationActivation"):
        SpeculationActivation(active=False, kind=DrafterKind.MTP)
    with pytest.raises(ValueError, match="must be a bool"):
        SpeculationActivation(active=1, kind=DrafterKind.MTP)  # type: ignore[arg-type]


def test_draft_load_config_precedence_and_backend_none_handling():
    plan = resolve_drafter_plan(
        engine_kwargs={
            "vllm": {
                "speculative_config": {
                    "method": "eagle3",
                    "draft_load_config": {"load_format": "auto"},
                }
            }
        },
        rollout_load_format="dummy",
    )
    assert plan.effective_draft_load_format == "auto"
    assert plan.draft_load_format_source == "speculative_config.draft_load_config.load_format"

    # Auto-parsing draft_load_config when resolved_spec is omitted (P2-2b)
    fmt_auto, src_auto = resolve_effective_draft_load_format(
        rollout_load_format="dummy",
        engine_kwargs={
            "vllm": {
                "speculative_config": {
                    "method": "eagle3",
                    "draft_load_config": {"load_format": "auto"},
                }
            }
        },
        backend="vllm",
    )
    assert (fmt_auto, src_auto) == ("auto", "speculative_config.draft_load_config.load_format")

    with pytest.raises(ValueError, match=r"speculative_config\.draft_load_config\.load_format"):
        resolve_drafter_plan(
            engine_kwargs={
                "vllm": {
                    "speculative_config": {
                        "method": "eagle3",
                        "draft_load_config": {"load_format": "dummy"},
                    }
                }
            },
            rollout_load_format="auto",
        )

    # Blank hyphen key must not mask underscore key (P2-2a)
    fmt_blank, src_blank = resolve_effective_draft_load_format(
        rollout_load_format="auto",
        engine_kwargs={"vllm": {"load-format": "   ", "load_format": "dummy"}},
        backend="vllm",
    )
    assert (fmt_blank, src_blank) == ("dummy", "engine_kwargs.vllm.load_format")

    # Non-string load_format must fail fast (P2-2c)
    with pytest.raises(ValueError, match="must be a string or None"):
        resolve_effective_draft_load_format(
            rollout_load_format="auto",
            engine_kwargs={"vllm": {"load_format": 123}},
            backend="vllm",
        )

    fmt, src = resolve_effective_draft_load_format(
        rollout_load_format="dummy",
        engine_kwargs={"vllm": {"load_format": "safetensors", "load-format": "auto"}},
        backend="vllm",
    )
    assert (fmt, src) == ("auto", "engine_kwargs.vllm.load_format")

    fmt_vllm_none, src_vllm_none = resolve_effective_draft_load_format(
        rollout_load_format="auto",
        engine_kwargs={"vllm": {"load_format": None}},
        backend="vllm",
    )
    assert (fmt_vllm_none, src_vllm_none) == ("auto", "rollout.load_format")

    fmt_sglang_none, src_sglang_none = resolve_effective_draft_load_format(
        rollout_load_format="auto",
        engine_kwargs={"sglang": {"load_format": None}},
        backend="sglang",
    )
    assert (fmt_sglang_none, src_sglang_none) == ("none", "engine_kwargs.sglang.load_format")


def test_omegaconf_dictconfig_with_unrelated_mandatory_value():
    omegaconf = pytest.importorskip("omegaconf")
    cfg = omegaconf.OmegaConf.create({"vllm": {"load_format": "auto", "unrelated": "???"}})
    assert resolve_effective_draft_load_format(
        rollout_load_format="dummy",
        engine_kwargs=cfg,
        backend="vllm",
    ) == ("auto", "engine_kwargs.vllm.load_format")
    plan = resolve_drafter_plan(
        rollout_mtp={"enable": True, "enable_rollout": True, "method": "mtp"},
        engine_kwargs=cfg,
        actor_strategy="fsdp",
        rollout_load_format="dummy",
    )
    assert plan.effective_draft_load_format == "auto"
    assert plan.draft_load_format_source == "engine_kwargs.vllm.load_format"


def test_parse_speculative_config_and_kind_inference_edge_cases():
    kwargs = {
        "speculative_config": {"method": "ngram"},
        "speculative-config": json.dumps({"method": "eagle3", "num_speculative_tokens": 2}),
    }
    parsed = parse_speculative_config(kwargs)
    assert parsed == {"method": "eagle3", "num_speculative_tokens": 2}

    with pytest.raises(ValueError, match="Malformed JSON"):
        parse_speculative_config({"speculative_config": "{not-json"})
    with pytest.raises(ValueError, match="must be a mapping"):
        parse_speculative_config({"speculative_config": ["eagle3"]})

    assert resolve_drafter_kind(None) == DrafterKind.NONE
    assert resolve_drafter_kind({}) == DrafterKind.NONE
    assert resolve_drafter_kind({"method": "none"}) == DrafterKind.NONE
    assert (
        resolve_drafter_kind(
            {"draft_model_config": {"num_hidden_layers": 2}, "target_model_config": {"num_hidden_layers": 32}}
        )
        == DrafterKind.STANDALONE
    )
    assert resolve_drafter_kind({"model": "/models/draft"}, target_model_path="/models/target") == (
        DrafterKind.STANDALONE
    )

    # P1-1: SGLang speculative_algorithm keys and alias tokens
    assert resolve_drafter_kind({"speculative_algorithm": "NEXTN"}) == DrafterKind.MTP
    assert resolve_drafter_kind({"speculative-algorithm": "EAGLE3"}) == DrafterKind.STANDALONE
    assert resolve_drafter_kind({"method": "NEXTN"}) == DrafterKind.MTP
    assert resolve_drafter_kind({"method": "STANDALONE"}) == DrafterKind.STANDALONE

    # P3-2: Blank method is treated as omitted, not NONE
    assert resolve_drafter_kind({"method": "", "model": "/draft"}) == DrafterKind.STANDALONE
    with pytest.raises(ValueError, match="Ambiguous speculative_config"):
        resolve_drafter_kind({"method": "   "})

    with pytest.raises(ValueError, match="Ambiguous speculative_config"):
        resolve_drafter_kind({"num_speculative_tokens": 3})
    with pytest.raises(ValueError, match="Ambiguous speculative_config"):
        resolve_drafter_kind({"draft_model_config": {"layers": 2}, "target_model_config": {"layers": 2}})
    with pytest.raises(ValueError, match="Ambiguous speculative_config"):
        resolve_drafter_kind({"model": "/models/target"}, target_model_path="/models/target")
    with pytest.raises(ValueError, match="Unsupported speculative decoding method"):
        resolve_drafter_kind({"method": "unknown_drafter"})


def test_vllm_vs_sglang_merge_precedence_and_no_vllm_leak():
    # P1-2: vLLM matches build_mtp_speculative_config (engine_kwargs overrides rollout.mtp)
    with pytest.raises(ValueError, match="standalone"):
        resolve_drafter_plan(
            rollout_mtp={"enable": True, "enable_rollout": True, "method": "mtp", "num_speculative_tokens": 1},
            engine_kwargs={"vllm": {"speculative_config": {"method": "eagle3", "model": "/models/eagle3"}}},
            backend="vllm",
            actor_strategy="megatron",
            rollout_load_format="dummy",
        )
    vllm_activation = build_speculation_activation(
        rollout_mtp={"enable": True, "enable_rollout": True, "method": "mtp"},
        engine_kwargs={"vllm": {"speculative_config": {"method": "eagle3", "model": "/models/eagle3"}}},
        backend="vllm",
    )
    assert vllm_activation.kind == DrafterKind.STANDALONE
    assert vllm_activation.source == "engine_kwargs.vllm"

    # SGLang: rollout.mtp overrides engine_kwargs, and recommended_reload_mode stays None (P2-4)
    sglang_standalone = resolve_effective_speculative_config(
        engine_kwargs={"sglang": {"speculative-algorithm": "STANDALONE", "speculative_draft_model_path": "/draft"}},
        backend="sglang",
    )
    assert sglang_standalone == {"method": "draft_model", "model": "/draft"}

    sglang_mtp_plan = resolve_drafter_plan(
        rollout_mtp={
            "enable": True,
            "enable_rollout": True,
            "method": "mtp",
            "speculative_algorithm": "EAGLE",
            "speculative_num_steps": 3,
        },
        engine_kwargs={"sglang": {"speculative_algorithm": "EAGLE"}},
        backend="sglang",
        rollout_load_format="auto",
        actor_strategy="fsdp",
        explicit_reload_mode="direct",
    )
    assert sglang_mtp_plan.kind == DrafterKind.MTP
    assert sglang_mtp_plan.enable_sglang_draft_backup is True
    assert sglang_mtp_plan.enable_vllm_per_request_metrics is False
    assert sglang_mtp_plan.recommended_reload_mode is None

    with pytest.raises(ValueError, match="Unsupported explicit_reload_mode"):
        resolve_drafter_plan(
            backend="vllm",
            explicit_reload_mode="bogus",
        )


def test_attribute_config_objects_supported():
    @dataclass
    class _LoadCfg:
        load_format: str

    mtp_ns = SimpleNamespace(enable=True, enable_rollout=True, method="mtp", num_speculative_tokens=2)
    spec_ns = SimpleNamespace(method="eagle3", draft_load_config=_LoadCfg(load_format="auto"))
    activation = SpeculationActivation(active=True, kind=DrafterKind.STANDALONE, speculative_config=spec_ns)
    assert activation.speculative_config["draft_load_config"]["load_format"] == "auto"

    assert resolve_drafter_kind(spec_ns) == DrafterKind.STANDALONE
    plan = resolve_drafter_plan(
        rollout_mtp=mtp_ns,
        engine_kwargs={"vllm": SimpleNamespace(speculative_config=spec_ns)},
        rollout_load_format="dummy",
        actor_strategy="fsdp",
    )
    assert plan.kind == DrafterKind.STANDALONE
    assert plan.effective_draft_load_format == "auto"
    assert plan.draft_load_format_source == "speculative_config.draft_load_config.load_format"


def test_sleep_preserve_merge_dedup_and_l1_fallback():
    merged_plan = resolve_drafter_plan(
        engine_kwargs={
            "vllm": {
                "speculative_config": {"method": "eagle3"},
                "sleep_preserve_parameter_names": ["*ngram_embedding.weight", "draft.*"],
            }
        },
        rollout_load_format="auto",
        existing_sleep_preserve_patterns=("*ngram_embedding.weight",),
        supports_sleep_preserve_params=True,
    )
    assert merged_plan.resolved_sleep_level == 2
    assert merged_plan.resolved_sleep_preserve_patterns == ("*ngram_embedding.weight", "draft.*")

    fallback_plan = resolve_drafter_plan(
        engine_kwargs={"vllm": {"speculative_config": {"method": "eagle3"}}},
        rollout_load_format="auto",
        existing_sleep_preserve_patterns=("*ngram_embedding.weight",),
        supports_sleep_preserve_params=False,
    )
    assert fallback_plan.resolved_sleep_level == 1
    assert fallback_plan.resolved_sleep_preserve_patterns == ("*ngram_embedding.weight",)
    assert len(fallback_plan.warnings) == 1
    assert "sleep level 1" in fallback_plan.warnings[0]


def test_bare_string_pattern_and_glob_coverage():
    plan = resolve_drafter_plan(
        engine_kwargs={"vllm": {"speculative_config": {"method": "eagle3"}}},
        rollout_load_format="auto",
        actor_strategy="fsdp",
    )

    # P0-1: Bare string containing '*' must NOT match char-by-char
    with pytest.raises(TypeError, match="not a bare str/bytes"):
        _patterns_cover_required(("draft.*",), "*ngram_embedding.weight")

    strict_sm = DrafterLifecycleStateMachine(plan, strict=True)
    strict_sm.on_load(effective_draft_load_format="auto")
    with pytest.raises(DrafterLifecycleTransitionError, match="discarded drafter weights"):
        strict_sm.on_sleep(sleep_level=2, preserved_param_patterns="*ngram_embedding.weight")  # type: ignore[arg-type]
    assert strict_sm.state == DrafterWeightState.INVALIDATED

    lenient_sm = DrafterLifecycleStateMachine(plan, strict=False)
    lenient_sm.on_load(effective_draft_load_format="auto")
    assert (
        lenient_sm.on_sleep(sleep_level=2, preserved_param_patterns="*ngram_embedding.weight")  # type: ignore[arg-type]
        == DrafterWeightState.INVALIDATED
    )

    # P2-3: Glob subsumption via fnmatch
    assert _patterns_cover_required(("draft.*",), ("draft*",)) is True
    assert _patterns_cover_required(("draft.*",), ("**",)) is True
    assert _patterns_cover_required(("draft.*",), ("*draft.*",)) is True
    assert _patterns_cover_required(("draft.*",), ("draft.?",)) is False
    assert _patterns_cover_required(("draft.*",), ("*ngram_embedding.weight",)) is False

    glob_sm = DrafterLifecycleStateMachine(plan, strict=True)
    glob_sm.on_load(effective_draft_load_format="auto")
    assert (
        glob_sm.on_sleep(sleep_level=2, preserved_param_patterns=("draft*",)) == DrafterWeightState.SLEEPING_PRESERVED
    )

    # R2-2: Fail closed on '?' and '[' globs so character classes never false-positive
    assert _pattern_covers("draft*[!s]", "draft.*") is False
    assert _pattern_covers("*[.*t]", "draft.*") is False
    assert _pattern_covers("draft.fc[?a]", "draft.fc?") is False
    assert _pattern_covers("draft*", "draft.*") is True
    assert _pattern_covers("**", "draft.*") is True
    assert _pattern_covers("*draft.*", "draft.*") is True
    assert _pattern_covers("draft.?", "draft.?") is True

    char_class_sm = DrafterLifecycleStateMachine(plan, strict=True)
    char_class_sm.on_load(effective_draft_load_format="auto")
    with pytest.raises(DrafterLifecycleTransitionError, match="discarded drafter weights"):
        char_class_sm.on_sleep(sleep_level=2, preserved_param_patterns=("draft*[!s]",))
    assert char_class_sm.state == DrafterWeightState.INVALIDATED


def test_freeze_preserves_non_config_objects_handles_sets_and_cycles():
    class _Mode(Enum):
        X = 1

    def _callback() -> str:
        return "ok"

    # R2-1a: Path, non-str Enum, and callable preserved intact
    model_path = Path("/models/eagle3")
    activation = SpeculationActivation(
        active=True,
        kind=DrafterKind.STANDALONE,
        speculative_config={"method": "eagle3", "model": model_path, "mode": _Mode.X, "cb": _callback},
    )
    assert activation.speculative_config is not None
    assert activation.speculative_config["model"] is model_path
    assert activation.speculative_config["mode"] is _Mode.X
    assert activation.speculative_config["cb"] is _callback

    # R2-1b: Frozen dataclasses inside sets stay intact as frozenset; custom hashable config object raises ValueError
    @dataclass(frozen=True)
    class _FrozenTag:
        name: str

    class _HashableObj:
        def __init__(self, label: str) -> None:
            self.label = label

    tag_act = SpeculationActivation(
        active=True,
        kind=DrafterKind.STANDALONE,
        speculative_config={"method": "eagle3", "tags": {_FrozenTag("a"), _FrozenTag("b")}},
    )
    assert tag_act.speculative_config is not None
    assert tag_act.speculative_config["tags"] == frozenset({_FrozenTag("a"), _FrozenTag("b")})

    with pytest.raises(ValueError, match="cannot be frozen into a hashable value"):
        SpeculationActivation(
            active=True,
            kind=DrafterKind.STANDALONE,
            speculative_config={"method": "eagle3", "bad": {_HashableObj("x")}},
        )

    # R2-1c: Cyclic dicts and namespaces raise ValueError; non-cyclic shared DAG succeeds
    cyclic_dict: dict[str, object] = {"method": "eagle3"}
    cyclic_dict["self"] = cyclic_dict
    with pytest.raises(ValueError, match="Cyclic configuration structure"):
        SpeculationActivation(active=True, kind=DrafterKind.STANDALONE, speculative_config=cyclic_dict)

    cyclic_ns = SimpleNamespace(method="eagle3")
    cyclic_ns.self = cyclic_ns
    with pytest.raises(ValueError, match="Cyclic configuration structure"):
        SpeculationActivation(active=True, kind=DrafterKind.STANDALONE, speculative_config=cyclic_ns)

    shared = {"load_format": "auto"}
    dag_act = SpeculationActivation(
        active=True,
        kind=DrafterKind.STANDALONE,
        speculative_config={"method": "eagle3", "a": shared, "b": shared},
    )
    assert dag_act.speculative_config is not None
    assert dag_act.speculative_config["a"]["load_format"] == "auto"
    assert dag_act.speculative_config["b"]["load_format"] == "auto"


def test_nested_omegaconf_mandatory_values_do_not_crash():
    omegaconf = pytest.importorskip("omegaconf")
    nested_spec = omegaconf.OmegaConf.create(
        {"method": "eagle3", "unused": "???", "draft_load_config": {"load_format": "auto", "unused": "???"}}
    )
    act = SpeculationActivation(active=True, kind=DrafterKind.STANDALONE, speculative_config=nested_spec)
    assert act.speculative_config is not None
    assert act.speculative_config["method"] == "eagle3"
    assert "unused" not in act.speculative_config
    assert act.speculative_config["draft_load_config"]["load_format"] == "auto"

    engine_cfg = omegaconf.OmegaConf.create(
        {
            "vllm": {
                "unrelated": "???",
                "speculative_config": {
                    "method": "eagle3",
                    "unused": "???",
                    "draft_load_config": {"load_format": "auto", "unused": "???"},
                },
            }
        }
    )
    assert resolve_effective_draft_load_format(
        rollout_load_format="dummy",
        engine_kwargs=engine_cfg,
        backend="vllm",
    ) == ("auto", "speculative_config.draft_load_config.load_format")
    plan = resolve_drafter_plan(engine_kwargs=engine_cfg, rollout_load_format="dummy", actor_strategy="fsdp")
    assert plan.kind == DrafterKind.STANDALONE
    assert plan.effective_draft_load_format == "auto"


def test_rollout_mtp_source_attribution_when_engine_kwargs_absent():
    # R2-5: rollout_mtp supplies method when engine_kwargs is None
    act = build_speculation_activation(
        rollout_mtp={"enable": True, "enable_rollout": True, "method": "eagle3"},
        engine_kwargs=None,
    )
    assert act.kind == DrafterKind.STANDALONE
    assert act.source == "rollout.mtp"


def test_state_machine_eagle3_working_trace_and_json_snapshot():
    plan = resolve_drafter_plan(
        engine_kwargs={"vllm": {"speculative_config": {"method": "eagle3"}}},
        rollout_load_format="auto",
        actor_strategy="fsdp",
    )
    sm = DrafterLifecycleStateMachine(plan, strict=True)
    assert sm.state == DrafterWeightState.UNINITIALIZED
    assert sm.is_healthy is True

    assert sm.on_load(effective_draft_load_format="auto") == DrafterWeightState.READY_PRETRAINED
    assert sm.on_sleep(sleep_level=2, preserved_param_patterns=("draft.*",)) == DrafterWeightState.SLEEPING_PRESERVED
    assert sm.on_wake() == DrafterWeightState.READY_PRETRAINED
    assert (
        sm.on_actor_weight_sync(reload_mode="layerwise", includes_drafter_weights=False)
        == DrafterWeightState.READY_PRETRAINED
    )
    assert sm.on_external_draft_update() == DrafterWeightState.READY_SYNCED
    assert sm.on_sleep(sleep_level=1) == DrafterWeightState.SLEEPING_PRESERVED
    assert sm.on_wake() == DrafterWeightState.READY_SYNCED

    assert isinstance(sm.history, tuple)
    assert all(isinstance(rec, DrafterTransitionRecord) for rec in sm.history)

    snap = sm.snapshot()
    assert json.loads(json.dumps(snap)) == snap
    assert snap["kind"] == "standalone"
    assert snap["sync_scope"] == "external_hook"
    assert snap["state"] == "ready_synced"
    assert snap["is_healthy"] is True
    assert snap["transition_count"] == 7
    assert isinstance(snap["history"], list)
    assert [rec["event"] for rec in snap["history"]] == [
        "load",
        "sleep",
        "wake",
        "actor_weight_sync",
        "external_draft_update",
        "sleep",
        "wake",
    ]


def test_state_machine_eagle3_silent_l2_wipe_strict_and_non_strict():
    plan = resolve_drafter_plan(
        engine_kwargs={"vllm": {"speculative_config": {"method": "eagle3"}}},
        rollout_load_format="auto",
        actor_strategy="fsdp",
    )

    strict_sm = DrafterLifecycleStateMachine(plan, strict=True)
    strict_sm.on_load(effective_draft_load_format="auto")
    with pytest.raises(DrafterLifecycleTransitionError, match="discarded drafter weights"):
        strict_sm.on_sleep(sleep_level=2, preserved_param_patterns=())
    assert strict_sm.state == DrafterWeightState.INVALIDATED
    assert strict_sm.is_healthy is False

    lenient_sm = DrafterLifecycleStateMachine(plan, strict=False)
    lenient_sm.on_load(effective_draft_load_format="auto")
    assert lenient_sm.on_sleep(sleep_level=2, preserved_param_patterns=()) == DrafterWeightState.INVALIDATED
    assert lenient_sm.on_wake() == DrafterWeightState.INVALIDATED
    assert (
        lenient_sm.on_actor_weight_sync(reload_mode="layerwise", includes_drafter_weights=False)
        == DrafterWeightState.INVALIDATED
    )
    assert lenient_sm.on_external_draft_update() == DrafterWeightState.INVALIDATED
    assert lenient_sm.is_healthy is False


def test_state_machine_transition_guards_p1_4_p2_4_p3_3():
    eagle_plan = resolve_drafter_plan(
        engine_kwargs={"vllm": {"speculative_config": {"method": "eagle3"}}},
        rollout_load_format="auto",
        actor_strategy="fsdp",
    )

    # Blank load format rejected
    blank_sm = DrafterLifecycleStateMachine(eagle_plan, strict=True)
    with pytest.raises(DrafterLifecycleTransitionError, match="blank"):
        blank_sm.on_load(effective_draft_load_format="   ")
    assert blank_sm.state == DrafterWeightState.INVALIDATED

    # Sleeping uninitialized non-synced drafter rejected
    uninit_sleep = DrafterLifecycleStateMachine(eagle_plan, strict=True)
    with pytest.raises(DrafterLifecycleTransitionError, match="uninitialized drafter"):
        uninit_sleep.on_sleep(sleep_level=1)
    assert uninit_sleep.state == DrafterWeightState.INVALIDATED

    # Re-sleeping while sleeping (including sleep_level=0) rejected
    for lvl in (0, 1, 2):
        resleep_sm = DrafterLifecycleStateMachine(eagle_plan, strict=True)
        resleep_sm.on_load(effective_draft_load_format="auto")
        resleep_sm.on_sleep(sleep_level=1)
        with pytest.raises(DrafterLifecycleTransitionError, match="already SLEEPING_PRESERVED"):
            resleep_sm.on_sleep(sleep_level=lvl, preserved_param_patterns=("draft.*",))
        assert resleep_sm.state == DrafterWeightState.FAILED

    # Sync / external draft update / on_load while sleeping rejected
    sync_sleep_sm = DrafterLifecycleStateMachine(eagle_plan, strict=True)
    sync_sleep_sm.on_load(effective_draft_load_format="auto")
    sync_sleep_sm.on_sleep(sleep_level=1)
    with pytest.raises(DrafterLifecycleTransitionError, match="while SLEEPING_PRESERVED"):
        sync_sleep_sm.on_actor_weight_sync(reload_mode="layerwise", includes_drafter_weights=False)
    assert sync_sleep_sm.state == DrafterWeightState.FAILED

    ext_sleep_sm = DrafterLifecycleStateMachine(eagle_plan, strict=True)
    ext_sleep_sm.on_load(effective_draft_load_format="auto")
    ext_sleep_sm.on_sleep(sleep_level=1)
    with pytest.raises(DrafterLifecycleTransitionError, match="while SLEEPING_PRESERVED"):
        ext_sleep_sm.on_external_draft_update()
    assert ext_sleep_sm.state == DrafterWeightState.FAILED

    reload_sm = DrafterLifecycleStateMachine(eagle_plan, strict=True)
    reload_sm.on_load(effective_draft_load_format="auto")
    with pytest.raises(DrafterLifecycleTransitionError, match="Cannot call on_load"):
        reload_sm.on_load(effective_draft_load_format="auto")
    assert reload_sm.state == DrafterWeightState.FAILED

    # Bogus reload_mode & EXTERNAL_HOOK with includes_drafter_weights=True rejected
    bad_mode_sm = DrafterLifecycleStateMachine(eagle_plan, strict=True)
    bad_mode_sm.on_load(effective_draft_load_format="auto")
    with pytest.raises(ValueError, match="Unsupported reload_mode"):
        bad_mode_sm.on_actor_weight_sync(reload_mode="bogus", includes_drafter_weights=False)
    with pytest.raises(ValueError, match="must be a string"):
        bad_mode_sm.on_actor_weight_sync(reload_mode=123, includes_drafter_weights=False)  # type: ignore[arg-type]
    with pytest.raises(DrafterLifecycleTransitionError, match="Unexpected actor weight sync"):
        bad_mode_sm.on_actor_weight_sync(reload_mode="layerwise", includes_drafter_weights=True)
    assert bad_mode_sm.state == DrafterWeightState.FAILED

    # on_wake when already awake raises in strict, stays ready in non-strict (P3-3)
    awake_strict = DrafterLifecycleStateMachine(eagle_plan, strict=True)
    awake_strict.on_load(effective_draft_load_format="auto")
    with pytest.raises(DrafterLifecycleTransitionError, match="not sleeping"):
        awake_strict.on_wake()

    awake_lenient = DrafterLifecycleStateMachine(eagle_plan, strict=False)
    awake_lenient.on_load(effective_draft_load_format="auto")
    assert awake_lenient.on_wake() == DrafterWeightState.READY_PRETRAINED

    # ACTOR_SYNCED sync while sleeping rejected
    megatron_plan = resolve_drafter_plan(
        rollout_mtp={"enable": True, "enable_rollout": True, "method": "mtp"},
        actor_strategy="megatron",
        rollout_load_format="dummy",
    )
    meg_sm = DrafterLifecycleStateMachine(megatron_plan, strict=True)
    meg_sm.on_load(effective_draft_load_format="dummy")
    meg_sm.on_actor_weight_sync(reload_mode="direct", includes_drafter_weights=True)
    meg_sm.on_sleep(sleep_level=1)
    with pytest.raises(DrafterLifecycleTransitionError, match="while SLEEPING_PRESERVED"):
        meg_sm.on_actor_weight_sync(reload_mode="direct", includes_drafter_weights=True)
    assert meg_sm.state == DrafterWeightState.FAILED


def test_state_machine_dummy_load_and_fsdp_direct_crash_vs_layerwise():
    plan = resolve_drafter_plan(
        rollout_mtp={"enable": True, "enable_rollout": True, "method": "mtp"},
        actor_strategy="fsdp",
        rollout_load_format="auto",
    )

    dummy_sm = DrafterLifecycleStateMachine(plan, strict=True)
    with pytest.raises(DrafterLifecycleTransitionError, match="dummy"):
        dummy_sm.on_load(effective_draft_load_format="dummy")
    assert dummy_sm.state == DrafterWeightState.INVALIDATED
    with pytest.raises(DrafterLifecycleTransitionError, match="Cannot call on_load"):
        dummy_sm.on_load(effective_draft_load_format="auto")
    assert dummy_sm.state == DrafterWeightState.INVALIDATED

    direct_sm = DrafterLifecycleStateMachine(plan, strict=True)
    direct_sm.on_load(effective_draft_load_format="auto")
    with pytest.raises(DrafterLifecycleTransitionError, match="VLLM_RELOAD_MODE=layerwise"):
        direct_sm.on_actor_weight_sync(reload_mode="direct", includes_drafter_weights=False)
    assert direct_sm.state == DrafterWeightState.FAILED
    with pytest.raises(DrafterLifecycleTransitionError, match="external_hook"):
        direct_sm.on_external_draft_update()

    layerwise_sm = DrafterLifecycleStateMachine(plan, strict=True)
    layerwise_sm.on_load(effective_draft_load_format="auto")
    assert (
        layerwise_sm.on_actor_weight_sync(reload_mode="layerwise", includes_drafter_weights=False)
        == DrafterWeightState.READY_PRETRAINED
    )


def test_state_machine_megatron_mtp_actor_sync_and_missing_weights():
    plan = resolve_drafter_plan(
        rollout_mtp={"enable": True, "enable_rollout": True, "method": "mtp"},
        actor_strategy="megatron",
        rollout_load_format="dummy",
    )
    sm = DrafterLifecycleStateMachine(plan, strict=True)
    assert sm.on_load(effective_draft_load_format="dummy") == DrafterWeightState.UNINITIALIZED
    assert (
        sm.on_actor_weight_sync(reload_mode="direct", includes_drafter_weights=True) == DrafterWeightState.READY_SYNCED
    )
    assert sm.on_sleep(sleep_level=2) == DrafterWeightState.UNINITIALIZED
    assert sm.on_wake() == DrafterWeightState.UNINITIALIZED
    assert (
        sm.on_actor_weight_sync(reload_mode="direct", includes_drafter_weights=True) == DrafterWeightState.READY_SYNCED
    )
    with pytest.raises(DrafterLifecycleTransitionError, match="omitted drafter weights"):
        sm.on_actor_weight_sync(reload_mode="direct", includes_drafter_weights=False)
    assert sm.state == DrafterWeightState.FAILED


def test_state_machine_inactive_and_external_hook_restrictions():
    none_plan = resolve_drafter_plan(rollout_load_format="dummy")
    sm = DrafterLifecycleStateMachine(none_plan, strict=True)
    assert sm.state == DrafterWeightState.INACTIVE
    assert sm.on_load(effective_draft_load_format="dummy") == DrafterWeightState.INACTIVE
    assert sm.on_sleep(sleep_level=2) == DrafterWeightState.INACTIVE
    assert sm.on_wake() == DrafterWeightState.INACTIVE
    assert sm.on_actor_weight_sync(reload_mode="direct", includes_drafter_weights=False) == DrafterWeightState.INACTIVE
    with pytest.raises(DrafterLifecycleTransitionError, match="external_hook"):
        sm.on_external_draft_update()
