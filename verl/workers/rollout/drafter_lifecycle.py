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
"""Pure-stdlib drafter lifecycle contract and state machine for speculative rollout.

This module defines declarative lifecycle policies and a deterministic runtime
state machine for speculative decoding drafters (RFC #9497 Phase 1). It has no
heavy runtime dependencies so every rule can be verified on CPU without a GPU
or inference backend installed.

A composable :class:`SpeculationActivation` input lets an upstream Phase 0
shared activation predicate feed directly into :func:`resolve_drafter_plan`
while local helpers keep standalone 0-GPU testing self-contained.
"""

from __future__ import annotations

import fnmatch
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from types import MappingProxyType, ModuleType
from typing import Any


class DrafterKind(str, Enum):
    """Category of speculative decoding proposer active on a rollout engine."""

    NONE = "none"
    WEIGHTLESS = "weightless"
    MTP = "mtp"
    STANDALONE = "standalone"


class SleepPolicy(str, Enum):
    """How drafter parameters must be handled across engine sleep/wake cycles."""

    LEVEL_2_OK = "level_2_ok"
    PRESERVE_PARAMS = "preserve_params"
    SLEEP_LEVEL_1 = "sleep_level_1"


class SyncScope(str, Enum):
    """Ownership boundary governing who initializes and updates drafter weights."""

    NONE = "none"
    ACTOR_SYNCED = "actor_synced"
    FROZEN_PRETRAINED = "frozen_pretrained"
    EXTERNAL_HOOK = "external_hook"


class ReloadModePolicy(str, Enum):
    """Constraint on rollout native weight-reload mode during actor sync."""

    DIRECT_OK = "direct_ok"
    LAYERWISE_REQUIRED = "layerwise_required"


class NonMtpPolicy(str, Enum):
    """Core policy for standalone non-MTP speculative drafters (RFC #9497 Q1)."""

    MANAGE = "manage"
    REJECT_UNMANAGED = "reject_unmanaged"


class DrafterWeightState(str, Enum):
    """Runtime weight validity state tracked by :class:`DrafterLifecycleStateMachine`."""

    INACTIVE = "inactive"
    UNINITIALIZED = "uninitialized"
    READY_PRETRAINED = "ready_pretrained"
    READY_SYNCED = "ready_synced"
    SLEEPING_PRESERVED = "sleeping_preserved"
    INVALIDATED = "invalidated"
    FAILED = "failed"


WEIGHTLESS_METHODS: frozenset[str] = frozenset({"ngram", "ngram_gpu", "suffix", "prompt_lookup"})
MTP_METHODS: frozenset[str] = frozenset({"mtp"})
STANDALONE_METHODS: frozenset[str] = frozenset(
    {"eagle", "eagle3", "draft_model", "medusa", "mlp_speculator", "dflash", "dspark"}
)
DEFAULT_DRAFTER_PRESERVE_PATTERNS: tuple[str, ...] = ("draft.*",)

_KNOWN_BACKENDS: frozenset[str] = frozenset({"vllm", "sglang", "trtllm", "hf"})
_VALID_RELOAD_MODES: frozenset[str] = frozenset({"direct", "layerwise"})
_SGLANG_ALGORITHM_ALIASES: dict[str, str] = {
    "standalone": "draft_model",
    "nextn": "mtp",
}
_SGLANG_MTP_FIELDS: tuple[str, ...] = (
    "speculative_algorithm",
    "speculative_num_steps",
    "speculative_eagle_topk",
    "speculative_num_draft_tokens",
)
_NON_CONFIG_PRIMITIVES = (str, bytes, bytearray, int, float, bool, complex)


def _is_attribute_config_object(obj: Any) -> bool:
    """Return True for dataclass instances or non-primitive attribute config objects."""
    if obj is None or isinstance(
        obj,
        (type, ModuleType, Enum, os.PathLike, Mapping, Sequence, set, frozenset, *_NON_CONFIG_PRIMITIVES),
    ):
        return False
    if callable(obj):
        return False
    if is_dataclass(obj):
        return True
    return hasattr(obj, "__dict__") or hasattr(obj, "__slots__")


def _extract_public_fields(obj: Any) -> dict[str, Any]:
    """Extract public field values from a dataclass or attribute config object.

    For non-dataclass objects, only ``__dict__`` and ``__slots__`` are inspected
    (intentionally avoiding descriptor/``@property`` evaluation side effects),
    whereas :func:`_read_field` accesses attributes via ``getattr``.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        return {field.name: getattr(obj, field.name) for field in fields(obj) if not field.name.startswith("_")}
    result: dict[str, Any] = {}
    obj_dict = getattr(obj, "__dict__", None)
    if isinstance(obj_dict, Mapping):
        for key, value in obj_dict.items():
            if not str(key).startswith("_"):
                result[str(key)] = value
    for cls in type(obj).__mro__:
        slots = getattr(cls, "__slots__", ())
        slot_names = (slots,) if isinstance(slots, str) else slots
        for slot_name in slot_names:
            if not str(slot_name).startswith("_") and hasattr(obj, slot_name) and slot_name not in result:
                result[str(slot_name)] = getattr(obj, slot_name)
    return result


def _read_field(obj: Any, key: str, default: Any = None) -> Any:
    """Read a single key from a Mapping or attribute config object without invoking ``.items()``."""
    if isinstance(obj, Mapping):
        return obj[key] if key in obj else default
    if _is_attribute_config_object(obj):
        return getattr(obj, key, default)
    raise ValueError(f"Expected a mapping or config object, got {type(obj).__name__}.")


def _safe_mapping_copy(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a mapping while skipping OmegaConf ``MissingMandatoryValue`` entries."""
    copied: dict[str, Any] = {}
    for key in list(mapping.keys()):
        try:
            copied[key] = mapping[key]
        except Exception as exc:
            if type(exc).__name__ == "MissingMandatoryValue":
                continue
            raise
    return copied


def _freeze_config_value(value: Any, *, _seen: set[int] | None = None) -> Any:
    """Recursively freeze mappings, sequences, sets, and config objects with cycle detection."""
    seen = set() if _seen is None else _seen
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("Cyclic configuration structure is not supported.")
        seen.add(obj_id)
        try:
            frozen: dict[Any, Any] = {}
            for key in list(value.keys()):
                try:
                    item = value[key]
                except Exception as exc:
                    if type(exc).__name__ == "MissingMandatoryValue":
                        continue
                    raise
                frozen[key] = _freeze_config_value(item, _seen=seen)
            return MappingProxyType(frozen)
        finally:
            seen.discard(obj_id)
    if _is_attribute_config_object(value):
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("Cyclic configuration structure is not supported.")
        seen.add(obj_id)
        try:
            public_fields = _extract_public_fields(value)
            return MappingProxyType({key: _freeze_config_value(val, _seen=seen) for key, val in public_fields.items()})
        finally:
            seen.discard(obj_id)
    if isinstance(value, (list, tuple)):
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("Cyclic configuration structure is not supported.")
        seen.add(obj_id)
        try:
            return tuple(_freeze_config_value(item, _seen=seen) for item in value)
        finally:
            seen.discard(obj_id)
    if isinstance(value, (set, frozenset)):
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("Cyclic configuration structure is not supported.")
        seen.add(obj_id)
        try:
            frozen_items: list[Any] = []
            for elem in value:
                if is_dataclass(elem) and not isinstance(elem, type):
                    try:
                        hash(elem)
                    except TypeError:
                        pass
                    else:
                        frozen_items.append(elem)
                        continue
                frozen_elem = _freeze_config_value(elem, _seen=seen)
                try:
                    hash(frozen_elem)
                except TypeError as exc:
                    raise ValueError(
                        f"Set element of type {type(elem).__name__} cannot be frozen into a hashable value."
                    ) from exc
                frozen_items.append(frozen_elem)
            return frozenset(frozen_items)
        finally:
            seen.discard(obj_id)
    return value


def _validate_load_format_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string or None, got {type(value).__name__}.")
    return value


def _normalize_reload_mode(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string in {sorted(_VALID_RELOAD_MODES)}, got {type(value).__name__}.")
    mode_norm = value.strip().lower()
    if mode_norm not in _VALID_RELOAD_MODES:
        raise ValueError(f"Unsupported {field_name}={value!r}; expected one of {sorted(_VALID_RELOAD_MODES)}.")
    return mode_norm


@dataclass(frozen=True)
class SpeculationActivation:
    """Composable Phase 0 activation record consumed by Phase 1 lifecycle resolution."""

    active: bool
    kind: DrafterKind
    speculative_config: Mapping[str, Any] | None = None
    source: str = "resolved_engine_args"

    def __post_init__(self) -> None:
        if not isinstance(self.active, bool):
            raise ValueError(f"SpeculationActivation.active must be a bool, got {type(self.active).__name__}.")
        if not isinstance(self.kind, DrafterKind):
            raise ValueError(f"SpeculationActivation.kind must be a DrafterKind, got {self.kind!r}.")
        expected_active = self.kind != DrafterKind.NONE
        if self.active != expected_active:
            raise ValueError(
                f"Inconsistent SpeculationActivation: active={self.active!r} does not match kind={self.kind.value!r}."
            )
        if self.speculative_config is not None:
            if not isinstance(self.speculative_config, Mapping) and not _is_attribute_config_object(
                self.speculative_config
            ):
                raise ValueError(
                    "SpeculationActivation.speculative_config must be a mapping, config object, or None, "
                    f"got {type(self.speculative_config).__name__}."
                )
            frozen_cfg = _freeze_config_value(self.speculative_config)
            object.__setattr__(self, "speculative_config", frozen_cfg)


@dataclass(frozen=True)
class DrafterLifecycle:
    """Declarative lifecycle contract for a ``(DrafterKind, actor_syncs_drafter)`` pair."""

    kind: DrafterKind
    actor_syncs_drafter: bool
    allow_dummy_load: bool
    sleep_policy: SleepPolicy
    preserve_patterns: tuple[str, ...]
    sync_scope: SyncScope
    reload_mode_policy: ReloadModePolicy
    external_update_entrypoint: str | None
    require_spec_decode_metrics: bool


@dataclass(frozen=True)
class ResolvedDrafterPlan:
    """Resolved startup plan derived from activation, backend settings, and lifecycle policy."""

    kind: DrafterKind
    speculation_active: bool
    lifecycle: DrafterLifecycle
    effective_draft_load_format: str
    draft_load_format_source: str
    resolved_sleep_level: int
    resolved_sleep_preserve_patterns: tuple[str, ...]
    recommended_reload_mode: str | None
    enable_vllm_per_request_metrics: bool
    enable_sglang_draft_backup: bool
    warnings: tuple[str, ...]


class DrafterLifecycleTransitionError(RuntimeError):
    """Raised when a strict state machine observes an invalid lifecycle transition."""


@dataclass(frozen=True)
class DrafterTransitionRecord:
    """Immutable record of a single lifecycle state machine event."""

    step: int
    event: str
    prev_state: DrafterWeightState
    next_state: DrafterWeightState
    detail: str


def _normalize_backend(backend: str | None) -> str:
    return (backend or "vllm").strip().lower()


def _get_cli_value(
    config: Mapping[str, Any] | Any,
    name: str,
    *,
    strip_none: bool,
    skip_blank_str: bool = False,
) -> tuple[bool, Any]:
    """Read an underscore or hyphen CLI key without calling ``.items()``, preferring hyphen."""
    hyphen_key = name.replace("_", "-")
    underscore_key = name

    def _accepted(value: Any) -> bool:
        if strip_none and value is None:
            return False
        if skip_blank_str and isinstance(value, str) and not value.strip():
            return False
        return True

    if isinstance(config, Mapping):
        if hyphen_key in config:
            value = config[hyphen_key]
            if _accepted(value):
                return True, value
        if underscore_key != hyphen_key and underscore_key in config:
            value = config[underscore_key]
            if _accepted(value):
                return True, value
        return False, None

    if _is_attribute_config_object(config):
        if hasattr(config, hyphen_key):
            value = getattr(config, hyphen_key)
            if _accepted(value):
                return True, value
        if underscore_key != hyphen_key and hasattr(config, underscore_key):
            value = getattr(config, underscore_key)
            if _accepted(value):
                return True, value
        return False, None

    raise ValueError(f"Expected a mapping or config object, got {type(config).__name__}.")


def _extract_backend_kwargs(engine_kwargs: Mapping[str, Any] | Any | None, backend: str) -> Any:
    """Extract backend-scoped kwargs without resolving unrelated OmegaConf mandatory keys."""
    if engine_kwargs is None:
        return {}
    if not isinstance(engine_kwargs, Mapping) and not _is_attribute_config_object(engine_kwargs):
        raise ValueError(
            f"engine_kwargs must be a mapping, config object, or None, got {type(engine_kwargs).__name__}."
        )

    backend_key = _normalize_backend(backend)
    if isinstance(engine_kwargs, Mapping):
        if not engine_kwargs:
            return {}
        keys = list(engine_kwargs.keys())
        for key in keys:
            if str(key).strip().lower() == backend_key:
                value = engine_kwargs[key]
                if value is None:
                    return {}
                if not isinstance(value, Mapping) and not _is_attribute_config_object(value):
                    raise ValueError(
                        f"engine_kwargs[{backend_key!r}] must be a mapping, config object, or None, "
                        f"got {type(value).__name__}."
                    )
                return value
        if any(str(key).strip().lower() in _KNOWN_BACKENDS for key in keys):
            return {}
        return engine_kwargs

    public_fields = _extract_public_fields(engine_kwargs)
    return _extract_backend_kwargs(public_fields, backend_key)


def _parse_json_mapping(raw: Any, *, field_name: str) -> Mapping[str, Any] | None:
    """Parse a mapping, attribute config object, or JSON object string lazily."""
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in {field_name}: {exc}") from exc
        if not isinstance(parsed, Mapping):
            raise ValueError(
                f"{field_name} must be a mapping, config object, or JSON object string, got {type(parsed).__name__}."
            )
        return dict(parsed) if parsed else None
    if _is_attribute_config_object(raw):
        extracted = _extract_public_fields(raw)
        return extracted if extracted else None
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"{field_name} must be a mapping, config object, or JSON object string, got {type(raw).__name__}."
        )
    if not raw:
        return None
    return raw


def parse_speculative_config(engine_kwargs: Mapping[str, Any] | Any | None) -> Mapping[str, Any] | None:
    """Parse ``speculative-config`` / ``speculative_config`` from backend engine kwargs.

    When both spellings are present with non-``None`` values, the hyphen key wins.
    Accepts a mapping, attribute config object, or JSON object string and raises
    ``ValueError`` on malformed JSON or invalid types.
    """
    if engine_kwargs is None:
        return None
    if not isinstance(engine_kwargs, Mapping) and not _is_attribute_config_object(engine_kwargs):
        raise ValueError(
            f"engine_kwargs must be a mapping, config object, or None, got {type(engine_kwargs).__name__}."
        )

    found, raw = _get_cli_value(engine_kwargs, "speculative_config", strip_none=True)
    if not found:
        return None
    return _parse_json_mapping(raw, field_name="speculative_config")


def _classify_method_token(raw: Any, *, field_name: str) -> DrafterKind | None:
    if not isinstance(raw, str):
        raise ValueError(f"{field_name} must be a string, got {type(raw).__name__}.")
    norm = raw.strip().lower()
    if not norm:
        return None
    if norm == "none":
        return DrafterKind.NONE
    norm = _SGLANG_ALGORITHM_ALIASES.get(norm, norm)
    if norm in WEIGHTLESS_METHODS:
        return DrafterKind.WEIGHTLESS
    if norm in MTP_METHODS:
        return DrafterKind.MTP
    if norm in STANDALONE_METHODS:
        return DrafterKind.STANDALONE
    raise ValueError(f"Unsupported speculative decoding method {raw!r}.")


def resolve_effective_speculative_config(
    *,
    rollout_mtp: Mapping[str, Any] | Any | None = None,
    engine_kwargs: Mapping[str, Any] | Any | None = None,
    backend: str = "vllm",
) -> Mapping[str, Any] | None:
    """Resolve effective speculative config from ``rollout.mtp`` and backend kwargs.

    Matches real ``verl`` merge precedence:
    - For ``vllm``: ``rollout.mtp`` provides defaults and non-``None`` entries from
      ``engine_kwargs.vllm.speculative_config`` override them (matching
      ``build_mtp_speculative_config``).
    - For ``sglang`` (and other backends): ``rollout.mtp`` overlays backend kwargs
      when both ``enable`` and ``enable_rollout`` are truthy.

    ``model.mtp.enable`` alone is never consulted.
    """
    if (
        rollout_mtp is not None
        and not isinstance(rollout_mtp, Mapping)
        and not _is_attribute_config_object(rollout_mtp)
    ):
        raise ValueError(f"rollout_mtp must be a mapping, config object, or None, got {type(rollout_mtp).__name__}.")

    backend_key = _normalize_backend(backend)
    backend_kwargs = _extract_backend_kwargs(engine_kwargs, backend_key)
    base_spec = parse_speculative_config(backend_kwargs)

    if backend_key == "sglang":
        found_alg, alg = _get_cli_value(backend_kwargs, "speculative_algorithm", strip_none=True, skip_blank_str=True)
        if found_alg:
            if not isinstance(alg, str):
                raise ValueError(f"SGLang speculative_algorithm must be a string, got {type(alg).__name__}.")
            alg_norm = alg.strip().lower()
            base_spec = _safe_mapping_copy(base_spec) if base_spec else {}
            existing_method = base_spec.get("method")
            if existing_method is None or (isinstance(existing_method, str) and not existing_method.strip()):
                base_spec["method"] = _SGLANG_ALGORITHM_ALIASES.get(alg_norm, alg_norm)

        found_draft, draft_path = _get_cli_value(
            backend_kwargs, "speculative_draft_model_path", strip_none=True, skip_blank_str=True
        )
        if found_draft and isinstance(draft_path, str):
            base_spec = _safe_mapping_copy(base_spec) if base_spec else {}
            base_spec.setdefault("model", draft_path.strip())

    mtp_active = bool(
        rollout_mtp is not None and _read_field(rollout_mtp, "enable") and _read_field(rollout_mtp, "enable_rollout")
    )
    if mtp_active:
        mtp_method = _read_field(rollout_mtp, "method") or "mtp"
        num_spec_tokens = _read_field(rollout_mtp, "num_speculative_tokens")
        if backend_key == "vllm":
            merged: dict[str, Any] = {"method": mtp_method}
            if num_spec_tokens is not None:
                merged["num_speculative_tokens"] = num_spec_tokens
            if base_spec:
                for key, val in _safe_mapping_copy(base_spec).items():
                    if val is not None:
                        merged[key] = val
            return merged

        merged = _safe_mapping_copy(base_spec) if base_spec else {}
        merged["method"] = mtp_method
        if num_spec_tokens is not None:
            merged["num_speculative_tokens"] = num_spec_tokens
        if backend_key == "sglang":
            for field_name in _SGLANG_MTP_FIELDS:
                field_val = _read_field(rollout_mtp, field_name)
                if field_val is not None:
                    merged[field_name] = field_val
        return merged

    return base_spec


def resolve_drafter_kind(
    resolved_spec: Mapping[str, Any] | Any | None,
    *,
    target_model_path: str | None = None,
) -> DrafterKind:
    """Classify a resolved speculative config into a :class:`DrafterKind`.

    Supports both ``method`` and SGLang ``speculative_algorithm`` spellings as well
    as ``"nextn"`` / ``"standalone"`` aliases. Blank ``method`` values are treated
    as omitted rather than silently resolving to :attr:`DrafterKind.NONE`.
    """
    if resolved_spec is None:
        return DrafterKind.NONE
    if not isinstance(resolved_spec, Mapping) and not _is_attribute_config_object(resolved_spec):
        raise ValueError(
            f"resolved_spec must be a mapping, config object, or None, got {type(resolved_spec).__name__}."
        )
    if isinstance(resolved_spec, Mapping) and not resolved_spec:
        return DrafterKind.NONE

    method = _read_field(resolved_spec, "method")
    if method is not None:
        classified = _classify_method_token(method, field_name="speculative_config.method")
        if classified is not None:
            return classified

    found_alg, alg = _get_cli_value(resolved_spec, "speculative_algorithm", strip_none=True, skip_blank_str=True)
    if found_alg:
        classified = _classify_method_token(alg, field_name="speculative_config.speculative_algorithm")
        if classified is not None:
            return classified

    draft_cfg = _read_field(resolved_spec, "draft_model_config")
    target_cfg = _read_field(resolved_spec, "target_model_config")
    if draft_cfg is not None:
        has_draft_cfg = not isinstance(draft_cfg, Mapping) or bool(draft_cfg)
        if has_draft_cfg and (target_cfg is None or draft_cfg != target_cfg):
            return DrafterKind.STANDALONE

    model = _read_field(resolved_spec, "model")
    if not isinstance(model, str) or not model.strip():
        found_draft, draft_path = _get_cli_value(
            resolved_spec, "speculative_draft_model_path", strip_none=True, skip_blank_str=True
        )
        model = draft_path if found_draft else None
    if isinstance(model, str) and model.strip():
        target_norm = target_model_path.strip() if isinstance(target_model_path, str) else None
        if target_norm is None or model.strip() != target_norm:
            return DrafterKind.STANDALONE

    raise ValueError(
        "Ambiguous speculative_config: 'method' is omitted and no distinct draft_model_config or model path was found."
    )


def build_speculation_activation(
    *,
    rollout_mtp: Mapping[str, Any] | Any | None = None,
    engine_kwargs: Mapping[str, Any] | Any | None = None,
    backend: str = "vllm",
    target_model_path: str | None = None,
) -> SpeculationActivation:
    """Standalone CPU-test fallback helper producing a :class:`SpeculationActivation`.

    Intended to defer to the upstream Phase 0 shared activation predicate once
    merged (see RFC #9497).
    """
    backend_key = _normalize_backend(backend)
    engine_spec = resolve_effective_speculative_config(
        rollout_mtp=None,
        engine_kwargs=engine_kwargs,
        backend=backend_key,
    )
    resolved_spec = resolve_effective_speculative_config(
        rollout_mtp=rollout_mtp,
        engine_kwargs=engine_kwargs,
        backend=backend_key,
    )
    kind = resolve_drafter_kind(resolved_spec, target_model_path=target_model_path)
    mtp_active = bool(
        rollout_mtp is not None and _read_field(rollout_mtp, "enable") and _read_field(rollout_mtp, "enable_rollout")
    )
    engine_supplied_method = False
    if engine_spec is not None:
        raw_engine_method = _read_field(engine_spec, "method")
        if isinstance(raw_engine_method, str) and raw_engine_method.strip():
            engine_supplied_method = True
        else:
            found_eng_alg, _ = _get_cli_value(
                engine_spec, "speculative_algorithm", strip_none=True, skip_blank_str=True
            )
            engine_supplied_method = found_eng_alg
    if kind == DrafterKind.NONE:
        source = "none"
    elif mtp_active and not (backend_key == "vllm" and engine_supplied_method):
        source = "rollout.mtp"
    else:
        source = f"engine_kwargs.{backend_key}"
    return SpeculationActivation(
        active=kind != DrafterKind.NONE,
        kind=kind,
        speculative_config=resolved_spec,
        source=source,
    )


def is_speculation_active(
    *,
    rollout_mtp: Mapping[str, Any] | Any | None = None,
    engine_kwargs: Mapping[str, Any] | Any | None = None,
    backend: str = "vllm",
    target_model_path: str | None = None,
) -> bool:
    """Standalone CPU-test fallback predicate; defers to Phase 0 once merged."""
    return build_speculation_activation(
        rollout_mtp=rollout_mtp,
        engine_kwargs=engine_kwargs,
        backend=backend,
        target_model_path=target_model_path,
    ).active


def actor_syncs_drafter(kind: DrafterKind, actor_strategy: str | None) -> bool:
    """Return ``True`` only when the training actor owns and syncs drafter weights."""
    return kind == DrafterKind.MTP and (actor_strategy or "").strip().lower() == "megatron"


def resolve_effective_draft_load_format(
    *,
    rollout_load_format: str | None,
    engine_kwargs: Mapping[str, Any] | Any | None = None,
    resolved_spec: Mapping[str, Any] | Any | None = None,
    backend: str = "vllm",
) -> tuple[str, str]:
    """Resolve the effective drafter ``load_format`` and its winning source label.

    Precedence:
    1. ``speculative_config.draft_load_config.load_format`` (auto-parsed from
       ``engine_kwargs`` when ``resolved_spec`` is omitted).
    2. ``engine_kwargs.<backend>`` ``load-format`` / ``load_format`` (hyphen wins;
       strips ``None`` for vLLM, honors explicit ``None`` for other backends;
       skips blank/whitespace strings so they cannot mask valid overrides).
    3. ``rollout.load_format`` (defaults to ``"dummy"``).
    """
    backend_key = _normalize_backend(backend)
    backend_kwargs = _extract_backend_kwargs(engine_kwargs, backend_key)

    if resolved_spec is None:
        spec_to_check: Mapping[str, Any] | Any | None = parse_speculative_config(backend_kwargs)
    else:
        if not isinstance(resolved_spec, Mapping) and not _is_attribute_config_object(resolved_spec):
            raise ValueError(
                f"resolved_spec must be a mapping, config object, or None, got {type(resolved_spec).__name__}."
            )
        spec_to_check = resolved_spec

    if spec_to_check is not None:
        found_dlc, dlc_raw = _get_cli_value(spec_to_check, "draft_load_config", strip_none=True)
        if found_dlc:
            dlc = _parse_json_mapping(dlc_raw, field_name="speculative_config.draft_load_config")
            if dlc is not None:
                found_dlc_fmt, dlc_fmt = _get_cli_value(dlc, "load_format", strip_none=True, skip_blank_str=True)
                if found_dlc_fmt:
                    fmt_str = _validate_load_format_str(
                        dlc_fmt, field_name="speculative_config.draft_load_config.load_format"
                    ).strip()
                    return fmt_str, "speculative_config.draft_load_config.load_format"

    found_kw_fmt, kw_fmt = _get_cli_value(
        backend_kwargs,
        "load_format",
        strip_none=(backend_key == "vllm"),
        skip_blank_str=True,
    )
    if found_kw_fmt:
        if kw_fmt is None:
            return "none", f"engine_kwargs.{backend_key}.load_format"
        fmt_str = _validate_load_format_str(kw_fmt, field_name=f"engine_kwargs.{backend_key}.load_format").strip()
        return fmt_str, f"engine_kwargs.{backend_key}.load_format"

    if rollout_load_format is None:
        return "dummy", "rollout.load_format"
    effective = _validate_load_format_str(rollout_load_format, field_name="rollout.load_format").strip()
    if not effective:
        effective = "dummy"
    return effective, "rollout.load_format"


def get_drafter_lifecycle(
    kind: DrafterKind,
    actor_syncs_drafter: bool,
    *,
    non_mtp_policy: NonMtpPolicy = NonMtpPolicy.MANAGE,
) -> DrafterLifecycle:
    """Return the declarative :class:`DrafterLifecycle` for a drafter classification."""
    if not isinstance(kind, DrafterKind):
        raise ValueError(f"kind must be a DrafterKind, got {kind!r}.")
    if not isinstance(non_mtp_policy, NonMtpPolicy):
        raise ValueError(f"non_mtp_policy must be a NonMtpPolicy, got {non_mtp_policy!r}.")
    if actor_syncs_drafter and kind != DrafterKind.MTP:
        raise ValueError(f"actor_syncs_drafter=True is only supported for DrafterKind.MTP, got {kind.value!r}.")

    if kind == DrafterKind.NONE:
        return DrafterLifecycle(
            kind=DrafterKind.NONE,
            actor_syncs_drafter=False,
            allow_dummy_load=True,
            sleep_policy=SleepPolicy.LEVEL_2_OK,
            preserve_patterns=(),
            sync_scope=SyncScope.NONE,
            reload_mode_policy=ReloadModePolicy.DIRECT_OK,
            external_update_entrypoint=None,
            require_spec_decode_metrics=False,
        )
    if kind == DrafterKind.WEIGHTLESS:
        return DrafterLifecycle(
            kind=DrafterKind.WEIGHTLESS,
            actor_syncs_drafter=False,
            allow_dummy_load=True,
            sleep_policy=SleepPolicy.LEVEL_2_OK,
            preserve_patterns=(),
            sync_scope=SyncScope.NONE,
            reload_mode_policy=ReloadModePolicy.DIRECT_OK,
            external_update_entrypoint=None,
            require_spec_decode_metrics=True,
        )
    if kind == DrafterKind.MTP and actor_syncs_drafter:
        return DrafterLifecycle(
            kind=DrafterKind.MTP,
            actor_syncs_drafter=True,
            allow_dummy_load=True,
            sleep_policy=SleepPolicy.SLEEP_LEVEL_1,
            preserve_patterns=(),
            sync_scope=SyncScope.ACTOR_SYNCED,
            reload_mode_policy=ReloadModePolicy.DIRECT_OK,
            external_update_entrypoint=None,
            require_spec_decode_metrics=True,
        )
    if kind == DrafterKind.MTP:
        return DrafterLifecycle(
            kind=DrafterKind.MTP,
            actor_syncs_drafter=False,
            allow_dummy_load=False,
            sleep_policy=SleepPolicy.PRESERVE_PARAMS,
            preserve_patterns=DEFAULT_DRAFTER_PRESERVE_PATTERNS,
            sync_scope=SyncScope.FROZEN_PRETRAINED,
            reload_mode_policy=ReloadModePolicy.LAYERWISE_REQUIRED,
            external_update_entrypoint=None,
            require_spec_decode_metrics=True,
        )

    if non_mtp_policy == NonMtpPolicy.REJECT_UNMANAGED:
        raise ValueError(
            "Standalone non-MTP speculative drafters are rejected under NonMtpPolicy.REJECT_UNMANAGED. "
            "Core manages MTP and weightless proposers only; use verl-SpeCo or disable speculative_config."
        )
    return DrafterLifecycle(
        kind=DrafterKind.STANDALONE,
        actor_syncs_drafter=False,
        allow_dummy_load=False,
        sleep_policy=SleepPolicy.PRESERVE_PARAMS,
        preserve_patterns=DEFAULT_DRAFTER_PRESERVE_PATTERNS,
        sync_scope=SyncScope.EXTERNAL_HOOK,
        reload_mode_policy=ReloadModePolicy.LAYERWISE_REQUIRED,
        external_update_entrypoint="start_draft_weight_update",
        require_spec_decode_metrics=True,
    )


def _normalize_pattern_sequence(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, bytes):
        raise ValueError("sleep preserve patterns must be a string or sequence of strings, got bytes.")
    if isinstance(raw, str):
        item = raw.strip()
        return (item,) if item else ()
    if isinstance(raw, Sequence):
        patterns: list[str] = []
        for item in raw:
            if not isinstance(item, str):
                raise ValueError(f"sleep preserve patterns must contain strings only, got {type(item).__name__}.")
            stripped = item.strip()
            if stripped:
                patterns.append(stripped)
        return tuple(patterns)
    raise ValueError(f"sleep preserve patterns must be a string or sequence of strings, got {type(raw).__name__}.")


def _merge_preserve_patterns(*pattern_groups: Sequence[str]) -> tuple[str, ...]:
    merged: list[str] = []
    seen: set[str] = set()
    for group in pattern_groups:
        for raw in group:
            item = str(raw).strip()
            if item and item not in seen:
                seen.add(item)
                merged.append(item)
    return tuple(merged)


def resolve_drafter_plan(
    *,
    activation: SpeculationActivation | None = None,
    rollout_mtp: Mapping[str, Any] | Any | None = None,
    engine_kwargs: Mapping[str, Any] | Any | None = None,
    backend: str = "vllm",
    actor_strategy: str | None = None,
    rollout_load_format: str | None = "dummy",
    target_model_path: str | None = None,
    non_mtp_policy: NonMtpPolicy = NonMtpPolicy.MANAGE,
    supports_sleep_preserve_params: bool = True,
    existing_sleep_preserve_patterns: Sequence[str] = (),
    explicit_reload_mode: str | None = None,
) -> ResolvedDrafterPlan:
    """Resolve startup validation, sleep preservation, reload mode, and telemetry flags."""
    backend_key = _normalize_backend(backend)
    backend_kwargs = _extract_backend_kwargs(engine_kwargs, backend_key)

    if explicit_reload_mode is not None:
        normalized_explicit_reload = _normalize_reload_mode(explicit_reload_mode, field_name="explicit_reload_mode")
    else:
        normalized_explicit_reload = None

    if activation is None:
        activation = build_speculation_activation(
            rollout_mtp=rollout_mtp,
            engine_kwargs=engine_kwargs,
            backend=backend_key,
            target_model_path=target_model_path,
        )
    resolved_spec = activation.speculative_config
    syncs_drafter = actor_syncs_drafter(activation.kind, actor_strategy)

    try:
        lifecycle = get_drafter_lifecycle(
            activation.kind,
            syncs_drafter,
            non_mtp_policy=non_mtp_policy,
        )
    except ValueError as exc:
        if activation.kind == DrafterKind.STANDALONE and non_mtp_policy == NonMtpPolicy.REJECT_UNMANAGED:
            spec_method = _read_field(resolved_spec, "method") if resolved_spec else None
            spec_model = _read_field(resolved_spec, "model") if resolved_spec else None
            details = []
            if spec_method:
                details.append(f"method={spec_method!r}")
            if spec_model:
                details.append(f"model={spec_model!r}")
            detail_suffix = f" (detected {', '.join(details)})" if details else ""
            raise ValueError(f"{exc}{detail_suffix}") from exc
        raise

    effective_load_format, load_format_source = resolve_effective_draft_load_format(
        rollout_load_format=rollout_load_format,
        engine_kwargs=engine_kwargs,
        resolved_spec=resolved_spec,
        backend=backend_key,
    )
    if not lifecycle.allow_dummy_load and effective_load_format.lower().startswith("dummy"):
        strategy_label = actor_strategy if actor_strategy else "unset"
        raise ValueError(
            f"Drafter kind {lifecycle.kind.value!r} (actor_strategy={strategy_label!r}) cannot use "
            f"effective draft load_format={effective_load_format!r} from {load_format_source}. "
            "Set rollout.load_format=auto or speculative_config.draft_load_config.load_format=auto."
        )

    found_backend_preserve, raw_backend_preserve = _get_cli_value(
        backend_kwargs,
        "sleep_preserve_parameter_names",
        strip_none=True,
    )
    backend_preserve = _normalize_pattern_sequence(raw_backend_preserve) if found_backend_preserve else ()
    user_preserve = _normalize_pattern_sequence(existing_sleep_preserve_patterns)
    warnings: list[str] = []

    if lifecycle.sleep_policy == SleepPolicy.PRESERVE_PARAMS:
        if supports_sleep_preserve_params:
            resolved_sleep_level = 2
            resolved_sleep_preserve_patterns = _merge_preserve_patterns(
                user_preserve,
                backend_preserve,
                lifecycle.preserve_patterns,
            )
        else:
            resolved_sleep_level = 1
            resolved_sleep_preserve_patterns = _merge_preserve_patterns(user_preserve, backend_preserve)
            warnings.append(
                f"Engine does not advertise sleep_preserve_parameter_names; falling back from sleep level 2 "
                f"parameter preservation to sleep level 1 for drafter kind {lifecycle.kind.value!r}."
            )
    elif lifecycle.sleep_policy == SleepPolicy.SLEEP_LEVEL_1:
        resolved_sleep_level = 1
        resolved_sleep_preserve_patterns = _merge_preserve_patterns(user_preserve, backend_preserve)
    else:
        resolved_sleep_level = 2
        resolved_sleep_preserve_patterns = _merge_preserve_patterns(user_preserve, backend_preserve)

    recommended_reload_mode: str | None
    if backend_key == "vllm":
        if lifecycle.reload_mode_policy == ReloadModePolicy.LAYERWISE_REQUIRED:
            recommended_reload_mode = "layerwise"
            if normalized_explicit_reload == "direct":
                strategy_label = actor_strategy if actor_strategy else "unset"
                raise ValueError(
                    f"Explicit reload_mode={explicit_reload_mode!r} conflicts with drafter kind "
                    f"{lifecycle.kind.value!r} (actor_strategy={strategy_label!r}, "
                    f"sync_scope={lifecycle.sync_scope.value!r}). Use VLLM_RELOAD_MODE=layerwise."
                )
        else:
            recommended_reload_mode = "direct"
    else:
        recommended_reload_mode = None

    enable_vllm_per_request_metrics = (
        activation.active and backend_key == "vllm" and lifecycle.require_spec_decode_metrics
    )
    enable_sglang_draft_backup = (
        activation.active and backend_key == "sglang" and lifecycle.sync_scope != SyncScope.NONE
    )

    return ResolvedDrafterPlan(
        kind=activation.kind,
        speculation_active=activation.active,
        lifecycle=lifecycle,
        effective_draft_load_format=effective_load_format,
        draft_load_format_source=load_format_source,
        resolved_sleep_level=resolved_sleep_level,
        resolved_sleep_preserve_patterns=resolved_sleep_preserve_patterns,
        recommended_reload_mode=recommended_reload_mode,
        enable_vllm_per_request_metrics=enable_vllm_per_request_metrics,
        enable_sglang_draft_backup=enable_sglang_draft_backup,
        warnings=tuple(warnings),
    )


def _select_absent_sentinel(first: str, second: str) -> str:
    code = 0
    while True:
        candidate = chr(code)
        if candidate not in first and candidate not in second:
            return candidate
        code += 1


def _pattern_covers(preserved_pattern: str, required_pattern: str) -> bool:
    """Return True when ``preserved_pattern`` equals or soundly glob-subsumes ``required_pattern``."""
    if preserved_pattern in {"*", "**"}:
        return True
    if preserved_pattern == required_pattern:
        return True
    if any(ch in preserved_pattern or ch in required_pattern for ch in ("?", "[")):
        return False
    sentinel = _select_absent_sentinel(preserved_pattern, required_pattern)
    return fnmatch.fnmatchcase(required_pattern.replace("*", ""), preserved_pattern) and fnmatch.fnmatchcase(
        required_pattern.replace("*", sentinel), preserved_pattern
    )


def _patterns_cover_required(required: Sequence[str], preserved: Sequence[str]) -> bool:
    if isinstance(required, (str, bytes)) or isinstance(preserved, (str, bytes)):
        raise TypeError("required and preserved must be sequences of pattern strings, not a bare str/bytes.")
    required_list = [str(pattern).strip() for pattern in required if str(pattern).strip()]
    if not required_list:
        return True
    preserved_list = [str(pattern).strip() for pattern in preserved if str(pattern).strip()]
    if not preserved_list:
        return False
    return all(any(_pattern_covers(pres, req) for pres in preserved_list) for req in required_list)


class DrafterLifecycleStateMachine:
    """Deterministic runtime state machine validating drafter weight transitions."""

    def __init__(self, plan: ResolvedDrafterPlan, *, strict: bool = True) -> None:
        self._plan = plan
        self._strict = strict
        self._state = (
            DrafterWeightState.INACTIVE
            if plan.lifecycle.sync_scope == SyncScope.NONE
            else DrafterWeightState.UNINITIALIZED
        )
        self._pre_sleep_state: DrafterWeightState | None = None
        self._history: list[DrafterTransitionRecord] = []

    @property
    def state(self) -> DrafterWeightState:
        """Current tracked drafter weight state."""
        return self._state

    @property
    def is_healthy(self) -> bool:
        """True unless the drafter entered ``INVALIDATED`` or ``FAILED``."""
        return self._state not in (DrafterWeightState.INVALIDATED, DrafterWeightState.FAILED)

    @property
    def history(self) -> tuple[DrafterTransitionRecord, ...]:
        """Immutable tuple of recorded lifecycle transitions."""
        return tuple(self._history)

    def _record(
        self,
        event: str,
        next_state: DrafterWeightState,
        detail: str,
        *,
        error_message: str | None = None,
    ) -> DrafterWeightState:
        prev_state = self._state
        self._state = next_state
        self._history.append(
            DrafterTransitionRecord(
                step=len(self._history) + 1,
                event=event,
                prev_state=prev_state,
                next_state=next_state,
                detail=detail,
            )
        )
        if error_message is not None and self._strict:
            raise DrafterLifecycleTransitionError(error_message)
        return self._state

    def on_load(self, *, effective_draft_load_format: str) -> DrafterWeightState:
        """Record initial drafter checkpoint loading from ``UNINITIALIZED`` (or ``INACTIVE``)."""
        if not isinstance(effective_draft_load_format, str):
            raise ValueError(
                f"effective_draft_load_format must be a string, got {type(effective_draft_load_format).__name__}."
            )
        fmt_norm = effective_draft_load_format.strip().lower()
        if not fmt_norm:
            msg = "effective_draft_load_format cannot be blank or whitespace."
            next_state = self._state if self._state == DrafterWeightState.FAILED else DrafterWeightState.INVALIDATED
            self._pre_sleep_state = None
            return self._record("load", next_state, msg, error_message=msg)

        scope = self._plan.lifecycle.sync_scope
        expected_source = DrafterWeightState.INACTIVE if scope == SyncScope.NONE else DrafterWeightState.UNINITIALIZED
        if self._state != expected_source:
            msg = (
                f"Cannot call on_load from state {self._state.value!r} for sync_scope={scope.value!r}; "
                f"expected {expected_source.value!r}."
            )
            next_state = self._state if not self.is_healthy else DrafterWeightState.FAILED
            if self.is_healthy:
                self._pre_sleep_state = None
            return self._record("load", next_state, msg, error_message=msg)

        is_dummy = fmt_norm.startswith("dummy")
        if scope == SyncScope.NONE:
            return self._record("load", DrafterWeightState.INACTIVE, f"no drafter weights (format={fmt_norm})")
        if scope in (SyncScope.FROZEN_PRETRAINED, SyncScope.EXTERNAL_HOOK):
            if is_dummy:
                msg = (
                    f"Invalid dummy load_format={effective_draft_load_format!r} for sync_scope={scope.value!r} "
                    f"(drafter_kind={self._plan.kind.value!r})."
                )
                self._pre_sleep_state = None
                return self._record("load", DrafterWeightState.INVALIDATED, msg, error_message=msg)
            self._pre_sleep_state = None
            return self._record(
                "load",
                DrafterWeightState.READY_PRETRAINED,
                f"loaded pretrained drafter weights (format={fmt_norm})",
            )

        # ACTOR_SYNCED
        self._pre_sleep_state = None
        if is_dummy:
            return self._record(
                "load",
                DrafterWeightState.UNINITIALIZED,
                f"dummy load accepted; awaiting actor weight sync (format={fmt_norm})",
            )
        return self._record(
            "load",
            DrafterWeightState.READY_PRETRAINED,
            f"loaded pretrained actor-synced drafter weights (format={fmt_norm})",
        )

    def on_sleep(
        self,
        *,
        sleep_level: int,
        preserved_param_patterns: Sequence[str] = (),
    ) -> DrafterWeightState:
        """Record an engine sleep event and verify drafter weight preservation."""
        if isinstance(sleep_level, bool) or not isinstance(sleep_level, int) or sleep_level < 0:
            raise ValueError(f"sleep_level must be a non-negative integer, got {sleep_level!r}.")
        preserved_patterns = _normalize_pattern_sequence(preserved_param_patterns)

        scope = self._plan.lifecycle.sync_scope
        if scope == SyncScope.NONE:
            return self._record("sleep", DrafterWeightState.INACTIVE, f"no drafter weights (level={sleep_level})")
        if not self.is_healthy:
            msg = f"Cannot sleep drafter from unhealthy state {self._state.value!r} (level={sleep_level})."
            return self._record("sleep", self._state, msg, error_message=msg)
        if self._state == DrafterWeightState.SLEEPING_PRESERVED:
            msg = f"Cannot sleep drafter while already SLEEPING_PRESERVED (level={sleep_level})."
            self._pre_sleep_state = None
            return self._record("sleep", DrafterWeightState.FAILED, msg, error_message=msg)
        if sleep_level == 0:
            return self._record("sleep", self._state, "sleep level 0 keeps drafter weights resident")
        if self._state == DrafterWeightState.UNINITIALIZED and scope in (
            SyncScope.FROZEN_PRETRAINED,
            SyncScope.EXTERNAL_HOOK,
        ):
            msg = (
                f"Cannot sleep uninitialized drafter at level {sleep_level} for sync_scope={scope.value!r} "
                f"(drafter_kind={self._plan.kind.value!r})."
            )
            self._pre_sleep_state = None
            return self._record("sleep", DrafterWeightState.INVALIDATED, msg, error_message=msg)

        if sleep_level == 1:
            if scope == SyncScope.ACTOR_SYNCED and self._state == DrafterWeightState.UNINITIALIZED:
                return self._record(
                    "sleep",
                    DrafterWeightState.UNINITIALIZED,
                    "sleep level 1 on uninitialized actor-synced drafter remains UNINITIALIZED",
                )
            self._pre_sleep_state = self._state
            return self._record(
                "sleep",
                DrafterWeightState.SLEEPING_PRESERVED,
                "sleep level 1 preserves drafter weights on host",
            )

        # sleep_level >= 2
        if scope in (SyncScope.FROZEN_PRETRAINED, SyncScope.EXTERNAL_HOOK):
            required = self._plan.lifecycle.preserve_patterns
            if not _patterns_cover_required(required, preserved_patterns):
                msg = (
                    f"Sleep level {sleep_level} discarded drafter weights for sync_scope={scope.value!r}; "
                    f"missing preserve patterns {required!r} in {preserved_patterns!r}."
                )
                self._pre_sleep_state = None
                return self._record("sleep", DrafterWeightState.INVALIDATED, msg, error_message=msg)
            self._pre_sleep_state = self._state
            return self._record(
                "sleep",
                DrafterWeightState.SLEEPING_PRESERVED,
                f"sleep level {sleep_level} preserved drafter patterns {preserved_patterns!r}",
            )

        # ACTOR_SYNCED: level 2 discard is valid because the next actor sync restores weights.
        self._pre_sleep_state = None
        return self._record(
            "sleep",
            DrafterWeightState.UNINITIALIZED,
            f"sleep level {sleep_level} discarded actor-synced drafter weights until next sync",
        )

    def on_wake(self) -> DrafterWeightState:
        """Record an engine wake event.

        Restores the pre-sleep state from ``SLEEPING_PRESERVED``, stays
        ``INACTIVE`` for ``SyncScope.NONE``, and stays ``UNINITIALIZED`` for
        ``ACTOR_SYNCED`` (awaiting sync after level-2 discard). Calling
        ``on_wake()`` when already awake raises ``DrafterLifecycleTransitionError``
        when ``strict=True`` and leaves the state unchanged when ``strict=False``.
        """
        scope = self._plan.lifecycle.sync_scope
        if scope == SyncScope.NONE:
            return self._record("wake", DrafterWeightState.INACTIVE, "no drafter weights")
        if not self.is_healthy:
            msg = f"Cannot wake drafter cleanly from unhealthy state {self._state.value!r}."
            return self._record("wake", self._state, msg, error_message=msg)
        if self._state == DrafterWeightState.SLEEPING_PRESERVED:
            restored = self._pre_sleep_state or DrafterWeightState.READY_PRETRAINED
            self._pre_sleep_state = None
            return self._record("wake", restored, f"restored preserved state {restored.value!r}")
        if scope == SyncScope.ACTOR_SYNCED and self._state == DrafterWeightState.UNINITIALIZED:
            return self._record("wake", DrafterWeightState.UNINITIALIZED, "awaiting actor sync after sleep")
        msg = f"Unexpected on_wake() while drafter is not sleeping (state={self._state.value!r})."
        return self._record("wake", self._state, msg, error_message=msg)

    def on_actor_weight_sync(
        self,
        *,
        reload_mode: str,
        includes_drafter_weights: bool,
    ) -> DrafterWeightState:
        """Record an actor-to-rollout weight sync step."""
        mode_norm = _normalize_reload_mode(reload_mode, field_name="reload_mode")
        if not isinstance(includes_drafter_weights, bool):
            raise ValueError(f"includes_drafter_weights must be a bool, got {type(includes_drafter_weights).__name__}.")

        scope = self._plan.lifecycle.sync_scope
        if scope == SyncScope.NONE:
            return self._record("actor_weight_sync", DrafterWeightState.INACTIVE, "no drafter weights")
        if not self.is_healthy:
            msg = (
                f"Cannot apply actor weight sync from unhealthy state {self._state.value!r} "
                f"(reload_mode={mode_norm!r})."
            )
            return self._record("actor_weight_sync", self._state, msg, error_message=msg)
        if self._state == DrafterWeightState.SLEEPING_PRESERVED:
            msg = (
                f"Cannot apply actor weight sync while SLEEPING_PRESERVED (reload_mode={mode_norm!r}); "
                "call on_wake() first."
            )
            self._pre_sleep_state = None
            return self._record("actor_weight_sync", DrafterWeightState.FAILED, msg, error_message=msg)

        if scope == SyncScope.ACTOR_SYNCED:
            if not includes_drafter_weights:
                msg = (
                    f"Actor weight sync omitted drafter weights for sync_scope={scope.value!r} "
                    f"(reload_mode={mode_norm!r})."
                )
                self._pre_sleep_state = None
                return self._record("actor_weight_sync", DrafterWeightState.FAILED, msg, error_message=msg)
            self._pre_sleep_state = None
            return self._record(
                "actor_weight_sync",
                DrafterWeightState.READY_SYNCED,
                f"actor synced drafter weights (reload_mode={mode_norm!r})",
            )

        # FROZEN_PRETRAINED or EXTERNAL_HOOK
        if scope == SyncScope.EXTERNAL_HOOK and includes_drafter_weights:
            msg = (
                f"Unexpected actor weight sync including drafter weights for sync_scope={scope.value!r} "
                f"(drafter_kind={self._plan.kind.value!r}). Use on_external_draft_update() instead."
            )
            self._pre_sleep_state = None
            return self._record("actor_weight_sync", DrafterWeightState.FAILED, msg, error_message=msg)

        if not includes_drafter_weights and mode_norm == "direct":
            msg = (
                f"Direct reload without drafter weights fails completeness checks for "
                f"sync_scope={scope.value!r} (drafter_kind={self._plan.kind.value!r}). "
                "Use VLLM_RELOAD_MODE=layerwise."
            )
            self._pre_sleep_state = None
            return self._record("actor_weight_sync", DrafterWeightState.FAILED, msg, error_message=msg)

        if self._state == DrafterWeightState.UNINITIALIZED and not includes_drafter_weights:
            msg = (
                f"Actor weight sync ({mode_norm!r}) ran while drafter is uninitialized and omitted "
                f"drafter weights for sync_scope={scope.value!r}."
            )
            self._pre_sleep_state = None
            return self._record("actor_weight_sync", DrafterWeightState.INVALIDATED, msg, error_message=msg)

        if scope == SyncScope.FROZEN_PRETRAINED:
            next_state = DrafterWeightState.READY_SYNCED if includes_drafter_weights else self._state
            detail = (
                "actor unexpectedly included drafter weights"
                if includes_drafter_weights
                else f"layerwise actor sync preserved {self._state.value!r}"
            )
            return self._record("actor_weight_sync", next_state, detail)

        return self._record(
            "actor_weight_sync",
            self._state,
            f"actor sync (reload_mode={mode_norm!r}) preserved external-hook state {self._state.value!r}",
        )

    def on_external_draft_update(self) -> DrafterWeightState:
        """Record an explicit out-of-band draft weight update via the external hook seam."""
        scope = self._plan.lifecycle.sync_scope
        if scope != SyncScope.EXTERNAL_HOOK:
            msg = (
                f"External draft update is only allowed for sync_scope={SyncScope.EXTERNAL_HOOK.value!r}, "
                f"got {scope.value!r}."
            )
            return self._record("external_draft_update", self._state, msg, error_message=msg)
        if not self.is_healthy:
            msg = f"Cannot run external draft update from unhealthy state {self._state.value!r}."
            return self._record("external_draft_update", self._state, msg, error_message=msg)
        if self._state == DrafterWeightState.SLEEPING_PRESERVED:
            msg = "Cannot run external draft update while SLEEPING_PRESERVED; call on_wake() first."
            self._pre_sleep_state = None
            return self._record("external_draft_update", DrafterWeightState.FAILED, msg, error_message=msg)

        self._pre_sleep_state = None
        return self._record(
            "external_draft_update",
            DrafterWeightState.READY_SYNCED,
            "external hook updated standalone drafter weights",
        )

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable summary snapshot including plain-dict transition records."""
        return {
            "kind": self._plan.kind.value,
            "sync_scope": self._plan.lifecycle.sync_scope.value,
            "state": self._state.value,
            "is_healthy": self.is_healthy,
            "pre_sleep_state": self._pre_sleep_state.value if self._pre_sleep_state is not None else None,
            "transition_count": len(self._history),
            "history": [
                {
                    "step": rec.step,
                    "event": rec.event,
                    "prev_state": rec.prev_state.value,
                    "next_state": rec.next_state.value,
                    "detail": rec.detail,
                }
                for rec in self._history
            ],
        }
