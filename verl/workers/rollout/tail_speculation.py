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
"""Tail-gated speculation, GRPO sibling-corpus drafting, and sleep-level guards.

Provides pure-Python rollout scheduling primitives for heavy-tailed RLVR (GRPO/DAPO)
generation:

- ``extract_speculative_method`` / ``resolve_speculative_sleep_level``: distinguish
  weight-free speculative methods (``suffix``, ``ngram``), which safely support
  level-2 sleep weight discard, from draft-weight methods (``mtp``, ``eagle``,
  ``eagle3``, ``draft_model``, etc.), which must clamp to level-1 sleep so drafter
  weights survive hybrid sleep/wake cycles.
- ``TailSpeculationGate`` / ``AcceptanceCircuitBreaker``: bypass speculation during
  high-concurrency bulk phases (``B > tail_batch_threshold``) for zero bulk-phase
  verification overhead, lock tail verification token counts ``B * (K_eff + 1)`` to
  pre-captured static graph buckets, and trip open on acceptance-rate collapse.
- ``PromptGroupCorpus`` / ``GRPOSiblingCorpusManager``: maintain a bounded per-UID
  ring buffer of completed sibling trajectories (with ``-1`` boundary sentinels) to
  supply zero-weight, zero-staleness suffix drafts to remaining tail stragglers.
- ``IdleReplicaSpreadPolicy``: ROI-gated decision helper for migrating crowded tail
  stragglers onto idle peer replicas.
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

STATELESS_SPECULATIVE_METHODS: frozenset[str] = frozenset({"none", "suffix", "ngram"})
STATEFUL_SPECULATIVE_METHODS: frozenset[str] = frozenset(
    {"mtp", "eagle", "eagle3", "draft_model", "medusa", "mlp_speculator", "dflash", "dflash2", "dspark"}
)

_SEPARATOR_SENTINEL = -1
_MAX_TRACKED_ROLLOUT_IDS = 4096


def _require_strict_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool/float), got {type(value).__name__}: {value!r}")
    return value


def _require_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}: {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def extract_speculative_method(speculative_config: Mapping[str, Any] | str | None) -> str | None:
    """Extract normalized speculative decoding method name from a vLLM speculative config.

    Returns ``None`` when no speculative decoding is configured. For non-empty
    configurations without an explicit ``method`` (or unparseable payloads), returns
    ``"draft_model"`` when ``model`` is set or ``"unknown"`` so callers fail closed
    to preserving weights across sleep cycles.
    """
    if speculative_config is None:
        return None

    parsed: Any = speculative_config
    if isinstance(speculative_config, str):
        text = speculative_config.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return "unknown"
        if parsed is None:
            return None

    if not isinstance(parsed, Mapping):
        return "unknown"
    if not parsed or all(v is None for v in parsed.values()):
        return None

    method = parsed.get("method")
    if isinstance(method, str):
        norm = method.strip().lower()
        if norm:
            return norm
    elif method is not None:
        return "unknown"

    if parsed.get("model"):
        return "draft_model"
    return "unknown"


def resolve_speculative_sleep_level(
    *,
    mtp_rollout_enabled: bool = False,
    speculative_config: Mapping[str, Any] | str | None = None,
    sparse_update: bool = False,
    lora_as_adapter: bool = False,
    lora_resync_base: bool = False,
) -> int:
    """Resolve the deepest safe vLLM sleep level for hybrid rollout weight sync.

    Draft-weight speculative methods (configured via ``mtp`` or ``engine_kwargs``
    ``speculative_config``) require level-1 sleep because actor weight sync is not
    guaranteed to restore drafter-only weights discarded by level-2 sleep.
    Weight-free methods (``suffix``, ``ngram``) have no draft weights and safely
    preserve level-2 sleep unless another constraint (sparse update or non-resynced
    LoRA adapter) requires level 1.
    """
    if mtp_rollout_enabled or sparse_update:
        return 1
    spec_method = extract_speculative_method(speculative_config)
    if spec_method is not None and spec_method not in STATELESS_SPECULATIVE_METHODS:
        return 1
    if lora_as_adapter:
        return 2 if lora_resync_base else 1
    return 2


@dataclass(frozen=True)
class TailGateConfig:
    """Configuration for tail-only speculative gating and idle-replica straggler spread."""

    tail_batch_threshold: int = 8
    max_spec_tokens: int = 7
    graph_buckets: tuple[int, ...] = (1, 2, 4, 8)
    min_accept_rate: float = 0.25
    breaker_window: int = 32
    breaker_min_proposed: int = 16
    breaker_cooldown_steps: int = 16
    min_spread_prefix_len: int = 4096
    max_cold_prefill_len: int = 16384
    min_spread_roi: float = 3.0
    prefill_toks_per_sec: float = 1800.0
    decode_toks_per_sec_crowded: float = 35.0
    decode_toks_per_sec_dedicated: float = 95.0
    kv_pool_transfer_sec: float = 0.20

    def __post_init__(self) -> None:
        tail_thresh = _require_strict_int(self.tail_batch_threshold, "tail_batch_threshold")
        max_spec = _require_strict_int(self.max_spec_tokens, "max_spec_tokens")
        b_win = _require_strict_int(self.breaker_window, "breaker_window")
        b_min_p = _require_strict_int(self.breaker_min_proposed, "breaker_min_proposed")
        b_cool = _require_strict_int(self.breaker_cooldown_steps, "breaker_cooldown_steps")
        min_pref = _require_strict_int(self.min_spread_prefix_len, "min_spread_prefix_len")
        max_cold = _require_strict_int(self.max_cold_prefill_len, "max_cold_prefill_len")

        if tail_thresh < 1:
            raise ValueError(f"tail_batch_threshold must be >= 1, got {tail_thresh}")
        if max_spec < 0:
            raise ValueError(f"max_spec_tokens must be >= 0, got {max_spec}")
        if not self.graph_buckets:
            raise ValueError("graph_buckets must be non-empty")

        validated_buckets: list[int] = []
        for bucket in self.graph_buckets:
            bi = _require_strict_int(bucket, "graph_buckets element")
            if bi < 1:
                raise ValueError(f"graph_buckets must contain positive integers, got {self.graph_buckets}")
            validated_buckets.append(bi)
        if tuple(validated_buckets) != tuple(sorted(set(validated_buckets))):
            raise ValueError(f"graph_buckets must be strictly ascending unique positive ints, got {self.graph_buckets}")
        object.__setattr__(self, "graph_buckets", tuple(validated_buckets))
        if tail_thresh > validated_buckets[-1]:
            raise ValueError(
                f"tail_batch_threshold ({tail_thresh}) must be <= max(graph_buckets) ({validated_buckets[-1]}) "
                "so every tail step maps to a pre-captured static graph bucket."
            )

        min_acc = _require_finite_float(self.min_accept_rate, "min_accept_rate")
        min_roi = _require_finite_float(self.min_spread_roi, "min_spread_roi")
        pref_tps = _require_finite_float(self.prefill_toks_per_sec, "prefill_toks_per_sec")
        dec_crowd = _require_finite_float(self.decode_toks_per_sec_crowded, "decode_toks_per_sec_crowded")
        dec_ded = _require_finite_float(self.decode_toks_per_sec_dedicated, "decode_toks_per_sec_dedicated")
        kv_sec = _require_finite_float(self.kv_pool_transfer_sec, "kv_pool_transfer_sec")

        if not (0.0 <= min_acc <= 1.0):
            raise ValueError(f"min_accept_rate must be in [0, 1], got {min_acc}")
        if b_win < 1 or b_min_p < 1 or b_cool < 1:
            raise ValueError("breaker_window, breaker_min_proposed, and breaker_cooldown_steps must be >= 1")
        if min_pref < 0:
            raise ValueError(f"min_spread_prefix_len must be >= 0, got {min_pref}")
        if max_cold < min_pref:
            raise ValueError(f"max_cold_prefill_len ({max_cold}) must be >= min_spread_prefix_len ({min_pref})")
        if min_roi <= 1.0:
            raise ValueError(f"min_spread_roi must be > 1.0, got {min_roi}")
        if pref_tps <= 0.0:
            raise ValueError("prefill_toks_per_sec must be > 0")
        if dec_crowd <= 0.0 or dec_ded <= 0.0:
            raise ValueError("decode throughput parameters must be > 0")
        if dec_ded <= dec_crowd:
            raise ValueError(
                f"decode_toks_per_sec_dedicated ({dec_ded}) must be > decode_toks_per_sec_crowded ({dec_crowd})"
            )
        if kv_sec < 0.0:
            raise ValueError(f"kv_pool_transfer_sec must be >= 0, got {kv_sec}")


@dataclass(frozen=True)
class TailSpeculationDecision:
    """Per-step scheduling decision emitted by ``TailSpeculationGate``."""

    active: bool
    k_eff: int
    verify_tokens: int
    graph_bucket: int | None
    reason: str
    probe_id: int | None = None


@dataclass(frozen=True)
class SpreadDecision:
    """Decision on whether to migrate an excess straggler onto an idle peer replica."""

    should_spread: bool
    target_replica_id: int | None
    estimated_transfer_sec: float
    estimated_savings_sec: float
    roi_ratio: float
    reason: str


class AcceptanceCircuitBreaker:
    """Rolling acceptance-rate circuit breaker for speculative rollout safety.

    Trips open when the rolling accepted/proposed ratio falls below
    ``min_accept_rate`` once at least ``min_proposed`` draft tokens have been
    observed. After ``cooldown_steps`` bypassed speculative-eligible tail steps,
    allows a single ``half_open`` probe step before closing or re-opening.
    """

    def __init__(
        self,
        *,
        min_accept_rate: float = 0.25,
        window: int = 32,
        min_proposed: int = 16,
        cooldown_steps: int = 16,
    ) -> None:
        min_acc = _require_finite_float(min_accept_rate, "min_accept_rate")
        win = _require_strict_int(window, "window")
        min_p = _require_strict_int(min_proposed, "min_proposed")
        cool = _require_strict_int(cooldown_steps, "cooldown_steps")
        if not (0.0 <= min_acc <= 1.0):
            raise ValueError(f"min_accept_rate must be in [0, 1], got {min_acc}")
        if win < 1 or min_p < 1 or cool < 1:
            raise ValueError("window, min_proposed, and cooldown_steps must be >= 1")
        self.min_accept_rate = min_acc
        self.window = win
        self.min_proposed = min_p
        self.cooldown_steps = cool

        self._history: deque[tuple[int, int]] = deque(maxlen=self.window)
        self._state: str = "closed"
        self._cooldown_remaining: int = 0
        self._probe_in_flight: bool = False
        self._active_probe_id: int | None = None
        self._next_probe_id: int = 1
        self._trip_count: int = 0

    @property
    def state(self) -> str:
        """Current circuit breaker state: ``closed``, ``open``, or ``half_open``."""
        return self._state

    @property
    def probe_in_flight(self) -> bool:
        """Whether a single half-open recovery probe is currently in flight."""
        return self._probe_in_flight

    @property
    def active_probe_id(self) -> int | None:
        """Identifier of the currently in-flight half-open probe, or ``None``."""
        return self._active_probe_id if self._probe_in_flight else None

    @property
    def trip_count(self) -> int:
        """Number of times the breaker has tripped into the open state."""
        return self._trip_count

    @property
    def rolling_proposed(self) -> int:
        """Total draft tokens proposed within the rolling observation window."""
        return sum(p for p, _ in self._history)

    @property
    def rolling_accepted(self) -> int:
        """Total draft tokens accepted within the rolling observation window."""
        return sum(a for _, a in self._history)

    @property
    def rolling_accept_rate(self) -> float | None:
        """Rolling acceptance ratio, or ``None`` when no drafts were observed."""
        total_p = self.rolling_proposed
        if total_p <= 0:
            return None
        return self.rolling_accepted / float(total_p)

    def _start_probe(self) -> None:
        self._probe_in_flight = True
        self._active_probe_id = self._next_probe_id
        self._next_probe_id += 1

    def allow_speculation(self) -> bool:
        """Return whether speculation is permitted on a speculative-eligible step."""
        if self._state == "closed":
            return True
        if self._state == "half_open":
            if self._probe_in_flight:
                return False
            self._start_probe()
            return True
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return False
        self._state = "half_open"
        self._start_probe()
        return True

    def release_unobserved_probe(self, *, probe_id: int | None = None) -> None:
        """Release an in-flight half-open probe when zero valid drafts were proposed."""
        if self._state == "half_open" and self._probe_in_flight:
            if probe_id is not None and probe_id != self._active_probe_id:
                return
            self._probe_in_flight = False
            self._active_probe_id = None

    def observe(self, proposed: int, accepted: int, *, probe_id: int | None = None) -> None:
        """Record target-model verification counts from a speculative step."""
        p = _require_strict_int(proposed, "proposed")
        a = _require_strict_int(accepted, "accepted")
        if p < 0 or a < 0 or a > p:
            raise ValueError(f"Invalid verification counts: proposed={p}, accepted={a}")
        if p == 0:
            self.release_unobserved_probe(probe_id=probe_id)
            return
        if self._state == "open":
            return

        if self._state == "half_open":
            if not self._probe_in_flight:
                return
            if probe_id is not None and probe_id != self._active_probe_id:
                return
            self._probe_in_flight = False
            self._active_probe_id = None
            if (a / float(p)) >= self.min_accept_rate:
                self._state = "closed"
                self._history.clear()
                self._history.append((p, a))
            else:
                self._state = "open"
                self._cooldown_remaining = self.cooldown_steps
                self._trip_count += 1
            return

        self._history.append((p, a))
        total_p = self.rolling_proposed
        if total_p >= self.min_proposed:
            rate = self.rolling_accepted / float(total_p)
            if rate < self.min_accept_rate:
                self._state = "open"
                self._cooldown_remaining = self.cooldown_steps
                self._probe_in_flight = False
                self._active_probe_id = None
                self._trip_count += 1

    def reset(self) -> None:
        """Reset breaker history and return to the closed state."""
        self._history.clear()
        self._state = "closed"
        self._cooldown_remaining = 0
        self._probe_in_flight = False
        self._active_probe_id = None


class TailSpeculationGate:
    """Concurrency-gated speculative step planner locked to static graph buckets."""

    def __init__(self, config: TailGateConfig | None = None) -> None:
        self.config = config or TailGateConfig()
        self.breaker = AcceptanceCircuitBreaker(
            min_accept_rate=self.config.min_accept_rate,
            window=self.config.breaker_window,
            min_proposed=self.config.breaker_min_proposed,
            cooldown_steps=self.config.breaker_cooldown_steps,
        )
        self._bulk_steps: int = 0
        self._tail_spec_steps: int = 0
        self._tail_ar_steps: int = 0
        self._breaker_bypass_steps: int = 0

    @property
    def max_tail_graph_bucket(self) -> int:
        """Largest static graph token bucket configured for tail execution."""
        return self.config.graph_buckets[-1]

    def _select_graph_bucket(self, num_tokens: int) -> int:
        for bucket in self.config.graph_buckets:
            if bucket >= num_tokens:
                return bucket
        raise RuntimeError(f"num_tokens={num_tokens} exceeds max_tail_graph_bucket={self.max_tail_graph_bucket}")

    def plan_step(self, num_running_reqs: int, *, spec_enabled: bool = True) -> TailSpeculationDecision:
        """Compute ``k_eff`` and static graph bucket for the current decode step."""
        b_run = _require_strict_int(num_running_reqs, "num_running_reqs")
        if b_run < 0:
            raise ValueError(f"num_running_reqs must be >= 0, got {b_run}")
        if b_run == 0:
            return TailSpeculationDecision(
                active=False,
                k_eff=0,
                verify_tokens=0,
                graph_bucket=None,
                reason="empty_batch",
            )

        if b_run > self.config.tail_batch_threshold:
            self._bulk_steps += 1
            return TailSpeculationDecision(
                active=False,
                k_eff=0,
                verify_tokens=b_run,
                graph_bucket=None,
                reason="bulk_phase_bypass",
            )

        ar_bucket = self._select_graph_bucket(b_run)
        if not spec_enabled or self.config.max_spec_tokens == 0:
            self._tail_ar_steps += 1
            return TailSpeculationDecision(
                active=False,
                k_eff=0,
                verify_tokens=b_run,
                graph_bucket=ar_bucket,
                reason="spec_disabled",
            )

        # Compute feasible draft budget before touching the circuit breaker so
        # K=0 steps never consume cooldown or waste a half-open recovery probe.
        max_k_by_bucket = max(0, (self.max_tail_graph_bucket // b_run) - 1)
        k_eff = min(self.config.max_spec_tokens, max_k_by_bucket)
        if k_eff == 0:
            self._tail_ar_steps += 1
            return TailSpeculationDecision(
                active=False,
                k_eff=0,
                verify_tokens=b_run,
                graph_bucket=ar_bucket,
                reason="tail_ar_bucket_full",
            )

        if not self.breaker.allow_speculation():
            self._breaker_bypass_steps += 1
            return TailSpeculationDecision(
                active=False,
                k_eff=0,
                verify_tokens=b_run,
                graph_bucket=ar_bucket,
                reason="circuit_breaker_open",
            )

        verify_tokens = b_run * (k_eff + 1)
        bucket = self._select_graph_bucket(verify_tokens)
        self._tail_spec_steps += 1
        is_probe = self.breaker.state == "half_open"
        return TailSpeculationDecision(
            active=True,
            k_eff=k_eff,
            verify_tokens=verify_tokens,
            graph_bucket=bucket,
            reason="tail_spec_probe" if is_probe else "tail_spec_active",
            probe_id=self.breaker.active_probe_id if is_probe else None,
        )

    def observe_verification(self, proposed: int, accepted: int, *, probe_id: int | None = None) -> None:
        """Forward target verification counts to the acceptance circuit breaker."""
        self.breaker.observe(proposed, accepted, probe_id=probe_id)

    def stats(self) -> dict[str, int | float | str | None]:
        """Return step counters and circuit-breaker telemetry."""
        return {
            "bulk_steps": self._bulk_steps,
            "tail_spec_steps": self._tail_spec_steps,
            "tail_ar_steps": self._tail_ar_steps,
            "breaker_bypass_steps": self._breaker_bypass_steps,
            "breaker_state": self.breaker.state,
            "breaker_trip_count": self.breaker.trip_count,
            "rolling_accept_rate": self.breaker.rolling_accept_rate,
        }


class IdleReplicaSpreadPolicy:
    """Cost-benefit policy for spreading crowded tail stragglers onto idle peer replicas."""

    def __init__(self, config: TailGateConfig | None = None) -> None:
        self.config = config or TailGateConfig()

    def evaluate(
        self,
        *,
        local_running: int,
        peer_running_counts: Sequence[int],
        prefix_len: int,
        estimated_remaining_tokens: int,
        kv_pool_hit: bool = False,
    ) -> SpreadDecision:
        """Decide whether migrating one straggler to an idle peer replica is ROI-positive."""
        loc_run = _require_strict_int(local_running, "local_running")
        pref_len = _require_strict_int(prefix_len, "prefix_len")
        rem_toks = _require_strict_int(estimated_remaining_tokens, "estimated_remaining_tokens")
        if loc_run < 0 or pref_len < 0:
            raise ValueError(f"local_running ({loc_run}) and prefix_len ({pref_len}) must be >= 0")

        idle_peers: list[int] = []
        for idx, cnt in enumerate(peer_running_counts):
            ci = _require_strict_int(cnt, f"peer_running_counts[{idx}]")
            if ci < 0:
                raise ValueError(f"peer_running_counts[{idx}] must be >= 0, got {ci}")
            if ci == 0:
                idle_peers.append(idx)

        if loc_run < 2:
            return SpreadDecision(False, None, 0.0, 0.0, 0.0, "local_already_dedicated")
        if not idle_peers:
            return SpreadDecision(False, None, 0.0, 0.0, 0.0, "no_idle_peer")
        if pref_len < self.config.min_spread_prefix_len:
            return SpreadDecision(False, None, 0.0, 0.0, 0.0, "prefix_below_trigger")
        if rem_toks <= 0:
            return SpreadDecision(False, None, 0.0, 0.0, 0.0, "no_remaining_tokens")
        if not kv_pool_hit and pref_len > self.config.max_cold_prefill_len:
            return SpreadDecision(False, None, 0.0, 0.0, 0.0, "cold_prefill_too_long")

        transfer_sec = (
            self.config.kv_pool_transfer_sec if kv_pool_hit else (pref_len / self.config.prefill_toks_per_sec)
        )
        crowded_sec = rem_toks / self.config.decode_toks_per_sec_crowded
        dedicated_sec = rem_toks / self.config.decode_toks_per_sec_dedicated
        gross_savings = max(0.0, crowded_sec - dedicated_sec)
        roi = gross_savings / max(transfer_sec, 1e-6)

        if not math.isfinite(roi) or roi < self.config.min_spread_roi:
            return SpreadDecision(
                should_spread=False,
                target_replica_id=None,
                estimated_transfer_sec=transfer_sec,
                estimated_savings_sec=gross_savings,
                roi_ratio=roi,
                reason="roi_below_threshold",
            )

        return SpreadDecision(
            should_spread=True,
            target_replica_id=idle_peers[0],
            estimated_transfer_sec=transfer_sec,
            estimated_savings_sec=gross_savings,
            roi_ratio=roi,
            reason="spread_to_idle_kv_pool" if kv_pool_hit else "spread_to_idle_cold_prefill",
        )


@dataclass(frozen=True)
class SiblingCorpusConfig:
    """Configuration for per-prompt GRPO sibling suffix ring buffers."""

    max_depth: int = 8
    min_match_len: int = 2
    corpus_capacity_tokens: int = 65536
    max_active_uids: int = 256
    enable_local_history: bool = True
    enable_sibling_corpus: bool = True
    min_confidence: float = 0.0

    def __post_init__(self) -> None:
        max_d = _require_strict_int(self.max_depth, "max_depth")
        min_m = _require_strict_int(self.min_match_len, "min_match_len")
        cap = _require_strict_int(self.corpus_capacity_tokens, "corpus_capacity_tokens")
        max_u = _require_strict_int(self.max_active_uids, "max_active_uids")
        min_c = _require_finite_float(self.min_confidence, "min_confidence")

        if max_d < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_d}")
        if min_m < 1 or min_m > max_d:
            raise ValueError(f"min_match_len must be in [1, max_depth={max_d}], got {min_m}")
        if cap < 16:
            raise ValueError(f"corpus_capacity_tokens must be >= 16, got {cap}")
        if max_u < 1:
            raise ValueError(f"max_active_uids must be >= 1, got {max_u}")
        if not (0.0 <= min_c <= 1.0):
            raise ValueError(f"min_confidence must be in [0, 1], got {min_c}")


@dataclass(frozen=True)
class SuffixDraftResult:
    """Output of a single suffix draft lookup."""

    draft_tokens: list[int]
    num_valid: int
    match_len: int
    source: Literal["none", "local", "sibling"]
    confidence: float


@dataclass
class SiblingCorpusStats:
    """Telemetry counters for sibling corpus ingestion and suffix proposals."""

    ingested_rollouts: int = 0
    ingested_tokens: int = 0
    transfer_bytes_est: int = 0
    evicted_uids: int = 0
    proposals_total: int = 0
    hits_local: int = 0
    hits_sibling: int = 0
    misses: int = 0
    total_proposed_tokens: int = 0
    total_accepted_tokens: int = 0


def _validate_non_negative_tokens(token_ids: Sequence[int]) -> list[int]:
    validated: list[int] = []
    for idx, tok in enumerate(token_ids):
        if isinstance(tok, bool) or not isinstance(tok, int) or tok < 0:
            raise ValueError(f"token_ids[{idx}] must be a non-negative int, got {tok!r}")
        validated.append(tok)
    return validated


class PromptGroupCorpus:
    """Bounded token ring and multi-depth suffix index for one GRPO prompt UID."""

    def __init__(self, *, max_depth: int, capacity_tokens: int) -> None:
        self.max_depth = _require_strict_int(max_depth, "max_depth")
        self.capacity_tokens = _require_strict_int(capacity_tokens, "capacity_tokens")
        if self.max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {self.max_depth}")
        if self.capacity_tokens < 16:
            raise ValueError(f"capacity_tokens must be >= 16, got {self.capacity_tokens}")
        self._tokens: list[int] = []
        self._base_offset: int = 0
        self._suffix_end: dict[tuple[int, ...], int] = {}
        self._ingested_rollout_ids: OrderedDict[str, None] = OrderedDict()

    @property
    def num_tokens(self) -> int:
        """Current number of stored tokens (including boundary sentinels)."""
        return len(self._tokens)

    @property
    def total_end_offset(self) -> int:
        """Monotonic logical end offset across ring evictions."""
        return self._base_offset + len(self._tokens)

    def _index_range(self, start_end_local: int, stop_end_local: int) -> None:
        """Index suffixes with at least one non-sentinel continuation token."""
        toks = self._tokens
        n = len(toks)
        base = self._base_offset
        max_d = self.max_depth
        hi = min(stop_end_local, n)
        for end_local in range(max(1, start_end_local), hi):
            if toks[end_local] == _SEPARATOR_SENTINEL or toks[end_local - 1] == _SEPARATOR_SENTINEL:
                continue
            max_len = min(max_d, end_local)
            for depth in range(1, max_len + 1):
                if toks[end_local - depth] == _SEPARATOR_SENTINEL:
                    break
                key = tuple(toks[end_local - depth : end_local])
                self._suffix_end[key] = base + end_local

    def _rebuild_index(self) -> None:
        self._suffix_end.clear()
        self._index_range(1, len(self._tokens))

    def ingest(self, token_ids: Sequence[int], *, rollout_id: str | None = None) -> int:
        """Append a completed sibling trajectory into the bounded ring buffer.

        Returns the number of newly ingested tokens (0 for empty or duplicate
        ``rollout_id``). Rejects negative integers and booleans to preserve
        internal ``-1`` boundary sentinel integrity.
        """
        if not token_ids:
            return 0

        new_toks = _validate_non_negative_tokens(token_ids)

        if rollout_id is not None:
            if rollout_id in self._ingested_rollout_ids:
                return 0
            self._ingested_rollout_ids[rollout_id] = None
            while len(self._ingested_rollout_ids) > _MAX_TRACKED_ROLLOUT_IDS:
                self._ingested_rollout_ids.popitem(last=False)

        if self._tokens and self._tokens[-1] != _SEPARATOR_SENTINEL:
            seq = [_SEPARATOR_SENTINEL, *new_toks]
        else:
            seq = new_toks

        start_local = len(self._tokens)
        self._tokens.extend(seq)

        if len(self._tokens) > self.capacity_tokens:
            drop = len(self._tokens) - self.capacity_tokens
            self._tokens = self._tokens[drop:]
            self._base_offset += drop
            self._rebuild_index()
        else:
            self._index_range(max(1, start_local + 1), len(self._tokens))

        return len(new_toks)

    def lookup(
        self,
        history_token_ids: Sequence[int],
        *,
        min_match_len: int,
        k_eff: int,
    ) -> tuple[int, list[int]]:
        """Find longest matching suffix and return ``(match_len, continuation)``."""
        if k_eff <= 0 or not self._tokens or len(history_token_ids) < min_match_len:
            return 0, []

        max_d = min(self.max_depth, len(history_token_ids))
        base = self._base_offset
        toks = self._tokens
        n = len(toks)

        for depth in range(max_d, min_match_len - 1, -1):
            key = tuple(int(t) for t in history_token_ids[-depth:])
            if _SEPARATOR_SENTINEL in key:
                continue
            end_logical = self._suffix_end.get(key)
            if end_logical is None:
                continue
            end_local = end_logical - base
            if end_local < 0 or end_local >= n:
                continue
            cont: list[int] = []
            for pos in range(end_local, min(n, end_local + k_eff)):
                val = toks[pos]
                if val == _SEPARATOR_SENTINEL:
                    break
                cont.append(val)
            if cont:
                return depth, cont
        return 0, []

    def export_ring_int32(self) -> tuple[list[int], int]:
        """Export contiguous non-negative tokens for external suffix backends."""
        clean = [t for t in self._tokens if t >= 0]
        return clean, len(clean)


def _match_local_history(
    history_token_ids: Sequence[int],
    *,
    max_depth: int,
    min_match_len: int,
    k_eff: int,
) -> tuple[int, list[int]]:
    """Exact longest-suffix scan over a request's own prior history."""
    n = len(history_token_ids)
    if k_eff <= 0 or n < min_match_len + 1:
        return 0, []

    max_d = min(max_depth, n - 1)
    for depth in range(max_d, min_match_len - 1, -1):
        suffix = history_token_ids[n - depth : n]
        for end in range(n - 1, depth - 1, -1):
            if history_token_ids[end - depth : end] == suffix:
                cont = [int(t) for t in history_token_ids[end : min(n, end + k_eff)]]
                if cont:
                    return depth, cont
    return 0, []


class GRPOSiblingCorpusManager:
    """Manages bounded per-UID sibling suffix corpora and adaptive confidence stats."""

    def __init__(self, config: SiblingCorpusConfig | None = None) -> None:
        self.config = config or SiblingCorpusConfig()
        self._corpora: OrderedDict[str, PromptGroupCorpus] = OrderedDict()
        self._match_stats: dict[int, list[int]] = {d: [0, 0] for d in range(self.config.max_depth + 1)}
        self.stats = SiblingCorpusStats()

    def _get_or_create_corpus(self, prompt_uid: str) -> PromptGroupCorpus:
        corpus = self._corpora.get(prompt_uid)
        if corpus is not None:
            self._corpora.move_to_end(prompt_uid)
            return corpus
        while len(self._corpora) >= self.config.max_active_uids:
            self._corpora.popitem(last=False)
            self.stats.evicted_uids += 1
        corpus = PromptGroupCorpus(
            max_depth=self.config.max_depth,
            capacity_tokens=self.config.corpus_capacity_tokens,
        )
        self._corpora[prompt_uid] = corpus
        return corpus

    def ingest_completed_sibling(
        self,
        prompt_uid: str,
        response_token_ids: Sequence[int],
        *,
        rollout_id: str | None = None,
    ) -> int:
        """Ingest a completed sibling trajectory into ``prompt_uid``'s ring buffer."""
        if not response_token_ids:
            return 0
        validated = _validate_non_negative_tokens(response_token_ids)
        corpus = self._get_or_create_corpus(prompt_uid)
        added = corpus.ingest(validated, rollout_id=rollout_id)
        if added > 0:
            self.stats.ingested_rollouts += 1
            self.stats.ingested_tokens += added
            self.stats.transfer_bytes_est += added * 4
        return added

    def release_prompt_uid(self, prompt_uid: str) -> bool:
        """Release memory once all rollouts of ``prompt_uid`` have completed."""
        removed = self._corpora.pop(prompt_uid, None)
        if removed is not None:
            self.stats.evicted_uids += 1
            return True
        return False

    def active_prompt_uids(self) -> list[str]:
        """Return currently resident prompt UIDs in LRU-to-MRU order."""
        return list(self._corpora.keys())

    def export_corpus_ring(self, prompt_uid: str) -> tuple[list[int], int]:
        """Export contiguous non-negative token ring for ``prompt_uid``."""
        corpus = self._corpora.get(prompt_uid)
        if corpus is None:
            return [], 0
        self._corpora.move_to_end(prompt_uid)
        return corpus.export_ring_int32()

    def confidence_for_match_len(self, match_len: int) -> float:
        """Return Laplace-smoothed acceptance confidence ``(accepted + 1) / (observed + 2)``."""
        if match_len <= 0:
            return 0.0
        bucket = min(int(match_len), self.config.max_depth)
        obs, acc = self._match_stats[bucket]
        return (acc + 1.0) / (obs + 2.0)

    def observe_verification(self, match_len: int, proposed: int, accepted: int) -> None:
        """Update per-match-length confidence counters after verification."""
        mlen = _require_strict_int(match_len, "match_len")
        p = _require_strict_int(proposed, "proposed")
        a = _require_strict_int(accepted, "accepted")
        if p < 0 or a < 0 or a > p:
            raise ValueError(f"Invalid verification counts: proposed={p}, accepted={a}")
        if p == 0:
            return
        self.stats.total_proposed_tokens += p
        self.stats.total_accepted_tokens += a
        if mlen > 0:
            bucket = min(mlen, self.config.max_depth)
            self._match_stats[bucket][0] += p
            self._match_stats[bucket][1] += a

    def propose_for_request(
        self,
        prompt_uid: str,
        history_token_ids: Sequence[int],
        k_eff: int,
    ) -> SuffixDraftResult:
        """Propose up to ``k_eff`` draft tokens with longest-match / local-tiebreak rules."""
        k = _require_strict_int(k_eff, "k_eff")
        if k <= 0 or not history_token_ids:
            return SuffixDraftResult(draft_tokens=[], num_valid=0, match_len=0, source="none", confidence=0.0)

        self.stats.proposals_total += 1
        filler = int(history_token_ids[-1])

        local_len, local_cont = (
            _match_local_history(
                history_token_ids,
                max_depth=self.config.max_depth,
                min_match_len=self.config.min_match_len,
                k_eff=k,
            )
            if self.config.enable_local_history
            else (0, [])
        )

        sib_len, sib_cont = (0, [])
        if self.config.enable_sibling_corpus:
            corpus = self._corpora.get(prompt_uid)
            if corpus is not None:
                self._corpora.move_to_end(prompt_uid)
                sib_len, sib_cont = corpus.lookup(
                    history_token_ids,
                    min_match_len=self.config.min_match_len,
                    k_eff=k,
                )

        if local_len == 0 and sib_len == 0:
            self.stats.misses += 1
            return SuffixDraftResult(
                draft_tokens=[filler] * k,
                num_valid=0,
                match_len=0,
                source="none",
                confidence=0.0,
            )

        if sib_len > local_len:
            win_len, win_cont, source = sib_len, sib_cont, "sibling"
        else:
            win_len, win_cont, source = local_len, local_cont, "local"

        conf = self.confidence_for_match_len(win_len)
        if conf < self.config.min_confidence:
            self.stats.misses += 1
            return SuffixDraftResult(
                draft_tokens=[filler] * k,
                num_valid=0,
                match_len=0,
                source="none",
                confidence=conf,
            )

        if source == "sibling":
            self.stats.hits_sibling += 1
        else:
            self.stats.hits_local += 1

        num_valid = len(win_cont)
        padded = list(win_cont) + [filler] * (k - num_valid)
        return SuffixDraftResult(
            draft_tokens=padded,
            num_valid=num_valid,
            match_len=win_len,
            source=source,
            confidence=conf,
        )
