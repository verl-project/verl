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
"""Pure-stdlib health monitor distinguishing missing vs degraded spec-decode stats.

Designed for RFC #9497 Phase 1 so trainer loops can surface silent speculative
drafter failures (dummy load, level-2 sleep discard, or omitted draft weight
sync) without fabricating zero acceptance rates when engine telemetry is absent.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


@dataclass(frozen=True)
class SpecDecodeMonitorConfig:
    """Thresholds controlling dead-drafter detection and alert hysteresis."""

    min_accept_rate: float = 0.05
    min_draft_tokens: int = 256
    consecutive_steps: int = 2
    strict: bool = False

    def __post_init__(self) -> None:
        if not _is_finite_number(self.min_accept_rate) or not (0.0 <= float(self.min_accept_rate) <= 1.0):
            raise ValueError(f"min_accept_rate must be a finite number in [0.0, 1.0], got {self.min_accept_rate!r}.")
        if not _is_real_int(self.min_draft_tokens) or self.min_draft_tokens < 1:
            raise ValueError(f"min_draft_tokens must be an integer >= 1, got {self.min_draft_tokens!r}.")
        if not _is_real_int(self.consecutive_steps) or self.consecutive_steps < 1:
            raise ValueError(f"consecutive_steps must be an integer >= 1, got {self.consecutive_steps!r}.")
        if not isinstance(self.strict, bool):
            raise ValueError(f"strict must be a bool, got {type(self.strict).__name__}.")


@dataclass(frozen=True)
class SpecDecodeStepInput:
    """Aggregated speculative decoding counters observed for a single training step."""

    step: int
    total_responses: int
    reported_responses: int
    draft_tokens_total: int | None
    accepted_tokens_total: int | None
    verify_steps_total: int | None
    mean_accept_rate: float | None = None
    mean_accept_length: float | None = None

    def __post_init__(self) -> None:
        if not _is_real_int(self.step) or self.step < 0:
            raise ValueError(f"step must be a non-negative integer, got {self.step!r}.")
        if not _is_real_int(self.total_responses) or self.total_responses < 0:
            raise ValueError(f"total_responses must be a non-negative integer, got {self.total_responses!r}.")
        if not _is_real_int(self.reported_responses) or self.reported_responses < 0:
            raise ValueError(f"reported_responses must be a non-negative integer, got {self.reported_responses!r}.")
        if self.reported_responses > self.total_responses:
            raise ValueError(
                f"reported_responses ({self.reported_responses}) cannot exceed "
                f"total_responses ({self.total_responses})."
            )

        for field_name in ("draft_tokens_total", "accepted_tokens_total", "verify_steps_total"):
            value = getattr(self, field_name)
            if value is not None and (not _is_real_int(value) or value < 0):
                raise ValueError(f"{field_name} must be a non-negative integer or None, got {value!r}.")

        has_nonzero_counter = any(
            value is not None and value > 0
            for value in (self.draft_tokens_total, self.accepted_tokens_total, self.verify_steps_total)
        )
        if self.total_responses == 0 and has_nonzero_counter:
            raise ValueError("total_responses == 0 is inconsistent with nonzero draft/accepted/verify counters.")
        if self.reported_responses == 0 and has_nonzero_counter:
            raise ValueError("reported_responses == 0 is inconsistent with nonzero draft/accepted/verify counters.")

        if (
            self.draft_tokens_total is not None
            and self.accepted_tokens_total is not None
            and self.accepted_tokens_total > self.draft_tokens_total
        ):
            raise ValueError(
                f"accepted_tokens_total ({self.accepted_tokens_total}) cannot exceed "
                f"draft_tokens_total ({self.draft_tokens_total})."
            )

        if self.verify_steps_total == 0 and self.accepted_tokens_total is not None and self.accepted_tokens_total > 0:
            raise ValueError(
                f"verify_steps_total == 0 is inconsistent with accepted_tokens_total={self.accepted_tokens_total}."
            )

        if self.mean_accept_rate is not None and (
            not _is_finite_number(self.mean_accept_rate) or not (0.0 <= float(self.mean_accept_rate) <= 1.0)
        ):
            raise ValueError(
                f"mean_accept_rate must be a finite number in [0.0, 1.0] or None, got {self.mean_accept_rate!r}."
            )

        if self.mean_accept_rate is not None and float(self.mean_accept_rate) > 0.0:
            if self.draft_tokens_total == 0:
                raise ValueError("mean_accept_rate > 0 is inconsistent with draft_tokens_total == 0.")
            if self.accepted_tokens_total == 0 and self.draft_tokens_total is not None and self.draft_tokens_total > 0:
                raise ValueError(
                    "mean_accept_rate > 0 is inconsistent with accepted_tokens_total == 0 and draft_tokens_total > 0."
                )

        if (
            self.mean_accept_rate is not None
            and float(self.mean_accept_rate) == 0.0
            and self.accepted_tokens_total is not None
            and self.accepted_tokens_total > 0
        ):
            raise ValueError("mean_accept_rate == 0.0 is inconsistent with accepted_tokens_total > 0.")

        if self.mean_accept_length is not None and (
            not _is_finite_number(self.mean_accept_length) or float(self.mean_accept_length) < 0.0
        ):
            raise ValueError(
                f"mean_accept_length must be a finite non-negative number or None, got {self.mean_accept_length!r}."
            )


@dataclass(frozen=True)
class SpecDecodeStepReport:
    """Health evaluation and emitted telemetry metrics for one training step."""

    metrics: dict[str, float]
    status: str
    warning_message: str | None
    consecutive_low_accept_steps: int
    alert_triggered: bool


class SpecDecodeHealthMonitor:
    """Track speculative acceptance health across steps with hysteresis and recovery."""

    def __init__(
        self,
        config: SpecDecodeMonitorConfig | None = None,
        drafter_kind: str = "unknown",
        speculation_active: bool = True,
    ) -> None:
        if not isinstance(speculation_active, bool):
            raise ValueError(f"speculation_active must be a bool, got {type(speculation_active).__name__}.")
        self._config = config if config is not None else SpecDecodeMonitorConfig()
        self._drafter_kind = str(drafter_kind.value) if hasattr(drafter_kind, "value") else str(drafter_kind)
        if speculation_active and self._drafter_kind.strip().lower() == "none":
            raise ValueError("drafter_kind cannot be 'none' when speculation_active=True.")
        self._speculation_active = speculation_active
        self._consecutive_low_accept_steps = 0
        self._last_step: int | None = None
        self._last_status: str = "inactive" if not self._speculation_active else "unobserved"
        self._last_accept_rate: float | None = None
        self._alert_count = 0
        self._missing_steps = 0

    def observe(self, step_input: SpecDecodeStepInput) -> SpecDecodeStepReport:
        """Evaluate a step's aggregated speculative counters and emit metrics/warnings."""
        if not self._speculation_active:
            self._last_step = step_input.step
            self._last_status = "inactive"
            return SpecDecodeStepReport(
                metrics={},
                status="inactive",
                warning_message=None,
                consecutive_low_accept_steps=0,
                alert_triggered=False,
            )

        self._last_step = step_input.step

        if step_input.total_responses == 0:
            self._last_status = "small_sample"
            return SpecDecodeStepReport(
                metrics={
                    "rollout/spec_stats_coverage": 0.0,
                    "rollout/spec_metrics_missing": 0.0,
                    "rollout/spec_dead_drafter_alert": 0.0,
                    "rollout/spec_consecutive_low_accept_steps": float(self._consecutive_low_accept_steps),
                },
                status="small_sample",
                warning_message=None,
                consecutive_low_accept_steps=self._consecutive_low_accept_steps,
                alert_triggered=False,
            )

        if (
            step_input.reported_responses == 0
            or step_input.draft_tokens_total is None
            or step_input.accepted_tokens_total is None
        ):
            self._missing_steps += 1
            self._last_status = "missing_stats"
            self._last_accept_rate = None
            coverage = step_input.reported_responses / step_input.total_responses
            warning = (
                f"[spec_decode] step={step_input.step} drafter_kind={self._drafter_kind}: speculative decoding is "
                f"active but stats are missing "
                f"(reported={step_input.reported_responses}/{step_input.total_responses}). "
                "Check per_request_spec_decode_metrics=summary on vLLM or meta_info spec_* extraction on SGLang; "
                "no zero accept rate was fabricated."
            )
            logger.warning("%s", warning)
            return SpecDecodeStepReport(
                metrics={
                    "rollout/spec_metrics_missing": 1.0,
                    "rollout/spec_stats_coverage": float(coverage),
                    "rollout/spec_dead_drafter_alert": 0.0,
                    "rollout/spec_consecutive_low_accept_steps": float(self._consecutive_low_accept_steps),
                },
                status="missing_stats",
                warning_message=warning,
                consecutive_low_accept_steps=self._consecutive_low_accept_steps,
                alert_triggered=False,
            )

        drafted = step_input.draft_tokens_total
        accepted = step_input.accepted_tokens_total
        coverage = step_input.reported_responses / step_input.total_responses

        metrics: dict[str, float] = {
            "rollout/spec_draft_tokens_total": float(drafted),
            "rollout/spec_stats_coverage": float(coverage),
            "rollout/spec_metrics_missing": 0.0,
        }

        if step_input.mean_accept_rate is not None:
            accept_rate: float | None = float(step_input.mean_accept_rate)
            rate_source = "mean_accept_rate"
        elif drafted > 0:
            accept_rate = accepted / drafted
            rate_source = "aggregate"
        else:
            accept_rate = None
            rate_source = "unavailable"

        if accept_rate is not None:
            self._last_accept_rate = accept_rate
            metrics["rollout/spec_accept_rate"] = float(accept_rate)

        if step_input.mean_accept_length is not None:
            metrics["rollout/spec_accept_length"] = float(step_input.mean_accept_length)
        elif step_input.verify_steps_total is not None and step_input.verify_steps_total > 0:
            metrics["rollout/spec_accept_length"] = float(1.0 + accepted / step_input.verify_steps_total)

        if accept_rate is None or drafted < self._config.min_draft_tokens:
            self._last_status = "small_sample"
            metrics["rollout/spec_dead_drafter_alert"] = 0.0
            metrics["rollout/spec_consecutive_low_accept_steps"] = float(self._consecutive_low_accept_steps)
            return SpecDecodeStepReport(
                metrics=metrics,
                status="small_sample",
                warning_message=None,
                consecutive_low_accept_steps=self._consecutive_low_accept_steps,
                alert_triggered=False,
            )

        if accept_rate >= self._config.min_accept_rate:
            self._consecutive_low_accept_steps = 0
            self._last_status = "healthy"
            metrics["rollout/spec_dead_drafter_alert"] = 0.0
            metrics["rollout/spec_consecutive_low_accept_steps"] = 0.0
            return SpecDecodeStepReport(
                metrics=metrics,
                status="healthy",
                warning_message=None,
                consecutive_low_accept_steps=0,
                alert_triggered=False,
            )

        self._consecutive_low_accept_steps += 1
        streak = self._consecutive_low_accept_steps
        metrics["rollout/spec_consecutive_low_accept_steps"] = float(streak)

        if streak >= self._config.consecutive_steps:
            self._alert_count += 1
            self._last_status = "dead_drafter_alert"
            metrics["rollout/spec_dead_drafter_alert"] = 1.0
            warning = (
                f"[spec_decode] DEAD DRAFTER ALERT step={step_input.step} drafter_kind={self._drafter_kind}: "
                f"accept_rate={accept_rate:.4%} (source={rate_source}, aggregate={accepted}/{drafted} tokens) "
                f"below threshold {self._config.min_accept_rate:.2%} for {streak} consecutive steps. "
                "Likely causes: dummy load_format, level-2 sleep wipe without draft.* preservation, "
                "or missing draft weight sync."
            )
            logger.warning("%s", warning)
            if self._config.strict:
                raise RuntimeError(warning)
            return SpecDecodeStepReport(
                metrics=metrics,
                status="dead_drafter_alert",
                warning_message=warning,
                consecutive_low_accept_steps=streak,
                alert_triggered=True,
            )

        self._last_status = "low_accept_warning"
        metrics["rollout/spec_dead_drafter_alert"] = 0.0
        warning = (
            f"[spec_decode] LOW ACCEPT WARNING step={step_input.step} drafter_kind={self._drafter_kind}: "
            f"accept_rate={accept_rate:.4%} (source={rate_source}, aggregate={accepted}/{drafted} tokens) "
            f"below threshold {self._config.min_accept_rate:.2%} (streak={streak}/{self._config.consecutive_steps})."
        )
        logger.warning("%s", warning)
        return SpecDecodeStepReport(
            metrics=metrics,
            status="low_accept_warning",
            warning_message=warning,
            consecutive_low_accept_steps=streak,
            alert_triggered=False,
        )

    def reset(self) -> None:
        """Clear accumulated streak and step history counters."""
        self._consecutive_low_accept_steps = 0
        self._last_step = None
        self._last_status = "inactive" if not self._speculation_active else "unobserved"
        self._last_accept_rate = None
        self._alert_count = 0
        self._missing_steps = 0

    def state_snapshot(self) -> dict[str, Any]:
        """Return a serializable snapshot of monitor state."""
        return {
            "drafter_kind": self._drafter_kind,
            "speculation_active": self._speculation_active,
            "consecutive_low_accept_steps": self._consecutive_low_accept_steps,
            "last_step": self._last_step,
            "last_status": self._last_status,
            "last_accept_rate": self._last_accept_rate,
            "alert_count": self._alert_count,
            "missing_steps": self._missing_steps,
        }
