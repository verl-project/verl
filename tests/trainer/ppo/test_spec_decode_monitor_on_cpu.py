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
"""0-GPU CPU tests for the standalone speculative decoding health monitor."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import logging
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest

_OPTIONAL_RUNTIME_DEPS = frozenset({"transformers", "vllm", "ray", "sglang", "tensordict", "torch"})
_MODULE_NAME = "verl.trainer.ppo.spec_decode_monitor"
_STANDALONE_NAME = "_standalone_spec_decode_monitor"
_MODULE_PATH = Path(__file__).resolve().parents[3] / "verl" / "trainer" / "ppo" / "spec_decode_monitor.py"


def _load_spec_decode_monitor() -> ModuleType:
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


_sdm = _load_spec_decode_monitor()

SpecDecodeHealthMonitor = _sdm.SpecDecodeHealthMonitor
SpecDecodeMonitorConfig = _sdm.SpecDecodeMonitorConfig
SpecDecodeStepInput = _sdm.SpecDecodeStepInput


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


def test_inactive_monitor_returns_empty_metrics():
    monitor = SpecDecodeHealthMonitor(drafter_kind="none", speculation_active=False)
    report = monitor.observe(
        SpecDecodeStepInput(
            step=1,
            total_responses=8,
            reported_responses=0,
            draft_tokens_total=None,
            accepted_tokens_total=None,
            verify_steps_total=None,
        )
    )
    assert report.metrics == {}
    assert report.status == "inactive"
    assert report.warning_message is None
    assert report.alert_triggered is False
    assert report.consecutive_low_accept_steps == 0


def test_missing_stats_true_coverage_and_resets_last_accept_rate(caplog: pytest.LogCaptureFixture):
    monitor = SpecDecodeHealthMonitor(drafter_kind="eagle3", speculation_active=True)
    healthy = monitor.observe(
        SpecDecodeStepInput(
            step=0,
            total_responses=10,
            reported_responses=10,
            draft_tokens_total=500,
            accepted_tokens_total=200,
            verify_steps_total=250,
        )
    )
    assert healthy.status == "healthy"
    assert monitor.state_snapshot()["last_accept_rate"] == pytest.approx(0.4)

    with caplog.at_level(logging.WARNING):
        report = monitor.observe(
            SpecDecodeStepInput(
                step=1,
                total_responses=10,
                reported_responses=6,
                draft_tokens_total=None,
                accepted_tokens_total=None,
                verify_steps_total=None,
            )
        )
    assert report.status == "missing_stats"
    assert "rollout/spec_accept_rate" not in report.metrics
    assert report.metrics["rollout/spec_metrics_missing"] == 1.0
    assert report.metrics["rollout/spec_stats_coverage"] == pytest.approx(0.6)
    assert report.metrics["rollout/spec_dead_drafter_alert"] == 0.0
    assert report.alert_triggered is False
    assert monitor.state_snapshot()["last_accept_rate"] is None
    assert report.warning_message is not None
    assert "per_request_spec_decode_metrics=summary" in report.warning_message
    assert any("stats are missing" in rec.message for rec in caplog.records)


def test_missing_stats_preserves_low_accept_streak():
    # R2-6: low -> missing_stats -> low -> dead_drafter_alert
    monitor = SpecDecodeHealthMonitor(
        config=SpecDecodeMonitorConfig(min_accept_rate=0.05, min_draft_tokens=256, consecutive_steps=2),
        drafter_kind="mtp",
    )
    s1 = monitor.observe(
        SpecDecodeStepInput(
            step=1,
            total_responses=10,
            reported_responses=10,
            draft_tokens_total=500,
            accepted_tokens_total=5,
            verify_steps_total=250,
        )
    )
    assert s1.status == "low_accept_warning"
    assert s1.consecutive_low_accept_steps == 1

    s2 = monitor.observe(
        SpecDecodeStepInput(
            step=2,
            total_responses=10,
            reported_responses=0,
            draft_tokens_total=None,
            accepted_tokens_total=None,
            verify_steps_total=None,
        )
    )
    assert s2.status == "missing_stats"
    assert s2.consecutive_low_accept_steps == 1

    s3 = monitor.observe(
        SpecDecodeStepInput(
            step=3,
            total_responses=10,
            reported_responses=10,
            draft_tokens_total=500,
            accepted_tokens_total=5,
            verify_steps_total=250,
        )
    )
    assert s3.status == "dead_drafter_alert"
    assert s3.alert_triggered is True
    assert s3.consecutive_low_accept_steps == 2


def test_measured_zero_and_sm120_dead_drafter_alert(caplog: pytest.LogCaptureFixture):
    monitor = SpecDecodeHealthMonitor(
        config=SpecDecodeMonitorConfig(min_accept_rate=0.05, min_draft_tokens=256, consecutive_steps=2),
        drafter_kind="mtp",
        speculation_active=True,
    )
    with caplog.at_level(logging.WARNING):
        step1 = monitor.observe(
            SpecDecodeStepInput(
                step=1,
                total_responses=32,
                reported_responses=32,
                draft_tokens_total=513_000,
                accepted_tokens_total=3,
                verify_steps_total=171_000,
            )
        )
        step2 = monitor.observe(
            SpecDecodeStepInput(
                step=2,
                total_responses=32,
                reported_responses=32,
                draft_tokens_total=500,
                accepted_tokens_total=0,
                verify_steps_total=250,
            )
        )

    assert step1.status == "low_accept_warning"
    assert step1.alert_triggered is False
    assert step1.consecutive_low_accept_steps == 1
    assert step1.metrics["rollout/spec_accept_rate"] == pytest.approx(3 / 513_000)
    assert step1.metrics["rollout/spec_metrics_missing"] == 0.0
    assert step1.metrics["rollout/spec_draft_tokens_total"] == 513_000.0
    assert step1.metrics["rollout/spec_dead_drafter_alert"] == 0.0
    assert step1.warning_message is not None
    assert "source=aggregate" in step1.warning_message

    assert step2.status == "dead_drafter_alert"
    assert step2.alert_triggered is True
    assert step2.consecutive_low_accept_steps == 2
    assert step2.metrics["rollout/spec_accept_rate"] == 0.0
    assert step2.metrics["rollout/spec_accept_length"] == 1.0
    assert step2.metrics["rollout/spec_dead_drafter_alert"] == 1.0
    assert step2.metrics["rollout/spec_consecutive_low_accept_steps"] == 2.0
    assert step2.warning_message is not None
    assert "mtp" in step2.warning_message
    assert "source=aggregate, aggregate=0/500 tokens" in step2.warning_message
    assert "dummy load_format" in step2.warning_message
    assert "level-2 sleep wipe" in step2.warning_message
    assert "missing draft weight sync" in step2.warning_message
    assert any("DEAD DRAFTER ALERT" in rec.message for rec in caplog.records)


def test_zero_draft_tokens_omits_accept_rate_and_preserves_last_rate():
    monitor = SpecDecodeHealthMonitor(drafter_kind="eagle3")
    healthy = monitor.observe(
        SpecDecodeStepInput(
            step=1,
            total_responses=8,
            reported_responses=8,
            draft_tokens_total=500,
            accepted_tokens_total=200,
            verify_steps_total=250,
        )
    )
    assert healthy.status == "healthy"
    assert monitor.state_snapshot()["last_accept_rate"] == pytest.approx(0.4)

    zero_draft = monitor.observe(
        SpecDecodeStepInput(
            step=2,
            total_responses=8,
            reported_responses=8,
            draft_tokens_total=0,
            accepted_tokens_total=0,
            verify_steps_total=0,
        )
    )
    assert zero_draft.status == "small_sample"
    assert "rollout/spec_accept_rate" not in zero_draft.metrics
    assert zero_draft.metrics["rollout/spec_draft_tokens_total"] == 0.0
    assert monitor.state_snapshot()["last_accept_rate"] == pytest.approx(0.4)


def test_mean_accept_rate_warning_labels_source():
    monitor = SpecDecodeHealthMonitor(
        config=SpecDecodeMonitorConfig(min_accept_rate=0.05, min_draft_tokens=256, consecutive_steps=2),
        drafter_kind="eagle3",
    )
    report = monitor.observe(
        SpecDecodeStepInput(
            step=1,
            total_responses=10,
            reported_responses=10,
            draft_tokens_total=500,
            accepted_tokens_total=30,
            verify_steps_total=250,
            mean_accept_rate=0.02,
        )
    )
    assert report.status == "low_accept_warning"
    assert report.warning_message is not None
    assert "source=mean_accept_rate, aggregate=30/500 tokens" in report.warning_message


def test_empty_batch_and_small_sample_guard_do_not_trigger_or_reset():
    monitor = SpecDecodeHealthMonitor(
        config=SpecDecodeMonitorConfig(min_accept_rate=0.05, min_draft_tokens=256, consecutive_steps=2),
        drafter_kind="eagle3",
    )

    empty = monitor.observe(
        SpecDecodeStepInput(
            step=0,
            total_responses=0,
            reported_responses=0,
            draft_tokens_total=None,
            accepted_tokens_total=None,
            verify_steps_total=None,
        )
    )
    assert empty.status == "small_sample"
    assert empty.metrics["rollout/spec_metrics_missing"] == 0.0
    assert empty.alert_triggered is False

    s1 = monitor.observe(
        SpecDecodeStepInput(
            step=1,
            total_responses=8,
            reported_responses=8,
            draft_tokens_total=500,
            accepted_tokens_total=5,
            verify_steps_total=200,
        )
    )
    assert s1.consecutive_low_accept_steps == 1

    tiny = monitor.observe(
        SpecDecodeStepInput(
            step=2,
            total_responses=4,
            reported_responses=4,
            draft_tokens_total=100,
            accepted_tokens_total=0,
            verify_steps_total=50,
        )
    )
    assert tiny.status == "small_sample"
    assert tiny.alert_triggered is False
    assert tiny.consecutive_low_accept_steps == 1

    s3 = monitor.observe(
        SpecDecodeStepInput(
            step=3,
            total_responses=8,
            reported_responses=8,
            draft_tokens_total=500,
            accepted_tokens_total=5,
            verify_steps_total=200,
        )
    )
    assert s3.status == "dead_drafter_alert"
    assert s3.alert_triggered is True
    assert s3.consecutive_low_accept_steps == 2


def test_single_healthy_step_resets_streak():
    monitor = SpecDecodeHealthMonitor(
        config=SpecDecodeMonitorConfig(min_accept_rate=0.05, min_draft_tokens=256, consecutive_steps=2),
        drafter_kind="mtp",
    )
    s1 = monitor.observe(
        SpecDecodeStepInput(
            step=1,
            total_responses=10,
            reported_responses=10,
            draft_tokens_total=500,
            accepted_tokens_total=5,
            verify_steps_total=250,
        )
    )
    assert s1.consecutive_low_accept_steps == 1

    healthy = monitor.observe(
        SpecDecodeStepInput(
            step=2,
            total_responses=10,
            reported_responses=10,
            draft_tokens_total=500,
            accepted_tokens_total=235,
            verify_steps_total=250,
        )
    )
    assert healthy.status == "healthy"
    assert healthy.consecutive_low_accept_steps == 0
    assert healthy.metrics["rollout/spec_dead_drafter_alert"] == 0.0

    s3 = monitor.observe(
        SpecDecodeStepInput(
            step=3,
            total_responses=10,
            reported_responses=10,
            draft_tokens_total=500,
            accepted_tokens_total=5,
            verify_steps_total=250,
        )
    )
    assert s3.status == "low_accept_warning"
    assert s3.alert_triggered is False
    assert s3.consecutive_low_accept_steps == 1


def test_partial_coverage_and_explicit_mean_overrides():
    monitor = SpecDecodeHealthMonitor(drafter_kind="eagle3")
    report = monitor.observe(
        SpecDecodeStepInput(
            step=4,
            total_responses=10,
            reported_responses=6,
            draft_tokens_total=600,
            accepted_tokens_total=120,
            verify_steps_total=None,
            mean_accept_rate=0.25,
            mean_accept_length=1.8,
        )
    )
    assert report.status == "healthy"
    assert report.metrics["rollout/spec_stats_coverage"] == pytest.approx(0.6)
    assert report.metrics["rollout/spec_accept_rate"] == pytest.approx(0.25)
    assert report.metrics["rollout/spec_accept_length"] == pytest.approx(1.8)

    no_len = monitor.observe(
        SpecDecodeStepInput(
            step=5,
            total_responses=10,
            reported_responses=5,
            draft_tokens_total=500,
            accepted_tokens_total=100,
            verify_steps_total=None,
        )
    )
    assert "rollout/spec_accept_length" not in no_len.metrics


def test_strict_mode_raises_runtime_error_and_updates_snapshot(caplog: pytest.LogCaptureFixture):
    monitor = SpecDecodeHealthMonitor(
        config=SpecDecodeMonitorConfig(min_accept_rate=0.05, min_draft_tokens=256, consecutive_steps=1, strict=True),
        drafter_kind="eagle3",
    )
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="DEAD DRAFTER ALERT"):
        monitor.observe(
            SpecDecodeStepInput(
                step=7,
                total_responses=16,
                reported_responses=16,
                draft_tokens_total=400,
                accepted_tokens_total=0,
                verify_steps_total=200,
            )
        )
    assert any("DEAD DRAFTER ALERT" in rec.message for rec in caplog.records)
    snap = monitor.state_snapshot()
    assert snap["last_step"] == 7
    assert snap["last_status"] == "dead_drafter_alert"
    assert snap["alert_count"] == 1
    assert snap["consecutive_low_accept_steps"] == 1

    monitor.reset()
    reset_snap = monitor.state_snapshot()
    assert reset_snap["consecutive_low_accept_steps"] == 0
    assert reset_snap["last_step"] is None
    assert reset_snap["last_status"] == "unobserved"
    assert reset_snap["alert_count"] == 0
    assert reset_snap["missing_steps"] == 0


def test_config_and_input_validation():
    with pytest.raises(ValueError, match="min_accept_rate"):
        SpecDecodeMonitorConfig(min_accept_rate=-0.1)
    with pytest.raises(ValueError, match="min_accept_rate"):
        SpecDecodeMonitorConfig(min_accept_rate=1.1)
    with pytest.raises(ValueError, match="min_accept_rate"):
        SpecDecodeMonitorConfig(min_accept_rate=math.nan)
    with pytest.raises(ValueError, match="min_draft_tokens"):
        SpecDecodeMonitorConfig(min_draft_tokens=0)
    with pytest.raises(ValueError, match="min_draft_tokens"):
        SpecDecodeMonitorConfig(min_draft_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="consecutive_steps"):
        SpecDecodeMonitorConfig(consecutive_steps=0)
    with pytest.raises(ValueError, match="strict must be a bool"):
        SpecDecodeMonitorConfig(strict=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="drafter_kind cannot be 'none'"):
        SpecDecodeHealthMonitor(drafter_kind="none", speculation_active=True)

    with pytest.raises(ValueError, match="reported_responses"):
        SpecDecodeStepInput(
            step=1,
            total_responses=4,
            reported_responses=5,
            draft_tokens_total=100,
            accepted_tokens_total=10,
            verify_steps_total=10,
        )
    with pytest.raises(ValueError, match="accepted_tokens_total"):
        SpecDecodeStepInput(
            step=1,
            total_responses=4,
            reported_responses=4,
            draft_tokens_total=100,
            accepted_tokens_total=101,
            verify_steps_total=10,
        )
    with pytest.raises(ValueError, match="total_responses == 0"):
        SpecDecodeStepInput(
            step=1,
            total_responses=0,
            reported_responses=0,
            draft_tokens_total=10,
            accepted_tokens_total=0,
            verify_steps_total=0,
        )
    with pytest.raises(ValueError, match="reported_responses == 0"):
        SpecDecodeStepInput(
            step=1,
            total_responses=4,
            reported_responses=0,
            draft_tokens_total=5000,
            accepted_tokens_total=0,
            verify_steps_total=1000,
        )
    with pytest.raises(ValueError, match="verify_steps_total == 0"):
        SpecDecodeStepInput(
            step=1,
            total_responses=4,
            reported_responses=4,
            draft_tokens_total=500,
            accepted_tokens_total=100,
            verify_steps_total=0,
        )
    with pytest.raises(ValueError, match="draft_tokens_total == 0"):
        SpecDecodeStepInput(
            step=1,
            total_responses=4,
            reported_responses=4,
            draft_tokens_total=0,
            accepted_tokens_total=0,
            verify_steps_total=0,
            mean_accept_rate=0.8,
        )
    with pytest.raises(ValueError, match="accepted_tokens_total == 0"):
        SpecDecodeStepInput(
            step=1,
            total_responses=4,
            reported_responses=4,
            draft_tokens_total=500,
            accepted_tokens_total=0,
            verify_steps_total=250,
            mean_accept_rate=0.8,
        )
    with pytest.raises(ValueError, match="mean_accept_rate == 0.0"):
        SpecDecodeStepInput(
            step=1,
            total_responses=4,
            reported_responses=4,
            draft_tokens_total=500,
            accepted_tokens_total=500,
            verify_steps_total=250,
            mean_accept_rate=0.0,
        )
    with pytest.raises(ValueError, match="mean_accept_rate"):
        SpecDecodeStepInput(
            step=1,
            total_responses=4,
            reported_responses=4,
            draft_tokens_total=100,
            accepted_tokens_total=10,
            verify_steps_total=10,
            mean_accept_rate=math.inf,
        )
    with pytest.raises(ValueError, match="mean_accept_length"):
        SpecDecodeStepInput(
            step=1,
            total_responses=4,
            reported_responses=4,
            draft_tokens_total=100,
            accepted_tokens_total=10,
            verify_steps_total=10,
            mean_accept_length=-1.0,
        )
