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
"""CPU unit tests for the idle PPO clip warning under a lagging rollout sampler."""

import logging
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.rollout_corr_helper import IdleClipDetector
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync


def test_warns_once_after_consecutive_lagging_steps(caplog):
    """Warn once when decoupled mode has unset IS/RS, high KL, and zero clip fraction."""
    detector = IdleClipDetector()
    cfg = RolloutCorrectionConfig.disabled()

    with caplog.at_level(logging.WARNING):
        assert not detector.observe(1, {"rollout_corr/kl": 0.12, "actor/pg_clipfrac": 0.0}, cfg)
        assert not detector.observe(2, {"rollout_corr/kl": 0.25, "actor/pg_clipfrac": 0.0}, cfg)
        assert len(caplog.records) == 0

        assert detector.observe(3, {"rollout_corr/kl": 0.80, "actor/pg_clipfrac": 0.0}, cfg)
        assert len(caplog.records) == 1
        msg = caplog.records[0].getMessage()
        assert "rollout_corr/kl" in msg
        assert "actor/pg_clipfrac" in msg
        assert "rollout_is=token" in msg
        assert "bypass_mode=true" in msg
        assert "docs/algo/rollout_corr.md" in msg

        # Subsequent steps must not repeat the warning.
        assert not detector.observe(4, {"rollout_corr/kl": 1.50, "actor/pg_clipfrac": 0.0}, cfg)
        assert len(caplog.records) == 1


def test_streak_resets_when_clip_acts_or_kl_drops(caplog):
    """Require consecutive violations rather than cumulative non-adjacent steps."""
    detector = IdleClipDetector()
    cfg = RolloutCorrectionConfig.disabled()

    with caplog.at_level(logging.WARNING):
        assert not detector.observe(1, {"rollout_corr/kl": 0.2, "actor/pg_clipfrac": 0.0}, cfg)
        assert not detector.observe(2, {"rollout_corr/kl": 0.2, "actor/pg_clipfrac": 0.02}, cfg)
        assert not detector.observe(3, {"rollout_corr/kl": 0.2, "actor/pg_clipfrac": 0.0}, cfg)
        assert not detector.observe(4, {"rollout_corr/kl": 0.01, "actor/pg_clipfrac": 0.0}, cfg)
        assert len(caplog.records) == 0

        for step in (5, 6):
            assert not detector.observe(step, {"rollout_corr/kl": 0.3, "actor/pg_clipfrac": 0.0}, cfg)
        assert detector.observe(7, {"rollout_corr/kl": 0.3, "actor/pg_clipfrac": 0.0}, cfg)
        assert len(caplog.records) == 1


@pytest.mark.parametrize(
    "cfg",
    [
        RolloutCorrectionConfig.decoupled_token_is(),
        RolloutCorrectionConfig.decoupled_seq_is(),
        RolloutCorrectionConfig.decoupled_k3_rs(),
        RolloutCorrectionConfig.bypass_ppo_clip(),
    ],
)
def test_skips_when_correction_or_bypass_enabled(cfg, caplog):
    """Runs that already configure IS, RS, or bypass mode must never trigger."""
    detector = IdleClipDetector()
    with caplog.at_level(logging.WARNING):
        for step in range(1, 6):
            assert not detector.observe(step, {"rollout_corr/kl": 2.0, "actor/pg_clipfrac": 0.0}, cfg)
        assert len(caplog.records) == 0


def test_on_policy_and_missing_metrics_do_not_trigger(caplog):
    """On-policy runs (low KL) and missing/non-finite steps stay quiet and reset streak."""
    detector = IdleClipDetector()
    cfg = RolloutCorrectionConfig.disabled()

    with caplog.at_level(logging.WARNING):
        for step in range(1, 6):
            assert not detector.observe(step, {"rollout_corr/kl": 0.002, "actor/pg_clipfrac": 0.0}, cfg)
            assert not detector.observe(step, {"actor/pg_clipfrac": 0.0}, cfg)
            assert not detector.observe(step, {"rollout_corr/kl": 0.5}, cfg)

        # Two qualifying steps interrupted by a missing/NaN metric must reset the streak.
        assert not detector.observe(10, {"rollout_corr/kl": 0.3, "actor/pg_clipfrac": 0.0}, cfg)
        assert not detector.observe(11, {"rollout_corr/kl": 0.3, "actor/pg_clipfrac": 0.0}, cfg)
        assert not detector.observe(12, {"rollout_corr/kl": float("nan"), "actor/pg_clipfrac": 0.0}, cfg)
        assert not detector.observe(13, {"rollout_corr/kl": 0.3, "actor/pg_clipfrac": 0.0}, cfg)
        assert not detector.observe(14, {"rollout_corr/kl": 0.3, "actor/pg_clipfrac": 0.0}, cfg)
        assert len(caplog.records) == 0

        assert detector.observe(15, {"rollout_corr/kl": 0.3, "actor/pg_clipfrac": 0.0}, cfg)
        assert len(caplog.records) == 1


def test_raise_and_ignore_actions(caplog):
    """Support raising RuntimeError for CI checks and silencing via ignore."""
    raise_cfg = RolloutCorrectionConfig(
        rollout_is=None,
        rollout_rs=None,
        bypass_mode=False,
        idle_clip_action="raise",
        idle_clip_consecutive_steps=2,
    )
    detector = IdleClipDetector()
    assert not detector.observe(1, {"rollout_corr/kl": 0.2, "actor/pg_clipfrac": 0.0}, raise_cfg)
    with pytest.raises(RuntimeError, match="rollout_corr/kl"):
        detector.observe(2, {"rollout_corr/kl": 0.3, "actor/pg_clipfrac": 0.0}, raise_cfg)

    ignore_cfg = RolloutCorrectionConfig(
        rollout_is=None,
        rollout_rs=None,
        bypass_mode=False,
        idle_clip_action="ignore",
        idle_clip_consecutive_steps=1,
    )
    quiet_detector = IdleClipDetector()
    with caplog.at_level(logging.WARNING):
        assert not quiet_detector.observe(1, {"rollout_corr/kl": 0.5, "actor/pg_clipfrac": 0.0}, ignore_cfg)
        assert len(caplog.records) == 0


@pytest.mark.parametrize("loss_mode", ["sapo", "triage"])
def test_skips_non_ppo_clip_policy_losses(loss_mode, caplog):
    """Loss modes where pg_clipfrac is not a PPO clip signal for sampler lag must never trigger."""
    detector = IdleClipDetector()
    cfg = RolloutCorrectionConfig.disabled()

    with caplog.at_level(logging.WARNING):
        for step in range(1, 6):
            assert not detector.observe(
                step,
                {"rollout_corr/kl": 2.0, "actor/pg_clipfrac": 0.0},
                cfg,
                policy_loss_mode=loss_mode,
            )
        assert len(caplog.records) == 0

    yaml_path = Path(__file__).resolve().parents[3] / "verl/trainer/config/algorithm/rollout_correction.yaml"
    doc_path = Path(__file__).resolve().parents[3] / "docs/algo/rollout_corr.md"
    assert "### Important Note on Common Implementation Mistakes" in doc_path.read_text(encoding="utf-8")
    rc_yaml = OmegaConf.load(yaml_path)

    trainer = PPOTrainerSync.__new__(PPOTrainerSync)
    trainer.config = OmegaConf.create(
        {
            "algorithm": {"rollout_correction": rc_yaml},
            "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": loss_mode}}},
        }
    )
    with caplog.at_level(logging.WARNING):
        for step in range(1, 5):
            trainer.global_steps = step
            assert not trainer._check_idle_ppo_clip({"rollout_corr/kl": 0.6, "actor/pg_clipfrac": 0.0})
        assert len(caplog.records) == 0

    # Verify switching back to vanilla still warns on consecutive lagging steps.
    vanilla_detector = IdleClipDetector()
    with caplog.at_level(logging.WARNING):
        for step in (1, 2):
            assert not vanilla_detector.observe(
                step,
                {"rollout_corr/kl": 0.6, "actor/pg_clipfrac": 0.0},
                cfg,
                policy_loss_mode="vanilla",
            )
        assert vanilla_detector.observe(
            3,
            {"rollout_corr/kl": 0.6, "actor/pg_clipfrac": 0.0},
            cfg,
            policy_loss_mode="vanilla",
        )
        assert len(caplog.records) == 1


def test_config_validation_and_default_yaml_integration(caplog):
    """Validate config bounds and verify shipped rollout_correction.yaml triggers PPOTrainer check."""
    with pytest.raises(ValueError, match="idle_clip_action"):
        RolloutCorrectionConfig(idle_clip_action="invalid")
    with pytest.raises(ValueError, match="idle_clip_kl_threshold"):
        RolloutCorrectionConfig(idle_clip_kl_threshold=0.0)
    with pytest.raises(ValueError, match="idle_clip_kl_threshold"):
        RolloutCorrectionConfig(idle_clip_kl_threshold=float("nan"))
    with pytest.raises(ValueError, match="idle_clip_kl_threshold"):
        RolloutCorrectionConfig(idle_clip_kl_threshold=float("inf"))
    with pytest.raises(ValueError, match="idle_clip_consecutive_steps"):
        RolloutCorrectionConfig(idle_clip_consecutive_steps=0)
    with pytest.raises(ValueError, match="idle_clip_consecutive_steps"):
        RolloutCorrectionConfig(idle_clip_consecutive_steps=1.5)  # type: ignore[arg-type]

    raw_detector = IdleClipDetector()
    with pytest.raises(ValueError, match="idle_clip_kl_threshold"):
        raw_detector.observe(1, {}, OmegaConf.create({"idle_clip_kl_threshold": -0.1}))
    with pytest.raises(ValueError, match="idle_clip_consecutive_steps"):
        raw_detector.observe(1, {}, OmegaConf.create({"idle_clip_consecutive_steps": 0}))

    yaml_path = Path(__file__).resolve().parents[3] / "verl/trainer/config/algorithm/rollout_correction.yaml"
    doc_path = Path(__file__).resolve().parents[3] / "docs/algo/rollout_corr.md"
    assert "### Important Note on Common Implementation Mistakes" in doc_path.read_text(encoding="utf-8")
    rc_yaml = OmegaConf.load(yaml_path)

    trainer = PPOTrainerSync.__new__(PPOTrainerSync)
    trainer.config = OmegaConf.create({"algorithm": {"rollout_correction": rc_yaml}})

    with caplog.at_level(logging.WARNING):
        for step in (1, 2):
            trainer.global_steps = step
            assert not trainer._check_idle_ppo_clip({"rollout_corr/kl": 0.4, "actor/pg_clipfrac": 0.0})
        trainer.global_steps = 3
        assert trainer._check_idle_ppo_clip({"rollout_corr/kl": 0.6, "actor/pg_clipfrac": 0.0})
        assert len(caplog.records) == 1
