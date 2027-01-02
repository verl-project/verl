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

"""CPU regression tests for rejecting legacy top-level reward overrides in V1 PPO."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from verl.experimental.reward_loop.reward_manager.dapo import DAPORewardManager
from verl.trainer import main_ppo
from verl.trainer.ppo.reward import resolve_reward_manager_cls
from verl.trainer.utils.config import _validate_no_legacy_reward_config, validate_config

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "verl" / "trainer" / "config"

MIGRATED_DAPO_LAUNCHERS = [
    REPO_ROOT / "examples" / "grpo_trainer" / "run_hy_v3_megatron.sh",
    REPO_ROOT / "examples" / "grpo_trainer" / "run_nemotron_nano_v3_30b_a3b_megatron.sh",
    REPO_ROOT / "examples" / "grpo_trainer" / "run_qwen3_30b_a3b_megatron.sh",
    REPO_ROOT / "tests" / "special_npu" / "nightly_ci_ascend" / "run_dapo_moonlight-16b_megatron_npu.sh",
]


def _compose_ppo_config(overrides: list[str] | None = None):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="ppo_trainer", overrides=overrides or [])


def test_default_ppo_config_passes_legacy_reward_check():
    """Default ppo_trainer config keeps all legacy reward fields null and passes."""
    config = _compose_ppo_config()
    _validate_no_legacy_reward_config(config)


def test_minimal_config_without_legacy_sections_passes():
    """Configs that omit top-level legacy reward keys pass cleanly."""
    config = OmegaConf.create({"reward": {"reward_manager": {"name": "naive"}}})
    _validate_no_legacy_reward_config(config)


@pytest.mark.parametrize(
    ("overrides", "expected_legacy_key", "expected_replacement"),
    [
        (
            ["reward_model.reward_manager=dapo"],
            "reward_model.reward_manager",
            "reward.reward_manager.name",
        ),
        (
            ["+reward_model.reward_kwargs.overlong_buffer_cfg.enable=True"],
            "reward_model.reward_kwargs.overlong_buffer_cfg.enable",
            "reward.reward_kwargs.overlong_buffer_cfg.enable",
        ),
        (
            ["+reward_model.reward_kwargs.max_resp_len=8192"],
            "reward_model.reward_kwargs.max_resp_len",
            "reward.reward_kwargs.max_resp_len",
        ),
        (
            ["custom_reward_function.path=/tmp/my_reward.py"],
            "custom_reward_function.path",
            "reward.custom_reward_function.path",
        ),
        (
            ["sandbox_fusion.url=http://localhost:8080/run_code"],
            "sandbox_fusion.url",
            "reward.sandbox_fusion.url",
        ),
        (
            ["reward_model.num_workers=4"],
            "reward_model.num_workers",
            "reward.num_workers",
        ),
        (
            ["reward_model.model.path=/tmp/rm"],
            "reward_model.model.path",
            "reward.reward_model.model_path",
        ),
        (
            ["reward_model.enable=True"],
            "reward_model.enable",
            "reward.reward_model.enable",
        ),
        (
            ["reward_model.rollout.name=vllm"],
            "reward_model.rollout.name",
            "reward.reward_model.rollout.name",
        ),
        (
            [
                "reward_model.reward_loop_source=importlib",
                "reward_model.reward_loop_module_path=/tmp/custom_rm.py",
                "reward_model.reward_loop_class_name=CustomRM",
            ],
            "reward_model.reward_loop_module_path",
            "reward.reward_manager.module.path",
        ),
        (
            ["reward_model.reward_loop_class_name=CustomRM"],
            "reward_model.reward_loop_class_name",
            "reward.reward_manager.name",
        ),
        (
            ["+reward_model.sandbox_fusion.url=http://localhost:8080/run_code"],
            "reward_model.sandbox_fusion.url",
            "reward.sandbox_fusion.url",
        ),
        (
            ["+reward_model.overlong_buffer.enable=True"],
            "reward_model.overlong_buffer.enable",
            "reward.reward_kwargs.overlong_buffer_cfg.enable",
        ),
    ],
)
def test_legacy_reward_overrides_fail_fast_with_replacement(
    overrides: list[str],
    expected_legacy_key: str,
    expected_replacement: str,
):
    """Legacy top-level reward overrides fail fast via validate_config naming the V1 key."""
    config = _compose_ppo_config(overrides)
    with pytest.raises(ValueError) as exc_info:
        validate_config(config, use_reference_policy=False, use_critic=False)

    message = str(exc_info.value)
    assert expected_legacy_key in message
    assert expected_replacement in message


@pytest.mark.parametrize(
    ("override", "expected_phrase"),
    [
        ("reward_model.model.external_lib=my_custom_pkg", "no V1 equivalent"),
        ("reward_model.model.trust_remote_code=True", "no V1 equivalent"),
        ("+reward_model.micro_batch_size_per_gpu=4", "no known V1 equivalent"),
        ("+reward_model.profiler.enable=True", "no known V1 equivalent"),
    ],
)
def test_unsupported_legacy_reward_model_fields_do_not_suggest_nonexistent_v1_keys(override: str, expected_phrase: str):
    """Unsupported legacy reward_model fields fail fast without suggesting nonexistent V1 paths."""
    config = _compose_ppo_config([override])
    with pytest.raises(ValueError) as exc_info:
        validate_config(config, use_reference_policy=False, use_critic=False)

    message = str(exc_info.value)
    key_path = override.lstrip("+").split("=", 1)[0]
    assert key_path in message
    assert expected_phrase in message
    assert f"reward.{key_path}" not in message


def test_main_ppo_entrypoint_rejects_legacy_reward_overrides():
    """The main_ppo.main entrypoint fails before launching Ray on legacy reward overrides."""
    config = _compose_ppo_config(
        [
            "reward_model.reward_manager=dapo",
            "+reward_model.reward_kwargs.overlong_buffer_cfg.enable=True",
        ]
    )
    with patch.object(main_ppo, "run_ppo") as mock_run_ppo:
        with pytest.raises(ValueError, match=r"reward\.reward_manager\.name"):
            main_ppo.main.__wrapped__(config)
        mock_run_ppo.assert_not_called()


def test_v1_dapo_reward_overrides_configure_dapo_manager():
    """V1 reward.* overrides pass validation and configure DAPORewardManager with overlong penalty."""
    config = _compose_ppo_config(
        [
            "reward.reward_manager.name=dapo",
            "+reward.reward_kwargs.overlong_buffer_cfg.enable=True",
            "+reward.reward_kwargs.overlong_buffer_cfg.len=4096",
            "+reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0",
            "+reward.reward_kwargs.overlong_buffer_cfg.log=False",
            "+reward.reward_kwargs.max_resp_len=8192",
        ]
    )
    _validate_no_legacy_reward_config(config)

    reward_manager_cls = resolve_reward_manager_cls(config)
    assert reward_manager_cls is DAPORewardManager

    manager = reward_manager_cls(config=config, tokenizer=MagicMock(), compute_score=lambda **_: 1.0)
    assert manager.overlong_buffer_cfg is not None
    assert manager.overlong_buffer_cfg.enable is True
    assert manager.overlong_buffer_cfg.len == 4096
    assert manager.overlong_buffer_cfg.penalty_factor == 1.0
    assert manager.max_resp_len == 8192


@pytest.mark.parametrize("launcher_path", MIGRATED_DAPO_LAUNCHERS, ids=lambda p: p.name)
def test_shipped_dapo_launchers_use_v1_reward_keys(launcher_path: Path):
    """Shipped DAPO launchers set reward.reward_manager.name and reward.reward_kwargs instead of reward_model.*."""
    text = launcher_path.read_text(encoding="utf-8")
    assert "reward_model.reward_manager" not in text
    assert "reward_model.reward_kwargs" not in text
    assert "reward.reward_manager.name=dapo" in text
    assert "+reward.reward_kwargs.overlong_buffer_cfg.enable=" in text
    assert "+reward.reward_kwargs.max_resp_len=" in text
