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

import subprocess
import warnings
from pathlib import Path
from unittest.mock import patch

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf, open_dict

from verl.trainer import main_ppo


def _compose(*overrides):
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        return compose(
            config_name="ppo_trainer",
            return_hydra_config=True,
            overrides=[
                "algorithm.adv_estimator=grpo",
                "critic.enable=false",
                "actor_rollout_ref.actor.use_dynamic_bsz=true",
                "actor_rollout_ref.rollout.name=vllm",
                *overrides,
            ],
        )


def test_main_ppo_merges_legacy_options_without_losing_nested_defaults():
    config = _compose(
        "reward_model.reward_manager=dapo",
        "+reward_model.reward_kwargs.max_resp_len=2048",
        "+reward_model.reward_kwargs.overlong_buffer_cfg.enable=true",
        "+reward.reward_kwargs.overlong_buffer_cfg.len=1024",
        "custom_reward_function.path=/tmp/score.py",
        "sandbox_fusion.max_concurrent=0",
    )
    with patch.object(main_ppo, "run_ppo") as run, pytest.warns(FutureWarning, match="reward.reward_manager.name"):
        main_ppo.main(config)
    run.assert_called_once()
    reward = run.call_args.args[0].reward
    assert reward.reward_manager.name == "dapo"
    assert reward.reward_kwargs.max_resp_len == 2048
    assert reward.reward_kwargs.overlong_buffer_cfg == {"enable": True, "len": 1024}
    assert reward.custom_reward_function == {"path": "/tmp/score.py", "name": "compute_score"}
    assert reward.sandbox_fusion.max_concurrent == 0
    assert reward.sandbox_fusion.memory_limit_mb == 1024


@pytest.mark.parametrize(
    "old, new",
    [
        ("reward_model.reward_manager=dapo", "reward.reward_manager.name=naive"),
        ("reward_model.reward_manager=dapo", "reward.reward_manager={name:naive}"),
        ("reward_model.enable=true", "reward.reward_model.enable=false"),
        ("reward_model.num_workers=4", "reward.num_workers=8"),
        ("+reward_model.reward_kwargs.buffer.len=3", "+reward.reward_kwargs.buffer.len=4"),
        ("+reward_model.reward_kwargs.buffer.len=3", "+reward.reward_kwargs.buffer=false"),
        ("custom_reward_function.path=old.py", "reward.custom_reward_function.path=new.py"),
    ],
)
def test_conflicting_options_fail_before_training_and_leave_reward_intact(old, new):
    config = _compose("reward_model.nnodes=2", old, new)
    before = OmegaConf.to_container(config.reward, resolve=False)
    with (
        patch.object(main_ppo, "run_ppo") as run,
        pytest.raises(ValueError, match="Conflicting reward settings") as exc,
    ):
        main_ppo.main(config)
    run.assert_not_called()
    assert old.lstrip("+").split("=")[0] in str(exc.value)
    assert new.lstrip("+").split("=")[0] in str(exc.value)
    assert OmegaConf.to_container(config.reward, resolve=False) == before


def test_matching_values_and_partial_rollout_config():
    config = _compose(
        "reward.reward_manager.name=dapo",
        "reward_model.reward_manager=dapo",
        "reward_model.rollout.enforce_eager=false",
        "reward_model.rollout.cudagraph_capture_sizes=[2,4]",
        "reward.reward_model.rollout.max_model_len=4096",
    )
    with patch.object(main_ppo, "run_ppo") as run, pytest.warns(FutureWarning):
        main_ppo.main(config)
    rollout = run.call_args.args[0].reward.reward_model.rollout
    assert not rollout.enforce_eager
    assert rollout.cudagraph_capture_sizes == [2, 4]
    assert rollout.max_model_len == 4096


@pytest.mark.parametrize(
    "overrides", [[], ["reward.reward_manager.name=dapo", "+reward.reward_kwargs.max_resp_len=42"]]
)
def test_no_legacy_values_leave_reward_unchanged(overrides):
    config = _compose(*overrides)
    before = OmegaConf.to_container(config.reward, resolve=False)
    with patch.object(main_ppo, "run_ppo") as run, warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        main_ppo.main(config)
    run.assert_called_once()
    assert OmegaConf.to_container(run.call_args.args[0].reward, resolve=False) == before


def test_migration_helper_preserves_open_kwargs_and_removes_legacy_sections():
    from verl.experimental.reward_loop import migrate_legacy_reward_impl

    config = _compose("reward_model.model.path=reward_model_path", "reward_model.rollout.name=vllm")
    with open_dict(config.reward_model):
        config.reward_model.reward_kwargs = {"custom.key": None, "weights": [0, 1]}
    with pytest.warns(FutureWarning):
        assert migrate_legacy_reward_impl(config) is config
    assert config.reward.reward_model.model_path == "reward_model_path"
    assert config.reward.reward_model.rollout.name == "vllm"
    assert config.reward.reward_kwargs == {"custom.key": None, "weights": [0, 1]}
    assert all(name not in config for name in ("reward_model", "custom_reward_function", "sandbox_fusion"))


def test_importlib_uses_the_class_name_read_by_the_resolver(tmp_path):
    from verl.trainer.ppo.reward import resolve_reward_manager_cls

    module = tmp_path / "custom.py"
    module.write_text("class MyManager: pass\n")
    config = _compose(
        "reward_model.reward_loop_source=importlib",
        f"reward_model.reward_loop_module_path={module}",
        "reward_model.reward_loop_class_name=MyManager",
    )
    with patch.object(main_ppo, "run_ppo") as run, pytest.warns(FutureWarning):
        main_ppo.main(config)
    assert resolve_reward_manager_cls(run.call_args.args[0]).__name__ == "MyManager"


def test_obsolete_model_options_do_not_add_invalid_fields():
    config = _compose("reward_model.model.trust_remote_code=false")
    before = OmegaConf.to_container(config.reward, resolve=False)
    with patch.object(main_ppo, "run_ppo"), pytest.warns(UserWarning, match="reward_model.model.trust_remote_code"):
        main_ppo.main(config)
    assert OmegaConf.to_container(config.reward, resolve=False) == before


def test_standalone_mapping_does_not_treat_explicit_values_as_inherited_defaults():
    from verl.trainer.utils.reward_config import normalize_reward_config

    config = OmegaConf.create(
        {"reward_model": {"reward_manager": "dapo"}, "reward": {"reward_manager": {"name": "naive"}}}
    )
    with pytest.raises(ValueError, match="reward.reward_manager.name"):
        normalize_reward_config(config)
    assert config.reward.reward_manager.name == "naive"


@pytest.mark.parametrize("model", ["hy_v3", "qwen3_30b_a3b"])
@pytest.mark.parametrize("limit, expected", [(1, 1), (2048, 1024), (4095, 2047), (4096, 4096), (8192, 4096)])
def test_dapo_launcher_buffer_fits_response_limit(model, limit, expected):
    from verl.experimental.reward_loop.reward_manager.dapo import DAPORewardManager
    from verl.trainer.ppo.reward import load_reward_manager

    launcher = Path(__file__).resolve().parents[3] / "examples" / "grpo_trainer" / f"run_{model}_megatron.sh"
    # Capture the actual launcher arguments without starting training.
    result = subprocess.run(
        [
            "bash",
            "-c",
            r"""python3() { printf '%s\0' "$@"; }; launcher=$1; shift; source "$launcher" """,
            "_",
            str(launcher),
        ],
        env={"MAX_RESPONSE_LENGTH": str(limit), "VERL_USE_UV": "0"},
        check=True,
        capture_output=True,
        text=True,
    )
    args = result.stdout.rstrip("\0").split("\0")
    assert args[:2] == ["-m", "verl.trainer.main_ppo"]
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        config = compose(config_name="ppo_trainer", overrides=args[2:])
    manager = load_reward_manager(config, tokenizer=None)
    assert isinstance(manager, DAPORewardManager)
    assert manager.max_resp_len == config.data.max_response_length == limit
    assert manager.overlong_buffer_cfg.enable
    assert manager.overlong_buffer_cfg.len == expected


def test_migration_materializes_aliases_before_removing_legacy_sections():
    from verl.experimental.reward_loop import migrate_legacy_reward_impl

    config = _compose(
        "reward_model.reward_manager=dapo",
        "reward.reward_manager.name=${reward_model.reward_manager}",
        "custom_reward_function.path=score.py",
        "sandbox_fusion.max_concurrent=3",
        "reward.sandbox_fusion.max_concurrent=${sandbox_fusion.max_concurrent}",
    )
    with open_dict(config.reward):
        config.reward.reward_kwargs = {
            "files": ["prefix/${custom_reward_function.path}", "${reward_model.reward_manager}"],
            "limit": "${data.max_response_length}",
            "fallback": "${oc.select: reward_model.reward_manager,naive}",
        }
    with pytest.warns(FutureWarning):
        migrate_legacy_reward_impl(config)
    assert config.reward.reward_manager.name == "dapo"
    assert config.reward.sandbox_fusion.max_concurrent == 3
    assert list(config.reward.reward_kwargs.files) == ["prefix/score.py", "dapo"]
    assert config.reward.reward_kwargs.fallback == "dapo"
    config.data.max_response_length = 42
    assert config.reward.reward_kwargs.limit == 42


def test_migration_preserves_references_to_legacy_containers():
    from verl.experimental.reward_loop import migrate_legacy_reward_impl

    config = OmegaConf.create(
        {
            "reward_model": {"reward_kwargs": {"lengths": [4, 8], "enabled": False}},
            "reward": {"reward_kwargs": "${reward_model.reward_kwargs}"},
        }
    )
    with pytest.warns(FutureWarning):
        migrate_legacy_reward_impl(config)
    assert config.reward.reward_kwargs == {"lengths": [4, 8], "enabled": False}


def test_migration_resolves_indirect_references_without_freezing_similarly_named_options():
    from verl.experimental.reward_loop import migrate_legacy_reward_impl

    config = OmegaConf.create(
        {
            "reward_model": {"reward_manager": "dapo"},
            "reward_model_dir": "old",
            "selected": "${reward_model[reward_manager]}",
            "reward": {"reward_manager": {"name": "${selected}"}, "reward_kwargs": {"path": "${reward_model_dir}"}},
        }
    )
    with pytest.warns(FutureWarning):
        migrate_legacy_reward_impl(config)
    config.reward_model_dir = "new"
    assert config.reward.reward_manager.name == "dapo"
    assert config.reward.reward_kwargs.path == "new"


@pytest.mark.parametrize(
    "reference",
    [
        '${oc.select:"reward_model.reward_manager",naive}',
        "${oc.select:${section}.reward_manager,naive}",
        "${${section}.reward_manager}",
    ],
)
def test_migration_keeps_the_selected_manager_instead_of_falling_back(reference):
    from verl.experimental.reward_loop import migrate_legacy_reward_impl

    config = OmegaConf.create(
        {
            "section": "reward_model",
            "reward_model": {"reward_manager": "dapo"},
            "reward": {"reward_manager": {"name": reference}},
        }
    )
    assert config.reward.reward_manager.name == "dapo"
    with pytest.warns(FutureWarning):
        migrate_legacy_reward_impl(config)
    assert config.reward.reward_manager.name == "dapo"
