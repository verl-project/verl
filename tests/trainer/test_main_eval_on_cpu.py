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

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from verl.trainer.main_eval import score_responses


def evaluation_config(*overrides):
    config_dir = Path(__file__).resolve().parents[2] / "verl/trainer/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return compose(config_name="evaluation", overrides=list(overrides))


def test_evaluation_yaml_loads_default_function_name(tmp_path):
    scorer = tmp_path / "scorer.py"
    scorer.write_text("def compute_score(source, response, truth):\n    return int(response == truth)\n")
    cfg = evaluation_config(f"custom_reward_function.path={scorer}")
    assert score_responses(cfg, "custom", ["42"], {"ground_truth": "42"}) == ("custom", 1.0)


def test_offline_eval_loads_custom_scorer(tmp_path):
    scorer = tmp_path / "reward.py"
    scorer.write_text(
        "def grade(data_source, solution_str, ground_truth, *, points):\n"
        "    assert data_source == 'custom'\n"
        "    return points if solution_str == ground_truth else 0\n"
    )
    cfg = evaluation_config(
        f"custom_reward_function.path={scorer}",
        "custom_reward_function.name=grade",
        "+custom_reward_function.reward_kwargs.points=6",
    )
    assert score_responses(cfg, "custom", ["correct", "wrong"], {"ground_truth": "correct"}) == ("custom", 3.0)


@pytest.mark.parametrize("as_dict", [False, True])
def test_offline_eval_awaits_async_scorer_on_one_loop_per_row(tmp_path, as_dict):
    scorer = tmp_path / "async_reward.py"
    scorer.write_text(
        "import asyncio\n"
        "loops = []\n"
        "async def grade(source, response, truth, *, points):\n"
        "    loops.append(asyncio.get_running_loop())\n"
        "    await asyncio.sleep(0)\n"
        "    assert loops[-1] is loops[0]\n"
        "    score = points if response == truth else 0\n"
        f"    return {{'score': score}} if {as_dict} else score\n"
    )
    cfg = evaluation_config(
        f"custom_reward_function.path={scorer}",
        "custom_reward_function.name=grade",
        "+custom_reward_function.reward_kwargs.points=6",
    )
    assert score_responses(cfg, "custom", ["correct", "wrong"], {"ground_truth": "correct"}) == ("custom", 3.0)


@pytest.mark.parametrize("name", ["wrapped", "instance", "mixed"])
def test_offline_eval_accepts_awaitable_results(tmp_path, name):
    scorer = tmp_path / "awaitable_reward.py"
    scorer.write_text(
        "import asyncio\n"
        "seen = []\n"
        "async def grade(response):\n"
        "    await asyncio.sleep(0)\n"
        "    return {'score': int(response)}\n"
        "class Scorer:\n"
        "    async def __call__(self, source, response, truth):\n"
        "        return await grade(response)\n"
        "instance = Scorer()\n"
        "def wrapped(source, response, truth):\n"
        "    return grade(response)\n"
        "def mixed(source, response, truth):\n"
        "    assert int(response) == len(seen)\n"
        "    seen.append(response)\n"
        "    return grade(response) if response == '1' else int(response)\n"
    )
    cfg = evaluation_config(f"custom_reward_function.path={scorer}", f"custom_reward_function.name={name}")
    assert score_responses(cfg, "custom", ["0", "1", "2"], {"ground_truth": "1"}) == ("custom", 1.0)


def test_offline_eval_propagates_async_scorer_error(tmp_path):
    scorer = tmp_path / "failing_reward.py"
    scorer.write_text("async def compute_score(source, response, truth):\n    raise ValueError('scorer failed')\n")
    cfg = evaluation_config(f"custom_reward_function.path={scorer}")
    with pytest.raises(ValueError, match="scorer failed"):
        score_responses(cfg, "custom", ["response"], {"ground_truth": "truth"})


@pytest.mark.parametrize(
    "source,responses,expected",
    [("openai/gsm8k", ["#### 42", "#### 0"], 0.5), ("math_dapo", [r"\boxed{42}"], 1.0)],
)
def test_offline_eval_uses_builtin_scorer_when_path_is_unset(source, responses, expected):
    assert score_responses(evaluation_config(), source, responses, {"ground_truth": "42"}) == (source, expected)


def test_invalid_custom_path_does_not_fall_back_to_builtin(tmp_path):
    cfg = evaluation_config(f"custom_reward_function.path={tmp_path}/missing.py")
    with pytest.raises(FileNotFoundError):
        score_responses(cfg, "openai/gsm8k", ["#### 42"], {"ground_truth": "42"})


def test_ppo_reward_section_takes_precedence():
    cfg = OmegaConf.create(
        {"reward": {"custom_reward_function": {"path": None}}, "custom_reward_function": {"path": "ignored.py"}}
    )
    assert score_responses(cfg, "openai/gsm8k", ["#### 42"], {"ground_truth": "42"}) == ("openai/gsm8k", 1.0)
