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

import os
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from verl.experimental.reward_loop.reward_manager import NaiveRewardManager
from verl.trainer.ppo.reward import load_reward_manager


@pytest.mark.parametrize("dataset", ["openr1", "video"])
def test_multimodal_grpo_custom_reward(dataset, tmp_path):
    """Check that each launcher requires a scorer and forwards the user's Hydra override."""
    root = Path(__file__).resolve().parents[3]
    script = root / "examples/grpo_trainer" / f"run_qwen3_5_2b_{dataset}_fsdp.sh"

    # Capture the arguments to main_ppo without starting Ray.
    python = tmp_path / "python3"
    python.write_text("#!/bin/sh\nprintf '%s\\0' \"$@\"\n")
    python.chmod(0o755)

    def launch(*overrides, **env):
        return subprocess.run(
            ["bash", script, *overrides],
            cwd=tmp_path,
            env={
                "PATH": f"{tmp_path}{os.pathsep}{os.defpath}",
                "DEVICE": "gpu",
                "VERL_USE_UV": "0",
                "HOME": str(tmp_path),
                "RAY_DATA_HOME": str(tmp_path),
                "RAY_TMPDIR": str(tmp_path / "ray"),
                **env,
            },
            capture_output=True,
            text=True,
            timeout=10,
        )

    missing = launch()
    assert missing.returncode != 0
    assert "reward.custom_reward_function.path=" in missing.stderr
    assert not missing.stdout
    assert not (tmp_path / "ray").exists()

    scorer = tmp_path / "my_reward.py"
    scorer.write_text(
        "def compute_score(data_source, solution_str, ground_truth, extra_info=None):\n"
        "    return float(solution_str == ground_truth)\n"
    )

    for result in (
        launch(REWARD_FUNCTION_PATH=str(scorer)),
        launch(f"reward.custom_reward_function.path={scorer}", REWARD_FUNCTION_PATH="unused.py"),
    ):
        assert result.returncode == 0, result.stderr
        args = result.stdout.rstrip("\0").split("\0")
        assert args[:2] == ["-m", "verl.trainer.main_ppo"]
        with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
            config = compose(config_name="ppo_trainer", overrides=args[2:])
        manager = load_reward_manager(config, tokenizer=None)
        assert isinstance(manager, NaiveRewardManager)
        assert manager.compute_score(dataset, "<answer>A</answer>", "<answer>A</answer>") == 1.0
        assert manager.compute_score(dataset, "<answer>B</answer>", "<answer>A</answer>") == 0.0

    # Existing private files at the previous default location keep working.
    legacy_name = "openr1mm.py" if dataset == "openr1" else "tinyllava_video_r1.py"
    legacy = tmp_path / "verl/experimental/reward_loop/reward_score" / legacy_name
    legacy.parent.mkdir(parents=True)
    legacy.write_text(scorer.read_text())
    legacy_result = launch()
    assert legacy_result.returncode == 0, legacy_result.stderr
    legacy_args = legacy_result.stdout.rstrip("\0").split("\0")
    assert f"reward.custom_reward_function.path={legacy.relative_to(tmp_path)}" in legacy_args

    assert launch("--cfg", "job").returncode == 0
