# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
from omegaconf import OmegaConf

from verl.utils.misc.import_utils import load_extern_object


def test_gdpo_example_loads_both_reward_components(monkeypatch):
    """Resolve the launcher's scorer using the native loader without starting Ray or training."""
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    result = subprocess.run(
        [
            "bash",
            "-c",
            r'python3() { printf "%s\n" "${@//"$REPO_ROOT"/.}"; }; source "$0"',
            "examples/gdpo_trainer/run_qwen3_8b_fsdp.sh",
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "VERL_USE_UV": "0"},
    )
    config = OmegaConf.from_dotlist(
        [
            line.lstrip("+")
            for line in result.stdout.splitlines()
            if line.startswith(("reward.", "+algorithm.gdpo_reward_keys", "trainer.experiment_name="))
        ]
    )
    custom = config.reward.custom_reward_function
    scorer = load_extern_object(custom.path, custom.name)
    answer = '<tool_call>\n{"name": "weather", "parameters": {"city": "Paris"}}\n</tool_call>'
    kwargs = {
        "data_source": "rlla_4k",
        "ground_truth": answer,
        "extra_info": {"experiment_name": config.trainer.experiment_name},
    }
    valid = scorer(solution_str="<think>look up</think>\n" + answer, **kwargs)
    assert valid == {"score": 4.0, "accuracy_reward": 3.0, "format_reward": 1.0}
    assert set(config.algorithm.gdpo_reward_keys) == valid.keys() - {"score"}
    invalid = scorer(solution_str="<think>look up</think>\n<tool_call>\ninvalid\n</tool_call>", **kwargs)
    assert invalid == {"score": -2.0, "accuracy_reward": -3.0, "format_reward": 1.0}


@pytest.mark.parametrize(
    ("body", "accuracy", "format_reward"),
    [
        pytest.param('{"name":"weather","parameters":{"city":"Paris"}}\n<tool_call>', 3.0, 0.0, id="repeated-tag"),
        pytest.param('{"name":"weather","parameters":{"city":"<tool_call>"}}', -3.0, 0.0, id="tag-in-value"),
        pytest.param("[" * 4096 + "0" + "]" * 4096, -3.0, 1.0, id="deep-json"),
    ],
)
def test_gdpo_malformed_predictions_match_rlla(body, accuracy, format_reward):
    path = Path(__file__).resolve().parents[3] / "examples/gdpo_trainer/reward_fn.py"
    scorer = load_extern_object(str(path), "compute_score")
    result = scorer(
        data_source="rlla_4k",
        solution_str=f"<think>look up</think>\n<tool_call>\n{body}\n</tool_call>",
        ground_truth='<tool_call>\n{"name":"weather","parameters":{"city":"Paris"}}\n</tool_call>',
        extra_info={"experiment_name": "qwen"},
    )
    assert result == {"score": accuracy + format_reward, "accuracy_reward": accuracy, "format_reward": format_reward}
