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

"""CPU regressions for the opt-in M3 Geo3K reward and its configuration."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

from hydra import compose, initialize_config_dir

from verl.experimental.reward_loop.reward_score import geo3k as default_geo3k
from verl.trainer.ppo.reward import get_custom_reward_fn

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "examples/rewards/custome_reward_fn/m3_geo3k_reward.py"
spec = importlib.util.spec_from_file_location("geo3k_under_test", SOURCE)
geo3k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geo3k)


class GeometryFormatTest(unittest.TestCase):
    def test_formats(self):
        cases = [
            (r"<think>reason</think>\boxed{42}", 1),
            (r"<mm:think>reason</mm:think>\boxed{42}", 1),
            (" \n<mm:think>reason\n</mm:think>\\boxed{42}\n ", 1),
            (r"\boxed{42}", 1),
            (r"The answer is \boxed{42}.", 1),
            (r"</mm:think>\boxed{42}", 1),
            (r"<mm:think>reason</mm:think>\boxed{\frac{1}{2}}", 1),
            (r"<mm:think>reason</think>\boxed{42}", 0),
            (r"<think>reason</mm:think>\boxed{42}", 0),
            (r"<mm:think>reason \boxed{42}", 0),
            (r"<mm:think>\boxed{42}</mm:think>done", 0),
            (r"<mm:think><think>x</think></mm:think>\boxed{42}", 0),
            (r"<think>x</think><think>y</think>\boxed{42}", 0),
            (r"</think>\boxed{42}", 0),
            (r"</mm:think></mm:think>\boxed{42}", 0),
            (r"\boxed{42", 0),
            (r"\boxed{}", 0),
            ("", 0),
            ("42", 0),
        ]
        for response, expected in cases:
            with self.subTest(response=response):
                self.assertEqual(geo3k.format_reward(response), expected)

    def test_reward_weights_and_accuracy(self):
        for prefix in ("<think>reason</think>", "<mm:think>reason</mm:think>", ""):
            self.assertEqual(geo3k.compute_score("hiyouga/geometry3k", prefix + r"\boxed{42}", "42"), 1.0)
            self.assertEqual(geo3k.compute_score("hiyouga/geometry3k", prefix + r"\boxed{41}", "42"), 0.1)
        self.assertEqual(geo3k.compute_score("hiyouga/geometry3k", r"<mm:think>x</think>\boxed{42}", "42"), 0.9)
        self.assertEqual(geo3k.compute_score("hiyouga/geometry3k", r"<mm:think>x</think>\boxed{41}", "42"), 0.0)

    def test_builtin_reward_keeps_original_format(self):
        self.assertEqual(default_geo3k.compute_score(r"<think>x</think>\boxed{42}", "42"), 1.0)
        for response in (r"<mm:think>x</mm:think>\boxed{42}", r"\boxed{42}"):
            self.assertEqual(default_geo3k.format_reward(response), 0.0)
            self.assertEqual(default_geo3k.compute_score(response, "42"), 0.9)

    def test_cli_config_loads_reward_and_passes_weights(self):
        for weight in (0.0, 0.1, 0.25, 1.0):
            with self.subTest(format_score=weight):
                with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
                    config = compose(
                        config_name="ppo_trainer",
                        overrides=[
                            f"reward.custom_reward_function.path={SOURCE.as_posix()}",
                            "reward.custom_reward_function.name=compute_score",
                            f"+reward.custom_reward_function.reward_kwargs.format_score={weight}",
                        ],
                    )
                reward_fn = get_custom_reward_fn(config)
                self.assertIsNotNone(reward_fn)
                self.assertEqual(
                    reward_fn(data_source="hiyouga/geometry3k", solution_str=r"\boxed{41}", ground_truth="42"),
                    weight,
                )
                self.assertEqual(
                    reward_fn(
                        data_source="hiyouga/geometry3k",
                        solution_str=r"<mm:think>x</think>\boxed{42}",
                        ground_truth="42",
                    ),
                    1.0 - weight,
                )

    def test_other_datasets_keep_default_dispatch(self):
        extra_info = {"index": 3}
        expected = {"score": 0.75, "acc": 1.0}
        with patch.object(geo3k, "default_compute_score", return_value=expected) as default_score:
            self.assertIs(
                geo3k.compute_score(
                    "other_dataset", "response", "answer", extra_info=extra_info, format_score=0.25, custom_key="value"
                ),
                expected,
            )
            default_score.assert_called_once_with(
                data_source="other_dataset",
                solution_str="response",
                ground_truth="answer",
                extra_info=extra_info,
                custom_key="value",
            )

    def test_invalid_format_weight_fails(self):
        for weight in (-0.1, 1.1, float("nan")):
            with self.subTest(format_score=weight), self.assertRaisesRegex(ValueError, "format_score"):
                geo3k.compute_score("hiyouga/geometry3k", r"\boxed{42}", "42", format_score=weight)


if __name__ == "__main__":
    unittest.main()
