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

from itertools import product

import numpy as np
import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.trainer_utils import compute_advantage
from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories


def _data(uids, mask, scores, turns):
    scores = torch.tensor(scores, dtype=torch.float64)
    return DataProto.from_dict(
        tensors={
            "token_level_scores": scores,
            "token_level_rewards": scores.clone(),
            "response_mask": torch.tensor(mask),
        },
        non_tensors={"uid": np.array(uids), "extra_fields": np.array([{"turn_scores": t} for t in turns])},
    )


def test_stopping_policy_gradient_is_exact():
    """At logit zero, continuing earns +1 now and -0.5 next turn. Stopping earns zero."""
    gradients = []
    for actions in product((0, 1), repeat=4):
        data = _data(
            ["901"] * 4,
            [[1, 0, a] for a in actions],
            [[0, 0, -0.5 * a] for a in actions],
            [[1, 0] if a else [0] for a in actions],
        )
        result = compute_advantage(data, adv_estimator="turn_rloo")
        advantage = result.batch["advantages"]
        gradients.append(((torch.tensor(actions) - 0.5) * advantage[:, 0]).mean())
        assert not advantage[:, 1].any()
    # d/dx [sigmoid(x) * (1 - 0.5)] at x=0. A baseline summed to the
    # sampled stopping time instead gives a negative gradient.
    assert torch.stack(gradients).mean().item() == pytest.approx(0.125)


def test_reordered_rows_do_not_become_peers_or_repeat_the_outcome():
    # A session split into two outputs, a shorter peer and an unrelated prompt.
    data = _data(
        ["a", "b", "a", "a"],
        [[1, 1, 0], [1, 0, 0], [1, 0, 0], [1, 1, 0]],
        [[0, 0, 3], [7, 0, 0], [2, 0, 0], [0, 0, 3]],
        [[-1], [], [0], [4]],
    )
    data.batch["token_level_rewards"][3, 0] -= 0.5  # KL on the first output
    result = compute_advantage_for_multi_trajectories(
        data, ["a_0_1", "b_0_0", "a_1_0", "a_0_0"], adv_estimator="turn_rloo"
    )
    assert result.batch["returns"].tolist() == [[2, 2, 0], [7, 0, 0], [2, 0, 0], [5.5, 5.5, 0]]
    assert result.batch["advantages"].tolist() == [[2, 2, 0], [7, 0, 0], [-3.5, 0, 0], [3.5, 3.5, 0]]


def test_only_peers_reaching_the_same_turn_contribute():
    data = _data(
        ["x"] * 3,
        [[1, 0, 1], [1, 0, 1], [1, 0, 0]],
        [[0, 0, 1], [0, 0, 3], [4, 0, 0]],
        [[1, 0], [-1, 0], [0]],
    )
    result = compute_advantage(data, adv_estimator="turn_rloo")
    assert result.batch["advantages"].tolist() == [[-1, 0, -2], [-1, 0, 2], [2, 0, 0]]


def test_rejection_mask_does_not_split_a_turn():
    data = _data(["x"], [[1, 0, 1, 0, 1]], [[0, 0, 0, 0, 2]], [[1, 0]])
    data.batch["turn_mask"] = torch.tensor([[1, 1, 1, 0, 1]])
    result = compute_advantage(data, adv_estimator="turn_rloo")
    assert result.batch["advantages"].tolist() == [[3, 0, 3, 0, 2]]


@pytest.mark.parametrize("bad", [[1, 2], [float("nan")]])
def test_invalid_turn_scores_fail_closed(bad):
    data = _data(["x"], [[1]], [[0]], [bad])
    with pytest.raises(ValueError, match="turn_scores"):
        compute_advantage(data, adv_estimator="turn_rloo")


@pytest.mark.parametrize(
    "field, token, value", [("token_level_scores", 1, float("nan")), ("token_level_rewards", 0, float("inf"))]
)
def test_nonfinite_outcome_or_penalty_cannot_contaminate_peers(field, token, value):
    data = _data(["a", "a"], [[1, 0], [1, 0]], [[0, 1], [0, 2]], [[], []])
    data.batch[field][0, token] = value
    with pytest.raises(ValueError, match="finite"):
        compute_advantage(data, adv_estimator="turn_rloo")


def test_unused_padding_penalty_does_not_invalidate_a_session():
    data = _data(["a", "a"], [[1, 0], [1, 0]], [[0, 1], [0, 2]], [[], []])
    data.batch["token_level_rewards"][0, 1] = float("nan")
    result = compute_advantage(data, adv_estimator="turn_rloo")
    assert result.batch["advantages"].tolist() == [[-1, 0], [1, 0]]


@pytest.mark.parametrize("last_output", [0, 2])
def test_missing_or_duplicate_session_output_is_rejected(last_output):
    data = _data(["x", "x"], [[1], [1]], [[1], [1]], [[], []])
    with pytest.raises(ValueError, match="output indices"):
        compute_advantage_for_multi_trajectories(data, ["x_0_0", f"x_0_{last_output}"], adv_estimator="turn_rloo")


def test_empty_session_does_not_change_the_baseline():
    data = _data(["u", "u"], [[0, 0], [1, 0]], [[0, 20], [0, 3]], [[], []])
    result = compute_advantage(data, adv_estimator="turn_rloo")
    assert result.batch["advantages"].tolist() == [[0, 0], [3, 0]]
