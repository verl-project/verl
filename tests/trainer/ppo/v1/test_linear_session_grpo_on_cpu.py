# Copyright 2026 Individual Contributor: LingYi-Liang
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
"""Exercise reward KL through the V1 trainer's queue read, estimator selection and writeback."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorStack, TensorDict

from verl.trainer.ppo import core_algos
from verl.trainer.ppo.v1 import trainer_base


class Batch:
    partition_id = "train"

    def __init__(self, keys):
        self.keys = keys

    def __len__(self):
        return len(self.keys)


def run_step(monkeypatch, rows, *, linear=None, use_kl=True, normalize=False, correction=None, estimator="grpo"):
    # Each row holds (queue key, sampled KL values, generated-token mask, copied outcome).
    batch = Batch([key for key, *_ in rows])
    masks = [torch.tensor(mask, dtype=torch.long) for _, _, mask, _ in rows]
    old = [torch.full((len(mask),), -1.0) for mask in masks]
    reference = [p - torch.tensor(deltas) for p, (_, deltas, _, _) in zip(old, rows, strict=True)]
    scores = [torch.zeros_like(p) for p in old]
    for reward, (_, _, _, value) in zip(scores, rows, strict=True):
        reward[-1] = value

    def nested(tensors):
        return torch.nested.as_nested_tensor(tensors, layout=torch.jagged)

    rollout = [p.clone() for p in old]
    if correction is not None:
        rollout[0][0] -= 2
    fields = TensorDict(
        {
            "uid": NonTensorStack(*(key.rsplit("_", 2)[0] for key in batch.keys)),
            "response_mask": nested(masks),
            "rm_scores": nested(scores),
            "old_log_probs": nested(old),
            "ref_log_prob": nested(reference),
            "rollout_log_probs": nested(rollout),
        },
        batch_size=len(rows),
    )
    monkeypatch.setattr(trainer_base.tq, "kv_batch_get", lambda **kw: fields.select(*kw["select_fields"]))
    monkeypatch.setattr(trainer_base.tq, "kv_batch_put", lambda **kw: kw["fields"])
    algo = dict(
        use_kl_in_reward=use_kl,
        adv_estimator=estimator,
        kl_penalty="kl",
        gamma=1.0,
        lam=1.0,
        norm_adv_by_std_in_grpo=normalize,
        rollout_correction=correction,
    )
    if linear is not None:
        algo["grpo_sum_segment_kl"] = linear
    config = OmegaConf.create({"algorithm": algo, "actor_rollout_ref": {"rollout": {"n": 2}}})
    ctrl = core_algos.AdaptiveKLController(init_kl_coef=0.1, target_kl=0.5, horizon=100)
    metrics = {}
    worker = SimpleNamespace(config=config, use_critic=False, kl_ctrl_in_reward=ctrl)
    output = trainer_base.PPOTrainer._compute_advantage(worker, batch, metrics)
    for lhs, rhs in zip(output["advantages"].unbind(), output["returns"].unbind(), strict=True):
        torch.testing.assert_close(lhs, rhs)
    return dict(zip(batch.keys, output["advantages"].unbind(), strict=True)), metrics, ctrl.value


@pytest.mark.parametrize("normalize", [False, True])
def test_disjoint_segments_match_joined_sessions(monkeypatch, normalize):
    # A has two generated tokens and total KL 2; B has three and total KL 1.
    joined = [
        ("same_prompt_0_0", [2.0, 67.0, 0.0], [1, 0, 1], 1.0),
        ("same_prompt_1_0", [0.0, 0.0, 1.0], [1, 1, 1], 1.0),
    ]
    split = [
        ("same_prompt_1_10", [0.0, 1.0], [1, 1], 1.0),
        ("same_prompt_0_2", [2.0, 67.0], [1, 0], 1.0),
        ("same_prompt_1_2", [0.0], [1], 1.0),
        ("same_prompt_0_10", [0.0], [1], 1.0),
    ]
    expected, expected_metrics, expected_coef = run_step(monkeypatch, joined, normalize=normalize)
    actual, metrics, coef = run_step(monkeypatch, split, linear=True, normalize=normalize)
    for key, _, mask, _ in split:
        joined_key = key.rsplit("_", 1)[0] + "_0"
        torch.testing.assert_close(actual[key], expected[joined_key][0] * torch.tensor(mask))
    assert metrics == pytest.approx(expected_metrics)
    assert metrics["actor/reward_kl_penalty"] == pytest.approx((1.0 + 1 / 3) / 2)
    assert coef == pytest.approx(expected_coef)
    assert expected["same_prompt_0_0"][0] < 0 < expected["same_prompt_1_0"][0]


def test_count_only_final_task_reward_and_keep_earlier_active_tokens(monkeypatch):
    rows = [
        ("p_a_0_1", [99.0], [0], 1.0),
        ("p_b_0_0", [0.0], [1], 3.0),
        ("p_a_1_0", [0.0], [1], 0.0),
        ("p_a_0_0", [2.0], [1], 1.0),
    ]
    adv, _, _ = run_step(monkeypatch, rows, linear=True)
    assert adv["p_a_0_0"].item() == pytest.approx(0.4)
    assert adv["p_a_0_1"].item() == 0.0
    assert adv["p_a_1_0"].item() == pytest.approx(-0.4)
    # The separate prompt's singleton follows upstream GRPO's existing scaling.
    assert adv["p_b_0_0"].item() == pytest.approx(3.0, abs=1e-5)


@pytest.mark.parametrize("linear,use_kl,expected", [(None, True, 0.05), (False, True, 0.05), (True, False, 0.0)])
def test_legacy_and_kl_off(monkeypatch, linear, use_kl, expected):
    rows = [
        (f"p_{s}_{i}", [d], [1], 1.0) for s, pair in enumerate(((2.0, 0.0), (0.0, 1.0))) for i, d in enumerate(pair)
    ]
    adv, _, _ = run_step(monkeypatch, rows, linear=linear, use_kl=use_kl)
    assert adv["p_0_0"].item() == pytest.approx(expected, abs=1e-6)


def test_broadcast_respects_rollout_rejection(monkeypatch):
    rows = [("p_0_0", [2.0, 0.0], [1, 1], 1.0), ("p_1_0", [0.0, 1.0], [1, 1], 1.0)]
    adv, _, _ = run_step(
        monkeypatch, rows, linear=True, correction={"rollout_rs": "token_k2", "rollout_rs_threshold": 0.5}
    )
    torch.testing.assert_close(adv["p_0_0"], torch.tensor([0.0, -0.05]))


def test_masked_nonfinite_observation_does_not_enter_session_kl(monkeypatch):
    rows = [("p_0_0", [2.0, float("nan")], [1, 0], 1.0), ("p_0_1", [0.0], [1], 1.0), ("p_1_0", [1.0], [1], 1.0)]
    adv, metrics, _ = run_step(monkeypatch, rows, linear=True)
    torch.testing.assert_close(adv["p_0_0"], torch.tensor([-0.05, 0.0]))
    assert metrics["actor/reward_kl_penalty"] == pytest.approx(1.0)


def test_other_estimator_keeps_its_reward_path(monkeypatch):
    rows = [("p_0_0", [2.0], [1], 1.0), ("p_0_1", [0.0], [1], 1.0), ("p_1_0", [1.0], [1], 0.0)]
    original, original_metrics, original_coef = run_step(monkeypatch, rows, estimator="rloo")
    actual, metrics, coef = run_step(monkeypatch, rows, linear=True, estimator="rloo")
    for key in original:
        torch.testing.assert_close(actual[key], original[key])
    assert metrics == original_metrics and coef == original_coef


def test_padding_sessions_do_not_update_the_kl_controller(monkeypatch):
    rows = [("p_0_0", [2.0], [1], 1.0), ("p_1_0", [0.0], [1], 1.0)]
    padding = [("pad_uid_0_0", [0.0], [0], 0.0), ("pad_uid_1_0", [0.0], [0], 0.0)]
    expected, expected_metrics, expected_coef = run_step(monkeypatch, rows, linear=True)
    actual, metrics, coef = run_step(monkeypatch, rows + padding, linear=True)
    assert metrics == expected_metrics and coef == expected_coef
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])
    empty, metrics, coef = run_step(monkeypatch, padding, linear=True)
    assert metrics["actor/reward_kl_penalty"] == 0 and coef == 0.1
    assert all(not row.any() for row in empty.values())
