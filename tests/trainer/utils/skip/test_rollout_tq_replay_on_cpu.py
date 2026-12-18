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

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorStack

from verl.protocol import DataProto
from verl.trainer.ppo.core_algos import AdvantageEstimator
from verl.trainer.ppo.v1 import tq_schema
from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories
from verl.trainer.utils.skip.config import RolloutTqSkipConfig
from verl.trainer.utils.skip.rollout_skip import RolloutTqSkip
from verl.trainer.utils.skip.skip_manager import SkipManager


class _FakeTQ:
    """In-memory TransferQueue stub recording ``kv_batch_put`` calls."""

    def __init__(self):
        self.puts: list[dict] = []

    def kv_batch_put(self, keys, partition_id="train", fields=None, tags=None):
        self.puts.append(
            {
                "keys": list(keys),
                "partition_id": partition_id,
                "fields": fields,
                "tags": tags,
            }
        )


def _make_skip(
    dump_dir: Path,
    *,
    n: int = 2,
    steps: list[int] | None = None,
    action: str = "cache",
    trainer_mode: str = "sync",
    parameter_sync_step: int = 1,
) -> RolloutTqSkip:
    local_cfg = RolloutTqSkipConfig(
        enable=True,
        dump_dir=str(dump_dir),
        steps=[1] if steps is None else steps,
        action=action,
    )
    global_cfg = OmegaConf.create(
        {
            "trainer": {
                "experiment_name": "test_exp",
                "project_name": "test_proj",
                "v1": {
                    "trainer_mode": trainer_mode,
                    trainer_mode: {"parameter_sync_step": parameter_sync_step},
                },
            },
            "actor_rollout_ref": {"rollout": {"n": n}},
            "data": {"train_batch_size": 2, "max_prompt_length": 4, "max_response_length": 4},
        }
    )
    return RolloutTqSkip(local_cfg, global_cfg)


def _write_cache(
    skip: RolloutTqSkip,
    step: int,
    keys: list[str],
    td: TensorDict,
    tags: list[dict],
    *,
    inner_idx: int = 0,
) -> None:
    inner_dir = skip._get_v1_inner_dir(step, inner_idx)
    inner_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "tensordict": td,
            "tags": tags,
            "keys": keys,
            "global_steps": step,
        },
        inner_dir / skip.tq_batch_name,
    )
    (inner_dir / skip.meta_name).write_text(json.dumps({"global_steps": step, "num_trajectories": len(keys)}))


def test_replay_preserves_multi_trajectory_keys_uids_and_grpo_advantage(tmp_path: Path, monkeypatch):
    fake_tq = _FakeTQ()
    monkeypatch.setattr(tq, "kv_batch_put", fake_tq.kv_batch_put)

    skip = _make_skip(tmp_path, n=2)
    # Deliberately unsorted order across sessions/indices with jagged nested responses.
    cached_keys = ["old_1_0", "old_0_0", "old_0_2", "old_0_1"]
    jagged_responses = torch.nested.as_nested_tensor(
        [
            torch.tensor([10]),
            torch.tensor([1, 2]),
            torch.tensor([3, 4, 5]),
            torch.tensor([6, 7]),
        ],
        layout=torch.jagged,
    )
    cached_td = TensorDict(
        {
            "responses": jagged_responses,
            "token_level_rewards": torch.tensor(
                [
                    [0.0, 0.0],  # old_1_0: session 1 final reward = 0.0
                    [1.0, 0.0],  # old_0_0: session 0 intermediate
                    [10.0, 0.0],  # old_0_2: session 0 final reward = 10.0
                    [2.0, 0.0],  # old_0_1: session 0 intermediate
                ]
            ),
            "response_mask": torch.ones(4, 2, dtype=torch.long),
            "session_id": torch.tensor([1, 0, 0, 0]),
            "uid": NonTensorStack("old", "old", "old", "old"),
        },
        batch_size=[4],
    )
    cached_tags = [
        {"status": "success", "global_steps": 1, "min_global_steps": 1, "max_global_steps": 1} for _ in cached_keys
    ]
    _write_cache(skip, 1, cached_keys, cached_td, cached_tags)

    meta = skip.load_dump_data(step=1, new_prompt_uids=["new"], n=2, global_steps=1)

    assert meta.keys == ["new_1_0", "new_0_0", "new_0_2", "new_0_1"]
    assert len(fake_tq.puts) == 2

    traj_put, prompt_put = fake_tq.puts
    replayed_fields = traj_put["fields"]
    assert traj_put["keys"] == ["new_1_0", "new_0_0", "new_0_2", "new_0_1"]
    assert replayed_fields["session_id"].tolist() == [1, 0, 0, 0]
    assert list(replayed_fields["uid"]) == ["new", "new", "new", "new"]
    assert [t.tolist() for t in replayed_fields["responses"].unbind()] == [[10], [1, 2], [3, 4, 5], [6, 7]]
    assert prompt_put["keys"] == ["new"]

    # Cache-hit GRPO advantages must match cache-miss advantages bit-for-bit.
    cache_miss_dp = DataProto.from_dict(
        tensors={
            "token_level_rewards": cached_td["token_level_rewards"],
            "response_mask": cached_td["response_mask"],
        },
        non_tensors={"uid": np.array(["new"] * 4, dtype=object)},
    )
    expected = compute_advantage_for_multi_trajectories(
        cache_miss_dp,
        batch_keys=["new_1_0", "new_0_0", "new_0_2", "new_0_1"],
        adv_estimator=AdvantageEstimator.GRPO,
    )

    cache_hit_dp = DataProto.from_dict(
        tensors={
            "token_level_rewards": replayed_fields["token_level_rewards"],
            "response_mask": replayed_fields["response_mask"],
        },
        non_tensors={"uid": np.array(list(replayed_fields["uid"]), dtype=object)},
    )
    actual = compute_advantage_for_multi_trajectories(
        cache_hit_dp,
        batch_keys=meta.keys,
        adv_estimator=AdvantageEstimator.GRPO,
    )
    assert torch.equal(actual.batch["advantages"], expected.batch["advantages"])
    assert torch.equal(actual.batch["returns"], expected.batch["returns"])


def test_replay_does_not_cycle_when_cache_has_fewer_groups_than_prompts(tmp_path: Path, monkeypatch):
    fake_tq = _FakeTQ()
    monkeypatch.setattr(tq, "kv_batch_put", fake_tq.kv_batch_put)

    skip = _make_skip(tmp_path, n=2)
    cached_keys = ["old0_0_0", "old0_0_1", "old0_1_0", "old1_0_0"]
    cached_td = TensorDict(
        {
            "token_level_rewards": torch.tensor([[1.0], [2.0], [3.0], [10.0]]),
            "uid": NonTensorStack("old0", "old0", "old0", "old1"),
        },
        batch_size=[4],
    )
    cached_tags = [
        {"status": "success", "global_steps": 1, "min_global_steps": 1, "max_global_steps": 1} for _ in cached_keys
    ]
    _write_cache(skip, 1, cached_keys, cached_td, cached_tags)

    covered = skip.maybe_load_and_inject(step=1, new_prompt_uids=["u0", "u1", "u2", "u3"])

    assert covered == 2
    assert type(covered) is int
    assert len(fake_tq.puts) == 2

    traj_put, prompt_put = fake_tq.puts
    assert traj_put["keys"] == ["u0_0_0", "u0_0_1", "u0_1_0", "u1_0_0"]
    assert traj_put["fields"]["token_level_rewards"].tolist() == [[1.0], [2.0], [3.0], [10.0]]
    assert list(traj_put["fields"]["uid"]) == ["u0", "u0", "u0", "u1"]
    assert prompt_put["keys"] == ["u0", "u1"]
    assert prompt_put["tags"] == [tq_schema.prompt_tag(tq_schema.PROMPT_FINISHED, 1)] * 2


@pytest.mark.parametrize(
    ("num_cached_groups", "expected_submitted_uids"),
    [
        (0, ["u0", "u1", "u2", "u3"]),  # cache miss: submit full batch
        (2, ["u2", "u3"]),  # partial cache hit: submit uncovered trailing prompts
        (4, []),  # full cache hit: skip live submission completely
    ],
)
def test_sync_submit_phase_submits_only_uncovered_prompts(
    tmp_path: Path,
    monkeypatch,
    num_cached_groups: int,
    expected_submitted_uids: list[str],
):
    fake_tq = _FakeTQ()
    monkeypatch.setattr(tq, "kv_batch_put", fake_tq.kv_batch_put)

    skip = _make_skip(tmp_path, n=2, steps=[1])
    if num_cached_groups > 0:
        keys = [f"old{g}_0_0" for g in range(num_cached_groups)]
        td = TensorDict(
            {
                "value": torch.arange(num_cached_groups, dtype=torch.float32),
                "uid": NonTensorStack(*[f"old{g}" for g in range(num_cached_groups)]),
            },
            batch_size=[num_cached_groups],
        )
        tags = [{"status": "success", "global_steps": 1, "min_global_steps": 1, "max_global_steps": 1} for _ in keys]
        _write_cache(skip, 1, keys, td, tags)

    monkeypatch.setattr(SkipManager, "skip_instances", {"rollout_tq": skip})
    monkeypatch.setattr(SkipManager, "step", 1)

    class _DummySubmitter:
        def __init__(self):
            self.submitted: list[TensorDict] = []

        def _next_train_batch(self) -> TensorDict:
            return TensorDict(
                {
                    "prompt_idx": torch.tensor([0, 1, 2, 3]),
                    "uid": NonTensorStack("u0", "u1", "u2", "u3"),
                },
                batch_size=[4],
            )

        def _submit_batch_to_rollout(self, batch: TensorDict) -> None:
            self.submitted.append(batch)

        @SkipManager.annotate_tq(role="rollout_tq", phase="submit")
        def submit_step(self) -> None:
            raise AssertionError("submit decorator should manage batch submission directly")

    submitter = _DummySubmitter()
    submitter.submit_step()

    if not expected_submitted_uids:
        assert submitter.submitted == []
    else:
        assert len(submitter.submitted) == 1
        submitted_batch = submitter.submitted[0]
        assert list(submitted_batch["uid"]) == expected_submitted_uids
        assert submitted_batch["prompt_idx"].tolist() == list(range(num_cached_groups, 4))


def test_replay_truncates_excess_groups_and_handles_empty_or_single_row(tmp_path: Path, monkeypatch):
    fake_tq = _FakeTQ()
    monkeypatch.setattr(tq, "kv_batch_put", fake_tq.kv_batch_put)

    skip = _make_skip(tmp_path, n=2)
    cached_keys = ["old0_0_0", "old1_0_0", "old2_0_0", "old3_0_0"]
    cached_td = TensorDict(
        {
            "value": torch.tensor([0, 10, 20, 30]),
            "uid": NonTensorStack("old0", "old1", "old2", "old3"),
        },
        batch_size=[4],
    )
    cached_tags = [
        {"status": "success", "global_steps": 1, "min_global_steps": 1, "max_global_steps": 1} for _ in cached_keys
    ]
    _write_cache(skip, 1, cached_keys, cached_td, cached_tags)

    # Excess cached groups: only first 2 groups are replayed.
    meta = skip.load_dump_data(step=1, new_prompt_uids=["u0", "u1"], global_steps=1)
    assert meta.keys == ["u0_0_0", "u1_0_0"]
    assert fake_tq.puts[0]["fields"]["value"].tolist() == [0, 10]
    assert list(fake_tq.puts[0]["fields"]["uid"]) == ["u0", "u1"]
    assert fake_tq.puts[1]["keys"] == ["u0", "u1"]

    # Single prompt -> 1-element NonTensorStack uid rewrite works cleanly.
    fake_tq.puts.clear()
    meta_one = skip.load_dump_data(step=1, new_prompt_uids=["solo"], global_steps=1)
    assert meta_one.keys == ["solo_0_0"]
    assert list(fake_tq.puts[0]["fields"]["uid"]) == ["solo"]

    # Empty new_prompt_uids: returns empty KVBatchMeta without writing to TQ.
    fake_tq.puts.clear()
    covered_empty = skip.maybe_load_and_inject(step=1, new_prompt_uids=[])
    assert covered_empty == 0
    assert fake_tq.puts == []


def test_load_v1_sample_preserves_multi_trajectory_and_shifts_version_tags(tmp_path: Path, monkeypatch):
    fake_tq = _FakeTQ()
    monkeypatch.setattr(tq, "kv_batch_put", fake_tq.kv_batch_put)

    skip = _make_skip(
        tmp_path,
        n=2,
        steps=[1, 3],
        action="repeat",
        trainer_mode="separate_async",
        parameter_sync_step=2,
    )
    # Inner batch 0: multi-trajectory session with integer version tags + stray is_prompt tag.
    _write_cache(
        skip,
        1,
        ["p0_0_0", "p0_0_1", "p0_1_0"],
        TensorDict(
            {
                "value": torch.tensor([1, 2, 3]),
                "uid": NonTensorStack("p0", "p0", "p0"),
            },
            batch_size=[3],
        ),
        [
            {"status": "success", "is_prompt": True, "global_steps": 1, "min_global_steps": 0, "max_global_steps": 1}
            for _ in range(3)
        ],
        inner_idx=0,
    )
    # Inner batch 1: None version tags must not crash when shifting.
    _write_cache(
        skip,
        1,
        ["p1_0_0", "p1_0_1"],
        TensorDict(
            {
                "value": torch.tensor([4, 5]),
                "uid": NonTensorStack("p1", "p1"),
            },
            batch_size=[2],
        ),
        [
            {"status": "success", "global_steps": 1, "min_global_steps": None, "max_global_steps": None}
            for _ in range(2)
        ],
        inner_idx=1,
    )

    meta0 = skip.load_v1_sample(step=3, new_prompt_uids=["n0"], global_steps=3)
    meta1 = skip.load_v1_sample(step=3, new_prompt_uids=["n1"], global_steps=3)

    # load_v1_sample uses mark_prompts_finished=False -> exactly one kv_batch_put per sample call.
    assert len(fake_tq.puts) == 2
    assert meta0.keys == ["n0_0_0", "n0_0_1", "n0_1_0"]
    assert list(fake_tq.puts[0]["fields"]["uid"]) == ["n0", "n0", "n0"]
    assert all("is_prompt" not in tag for tag in meta0.tags)
    assert all(tag["global_steps"] == 3 for tag in meta0.tags)
    assert all(tag["min_global_steps"] == 2 and tag["max_global_steps"] == 3 for tag in meta0.tags)

    assert meta1.keys == ["n1_0_0", "n1_0_1"]
    assert list(fake_tq.puts[1]["fields"]["uid"]) == ["n1", "n1"]
    assert all(tag["global_steps"] == 3 for tag in meta1.tags)
    assert all(tag["min_global_steps"] is None and tag["max_global_steps"] is None for tag in meta1.tags)


def test_replay_rejects_malformed_cached_key(tmp_path: Path, monkeypatch):
    fake_tq = _FakeTQ()
    monkeypatch.setattr(tq, "kv_batch_put", fake_tq.kv_batch_put)

    skip = _make_skip(tmp_path, n=2)
    _write_cache(
        skip,
        1,
        ["malformed-key"],
        TensorDict({"value": torch.tensor([1])}, batch_size=[1]),
        [{"status": "success", "global_steps": 1, "min_global_steps": 1, "max_global_steps": 1}],
    )

    with pytest.raises(ValueError, match="Invalid cached trajectory key"):
        skip.load_dump_data(step=1, new_prompt_uids=["new"], global_steps=1)
