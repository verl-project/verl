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

"""CPU coverage for TransferQueue rollout caching and replay."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorData, NonTensorStack, TensorDict

from verl.trainer.utils.skip import SkipManager


@pytest.fixture(autouse=True)
def reset_manager():
    SkipManager.config = None
    SkipManager.step = -1
    SkipManager.skip_instances = {}
    yield
    SkipManager.config = None
    SkipManager.step = -1
    SkipManager.skip_instances = {}


@pytest.fixture
def config(tmp_path):
    return OmegaConf.create(
        {
            "skip": {"rollout_tq": {"enable": True, "dump_dir": str(tmp_path), "steps": [1, 2], "action": "cache"}},
            "trainer": {
                "project_name": "test",
                "experiment_name": "cache",
                "v1": {"trainer_mode": "separate_async", "separate_async": {"parameter_sync_step": 2}},
            },
            "data": {"train_batch_size": 2, "gen_batch_size": None, "max_prompt_length": 4, "max_response_length": 8},
            "actor_rollout_ref": {"rollout": {"n": 2}},
        }
    )


@pytest.fixture
def cache(config):
    SkipManager.init(config)
    return SkipManager.skip_instances["rollout_tq"]


@pytest.fixture
def tq(monkeypatch):
    module = SimpleNamespace(
        kv_batch_get=Mock(),
        kv_batch_put=Mock(),
        KVBatchMeta=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    monkeypatch.setitem(sys.modules, "transfer_queue", module)
    return module


def save_batch(cache, tq, step, uid, keys=None, data=None):
    if keys is None:
        keys = [f"{uid}_0_0", f"{uid}_1_0"]
    if data is None:
        data = TensorDict({"value": torch.arange(1, len(keys) + 1).unsqueeze(1)}, batch_size=[len(keys)])
    tq.kv_batch_get.return_value = data
    # Real sampled tags carry the generation-step version range.
    tags = [{"global_steps": step, "min_global_steps": step, "max_global_steps": step}] * len(keys)
    batch = SimpleNamespace(keys=keys, tags=tags, partition_id="train")
    cache.prepare_data(step, batch, global_steps=step)
    return batch


def test_multi_output_rows_replayed_with_original_identity(cache, tq):
    """Cached rows with index > 0 must be replayed once with their original {session_id, index}."""
    cache.parameter_sync_step = 1
    # session 0 emitted 3 outputs, session 1 emitted 1
    save_batch(cache, tq, 1, "old", keys=["old_0_0", "old_0_1", "old_0_2", "old_1_0"])
    assert cache.maybe_load_and_inject(1, ["new"])
    trajectory_call, _ = tq.kv_batch_put.call_args_list
    args = trajectory_call.kwargs
    assert args["keys"] == ["new_0_0", "new_0_1", "new_0_2", "new_1_0"]
    assert len(args["tags"]) == 4
    assert args["fields"]["value"].flatten().tolist() == [1, 2, 3, 4]


def test_replay_sorts_rows_within_group(cache, tq):
    """Replay order within a group is deterministic (session_id, index) regardless of dump order."""
    cache.parameter_sync_step = 1
    save_batch(cache, tq, 1, "old", keys=["old_1_0", "old_0_2", "old_0_0", "old_0_1"])
    assert cache.maybe_load_and_inject(1, ["new"])
    trajectory_call, _ = tq.kv_batch_put.call_args_list
    args = trajectory_call.kwargs
    assert args["keys"] == ["new_0_0", "new_0_1", "new_0_2", "new_1_0"]
    # selected rows follow the reordered indices
    assert args["fields"]["value"].flatten().tolist() == [3, 4, 2, 1]


def test_partial_group_replayed_without_fabrication(cache, tq):
    """A group whose sessions partially failed replays only its cached rows; none are fabricated."""
    cache.parameter_sync_step = 1
    save_batch(cache, tq, 1, "old", keys=["old_1_0"])
    assert cache.maybe_load_and_inject(1, ["new"])
    trajectory_call, _ = tq.kv_batch_put.call_args_list
    assert trajectory_call.kwargs["keys"] == ["new_1_0"]


def test_single_session_rows_not_relabelled_as_new_sessions(cache, tq):
    """Rows of one session keep their session_id even when the row count equals rollout.n."""
    cache.parameter_sync_step = 1
    # rollout.n == 2 and one session emitted two rows: the old code relabelled
    # the second row as the final output of a fabricated session 1.
    save_batch(cache, tq, 1, "old", keys=["old_0_0", "old_0_1"])
    assert cache.maybe_load_and_inject(1, ["new"])
    trajectory_call, _ = tq.kv_batch_put.call_args_list
    assert trajectory_call.kwargs["keys"] == ["new_0_0", "new_0_1"]


def test_malformed_cached_key_fails_closed(cache, tq):
    cache.parameter_sync_step = 1
    save_batch(cache, tq, 1, "old", keys=["not-a-trajectory-key"])
    with pytest.raises(ValueError, match="Unexpected trajectory key format"):
        cache.maybe_load_and_inject(1, ["new"])


def test_non_numeric_key_fails_closed(cache, tq):
    """A key whose session_id/index are not integers is rejected with a clear error."""
    cache.parameter_sync_step = 1
    save_batch(cache, tq, 1, "old", keys=["old_0_x"])
    with pytest.raises(ValueError, match="Non-numeric session_id/index"):
        cache.maybe_load_and_inject(1, ["new"])


def test_uid_field_consistent_with_new_keys(cache, tq):
    """The TensorDict uid field is rewritten to the fresh prompt uid so GRPO grouping paths agree."""
    cache.parameter_sync_step = 1
    data = TensorDict(
        {
            "value": torch.tensor([[1], [2], [3]]),
            "uid": NonTensorStack.from_list([NonTensorData("old")] * 3),
        },
        batch_size=[3],
    )
    save_batch(cache, tq, 1, "old", keys=["old_0_0", "old_0_1", "old_1_0"], data=data)
    # one cached group cycled onto two fresh prompts
    assert cache.maybe_load_and_inject(1, ["new-a", "new-b"])
    trajectory_call, _ = tq.kv_batch_put.call_args_list
    args = trajectory_call.kwargs
    assert args["keys"] == ["new-a_0_0", "new-a_0_1", "new-a_1_0", "new-b_0_0", "new-b_0_1", "new-b_1_0"]
    assert args["fields"]["uid"].tolist() == ["new-a", "new-a", "new-a", "new-b", "new-b", "new-b"]


def test_single_prompt_split_across_inner_dirs_merged_correctly(cache, tq):
    """With parameter_sync_step >= 2, rows of the same prompt saved in separate inner
    dirs (e.g. agentic outputs emitted across multiple sample calls) are merged into
    one group and replayed with the original identity."""
    cache.parameter_sync_step = 2
    # Same prompt X: session 0 first two outputs in inner 0, session 0 third +
    # session 1 in inner 1.  Each save_batch needs its own data because it
    # creates a fresh TensorDict per call.
    save_batch(cache, tq, 1, "X", keys=["X_0_0", "X_0_1"])
    save_batch(
        cache,
        tq,
        1,
        "X",
        keys=["X_0_2", "X_1_0"],
        data=TensorDict({"value": torch.tensor([[3], [4]])}, batch_size=[2]),
    )
    assert cache.maybe_load_and_inject(1, ["new"])
    trajectory_call, _ = tq.kv_batch_put.call_args_list
    args = trajectory_call.kwargs
    # 4 rows merged and sorted by (session_id, index)
    assert args["keys"] == ["new_0_0", "new_0_1", "new_0_2", "new_1_0"]
    assert args["fields"]["value"].flatten().tolist() == [1, 2, 3, 4]


def test_multi_inner_dirs_uid_field_rewritten_per_prompt(cache, tq):
    """Across multiple inner dirs, TensorDict uid fields are rewritten per mapped
    prompt, so key-based and field-based GRPO grouping still agree."""
    cache.parameter_sync_step = 2
    data0 = TensorDict(
        {"value": torch.tensor([[1], [2]]), "uid": NonTensorStack.from_list([NonTensorData("X")] * 2)},
        batch_size=[2],
    )
    data1 = TensorDict(
        {"value": torch.tensor([[3], [4]]), "uid": NonTensorStack.from_list([NonTensorData("Y")] * 2)},
        batch_size=[2],
    )
    save_batch(cache, tq, 1, "X", keys=["X_0_0", "X_0_1"], data=data0)
    save_batch(cache, tq, 1, "Y", keys=["Y_0_0", "Y_1_0"], data=data1)
    assert cache.maybe_load_and_inject(1, ["new-a", "new-b"])
    trajectory_call, _ = tq.kv_batch_put.call_args_list
    args = trajectory_call.kwargs
    assert args["keys"] == ["new-a_0_0", "new-a_0_1", "new-b_0_0", "new-b_1_0"]
    assert args["fields"]["uid"].tolist() == ["new-a", "new-a", "new-b", "new-b"]


def test_separate_async_replays_one_inner_batch_per_sample_call(cache, tq):
    """Separate async (parameter_sync_step >= 2) replays one inner batch per ``sample``
    call via ``load_v1_sample`` and rejects extra calls."""
    cache.parameter_sync_step = 2
    save_batch(cache, tq, 1, "X", keys=["X_0_0", "X_0_1"])
    save_batch(
        cache,
        tq,
        1,
        "Y",
        keys=["Y_0_0", "Y_1_0"],
        data=TensorDict({"value": torch.tensor([[3], [4]])}, batch_size=[2]),
    )

    first = cache.load_v1_sample(1, ["new-a"], global_steps=1)
    second = cache.load_v1_sample(1, ["new-b"], global_steps=1)
    assert first.keys == ["new-a_0_0", "new-a_0_1"]
    assert second.keys == ["new-b_0_0", "new-b_1_0"]
    assert tq.kv_batch_put.call_count == 2

    with pytest.raises(RuntimeError):
        cache.load_v1_sample(1, ["new-c"], global_steps=1)
