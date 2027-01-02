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
"""Unit tests for StreamingDataloader inflight-prompt checkpoint recovery.

These run against a real (CPU-only) TransferQueue, mirroring
``test_streaming_dataloader_sampling_on_cpu.py``. They exercise checkpoint resume for async
trainers: after ``tq.load_checkpoint`` restores the queue, prompts that were
still generating (``pending``/``running``) must be re-submitted from the prompt
data persisted at submit time, while finished trajectories are left untouched.

Finished session markers and trajectories survive recovery. Only unfinished
sessions restart from scratch in the empty prefix, after finished sessions are packed at the tail.

The method is bound to a lightweight stub ``self`` exposing a fake
``agent_loop_manager`` and ``global_steps``, avoiding the need to build a full
trainer.

A second group of tests covers the ``tq.save_checkpoint``/``tq.load_checkpoint``
round-trip that backs checkpoint consistency (matching ``save_checkpoint``/
``load_checkpoint``), calling the real checkpoint APIs.
"""

import uuid
from collections import defaultdict

import numpy as np
import pytest
import torch
import transfer_queue as tq
from tensordict import TensorDict

import verl.trainer.ppo.v1.streaming_dataloader as streaming_module
from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloaderAsync
from verl.utils.tensor import tensordict_utils as tu


@pytest.fixture(scope="module")
def tq_init():
    tq.init()
    yield
    tq.close()


@pytest.fixture
def partition_id():
    """A unique partition per test to isolate TransferQueue state across tests."""
    return f"test-{uuid.uuid4().hex}"


def _uid() -> str:
    # uid must not contain "_" because trajectory keys are "{uid}_{session}_{index}".
    return uuid.uuid4().hex


class FakeAgentLoopManager:
    """Records every batch handed to ``generate_sequences`` so re-issues can be asserted."""

    def __init__(self):
        self.batches: list[TensorDict] = []

    def generate_sequences(self, batch: TensorDict) -> None:
        self.batches.append(batch)


def _make_dataloader_stub(global_steps: int = 8):
    """Build an actor implementation stub with the real reissue method."""
    stub = object.__new__(StreamingDataloaderAsync)
    stub.global_steps = global_steps
    stub.watermark_sessions = 1024
    stub.default_rollout_n = 1
    stub._default_rollout_n = lambda _partition_id: 1
    stub.agent_loop_manager = FakeAgentLoopManager()
    stub.partitions = defaultdict(dict)
    stub.pending_keys = defaultdict(set)
    stub.running_keys = defaultdict(set)
    stub.finished_keys = defaultdict(set)
    stub.failure_keys = defaultdict(set)
    stub.running_session_keys = defaultdict(set)
    stub.finished_session_keys = defaultdict(set)
    stub.failure_session_keys = defaultdict(set)
    stub.prompt_global_steps = defaultdict(dict)
    stub.prompt_rollout_n = defaultdict(dict)
    return stub


def _submit_prompt(partition_id: str, uid: str, status: str, global_steps: int, rollout_n: int | None = None) -> None:
    """Mirror async prompt submission: store the per-row prompt data as fields
    plus the status tag under the ``{uid}`` key (a single-row batch).

    ``global_steps`` is a scalar broadcast across the batch, which TransferQueue cannot store as a
    field; the trainer excludes it and re-derives it from the tag on restore.
    """
    batch = tu.get_tensordict(
        {
            "uid": [uid],
            "raw_prompt": [f"prompt-for-{uid}"],
            "index": torch.tensor([0]),
        }
    )
    tag = {"is_prompt": True, "status": status, "global_steps": global_steps}
    if rollout_n is not None:
        tag["rollout_n"] = rollout_n
    tq.kv_batch_put(keys=[uid], partition_id=partition_id, tags=[tag], fields=batch)


def _add_trajectory(partition_id: str, uid: str, session_id: int, global_steps: int) -> str:
    """Attach one finished trajectory to a prompt (composite key), as the rollout would."""
    key = f"{uid}_{session_id}_0"
    tq.kv_put(
        key=key,
        partition_id=partition_id,
        fields={"input_ids": torch.tensor([1, 2, 3])},
        tag={"is_prompt": False, "status": "success", "seq_len": 3, "global_steps": global_steps},
    )
    return key


def _prompt_status(partition_id: str, uid: str) -> str | None:
    tag = tq.kv_list(partition_id=partition_id).get(partition_id, {}).get(uid)
    return None if tag is None else tag.get("status")


def _clear_partition(partition_id: str) -> None:
    keys = list(tq.kv_list(partition_id=partition_id).get(partition_id, {}).keys())
    if keys:
        tq.kv_clear(keys=keys, partition_id=partition_id)


def test_async_submission_persists_reissuable_prompt_fields(monkeypatch):
    stub = _make_dataloader_stub(global_steps=4)
    stub.global_steps = 4
    batch = tu.get_tensordict(
        {
            "uid": [_uid(), _uid()],
            "raw_prompt": ["prompt-a", "prompt-b"],
            "index": torch.tensor([0, 1]),
        }
    )
    tu.assign_non_tensor_data(batch, "global_steps", stub.global_steps)
    puts = []
    monkeypatch.setattr(streaming_module.tq, "kv_batch_put", lambda **kwargs: puts.append(kwargs))

    assert stub._submit_batch_to_rollout(batch, "train") == 2
    assert len(puts) == 1
    assert set(puts[0]["fields"].keys()) == {"uid", "raw_prompt", "index"}
    assert stub.agent_loop_manager.batches == [batch]


@pytest.mark.parametrize(
    "rollout_n_values",
    [torch.tensor([1, 4]), torch.tensor([[1], [4]]), np.array([[1], [4]])],
)
def test_async_submission_persists_per_prompt_rollout_n_tag(monkeypatch, rollout_n_values):
    stub = _make_dataloader_stub(global_steps=4)
    batch = tu.get_tensordict(
        {
            "uid": [_uid(), _uid()],
            "raw_prompt": ["prompt-a", "prompt-b"],
            "index": torch.tensor([0, 1]),
            "__rollout_n__": rollout_n_values,
        }
    )
    puts = []
    monkeypatch.setattr(streaming_module.tq, "kv_batch_put", lambda **kwargs: puts.append(kwargs))

    assert stub._submit_batch_to_rollout(batch, "train") == 2
    assert len(puts) == 1
    assert puts[0]["tags"] == [
        {"is_prompt": True, "status": "pending", "global_steps": 4, "rollout_n": 1},
        {"is_prompt": True, "status": "pending", "global_steps": 4, "rollout_n": 4},
    ]
    assert set(puts[0]["fields"].keys()) == {"uid", "raw_prompt", "index"}
    dispatched_ns = list(stub.agent_loop_manager.batches[0]["__rollout_n__"])
    assert dispatched_ns == [1, 4] and all(type(n) is int for n in dispatched_ns)


@pytest.mark.parametrize(
    "bad_values",
    [
        torch.tensor([0, 2]),
        torch.tensor([-1, 2]),
        torch.tensor([True, False]),
        torch.tensor([1.5, 2.0]),
        torch.tensor([[1, 2], [3, 4]]),
        np.array([[1, 2], [3, 4]]),
        ["bad", 2],
        [None, 2],
    ],
)
def test_async_submission_rejects_invalid_rollout_n(bad_values):
    stub = _make_dataloader_stub(global_steps=4)
    batch = tu.get_tensordict(
        {
            "uid": [_uid(), _uid()],
            "raw_prompt": ["prompt-a", "prompt-b"],
            "index": torch.tensor([0, 1]),
            "__rollout_n__": bad_values,
        }
    )

    with pytest.raises(ValueError, match="rollout_n must be"):
        stub._submit_batch_to_rollout(batch, "train")
    assert stub.agent_loop_manager.batches == []


def test_next_train_batch_coalesces_gen_batches():
    stub = _make_dataloader_stub(global_steps=5)
    stub.gen_batch_size = 2
    stub.global_steps = 5
    chunks = iter(
        [
            tu.get_tensordict({"uid": ["a", "b"], "raw_prompt": ["a", "b"], "index": torch.tensor([0, 1])}),
            tu.get_tensordict({"uid": ["c", "d"], "raw_prompt": ["c", "d"], "index": torch.tensor([2, 3])}),
        ]
    )
    stub._fetch_one_gen_batch = lambda: next(chunks)

    batch = stub._next_train_batch(4)

    assert list(batch["uid"]) == ["a", "b", "c", "d"]
    assert list(batch["index"]) == [0, 1, 2, 3]
    assert int(batch["global_steps"]) == 5


# --------------------------------------------------------------------------- #
# _reissue_inflight_prompts
# --------------------------------------------------------------------------- #


def test_reissue_resubmits_only_inflight_prompts(tq_init, partition_id):
    """In-flight groups restart cleanly; finished groups and their trajectories remain untouched."""
    pending = _uid()
    running = _uid()
    finished = _uid()
    _submit_prompt(partition_id, pending, "pending", global_steps=2)
    _submit_prompt(partition_id, running, "running", global_steps=2)
    _submit_prompt(partition_id, finished, "finished", global_steps=2)
    pending_trajectory = _add_trajectory(partition_id, pending, session_id=0, global_steps=2)
    running_trajectory = _add_trajectory(partition_id, running, session_id=0, global_steps=2)
    finished_trajectory = _add_trajectory(partition_id, finished, session_id=0, global_steps=2)
    running_failure = f"{running}_0"
    tq.kv_put(
        key=running_failure,
        partition_id=partition_id,
        tag={"is_session": True, "status": "failure", "session_id": 0},
    )

    stub = _make_dataloader_stub(global_steps=3)
    try:
        reissued = stub._reissue_inflight_prompts(partition_id)

        assert reissued == 2
        # Exactly the two in-flight prompts were re-submitted for generation.
        submitted_uids = {uid for batch in stub.agent_loop_manager.batches for uid in batch["uid"]}
        assert submitted_uids == {pending, running}

        # Their status is reset to pending; finished is unchanged and still present.
        assert _prompt_status(partition_id, pending) == "pending"
        assert _prompt_status(partition_id, running) == "pending"
        assert _prompt_status(partition_id, finished) == "finished"

        # A restarted group keeps only its prompt fields. Terminal groups are not modified.
        remaining = tq.kv_list(partition_id=partition_id).get(partition_id, {})
        assert pending_trajectory not in remaining
        assert running_trajectory not in remaining
        assert running_failure not in remaining
        assert finished_trajectory in remaining
    finally:
        _clear_partition(partition_id)


def test_reissue_preserves_prompt_data_and_resets_global_steps(tq_init, partition_id):
    """A restarted group keeps its prompt fields but uses the resumed dispatch step."""
    uid = _uid()
    _submit_prompt(partition_id, uid, "running", global_steps=7)

    stub = _make_dataloader_stub(global_steps=8)
    try:
        stub._reissue_inflight_prompts(partition_id)

        assert len(stub.agent_loop_manager.batches) == 1
        batch = stub.agent_loop_manager.batches[0]
        assert list(batch["uid"]) == [uid]
        assert list(batch["raw_prompt"]) == [f"prompt-for-{uid}"]
        assert int(batch["global_steps"]) == 8
        tag = tq.kv_list(partition_id=partition_id).get(partition_id, {})[uid]
        assert tag["global_steps"] == 8
    finally:
        _clear_partition(partition_id)


# --------------------------------------------------------------------------- #
# tq.save_checkpoint / tq.load_checkpoint round-trip
#
# These call the real TransferQueue checkpoint APIs (matching save_checkpoint/load_checkpoint).
# --------------------------------------------------------------------------- #


def test_save_load_then_reissue_only_inflight(tq_init, partition_id, tmp_path):
    """End-to-end recovery: after a save/load round-trip, only in-flight prompts are re-issued."""
    pending = _uid()
    finished = _uid()
    _submit_prompt(partition_id, pending, "pending", global_steps=4)
    _submit_prompt(partition_id, finished, "finished", global_steps=4)
    _add_trajectory(partition_id, finished, session_id=0, global_steps=4)

    ckpt_dir = str(tmp_path / "transfer_queue")
    tq.save_checkpoint(ckpt_dir, metadata={"global_steps": 4})
    _clear_partition(partition_id)
    tq.load_checkpoint(ckpt_dir)

    stub = _make_dataloader_stub(global_steps=5)
    try:
        assert _prompt_status(partition_id, pending) == "pending"
        assert _prompt_status(partition_id, finished) == "finished"
        restored = tq.kv_batch_get(keys=[pending], partition_id=partition_id)
        assert list(restored["raw_prompt"]) == [f"prompt-for-{pending}"]
        assert f"{finished}_0_0" in tq.kv_list(partition_id=partition_id)[partition_id]

        reissued = stub._reissue_inflight_prompts(partition_id)
        assert reissued == 1
        submitted_uids = {uid for batch in stub.agent_loop_manager.batches for uid in batch["uid"]}
        assert submitted_uids == {pending}
        assert int(stub.agent_loop_manager.batches[0]["global_steps"]) == 5
    finally:
        _clear_partition(partition_id)


@pytest.mark.parametrize("completed", [(0, 2), (1, 3), (0, 1, 2, 3), ()])
def test_checkpoint_packs_completed_siblings_on_resume(tq_init, partition_id, tmp_path, completed):
    uid = _uid()
    _submit_prompt(partition_id, uid, "running", global_steps=4)
    for sid in range(4):
        # Two segments per session, with distinct data and policy versions.
        for segment in range(2):
            tq.kv_put(
                key=f"{uid}_{sid}_{segment}",
                partition_id=partition_id,
                fields={"input_ids": torch.tensor([sid, segment, 9]), "session_id": sid},
                tag={"global_steps": 4, "seq_len": 3},
            )
        tq.kv_put(
            key=f"{uid}_{sid}",
            partition_id=partition_id,
            tag={"is_session": True, "status": "finished" if sid in completed else "running", "session_id": sid},
        )
    path = str(tmp_path / "partial-group")
    tq.save_checkpoint(path, metadata={"global_steps": 4})
    _clear_partition(partition_id)
    tq.load_checkpoint(path)
    stub = _make_dataloader_stub(global_steps=5)
    stub.default_rollout_n = 4
    missing = 4 - len(completed)
    try:
        # Repeat recovery before any new sessions complete: packing must be idempotent.
        for _ in range(2):
            stub.agent_loop_manager.batches.clear()
            assert stub._reissue_inflight_prompts(partition_id) == bool(missing)
            if missing:
                batch = stub.agent_loop_manager.batches[0]
                assert batch["__rollout_n__"][0] == missing
                assert "__resume_session_ids__" not in batch
            remaining = tq.kv_list(partition_id=partition_id)[partition_id]
            assert remaining[uid]["global_steps"] == (4 if completed else 5)
            for new_sid, old_sid in enumerate(completed, start=missing):
                assert remaining[f"{uid}_{new_sid}"]["status"] == "finished"
                assert remaining[f"{uid}_{new_sid}"]["session_id"] == new_sid
                for segment in range(2):
                    key = f"{uid}_{new_sid}_{segment}"
                    assert remaining[key]["global_steps"] == 4
                    payload = tq.kv_batch_get(keys=[key], partition_id=partition_id)
                    assert payload["input_ids"][0].tolist() == [old_sid, segment, 9]
                    assert int(payload["session_id"][0]) == new_sid
            for sid in range(missing):
                assert f"{uid}_{sid}" not in remaining
                assert f"{uid}_{sid}_0" not in remaining
                assert f"{uid}_{sid}_1" not in remaining
    finally:
        _clear_partition(partition_id)


def test_pack_finished_sessions_batches_session_and_same_schema_trajectory_puts(tq_init, partition_id, monkeypatch):
    uid = _uid()
    _submit_prompt(partition_id, uid, "running", global_steps=4)
    # 3 completed sessions with 2 segments each (6 trajectories + 3 session markers),
    # plus 1 unfinished session. All completed trajectories share the same schema,
    # except one trajectory with an extra optional field to verify schema grouping.
    for sid in range(4):
        for segment in range(2):
            fields = {"input_ids": torch.tensor([sid, segment, 9]), "session_id": sid}
            if sid == 2 and segment == 1:
                fields["extra_score"] = torch.tensor([1.5])
            tq.kv_put(
                key=f"{uid}_{sid}_{segment}",
                partition_id=partition_id,
                fields=fields,
                tag={"global_steps": 4, "seq_len": 3},
            )
        tq.kv_put(
            key=f"{uid}_{sid}",
            partition_id=partition_id,
            tag={"is_session": True, "status": "finished" if sid in (0, 1, 2) else "running", "session_id": sid},
        )

    get_calls = []
    put_calls = []
    real_batch_get = tq.kv_batch_get
    real_batch_put = tq.kv_batch_put

    def spy_batch_get(*args, **kwargs):
        get_calls.append(len(kwargs["keys"]))
        return real_batch_get(*args, **kwargs)

    def spy_batch_put(*args, **kwargs):
        put_calls.append((len(kwargs["keys"]), kwargs.get("fields") is not None))
        return real_batch_put(*args, **kwargs)

    monkeypatch.setattr(tq, "kv_batch_get", spy_batch_get)
    monkeypatch.setattr(tq, "kv_batch_put", spy_batch_put)
    stub = _make_dataloader_stub(global_steps=5)
    stub.default_rollout_n = 4
    try:
        assert stub._reissue_inflight_prompts(partition_id) == 1
        # Expect: 2 batched trajectory gets (5 + 1 keys) plus 1 prompt get (1 key),
        # instead of 6 individual trajectory gets.
        assert sorted(get_calls) == [1, 1, 5]
        # Expect: 1 batched session-marker put (3 keys), 2 batched trajectory puts (5 + 1 keys),
        # and 1 prompt status update put (1 key) — far fewer than 10 individual puts.
        assert sorted(put_calls) == [(1, False), (1, True), (3, False), (5, True)]
        # Verify the extra field survived intact on its remapped key (sid=2 -> new_sid=3).
        remapped_extra = real_batch_get(keys=[f"{uid}_3_1"], partition_id=partition_id)
        assert remapped_extra["input_ids"][0].tolist() == [2, 1, 9]
        assert remapped_extra["extra_score"][0].tolist() == [1.5]
        assert int(remapped_extra["session_id"][0]) == 3
    finally:
        _clear_partition(partition_id)


def test_pack_finished_sessions_preserves_mrope_position_ids_and_multidim_fields(tq_init, partition_id):
    uid = _uid()
    _submit_prompt(partition_id, uid, "running", global_steps=4)
    # 3 completed sessions with variable-length 3D mRoPE position_ids (4, seq_len),
    # routed_experts (seq_len, layers, topk), and rollout_topk_log_probs (seq_len, topk),
    # plus 1 unfinished session.
    seq_lens = {0: 5, 1: 8, 2: 5}
    expected = {}
    for sid in range(4):
        seq_len = seq_lens.get(sid, 6)
        pos_ids = (torch.arange(4 * seq_len, dtype=torch.int64) + sid * 100).reshape(4, seq_len)
        routed_experts = (torch.arange(seq_len * 2 * 3, dtype=torch.int16) + sid).reshape(seq_len, 2, 3)
        topk_log_probs = torch.full((seq_len, 4), float(sid), dtype=torch.float32)
        if sid in seq_lens:
            expected[sid] = (pos_ids, routed_experts, topk_log_probs)
        tq.kv_put(
            key=f"{uid}_{sid}_0",
            partition_id=partition_id,
            fields={
                "input_ids": torch.arange(seq_len, dtype=torch.int64) + sid * 10,
                "position_ids": pos_ids,
                "routed_experts": routed_experts,
                "rollout_topk_log_probs": topk_log_probs,
                "session_id": sid,
            },
            tag={"global_steps": 4, "seq_len": seq_len, "session_id": sid},
        )
        tq.kv_put(
            key=f"{uid}_{sid}",
            partition_id=partition_id,
            tag={"is_session": True, "status": "finished" if sid in seq_lens else "running", "session_id": sid},
        )

    stub = _make_dataloader_stub(global_steps=5)
    stub.default_rollout_n = 4
    try:
        assert stub._reissue_inflight_prompts(partition_id) == 1
        # Completed sessions [0, 1, 2] remap to [1, 2, 3].
        for old_sid, new_sid in [(0, 1), (1, 2), (2, 3)]:
            payload = tq.kv_batch_get(keys=[f"{uid}_{new_sid}_0"], partition_id=partition_id)
            exp_pos, exp_re, exp_topk = expected[old_sid]
            assert torch.equal(payload["position_ids"].unbind(0)[0], exp_pos)
            assert torch.equal(payload["routed_experts"].unbind(0)[0], exp_re)
            assert torch.equal(payload["rollout_topk_log_probs"].unbind(0)[0], exp_topk)
            assert int(payload["session_id"][0]) == new_sid
    finally:
        _clear_partition(partition_id)


def test_session_renumbering_preserves_grpo_advantages():
    import numpy as np

    from verl import DataProto
    from verl.trainer.ppo.core_algos import AdvantageEstimator
    from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories

    # Five finished sessions move to the tail; three new sessions occupy the prefix.
    completed = [0, 2, 4, 6, 7]
    missing = [1, 3, 5]
    remap = {sid: index for index, sid in enumerate(missing + completed)}
    original_keys = [f"p_{sid}_{segment}" for sid in range(8) for segment in range(2)]
    renamed_keys = [f"p_{remap[sid]}_{segment}" for sid in range(8) for segment in range(2)]

    def advantages(keys):
        rewards = torch.tensor([[0.0, float(sid + segment)] for sid in range(8) for segment in range(2)])
        data = DataProto(
            batch=TensorDict(
                {"token_level_rewards": rewards, "response_mask": torch.ones_like(rewards)}, batch_size=[16]
            ),
            non_tensor_batch={"uid": np.array(["p"] * 16, dtype=object)},
        )
        return compute_advantage_for_multi_trajectories(
            data,
            keys,
            AdvantageEstimator.GRPO,
            num_repeat=8,
        ).batch["advantages"]

    torch.testing.assert_close(advantages(original_keys), advantages(renamed_keys))


def test_checkpoint_save_load_packs_heterogeneous_rollout_n_and_legacy_groups(tq_init, partition_id, tmp_path):
    """End-to-end TQ checkpoint recovery with mixed per-prompt rollout_n tags and a legacy group."""

    def _put_session(uid: str, sid: int, *, status: str, global_steps: int, segments: int = 1, marker: int = 7):
        for seg in range(segments):
            tq.kv_put(
                key=f"{uid}_{sid}_{seg}",
                partition_id=partition_id,
                fields={"input_ids": torch.tensor([sid, seg, marker]), "session_id": sid},
                tag={"global_steps": global_steps, "seq_len": 3},
            )
        tq.kv_put(
            key=f"{uid}_{sid}",
            partition_id=partition_id,
            tag={"is_session": True, "status": status, "session_id": sid},
        )

    uid_six, uid_two_done, uid_one_empty, uid_legacy, uid_failed_only = (
        _uid(),
        _uid(),
        _uid(),
        _uid(),
        _uid(),
    )
    _submit_prompt(partition_id, uid_six, "running", global_steps=4, rollout_n=6)
    _submit_prompt(partition_id, uid_two_done, "running", global_steps=4, rollout_n=2)
    _submit_prompt(partition_id, uid_one_empty, "pending", global_steps=2, rollout_n=1)
    _submit_prompt(partition_id, uid_legacy, "running", global_steps=3, rollout_n=None)
    _submit_prompt(partition_id, uid_failed_only, "running", global_steps=3, rollout_n=3)

    for sid in range(4):
        _put_session(uid_six, sid, status="finished" if sid in (0, 3) else "running", global_steps=4, segments=2)
    for sid in range(2):
        _put_session(uid_two_done, sid, status="finished", global_steps=4, marker=9)
    _put_session(uid_legacy, 1, status="finished", global_steps=3, marker=5)
    _put_session(uid_failed_only, 0, status="failure", global_steps=3, marker=11)

    ckpt_dir = str(tmp_path / "heterogeneous_tq")
    tq.save_checkpoint(ckpt_dir, metadata={"global_steps": 4})
    _clear_partition(partition_id)
    tq.load_checkpoint(ckpt_dir)

    stub = _make_dataloader_stub(global_steps=6)
    stub.default_rollout_n = 4
    try:
        # Before recovery, uid_failed_only's failed session releases 1 watermark slot:
        # (6 - 2) + (2 - 2) + (1 - 0) + (4 - 1) + (3 - 1) == 10.
        stub._sync_metadata_from_transfer_queue()
        assert stub.unfinished_session_count(partition_id) == 10

        # Repeat recovery before any reissued sessions complete: must stay idempotent.
        for _ in range(2):
            stub.agent_loop_manager.batches.clear()
            assert stub._reissue_inflight_prompts(partition_id) == 4
            assert len(stub.agent_loop_manager.batches) == 1
            batch = stub.agent_loop_manager.batches[0]
            assert len(batch["uid"]) == 4
            assert sum(int(n) for n in batch["__rollout_n__"]) == 11
            assert dict(zip(list(batch["uid"]), list(batch["__rollout_n__"]), strict=True)) == {
                uid_six: 4,
                uid_one_empty: 1,
                uid_legacy: 3,
                uid_failed_only: 3,
            }

            # Recovery discards the failed session and re-requests all 3 slots for uid_failed_only:
            # (6 - 2) + (1 - 0) + (4 - 1) + (3 - 0) == 11.
            stub._sync_metadata_from_transfer_queue()
            assert stub.unfinished_session_count(partition_id) == 11

            remaining = tq.kv_list(partition_id=partition_id)[partition_id]
            assert remaining[uid_six] == {"is_prompt": True, "status": "pending", "global_steps": 4, "rollout_n": 6}
            assert remaining[uid_two_done] == {
                "is_prompt": True,
                "status": "finished",
                "global_steps": 4,
                "rollout_n": 2,
            }
            assert remaining[uid_one_empty] == {
                "is_prompt": True,
                "status": "pending",
                "global_steps": 6,
                "rollout_n": 1,
            }
            assert remaining[uid_legacy] == {"is_prompt": True, "status": "pending", "global_steps": 3}
            assert remaining[uid_failed_only] == {
                "is_prompt": True,
                "status": "pending",
                "global_steps": 6,
                "rollout_n": 3,
            }

            # uid_six: completed {0, 3} packed into tail {4, 5}, freeing prefix {0..3}.
            for new_sid, old_sid in [(4, 0), (5, 3)]:
                assert remaining[f"{uid_six}_{new_sid}"]["status"] == "finished"
                assert remaining[f"{uid_six}_{new_sid}"]["session_id"] == new_sid
                for seg in range(2):
                    payload = tq.kv_batch_get(keys=[f"{uid_six}_{new_sid}_{seg}"], partition_id=partition_id)
                    assert payload["input_ids"][0].tolist() == [old_sid, seg, 7]
                    assert int(payload["session_id"][0]) == new_sid
            assert not any(f"{uid_six}_{sid}" in remaining for sid in range(4))
            assert remaining[f"{uid_legacy}_3"]["status"] == "finished"
            assert f"{uid_legacy}_1" not in remaining
            assert f"{uid_failed_only}_0" not in remaining
            assert f"{uid_failed_only}_0_0" not in remaining
    finally:
        _clear_partition(partition_id)
