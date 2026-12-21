# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""Tests for shared POSIX atomic checkpoint protocol, frontier discovery, and single-writer lock."""

import dataclasses
import multiprocessing
import os
import signal
import time

import pytest

from verl.utils.misc.fs import find_latest_ckpt_path
from verl.workers.engine.checkpoint_lifecycle import (
    CheckpointCoordinator,
    CheckpointLockError,
    ParticipantPlan,
    SaveStage,
    StorageVisibilityError,
    WorkerSaveReceipt,
    compute_file_artifact,
    fsync_file,
    validate_symmetric_retention,
    verify_bidirectional_storage_visibility,
    worker_probe_storage_visibility,
)


def _write_and_receipt(
    coord: CheckpointCoordinator,
    plan,
    staging_dir: str,
    role: str,
    rank: int,
    relpath: str,
    payload: bytes,
) -> WorkerSaveReceipt:
    abs_path = os.path.join(staging_dir, relpath)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, "wb") as f:
        f.write(payload)
        f.flush()
    fsync_file(abs_path)
    art = compute_file_artifact(abs_path, staging_dir)
    return WorkerSaveReceipt(
        run_id=plan.run_id,
        attempt_id=plan.attempt_id,
        global_step=plan.global_step,
        role=role,
        rank=rank,
        world_size=1,
        storage_domain=plan.storage_domain,
        stage=SaveStage.PERSISTED,
        files=(art,),
        persisted_ts_ns=time.monotonic_ns(),
    )


def _hold_lock_subprocess(root_path: str, ready_conn, release_conn):
    coord = CheckpointCoordinator(root_path, run_id="holder_proc", max_ckpt_to_keep=1)
    ready_conn.send("LOCKED")
    release_conn.recv()
    coord.close()


def _stage_and_wait_for_sigkill(root_path: str, ready_conn):
    """Real subprocess commits step 1, starts staging step 2, then blocks on pipe for SIGKILL."""
    coord = CheckpointCoordinator(root_path, run_id="killed_proc", max_ckpt_to_keep=1)
    participants = (
        ParticipantPlan(role="actor", rank=0, world_size=1, backend="fsdp2_pt", saved_contents=("model",)),
        ParticipantPlan(role="critic", rank=0, world_size=1, backend="fsdp2_pt", saved_contents=("model",)),
        ParticipantPlan(role="driver", rank=0, world_size=1, backend="driver_pt", saved_contents=("dataloader",)),
    )
    plan1, stg1 = coord.create_attempt(1, participants)
    coord.record_receipt(_write_and_receipt(coord, plan1, stg1, "actor", 0, "actor/model.pt", b"actor_s1"))
    coord.record_receipt(_write_and_receipt(coord, plan1, stg1, "critic", 0, "critic/model.pt", b"critic_s1"))
    stage = coord.record_receipt(_write_and_receipt(coord, plan1, stg1, "driver", 0, "data.pt", b"data_s1"))
    assert stage == SaveStage.COMMITTED

    # Start step 2: actor finishes persistence into .staging, critic has NOT finished yet.
    plan2, stg2 = coord.create_attempt(2, participants)
    coord.record_receipt(_write_and_receipt(coord, plan2, stg2, "actor", 0, "actor/model.pt", b"actor_s2_partial"))
    ready_conn.send(("READY_FOR_KILL", plan2.attempt_id))
    # Block deterministically until killed via SIGKILL
    while True:
        time.sleep(10)


def test_immutable_protocol_dataclasses():
    rec = WorkerSaveReceipt(
        run_id="r1",
        attempt_id="a1",
        global_step=1,
        role="actor",
        rank=0,
        world_size=1,
        storage_domain="local",
        stage=SaveStage.SOURCE_FROZEN,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        rec.stage = SaveStage.PERSISTED  # type: ignore[misc]


def test_numeric_step_9_vs_10_and_stale_tracker_repair(tmp_path):
    root = str(tmp_path)
    p = (ParticipantPlan(role="actor", rank=0, world_size=1, backend="fsdp2_pt", saved_contents=("model",)),)
    with CheckpointCoordinator(root, run_id="r_num", max_ckpt_to_keep=5) as coord:
        for step in (9, 10):
            plan, stg = coord.create_attempt(step, p)
            rec = _write_and_receipt(coord, plan, stg, "actor", 0, "actor/m.pt", f"s{step}".encode())
            st = coord.record_receipt(rec)
            assert st == SaveStage.COMMITTED

    # Force valid stale tracker pointing to 9 (simulating crash between rename and tracker update)
    tracker = os.path.join(root, "latest_checkpointed_iteration.txt")
    with open(tracker, "w", encoding="utf-8") as f:
        f.write("9")

    selected = find_latest_ckpt_path(root)
    assert selected == os.path.join(root, "global_step_10")
    with open(tracker, encoding="utf-8") as f:
        assert f.read().strip() == "10"

    # Truncated/corrupted tracker must also recover cleanly to 10
    with open(tracker, "w", encoding="utf-8") as f:
        f.write("")
    assert find_latest_ckpt_path(root) == os.path.join(root, "global_step_10")

    with open(tracker, "w", encoding="utf-8") as f:
        f.write("CORRUPT_DATA")
    assert find_latest_ckpt_path(root) == os.path.join(root, "global_step_10")


def test_same_step_dual_attempt_refuses_overwrite(tmp_path):
    root = str(tmp_path)
    p = (ParticipantPlan(role="actor", rank=0, world_size=1, backend="fsdp2_pt", saved_contents=("model",)),)
    with CheckpointCoordinator(
        root, run_id="r_dual", max_ckpt_to_keep=2, async_error_policy="log_and_keep_last"
    ) as coord:
        plan_a, stg_a = coord.create_attempt(5, p, attempt_id="step_5_attemptA")
        plan_b, stg_b = coord.create_attempt(5, p, attempt_id="step_5_attemptB")

        # Attempt B persists and commits first
        st_b = coord.record_receipt(_write_and_receipt(coord, plan_b, stg_b, "actor", 0, "actor/m.pt", b"WINNER_B"))
        assert st_b == SaveStage.COMMITTED

        # Late attempt A finishes writing to its private staging dir and tries to commit
        st_a = coord.record_receipt(_write_and_receipt(coord, plan_a, stg_a, "actor", 0, "actor/m.pt", b"LATE_A"))
        assert st_a == SaveStage.FAILED
        errors = coord.check_errors()
        assert len(errors) == 1
        assert "Refusing to overwrite" in str(errors[0])

    # Verify committed global_step_5 is byte-identical to WINNER_B
    with open(os.path.join(root, "global_step_5", "actor", "m.pt"), "rb") as f:
        assert f.read() == b"WINNER_B"


def test_keep_1_sigkill_preserves_prior_epoch_and_cleans_staging(tmp_path):
    root = str(tmp_path)
    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    proc = ctx.Process(target=_stage_and_wait_for_sigkill, args=(root, child_conn))
    proc.start()
    try:
        msg, attempt2_id = parent_conn.recv()
        assert msg == "READY_FOR_KILL"
        os.kill(proc.pid, signal.SIGKILL)
        proc.join(timeout=10)
        assert proc.exitcode == -signal.SIGKILL
    finally:
        if proc.is_alive():
            os.kill(proc.pid, signal.SIGKILL)
            proc.join(timeout=5)

    # Prior epoch step 1 must be 100% intact across all roles, and step 2 must NOT exist
    assert os.path.isdir(os.path.join(root, "global_step_1"))
    assert not os.path.exists(os.path.join(root, "global_step_2"))
    assert find_latest_ckpt_path(root) == os.path.join(root, "global_step_1")
    with open(os.path.join(root, "global_step_1", "actor", "model.pt"), "rb") as f:
        assert f.read() == b"actor_s1"
    with open(os.path.join(root, "global_step_1", "critic", "model.pt"), "rb") as f:
        assert f.read() == b"critic_s1"
    with open(os.path.join(root, "global_step_1", "data.pt"), "rb") as f:
        assert f.read() == b"data_s1"

    # Fresh coordinator acquires lock, rebuilds frontier=1, and cleans orphaned .staging/<attempt2_id>
    with CheckpointCoordinator(root, run_id="fresh_proc", max_ckpt_to_keep=1) as coord2:
        assert coord2.committed_frontier_step == 1
        assert not os.path.exists(os.path.join(root, ".staging", attempt2_id))


def test_staging_remnant_coexists_with_legacy_checkpoint(tmp_path):
    root = str(tmp_path)
    # Create historical legacy checkpoint at step 3 (no COMMIT.json)
    os.makedirs(os.path.join(root, "global_step_3", "actor"))
    with open(os.path.join(root, "global_step_3", "actor", "model.pt"), "wb") as f:
        f.write(b"legacy_3")
    with open(os.path.join(root, "latest_checkpointed_iteration.txt"), "w", encoding="utf-8") as f:
        f.write("3")

    # Create un-committed new-protocol staging remnant for step 4
    os.makedirs(os.path.join(root, ".staging", "step_4_crashed", "actor"))
    with open(os.path.join(root, ".staging", "step_4_crashed", "actor", "model.pt"), "wb") as f:
        f.write(b"partial_4")

    # Discovery must ignore .staging and safely fall back to legacy global_step_3
    assert find_latest_ckpt_path(root) == os.path.join(root, "global_step_3")

    with CheckpointCoordinator(root, run_id="takeover", max_ckpt_to_keep=1) as coord:
        assert 3 in coord.legacy_steps
        assert coord.committed_frontier_step == -1
        # Even if step 4 fails before commit, legacy step 3 remains recoverable
        p = (ParticipantPlan(role="actor", rank=0, world_size=1, backend="fsdp2_pt", saved_contents=("model",)),)
        plan4, _ = coord.create_attempt(4, p)
        coord.record_receipt(
            WorkerSaveReceipt(
                run_id=plan4.run_id,
                attempt_id=plan4.attempt_id,
                global_step=4,
                role="actor",
                rank=0,
                world_size=1,
                storage_domain="local",
                stage=SaveStage.FAILED,
                error_type="OSError",
                error_message="disk full",
                failed_stage="persist",
            )
        )
        assert find_latest_ckpt_path(root) == os.path.join(root, "global_step_3")


def test_single_writer_lock_blocks_second_process(tmp_path):
    root = str(tmp_path)
    ctx = multiprocessing.get_context("spawn")
    r_parent, r_child = ctx.Pipe()
    rel_parent, rel_child = ctx.Pipe()
    proc = ctx.Process(target=_hold_lock_subprocess, args=(root, r_child, rel_child))
    proc.start()
    try:
        assert r_parent.recv() == "LOCKED"
        with pytest.raises(CheckpointLockError):
            CheckpointCoordinator(root, run_id="second_proc")
        rel_parent.send("RELEASE")
        proc.join(timeout=10)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            os.kill(proc.pid, signal.SIGKILL)
            proc.join(timeout=5)

    # After first process releases lock, second acquires cleanly
    with CheckpointCoordinator(root, run_id="second_proc_ok") as coord:
        assert coord.run_id == "second_proc_ok"


def test_bidirectional_storage_visibility_probe(tmp_path):
    shared_root = str(tmp_path / "shared")
    unshared_worker_root = str(tmp_path / "worker_local")
    os.makedirs(shared_root)
    os.makedirs(unshared_worker_root)

    # Shared POSIX root passes
    def shared_workers(root, rel, tok):
        return [worker_probe_storage_visibility(root, rel, tok, f"rank_{r}") for r in range(2)]

    verify_bidirectional_storage_visibility(shared_root, shared_workers)

    # Unshared local NVMe (worker sees different directory) fails fast
    def unshared_workers(root, rel, tok):
        return [
            worker_probe_storage_visibility(root, rel, tok, "rank_0"),
            worker_probe_storage_visibility(unshared_worker_root, rel, tok, "rank_1"),
        ]

    with pytest.raises(StorageVisibilityError):
        verify_bidirectional_storage_visibility(shared_root, unshared_workers)


def test_symmetric_retention_and_remote_pin_gc(tmp_path):
    with pytest.raises(ValueError, match="symmetric"):
        validate_symmetric_retention(True, 2, 1)
    assert validate_symmetric_retention(True, 2, 2) == 2
    assert validate_symmetric_retention(False, 1, None) == 1

    root = str(tmp_path)
    p = (ParticipantPlan(role="actor", rank=0, world_size=1, backend="fsdp2_pt", saved_contents=("model",)),)
    with CheckpointCoordinator(root, run_id="r_pin", max_ckpt_to_keep=1) as coord:
        plan1, stg1 = coord.create_attempt(1, p)
        rec1 = _write_and_receipt(coord, plan1, stg1, "actor", 0, "actor/m.pt", b"s1")
        assert coord.record_receipt(rec1) == SaveStage.COMMITTED

        # Pin step 1 for remote upload before committing step 2
        coord.pin_for_remote_upload(1)
        plan2, stg2 = coord.create_attempt(2, p)
        rec2 = _write_and_receipt(coord, plan2, stg2, "actor", 0, "actor/m.pt", b"s2")
        assert coord.record_receipt(rec2) == SaveStage.COMMITTED

        # Step 1 MUST remain protected while remote upload is in flight
        assert os.path.isdir(os.path.join(root, "global_step_1"))
        assert os.path.isdir(os.path.join(root, "global_step_2"))

        # Even if remote upload fails, local frontier stays at 2, and unpinning allows GC to retire step 1
        coord.complete_remote_upload(1, success=False, error_message="network timeout")
        assert coord.committed_frontier_step == 2
        assert coord.remote_frontier_step == -1
        assert 1 in coord.remote_failed_steps
        assert not os.path.exists(os.path.join(root, "global_step_1"))
        assert os.path.isdir(os.path.join(root, "global_step_2"))
