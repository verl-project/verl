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
import errno
import json
import multiprocessing
import os
import signal
import time

import pytest

from tests.utils.ckpt._process_utils import receive_ready, run_phase, running_children
from verl.utils.misc.checkpoint_discovery import atomic_write_text
from verl.utils.misc.fs import find_latest_ckpt_path
from verl.workers.engine import checkpoint_lifecycle as lifecycle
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
    with parent_conn, child_conn, running_children(proc):
        child_conn.close()
        msg, attempt2_id = receive_ready(proc, parent_conn)
        assert msg == "READY_FOR_KILL"
        os.kill(proc.pid, signal.SIGKILL)
        proc.join(timeout=10)
        assert proc.exitcode == -signal.SIGKILL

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
    with r_parent, r_child, rel_parent, rel_child, running_children(proc):
        r_child.close()
        rel_child.close()
        assert receive_ready(proc, r_parent) == "LOCKED"
        with pytest.raises(CheckpointLockError):
            CheckpointCoordinator(root, run_id="second_proc")
        rel_parent.send("RELEASE")
        proc.join(timeout=10)
        assert proc.exitcode == 0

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


def _child_before_ready(conn, fail):
    if fail:
        os._exit(7)
    time.sleep(60)


def test_readiness_reports_premature_exit_and_timeout():
    ctx = multiprocessing.get_context("spawn")
    for fail, timeout, reason in ((True, 20, "exitcode=7"), (False, 0.05, "timed out")):
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_child_before_ready, args=(child, fail))
        with parent, child, running_children(proc):
            child.close()
            with pytest.raises(AssertionError, match=reason):
                receive_ready(proc, parent, timeout)
        assert not proc.is_alive()


@pytest.mark.parametrize("fail", [True, False])
def test_failed_phase_reaps_all_children(fail):
    ctx = multiprocessing.get_context("spawn")
    children = [ctx.Process(target=time.sleep, args=(60,)), ctx.Process(target=os._exit, args=(7 if fail else 0,))]
    with pytest.raises(AssertionError, match="exitcode=7" if fail else "timed out"):
        run_phase(children, timeout=20 if fail else 0.1)
    assert all(p.exitcode is not None for p in children)


def _actor_receipt(coord, step):
    actor = ParticipantPlan(role="actor", rank=0, world_size=1, backend="fsdp2_pt", saved_contents=("model",))
    plan, staging = coord.create_attempt(step, (actor,), artifact_kind="partial_state")
    return _write_and_receipt(coord, plan, staging, "actor", 0, "actor/model.pt", b"weights")


def test_atomic_write_retries_partial_utf8_and_cleans_up_on_error(tmp_path, monkeypatch):
    target = tmp_path / "metadata"
    write = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: write(fd, data[:1]))
    atomic_write_text(str(target), "step-\u03b1")
    assert target.read_text() == "step-\u03b1"
    monkeypatch.setattr(os, "write", lambda fd, data: 0)
    with pytest.raises(OSError, match="no progress"):
        atomic_write_text(str(target), "truncated")
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_text() == "step-\u03b1"


@pytest.mark.parametrize("failure", ["short_write", "fsync_root"])
def test_failed_publication_preserves_previous_epoch(tmp_path, monkeypatch, failure):
    root = str(tmp_path)
    with CheckpointCoordinator(root, max_ckpt_to_keep=1, async_error_policy="log_and_keep_last") as coord:
        assert coord.record_receipt(_actor_receipt(coord, 1)) == SaveStage.COMMITTED
        receipt = _actor_receipt(coord, 2)
        if failure == "short_write":
            write = os.write

            def short_write(fd, data):
                if os.lseek(fd, 0, os.SEEK_CUR):
                    raise OSError(errno.ENOSPC, "disk full")
                return write(fd, data[:128])

            monkeypatch.setattr(os, "write", short_write)
        else:
            fsync = lifecycle.fsync_dir

            def fail_root(path):
                if path == root:
                    raise OSError(errno.EIO, "root fsync failed")
                fsync(path)

            monkeypatch.setattr(lifecycle, "fsync_dir", fail_root)

        assert coord.record_receipt(receipt) == SaveStage.FAILED
        (error,) = coord.check_errors()
        assert error.failed_stage == ("commit_manifest" if failure == "short_write" else "fsync_root")
        assert coord.committed_frontier_step == 1
        assert coord.run_gc() == []
        assert (tmp_path / "global_step_1/actor/model.pt").read_bytes() == b"weights"
        assert (tmp_path / lifecycle.TRACKER_FILENAME).read_text() == "1"
        assert not list((tmp_path / ".staging").iterdir())
        if failure == "short_write":
            assert not (tmp_path / "global_step_2").exists()


@pytest.mark.parametrize("retry", ["gc", "publish"])
def test_renamed_epoch_rejoins_retention_after_root_fsync(tmp_path, monkeypatch, retry):
    root = str(tmp_path)
    with CheckpointCoordinator(root, max_ckpt_to_keep=1, async_error_policy="log_and_keep_last") as coord:
        assert coord.record_receipt(_actor_receipt(coord, 1)) == SaveStage.COMMITTED
        receipt = _actor_receipt(coord, 2)
        fsync = lifecycle.fsync_dir

        def fail_root(path):
            if path == root:
                raise OSError(errno.EIO, "root fsync failed")
            fsync(path)

        with monkeypatch.context() as patch:
            patch.setattr(lifecycle, "fsync_dir", fail_root)
            assert coord.record_receipt(receipt) == SaveStage.FAILED
            assert coord.check_errors()[0].failed_stage == "fsync_root"
            assert coord.run_gc() == []
            assert coord.committed_frontier_step == 1
            assert (tmp_path / "global_step_1").is_dir()
            assert (tmp_path / "global_step_2/actor/model.pt").read_bytes() == b"weights"

        if retry == "gc":
            assert coord.run_gc() == [1]
            latest = 2
        else:
            assert coord.record_receipt(_actor_receipt(coord, 3)) == SaveStage.COMMITTED
            latest = 3
        assert coord.attempts[receipt.attempt_id].stage == SaveStage.COMMITTED
        assert list(coord.committed_steps) == [latest]
        assert list(tmp_path.glob("global_step_*")) == [tmp_path / f"global_step_{latest}"]
        assert (tmp_path / lifecycle.TRACKER_FILENAME).read_text() == str(latest)
        assert coord.run_gc() == []
        assert not coord.check_errors()


def test_newer_tracked_legacy_epoch_survives_discovery_and_restart(tmp_path):
    root = str(tmp_path)
    with CheckpointCoordinator(root) as coord:
        assert coord.record_receipt(_actor_receipt(coord, 1)) == SaveStage.COMMITTED
    (tmp_path / "global_step_2").mkdir()
    (tmp_path / "global_step_3").mkdir()  # no completion marker
    tracker = tmp_path / lifecycle.TRACKER_FILENAME
    tracker.write_text("2")
    assert find_latest_ckpt_path(root) == str(tmp_path / "global_step_2")
    with CheckpointCoordinator(root):
        assert tracker.read_text() == "2"
        assert find_latest_ckpt_path(root) == str(tmp_path / "global_step_2")


@pytest.mark.parametrize("rejected", ["corrupt", "step", "kind", "roles", "contents"])
def test_tracker_cannot_bypass_manifest_checks(tmp_path, rejected):
    root = str(tmp_path)
    with CheckpointCoordinator(root) as coord:
        assert coord.record_receipt(_actor_receipt(coord, 1)) == SaveStage.COMMITTED
    manifest = tmp_path / "global_step_1/COMMIT.json"
    if rejected == "corrupt":
        manifest.write_text("{")
    elif rejected == "step":
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), global_step=2)))
    filters = {
        "kind": {"required_artifact_kinds": ("resumable_train",)},
        "roles": {"required_roles": ("actor", "critic", "driver")},
        "contents": {"required_contents": ("model", "optimizer")},
    }
    assert find_latest_ckpt_path(root, **filters.get(rejected, {})) is None


@pytest.mark.parametrize("failure", ["probe", "scan"])
def test_constructor_releases_lock_on_failure(tmp_path, monkeypatch, failure):
    def fail(*args):
        raise OSError("initialization failure")

    with monkeypatch.context() as patch:
        if failure == "probe":
            patch.setattr(lifecycle, "probe_local_posix_root", fail)
        else:
            patch.setattr(CheckpointCoordinator, "_startup_scan_and_cleanup", fail)
        with pytest.raises(OSError, match="initialization failure"):
            CheckpointCoordinator(str(tmp_path))
    with CheckpointCoordinator(str(tmp_path)) as coord:
        assert coord.committed_frontier_step == -1


def test_failed_attempt_waits_for_last_writer_and_retries_gc(tmp_path, monkeypatch):
    participants = tuple(ParticipantPlan(role, 0, 1, "fsdp2_pt", ("model",)) for role in ("actor", "critic"))
    with CheckpointCoordinator(str(tmp_path), async_error_policy="log_and_keep_last") as coord:
        for step in range(3):
            plan, staging = coord.create_attempt(step, participants)
            actor = _write_and_receipt(coord, plan, staging, "actor", 0, "actor/model.pt", b"partial")
            frozen = dataclasses.replace(actor, role="critic", stage=SaveStage.SOURCE_FROZEN, files=())
            coord.record_receipt(frozen)
            failed = dataclasses.replace(actor, stage=SaveStage.FAILED, error_message="failed")
            assert coord.record_receipt(failed) == SaveStage.FAILED
            assert len(coord.check_errors()) == 1
            coord.record_receipt(failed)
            coord.record_receipt(frozen)
            coord.run_gc()
            assert os.path.isdir(staging)
            assert coord.in_flight_attempt_ids() == [plan.attempt_id]
            late = _write_and_receipt(coord, plan, staging, "critic", 0, "critic/model.pt", b"done")
            with monkeypatch.context() as patch:
                if step == 1:

                    def busy(path):
                        raise OSError(errno.EBUSY, "retry later")

                    patch.setattr(lifecycle.shutil, "rmtree", busy)
                assert coord.record_receipt(late) == SaveStage.FAILED
            assert coord.check_errors() == []
            assert coord.in_flight_attempt_ids() == []
            coord.run_gc()
            assert not os.path.exists(staging)
            assert not (tmp_path / f"global_step_{step}").exists()


@pytest.mark.parametrize(
    "files",
    [
        ["config.json", "tokenizer.json"],
        ["config.json", "adapter/adapter_model.safetensors", "adapter/adapter_config.json"],
        ["adapter/model.safetensors", "adapter_model.safetensors"],
        ["model.safetensors.index.json"],
        ["model-00001-of-00002.safetensors"],
        ["other/model.safetensors"],
        [],
    ],
)
def test_megatron_hf_restore_falls_back_from_incomplete_export(tmp_path, files):
    root = str(tmp_path)
    requirements = {"actor": (frozenset({"model", "hf_model"}),)}
    with CheckpointCoordinator(root, max_ckpt_to_keep=2) as coord:
        for step, names in [(1, ["model.safetensors"]), (2, files)]:
            actor = ParticipantPlan(
                role="actor", rank=0, world_size=1, backend="megatron_dist", saved_contents=("hf_model",)
            )
            plan, staging = coord.create_attempt(step, (actor,), artifact_kind="export_only")
            receipt = _write_and_receipt(coord, plan, staging, "actor", 0, "actor/ckpt_contents.json", b"{}")
            hf_files = tuple(
                _write_and_receipt(coord, plan, staging, "actor", 0, f"actor/model/huggingface/{name}", b"{}").files[0]
                for name in names
            )
            assert (
                coord.record_receipt(dataclasses.replace(receipt, files=receipt.files + hf_files))
                == SaveStage.COMMITTED
            )
    assert find_latest_ckpt_path(root, required_contents_by_role=requirements) == str(tmp_path / "global_step_1")
    assert (tmp_path / lifecycle.TRACKER_FILENAME).read_text() == "2"
    assert find_latest_ckpt_path(root) == str(tmp_path / "global_step_2")


def _commit_bridge_export(tmp_path, shards, weight_map):
    with CheckpointCoordinator(str(tmp_path)) as coord:
        actor = ParticipantPlan(role="actor", rank=0, world_size=1, backend="megatron_dist", saved_contents=("model",))
        plan, staging = coord.create_attempt(1, (actor,))
        payloads = {name: b"weights" for name in shards}
        if weight_map is not None:
            payloads["model.safetensors.index.json"] = json.dumps({"weight_map": weight_map}).encode()
        receipts = [
            _write_and_receipt(coord, plan, staging, "actor", 0, f"actor/model/huggingface/{name}", data)
            for name, data in payloads.items()
        ]
        receipt = dataclasses.replace(receipts[0], files=tuple(r.files[0] for r in receipts))
        assert coord.record_receipt(receipt) == SaveStage.COMMITTED


@pytest.mark.parametrize(
    "shards, weight_map, accepted",
    [
        (["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"], None, True),
        (["pytorch_model-00001-of-00001.bin"], None, True),
        (["consolidated.safetensors"], None, True),
        (["encoder.safetensors", "decoder.safetensors"], None, True),
        (["weights-00001-of-00002.safetensors", "weights-00002-of-00002.safetensors"], None, True),
        (["weights-00001-of-00002.safetensors", "decoder.safetensors"], None, False),
        (["weights-00001-of-00002.safetensors", "other-00002-of-00002.safetensors"], None, False),
        (["adapter_model.safetensors"], None, False),
        (["training_args.bin"], None, False),
        (["shard.safetensors"], {"a": "shard.safetensors"}, True),
        (["shard.safetensors"], {"a": "shard.safetensors", "b": "missing.safetensors"}, False),
        (["adapter_model.safetensors"], {"a": "adapter_model.safetensors"}, False),
        (["adapter/model.safetensors"], {"a": "adapter/model.safetensors"}, False),
    ],
)
def test_megatron_hf_alias_requires_complete_shards(tmp_path, shards, weight_map, accepted):
    _commit_bridge_export(tmp_path, shards, weight_map)
    result = find_latest_ckpt_path(
        str(tmp_path), required_contents_by_role={"actor": (frozenset({"model", "hf_model"}),)}
    )
    assert (result is not None) == accepted


@pytest.mark.parametrize("damage", ["missing", "truncated", "missing_index"])
def test_bridge_export_cannot_fall_back_to_surviving_files(tmp_path, damage):
    root = str(tmp_path)
    weights = {"e": "encoder.safetensors", "d": "decoder.safetensors"}
    _commit_bridge_export(tmp_path, weights.values(), weights if damage == "missing_index" else None)
    requirements = {"actor": (frozenset({"model", "hf_model"}),)}
    step = tmp_path / "global_step_1"
    assert find_latest_ckpt_path(root, required_contents_by_role=requirements) == str(step)
    hf = step / "actor/model/huggingface"
    if damage == "missing_index":
        (hf / "model.safetensors.index.json").unlink()
    elif damage == "missing":
        (hf / "encoder.safetensors").unlink()
    else:
        (hf / "encoder.safetensors").write_bytes(b"e")
    assert find_latest_ckpt_path(root, required_contents_by_role=requirements) is None


def test_attempt_cleanup_is_confined_to_private_staging(tmp_path):
    with CheckpointCoordinator(str(tmp_path)) as coord:
        for name in (".", "..", "../global_step_1", str(tmp_path)):
            with pytest.raises(ValueError, match="attempt_id"):
                coord.create_attempt(1, (), attempt_id=name)
        (tmp_path / ".staging/existing").mkdir()
        with pytest.raises(FileExistsError):
            coord.create_attempt(1, (), attempt_id="existing")
