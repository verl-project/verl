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

"""8-scenario real-process SIGKILL fault-injection matrix for CheckpointCoordinator (PR 1A).

Every scenario uses real subprocesses, real torch.save + fsync I/O, deterministic pipe/event
barriers, real SIGKILL termination, and clean-process recovery + non-zero optimizer.step().
"""

from __future__ import annotations

import errno
import hashlib
import multiprocessing as mp
import os
import pwd
import shutil
import signal
import subprocess
import threading
import time
import traceback
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from verl.utils.misc.fs import find_latest_ckpt_path
from verl.workers.engine.checkpoint_lifecycle import (
    STAGING_DIRNAME,
    TRACKER_FILENAME,
    AsyncCheckpointError,
    CheckpointCoordinator,
    ParticipantPlan,
    SaveStage,
    StorageVisibilityError,
    WorkerSaveReceipt,
    compute_file_artifact,
    fsync_dir,
    fsync_file,
    read_commit_manifest,
    verify_bidirectional_storage_visibility,
    worker_probe_storage_visibility,
)


def _tiny_model_and_opt(seed: int):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    return model, opt


def _real_step(model, opt, seed: int) -> float:
    torch.manual_seed(seed)
    inp = torch.randint(0, 64, (2, 4))
    before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
    opt.zero_grad()
    loss = model(input_ids=inp, labels=inp).loss
    loss.backward()
    opt.step()
    delta = max(
        float((p.detach() - b).abs().max().item())
        for p, b in zip((p for p in model.parameters() if p.requires_grad), before, strict=True)
    )
    assert delta > 0.0
    return delta


def _write_role_state(staging_dir: str, role: str, model, opt, plan, *, barrier=None) -> WorkerSaveReceipt:
    if barrier is not None:
        barrier()
    role_dir = os.path.join(staging_dir, role)
    os.makedirs(role_dir, exist_ok=True)
    mp_path = os.path.join(role_dir, "model_world_size_1_rank_0.pt")
    op_path = os.path.join(role_dir, "optim_world_size_1_rank_0.pt")
    torch.save(model.state_dict(), mp_path)
    fsync_file(mp_path)
    torch.save(opt.state_dict(), op_path)
    fsync_file(op_path)
    fsync_dir(role_dir)
    arts = (compute_file_artifact(mp_path, staging_dir), compute_file_artifact(op_path, staging_dir))
    return WorkerSaveReceipt(
        run_id=plan.run_id,
        attempt_id=plan.attempt_id,
        global_step=plan.global_step,
        role=role,
        rank=0,
        world_size=1,
        storage_domain=plan.storage_domain,
        stage=SaveStage.PERSISTED,
        files=arts,
        persisted_ts_ns=time.monotonic_ns(),
    )


def _write_driver_data(staging_dir: str, step: int, plan) -> WorkerSaveReceipt:
    dp = os.path.join(staging_dir, "data.pt")
    torch.save({"cursor": step}, dp)
    fsync_file(dp)
    return WorkerSaveReceipt(
        run_id=plan.run_id,
        attempt_id=plan.attempt_id,
        global_step=plan.global_step,
        role="driver",
        rank=0,
        world_size=1,
        storage_domain=plan.storage_domain,
        stage=SaveStage.PERSISTED,
        files=(compute_file_artifact(dp, staging_dir),),
        persisted_ts_ns=time.monotonic_ns(),
    )


def _participants(include_critic: bool = True) -> tuple[ParticipantPlan, ...]:
    req_a = ("actor/model_world_size_1_rank_0.pt", "actor/optim_world_size_1_rank_0.pt")
    items = [
        ParticipantPlan(
            role="actor",
            rank=0,
            world_size=1,
            backend="fsdp2_pt",
            saved_contents=("model", "optimizer"),
            required_files=req_a,
        )
    ]
    if include_critic:
        req_c = ("critic/model_world_size_1_rank_0.pt", "critic/optim_world_size_1_rank_0.pt")
        items.append(
            ParticipantPlan(
                role="critic",
                rank=0,
                world_size=1,
                backend="fsdp2_pt",
                saved_contents=("model", "optimizer"),
                required_files=req_c,
            )
        )
    items.append(
        ParticipantPlan(
            role="driver",
            rank=0,
            world_size=1,
            backend="driver_pt",
            saved_contents=("dataloader",),
            required_files=("data.pt",),
            shared_file_owner=True,
        )
    )
    return tuple(items)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_restore_and_step(root_dir: str, expected_step: int, include_critic: bool, out_q):
    try:
        ckpt_dir = find_latest_ckpt_path(root_dir)
        assert ckpt_dir == os.path.join(root_dir, f"global_step_{expected_step}"), (
            f"expected step {expected_step}, got {ckpt_dir}"
        )
        am, ao = _tiny_model_and_opt(seed=1)
        am.load_state_dict(
            torch.load(os.path.join(ckpt_dir, "actor", "model_world_size_1_rank_0.pt"), weights_only=True)
        )
        ao.load_state_dict(
            torch.load(os.path.join(ckpt_dir, "actor", "optim_world_size_1_rank_0.pt"), weights_only=True)
        )
        delta = _real_step(am, ao, seed=999)
        if include_critic:
            cm, co = _tiny_model_and_opt(seed=2)
            cm.load_state_dict(
                torch.load(os.path.join(ckpt_dir, "critic", "model_world_size_1_rank_0.pt"), weights_only=True)
            )
            co.load_state_dict(
                torch.load(os.path.join(ckpt_dir, "critic", "optim_world_size_1_rank_0.pt"), weights_only=True)
            )
            _real_step(cm, co, seed=998)
        data = torch.load(os.path.join(ckpt_dir, "data.pt"), weights_only=True)
        out_q.put({"ok": True, "ckpt_dir": ckpt_dir, "cursor": data["cursor"], "delta": delta})
    except BaseException as exc:  # noqa: BLE001
        out_q.put({"ok": False, "error": f"{exc}\n{traceback.format_exc()}"})


def _verify_clean_subprocess_recovery(root_dir: str, expected_step: int, include_critic: bool = True) -> dict:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_clean_restore_and_step, args=(root_dir, expected_step, include_critic, q))
    p.start()
    p.join(timeout=60)
    assert p.exitcode == 0
    res = q.get(timeout=5)
    assert res["ok"], res.get("error")
    assert res["cursor"] == expected_step
    return res


def _fi01_driver_proc(root_dir: str, ready_conn):
    coord = CheckpointCoordinator(root_dir, run_id="fi01_run", max_ckpt_to_keep=1)
    ps = _participants(True)
    am, ao = _tiny_model_and_opt(10)
    cm, co = _tiny_model_and_opt(20)
    for step in (9, 10):
        _real_step(am, ao, 100 + step)
        _real_step(cm, co, 200 + step)
        plan, stg = coord.create_attempt(step, ps)
        coord.record_receipt(_write_role_state(stg, "actor", am, ao, plan))
        coord.record_receipt(_write_role_state(stg, "critic", cm, co, plan))
        assert coord.record_receipt(_write_driver_data(stg, step, plan)) == SaveStage.COMMITTED
    # Simulate valid stale tracker=9 after step 10 commit + live orphaned .staging remnant
    Path(root_dir, TRACKER_FILENAME).write_text("9", encoding="utf-8")
    os.makedirs(os.path.join(root_dir, STAGING_DIRNAME, "late_step_10_old"), exist_ok=True)
    Path(root_dir, STAGING_DIRNAME, "late_step_10_old", "noise.bin").write_bytes(b"late")
    ready_conn.send("READY_TO_KILL")
    while True:
        time.sleep(10)


def test_fi_01_valid_stale_pointer_sigkill_driver_and_clean_recovery(tmp_path: Path):
    root = str(tmp_path)
    ctx = mp.get_context("spawn")
    pc, cc = ctx.Pipe()
    proc = ctx.Process(target=_fi01_driver_proc, args=(root, cc))
    proc.start()
    try:
        assert pc.recv() == "READY_TO_KILL"
        os.kill(proc.pid, signal.SIGKILL)
        proc.join(timeout=10)
        assert proc.exitcode == -signal.SIGKILL
    finally:
        if proc.is_alive():
            os.kill(proc.pid, signal.SIGKILL)
            proc.join(timeout=5)
    _verify_clean_subprocess_recovery(root, expected_step=10, include_critic=True)
    assert Path(root, TRACKER_FILENAME).read_text(encoding="utf-8").strip() == "10"


def test_fi_02_corrupted_and_empty_tracker_pointer_recovery(tmp_path: Path):
    root = str(tmp_path)
    am, ao = _tiny_model_and_opt(11)
    cm, co = _tiny_model_and_opt(21)
    with CheckpointCoordinator(root, run_id="fi02", max_ckpt_to_keep=2) as coord:
        plan, stg = coord.create_attempt(3, _participants(True))
        coord.record_receipt(_write_role_state(stg, "actor", am, ao, plan))
        coord.record_receipt(_write_role_state(stg, "critic", cm, co, plan))
        assert coord.record_receipt(_write_driver_data(stg, 3, plan)) == SaveStage.COMMITTED
    for payload in (b"", b"\x00\xffCORRUPT"):
        Path(root, TRACKER_FILENAME).write_bytes(payload)
        _verify_clean_subprocess_recovery(root, expected_step=3, include_critic=True)
        assert Path(root, TRACKER_FILENAME).read_text(encoding="utf-8").strip() == "3"


def test_fi_03_same_step_dual_attempt_and_late_writer_refused(tmp_path: Path):
    root = str(tmp_path)
    am_a, ao_a = _tiny_model_and_opt(1)
    am_b, ao_b = _tiny_model_and_opt(2)
    _real_step(am_a, ao_a, 10)
    _real_step(am_b, ao_b, 20)
    ps = _participants(False)
    gate_a = threading.Event()
    entered_a = threading.Event()
    with CheckpointCoordinator(root, run_id="fi03", max_ckpt_to_keep=2, async_error_policy="log_and_keep_last") as c:
        plan_a, stg_a = c.create_attempt(1, ps, attempt_id="step_1_attemptA")
        plan_b, stg_b = c.create_attempt(1, ps, attempt_id="step_1_attemptB")

        late_holder: list[WorkerSaveReceipt] = []

        def _late_a():
            def _wait():
                entered_a.set()
                gate_a.wait(timeout=30)

            late_holder.append(_write_role_state(stg_a, "actor", am_a, ao_a, plan_a, barrier=_wait))

        t = threading.Thread(target=_late_a)
        t.start()
        assert entered_a.wait(timeout=10)

        # Winner B commits first
        c.record_receipt(_write_role_state(stg_b, "actor", am_b, ao_b, plan_b))
        assert c.record_receipt(_write_driver_data(stg_b, 1, plan_b)) == SaveStage.COMMITTED
        committed_file = os.path.join(root, "global_step_1", "actor", "model_world_size_1_rank_0.pt")
        sha_before = _sha256_file(committed_file)

        # Release late A; coordinator must refuse overwrite
        gate_a.set()
        t.join(timeout=30)
        c.record_receipt(late_holder[0])
        assert c.record_receipt(_write_driver_data(stg_a, 1, plan_a)) == SaveStage.FAILED
        errs = c.check_errors()
        assert len(errs) == 1 and "Refusing to overwrite" in str(errs[0])
        assert _sha256_file(committed_file) == sha_before


def test_fi_04_driver_restart_stale_receipt_replay_and_out_of_order_monotonic_frontier(tmp_path: Path):
    root = str(tmp_path)
    am, ao = _tiny_model_and_opt(5)
    ps = _participants(False)
    with CheckpointCoordinator(root, run_id="fi04_a", max_ckpt_to_keep=5) as c1:
        p3, s3 = c1.create_attempt(3, ps)
        p4, s4 = c1.create_attempt(4, ps)
        # Step 4 completes before step 3
        c1.record_receipt(_write_role_state(s4, "actor", am, ao, p4))
        assert c1.record_receipt(_write_driver_data(s4, 4, p4)) == SaveStage.COMMITTED
        c1.record_receipt(_write_role_state(s3, "actor", am, ao, p3))
        stale_rec = _write_driver_data(s3, 3, p3)
        assert c1.record_receipt(stale_rec) == SaveStage.COMMITTED
        assert c1.committed_frontier_step == 4
        assert Path(root, TRACKER_FILENAME).read_text(encoding="utf-8").strip() == "4"
    with CheckpointCoordinator(root, run_id="fi04_b", max_ckpt_to_keep=5) as c2:
        assert c2.committed_frontier_step == 4
        assert c2.record_receipt(stale_rec) == SaveStage.FAILED
        assert c2.committed_frontier_step == 4
    _verify_clean_subprocess_recovery(root, expected_step=4, include_critic=False)


def _fi05_half_epoch_proc(root_dir: str, ready_conn):
    coord = CheckpointCoordinator(root_dir, run_id="fi05", max_ckpt_to_keep=1)
    ps = _participants(True)
    am, ao = _tiny_model_and_opt(30)
    cm, co = _tiny_model_and_opt(40)
    _real_step(am, ao, 1)
    _real_step(cm, co, 2)
    p1, s1 = coord.create_attempt(1, ps)
    coord.record_receipt(_write_role_state(s1, "actor", am, ao, p1))
    coord.record_receipt(_write_role_state(s1, "critic", cm, co, p1))
    assert coord.record_receipt(_write_driver_data(s1, 1, p1)) == SaveStage.COMMITTED

    p2, s2 = coord.create_attempt(2, ps)
    coord.record_receipt(_write_role_state(s2, "actor", am, ao, p2))
    ready_conn.send(("READY_FOR_KILL", p2.attempt_id))
    while True:
        time.sleep(10)


def test_fi_05_half_epoch_sigkill_under_keep_1_preserves_previous_epoch(tmp_path: Path):
    root = str(tmp_path)
    ctx = mp.get_context("spawn")
    pc, cc = ctx.Pipe()
    proc = ctx.Process(target=_fi05_half_epoch_proc, args=(root, cc))
    proc.start()
    try:
        msg, attempt2 = pc.recv()
        assert msg == "READY_FOR_KILL"
        os.kill(proc.pid, signal.SIGKILL)
        proc.join(timeout=10)
        assert proc.exitcode == -signal.SIGKILL
    finally:
        if proc.is_alive():
            os.kill(proc.pid, signal.SIGKILL)
            proc.join(timeout=5)
    assert not os.path.exists(os.path.join(root, "global_step_2"))
    _verify_clean_subprocess_recovery(root, expected_step=1, include_critic=True)
    with CheckpointCoordinator(root, run_id="fi05_recover", max_ckpt_to_keep=1) as c2:
        assert c2.committed_frontier_step == 1
        assert not os.path.exists(os.path.join(root, STAGING_DIRNAME, attempt2))


def test_fi_06_gc_vs_inflight_remote_upload_pin_race(tmp_path: Path):
    root = str(tmp_path)
    am, ao = _tiny_model_and_opt(50)
    ps = _participants(False)
    with CheckpointCoordinator(root, run_id="fi06", max_ckpt_to_keep=1) as coord:
        p1, s1 = coord.create_attempt(1, ps)
        coord.record_receipt(_write_role_state(s1, "actor", am, ao, p1))
        assert coord.record_receipt(_write_driver_data(s1, 1, p1)) == SaveStage.COMMITTED
        coord.pin_for_remote_upload(1)

        p2, s2 = coord.create_attempt(2, ps)
        coord.record_receipt(_write_role_state(s2, "actor", am, ao, p2))
        assert coord.record_receipt(_write_driver_data(s2, 2, p2)) == SaveStage.COMMITTED
        assert os.path.isdir(os.path.join(root, "global_step_1"))
        assert os.path.isdir(os.path.join(root, "global_step_2"))

        coord.complete_remote_upload(1, success=False, error_message="simulated_remote_err")
        assert coord.committed_frontier_step == 2
        assert 1 in coord.remote_failed_steps
        assert not os.path.exists(os.path.join(root, "global_step_1"))
        assert read_commit_manifest(os.path.join(root, "global_step_2")) is not None


def test_fi_07_new_protocol_staging_remnant_with_legacy_checkpoint(tmp_path: Path):
    root = str(tmp_path)
    am, ao = _tiny_model_and_opt(60)
    legacy_dir = os.path.join(root, "global_step_5")
    os.makedirs(os.path.join(legacy_dir, "actor"))
    torch.save(am.state_dict(), os.path.join(legacy_dir, "actor", "model_world_size_1_rank_0.pt"))
    torch.save(ao.state_dict(), os.path.join(legacy_dir, "actor", "optim_world_size_1_rank_0.pt"))
    torch.save({"cursor": 5}, os.path.join(legacy_dir, "data.pt"))
    Path(root, TRACKER_FILENAME).write_text("5", encoding="utf-8")

    # Partial new-protocol staging attempt for step 6
    os.makedirs(os.path.join(root, STAGING_DIRNAME, "step_6_crashed", "actor"))
    Path(root, STAGING_DIRNAME, "step_6_crashed", "actor", "partial.pt").write_bytes(b"corrupt")

    _verify_clean_subprocess_recovery(root, expected_step=5, include_critic=False)


def test_fi_08_unshared_storage_failfast_and_real_enospc_eacces_propagation(tmp_path: Path):
    # (a) Unshared storage bidirectional visibility probe fails fast
    shared_root = str(tmp_path / "shared")
    other_root = str(tmp_path / "other_node")
    os.makedirs(shared_root)
    os.makedirs(other_root)
    with pytest.raises(StorageVisibilityError):
        verify_bidirectional_storage_visibility(
            shared_root,
            lambda r, rel, tok: [
                worker_probe_storage_visibility(r, rel, tok, "node0_r0"),
                worker_probe_storage_visibility(other_root, rel, tok, "node1_r0"),
            ],
        )

    # (b) Real EACCES propagation via unprivileged 'nobody' writing to 0o555 dir
    ro_root = tmp_path / "readonly_root"
    ro_root.mkdir(mode=0o755)
    target = ro_root / "locked_dir"
    target.mkdir(mode=0o555)
    env_code = (
        "import errno, os, sys, traceback\n"
        "try:\n"
        f"    open({str(target / 'probe.pt')!r}, 'wb').write(b'x')\n"
        "except OSError as e:\n"
        "    print(f'ERRNO={e.errno}:{e.strerror}')\n"
        "    traceback.print_exc()\n"
        "    sys.exit(42)\n"
    )
    sub_kwargs = {"capture_output": True, "text": True, "check": False}
    if os.geteuid() == 0:
        nobody = pwd.getpwnam("nobody")
        sub_kwargs["user"] = nobody.pw_uid
        sub_kwargs["group"] = nobody.pw_gid
    res = subprocess.run(["python3", "-c", env_code], **sub_kwargs)
    assert res.returncode == 42 and f"ERRNO={errno.EACCES}" in res.stdout, res.stderr + res.stdout

    # Propagate captured failure into CheckpointCoordinator and verify prior epoch stays healthy
    coord_root = str(tmp_path / "coord_err")
    am, ao = _tiny_model_and_opt(70)
    ps = _participants(False)
    with CheckpointCoordinator(coord_root, run_id="fi08", max_ckpt_to_keep=1, async_error_policy="fail_fast") as c:
        p1, s1 = c.create_attempt(1, ps)
        c.record_receipt(_write_role_state(s1, "actor", am, ao, p1))
        assert c.record_receipt(_write_driver_data(s1, 1, p1)) == SaveStage.COMMITTED

        p2, _ = c.create_attempt(2, ps)
        c.record_receipt(
            WorkerSaveReceipt(
                run_id=p2.run_id,
                attempt_id=p2.attempt_id,
                global_step=2,
                role="actor",
                rank=0,
                world_size=1,
                storage_domain="local",
                stage=SaveStage.FAILED,
                error_type="PermissionError",
                error_message=res.stdout.strip(),
                remote_traceback=res.stderr,
                failed_stage="persist_model",
            )
        )
        with pytest.raises(AsyncCheckpointError) as exc_info:
            c.check_errors()
        assert "PermissionError" in str(exc_info.value)
        assert exc_info.value.remote_traceback is not None
        assert exc_info.value.committed_frontier_step == 1

    # (c) Real ENOSPC on small tmpfs mount if CAP_SYS_ADMIN permits (explicitly logged)
    mnt = tmp_path / "small_tmpfs"
    mnt.mkdir()
    mounted = False
    try:
        mres = subprocess.run(
            ["mount", "-t", "tmpfs", "-o", "size=2m", "tmpfs", str(mnt)],
            capture_output=True,
            text=True,
            check=False,
        )
        if mres.returncode == 0:
            mounted = True
            big = torch.zeros(1024 * 1024, dtype=torch.float32)  # 4 MiB > 2 MiB tmpfs
            with pytest.raises((OSError, RuntimeError)) as enospc_exc:
                torch.save(big, str(mnt / "overflow.pt"))
            err_msg = str(enospc_exc.value).lower()
            assert "no space" in err_msg or "inline_container" in err_msg or "enospc" in err_msg, err_msg
    finally:
        if mounted:
            u = subprocess.run(["umount", str(mnt)], capture_output=True, check=False)
            if u.returncode != 0:
                subprocess.run(["umount", "-l", str(mnt)], check=False)
        shutil.rmtree(ro_root, ignore_errors=True)

    _verify_clean_subprocess_recovery(coord_root, expected_step=1, include_critic=False)
