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

"""Two-stage checkpoint lifecycle protocol and Driver-side atomic epoch coordinator."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import logging
import math
import os
import shutil
import socket
import time
import uuid
import zlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from verl.utils.misc.checkpoint_discovery import (  # noqa: F401
    COMMIT_FILENAME,
    LOCK_FILENAME,
    PROTOCOL_VERSION,
    STAGING_DIRNAME,
    STEP_DIR_RE,
    TRACKER_FILENAME,
    TRASH_DIRNAME,
    _manifest_matches_requirements,
    atomic_write_text,
    discover_latest_checkpoint,
    fsync_dir,
    fsync_file,
    fsync_tree,
    read_commit_manifest,
    read_tracker_step,
)

logger = logging.getLogger(__name__)


class SaveStage(str, Enum):
    SOURCE_FROZEN = "SOURCE_FROZEN"
    PERSISTED = "PERSISTED"
    COMMITTED = "COMMITTED"
    FAILED = "FAILED"


class AsyncCheckpointError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        attempt_id: Optional[str] = None,
        global_step: Optional[int] = None,
        role: Optional[str] = None,
        rank: Optional[int] = None,
        failed_stage: Optional[str] = None,
        error_type: Optional[str] = None,
        remote_traceback: Optional[str] = None,
        committed_frontier_step: Optional[int] = None,
    ):
        super().__init__(message)
        self.attempt_id = attempt_id
        self.global_step = global_step
        self.role = role
        self.rank = rank
        self.failed_stage = failed_stage
        self.error_type = error_type
        self.remote_traceback = remote_traceback
        self.committed_frontier_step = committed_frontier_step


class CheckpointLockError(RuntimeError):
    pass


class StorageVisibilityError(RuntimeError):
    pass


@dataclass(frozen=True)
class FileArtifactEntry:
    relpath: str
    size_bytes: int
    checksum_algo: str
    checksum_hex: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "relpath": self.relpath,
            "size_bytes": self.size_bytes,
            "checksum_algo": self.checksum_algo,
            "checksum_hex": self.checksum_hex,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FileArtifactEntry:
        return cls(
            relpath=str(data["relpath"]),
            size_bytes=int(data["size_bytes"]),
            checksum_algo=str(data["checksum_algo"]),
            checksum_hex=str(data["checksum_hex"]),
        )


@dataclass(frozen=True)
class ParticipantPlan:
    role: str
    rank: int
    world_size: int
    backend: str
    saved_contents: tuple[str, ...]
    required_files: tuple[str, ...] = ()
    allow_empty_files: bool = False
    shared_file_owner: bool = False

    def key(self) -> tuple[str, int]:
        return (self.role, self.rank)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "rank": self.rank,
            "world_size": self.world_size,
            "backend": self.backend,
            "saved_contents": list(self.saved_contents),
            "required_files": list(self.required_files),
            "allow_empty_files": self.allow_empty_files,
            "shared_file_owner": self.shared_file_owner,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParticipantPlan:
        return cls(
            role=str(data["role"]),
            rank=int(data["rank"]),
            world_size=int(data["world_size"]),
            backend=str(data["backend"]),
            saved_contents=tuple(str(x) for x in data.get("saved_contents", ())),
            required_files=tuple(str(x) for x in data.get("required_files", ())),
            allow_empty_files=bool(data.get("allow_empty_files", False)),
            shared_file_owner=bool(data.get("shared_file_owner", False)),
        )


@dataclass(frozen=True)
class SavePlan:
    run_id: str
    attempt_id: str
    global_step: int
    storage_domain: str
    artifact_kind: str
    participants: tuple[ParticipantPlan, ...]

    def participant_map(self) -> dict[tuple[str, int], ParticipantPlan]:
        return {p.key(): p for p in self.participants}

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "global_step": self.global_step,
            "storage_domain": self.storage_domain,
            "artifact_kind": self.artifact_kind,
            "participants": [p.to_dict() for p in self.participants],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SavePlan:
        return cls(
            run_id=str(data["run_id"]),
            attempt_id=str(data["attempt_id"]),
            global_step=int(data["global_step"]),
            storage_domain=str(data["storage_domain"]),
            artifact_kind=str(data["artifact_kind"]),
            participants=tuple(ParticipantPlan.from_dict(p) for p in data.get("participants", ())),
        )


@dataclass(frozen=True)
class WorkerSaveReceipt:
    run_id: str
    attempt_id: str
    global_step: int
    role: str
    rank: int
    world_size: int
    storage_domain: str
    stage: SaveStage
    files: tuple[FileArtifactEntry, ...] = ()
    fg_freeze_ms: float = 0.0
    backpressure_ms: float = 0.0
    persisted_ts_ns: Optional[int] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    remote_traceback: Optional[str] = None
    failed_stage: Optional[str] = None

    def key(self) -> tuple[str, int]:
        return (self.role, self.rank)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "global_step": self.global_step,
            "role": self.role,
            "rank": self.rank,
            "world_size": self.world_size,
            "storage_domain": self.storage_domain,
            "stage": self.stage.value,
            "files": [f.to_dict() for f in self.files],
            "fg_freeze_ms": self.fg_freeze_ms,
            "backpressure_ms": self.backpressure_ms,
            "persisted_ts_ns": self.persisted_ts_ns,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "remote_traceback": self.remote_traceback,
            "failed_stage": self.failed_stage,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkerSaveReceipt:
        return cls(
            run_id=str(data["run_id"]),
            attempt_id=str(data["attempt_id"]),
            global_step=int(data["global_step"]),
            role=str(data["role"]),
            rank=int(data["rank"]),
            world_size=int(data["world_size"]),
            storage_domain=str(data["storage_domain"]),
            stage=SaveStage(data["stage"]),
            files=tuple(FileArtifactEntry.from_dict(f) for f in data.get("files", ())),
            fg_freeze_ms=float(data.get("fg_freeze_ms", 0.0)),
            backpressure_ms=float(data.get("backpressure_ms", 0.0)),
            persisted_ts_ns=data.get("persisted_ts_ns"),
            error_type=data.get("error_type"),
            error_message=data.get("error_message"),
            remote_traceback=data.get("remote_traceback"),
            failed_stage=data.get("failed_stage"),
        )


@dataclass
class AttemptState:
    plan: SavePlan
    staging_dir: str
    started_monotonic_ns: int
    pending_writers: set[tuple[str, int]]
    frozen_receipts: dict[tuple[str, int], WorkerSaveReceipt] = field(default_factory=dict)
    persisted_receipts: dict[tuple[str, int], WorkerSaveReceipt] = field(default_factory=dict)
    failed_receipts: dict[tuple[str, int], WorkerSaveReceipt] = field(default_factory=dict)
    stage: SaveStage = SaveStage.SOURCE_FROZEN
    committed_monotonic_ns: Optional[int] = None
    failure_error: Optional[AsyncCheckpointError] = None


def compute_file_artifact(
    abs_path: str,
    staging_root: str,
    checksum_algo: str = "sha256",
    chunk_size: int = 4 * 1024 * 1024,
) -> FileArtifactEntry:
    size_bytes = 0
    if checksum_algo == "sha256":
        hasher = hashlib.sha256()
        with open(abs_path, "rb") as f:
            while True:
                buf = f.read(chunk_size)
                if not buf:
                    break
                size_bytes += len(buf)
                hasher.update(buf)
        checksum_hex = hasher.hexdigest()
    elif checksum_algo == "crc32c":
        crc = 0
        with open(abs_path, "rb") as f:
            while True:
                buf = f.read(chunk_size)
                if not buf:
                    break
                size_bytes += len(buf)
                crc = zlib.crc32(buf, crc)
        checksum_hex = f"{crc & 0xFFFFFFFF:08x}"
    else:
        raise ValueError(f"Unsupported checksum algorithm: {checksum_algo}")

    relpath = os.path.relpath(abs_path, staging_root).replace(os.sep, "/")
    return FileArtifactEntry(
        relpath=relpath,
        size_bytes=size_bytes,
        checksum_algo=checksum_algo,
        checksum_hex=checksum_hex,
    )


def validate_symmetric_retention(
    use_critic: bool,
    max_actor_ckpt_to_keep: Optional[int],
    max_critic_ckpt_to_keep: Optional[int],
) -> Optional[int]:
    if use_critic and max_actor_ckpt_to_keep != max_critic_ckpt_to_keep:
        raise ValueError(
            "Coordinated checkpointing requires symmetric whole-epoch retention when critic is enabled: "
            f"max_actor_ckpt_to_keep={max_actor_ckpt_to_keep} != max_critic_ckpt_to_keep={max_critic_ckpt_to_keep}. "
            "Set both to the same value or disable async_save."
        )
    return max_actor_ckpt_to_keep


class SingleWriterLock:
    """Exclusive POSIX flock guard ensuring a single Driver publisher per checkpoint root."""

    def __init__(self, root_path: str, run_id: str):
        self.root_path = os.path.abspath(root_path)
        self.run_id = run_id
        self.lock_path = os.path.join(self.root_path, LOCK_FILENAME)
        self._fd: Optional[int] = None

    def acquire(self) -> None:
        if self._fd is not None:
            return
        os.makedirs(self.root_path, exist_ok=True)
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                holder = ""
                try:
                    with open(self.lock_path, encoding="utf-8") as f:
                        holder = f.read().strip()
                except OSError:
                    pass
                raise CheckpointLockError(
                    f"Checkpoint root {self.root_path} is already locked by another active writer ({holder}). "
                    "Point forked runs to a separate checkpoint root."
                ) from exc
            raise StorageVisibilityError(
                f"Checkpoint root {self.root_path} does not support safe POSIX flock semantics: {exc}"
            ) from exc

        payload = json.dumps(
            {
                "run_id": self.run_id,
                "pid": os.getpid(),
                "hostname": socket.gethostname(),
                "acquired_at_ns": time.time_ns(),
            }
        )
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, payload.encode("utf-8"))
            os.fsync(fd)
        except OSError:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            raise
        self._fd = fd

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
            self._fd = None


def probe_local_posix_root(root_path: str) -> None:
    """Verify atomic sibling directory rename and fsync on checkpoint root."""
    os.makedirs(root_path, exist_ok=True)
    staging_root = os.path.join(root_path, STAGING_DIRNAME)
    os.makedirs(staging_root, exist_ok=True)
    token = uuid.uuid4().hex[:12]
    src = os.path.join(staging_root, f".posix_probe_src_{os.getpid()}_{token}")
    dst = os.path.join(root_path, f".posix_probe_dst_{os.getpid()}_{token}")
    try:
        os.makedirs(src, exist_ok=True)
        probe_file = os.path.join(src, "probe.txt")
        with open(probe_file, "w", encoding="utf-8") as f:
            f.write(token)
            f.flush()
            os.fsync(f.fileno())
        fsync_dir(src)
        os.rename(src, dst)
        fsync_dir(root_path)
    except OSError as exc:
        raise StorageVisibilityError(
            f"Checkpoint root {root_path} failed POSIX atomic rename/fsync probe: {exc}"
        ) from exc
    finally:
        shutil.rmtree(src, ignore_errors=True)
        shutil.rmtree(dst, ignore_errors=True)


def worker_probe_storage_visibility(
    root_path: str,
    driver_probe_relpath: str,
    expected_driver_token: str,
    worker_id: str,
) -> dict[str, Any]:
    """Worker-side half of bidirectional shared-storage visibility probe."""
    driver_probe_abs = os.path.join(root_path, driver_probe_relpath)
    if not os.path.isfile(driver_probe_abs):
        return {
            "ok": False,
            "worker_id": worker_id,
            "hostname": socket.gethostname(),
            "error": f"Driver probe not visible at {driver_probe_abs}",
        }
    try:
        with open(driver_probe_abs, encoding="utf-8") as f:
            actual = f.read().strip()
        if actual != expected_driver_token:
            return {
                "ok": False,
                "worker_id": worker_id,
                "hostname": socket.gethostname(),
                "error": f"Driver probe token mismatch: expected {expected_driver_token}, got {actual}",
            }
        worker_token = f"{worker_id}:{uuid.uuid4().hex[:12]}"
        worker_relpath = os.path.join(STAGING_DIRNAME, f".probe_worker_{worker_id}_{uuid.uuid4().hex[:8]}")
        worker_abs = os.path.join(root_path, worker_relpath)
        atomic_write_text(worker_abs, worker_token)
        return {
            "ok": True,
            "worker_id": worker_id,
            "hostname": socket.gethostname(),
            "worker_probe_relpath": worker_relpath,
            "worker_token": worker_token,
        }
    except OSError as exc:
        return {
            "ok": False,
            "worker_id": worker_id,
            "hostname": socket.gethostname(),
            "error": str(exc),
        }


def verify_bidirectional_storage_visibility(
    root_path: str,
    worker_probe_fn,
) -> None:
    """Driver-side orchestrator for bidirectional visibility probing across nodes/workers."""
    os.makedirs(os.path.join(root_path, STAGING_DIRNAME), exist_ok=True)
    driver_token = f"driver:{socket.gethostname()}:{uuid.uuid4().hex[:12]}"
    driver_relpath = os.path.join(STAGING_DIRNAME, f".probe_driver_{os.getpid()}_{uuid.uuid4().hex[:8]}")
    driver_abs = os.path.join(root_path, driver_relpath)
    worker_files: list[str] = []
    try:
        atomic_write_text(driver_abs, driver_token)
        responses = worker_probe_fn(root_path, driver_relpath, driver_token)
        if not responses:
            raise StorageVisibilityError("Bidirectional storage probe returned no worker responses.")
        for resp in responses:
            if not isinstance(resp, dict) or not resp.get("ok"):
                raise StorageVisibilityError(f"Shared storage visibility check failed on worker: {resp}")
            w_rel = resp["worker_probe_relpath"]
            w_tok = resp["worker_token"]
            w_abs = os.path.join(root_path, w_rel)
            worker_files.append(w_abs)
            if not os.path.isfile(w_abs):
                raise StorageVisibilityError(
                    f"Worker {resp.get('worker_id')} ({resp.get('hostname')}) wrote {w_abs}, "
                    f"but Driver ({socket.gethostname()}) cannot see it. Unshared local storage detected."
                )
            with open(w_abs, encoding="utf-8") as f:
                observed = f.read().strip()
            if observed != w_tok:
                raise StorageVisibilityError(
                    f"Worker probe token mismatch for {resp.get('worker_id')}: expected {w_tok}, got {observed}"
                )
    finally:
        for p in [driver_abs, *worker_files]:
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass


class CheckpointCoordinator:
    """Sole Driver-side authority for attempt staging, atomic epoch publish, index update, and GC."""

    def __init__(
        self,
        root_path: str,
        *,
        run_id: Optional[str] = None,
        max_ckpt_to_keep: Optional[int] = None,
        async_error_policy: str = "fail_fast",
        verify_posix: bool = True,
    ):
        if async_error_policy not in ("fail_fast", "log_and_keep_last"):
            raise ValueError(f"Unsupported async_error_policy: {async_error_policy}")

        self.root_path = os.path.abspath(root_path)
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        self.max_ckpt_to_keep = max_ckpt_to_keep
        self.async_error_policy = async_error_policy
        self.staging_root = os.path.join(self.root_path, STAGING_DIRNAME)
        self.trash_root = os.path.join(self.root_path, TRASH_DIRNAME)

        os.makedirs(self.root_path, exist_ok=True)
        os.makedirs(self.staging_root, exist_ok=True)
        os.makedirs(self.trash_root, exist_ok=True)

        self._lock = SingleWriterLock(self.root_path, self.run_id)
        self.committed_frontier_step: int = -1
        self.remote_frontier_step: int = -1
        self.committed_index_dirty: bool = False
        self.committed_steps: dict[int, str] = {}
        self.legacy_steps: set[int] = set()
        self.remote_pinned_steps: set[int] = set()
        self.remote_failed_steps: dict[int, str] = {}
        self.attempts: dict[str, AttemptState] = {}
        self._in_flight_attempt_ids: list[str] = []
        self._unacked_errors: list[AsyncCheckpointError] = []

        self._failed_cleanup: set[str] = set()
        self._pending_root_fsync: dict[str, AttemptState] = {}
        self._lock.acquire()
        try:
            if verify_posix:
                probe_local_posix_root(self.root_path)
            self._startup_scan_and_cleanup()
        except BaseException:
            self._lock.release()
            raise

    def close(self) -> None:
        try:
            self._cleanup_failed_attempts()
        finally:
            self._lock.release()

    def __enter__(self) -> CheckpointCoordinator:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _startup_scan_and_cleanup(self) -> None:
        """Rebuild committed frontier & legacy list, and purge orphaned .trash / .staging dirs."""
        for name in os.listdir(self.root_path):
            m = STEP_DIR_RE.match(name)
            if not m:
                continue
            step = int(m.group(1))
            step_dir = os.path.join(self.root_path, name)
            if not os.path.isdir(step_dir) or os.path.islink(step_dir):
                continue
            manifest = read_commit_manifest(step_dir)
            if manifest is not None and manifest.get("global_step") == step:
                self.committed_steps[step] = manifest["attempt_id"]
                if step > self.committed_frontier_step:
                    self.committed_frontier_step = step
            elif not os.path.lexists(os.path.join(step_dir, COMMIT_FILENAME)):
                self.legacy_steps.add(step)

        # Clean up previous crashed .trash entries
        if os.path.isdir(self.trash_root):
            for entry in os.listdir(self.trash_root):
                shutil.rmtree(os.path.join(self.trash_root, entry), ignore_errors=True)

        # Clean up orphaned .staging attempt directories from dead runs (we hold the exclusive lock)
        if os.path.isdir(self.staging_root):
            for entry in os.listdir(self.staging_root):
                if entry.startswith(".probe_") or entry.startswith(".posix_probe_"):
                    continue
                full = os.path.join(self.staging_root, entry)
                if os.path.isdir(full):
                    shutil.rmtree(full, ignore_errors=True)

        # Repair tracker index if a higher committed frontier exists on disk
        if self.committed_frontier_step >= 0:
            self._update_tracker_best_effort(self.committed_frontier_step)

    def _update_tracker_best_effort(self, step: int) -> None:
        # A later opt-out run may have published a newer legacy checkpoint.
        tracked = read_tracker_step(self.root_path)
        if tracked is not None and tracked > step and tracked in self.legacy_steps:
            self.committed_index_dirty = False
            return
        tracker_path = os.path.join(self.root_path, TRACKER_FILENAME)
        try:
            atomic_write_text(tracker_path, str(step))
            self.committed_index_dirty = False
        except OSError as exc:
            self.committed_index_dirty = True
            logger.warning(
                "Epoch step %d is COMMITTED, but updating %s failed (marked dirty): %s",
                step,
                tracker_path,
                exc,
            )

    def create_attempt(
        self,
        global_step: int,
        participants: tuple[ParticipantPlan, ...] | list[ParticipantPlan],
        *,
        storage_domain: str = "local",
        artifact_kind: str = "resumable_train",
        attempt_id: Optional[str] = None,
    ) -> tuple[SavePlan, str]:
        if storage_domain not in ("local", "remote"):
            raise ValueError(f"Unsupported storage_domain: {storage_domain}")
        if artifact_kind not in ("resumable_train", "partial_state", "export_only"):
            raise ValueError(f"Unsupported artifact_kind: {artifact_kind}")

        aid = attempt_id or f"step_{global_step}_{uuid.uuid4().hex[:12]}"
        if aid in (".", "..") or os.path.basename(aid) != aid:
            raise ValueError("attempt_id must be a single directory name")
        if aid in self.attempts:
            raise ValueError(f"Duplicate attempt_id: {aid}")

        plan = SavePlan(
            run_id=self.run_id,
            attempt_id=aid,
            global_step=global_step,
            storage_domain=storage_domain,
            artifact_kind=artifact_kind,
            participants=tuple(participants),
        )
        staging_dir = os.path.join(self.staging_root, aid)
        os.mkdir(staging_dir)
        for p in plan.participants:
            if p.role != "driver":
                os.makedirs(os.path.join(staging_dir, p.role), exist_ok=True)

        self.attempts[aid] = AttemptState(
            plan=plan,
            staging_dir=staging_dir,
            started_monotonic_ns=time.monotonic_ns(),
            pending_writers=set(plan.participant_map()),
        )
        self._in_flight_attempt_ids.append(aid)
        return plan, staging_dir

    def in_flight_attempt_ids(self) -> list[str]:
        return list(self._in_flight_attempt_ids)

    def _validate_receipt_membership(self, state: AttemptState, receipt: WorkerSaveReceipt) -> ParticipantPlan:
        plan = state.plan
        if receipt.run_id != plan.run_id:
            raise AsyncCheckpointError(
                f"Receipt run_id mismatch: {receipt.run_id} != {plan.run_id}",
                attempt_id=plan.attempt_id,
                global_step=plan.global_step,
                role=receipt.role,
                rank=receipt.rank,
                committed_frontier_step=self.committed_frontier_step,
            )
        if receipt.attempt_id != plan.attempt_id or receipt.global_step != plan.global_step:
            raise AsyncCheckpointError(
                f"Receipt attempt/step mismatch: ({receipt.attempt_id}, {receipt.global_step}) "
                f"!= ({plan.attempt_id}, {plan.global_step})",
                attempt_id=plan.attempt_id,
                global_step=plan.global_step,
                role=receipt.role,
                rank=receipt.rank,
                committed_frontier_step=self.committed_frontier_step,
            )
        if receipt.storage_domain != plan.storage_domain:
            raise AsyncCheckpointError(
                f"Receipt storage_domain mismatch: {receipt.storage_domain} != {plan.storage_domain}",
                attempt_id=plan.attempt_id,
                global_step=plan.global_step,
                role=receipt.role,
                rank=receipt.rank,
                committed_frontier_step=self.committed_frontier_step,
            )
        pmap = plan.participant_map()
        if receipt.key() not in pmap:
            raise AsyncCheckpointError(
                f"Unexpected participant receipt {receipt.key()} not in SavePlan for {plan.attempt_id}",
                attempt_id=plan.attempt_id,
                global_step=plan.global_step,
                role=receipt.role,
                rank=receipt.rank,
                committed_frontier_step=self.committed_frontier_step,
            )
        pplan = pmap[receipt.key()]
        if receipt.world_size != pplan.world_size:
            raise AsyncCheckpointError(
                f"Receipt world_size mismatch for {receipt.key()}: {receipt.world_size} != {pplan.world_size}",
                attempt_id=plan.attempt_id,
                global_step=plan.global_step,
                role=receipt.role,
                rank=receipt.rank,
                committed_frontier_step=self.committed_frontier_step,
            )
        return pplan

    def _cleanup_failed_attempts(self) -> None:
        """Retry deletion only for private staging trees with no outstanding writers."""
        for aid in self._failed_cleanup.copy():
            path = self.attempts[aid].staging_dir
            try:
                shutil.rmtree(path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning("Deferred cleanup of failed checkpoint %s: %s", path, exc)
                continue
            self._failed_cleanup.discard(aid)

    def _retire_if_idle(self, state: AttemptState) -> None:
        aid = state.plan.attempt_id
        if not state.pending_writers and aid in self._in_flight_attempt_ids:
            self._in_flight_attempt_ids.remove(aid)
            if aid not in self._pending_root_fsync:
                self._failed_cleanup.add(aid)
                self._cleanup_failed_attempts()

    def _fail_attempt(self, state: AttemptState, err: AsyncCheckpointError) -> None:
        if state.stage in (SaveStage.COMMITTED, SaveStage.FAILED):
            return
        state.stage = SaveStage.FAILED
        state.failure_error = err
        self._unacked_errors.append(err)
        self._retire_if_idle(state)

    def record_receipt(self, receipt: WorkerSaveReceipt) -> SaveStage:
        """Ingest a worker/driver receipt. Auto-commits when all participants reach PERSISTED."""
        state = self.attempts.get(receipt.attempt_id)
        if state is None:
            # Late or replayed receipt from a prior run or unknown attempt -- ignore safely without moving frontier.
            logger.warning(
                "Ignoring unknown/late receipt for attempt_id=%s step=%s role=%s rank=%s",
                receipt.attempt_id,
                receipt.global_step,
                receipt.role,
                receipt.rank,
            )
            return SaveStage.FAILED

        if state.stage == SaveStage.COMMITTED:
            return state.stage

        # A failed epoch cannot publish, but its other ranks can still be writing.
        # Keep polling them until every participant has sent a terminal receipt.
        pplan = self._validate_receipt_membership(state, receipt)
        if receipt.stage in (SaveStage.PERSISTED, SaveStage.FAILED):
            state.pending_writers.discard(receipt.key())
        if state.stage == SaveStage.FAILED:
            self._retire_if_idle(state)
            return state.stage

        if receipt.stage == SaveStage.FAILED:
            state.failed_receipts[receipt.key()] = receipt
            err = AsyncCheckpointError(
                f"Async checkpoint failed for attempt={receipt.attempt_id} step={receipt.global_step} "
                f"role={receipt.role} rank={receipt.rank} stage={receipt.failed_stage}: "
                f"{receipt.error_type}: {receipt.error_message}",
                attempt_id=receipt.attempt_id,
                global_step=receipt.global_step,
                role=receipt.role,
                rank=receipt.rank,
                failed_stage=receipt.failed_stage,
                error_type=receipt.error_type,
                remote_traceback=receipt.remote_traceback,
                committed_frontier_step=self.committed_frontier_step,
            )
            self._fail_attempt(state, err)
            return SaveStage.FAILED

        if receipt.stage == SaveStage.SOURCE_FROZEN:
            state.frozen_receipts[receipt.key()] = receipt
            return state.stage

        if receipt.stage == SaveStage.PERSISTED:
            existing = state.persisted_receipts.get(receipt.key())
            if existing is not None:
                if existing.files != receipt.files:
                    err = AsyncCheckpointError(
                        f"Conflicting duplicate PERSISTED receipt for {receipt.key()} in {receipt.attempt_id}",
                        attempt_id=receipt.attempt_id,
                        global_step=receipt.global_step,
                        role=receipt.role,
                        rank=receipt.rank,
                        committed_frontier_step=self.committed_frontier_step,
                    )
                    self._fail_attempt(state, err)
                    return SaveStage.FAILED
                return state.stage

            if not pplan.allow_empty_files and len(receipt.files) == 0:
                err = AsyncCheckpointError(
                    f"Participant {receipt.key()} reported empty files despite allow_empty_files=False",
                    attempt_id=receipt.attempt_id,
                    global_step=receipt.global_step,
                    role=receipt.role,
                    rank=receipt.rank,
                    committed_frontier_step=self.committed_frontier_step,
                )
                self._fail_attempt(state, err)
                return SaveStage.FAILED

            reported_relpaths = {f.relpath for f in receipt.files}
            missing_required = [req for req in pplan.required_files if req not in reported_relpaths]
            if missing_required:
                err = AsyncCheckpointError(
                    f"Participant {receipt.key()} missing required files {missing_required}",
                    attempt_id=receipt.attempt_id,
                    global_step=receipt.global_step,
                    role=receipt.role,
                    rank=receipt.rank,
                    committed_frontier_step=self.committed_frontier_step,
                )
                self._fail_attempt(state, err)
                return SaveStage.FAILED

            # Verify every reported file physically exists inside this attempt's staging dir
            for entry in receipt.files:
                abs_file = os.path.join(state.staging_dir, entry.relpath)
                if not os.path.isfile(abs_file):
                    err = AsyncCheckpointError(
                        f"Reported artifact {entry.relpath} missing on disk at {abs_file}",
                        attempt_id=receipt.attempt_id,
                        global_step=receipt.global_step,
                        role=receipt.role,
                        rank=receipt.rank,
                        committed_frontier_step=self.committed_frontier_step,
                    )
                    self._fail_attempt(state, err)
                    return SaveStage.FAILED

            state.frozen_receipts.setdefault(receipt.key(), receipt)
            state.persisted_receipts[receipt.key()] = receipt

            if len(state.persisted_receipts) == len(state.plan.participants):
                return self._commit_attempt(state)
            return SaveStage.PERSISTED

        raise ValueError(f"Workers cannot emit stage {receipt.stage}")

    def all_source_frozen(self, attempt_id: str) -> bool:
        state = self.attempts[attempt_id]
        return len(state.frozen_receipts) == len(state.plan.participants)

    def _commit_attempt(self, state: AttemptState) -> SaveStage:
        plan = state.plan
        target_dir = os.path.join(self.root_path, f"global_step_{plan.global_step}")

        all_artifacts: list[dict[str, Any]] = []
        for p in plan.participants:
            rec = state.persisted_receipts[p.key()]
            for art in rec.files:
                all_artifacts.append(art.to_dict())

        manifest = {
            "protocol_version": PROTOCOL_VERSION,
            "run_id": plan.run_id,
            "attempt_id": plan.attempt_id,
            "global_step": plan.global_step,
            "storage_domain": plan.storage_domain,
            "artifact_kind": plan.artifact_kind,
            "committed_ts_ns": time.time_ns(),
            "participants": [p.to_dict() for p in plan.participants],
            "artifacts": all_artifacts,
        }

        commit_path = os.path.join(state.staging_dir, COMMIT_FILENAME)
        try:
            atomic_write_text(commit_path, json.dumps(manifest, indent=2, sort_keys=True))
            fsync_tree(state.staging_dir)
        except OSError as exc:
            err = AsyncCheckpointError(
                f"Failed writing/fsyncing COMMIT.json in {state.staging_dir}: {exc}",
                attempt_id=plan.attempt_id,
                global_step=plan.global_step,
                failed_stage="commit_manifest",
                error_type=type(exc).__name__,
                committed_frontier_step=self.committed_frontier_step,
            )
            self._fail_attempt(state, err)
            return SaveStage.FAILED

        # Atomic sibling directory rename; NEVER overwrite an existing target_dir from a different attempt.
        if os.path.exists(target_dir):
            existing_manifest = read_commit_manifest(target_dir)
            if existing_manifest is not None and existing_manifest.get("attempt_id") == plan.attempt_id:
                shutil.rmtree(state.staging_dir, ignore_errors=True)
            else:
                err = AsyncCheckpointError(
                    f"Refusing to overwrite existing {target_dir} with attempt {plan.attempt_id}",
                    attempt_id=plan.attempt_id,
                    global_step=plan.global_step,
                    failed_stage="atomic_publish",
                    error_type="FileExistsError",
                    committed_frontier_step=self.committed_frontier_step,
                )
                self._fail_attempt(state, err)
                return SaveStage.FAILED
        else:
            try:
                os.rename(state.staging_dir, target_dir)
            except OSError as exc:
                existing_manifest = read_commit_manifest(target_dir) if os.path.isdir(target_dir) else None
                if existing_manifest is not None and existing_manifest.get("attempt_id") == plan.attempt_id:
                    shutil.rmtree(state.staging_dir, ignore_errors=True)
                else:
                    err = AsyncCheckpointError(
                        f"Atomic publish rename failed for {target_dir} (attempt {plan.attempt_id}): {exc}",
                        attempt_id=plan.attempt_id,
                        global_step=plan.global_step,
                        failed_stage="atomic_publish",
                        error_type=type(exc).__name__,
                        committed_frontier_step=self.committed_frontier_step,
                    )
                    self._fail_attempt(state, err)
                    return SaveStage.FAILED

        # A visible target can disambiguate a rename error, but cannot prove
        # durability. Never advance the tracker or run retention on fsync failure.
        try:
            fsync_dir(self.root_path)
        except OSError as exc:
            self._pending_root_fsync[plan.attempt_id] = state
            err = AsyncCheckpointError(
                f"Failed to fsync checkpoint root after publishing {target_dir}: {exc}",
                attempt_id=plan.attempt_id,
                global_step=plan.global_step,
                failed_stage="fsync_root",
                error_type=type(exc).__name__,
                committed_frontier_step=self.committed_frontier_step,
            )
            self._fail_attempt(state, err)
            return SaveStage.FAILED

        # This fsync covers all earlier renames in the same checkpoint root.
        self._confirm_pending_publications()
        self._mark_committed(state)
        self.run_gc()
        return SaveStage.COMMITTED

    def _confirm_pending_publications(self) -> None:
        """Reconcile earlier renames only after a successful root directory fsync."""
        for aid, pending in list(self._pending_root_fsync.items()):
            step = pending.plan.global_step
            manifest = read_commit_manifest(os.path.join(self.root_path, f"global_step_{step}"))
            if manifest is None or manifest["attempt_id"] != aid or manifest["global_step"] != step:
                logger.warning("Cannot confirm renamed checkpoint %s at step %s", aid, step)
                continue
            del self._pending_root_fsync[aid]
            self._mark_committed(pending)

    def _mark_committed(self, state: AttemptState) -> None:
        plan = state.plan
        state.stage = SaveStage.COMMITTED
        state.failure_error = None
        state.committed_monotonic_ns = time.monotonic_ns()
        self.committed_steps[plan.global_step] = plan.attempt_id
        self.legacy_steps.discard(plan.global_step)
        if plan.global_step > self.committed_frontier_step:
            self.committed_frontier_step = plan.global_step
        if plan.attempt_id in self._in_flight_attempt_ids:
            self._in_flight_attempt_ids.remove(plan.attempt_id)

        # Best-effort tracker index update (failure marks dirty, never revokes COMMITTED)
        self._update_tracker_best_effort(self.committed_frontier_step)

    def pin_for_remote_upload(self, step: int) -> None:
        self.remote_pinned_steps.add(step)

    def complete_remote_upload(self, step: int, *, success: bool, error_message: Optional[str] = None) -> None:
        self.remote_pinned_steps.discard(step)
        if success:
            if step > self.remote_frontier_step:
                self.remote_frontier_step = step
        else:
            self.remote_failed_steps[step] = error_message or "unknown remote upload error"
        self.run_gc()

    def run_gc(self) -> list[int]:
        """Atomically retire excess old epochs into .trash/ before rmtree."""
        self._cleanup_failed_attempts()
        if self._pending_root_fsync:
            try:
                fsync_dir(self.root_path)
            except OSError as exc:
                logger.warning("Deferring checkpoint retention until root fsync succeeds: %s", exc)
                return []
            self._confirm_pending_publications()
        if self.committed_index_dirty and self.committed_frontier_step >= 0:
            self._update_tracker_best_effort(self.committed_frontier_step)

        if not (self.max_ckpt_to_keep and isinstance(self.max_ckpt_to_keep, int) and self.max_ckpt_to_keep > 0):
            return []

        all_recoverable = sorted(set(self.committed_steps.keys()) | self.legacy_steps)
        if len(all_recoverable) <= self.max_ckpt_to_keep:
            return []

        in_flight_steps = {
            self.attempts[aid].plan.global_step for aid in self._in_flight_attempt_ids if aid in self.attempts
        }
        protected = in_flight_steps | self.remote_pinned_steps
        if self.committed_frontier_step >= 0:
            protected.add(self.committed_frontier_step)

        to_keep_count = self.max_ckpt_to_keep
        candidates = all_recoverable[:-to_keep_count]
        retired: list[int] = []

        for step in candidates:
            if step in protected:
                continue
            step_dir = os.path.join(self.root_path, f"global_step_{step}")
            if not os.path.isdir(step_dir):
                self.committed_steps.pop(step, None)
                self.legacy_steps.discard(step)
                continue
            trash_target = os.path.join(self.trash_root, f"step_{step}_{uuid.uuid4().hex[:8]}")
            try:
                os.rename(step_dir, trash_target)
                fsync_dir(self.root_path)
                self.committed_steps.pop(step, None)
                self.legacy_steps.discard(step)
                retired.append(step)
            except OSError as exc:
                logger.warning("Failed retiring %s to %s: %s", step_dir, trash_target, exc)
                continue

            try:
                shutil.rmtree(trash_target)
            except OSError as exc:
                logger.warning("Deferred cleanup of trashed dir %s: %s", trash_target, exc)

        # Retry any previously deferred .trash entries
        if os.path.isdir(self.trash_root):
            for entry in os.listdir(self.trash_root):
                shutil.rmtree(os.path.join(self.trash_root, entry), ignore_errors=True)

        return retired

    def check_errors(self) -> list[AsyncCheckpointError]:
        """Check and surface unacknowledged errors according to async_error_policy."""
        if not self._unacked_errors:
            return []
        errors = list(self._unacked_errors)
        self._unacked_errors.clear()
        if self.async_error_policy == "fail_fast":
            raise errors[0]
        for err in errors:
            logger.error(
                "Async checkpoint error (log_and_keep_last; valid committed frontier=%d): %s",
                self.committed_frontier_step,
                err,
            )
        return errors

    def abandon_attempt(self, attempt_id: str, reason: str = "abandoned") -> None:
        state = self.attempts.get(attempt_id)
        if state is None or state.stage == SaveStage.COMMITTED:
            return
        state.stage = SaveStage.FAILED
        # A timeout does not stop a writer. Unfinished trees are left for
        # startup recovery if the driver exits before the last receipt.
        self._retire_if_idle(state)
        logger.warning("Abandoned staging attempt %s (%s)", attempt_id, reason)


def require_checkpoint_api(backend: Any, use_async: bool) -> None:
    """Check the worker RPC surface and its backing engine before staging an epoch."""
    methods = (
        ("save_checkpoint_async", "poll_async_saves", "wait_async_saves")
        if use_async
        else ("save_checkpoint_coordinated",)
    )
    for name in methods:
        if not callable(getattr(backend, name, None)):
            raise NotImplementedError(
                f"{type(backend).__name__} lacks {name} required for coordinated checkpointing. "
                "Use a supported engine or disable coordinated_commit and async_save."
            )


class TrainerCheckpointCoordinator:
    """Driver-side helper encapsulating trainer checkpoint coordination logic.

    Keeps ``PPOTrainer`` thin by centralizing retention validation, bidirectional
    storage probing, backpressure waits, receipt ingestion, polling, and
    differentiated normal/exception shutdown draining.
    """

    def __init__(self, trainer: Any):
        self.trainer = trainer
        self._coordinator: Optional[CheckpointCoordinator] = None

    @staticmethod
    def _actor_ckpt_cfg(trainer: Any):
        actor = trainer.config.get("actor_rollout_ref", {}).get("actor", {})
        return actor.get("checkpoint", {})

    @staticmethod
    def _critic_ckpt_cfg(trainer: Any):
        if getattr(trainer, "use_critic", False):
            critic = trainer.config.get("critic", None)
            if critic is not None:
                return critic.get("checkpoint", {})
        return {}

    @staticmethod
    def restore_requirements(trainer: Any) -> dict[str, tuple[str | frozenset[str], ...]]:
        """Allow either HF label only when the loader uses plain Megatron-Bridge weights."""

        def contents(role, model):
            requested = role.get("checkpoint", {}).get("load_contents")
            requested = ("model", "optimizer", "extra") if requested is None else tuple(requested)
            engine = role.get("megatron") or {}
            if (
                role.get("strategy") != "megatron"
                or engine.get("use_dist_checkpointing", False)
                or engine.get("use_megatron_fsdp", False)
                or (model.get("lora") or {}).get("rank", 0) > 0
                or model.get("lora_rank", 0) > 0
                or model.get("lora_adapter_path")
            ):
                return requested
            hf_labels = frozenset(("model", "hf_model"))
            return tuple(hf_labels if name in hf_labels else name for name in requested)

        actor = trainer.config.get("actor_rollout_ref", {})
        requirements = {"actor": contents(actor.get("actor", {}), actor.get("model", {})), "driver": ()}
        if getattr(trainer, "use_critic", False):
            critic = trainer.config.get("critic") or {}
            requirements["critic"] = contents(critic, critic.get("model", {}))
        return requirements

    @staticmethod
    def _active_roles(trainer: Any) -> list:
        roles = [trainer.config.get("actor_rollout_ref", {}).get("actor", {})]
        if getattr(trainer, "use_critic", False) and trainer.config.get("critic") is not None:
            roles.append(trainer.config.get("critic"))
        return roles

    @classmethod
    def uses_legacy_async_save(cls, trainer: Any) -> bool:
        """Only legacy Megatron workers publish the tracker in their async finalizer."""
        return any(
            role.get("strategy") == "megatron" and role.get("checkpoint", {}).get("async_save", False)
            for role in cls._active_roles(trainer)
        )

    @classmethod
    def _coordinating_configs(cls, trainer: Any) -> list:
        configs = []
        for role in cls._active_roles(trainer):
            cfg = role.get("checkpoint", {})
            if cfg.get("coordinated_commit", False) or (
                cfg.get("async_save", False) and role.get("strategy") in ("fsdp", "fsdp2")
            ):
                configs.append(cfg)
        return configs

    @classmethod
    def is_enabled(cls, trainer: Any) -> bool:
        return bool(cls._coordinating_configs(trainer))

    def _resolve_epoch_settings(self) -> tuple[str, int, float]:
        """Only opt-in roles select policy. Enforce every opt-in role's resource limits."""
        configs = self._coordinating_configs(self.trainer)
        if not configs:
            raise ValueError("No role enabled coordinated checkpointing")
        policies = {str(cfg.get("async_error_policy", "fail_fast")) for cfg in configs}
        if len(policies) != 1:
            raise ValueError("Coordinating roles must agree on async_error_policy")
        limits = [int(cfg.get("max_in_flight_epochs", 1)) for cfg in configs]
        timeouts = [float(cfg.get("drain_timeout_s", 120.0)) for cfg in configs]
        if min(limits) < 1 or any(not math.isfinite(t) or t <= 0 for t in timeouts):
            raise ValueError("max_in_flight_epochs and drain_timeout_s must be positive and finite")
        return policies.pop(), min(limits), min(timeouts)

    @classmethod
    def is_async(cls, trainer: Any) -> bool:
        if cls._actor_ckpt_cfg(trainer).get("async_save", False):
            return True
        if getattr(trainer, "use_critic", False) and cls._critic_ckpt_cfg(trainer).get("async_save", False):
            return True
        return False

    @property
    def coordinator(self) -> Optional[CheckpointCoordinator]:
        return self._coordinator

    def ensure(self) -> CheckpointCoordinator:
        if self._coordinator is not None:
            return self._coordinator

        t = self.trainer
        if t.config.trainer.get("default_hdfs_dir", None) is not None:
            raise NotImplementedError(
                "Coordinated checkpointing requires a verified remote commit/restore adapter, "
                "but remote checkpoint restoration is not implemented yet in this revision."
            )

        remove_previous = t.config.trainer.get("remove_previous_ckpt_in_save", False)
        max_actor = t.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous else 1
        max_critic = t.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous else 1
        keep = validate_symmetric_retention(bool(getattr(t, "use_critic", False)), max_actor, max_critic)

        error_policy, self._max_in_flight, self._drain_timeout = self._resolve_epoch_settings()
        workers = [(t.actor_rollout_wg, self._actor_ckpt_cfg(t))]
        if getattr(t, "use_critic", False):
            workers.append((t.critic_wg, self._critic_ckpt_cfg(t)))
        for wg, cfg in workers:
            require_checkpoint_api(wg, cfg.get("async_save", False))

        coord = CheckpointCoordinator(
            root_path=t.config.trainer.default_local_dir,
            max_ckpt_to_keep=keep,
            async_error_policy=error_policy,
        )
        try:
            if any(hasattr(wg, "probe_storage_visibility") for wg, _ in workers):

                def _probe_workers(root_path: str, relpath: str, token: str):
                    responses = []
                    for wg, cfg in workers:
                        if hasattr(wg, "probe_storage_visibility"):
                            responses.extend(
                                wg.probe_storage_visibility(
                                    root_path, relpath, token, use_async=cfg.get("async_save", False)
                                )
                            )
                    return responses

                verify_bidirectional_storage_visibility(coord.root_path, _probe_workers)
        except Exception:
            coord.close()
            raise

        self._coordinator = coord
        return coord

    @staticmethod
    def ingest_receipts(coord: CheckpointCoordinator, nested_receipts: Any) -> None:
        if not nested_receipts:
            return
        for item in nested_receipts:
            if isinstance(item, WorkerSaveReceipt):
                coord.record_receipt(item)
            elif isinstance(item, list | tuple):
                for sub in item:
                    if isinstance(sub, WorkerSaveReceipt):
                        coord.record_receipt(sub)

    def poll(self) -> None:
        coord = self._coordinator
        if coord is None:
            return
        t = self.trainer
        in_flight = coord.in_flight_attempt_ids()
        if in_flight:
            if hasattr(t.actor_rollout_wg, "poll_async_saves"):
                self.ingest_receipts(coord, t.actor_rollout_wg.poll_async_saves(in_flight))
            if getattr(t, "use_critic", False) and hasattr(t.critic_wg, "poll_async_saves"):
                self.ingest_receipts(coord, t.critic_wg.poll_async_saves(in_flight))
        coord.check_errors()

    def _wait_for_workers(self, coord: CheckpointCoordinator, attempts: list[str], deadline: float) -> None:
        """Share the time budget across roles, including the final nonblocking poll."""
        t = self.trainer
        groups = [t.actor_rollout_wg]
        if getattr(t, "use_critic", False):
            groups.append(t.critic_wg)
        for group in groups:
            if hasattr(group, "wait_async_saves"):
                remaining = max(0.0, deadline - time.monotonic())
                self.ingest_receipts(coord, group.wait_async_saves(attempts, timeout_s=remaining))

    def drain(self, timeout_s: Optional[float] = None, on_exception: bool = False) -> None:
        coord = self._coordinator
        if coord is None:
            return
        drain_timeout = float(timeout_s) if timeout_s is not None else self._drain_timeout
        if on_exception:
            drain_timeout = min(drain_timeout, 10.0)
        try:
            in_flight = coord.in_flight_attempt_ids()
            if in_flight:
                self._wait_for_workers(coord, in_flight, time.monotonic() + drain_timeout)
            if coord._pending_root_fsync:
                coord.run_gc()
            remaining = coord.in_flight_attempt_ids()
            if on_exception:
                for aid in remaining:
                    coord.abandon_attempt(aid, reason="training_exception_shutdown")
                for err in coord._unacked_errors:
                    logger.error(
                        "Async checkpoint error during exception shutdown (not masking training error): %s", err
                    )
                coord._unacked_errors.clear()
            else:
                coord.check_errors()
                if remaining:
                    raise AsyncCheckpointError(
                        f"Timed out after {drain_timeout}s draining in-flight checkpoint attempts: {remaining}",
                        attempt_id=remaining[0],
                        committed_frontier_step=coord.committed_frontier_step,
                    )
        except Exception as drain_exc:
            if on_exception:
                logger.error("Async checkpoint drain error suppressed to preserve original exception: %s", drain_exc)
            else:
                raise
        finally:
            coord.close()
            self._coordinator = None

    def _build_role_participants(self, role: str, wg: Any, ckpt_cfg: Any, strategy: str) -> list[ParticipantPlan]:
        ws = int(getattr(wg, "world_size", 1))
        save_contents = tuple(ckpt_cfg.get("save_contents", ["model", "optimizer", "extra"]))
        is_megatron = strategy == "megatron"
        backend = "megatron_dist" if is_megatron else ("fsdp2_pt" if strategy == "fsdp2" else "fsdp1_pt")
        plans: list[ParticipantPlan] = []
        for rank in range(ws):
            req_files: list[str] = []
            if not is_megatron:
                if "model" in save_contents:
                    req_files.append(f"{role}/model_world_size_{ws}_rank_{rank}.pt")
                if "optimizer" in save_contents:
                    req_files.append(f"{role}/optim_world_size_{ws}_rank_{rank}.pt")
                if "extra" in save_contents:
                    req_files.append(f"{role}/extra_state_world_size_{ws}_rank_{rank}.pt")
                if rank == 0:
                    req_files.append(f"{role}/fsdp_config.json")
            plans.append(
                ParticipantPlan(
                    role=role,
                    rank=rank,
                    world_size=ws,
                    backend=backend,
                    saved_contents=save_contents,
                    required_files=tuple(req_files),
                    allow_empty_files=is_megatron and rank != 0,
                    shared_file_owner=(rank == 0),
                )
            )
        return plans

    def _wait_for_backpressure(self, coord: CheckpointCoordinator, max_in_flight: int, drain_timeout: float) -> None:
        deadline = time.monotonic() + drain_timeout
        while len(coord.in_flight_attempt_ids()) >= max(1, max_in_flight):
            oldest = coord.in_flight_attempt_ids()[:1]
            self._wait_for_workers(coord, oldest, deadline)
            coord.check_errors()
            if oldest[0] in coord.in_flight_attempt_ids():
                raise AsyncCheckpointError(
                    f"Backpressure wait timed out after {drain_timeout}s for attempt {oldest[0]}",
                    attempt_id=oldest[0],
                    committed_frontier_step=coord.committed_frontier_step,
                )

    def _save_role(
        self,
        wg: Any,
        role: str,
        staging_dir: str,
        plan: SavePlan,
        use_async: bool,
        max_in_flight: int,
    ) -> Any:
        role_local_path = os.path.join(staging_dir, role)
        if use_async:
            return wg.save_checkpoint_async(
                role_local_path,
                staging_dir,
                plan.run_id,
                plan.attempt_id,
                plan.global_step,
                role,
                "local",
                max_in_flight,
            )
        return wg.save_checkpoint_coordinated(
            role_local_path,
            staging_dir,
            plan.run_id,
            plan.attempt_id,
            plan.global_step,
            role,
            "local",
        )

    def _persist_driver_state(self, staging_dir: str, global_step: int) -> tuple[FileArtifactEntry, ...]:
        t = self.trainer
        if hasattr(t, "streaming_dataloader") and t.streaming_dataloader is not None:
            import ray

            before = {
                os.path.relpath(os.path.join(dp, fn), staging_dir)
                for dp, _dn, fns in os.walk(staging_dir)
                for fn in fns
                if dp == staging_dir or os.path.relpath(dp, staging_dir).startswith("transfer_queue")
            }
            ray.get(t.streaming_dataloader.save_checkpoint.remote(staging_dir, global_step))
            artifacts: list[FileArtifactEntry] = []
            for dp, _dn, fns in os.walk(staging_dir):
                rel_dir = os.path.relpath(dp, staging_dir)
                if rel_dir != "." and not rel_dir.startswith("transfer_queue"):
                    continue
                for fn in sorted(fns):
                    full_path = os.path.join(dp, fn)
                    rel_path = os.path.relpath(full_path, staging_dir)
                    if rel_path in before and rel_path != "data.pt":
                        continue
                    fsync_file(full_path)
                    artifacts.append(compute_file_artifact(full_path, staging_dir))
            return tuple(artifacts)

        import torch

        data_path = os.path.join(staging_dir, "data.pt")
        torch.save(t.train_dataloader.state_dict(), data_path)
        fsync_file(data_path)
        return (compute_file_artifact(data_path, staging_dir),)

    def save_checkpoint(self, critic_role: str = "critic") -> SavePlan:
        t = self.trainer
        coord = self.ensure()
        self.poll()

        actor_ckpt = self._actor_ckpt_cfg(t)
        max_in_flight = self._max_in_flight
        self._wait_for_backpressure(coord, max_in_flight, self._drain_timeout)

        participants = self._build_role_participants(
            "actor",
            t.actor_rollout_wg,
            actor_ckpt,
            str(t.config.actor_rollout_ref.actor.get("strategy", "fsdp2")),
        )
        if getattr(t, "use_critic", False):
            participants.extend(
                self._build_role_participants(
                    critic_role,
                    t.critic_wg,
                    self._critic_ckpt_cfg(t),
                    str(t.config.critic.get("strategy", "fsdp2")),
                )
            )
        # Classify the model roles before adding the driver's dataloader state.
        if all({"model", "optimizer", "extra"}.issubset(p.saved_contents) for p in participants):
            artifact_kind = "resumable_train"
        elif all(set(p.saved_contents) == {"hf_model"} for p in participants):
            artifact_kind = "export_only"
        else:
            artifact_kind = "partial_state"

        participants.append(
            ParticipantPlan(
                role="driver",
                rank=0,
                world_size=1,
                backend="driver_pt",
                saved_contents=("dataloader",),
                required_files=(),
                allow_empty_files=True,
                shared_file_owner=True,
            )
        )

        plan, staging_dir = coord.create_attempt(
            global_step=t.global_steps,
            participants=participants,
            storage_domain="local",
            artifact_kind=artifact_kind,
        )

        use_async = self.is_async(t)
        self.ingest_receipts(
            coord,
            self._save_role(
                t.actor_rollout_wg, "actor", staging_dir, plan, actor_ckpt.get("async_save", False), max_in_flight
            ),
        )
        if getattr(t, "use_critic", False):
            self.ingest_receipts(
                coord,
                self._save_role(
                    t.critic_wg,
                    critic_role,
                    staging_dir,
                    plan,
                    self._critic_ckpt_cfg(t).get("async_save", False),
                    max_in_flight,
                ),
            )

        try:
            data_artifacts = self._persist_driver_state(staging_dir, t.global_steps)
        except Exception as exc:
            coord.record_receipt(
                WorkerSaveReceipt(
                    run_id=plan.run_id,
                    attempt_id=plan.attempt_id,
                    global_step=plan.global_step,
                    role="driver",
                    rank=0,
                    world_size=1,
                    storage_domain=plan.storage_domain,
                    stage=SaveStage.FAILED,
                    failed_stage="driver_state",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
            )
            raise
        coord.record_receipt(
            WorkerSaveReceipt(
                run_id=plan.run_id,
                attempt_id=plan.attempt_id,
                global_step=plan.global_step,
                role="driver",
                rank=0,
                world_size=1,
                storage_domain=plan.storage_domain,
                stage=SaveStage.PERSISTED,
                files=data_artifacts,
                persisted_ts_ns=time.monotonic_ns(),
            )
        )
        coord.check_errors()

        if (
            coord.attempts[plan.attempt_id].stage != SaveStage.FAILED
            and getattr(t, "checkpoint_callback", None) is not None
        ):
            t.checkpoint_callback.on_save(
                trainer=t,
                global_step=t.global_steps,
                checkpoint_dir=os.path.join(coord.root_path, f"global_step_{t.global_steps}"),
                async_save=use_async,
            )
        return plan
