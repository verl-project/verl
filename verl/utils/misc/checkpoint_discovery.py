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

"""Pure-stdlib POSIX fsync, COMMIT.json manifest reading, and frontier discovery helpers."""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from typing import Any, Optional

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
STAGING_DIRNAME = ".staging"
TRASH_DIRNAME = ".trash"
COMMIT_FILENAME = "COMMIT.json"
LOCK_FILENAME = ".coord.lock"
TRACKER_FILENAME = "latest_checkpointed_iteration.txt"
STEP_DIR_RE = re.compile(r"^global_step_(\d+)$")


def fsync_file(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_dir(path: str) -> None:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_tree(root: str) -> None:
    dirs: list[str] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        dirs.append(dirpath)
        for fname in filenames:
            fsync_file(os.path.join(dirpath, fname))
    for dirpath in reversed(dirs):
        fsync_dir(dirpath)


def atomic_write_text(path: str, content: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = os.path.join(parent, f".{os.path.basename(path)}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.write(fd, content.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_path, path)
        fsync_dir(parent)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def read_commit_manifest(step_dir: str) -> Optional[dict[str, Any]]:
    commit_path = os.path.join(step_dir, COMMIT_FILENAME)
    if not os.path.isfile(commit_path):
        return None
    try:
        with open(commit_path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("protocol_version") != PROTOCOL_VERSION:
        return None
    if not isinstance(data.get("global_step"), int):
        return None
    if not isinstance(data.get("attempt_id"), str) or not data["attempt_id"]:
        return None
    return data


def _manifest_matches_requirements(
    manifest: dict[str, Any],
    required_artifact_kinds: Optional[tuple[str, ...]] = None,
    required_roles: Optional[tuple[str, ...]] = None,
    required_contents: Optional[tuple[str, ...]] = None,
) -> bool:
    if required_artifact_kinds is not None:
        if manifest.get("artifact_kind") not in required_artifact_kinds:
            return False
    participants = manifest.get("participants", [])
    if required_roles is not None:
        present_roles = {p.get("role") for p in participants if isinstance(p, dict)}
        if not set(required_roles).issubset(present_roles):
            return False
    if required_contents is not None:
        req_set = set(required_contents)
        model_roles = [p for p in participants if isinstance(p, dict) and p.get("role") in ("actor", "critic")]
        if model_roles:
            for p in model_roles:
                if not req_set.issubset(set(p.get("saved_contents", ()))):
                    return False
    return True


def discover_latest_checkpoint(
    root_path: str,
    directory_format: str = "global_step_{}",
    *,
    required_artifact_kinds: Optional[tuple[str, ...]] = None,
    required_roles: Optional[tuple[str, ...]] = None,
    required_contents: Optional[tuple[str, ...]] = None,
    repair_tracker: bool = True,
) -> Optional[str]:
    """Discover the highest recoverable checkpoint in root_path.

    COMMIT.json is the sole source of truth for coordinated epochs. Even when
    latest_checkpointed_iteration.txt points to an older valid step N-1, a higher
    numeric step N with a valid COMMIT.json is selected and the tracker index is
    repaired best-effort. Legacy directories without COMMIT.json are only selected
    via the tracker file when no valid committed epoch satisfies requirements.
    """
    if root_path is None or not os.path.isdir(root_path):
        return None

    prefix, _, suffix = directory_format.partition("{}")
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+){re.escape(suffix)}$")

    committed_candidates: list[tuple[int, str, dict[str, Any]]] = []
    try:
        entries = os.listdir(root_path)
    except OSError:
        return None

    for name in entries:
        if name in (STAGING_DIRNAME, TRASH_DIRNAME, LOCK_FILENAME, TRACKER_FILENAME):
            continue
        match = pattern.match(name)
        if not match:
            continue
        step = int(match.group(1))
        step_dir = os.path.join(root_path, name)
        if not os.path.isdir(step_dir):
            continue
        manifest = read_commit_manifest(step_dir)
        if manifest is None:
            continue
        if manifest.get("global_step") != step:
            continue
        if not _manifest_matches_requirements(
            manifest,
            required_artifact_kinds=required_artifact_kinds,
            required_roles=required_roles,
            required_contents=required_contents,
        ):
            continue
        committed_candidates.append((step, step_dir, manifest))

    if committed_candidates:
        committed_candidates.sort(key=lambda item: item[0], reverse=True)
        best_step, best_dir, _ = committed_candidates[0]
        if repair_tracker:
            tracker_file = os.path.join(root_path, TRACKER_FILENAME)
            current_tracker_step = None
            try:
                if os.path.isfile(tracker_file):
                    with open(tracker_file, "rb") as f:
                        current_tracker_step = int(f.read().decode("utf-8").strip())
            except (OSError, ValueError):
                current_tracker_step = None
            if current_tracker_step != best_step:
                try:
                    atomic_write_text(tracker_file, str(best_step))
                except OSError as exc:
                    logger.warning("Failed to repair checkpoint tracker %s: %s", tracker_file, exc)
        return best_dir

    # Legacy fallback: read tracker safely without crashing on empty/corrupted files.
    tracker_file = os.path.join(root_path, TRACKER_FILENAME)
    if not os.path.isfile(tracker_file):
        return None
    try:
        with open(tracker_file, "rb") as f:
            raw = f.read().decode("utf-8").strip()
        if not raw:
            return None
        iteration = int(raw)
    except (OSError, ValueError):
        logger.warning("Ignoring corrupted checkpoint tracker file: %s", tracker_file)
        return None

    legacy_dir = os.path.join(root_path, directory_format.format(iteration))
    if os.path.isdir(legacy_dir):
        return legacy_dir
    return None
