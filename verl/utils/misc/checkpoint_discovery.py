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
            remaining = memoryview(content.encode("utf-8"))
            while remaining:
                written = os.write(fd, remaining)
                if written == 0:
                    raise OSError("Checkpoint metadata write made no progress")
                remaining = remaining[written:]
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


def _complete_unindexed_weights(names: set[str], suffix: str) -> bool:
    """Check each numbered shard family independently of other weight files."""
    if not names:
        return False
    groups: dict[str, list[tuple[int, int]]] = {}
    for name in names:
        match = re.fullmatch(r"(.+)-([0-9]+)-of-([0-9]+)", name.removesuffix(suffix))
        if match:
            stem, part, total = match.groups()
            groups.setdefault(stem, []).append((int(part), int(total)))
    for shards in groups.values():
        if any(total != len(shards) for _, total in shards):
            return False
        if {part for part, _ in shards} != set(range(1, len(shards) + 1)):
            return False
    return True


def _has_hf_weights(manifest: dict[str, Any], role: str, step_dir: Optional[str]) -> bool:
    """Require full model files directly under this role's HF export directory."""
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or role not in ("actor", "critic"):
        return False
    prefix = f"{role}/model/huggingface/"
    listed = set()
    files = set()
    for entry in artifacts:
        path = entry.get("relpath") if isinstance(entry, dict) else None
        if not isinstance(path, str) or not path.startswith(prefix):
            continue
        name = path[len(prefix) :]
        if (
            "/" in name
            or name.startswith((".", "adapter_", "adapter."))
            or not name.endswith((".safetensors", ".bin", ".index.json"))
        ):
            continue
        listed.add(name)
        if step_dir is not None:
            try:
                full_path = os.path.join(step_dir, path)
                if not os.path.isfile(full_path):
                    continue
                size = os.path.getsize(full_path)
            except (OSError, ValueError):
                continue
            if not size or size != entry.get("size_bytes", size):
                continue
        elif entry.get("size_bytes") == 0:
            continue
        files.add(name)

    for stem, suffix in (("model", ".safetensors"), ("pytorch_model", ".bin")):
        index = stem + suffix + ".index.json"
        if index in listed:
            if index not in files or step_dir is None:
                continue
            try:
                with open(os.path.join(step_dir, prefix, index), encoding="utf-8") as stream:
                    data = json.load(stream)
            except (OSError, ValueError):
                continue
            weights = data.get("weight_map") if isinstance(data, dict) else None
            if (
                isinstance(weights, dict)
                and weights
                and all(isinstance(name, str) and name.endswith(suffix) and name in files for name in weights.values())
            ):
                return True
            continue

        # Bridge preserves source filenames. The committed inventory is the
        # only record of the complete set when the source had no index.
        names = {name for name in listed if name.endswith(suffix)}
        if suffix == ".bin":
            names = {name for name in names if re.fullmatch(r"pytorch_model(-[0-9]{5}-of-[0-9]{5})?\.bin", name)}
        if names.issubset(files) and _complete_unindexed_weights(names, suffix):
            return True
    return False


def _manifest_matches_requirements(
    manifest: dict[str, Any],
    required_artifact_kinds: Optional[tuple[str, ...]] = None,
    required_roles: Optional[tuple[str, ...]] = None,
    required_contents: Optional[tuple[str, ...]] = None,
    required_contents_by_role: Optional[dict[str, tuple[str | frozenset[str], ...]]] = None,
    step_dir: Optional[str] = None,
) -> bool:
    if required_artifact_kinds is not None:
        if manifest.get("artifact_kind") not in required_artifact_kinds:
            return False
    participants = manifest.get("participants", [])
    if not isinstance(participants, list):
        return False
    requirements = required_contents_by_role or {}
    present_roles = set()
    checked_hf_layout = set()
    for participant in participants:
        if not isinstance(participant, dict) or not isinstance(participant.get("role"), str):
            return False
        role = participant["role"]
        present_roles.add(role)
        contents = participant.get("saved_contents", ())
        if not isinstance(contents, list | tuple) or not all(isinstance(item, str) for item in contents):
            return False
        if role in ("actor", "critic") and required_contents and not set(required_contents).issubset(contents):
            return False
        for required in requirements.get(role, ()):
            if isinstance(required, str):
                if required not in contents:
                    return False
            elif participant.get("backend") != "megatron_dist" or required.isdisjoint(contents):
                return False
            elif role not in checked_hf_layout:
                if not _has_hf_weights(manifest, role, step_dir):
                    return False
                checked_hf_layout.add(role)
    if not present_roles.issuperset(required_roles or ()) or not present_roles.issuperset(requirements):
        return False
    return True


def read_tracker_step(root_path: str) -> Optional[int]:
    """Read the legacy completion marker, ignoring absent or damaged trackers."""
    tracker = os.path.join(root_path, TRACKER_FILENAME)
    if not os.path.isfile(tracker):
        return None
    try:
        with open(tracker, encoding="utf-8") as f:
            step = int(f.read().strip())
        return step if step >= 0 else None
    except (OSError, ValueError):
        return None


def discover_latest_checkpoint(
    root_path: str,
    directory_format: str = "global_step_{}",
    *,
    required_artifact_kinds: Optional[tuple[str, ...]] = None,
    required_roles: Optional[tuple[str, ...]] = None,
    required_contents: Optional[tuple[str, ...]] = None,
    required_contents_by_role: Optional[dict[str, tuple[str | frozenset[str], ...]]] = None,
    repair_tracker: bool = True,
) -> Optional[str]:
    """Discover the highest recoverable checkpoint in root_path.

    A coordinated epoch must pass manifest validation even if the tracker
    points to it. A legacy epoch competes by step only when the tracker
    explicitly marks it complete and the directory contains no manifest.
    """
    if root_path is None or not os.path.isdir(root_path):
        return None

    prefix, _, suffix = directory_format.partition("{}")
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+){re.escape(suffix)}$")

    best_step = -1
    best_dir = None
    tracker_step = read_tracker_step(root_path)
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
        if step <= best_step or not os.path.isdir(step_dir) or os.path.islink(step_dir):
            continue
        manifest = read_commit_manifest(step_dir)
        if manifest is None:
            if step == tracker_step and not os.path.lexists(os.path.join(step_dir, COMMIT_FILENAME)):
                best_step, best_dir = step, step_dir
            continue
        if manifest.get("global_step") != step:
            continue
        if not _manifest_matches_requirements(
            manifest,
            required_artifact_kinds=required_artifact_kinds,
            required_roles=required_roles,
            required_contents=required_contents,
            required_contents_by_role=required_contents_by_role,
            step_dir=step_dir,
        ):
            continue
        best_step, best_dir = step, step_dir

    if best_dir is not None and repair_tracker and tracker_step != best_step:
        tracker_file = os.path.join(root_path, TRACKER_FILENAME)
        try:
            atomic_write_text(tracker_file, str(best_step))
        except OSError as exc:
            logger.warning("Failed to repair checkpoint tracker %s: %s", tracker_file, exc)
    return best_dir
