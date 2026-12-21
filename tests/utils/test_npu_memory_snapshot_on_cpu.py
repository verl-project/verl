import os

import pytest

from verl.utils import npu_memory_snapshot


def test_snapshot_is_disabled_without_environment(monkeypatch):
    monkeypatch.delenv("VERL_NPU_MEMORY_SNAPSHOT_DIR", raising=False)
    monkeypatch.delenv("VERL_NPU_MEMORY_SNAPSHOT_MARKER", raising=False)

    assert not npu_memory_snapshot.npu_memory_snapshot_enabled()
    with npu_memory_snapshot.maybe_npu_memory_snapshot("test"):
        pass


def test_snapshot_marker_enables_sibling_directory(monkeypatch, tmp_path):
    marker = tmp_path / "enable_snapshot"
    marker.touch()
    monkeypatch.delenv("VERL_NPU_MEMORY_SNAPSHOT_DIR", raising=False)
    monkeypatch.setenv("VERL_NPU_MEMORY_SNAPSHOT_MARKER", str(marker))

    assert npu_memory_snapshot.npu_memory_snapshot_enabled()
    assert npu_memory_snapshot._snapshot_dir() == os.path.join(str(tmp_path), "npu_mem_snapshots")


def test_explicit_snapshot_directory_wins(monkeypatch, tmp_path):
    marker = tmp_path / "enable_snapshot"
    marker.touch()
    explicit = tmp_path / "explicit"
    monkeypatch.setenv("VERL_NPU_MEMORY_SNAPSHOT_DIR", str(explicit))
    monkeypatch.setenv("VERL_NPU_MEMORY_SNAPSHOT_MARKER", str(marker))

    assert npu_memory_snapshot._snapshot_dir() == str(explicit)
