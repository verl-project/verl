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

import os
from pathlib import Path

import pytest

import verl.utils.misc.fs as fs


def test_record_and_check_directory_structure(tmp_path):
    # Create test directory structure
    test_dir = tmp_path / "test_dir"
    test_dir.mkdir()
    (test_dir / "file1.txt").write_text("test")
    (test_dir / "subdir").mkdir()
    (test_dir / "subdir" / "file2.txt").write_text("test")

    # Create structure record
    record_file = fs._record_directory_structure(test_dir)

    # Verify record file exists
    assert os.path.exists(record_file)

    # Initial check should pass
    assert fs._check_directory_structure(test_dir, record_file) is True

    # Modify structure and verify check fails
    (test_dir / "new_file.txt").write_text("test")
    assert fs._check_directory_structure(test_dir, record_file) is False


def test_copy_from_hdfs_with_mocks(tmp_path, monkeypatch):
    # Mock HDFS dependencies
    monkeypatch.setattr(fs, "is_non_local", lambda path: True)

    # side_effect will simulate the copy by creating parent dirs + empty file
    def fake_copy(src: str, dst: str, *args, **kwargs):
        dst_path = Path(dst)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(b"")  # touch an empty file

    monkeypatch.setattr(fs, "copy", fake_copy)  # Mock actual HDFS copy

    # Test parameters
    test_cache = tmp_path / "cache"
    hdfs_path = "hdfs://test/path/file.txt"

    # Test initial copy
    local_path = fs.copy_to_local(hdfs_path, cache_dir=test_cache)
    expected_path = os.path.join(test_cache, fs.md5_encode(hdfs_path), os.path.basename(hdfs_path))
    assert local_path == expected_path
    assert os.path.exists(local_path)


def test_always_recopy_flag(tmp_path, monkeypatch):
    # Mock HDFS dependencies
    monkeypatch.setattr(fs, "is_non_local", lambda path: True)

    copy_call_count = 0

    def fake_copy(src: str, dst: str, *args, **kwargs):
        nonlocal copy_call_count
        copy_call_count += 1
        dst_path = Path(dst)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(b"")

    monkeypatch.setattr(fs, "copy", fake_copy)  # Mock actual HDFS copy

    test_cache = tmp_path / "cache"
    hdfs_path = "hdfs://test/path/file.txt"

    # Initial copy (always_recopy=False)
    fs.copy_to_local(hdfs_path, cache_dir=test_cache)
    assert copy_call_count == 1

    # Force recopy (always_recopy=True)
    fs.copy_to_local(hdfs_path, cache_dir=test_cache, always_recopy=True)
    assert copy_call_count == 2

    # Subsequent normal call (always_recopy=False)
    fs.copy_to_local(hdfs_path, cache_dir=test_cache)
    assert copy_call_count == 2  # Should not increment


@pytest.mark.parametrize("cached_before", [False, True], ids=["first_download", "repair_of_incomplete_cache"])
def test_failed_directory_copy_is_not_cached(tmp_path, monkeypatch, cached_before):
    """hdfs_io.copy returns False on failure; the files copied before it must not be taken for the whole model."""
    hdfs_path = "hdfs://test/path/model"
    all_files = ["config.json", "model-00001.safetensors", "model-00002.safetensors"]
    healthy = True

    def fake_copy(src: str, dst: str, *args, **kwargs):
        os.makedirs(dst, exist_ok=True)
        for name in all_files if healthy else all_files[:1]:
            (Path(dst) / name).write_text(name)
        return healthy

    monkeypatch.setattr(fs, "copy", fake_copy)

    if cached_before:
        local_path = fs.copy_to_local(hdfs_path, cache_dir=tmp_path)
        os.remove(os.path.join(local_path, all_files[-1]))

    healthy = False
    with pytest.raises(RuntimeError, match="Failed to copy"):
        fs.copy_to_local(hdfs_path, cache_dir=tmp_path)

    healthy = True
    local_path = fs.copy_to_local(hdfs_path, cache_dir=tmp_path)
    assert set(all_files) <= set(os.listdir(local_path))


def test_failed_file_copy_is_not_cached(tmp_path, monkeypatch):
    hdfs_path = "hdfs://test/path/train.parquet"
    healthy = False

    def fake_copy(src: str, dst: str, *args, **kwargs):
        Path(dst).write_text("complete" if healthy else "par")
        return healthy

    monkeypatch.setattr(fs, "copy", fake_copy)
    with pytest.raises(RuntimeError, match="Failed to copy"):
        fs.copy_to_local(hdfs_path, cache_dir=tmp_path)

    healthy = True
    assert Path(fs.copy_to_local(hdfs_path, cache_dir=tmp_path)).read_text() == "complete"
