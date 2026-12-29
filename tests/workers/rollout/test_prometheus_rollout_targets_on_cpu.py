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

import asyncio
import multiprocessing
import os
import shutil
import stat
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, patch

import pytest
import ray
import yaml

from verl.utils.logger import logging_utils
from verl.utils.logger.logging_utils import _get_rollout_targets, _write_rollout_prometheus_config


def _write_prometheus_config(path, rollout_targets):
    config = {
        "global": {"scrape_interval": "10s"},
        "scrape_configs": [
            {"job_name": "ray", "file_sd_configs": [{"files": ["/tmp/ray/prom_metrics_service_discovery.json"]}]},
            {"job_name": "rollout", "static_configs": [{"targets": rollout_targets}]},
        ],
    }
    path.write_text(yaml.safe_dump(config))


def test_merges_new_targets_with_existing_rollout_targets(tmp_path):
    config_file = tmp_path / "prometheus.yml"
    _write_prometheus_config(config_file, ["127.0.0.1:8000"])

    targets = _get_rollout_targets(str(config_file), ["127.0.0.1:8001"])

    assert targets == ["127.0.0.1:8000", "127.0.0.1:8001"]


def test_missing_config_file_returns_only_new_targets(tmp_path):
    config_file = tmp_path / "missing.yml"

    targets = _get_rollout_targets(str(config_file), ["127.0.0.1:8000"])

    assert targets == ["127.0.0.1:8000"]


def test_merge_deduplicates_targets_and_preserves_order(tmp_path):
    config_file = tmp_path / "prometheus.yml"
    _write_prometheus_config(config_file, ["127.0.0.1:8000", "127.0.0.1:8001"])

    targets = _get_rollout_targets(str(config_file), ["127.0.0.1:8001", "127.0.0.1:8002"])

    assert targets == ["127.0.0.1:8000", "127.0.0.1:8001", "127.0.0.1:8002"]


def test_malformed_config_file_returns_only_new_targets(tmp_path):
    config_file = tmp_path / "prometheus.yml"
    config_file.write_text("{invalid yaml")

    targets = _get_rollout_targets(str(config_file), ["127.0.0.1:8000"])

    assert targets == ["127.0.0.1:8000"]


def test_write_merges_where_the_file_lives_and_keeps_the_callers_targets(tmp_path):
    """The merge runs on the node that holds the file. A target only that node's
    file knows, and a target only the caller's file knew, both survive."""
    config_file = tmp_path / "prometheus.yml"
    _write_prometheus_config(config_file, ["10.0.0.9:8000"])

    targets = _write_rollout_prometheus_config(str(config_file), ["10.0.0.1:8000"], ["10.0.0.5:8000"])

    assert targets == ["10.0.0.9:8000", "10.0.0.1:8000", "10.0.0.5:8000"]
    assert _get_rollout_targets(str(config_file), []) == targets


def test_write_on_a_node_without_a_file_distributes_the_callers_targets(tmp_path):
    config_file = tmp_path / "sub" / "prometheus.yml"

    targets = _write_rollout_prometheus_config(str(config_file), ["10.0.0.1:8000"], ["10.0.0.5:8000"])

    assert targets == ["10.0.0.1:8000", "10.0.0.5:8000"]
    assert _get_rollout_targets(str(config_file), []) == targets
    assert yaml.safe_load(config_file.read_text())["scrape_configs"][0] == {
        "job_name": "ray",
        "file_sd_configs": [{"files": ["/tmp/ray/prom_metrics_service_discovery.json"]}],
    }


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize(("mask", "mode"), [(0o022, 0o644), (0o027, 0o640), (0o002, 0o664)])
def test_new_config_and_lock_respect_umask(tmp_path: Path, mask: int, mode: int) -> None:
    config_file = tmp_path / "prometheus.yml"
    lock_file = tmp_path / "prometheus.yml.lock"
    # Keep the process-wide umask change out of the test runner.
    with multiprocessing.Pool(1, initializer=os.umask, initargs=(mask,)) as writer:
        writer.apply(_write_rollout_prometheus_config, (str(config_file), ["first:8000"], []))

    assert stat.S_IMODE(config_file.stat().st_mode) == mode
    assert stat.S_IMODE(lock_file.stat().st_mode) == mode
    _write_rollout_prometheus_config(str(config_file), ["second:8000"], [])
    assert _get_rollout_targets(str(config_file), []) == ["first:8000", "second:8000"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_shared_config_keeps_its_mode_and_allows_group_writers(tmp_path: Path) -> None:
    config_file = tmp_path / "prometheus.yml"
    config_file.touch()
    config_file.chmod(0o664)
    group = config_file.stat().st_gid

    with patch("os.chown", side_effect=PermissionError) as chown:
        _write_rollout_prometheus_config(str(config_file), ["first:8000"], [])

    chown.assert_called_once_with(ANY, -1, group)
    assert stat.S_IMODE(config_file.stat().st_mode) == 0o664
    assert stat.S_IMODE((tmp_path / "prometheus.yml.lock").stat().st_mode) == 0o664


@pytest.mark.skipif(not hasattr(os, "getxattr") or not shutil.which("setfacl"), reason="POSIX ACLs unavailable")
@pytest.mark.parametrize("named_reader", [True, False])
def test_write_preserves_config_acl(tmp_path: Path, named_reader: bool) -> None:
    config_file = tmp_path / "prometheus.yml"
    config_file.touch()
    config_file.chmod(0o640)
    # A new directory default must not grant a reader access to an older config.
    reader = "u:65534:r--,g::---,m::r--,o::---"
    args = ["-m", reader, str(config_file)] if named_reader else ["-dm", reader, str(tmp_path)]
    result = subprocess.run(["setfacl", *args], capture_output=True, text=True)
    if result.returncode:
        pytest.skip(result.stderr)
    attr = "system.posix_acl_access"
    acl = os.getxattr(config_file, attr) if named_reader else None
    before = config_file.stat()

    _write_rollout_prometheus_config(str(config_file), ["actor:8000"], [])

    assert config_file.stat().st_ino != before.st_ino
    assert config_file.stat().st_gid == before.st_gid
    assert stat.S_IMODE(config_file.stat().st_mode) == 0o640
    if named_reader:
        assert os.getxattr(config_file, attr) == acl
    else:
        assert attr not in os.listxattr(config_file)


@pytest.mark.skipif(os.name != "posix", reason="Unix file locks")
def test_second_writer_can_lock_a_read_only_legacy_lock(tmp_path: Path) -> None:
    import fcntl

    config_file = tmp_path / "prometheus.yml"
    lock_file = tmp_path / "prometheus.yml.lock"
    _write_prometheus_config(config_file, ["first:8000"])
    config_file.chmod(0o664)
    lock_file.touch()
    lock_file.chmod(0o644)
    original = lock_file.stat()

    replace = os.replace

    def replace_while_locked(src: Path, dst: Path) -> None:
        with lock_file.open("rb") as peer, pytest.raises(BlockingIOError):
            fcntl.flock(peer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replace(src, dst)

    # Model a second UID that can read the lock but cannot open it read-write.
    with patch("filelock.FileLock.acquire", side_effect=PermissionError), patch("os.replace", replace_while_locked):
        targets = _write_rollout_prometheus_config(str(config_file), ["second:8000"], [])

    assert targets == ["first:8000", "second:8000"]
    assert lock_file.stat().st_ino == original.st_ino


def _custom_prometheus_config() -> dict:
    # Ray generates the discovery path from its configured temporary directory.
    ray_job = {"job_name": "ray", "file_sd_configs": [{"files": ["custom/prom_metrics_service_discovery.json"]}]}
    node_job = {"job_name": "node", "static_configs": [{"targets": ["node:9100"]}]}
    return {"global": {"scrape_interval": "30s"}, "scrape_configs": [ray_job, node_job]}


def test_write_preserves_node_local_scrape_config(tmp_path: Path) -> None:
    config_file = tmp_path / "prometheus.yml"
    config = _custom_prometheus_config()
    config_file.write_text(yaml.safe_dump(config))

    _write_rollout_prometheus_config(str(config_file), ["worker:8000"], [])

    config["scrape_configs"].append({"job_name": "rollout", "static_configs": [{"targets": ["worker:8000"]}]})
    assert yaml.safe_load(config_file.read_text()) == config


def test_write_preserves_labeled_rollout_targets(tmp_path: Path) -> None:
    config_file = tmp_path / "prometheus.yml"
    # These jobs share a YAML alias for the teacher's target group.
    groups = [{"targets": ["teacher:8000"], "labels": {"pool": "teacher"}}]
    rollout = {"job_name": "rollout", "metrics_path": "/stats", "static_configs": groups}
    other = {"job_name": "health", "static_configs": groups}
    config_file.write_text(yaml.safe_dump({"scrape_configs": [rollout, other]}))

    for _ in range(2):
        targets = _write_rollout_prometheus_config(
            str(config_file), ["actor:8000", "teacher:8000"], ["caller:8000", "actor:8000"]
        )
        assert targets == ["teacher:8000", "actor:8000", "caller:8000"]

    rollout["static_configs"] = [*groups, {"targets": ["actor:8000", "caller:8000"]}]
    assert yaml.safe_load(config_file.read_text()) == {"scrape_configs": [rollout, other]}


@pytest.mark.parametrize(("contents", "error"), [("{invalid yaml", yaml.YAMLError), ("[]", ValueError)])
def test_write_rejects_malformed_config_without_replacing_it(
    tmp_path: Path, contents: str, error: type[Exception]
) -> None:
    config_file = tmp_path / "prometheus.yml"
    config_file.write_text(contents)

    with pytest.raises(error):
        _write_rollout_prometheus_config(str(config_file), ["actor:8000"], [])

    assert config_file.read_text() == contents


@pytest.mark.parametrize("field", ["scrape_configs", "static_configs", "targets"])
@pytest.mark.parametrize("invalid", [{"targets": ["teacher:8000"]}, "bad", 123, {}, [None], [123], [["nested"]]])
def test_invalid_nested_config_is_never_overwritten(tmp_path: Path, field: str, invalid: object) -> None:
    config_file = tmp_path / "prometheus.yml"
    config = {field: invalid}
    if field == "targets":
        config = {"static_configs": [config]}
    if field != "scrape_configs":
        config = {"scrape_configs": [{"job_name": "rollout", **config}]}
    contents = yaml.safe_dump(config).encode()
    config_file.write_bytes(contents)

    assert _get_rollout_targets(str(config_file), ["actor:8000"]) == ["actor:8000"]
    with pytest.raises(ValueError, match=field):
        _write_rollout_prometheus_config(str(config_file), ["actor:8000"], [])
    assert config_file.read_bytes() == contents


def test_relative_config_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _write_rollout_prometheus_config("prometheus.yml", ["actor:8000"], [])
    assert _get_rollout_targets("prometheus.yml", []) == ["actor:8000"]


@pytest.mark.parametrize("operation", ["yaml.safe_dump", "os.replace"])
def test_failed_write_leaves_original_file_and_no_temporary_file(tmp_path: Path, operation: str) -> None:
    config_file = tmp_path / "prometheus.yml"
    _write_prometheus_config(config_file, ["teacher:8000"])
    before = config_file.read_bytes()

    with patch(operation, side_effect=OSError("write failed")), pytest.raises(OSError, match="write failed"):
        _write_rollout_prometheus_config(str(config_file), ["actor:8000"], [])

    assert config_file.read_bytes() == before
    assert [p for p in tmp_path.iterdir() if p.suffix != ".lock"] == [config_file]


def test_concurrent_registrations_keep_config_and_all_targets(tmp_path: Path) -> None:
    config_file = tmp_path / "prometheus.yml"
    config = _custom_prometheus_config()
    config_file.write_text(yaml.safe_dump(config))
    targets = [f"worker-{i}:8000" for i in range(40)]

    def read_jobs() -> list[dict]:
        snapshot = yaml.safe_load(config_file.read_text())
        assert snapshot and snapshot["global"] == config["global"]
        assert snapshot["scrape_configs"][:2] == config["scrape_configs"]
        return snapshot["scrape_configs"]

    with multiprocessing.Pool(4) as pool:
        writes = pool.starmap_async(
            _write_rollout_prometheus_config, [(str(config_file), [target], []) for target in targets], chunksize=1
        )
        # An unlocked reader, like Prometheus on reload, must always see a complete configuration.
        for _ in range(100):
            read_jobs()
            if writes.ready():
                break
        writes.get(timeout=30)

    rollout = read_jobs()[2]
    assert rollout["job_name"] == "rollout"
    assert sorted(t for group in rollout["static_configs"] for t in group["targets"]) == sorted(targets)


@pytest.mark.parametrize("on_an_event_loop", [False, True])
def test_update_passes_the_callers_targets_to_the_per_node_write(tmp_path, monkeypatch, on_an_event_loop):
    """Both updates hand the caller's copy of the config file to the per-node
    write. The one on an event loop reads that copy in a thread."""
    config_file = tmp_path / "prometheus.yml"
    _write_prometheus_config(config_file, ["10.0.0.5:8000"])
    read_on, submitted = [], []

    class _Task:
        def __init__(self, fn=None):
            self.fn = fn

        def options(self, **options):
            return self

        def remote(self, *args):
            submitted.append((self.fn.__name__, args))
            return asyncio.sleep(0)

    read = logging_utils._get_rollout_targets
    monkeypatch.setattr(
        logging_utils, "_get_rollout_targets", lambda *args: read_on.append(threading.get_ident()) or read(*args)
    )
    monkeypatch.setattr(ray, "remote", lambda fn=None, **options: _Task(fn) if fn is not None else _Task)
    monkeypatch.setattr(ray, "get", lambda refs: [ref.close() for ref in refs])
    monkeypatch.setattr(ray, "nodes", lambda: [{"NodeManagerAddress": "10.0.0.9", "Alive": True}])
    config = SimpleNamespace(file=str(config_file), port=9090)

    if on_an_event_loop:
        asyncio.run(logging_utils.update_prometheus_config_async(config, ["10.0.0.1:8000"]))
    else:
        logging_utils.update_prometheus_config(config, ["10.0.0.1:8000"])

    assert read_on and (read_on[0] != threading.get_ident()) == on_an_event_loop
    assert ("write_config_file", (str(config_file), ["10.0.0.1:8000"], ["10.0.0.5:8000"])) in submitted


def test_each_update_with_one_pool_leaves_every_pool_on_every_node(tmp_path, monkeypatch):
    """A pool's registration sends only its own addresses. Each node merges them
    into its own copy of the config file, so the update of the second pool
    keeps the targets of the first one there."""
    files = {
        address: tmp_path / f"node-{index}" / "prometheus.yml"
        for index, address in enumerate(("10.0.0.1", "10.0.0.2"), 1)
    }
    config = SimpleNamespace(file=str(files["10.0.0.1"]), port=9090)

    class _Task:
        """A per-node task: the config write runs on that node's copy of the file."""

        def __init__(self, fn=None):
            self.fn = fn
            self.node = None

        def options(self, **options):
            self.node = next(iter(options["resources"])).removeprefix("node:")
            return self

        def remote(self, *args):
            if self.fn.__name__ == "write_config_file":
                self.fn(str(files[self.node]), *args[1:])
            return asyncio.sleep(0)

    monkeypatch.setattr(ray, "remote", lambda fn=None, **options: _Task(fn) if fn is not None else _Task)
    monkeypatch.setattr(ray, "nodes", lambda: [{"NodeManagerAddress": address, "Alive": True} for address in files])

    async def register_each_pool():
        await logging_utils.update_prometheus_config_async(config, ["10.0.1.1:8000", "10.0.1.1:8001"])
        await logging_utils.update_prometheus_config_async(config, ["10.0.1.2:8000", "10.0.1.2:8001"])

    asyncio.run(register_each_pool())

    for path in files.values():
        assert _get_rollout_targets(str(path), []) == [
            "10.0.1.1:8000",
            "10.0.1.1:8001",
            "10.0.1.2:8000",
            "10.0.1.2:8001",
        ]
