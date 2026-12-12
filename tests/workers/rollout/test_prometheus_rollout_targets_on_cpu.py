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
import threading
from types import SimpleNamespace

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
