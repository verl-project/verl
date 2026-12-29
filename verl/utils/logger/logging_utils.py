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

import asyncio
import logging
import os
import shutil
import stat
import sys
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

import torch


def configure_verl_logging() -> None:
    """Isolate verl logs from root logger changes in the current process."""
    level = os.getenv("VERL_LOGGING_LEVEL", "INFO")
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter("%(levelname)s:%(asctime)s:%(message)s"))

    verl_logger = logging.getLogger("verl")
    verl_logger.handlers = [handler]
    verl_logger.setLevel(level)
    verl_logger.propagate = False


def set_basic_config(level):
    """
    This function sets the global logging format and level. It will be called when import verl
    """
    logging.basicConfig(format="%(levelname)s:%(asctime)s:%(message)s", level=level)


def log_to_file(string):
    """Print ``string`` and append it to ``logs/log_<rank>`` if ``logs/`` exists."""
    print(string)
    if os.path.isdir("logs"):
        with open(f"logs/log_{torch.distributed.get_rank()}", "a+") as f:
            f.write(string + "\n")


def _read_prometheus_config(config_file: str) -> tuple[dict, list[str]]:
    """Read the node's config and its distinct rollout targets in discovery order."""
    import yaml

    def read_list(section: dict, key: str, item_type: type) -> list:
        items = section.get(key)
        if items is None:
            return []
        if not isinstance(items, list) or not all(isinstance(item, item_type) for item in items):
            raise ValueError(f"Expected {key} to be a list of {item_type.__name__} values")
        return items

    try:
        with open(config_file, encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        config = None

    if config is not None and not isinstance(config, dict):
        raise ValueError("Expected a mapping in the Prometheus configuration")
    if not config:
        config = {
            "global": {"scrape_interval": "10s", "evaluation_interval": "10s"},
            "scrape_configs": [
                {"job_name": "ray", "file_sd_configs": [{"files": ["/tmp/ray/prom_metrics_service_discovery.json"]}]}
            ],
        }
    existing_targets: list[str] = []
    for scrape_config in read_list(config, "scrape_configs", dict):
        if scrape_config.get("job_name") != "rollout":
            continue
        for group in read_list(scrape_config, "static_configs", dict):
            existing_targets.extend(read_list(group, "targets", str))
    return config, list(dict.fromkeys(existing_targets))


def _get_rollout_targets(config_file: str, server_addresses: list[str]) -> list[str]:
    """Collect caller targets on a best-effort basis without overwriting unreadable files."""
    import yaml

    try:
        _, existing_targets = _read_prometheus_config(config_file)
    except (OSError, ValueError, yaml.YAMLError):
        existing_targets = []
    return list(dict.fromkeys([*existing_targets, *server_addresses]))


@contextmanager
def _lock_prometheus_config(path: Path) -> Iterator[None]:
    """Serialize writers, including peers sharing an existing configuration."""
    from filelock import FileLock

    lock_path = f"{path}.lock"
    # FileLock applies an explicit mode even when masked by umask. Keep its OS defaults
    # unless the config already grants write access to other accounts.
    mode = 0
    with suppress(FileNotFoundError):
        mode = path.stat().st_mode
    lock = FileLock(lock_path, mode=0o600 | (mode & 0o066)) if mode & 0o022 else FileLock(lock_path)
    with ExitStack() as stack:
        try:
            stack.enter_context(lock)
        except PermissionError:
            # An older writer may have left a readable 0644 lock. Take the same Unix
            # flock on its inode without replacing it or bypassing sticky-directory checks.
            if os.name != "posix" or path.parent.stat().st_mode & stat.S_ISVTX:
                raise
            import fcntl

            fd = os.open(lock_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            stack.callback(os.close, fd)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield


def _copy_prometheus_access(path: Path, tmp: Path) -> None:
    """Keep the original mode even where changing group or copying ACLs is unsupported."""
    if hasattr(os, "chown"):
        with suppress(OSError):
            os.chown(tmp, -1, path.stat().st_gid)
    shutil.copymode(path, tmp)
    # chmod changes the POSIX ACL mask, so restore the ACL last.
    if hasattr(os, "getxattr"):
        with suppress(OSError):
            acl = "system.posix_acl_access"
            if acl in os.listxattr(path):
                os.setxattr(tmp, acl, os.getxattr(path, acl))
            elif acl in os.listxattr(tmp):
                os.removexattr(tmp, acl)


def _write_rollout_prometheus_config(
    config_path: str, server_addresses: list[str], caller_targets: list[str]
) -> list[str]:
    """Write the Prometheus config at ``config_path``; return its rollout targets.

    Runs on the node that owns the file. The existing rollout targets are merged
    here, not on the caller's node: the caller can run on any node, and its own
    copy of the file knows nothing about the targets this node already scrapes.
    ``caller_targets`` are the rollout targets of the caller's copy, so nothing
    known there is lost either. Keep the node's discovery paths, other scrape
    jobs and labeled target groups intact. Serialize registrations across processes
    and replace the file atomically so readers only see complete configurations.
    """
    import yaml

    # Resolve once so a symlink and its target use the same lock and the link survives replacement.
    path = Path(config_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock_prometheus_config(path):
        config, existing = _read_prometheus_config(str(path))
        rollout_targets = list(dict.fromkeys([*existing, *server_addresses, *caller_targets]))
        new_targets = rollout_targets[len(existing) :]
        if not new_targets:
            return rollout_targets

        jobs = config.get("scrape_configs") or []
        rollout = next((job for job in jobs if isinstance(job, dict) and job.get("job_name") == "rollout"), None)
        if rollout is None:
            rollout = {"job_name": "rollout"}
            config["scrape_configs"] = [*jobs, rollout]
        # Keep labels on their existing groups and avoid mutating YAML aliases shared with other jobs.
        groups = rollout.get("static_configs") or []
        rollout["static_configs"] = [*groups, {"targets": new_targets}]

        # A private directory keeps the draft hidden while normal file creation
        # honors the process umask and the directory's default ACL on the same filesystem.
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            tmp = Path(directory) / path.name
            with tmp.open("x", encoding="utf-8") as f:
                yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
            if path.exists():
                _copy_prometheus_access(path, tmp)
            os.replace(tmp, path)
        return rollout_targets


def _submit_prometheus_config_writes(config, server_addresses: list[str], caller_targets: list[str]) -> list:
    """Submit the config-file write of one update on every node; return their tasks.

    ``caller_targets`` are the rollout targets of the caller's copy of the config
    file. The caller reads them before submitting, so that an event loop can
    move that read off itself.
    """
    import ray

    @ray.remote(num_cpus=0)
    def write_config_file(config_path, server_addresses, caller_targets):
        return _write_rollout_prometheus_config(config_path, server_addresses, caller_targets)

    return [
        write_config_file.options(resources={"node:" + node["NodeManagerAddress"]: 0.001}).remote(
            config.file, server_addresses, caller_targets
        )
        for node in ray.nodes()
        if node["Alive"]
    ]


def _submit_prometheus_reloads(config) -> list:
    """Submit the Prometheus reload of one update on every node; return their tasks."""
    import ray

    @ray.remote(num_cpus=0)
    def reload_prometheus(port):
        import socket
        import subprocess

        hostname = socket.gethostname()
        ip_address = socket.gethostbyname(hostname)
        reload_url = f"http://{ip_address}:{port}/-/reload"
        try:
            subprocess.run(["curl", "-X", "POST", reload_url], capture_output=True, text=True, timeout=10)
            print(f"Reloading Prometheus on node: {reload_url}")
        except Exception:
            pass

    return [
        reload_prometheus.options(resources={"node:" + node["NodeManagerAddress"]: 0.001}).remote(config.port)
        for node in ray.nodes()
        if node["Alive"]
    ]


def update_prometheus_config(config, server_addresses: list[str], rollout_name: str | None = None):
    """Update Prometheus configuration file with server addresses and reload on first node.

    Existing rollout targets are preserved on every node: each node's file is
    merged where it lives.
    """
    import ray

    logger = logging.getLogger(__name__)
    if not server_addresses:
        logger.warning("No server addresses available to update Prometheus config")
        return

    try:
        ray.get(_submit_prometheus_config_writes(config, server_addresses, _get_rollout_targets(config.file, [])))

        server_type = rollout_name.upper() if rollout_name else "rollout"
        print(f"Updated Prometheus configuration at {config.file} with {len(server_addresses)} {server_type} servers")

        ray.get(_submit_prometheus_reloads(config))

    except Exception as e:
        logger.error(f"Failed to update Prometheus configuration: {e}")


async def update_prometheus_config_async(config, server_addresses: list[str], rollout_name: str | None = None):
    """Update the Prometheus configuration without blocking the event loop.

    Same as :func:`update_prometheus_config`, for callers that run an event
    loop: the tasks of each node are awaited instead of waited for with
    ``ray.get``.
    """
    logger = logging.getLogger(__name__)
    if not server_addresses:
        logger.warning("No server addresses available to update Prometheus config")
        return

    try:
        caller_targets = await asyncio.to_thread(_get_rollout_targets, config.file, [])
        await asyncio.gather(*_submit_prometheus_config_writes(config, server_addresses, caller_targets))

        server_type = rollout_name.upper() if rollout_name else "rollout"
        print(f"Updated Prometheus configuration at {config.file} with {len(server_addresses)} {server_type} servers")

        await asyncio.gather(*_submit_prometheus_reloads(config))

    except Exception as e:
        logger.error(f"Failed to update Prometheus configuration: {e}")
