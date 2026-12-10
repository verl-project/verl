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
import sys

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


def _get_rollout_targets(config_file: str, server_addresses: list[str]) -> list[str]:
    """Merge new rollout server addresses into the existing Prometheus rollout targets."""
    import yaml

    try:
        with open(config_file) as f:
            existing_config = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        existing_config = {}

    existing_targets: list[str] = []
    if isinstance(existing_config, dict):
        for scrape_config in existing_config.get("scrape_configs", []):
            if not isinstance(scrape_config, dict) or scrape_config.get("job_name") != "rollout":
                continue
            for static_config in scrape_config.get("static_configs", []):
                if isinstance(static_config, dict):
                    existing_targets.extend(static_config.get("targets", []))

    return list(dict.fromkeys([*existing_targets, *server_addresses]))


def _write_rollout_prometheus_config(
    config_path: str, server_addresses: list[str], caller_targets: list[str]
) -> list[str]:
    """Write the Prometheus config at ``config_path``; return its rollout targets.

    Runs on the node that owns the file. The existing rollout targets are merged
    here, not on the caller's node: the caller can run on any node, and its own
    copy of the file knows nothing about the targets this node already scrapes.
    ``caller_targets`` are the rollout targets of the caller's copy, so nothing
    known there is lost either.
    """
    import yaml

    rollout_targets = _get_rollout_targets(config_path, [*server_addresses, *caller_targets])
    prometheus_config_json = {
        "global": {"scrape_interval": "10s", "evaluation_interval": "10s"},
        "scrape_configs": [
            {
                "job_name": "ray",
                "file_sd_configs": [{"files": ["/tmp/ray/prom_metrics_service_discovery.json"]}],
            },
            {"job_name": "rollout", "static_configs": [{"targets": rollout_targets}]},
        ],
    }
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, "w") as f:
        yaml.dump(prometheus_config_json, f, default_flow_style=False, indent=2)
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
