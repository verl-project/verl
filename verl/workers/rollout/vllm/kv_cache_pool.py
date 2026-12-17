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
"""Pure helpers for Mooncake JSON, connector assembly, and master actor."""

import atexit
import json
import logging
import math
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

import ray
from omegaconf import OmegaConf
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from verl.utils.distributed.device import get_device_name
from verl.utils.distributed.net_utils import get_free_port, is_valid_ipv6_address
from verl.workers.config.kv_cache_pool import (
    KVCachePoolConfig,
    MooncakeMasterConfig,
    MooncakeStoreConfig,
)

logger = logging.getLogger(__name__)

_FREE_PORT_ATTEMPTS = 3
_ADDR_IN_USE_MARKS = ("address already in use", "eaddrinuse")
_MASTER_OUTPUT_TAIL_CHARS = 64 * 1024
_ROLE_TO_KV_ROLE = {
    "prefill": "kv_producer",
    "decode": "kv_consumer",
}


def mooncake_json_path(job_id: str) -> str:
    """Return the per-job Mooncake JSON path under the process temp dir."""
    return str(Path(tempfile.gettempdir()) / f"verl_mooncake_{job_id}.json")


def build_mooncake_json(mooncake_store: MooncakeStoreConfig, master_address: str, is_npu: bool) -> dict:
    """Build the Mooncake store JSON payload for GPU or NPU."""
    if is_npu:
        return {
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "device_name": "",
            "master_server_address": master_address,
            "global_segment_size": mooncake_store.global_segment_size,
        }
    return {
        "mode": "embedded",
        "metadata_server": "P2PHANDSHAKE",
        "master_server_address": master_address,
        "global_segment_size": mooncake_store.global_segment_size,
        "local_buffer_size": mooncake_store.local_buffer_size,
        "protocol": mooncake_store.protocol or "rdma",
        "device_name": mooncake_store.device_name,
    }


def build_pd_p2p_connector_config(
    role: str,
    transfer_backend: str,
    mooncake_protocol: str,
    use_ascend_mooncake: bool,
    kv_port: int,
    prefill_tp: int,
    decode_tp: int,
) -> dict:
    """Build a P2P child connector dict."""
    kv_role = _ROLE_TO_KV_ROLE[role]
    if use_ascend_mooncake:
        return {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": kv_role,
            "kv_port": kv_port,
            "kv_connector_extra_config": {
                "prefill": {"dp_size": 1, "tp_size": prefill_tp},
                "decode": {"dp_size": 1, "tp_size": decode_tp},
            },
        }
    if transfer_backend == "nixl":
        return {
            "kv_connector": "NixlConnector",
            "kv_role": kv_role,
        }
    cfg: dict = {
        "kv_connector": "MooncakeConnector",
        "kv_role": kv_role,
    }
    if mooncake_protocol:
        cfg["kv_connector_extra_config"] = {"mooncake_protocol": mooncake_protocol}
    return cfg


def build_pd_store_connector_config(
    role: str,
    is_npu: bool,
    kv_cache_pool: KVCachePoolConfig,
    engine_id: str,
    prefill_tp: int,
    decode_tp: int,
) -> dict:
    """Build the Store child connector dict for GPU or NPU."""
    if not isinstance(engine_id, str) or not engine_id:
        raise ValueError(f"engine_id is required to set lookup_rpc_port, got {engine_id!r}")

    connector = kv_cache_pool.kv_connector
    extra: dict = {}
    if connector.load_async is not None:
        extra["load_async"] = connector.load_async
    if role == "decode" and connector.save_decode_cache:
        extra["save_decode_cache"] = True

    if is_npu:
        extra["backend"] = "mooncake"
        if prefill_tp != decode_tp:
            if role == "prefill":
                extra["decode_tp_size"] = decode_tp
            else:
                extra["prefill_tp_size"] = prefill_tp
        kv_connector = "AscendStoreConnector"
        kv_role = _ROLE_TO_KV_ROLE[role]
    else:
        if prefill_tp != decode_tp:
            extra["store_tp_size"] = math.lcm(prefill_tp, decode_tp)
        kv_connector = "MooncakeStoreConnector"
        kv_role = "kv_both" if role == "prefill" else "kv_consumer"

    extra.update(kv_cache_pool.extra_config)
    extra["lookup_rpc_port"] = engine_id
    return {
        "kv_connector": kv_connector,
        "kv_role": kv_role,
        "kv_connector_extra_config": extra,
    }


def build_pd_kv_transfer_config(
    role: str,
    engine_id: str,
    kv_buffer_device: str,
    transfer_backend: str,
    mooncake_protocol: str,
    use_ascend_mooncake: bool,
    kv_port: int,
    prefill_tp: int,
    decode_tp: int,
    kv_cache_pool: KVCachePoolConfig,
) -> dict:
    """Assemble a single P2P connector or a MultiConnector with a Store child."""
    p2p = build_pd_p2p_connector_config(
        role=role,
        transfer_backend=transfer_backend,
        mooncake_protocol=mooncake_protocol,
        use_ascend_mooncake=use_ascend_mooncake,
        kv_port=kv_port,
        prefill_tp=prefill_tp,
        decode_tp=decode_tp,
    )
    if not kv_cache_pool.enabled:
        return {**p2p, "engine_id": engine_id, "kv_buffer_device": kv_buffer_device}

    store = build_pd_store_connector_config(
        role=role,
        is_npu=use_ascend_mooncake,
        kv_cache_pool=kv_cache_pool,
        engine_id=engine_id,
        prefill_tp=prefill_tp,
        decode_tp=decode_tp,
    )
    cfg = {
        "engine_id": engine_id,
        "kv_buffer_device": kv_buffer_device,
        "kv_connector": "MultiConnector",
        "kv_role": _ROLE_TO_KV_ROLE[role],
        "kv_connector_extra_config": {"connectors": [p2p, store]},
    }
    return cfg


def build_kv_transfer_config(
    is_npu: bool,
    kv_cache_pool: KVCachePoolConfig,
    kv_buffer_device: str,
) -> dict:
    """Build a flat Store connector for non-PD rollout. Both platforms use kv_both."""
    connector = kv_cache_pool.kv_connector
    extra: dict = {}
    if connector.load_async is not None:
        extra["load_async"] = connector.load_async

    if is_npu:
        extra["backend"] = "mooncake"
        kv_connector = "AscendStoreConnector"
    else:
        kv_connector = "MooncakeStoreConnector"

    extra.update(kv_cache_pool.extra_config)
    extra["lookup_rpc_port"] = uuid.uuid4().hex
    return {
        "kv_connector": kv_connector,
        "kv_role": "kv_both",
        "kv_buffer_device": kv_buffer_device,
        "kv_connector_extra_config": extra,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    """Replace ``path`` atomically so concurrent readers never see a truncate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{time.time_ns()}.{threading.get_ident()}.tmp")
    tmp.write_text(text)
    try:
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _check_gpu_store_sleep(mooncake_store: MooncakeStoreConfig) -> None:
    """Fail early with a fix for the sleep rules vLLM's MooncakeStoreConnector enforces at engine start.

    vLLM only lets the Store connector sleep over RDMA with an explicit NIC, so TCP and NVLink
    setups (for example one cloud container without RDMA NICs) cannot use vLLM sleep mode.
    """
    protocol = mooncake_store.protocol or "rdma"
    if protocol != "rdma":
        raise ValueError(
            f"kv_cache_pool.mooncake_store.protocol={protocol!r} cannot be used with vLLM sleep mode: "
            "MooncakeStoreConnector only sleeps over RDMA. Either use protocol=rdma with "
            "mooncake_store.device_name set (for example mlx5_0), or run rollout without sleep "
            "(standalone/separate rollout, +actor_rollout_ref.rollout.enable_sleep_mode=False)."
        )
    if not mooncake_store.device_name:
        raise ValueError(
            "kv_cache_pool.mooncake_store.device_name must name the RDMA NIC (see `ibv_devices`, for "
            "example mlx5_0) when enable_sleep_mode=True: MooncakeStoreConnector rejects an empty "
            "device_name for GPU RDMA sleep."
        )


def materialize_mooncake_config(config, environ) -> None:
    """Write or validate Mooncake JSON before the vLLM engine starts."""
    pool = getattr(config, "kv_cache_pool", None)
    if pool is None or not pool.enabled:
        return
    if pool.mooncake_store.config_path:
        path = Path(pool.mooncake_store.config_path)
        if not path.is_file():
            raise FileNotFoundError(f"kv_cache_pool.mooncake_store.config_path not found: {path}")
        data = json.loads(path.read_text())
        if not data.get("master_server_address"):
            raise ValueError(f"master_server_address missing in {path}")
        return
    address = pool.mooncake_master.address
    if not address:
        raise ValueError(
            "kv_cache_pool.mooncake_master.address is not set. With mooncake_master.auto_start=True the "
            "driver fills it in LLMServerManager.create(); if you build rollout replicas directly (for "
            "example init_standalone() in a test or script), call "
            "verl.workers.rollout.vllm.kv_cache_pool.setup_kv_cache_pool(rollout_config) first. "
            "Otherwise set mooncake_master.address or mooncake_store.config_path."
        )
    is_npu = get_device_name() == "npu"
    if not is_npu and getattr(config, "enable_sleep_mode", True):
        _check_gpu_store_sleep(pool.mooncake_store)
    payload = build_mooncake_json(mooncake_store=pool.mooncake_store, master_address=address, is_npu=is_npu)
    out = Path(environ.get("MOONCAKE_CONFIG_PATH") or mooncake_json_path(environ.get("VERL_RAY_JOB_ID", "0")))
    _atomic_write_text(out, json.dumps(payload, indent=2))


def build_mooncake_master_cmd(
    mooncake_master: MooncakeMasterConfig,
    port: int,
    rpc_address: str,
) -> list[str]:
    """Build the mooncake_master argv from mooncake_master config."""
    cmd = [
        "mooncake_master",
        "--rpc_port",
        str(port),
        "--rpc_address",
        rpc_address,
    ]
    if mooncake_master.eviction_high_watermark_ratio is not None:
        cmd.extend(["--eviction_high_watermark_ratio", str(mooncake_master.eviction_high_watermark_ratio)])
    if mooncake_master.eviction_ratio is not None:
        cmd.extend(["--eviction_ratio", str(mooncake_master.eviction_ratio)])
    if mooncake_master.default_kv_lease_ttl is not None:
        cmd.extend(["--default_kv_lease_ttl", str(mooncake_master.default_kv_lease_ttl)])
    if mooncake_master.client_ttl is not None:
        cmd.extend(["--client_ttl", str(mooncake_master.client_ttl)])
    return cmd


def format_host_port(host: str, port: int) -> str:
    """Format host:port, wrapping IPv6 literals in brackets."""
    host = host.strip("[]")
    if is_valid_ipv6_address(host):
        return f"[{host}]:{port}"
    return f"{host}:{port}"


def probe_tcp(host: str, port: int, timeout_s: float = 30.0, interval_s: float = 0.5, is_alive=None) -> None:
    """Retry TCP connect until success or timeout. Does not include cmd in the error."""
    deadline = time.monotonic() + timeout_s
    last_err: OSError | None = None
    while True:
        if is_alive is not None and not is_alive():
            raise RuntimeError(f"process exited while probing {host}:{port}")
        try:
            with socket.create_connection((host, port), timeout=max(interval_s, 0.001)):
                if is_alive is not None and not is_alive():
                    raise RuntimeError(f"process exited while probing {host}:{port}")
                return
        except OSError as e:
            last_err = e
        if time.monotonic() >= deadline:
            break
        if interval_s > 0:
            time.sleep(interval_s)
    raise RuntimeError(f"TCP probe timed out for {host}:{port}") from last_err


class MooncakeMasterProcess:
    """Own a local mooncake_master subprocess. start() must not probe TCP."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None
        self._output = ""
        self._reader: threading.Thread | None = None
        self._log_output = False

    def start(self, cmd: list[str], *, log_output: bool = False, reserve_sock=None) -> None:
        self._output = ""
        self._log_output = log_output
        if reserve_sock is not None:
            try:
                reserve_sock.close()
            except OSError:
                pass
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        stdout = self._proc.stdout
        if stdout is None:
            self._reader = None
            return
        self._reader = threading.Thread(
            target=self._forward_stdout,
            args=(stdout,),
            name="mooncake-master-stdout",
            daemon=True,
        )
        self._reader.start()

    def _forward_stdout(self, stdout) -> None:
        try:
            while True:
                chunk = stdout.read(4096)
                if not chunk:
                    break
                self._output = (self._output + chunk)[-_MASTER_OUTPUT_TAIL_CHARS:]
                if self._log_output:
                    print(chunk, end="", flush=True)
        except Exception:
            pass

    def stop(self) -> None:
        proc = self._proc
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            self._proc = None
        reader = self._reader
        if reader is not None:
            reader.join(timeout=1.0)
            self._reader = None


class MooncakeMasterActor:
    """Job-level mooncake_master owner. Probe lives here, not in MooncakeMasterProcess.start."""

    def __init__(self) -> None:
        self._proc = MooncakeMasterProcess()
        self._address: str | None = None

    def start(self, master_cfg: dict | MooncakeMasterConfig) -> str:
        # Idempotent: every driver-side caller reaches this named actor through
        # get_if_exists and calls start(); actor calls run one at a time, so a
        # second caller waits for the first and gets the same address.
        if self._address is not None and self._child_is_alive():
            return self._address
        self._address = None
        mooncake_master = MooncakeMasterConfig(**dict(master_cfg))
        ip = ray.util.get_node_ip_address().strip("[]")
        pick_port = mooncake_master.port in (None, 0)
        last_error: Exception | None = None
        for _ in range(_FREE_PORT_ATTEMPTS if pick_port else 1):
            reserve_sock = None
            port = mooncake_master.port
            if pick_port:
                port, reserve_sock = get_free_port(ip, with_alive_sock=True)
            cmd = build_mooncake_master_cmd(mooncake_master=mooncake_master, port=port, rpc_address=ip)
            try:
                self._proc.start(cmd, log_output=mooncake_master.log_output, reserve_sock=reserve_sock)
            except FileNotFoundError as e:
                self.stop()
                pkg = "mooncake-transfer-engine-npu" if get_device_name() == "npu" else "mooncake-transfer-engine"
                raise RuntimeError(f"mooncake_master not found; install {pkg}") from e

            address = format_host_port(ip, port)
            try:
                self._wait_until_listening(ip, port)
            except Exception as e:
                output = self._stop_and_capture_output()
                last_error = RuntimeError(
                    f"mooncake_master failed to listen on {address}; cmd={cmd!r}; output={output}"
                )
                if not pick_port or not any(mark in str(last_error).lower() for mark in _ADDR_IN_USE_MARKS):
                    raise last_error from e
                continue
            self._address = address
            return self._address
        raise last_error

    def _child_is_alive(self) -> bool:
        popen = getattr(self._proc, "_proc", None)
        return popen is not None and popen.poll() is None

    def _wait_until_listening(self, ip: str, port: int) -> None:
        if not self._child_is_alive():
            raise RuntimeError("mooncake_master exited before listening")
        probe_tcp(ip, port, is_alive=self._child_is_alive)

    def _stop_and_capture_output(self) -> str:
        self._proc.stop()
        return self._proc._output or ""

    def get_address(self) -> str:
        return self._address

    def stop(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None:
            proc.stop()

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass


_SHARED_RESET_WARNING = (
    "rollout.kv_cache_pool is enabled with external_kv_cache_invalidation='reset'. Each replica's "
    "weight-update reset runs remove_all(force=True) on the shared Mooncake master, so N replicas "
    "clear the whole pool N times per update. vLLM requires that no Mooncake lookup or transfer is in "
    "flight on any client during that reset, but verl only pauses the replica that resets. Synchronous "
    "training pauses every replica before any resumes, so there the cost is redundant work; if "
    "replicas update weights at different times, a reset can race with other replicas' lookups and "
    "transfers. Prefer external_kv_cache_invalidation='salt' for non-PD rollout."
)
_SHARED_RESET_WARNING_PD = (
    " PD rollout does not support 'salt' yet, so PD with kv_cache_pool must keep 'reset'; keep its "
    "weight updates synchronous across replicas."
)


def warn_if_shared_reset(rollout_cfg) -> bool:
    """Warn on the driver when a shared pool uses the global ``reset`` invalidation."""
    pool = rollout_cfg.get("kv_cache_pool")
    if pool is None or not pool.get("enabled", False):
        return False
    if rollout_cfg.get("external_kv_cache_invalidation", "reset") != "reset":
        return False
    disagg = rollout_cfg.get("disaggregation") or {}
    message = _SHARED_RESET_WARNING + (_SHARED_RESET_WARNING_PD if disagg.get("enabled", False) else "")
    logger.warning(message)
    return True


def check_pool_invalidation(external_kv_cache_invalidation: str, kv_transfer_config: dict) -> None:
    """Validate ``salt`` against the connector the pool actually builds.

    RolloutConfig only checks ``engine_kwargs.vllm.kv_transfer_config``, which kv_cache_pool forbids,
    so without this the pool's own connector (AscendStoreConnector on NPU) was never checked.
    """
    if external_kv_cache_invalidation != "salt":
        return
    from verl.workers.config.rollout import _check_salted_kv_connectors

    _check_salted_kv_connectors({"vllm": {"kv_transfer_config": kv_transfer_config}})


_registered_stop_hooks: set[tuple[str, str]] = set()


def _stop_master_at_exit(actor) -> None:
    """Best-effort stop at interpreter exit; Ray may already be shut down."""
    try:
        if ray.is_initialized():
            ray.get(actor.stop.remote(), timeout=10)
    except Exception:
        pass


def setup_kv_cache_pool(rollout_cfg) -> None:
    """Start or reuse the job-level mooncake_master and write ``mooncake_master.address``."""
    pool = rollout_cfg.get("kv_cache_pool")
    if pool is None or not pool.get("enabled", False):
        return
    warn_if_shared_reset(rollout_cfg)
    if not pool.mooncake_master.auto_start:
        return

    runtime = ray.get_runtime_context()
    name = f"verl_mooncake_master_{runtime.get_job_id()}"
    # get_if_exists makes concurrent driver-side callers converge on one actor
    # instead of racing get_actor/create and failing with ActorAlreadyExistsError.
    # num_cpus=0 states explicitly that the master reserves no CPU slot, like the
    # LLMServerManager actor.
    actor = (
        ray.remote(MooncakeMasterActor)
        .options(
            name=name,
            get_if_exists=True,
            num_cpus=0,
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=runtime.get_node_id(), soft=False),
        )
        .remote()
    )
    try:
        master_cfg = OmegaConf.to_container(pool.mooncake_master, resolve=True)
        address = ray.get(actor.start.remote(master_cfg))
    except Exception:
        ray.kill(actor)
        raise
    # Ray can reuse a job ID after a local cluster restart. The hook must
    # retain a live actor handle for each cluster or Ray can collect the master.
    hook_key = (runtime.get_node_id(), name)
    if hook_key not in _registered_stop_hooks:
        _registered_stop_hooks.add(hook_key)
        atexit.register(_stop_master_at_exit, actor)
    OmegaConf.update(rollout_cfg, "kv_cache_pool.mooncake_master.address", address, force_add=True)
