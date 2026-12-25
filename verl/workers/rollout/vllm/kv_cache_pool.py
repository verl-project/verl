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
import ctypes
import hashlib
import json
import logging
import math
import os
import platform
import signal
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

from verl.utils.distributed.device import CUDA_DEVICE_TYPE, get_device_name
from verl.utils.distributed.net_utils import get_free_port, is_valid_ipv6_address
from verl.workers.config.kv_cache_pool import (
    KVCachePoolConfig,
    MooncakeMasterConfig,
    MooncakeStoreConfig,
)

_FREE_PORT_ATTEMPTS = 3
_ADDR_IN_USE_MARKS = ("address already in use", "eaddrinuse")
_MASTER_OUTPUT_TAIL_CHARS = 64 * 1024
_MASTER_EXIT_LOCK = threading.Lock()
_MASTER_EXIT_HOOKS: set[str] = set()
_ROLE_TO_KV_ROLE = {
    "prefill": "kv_producer",
    "decode": "kv_consumer",
}


def _set_death_signal() -> None:
    """SIGKILL this process when its parent dies."""
    if platform.system() != "Linux":
        return
    libc = ctypes.CDLL("libc.so.6")
    libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    if os.getppid() == 1:
        os.kill(os.getpid(), signal.SIGKILL)


def _stop_master_on_exit(actor) -> None:
    """Stop the master actor at shutdown. Ray may already be gone."""
    try:
        if ray.is_initialized():
            ray.get(actor.stop.remote(), timeout=10)
    except Exception:
        pass


def _register_master_exit_hook(name: str, actor) -> None:
    """Register ``_stop_master_on_exit`` once per actor name in this process."""
    with _MASTER_EXIT_LOCK:
        if name in _MASTER_EXIT_HOOKS:
            return
        atexit.register(_stop_master_on_exit, actor)
        _MASTER_EXIT_HOOKS.add(name)


def mooncake_json_path(job_id: str, payload: dict) -> str:
    """Return ``verl_mooncake_{job_id}_{digest}.json`` under the process temp dir."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return str(Path(tempfile.gettempdir()) / f"verl_mooncake_{job_id}_{digest}.json")


def mooncake_json_path_for_pool(job_id: str, pool, is_npu: bool) -> str:
    """JSON path ``pool`` will materialize on this platform."""
    payload = build_mooncake_json(
        mooncake_store=pool.mooncake_store,
        master_address=pool.mooncake_master.address or "",
        is_npu=is_npu,
    )
    return mooncake_json_path(job_id, payload)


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


def _apply_save_decode_cache(extra: dict, enabled: bool) -> None:
    """Write the field, or drop a value that arrived through ``extra_config``."""
    if enabled:
        extra["save_decode_cache"] = True
    else:
        extra.pop("save_decode_cache", None)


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
    _apply_save_decode_cache(extra, role == "decode" and connector.save_decode_cache)
    extra["lookup_rpc_port"] = engine_id
    return {
        "kv_connector": kv_connector,
        "kv_role": kv_role,
        "kv_connector_extra_config": extra,
    }


def _gpu_pd_reuse(extra: dict, applicable: bool) -> bool:
    # The Store can borrow only the MooncakeConnector engine in this process.
    reuse = extra.get("reuse_pd_transfer_engine", applicable)
    if not isinstance(reuse, bool):
        raise ValueError("reuse_pd_transfer_engine must be a boolean")
    if reuse and not applicable:
        raise ValueError("reuse_pd_transfer_engine=true requires a Mooncake P2P connector in the same GPU worker")
    return reuse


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
    kv_cache_pool: KVCachePoolConfig | None = None,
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
    if kv_cache_pool is None or not kv_cache_pool.enabled:
        return {**p2p, "engine_id": engine_id, "kv_buffer_device": kv_buffer_device}

    store = build_pd_store_connector_config(
        role=role,
        is_npu=use_ascend_mooncake,
        kv_cache_pool=kv_cache_pool,
        engine_id=engine_id,
        prefill_tp=prefill_tp,
        decode_tp=decode_tp,
    )
    if not use_ascend_mooncake and kv_buffer_device == CUDA_DEVICE_TYPE:
        extra = store["kv_connector_extra_config"]
        if _gpu_pd_reuse(extra, transfer_backend == "mooncake"):
            extra["reuse_pd_transfer_engine"] = True
        elif transfer_backend == "mooncake":
            logging.getLogger(__name__).warning(
                "reuse_pd_transfer_engine=false: the Store will create a separate TransferEngine "
                "and register GPU KV memory again."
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
    _apply_save_decode_cache(extra, connector.save_decode_cache)
    extra["lookup_rpc_port"] = uuid.uuid4().hex
    cfg = {
        "kv_connector": kv_connector,
        "kv_role": "kv_both",
        "kv_buffer_device": kv_buffer_device,
        "kv_connector_extra_config": extra,
    }
    if not is_npu and kv_buffer_device == CUDA_DEVICE_TYPE:
        _gpu_pd_reuse(extra, False)
        cfg["kv_load_failure_policy"] = "recompute"
    return cfg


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


def _validate_gpu_store(config, path: Path, environ) -> None:
    # Read the actual node-local file using the engine's defaults and size parser.
    try:
        from vllm.distributed.mooncake_store import MooncakeStoreConfig as VllmStoreConfig
    except ModuleNotFoundError as exc:
        if exc.name not in ("vllm", "vllm.distributed", "vllm.distributed.mooncake_store"):
            raise
        raise RuntimeError(
            "GPU kv_cache_pool requires vLLM >= 0.35.0 (missing vllm.distributed.mooncake_store)"
        ) from exc

    store = VllmStoreConfig.from_file(str(path))
    if not store.master_server_address:
        raise ValueError(f"master_server_address is required in {path}")
    if store.global_segment_size < 0:
        raise ValueError("global_segment_size must not be negative")
    extra = config.kv_cache_pool.extra_config
    disagg = getattr(config, "disaggregation", None)
    reuse = _gpu_pd_reuse(extra, bool(disagg and disagg.enabled and disagg.transfer_backend == "mooncake"))
    if not reuse and not store.metadata_server:
        raise ValueError(f"metadata_server is required for a separate Store TransferEngine in {path}")
    if not reuse and store.device_name_per_gpu is not None:
        from vllm.platforms import current_platform

        required = getattr(config, "n_gpus_per_node", 0)
        for device in environ.get("CUDA_VISIBLE_DEVICES", "").split(","):
            if device := device.strip():
                physical_id = current_platform.device_control_id_to_physical_device_id(device)
                required = max(required, physical_id + 1)
        if len(store.device_name_per_gpu) < required:
            raise ValueError(f"device_name_per_gpu must cover physical GPU IDs through {required - 1}")
    if store.enable_offload:
        logging.getLogger(__name__).warning("Verify --enable_offload=true on the Mooncake master and storage clients")

    overrides = (getattr(config, "engine_kwargs", None) or {}).get("vllm") or {}
    # Match launch_server: non-None engine kwargs override the rollout's base arguments.
    vllm_kwargs = {"enable_sleep_mode": getattr(config, "enable_sleep_mode", True)}
    vllm_kwargs.update({key: value for key, value in overrides.items() if value is not None})
    sleep = any(vllm_kwargs.get(key) is True for key in ("enable_sleep_mode", "enable-sleep-mode"))
    if extra.get("custom_mem_pool"):
        if sleep or getattr(config, "free_cache_engine", False):
            raise ValueError("Mooncake custom_mem_pool is incompatible with sleep mode or free_cache_engine")
        if any(vllm_kwargs.get(key) is True for key in ("enable_cumem_allocator", "enable-cumem-allocator")):
            raise ValueError("Mooncake custom_mem_pool is incompatible with enable_cumem_allocator")
    if not sleep or reuse or (store.protocol == "rdma" and (store.device_name or store.device_name_per_gpu)):
        return
    raise ValueError(
        "GPU kv_cache_pool with sleep mode enabled requires mooncake protocol 'rdma' and "
        "a non-empty device_name or device_name_per_gpu. MooncakeStoreConnector rejects "
        "an empty device name and any other protocol. Set kv_cache_pool.mooncake_store.device_name, "
        "or disable sleep with rollout.enable_sleep_mode=false or "
        "engine_kwargs.vllm.enable_sleep_mode=false."
    )


def materialize_mooncake_config(config, environ) -> None:
    """Write or validate Mooncake JSON before the vLLM engine starts."""
    pool = getattr(config, "kv_cache_pool", None)
    if pool is None or not pool.enabled:
        return
    device = get_device_name()
    if pool.mooncake_store.config_path:
        path = Path(pool.mooncake_store.config_path)
        if not path.is_file():
            raise FileNotFoundError(f"kv_cache_pool.mooncake_store.config_path not found: {path}")
        if device != CUDA_DEVICE_TYPE and not json.loads(path.read_text()).get("master_server_address"):
            raise ValueError(f"master_server_address missing in {path}")
    else:
        address = pool.mooncake_master.address
        if not address:
            raise ValueError("kv_cache_pool.mooncake_master.address must be set before launching vLLM")
        payload = build_mooncake_json(pool.mooncake_store, address, is_npu=device == "npu")
        path = Path(
            environ.get("MOONCAKE_CONFIG_PATH") or mooncake_json_path(environ.get("VERL_RAY_JOB_ID", "0"), payload)
        )
        _atomic_write_text(path, json.dumps(payload, indent=2))
    if device == CUDA_DEVICE_TYPE:
        _validate_gpu_store(config, path, environ)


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
            preexec_fn=_set_death_signal,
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
        if self._address is not None:
            return self._address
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

    def get_address(self) -> str | None:
        return self._address

    def stop(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None:
            proc.stop()
        self._address = None

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass


def setup_kv_cache_pool(rollout_cfg) -> None:
    """Start or reuse the job-level mooncake_master and write ``mooncake_master.address``."""
    pool = rollout_cfg.get("kv_cache_pool")
    if pool is None or not pool.get("enabled", False) or not pool.mooncake_master.auto_start:
        return

    name = f"verl_mooncake_master_{ray.get_runtime_context().get_job_id()}"
    driver_node = ray.get_runtime_context().get_node_id()
    actor = (
        ray.remote(MooncakeMasterActor)
        .options(
            name=name,
            get_if_exists=True,
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=driver_node, soft=False),
        )
        .remote()
    )
    master_cfg = OmegaConf.to_container(pool.mooncake_master, resolve=True)
    address = ray.get(actor.start.remote(master_cfg))
    if not address:
        raise RuntimeError(f"mooncake_master actor {name!r} has no address")
    _register_master_exit_hook(name, actor)
    OmegaConf.update(rollout_cfg, "kv_cache_pool.mooncake_master.address", address, force_add=True)
