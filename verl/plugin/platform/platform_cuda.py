# Copyright (c) 2026 BAAI. All rights reserved.
# Adopted from https://github.com/microsoft/DeepSpeed/blob/master/accelerator/cuda_accelerator.py
"""NVIDIA CUDA platform implementation."""

import copy
import os
import shutil
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from types import ModuleType
from typing import Any, Optional

import torch
import torch.cuda
import torch.distributed as dist
from packaging.version import InvalidVersion, Version

from .platform_base import CommSuspendHandle, CommSuspendStats, PlatformBase
from .platform_manager import PlatformRegistry

try:
    from torch.distributed import get_backend_impl
except ImportError:
    # PyTorch 2.12 expose NCCL suspend before the public backend lookup.
    def get_backend_impl(pg, *, device):
        return pg._get_backend(device)


def _nccl_memory_enabled() -> bool:
    return os.getenv("NCCL_CUMEM_ENABLE") != "0" and os.getenv("NCCL_DISABLE_MEM_MANAGER") != "1"


class _NCCLCommSuspendHandle:
    def __init__(self, backend):
        self._backend = backend

    @property
    def handle_key(self):
        return self._backend

    def suspend(self) -> None:
        self._backend.suspend()

    def resume(self) -> None:
        self._backend.resume()

    def stats(self) -> CommSuspendStats:
        stats = self._backend.memory_stats()
        return CommSuspendStats(suspended=bool(stats["suspended"]), suspendable_bytes=stats["suspend"])


@PlatformRegistry.register(platform="nvidia")
class PlatformCUDA(PlatformBase):
    """Platform backend for NVIDIA CUDA GPUs and CUDA-compatible accelerators."""

    # ------------------------------------------------------------------
    # Core device management
    # ------------------------------------------------------------------

    @property
    def device_name(self) -> str:
        return "cuda"

    @property
    def vendor_name(self) -> str:
        return "nvidia"

    @property
    def device_module(self) -> ModuleType:
        return torch.cuda

    def is_available(self) -> bool:
        return torch.cuda.is_available()

    def is_platform_available(self, use_smi_check=False) -> bool:
        if not hasattr(torch, "cuda"):
            return False
        # On ROCm, torch.cuda is present too; defer to PlatformROCm so that
        # auto-detection does not pick CUDA on AMD hardware.
        if torch.version.hip is not None:
            return False
        if use_smi_check:
            # In CPU-only Ray actors, torch.cuda.is_available() may return False
            # even though the cluster has GPUs. Fall back to nvidia-smi check,
            # and if that's also unavailable (e.g. not on PATH), treat
            # torch.cuda being built as sufficient evidence.
            cmd = "nvidia-smi"
            cmd_path = shutil.which(cmd)
            if cmd_path is None:
                # Fallback to common absolute paths if not found in PATH
                common_paths = [
                    f"/usr/bin/{cmd}",
                    f"/usr/local/bin/{cmd}",
                    f"/usr/local/cuda/bin/{cmd}",
                ]
                for path in common_paths:
                    if os.path.isfile(path) and os.access(path, os.X_OK):
                        cmd_path = path
                        break
                if cmd_path is None:
                    return False
            if self.check_smi_command(cmd_path):
                return True
        return torch.cuda.is_available()

    def current_device(self) -> int:
        return torch.cuda.current_device()

    def device_count(self) -> int:
        return torch.cuda.device_count()

    def set_device(self, device_index: int) -> None:
        torch.cuda.set_device(device_index)

    def synchronize(self, device_index: Optional[int] = None) -> None:
        torch.cuda.synchronize(device_index)

    # ------------------------------------------------------------------
    # Random number generator
    # ------------------------------------------------------------------

    def manual_seed(self, seed: int) -> None:
        torch.cuda.manual_seed(seed)

    def manual_seed_all(self, seed: int) -> None:
        torch.cuda.manual_seed_all(seed)

    # ------------------------------------------------------------------
    # Memory management
    # ------------------------------------------------------------------

    def set_allocator_settings(self, settings: str) -> None:
        torch.cuda.memory._set_allocator_settings(settings)

    def empty_cache(self) -> None:
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Device properties
    # ------------------------------------------------------------------

    def get_device_capability(self, device_index: int = 0) -> tuple[Optional[int], Optional[int]]:
        if not torch.cuda.is_available():
            return None, None
        return torch.cuda.get_device_capability(device_index)

    # ------------------------------------------------------------------
    # Distributed communication
    # ------------------------------------------------------------------

    def communication_backend_name(self) -> str:
        return "flagcx" if os.getenv("USE_FLAGCX", "0").lower() in ["1", "true"] else "nccl"

    def visible_devices_envvar(self) -> str:
        return "CUDA_VISIBLE_DEVICES"

    # ------------------------------------------------------------------
    # Ray integration
    # ------------------------------------------------------------------

    def ray_resource_name(self) -> str:
        return "GPU"

    def ray_resource_options(self, num_gpus: float) -> dict[str, Any]:
        return {"num_gpus": num_gpus}

    def ray_noset_envvars(self) -> list[str]:
        return ["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"]

    # ------------------------------------------------------------------
    # IPC support
    # ------------------------------------------------------------------

    def is_ipc_supported(self) -> bool:
        return True

    # ------------------------------------------------------------------
    # Rollout engine integration
    # ------------------------------------------------------------------

    def rollout_env_vars(self) -> dict[str, str]:
        # To prevent hanging or crash during synchronization of weights between actor and rollout
        # in disaggregated mode. See:
        # https://docs.vllm.ai/en/latest/usage/troubleshooting.html?h=nccl_cumem_enable#known-issues
        # https://github.com/vllm-project/vllm/blob/c6b0a7d3ba03ca414be1174e9bd86a97191b7090/vllm/worker/worker_base.py#L445
        return {"NCCL_CUMEM_ENABLE": os.environ.get("NCCL_CUMEM_ENABLE", "0")}

    # ------------------------------------------------------------------
    # Collective communication
    # ------------------------------------------------------------------

    def supports_training_comm_suspend(self) -> bool:
        # The driver can run without a visible GPU. Check the actual collective on the worker.
        return self.communication_backend_name() == "nccl" and _nccl_memory_enabled()

    def supports_rollout_comm_suspend(self, rollout_name: str, backend: str) -> bool:
        return rollout_name == "vllm" and backend in ("naive", "vllm_ipc") and _nccl_memory_enabled()

    def configure_rollout_comm_suspend(self, rollout_config) -> tuple[Any, dict[str, str]]:
        if rollout_config.name != "vllm" or not _nccl_memory_enabled():
            return rollout_config, {}
        options = rollout_config.engine_kwargs.get("vllm") or {}
        key = "enable_nccl_comm_suspend"
        alias = "enable-nccl-comm-suspend"
        # vLLM drops null options. Resolve both spellings before deriving the CLI flag and cuMem setting.
        enabled = options.get(key)
        if options.get(alias) is not None:
            if enabled is not None and enabled != options[alias]:
                raise ValueError(f"Conflicting vLLM options: {key}={enabled} and {alias}={options[alias]}")
            enabled = options[alias]

        if enabled is None:
            try:
                if Version(version("vllm")) < Version("0.30.0"):
                    return rollout_config, {}
            except (PackageNotFoundError, InvalidVersion):
                return rollout_config, {}
            enabled = True

        from omegaconf import OmegaConf, open_dict

        result = copy.deepcopy(rollout_config)
        OmegaConf.update(result, f"engine_kwargs.vllm.{key}", enabled, force_add=True)
        with open_dict(result.engine_kwargs.vllm):
            result.engine_kwargs.vllm.pop(alias, None)
        env = {"NCCL_CUMEM_ENABLE": os.getenv("NCCL_CUMEM_ENABLE", "1")} if enabled else {}
        return result, env

    def get_comm_suspend_handle(self, pg) -> CommSuspendHandle | None:
        cls = getattr(dist, "ProcessGroupNCCL", None)
        if not self.supports_training_comm_suspend() or not all(
            hasattr(cls, name) for name in ("suspend", "resume", "memory_stats")
        ):
            return None
        # WORLD can have both a Gloo CPU backend and an NCCL device backend.
        if "cuda:nccl" not in dist.get_backend_config(pg).split(","):
            return None
        device = torch.device(self.device_name, self.current_device())
        backend = get_backend_impl(pg, device=device)
        if not isinstance(backend, cls):
            return None
        handle = _NCCLCommSuspendHandle(backend)
        try:
            # Lazy and P2P-only groups have no collective. Never warm them up here.
            stats = handle.stats()
        except RuntimeError as exc:
            unavailable = ("NCCL communicator not initialized", "requires NCCL", "MemStats not supported")
            if any(msg in str(exc) for msg in unavailable):
                return None
            raise
        if stats.suspended:
            raise RuntimeError("An idle communicator is already suspended by another owner")
        return handle if stats.suspendable_bytes else None

    def get_collective_module(self) -> Any:
        try:
            from cupy.cuda import nccl

            return nccl
        except (ImportError, ModuleNotFoundError):
            return None

    # ------------------------------------------------------------------
    # Point-to-point RDMA
    # ------------------------------------------------------------------

    def default_p2p_backend(self) -> Optional[str]:
        return "nixl"

    # ------------------------------------------------------------------
    # Profiling helpers
    # ------------------------------------------------------------------

    @contextmanager
    def nvtx_range(self, msg: str):
        with torch.cuda.nvtx.range(msg):
            yield

    def profiler_start(self) -> None:
        torch.cuda.profiler.start()

    def profiler_stop(self) -> None:
        torch.cuda.profiler.stop()

    # ------------------------------------------------------------------
    # Low-level runtime API
    # ------------------------------------------------------------------

    def cudart(self) -> Any:
        return torch.cuda.cudart()
