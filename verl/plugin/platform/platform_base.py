# Copyright (c) 2026 BAAI. All rights reserved.
# Adopted from https://github.com/microsoft/DeepSpeed/blob/master/accelerator/abstract_accelerator.py
"""Abstract base class defining the platform interface for device backends.

To add support for a new chip/accelerator, subclass ``PlatformBase`` and
implement all abstract methods.  Then register the platform name in
``platform_manager.py`` so that auto-detection or ``VERL_PLATFORM`` can
pick it up.
"""

import abc
import os
import shutil
import subprocess
from collections.abc import Hashable
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Callable, Optional, Protocol


@dataclass(frozen=True)
class CommSuspendStats:
    """Current communicator state. Some backends cannot report buffer sizes."""

    suspended: bool
    suspendable_bytes: int | None = None


class CommSuspendHandle(Protocol):
    """An initialized collective that can release and restore its buffers."""

    @property
    def handle_key(self) -> Hashable:
        """Stable process-local identity shared by all aliases of this communicator."""
        ...

    def suspend(self) -> None: ...
    def resume(self) -> None: ...
    def stats(self) -> CommSuspendStats: ...


class PlatformBase(abc.ABC):
    """Hardware-agnostic interface for accelerator backends.

    Every concrete platform (CUDA, NPU, CPU, XPU, …) must implement the
    methods below so that the rest of the verl codebase can remain
    device-agnostic.

    For profiling methods (``nvtx_range``, ``profiler_start``, ``profiler_stop``),
    platforms that do not support profiling should implement them as no-ops.
    """

    # ------------------------------------------------------------------
    # Core device management
    # ------------------------------------------------------------------

    @staticmethod
    def check_smi_command(cmd: str) -> bool:
        """Run an SMI command (e.g. nvidia-smi, mx-smi) and return True if it exits successfully.

        Useful for CUDA-compatible hardware that needs to be distinguished
        from NVIDIA during auto-detection.
        """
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
        try:
            result = subprocess.run([cmd_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            return result.returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            return False

    @property
    @abc.abstractmethod
    def device_name(self) -> str:
        """Return the device type string (e.g. ``'cuda'``, ``'npu'``, ``'cpu'``)."""
        ...

    @property
    @abc.abstractmethod
    def vendor_name(self) -> str:
        """Return the hardware vendor name (e.g. ``'nvidia'``, ``'metax'``, ``'huawei'``, ``'intel'``)."""
        ...

    @property
    @abc.abstractmethod
    def device_module(self) -> ModuleType:
        """Return the ``torch.<device>`` namespace module (e.g. ``torch.cuda``)."""
        ...

    @abc.abstractmethod
    def is_available(self) -> bool:
        """Return ``True`` if the accelerator device is visible and usable in this process."""
        ...

    def is_platform_available(self, use_smi_check=False) -> bool:
        """Return ``True`` if this platform is available on this host.

        Used during auto-detection to determine if the environment targets
        this platform.  When ``use_smi_check=True``, may use relaxed checks
        (e.g. package importability, system commands) that work even in
        processes without device visibility (CPU-only Ray actors).

        Default implementation delegates to ``is_available()``.  Subclasses
        can override to provide more sophisticated detection logic.
        """
        return self.is_available()

    @abc.abstractmethod
    def current_device(self) -> int:
        """Return the index of the currently selected device."""
        ...

    @abc.abstractmethod
    def device_count(self) -> int:
        """Return the number of available devices of this type."""
        ...

    @abc.abstractmethod
    def set_device(self, device_index: int) -> None:
        """Select the device at *device_index*."""
        ...

    @abc.abstractmethod
    def synchronize(self, device_index: Optional[int] = None) -> None:
        """Block until all pending work on the device completes."""
        ...

    # ------------------------------------------------------------------
    # Random number generator
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def manual_seed(self, seed: int) -> None:
        """Seed the current device's RNG."""
        ...

    @abc.abstractmethod
    def manual_seed_all(self, seed: int) -> None:
        """Seed **all** devices' RNG."""
        ...

    # ------------------------------------------------------------------
    # Memory management
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def set_allocator_settings(self, settings: str) -> None:
        """Configure the memory allocator (e.g. expandable segments)."""
        ...

    @abc.abstractmethod
    def empty_cache(self) -> None:
        """Release all unused cached memory."""
        ...

    # ------------------------------------------------------------------
    # Device properties
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def get_device_capability(self, device_index: int = 0) -> tuple[Optional[int], Optional[int]]:
        """Return ``(major, minor)`` compute capability, or ``(None, None)``."""
        ...

    # ------------------------------------------------------------------
    # Distributed communication
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def communication_backend_name(self) -> str:
        """Return the default collective-communication backend name (e.g. ``'nccl'``)."""
        ...

    @abc.abstractmethod
    def visible_devices_envvar(self) -> str:
        """Return the environment-variable name that controls visible devices."""
        ...

    # ------------------------------------------------------------------
    # Profiling helpers
    # ------------------------------------------------------------------

    @abc.abstractmethod
    @contextmanager
    def nvtx_range(self, msg: str):
        """Context manager that wraps a block with an NVTX / profiler range.

        Platforms without profiling support should yield immediately (no-op).
        """
        ...

    @abc.abstractmethod
    def profiler_start(self) -> None:
        """Start the device profiler (no-op on unsupported platforms)."""
        ...

    @abc.abstractmethod
    def profiler_stop(self) -> None:
        """Stop the device profiler (no-op on unsupported platforms)."""
        ...

    def profiler_markers(self) -> Optional[tuple[Callable, Callable, Callable, Callable]]:
        """Return a ``(mark_start_range, mark_end_range, mark_annotate, marked_timer)`` tuple.

        Lets a platform supply its own tracing-marker implementation (see
        ``verl/utils/profiler/nvtx_profile.py`` / ``mstx_profile.py`` for the
        expected signatures), asked for first by
        ``verl/utils/profiler/__init__.py``. Return ``None`` (default) to use
        ``nvtx``, the built-in device-specific module, or the generic
        pure-Python fallback, in that order.
        """
        return None

    def torch_profiler_activity(self) -> Optional[Any]:
        """Torch profiler activity for this device; ``None`` uses torch's own for ``device_name``."""
        return None

    def torch_profiler_kwargs(self, save_path: str, rank: int) -> dict[str, Any]:
        """Extra ``torch.profiler.profile`` kwargs for this device, e.g. an ``experimental_config``."""
        return {}

    # ------------------------------------------------------------------
    # vllm integration
    # ------------------------------------------------------------------
    def get_device_uuid(self, device_id):
        if os.getenv(self.visible_devices_envvar()) is not None:
            visible_devices = os.environ[self.visible_devices_envvar()].split(",")
            assert device_id < len(visible_devices), f"device_id {device_id} must less than {visible_devices}"
            return self.ray_resource_name() + visible_devices[device_id]
        else:
            return f"{self.ray_resource_name()}-{device_id}"

    def apply_model_patches(self, model_type: str) -> None:
        """Apply platform-specific model patches (e.g. replace ops unsupported on this device)."""
        return  # default no-op

    # ------------------------------------------------------------------
    # Ray integration
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def ray_resource_name(self) -> str:
        """Return the Ray accelerator resource name (e.g. ``'GPU'``, ``'NPU'``)."""
        ...

    @abc.abstractmethod
    def ray_noset_envvars(self) -> list[str]:
        """Return ``RAY_EXPERIMENTAL_NOSET_*`` env var names for this platform."""
        ...

    def ray_resource_options(self, num_gpus: float) -> dict[str, Any]:
        """Return Ray actor resource options for allocating accelerators.

        CUDA uses ``{"num_gpus": N}`` while custom resources like NPU use
        ``{"resources": {"NPU": N}}``.  Subclasses may override for
        platform-specific behavior.
        """
        resource_name = self.ray_resource_name()
        if resource_name == "GPU":
            return {"num_gpus": num_gpus}
        return {"resources": {resource_name: num_gpus}}

    def supports_colocated_worker_groups(self) -> bool:
        """Whether several WorkerGroups can share one accelerator.

        ``True`` for GPU and NPU, where one device is time-shared between processes.
        ``False`` where a device is instead claimed exclusively by a single process --
        TPU, whose chips are owned by one process at a time -- which caps colocation at
        one WorkerGroup.
        """
        return True

    def get_ray_init_kwargs(self) -> dict[str, Any]:
        """Return ``ray.init`` settings this platform needs, e.g. a ``worker_process_setup_hook``.

        ``main_ppo`` merges the ``runtime_env`` entry between verl's defaults and
        ``ray_kwargs.ray_init.runtime_env``, so the user's config wins. The merge goes through
        OmegaConf, so give a setup hook as a module path string, not as the function itself.
        """
        return {}

    # ------------------------------------------------------------------
    # IPC support
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def is_ipc_supported(self) -> bool:
        """Return ``True`` if the platform supports IPC for tensor sharing."""
        ...

    # ------------------------------------------------------------------
    # Rollout engine integration
    # ------------------------------------------------------------------

    def rollout_env_vars(self) -> dict[str, str]:
        """Return platform-specific env vars to inject when launching rollout engines."""
        return {}

    # ------------------------------------------------------------------
    # Collective communication
    # ------------------------------------------------------------------

    def supports_training_comm_suspend(self) -> bool:
        """Whether training workers may suspend idle communicators on this platform."""
        return False

    def supports_rollout_comm_suspend(self, rollout_name: str, backend: str) -> bool:
        """Whether this rollout engine and weight transfer backend support suspension."""
        return False

    def configure_rollout_comm_suspend(self, rollout_config) -> tuple[Any, dict[str, str]]:
        """Return a hybrid pool config and server env overrides without mutating the shared config."""
        return rollout_config, {}

    def get_comm_suspend_handle(self, pg) -> CommSuspendHandle | None:
        """Return a handle for a live collective without initializing a new one."""
        return None

    def get_collective_module(self) -> Any:
        """Return the collective communication module (e.g. ``cupy.cuda.nccl``).

        Returns ``None`` if not available. Subclasses should override.
        """
        return None

    # ------------------------------------------------------------------
    # Point-to-point RDMA
    # ------------------------------------------------------------------

    def new_p2p_engine(self, role: str = "initiator", backend: str = "auto", **options) -> Any:
        """One-sided RDMA for this platform, or ``None`` if it has none.

        ``role`` is part of the contract rather than a hint: HIXL listens only when its engine
        string carries a port > 0, so a ``target`` must bind a real port while an ``initiator``
        stays a pure client. See ``verl/plugin/platform/p2p``.
        """
        from .p2p import P2PBackendRegistry

        engine_cls = P2PBackendRegistry.resolve(backend, vendor=self.vendor_name, default=self.default_p2p_backend())
        if engine_cls is None:
            return None
        return engine_cls(role=role, device=self.device_name, **options)

    def default_p2p_backend(self) -> Optional[str]:
        """Name of this platform's one-sided RDMA backend, or ``None`` if it has none.

        CUDA says ``nixl`` (inherited by ROCm, which has a ``nixl_rocm`` wheel), NPU says
        ``hixl``. A platform with no backend returns ``None`` and keeps its collective or IPC
        transfer paths.
        """
        return None

    def alloc_p2p_device(self, nbytes: int) -> "Any":
        """Allocate a flat byte slab on the current accelerator for P2P registration.

        Keep the returned slab alive and register it directly. The backend may
        attach allocator ownership to the returned tensor.
        """
        import torch

        return torch.empty(nbytes, device=self.device_name, dtype=torch.uint8)

    def alloc_pinned_host(self, nbytes: int) -> "Any":
        """Host memory the local RDMA engine can register, as a flat ``uint8`` tensor.

        Not a detail, and not the same call everywhere: Ascend A2/A3 can only register memory
        from ``aclrtMallocHost``, while Ascend 950 over host RoCE cannot register that memory at
        all and needs a plain ``malloc``. Getting it wrong fails at ``register_mem``, at startup.
        """
        import torch

        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=self.is_available())

    # ------------------------------------------------------------------
    # Low-level runtime API
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def cudart(self) -> Any:
        """Return the CUDA runtime API object, or ``None`` if not applicable."""
        ...
