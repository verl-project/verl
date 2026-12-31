# Copyright (c) 2026 BAAI. All rights reserved.
"""Huawei Ascend NPU platform implementation."""

import logging
import os
from contextlib import contextmanager
from types import ModuleType
from typing import Any, Optional

import torch

from .platform_base import PlatformBase
from .platform_manager import PlatformRegistry

logger = logging.getLogger(__name__)


def _ensure_torch_npu() -> bool:
    """Try to import torch_npu so that torch.npu becomes available.

    Returns True if torch.npu is usable after the attempt.
    """
    if hasattr(torch, "npu"):
        return True
    try:
        import torch_npu  # noqa: F401

        return hasattr(torch, "npu")
    except Exception as e:
        logger.debug("The current machine has no torch.npu, because: %s", e)
    return False


_ensure_torch_npu()  # Attempt to import torch_npu at module load time so that availability checks are faster later


@PlatformRegistry.register(platform="huawei")
class PlatformNPU(PlatformBase):
    """Platform backend for Huawei Ascend NPU."""

    # ------------------------------------------------------------------
    # Core device management
    # ------------------------------------------------------------------

    @property
    def device_name(self) -> str:
        return "npu"

    @property
    def vendor_name(self) -> str:
        return "huawei"

    @property
    def device_module(self) -> ModuleType:
        return torch.npu

    def is_available(self) -> bool:
        return torch.npu.is_available()

    def is_platform_available(self, use_smi_check=False) -> bool:
        """Return True if this platform is available on this host.

        Used during auto-detection to determine if the environment targets
        this platform.  When ``use_smi_check=True``, only requires that
        torch_npu is importable (even if no devices are visible).
        """
        if not _ensure_torch_npu():
            return False
        if use_smi_check:
            # torch_npu imported successfully — NPU environment confirmed
            return True
        return torch.npu.is_available()

    def current_device(self) -> int:
        return torch.npu.current_device()

    def device_count(self) -> int:
        return torch.npu.device_count()

    def set_device(self, device_index: int) -> None:
        torch.npu.set_device(device_index)

    def synchronize(self, device_index: Optional[int] = None) -> None:
        torch.npu.synchronize(device_index)

    # ------------------------------------------------------------------
    # Random number generator
    # ------------------------------------------------------------------

    def manual_seed(self, seed: int) -> None:
        torch.npu.manual_seed(seed)

    def manual_seed_all(self, seed: int) -> None:
        torch.npu.manual_seed_all(seed)

    # ------------------------------------------------------------------
    # Memory management
    # ------------------------------------------------------------------

    def set_allocator_settings(self, settings: str) -> None:
        try:
            torch.npu.memory._set_allocator_settings(settings)
        except Exception:
            logger.warning(
                "Current version of torch-npu does not support `_set_allocator_settings`, "
                "please upgrade torch-npu to 2.9.0 or later"
            )

    def empty_cache(self) -> None:
        torch.npu.empty_cache()

    # ------------------------------------------------------------------
    # Device properties
    # ------------------------------------------------------------------

    def get_device_capability(self, device_index: int = 0) -> tuple[Optional[int], Optional[int]]:
        if hasattr(torch.npu, "get_device_capability"):
            result = torch.npu.get_device_capability(device_index)
            # torch.npu.get_device_capability may return None instead of a tuple
            if result is None:
                return (None, None)
            return result
        return (None, None)

    # ------------------------------------------------------------------
    # Distributed communication
    # ------------------------------------------------------------------

    def communication_backend_name(self) -> str:
        return "flagcx" if os.getenv("USE_FLAGCX", "0").lower() in ["1", "true"] else "hccl"

    def visible_devices_envvar(self) -> str:
        return "ASCEND_RT_VISIBLE_DEVICES"

    # ------------------------------------------------------------------
    # Ray integration
    # ------------------------------------------------------------------

    def ray_resource_name(self) -> str:
        return "NPU"

    def ray_resource_options(self, num_gpus: float) -> dict[str, Any]:
        return {"resources": {"NPU": num_gpus}}

    def ray_noset_envvars(self) -> list[str]:
        return ["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"]

    def get_ray_init_kwargs(self) -> dict[str, Any]:
        return {
            "runtime_env": {
                "env_vars": {
                    "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": os.environ.get(
                        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", "1"
                    )
                }
            }
        }

    def rollout_env_vars(self) -> dict[str, str]:
        # To prevent hanging or crash during synchronization of weights between actor and rollout
        # in disaggregated mode. See:
        # https://docs.vllm.ai/en/latest/usage/troubleshooting.html?h=nccl_cumem_enable#known-issues
        # https://github.com/vllm-project/vllm/blob/c6b0a7d3ba03ca414be1174e9bd86a97191b7090/vllm/worker/worker_base.py#L445
        env_vars = {"NCCL_CUMEM_ENABLE": "0", "VLLM_ASCEND_AUTO_DETECT_QUANTIZATION": "0"}
        if os.environ.get("VLLM_ASCEND_TASK_QUEUE_ENABLE", None):
            # use VLLM_ASCEND_TASK_QUEUE_ENABLE to support different TASK_QUEUE_ENABLE mode for
            # train and rollout on Ascend NPU
            env_vars["TASK_QUEUE_ENABLE"] = os.environ["VLLM_ASCEND_TASK_QUEUE_ENABLE"]
        if os.environ.get("VLLM_ASCEND_HCCL_BUFFSIZE", None):
            # use VLLM_ASCEND_HCCL_BUFFSIZE to allow a larger HCCL buffer on rollout (e.g. MC2
            # dispatch window) without inflating every training communicator's resident HBM.
            env_vars["HCCL_BUFFSIZE"] = os.environ["VLLM_ASCEND_HCCL_BUFFSIZE"]
        return env_vars

    # ------------------------------------------------------------------
    # IPC support
    # ------------------------------------------------------------------

    _ipc_supported: Optional[bool] = None

    def is_ipc_supported(self) -> bool:
        if self._ipc_supported is not None:
            return self._ipc_supported

        import subprocess

        from verl.utils.distributed.device import AscendHardwareVersion, check_ipc_version_support, get_npu_versions

        try:
            hardware_version, software_version, cann_version = get_npu_versions()
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to execute npu-smi command: {e}") from e
        except Exception as e:
            raise RuntimeError(f"Error checking IPC support: {e}") from e

        supported = hardware_version == AscendHardwareVersion.A5 or check_ipc_version_support(
            software_version, cann_version
        )
        # Device discovery can fail before torch_npu initializes. Retry the version-only fallback next time.
        if hardware_version != AscendHardwareVersion.NONE:
            self._ipc_supported = supported
        return supported

    # ------------------------------------------------------------------
    # Point-to-point RDMA
    # ------------------------------------------------------------------

    def default_p2p_backend(self) -> Optional[str]:
        return "hixl"

    def alloc_p2p_device(self, nbytes: int) -> torch.Tensor:
        """Give the HIXL slab its own native allocator segment for HCCS IPC."""
        npu = getattr(torch, "npu", None)
        # torch.npu.MemPool / use_mem_pool were added in newer torch_npu builds (PyTorch >= 2.5);
        # older builds fall back to the default allocator.
        if npu is None or not (hasattr(npu, "MemPool") and hasattr(npu, "use_mem_pool")):
            logger.warning("torch_npu lacks MemPool support; the default allocator may fail HIXL HCCS IPC registration")
            return super().alloc_p2p_device(nbytes)
        # An aligned view into a split allocation can still fail IPC export.
        # Allocate one slab per pool and retain the pool with its owning tensor.
        pool = npu.MemPool()
        with npu.use_mem_pool(pool):
            slab = super().alloc_p2p_device(nbytes)
        slab._verl_p2p_pool = pool
        return slab

    def alloc_pinned_host(self, nbytes: int):
        """Host memory HIXL can register, which is not the same allocation on every generation.

        A2/A3 require ``aclrtMallocHost`` memory, which is what torch_npu's ``pin_memory`` gives.
        Ascend 950 over host RoCE is the other way round: that memory cannot be registered there,
        and a plain ``malloc`` is required. ``VERL_P2P_HOST_ALLOC=pinned|malloc`` overrides the
        probe for a deployment whose protocol this does not predict.
        """
        from verl.utils.distributed.device import AscendHardwareVersion, get_npu_hardware_version

        choice = os.environ.get("VERL_P2P_HOST_ALLOC")
        if choice is None:
            generation = get_npu_hardware_version()
            if generation == AscendHardwareVersion.NONE:
                logger.warning(
                    "Could not detect the Ascend hardware version for HIXL host allocation. "
                    "Defaulting to pinned memory; set VERL_P2P_HOST_ALLOC=pinned|malloc to override."
                )
            choice = "malloc" if generation == AscendHardwareVersion.A5 else "pinned"
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=choice == "pinned" and self.is_available())

    # ------------------------------------------------------------------
    # Profiling helpers
    # ------------------------------------------------------------------

    @contextmanager
    def nvtx_range(self, msg: str):
        # NPU does not have an NVTX equivalent, but we log for debugging
        logger.debug("NVTX range (no-op on NPU): %s", msg)
        yield

    def profiler_start(self) -> None:
        pass

    def profiler_stop(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Low-level runtime API
    # ------------------------------------------------------------------

    def cudart(self) -> Any:
        return None
