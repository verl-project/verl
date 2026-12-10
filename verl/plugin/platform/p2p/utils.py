# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Which RDMA NIC a rank should use, and whether the ones it can see are real.

Two operational facts from running this in containers, both of which cost a run to find:

* a container given RoCE VFs that were never mapped still shows the devices, with all-zero GID
  tables. UCX opens them anyway and dies in ``uct_iface_open(rc_verbs/mlx5_bond_7:1): Address
  not valid``, taking ``nixl_agent()`` with it.
* sysfs is not namespaced: a container also sees the host's own NICs, GIDs included, without
  their ``/dev/infiniband/uverbs*`` device. Binding UCX to one of those (``UCX_NET_DEVICES``
  also hides every TCP interface) leaves it no transport at all: ``NIXL_ERR_BACKEND``.
* when every bond is visible to every rank, each reader gets 1.3-2.1 GiB/s; binding one NIC per
  local rank gets 20-28 GiB/s.

Kept apart from the backends so a host without any RDMA library can still answer the question.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

__all__ = ["IB_ROOT", "PCI_ROOT", "configure_ucx", "local_rdma_devices", "select_rdma_device"]

IB_ROOT = "/sys/class/infiniband"
DEV_ROOT = "/dev/infiniband"
PCI_ROOT = "/sys/bus/pci/devices"
_VISIBLE_DEVICES_ENVS = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES")


def _natural(path: Path) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)]


def _mapped_devices(root: Path, dev_root: Path) -> Optional[set[str]]:
    """IB devices whose uverbs character device exists here; None if sysfs does not say."""
    verbs = root.parent / "infiniband_verbs"
    if not verbs.is_dir():
        return None
    mapped = set()
    for ibdev in verbs.glob("uverbs*/ibdev"):
        try:
            if (dev_root / ibdev.parent.name).exists():
                mapped.add(ibdev.read_text().strip())
        except OSError:
            continue
    return mapped


def _active(port: Path) -> bool:
    try:
        return "ACTIVE" in (port / "state").read_text()
    except OSError:
        return True  # no state file to go by: let the GID decide


def local_rdma_devices(root: str = IB_ROOT, dev_root: str = DEV_ROOT) -> list[str]:
    """``"<device>:<port>"`` of every local port that is mapped, active and has a usable GID,
    in natural device order (``mlx5_2`` before ``mlx5_10``)."""
    usable = []
    root_path = Path(root)
    mapped = _mapped_devices(root_path, Path(dev_root))
    for device in sorted(root_path.glob("*"), key=_natural) if root_path.is_dir() else []:
        if mapped is not None and device.name not in mapped:
            continue
        ports = device / "ports"
        for port in sorted(ports.glob("*"), key=_natural) if ports.is_dir() else []:
            if _active(port) and _has_gid(port / "gids"):
                usable.append(f"{device.name}:{port.name}")
                break
    return usable


def _has_gid(gids: Path) -> bool:
    for gid in sorted(gids.glob("*")) if gids.is_dir() else []:
        try:
            value = gid.read_text().strip()
        except OSError:
            continue
        if value and set(value) - set("0:"):
            return True
    return False


def _current_gpu_pci_bdf() -> Optional[str]:
    """PCIe BDF (``dddd:bb:dd.0``) of the active CUDA/ROCm device, or None if unavailable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        domain = getattr(props, "pci_domain_id", None)
        bus = getattr(props, "pci_bus_id", None)
        device = getattr(props, "pci_device_id", None)
        if domain is None or bus is None or device is None or (domain == 0 and bus == 0 and device == 0):
            return None
        return f"{int(domain):04x}:{int(bus):02x}:{int(device):02x}.0"
    except Exception:  # noqa: BLE001
        return None


def _read_numa_node(pci_dev: Path) -> Optional[int]:
    try:
        val = int((pci_dev / "numa_node").read_text().strip())
        return val if val >= 0 else None
    except (OSError, ValueError):
        return None


def _common_pci_depth(a: Path, b: Path) -> int:
    """Shared leading PCIe hierarchy depth starting from the ``pciXXXX:YY`` root bridge segment."""

    def _pci_parts(path: Path) -> tuple[str, ...]:
        parts = path.parts
        for i, part in enumerate(parts):
            if part.startswith("pci") and ":" in part:
                return parts[i:]
        return ()

    depth = 0
    for x, y in zip(_pci_parts(a), _pci_parts(b), strict=False):
        if x != y:
            break
        depth += 1
    return depth


def _nearest_rdma_devices(devices: list[str], root: Path, gpu_bdf: str, pci_root: Path) -> list[str]:
    """Subset of ``devices`` closest in PCIe / NUMA topology to ``gpu_bdf``, or ``[]`` if unknown."""
    gpu_link = pci_root / gpu_bdf
    if not gpu_link.exists():
        return []
    try:
        gpu_path = gpu_link.resolve(strict=True)
    except OSError:
        return []
    gpu_numa = _read_numa_node(gpu_path)

    scored: list[tuple[tuple[int, int], str]] = []
    for dev_port in devices:
        dev_name = dev_port.split(":", 1)[0]
        try:
            nic_path = (root / dev_name / "device").resolve(strict=True)
        except OSError:
            continue
        depth = _common_pci_depth(gpu_path, nic_path)
        nic_numa = _read_numa_node(nic_path)
        same_numa = 1 if (gpu_numa is not None and nic_numa is not None and gpu_numa == nic_numa) else 0
        scored.append(((depth, same_numa), dev_port))

    if not scored:
        return []
    best_score = max(score for score, _ in scored)
    if best_score == (0, 0):
        return []
    return [dev_port for score, dev_port in scored if score == best_score]


def _resolve_physical_rank() -> int:
    """Resolve the process's physical accelerator index on the node.

    Determines the logical device index from ``LOCAL_RANK``, falling back to the active
    CUDA/ROCm device index (for multiprocess workers that call ``set_device()`` without
    exporting ``LOCAL_RANK``) or ``RANK``. When ``*_VISIBLE_DEVICES`` isolates a subset of
    devices (e.g. Ray setting ``CUDA_VISIBLE_DEVICES="4"`` with ``LOCAL_RANK="0"``), maps
    the logical index to the true physical slot so ranks do not collide on NIC 0.
    """
    env_local_rank = os.environ.get("LOCAL_RANK")
    if env_local_rank is not None and env_local_rank.strip() != "":
        idx = int(env_local_rank)
    else:
        idx = None
        try:
            import torch

            if torch.cuda.is_available():
                idx = int(torch.cuda.current_device())
        except Exception:  # noqa: BLE001
            idx = None
        if idx is None:
            idx = int(os.environ.get("RANK", 0) or 0)

    for env_key in _VISIBLE_DEVICES_ENVS:
        vis = os.environ.get(env_key, "").strip()
        if not vis:
            continue
        parts = [p.strip() for p in vis.split(",") if p.strip()]
        if 0 <= idx < len(parts) and parts[idx].isdigit():
            return int(parts[idx])
        break
    return idx


def select_rdma_device(
    root: str = IB_ROOT,
    dev_root: str = DEV_ROOT,
    *,
    pci_root: str = PCI_ROOT,
    gpu_pci_bdf: Optional[str] = None,
) -> Optional[str]:
    """The one NIC this process should use, or None when the host has no usable RDMA device.

    Auto-detects the nearest usable NIC to the active GPU via sysfs PCIe / NUMA topology
    (breaking ties by physical device index), falling back to the physical index resolved from
    ``*_VISIBLE_DEVICES`` and ``LOCAL_RANK`` / active device / ``RANK``.
    """
    devices = local_rdma_devices(root, dev_root)
    if not devices:
        return None
    phys_rank = _resolve_physical_rank()
    bdf = gpu_pci_bdf if gpu_pci_bdf is not None else _current_gpu_pci_bdf()
    if bdf:
        nearest = _nearest_rdma_devices(devices, Path(root), bdf, Path(pci_root))
        if nearest:
            return nearest[phys_rank % len(nearest)]
    return devices[phys_rank % len(devices)]


def configure_ucx() -> None:
    """Point UCX at one usable NIC, or away from verbs entirely. Never overrides the user."""
    if os.environ.get("UCX_NET_DEVICES") or os.environ.get("UCX_TLS"):
        return
    device = select_rdma_device()
    if device is not None:
        os.environ["UCX_NET_DEVICES"] = device
        logger.info("P2P: bound to RDMA device %s", device)
    elif Path(IB_ROOT).is_dir() and any(Path(IB_ROOT).iterdir()):
        # Devices are present but none is usable here: UCX would crash opening them.
        os.environ["UCX_TLS"] = "cuda_copy,cuda_ipc,sm,tcp"
        logger.warning(
            "P2P: no RDMA device under %s is mapped, active and has a GID, falling back to UCX_TLS=%s",
            IB_ROOT,
            os.environ["UCX_TLS"],
        )
