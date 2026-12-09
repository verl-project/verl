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

__all__ = ["IB_ROOT", "configure_ucx", "local_rdma_devices", "select_rdma_device"]

IB_ROOT = "/sys/class/infiniband"
DEV_ROOT = "/dev/infiniband"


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


def select_rdma_device(
    local_rank: Optional[int] = None, root: str = IB_ROOT, dev_root: str = DEV_ROOT
) -> Optional[str]:
    """The one NIC this rank should use, or None when the host has no usable RDMA device.

    `local_rank` should be the accelerator's index on the node. Processes that do not export
    ``LOCAL_RANK`` (vLLM's worker subprocesses) must pass it, or they all share the first NIC.
    """
    devices = local_rdma_devices(root, dev_root)
    if not devices:
        return None
    if local_rank is None:
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", 0)) or 0)
    return devices[local_rank % len(devices)]


def configure_ucx(local_rank: Optional[int] = None) -> None:
    """Point UCX at one usable NIC, or away from verbs entirely. Never overrides the user."""
    if os.environ.get("UCX_NET_DEVICES") or os.environ.get("UCX_TLS"):
        return
    device = select_rdma_device(local_rank)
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
