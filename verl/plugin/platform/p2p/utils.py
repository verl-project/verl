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

import functools
import ipaddress
import json
import logging
import os
import re
import socket
import struct
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

__all__ = [
    "IB_ROOT",
    "PCI_ROOT",
    "configure_ucx",
    "local_rdma_devices",
    "rdma_device_ipv4",
    "resolve_npu_roce_ip",
    "select_rdma_device",
]

IB_ROOT = "/sys/class/infiniband"
DEV_ROOT = "/dev/infiniband"
PCI_ROOT = "/sys/bus/pci/devices"
_VISIBLE_DEVICES_ENVS = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES")
_PCI_BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$")
_RATE_RE = re.compile(r"(\d+(?:\.\d+)?)")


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


def _port_rate_gbps(port: Path) -> float:
    """Link rate in Gb/s parsed from ``<port>/rate`` (e.g. ``400 Gb/sec (4X NDR)``), or 0.0."""
    try:
        match = _RATE_RE.search((port / "rate").read_text())
        return float(match.group(1)) if match else 0.0
    except (OSError, ValueError):
        return 0.0


def _device_rate_gbps(dev_port: str, root: Path) -> float:
    dev_name, port_name = dev_port.split(":", 1) if ":" in dev_port else (dev_port, "1")
    return _port_rate_gbps(root / dev_name / "ports" / port_name)


def _prefer_max_rate(devices: list[str], root: Path) -> list[str]:
    """Keep only devices matching the highest advertised link rate when rates are reported."""
    if len(devices) <= 1:
        return devices
    rated = [(dev_port, _device_rate_gbps(dev_port, root)) for dev_port in devices]
    max_rate = max(rate for _, rate in rated)
    if max_rate <= 0.0:
        return devices
    return [dev_port for dev_port, rate in rated if rate == max_rate]


def _netdev_ipv4(ifname: str) -> Optional[str]:
    """IPv4 address of Linux network interface ``ifname`` via ``SIOCGIFADDR``, or None."""
    try:
        import fcntl
    except ImportError:
        return None
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            packed = fcntl.ioctl(sock.fileno(), 0x8915, struct.pack("256s", ifname[:15].encode("utf-8")))
            addr = ipaddress.IPv4Address(packed[20:24])
            if not (addr.is_unspecified or addr.is_loopback or addr.is_link_local):
                return str(addr)
    except (OSError, ValueError):
        return None
    return None


def rdma_device_ipv4(dev_port: str, root: str = IB_ROOT) -> Optional[str]:
    """First usable IPv4 address bound to RDMA device ``<dev>[:<port>]``, or None.

    Checks IPv4-mapped RoCE GIDs under ``<root>/<dev>/ports/<port>/gids/*`` first (matching
    HIXL's ``IbverbsProxy::GetNicIpv4ByName``), then falls back to querying the associated
    Linux netdev under ``<root>/<dev>/device/net/*``.
    """
    dev_name, port_name = dev_port.split(":", 1) if ":" in dev_port else (dev_port, "1")
    root_path = Path(root)
    gids = root_path / dev_name / "ports" / port_name / "gids"
    for gid in sorted(gids.glob("*"), key=_natural) if gids.is_dir() else []:
        try:
            raw = gid.read_text().strip()
        except OSError:
            continue
        if not raw or not (set(raw) - set("0:")):
            continue
        try:
            mapped = ipaddress.IPv6Address(raw).ipv4_mapped
        except ValueError:
            continue
        if mapped is not None and not (mapped.is_unspecified or mapped.is_loopback or mapped.is_link_local):
            return str(mapped)

    net_dir = root_path / dev_name / "device" / "net"
    if net_dir.is_dir():
        for iface in sorted(net_dir.iterdir(), key=_natural):
            ip = _netdev_ipv4(iface.name)
            if ip:
                return ip
    return None


@functools.lru_cache(maxsize=1)
def _npu_smi_chip_map() -> dict[int, tuple[int, int, bool]]:
    """Map NPU physical/logic chip index to ``(card_id, chip_id, is_multi_chip)`` via ``npu-smi info -m``."""
    try:
        res = subprocess.run(["npu-smi", "info", "-m"], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return {}
    if res.returncode != 0:
        return {}
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    if not lines:
        return {}

    header = [col.strip() for col in re.split(r"\s{2,}|\t+", lines[0]) if col.strip()]
    col_idx = {name: i for i, name in enumerate(header)}
    npu_id_idx = col_idx.get("NPU ID")
    if npu_id_idx is None:
        return {}
    chip_id_idx = col_idx.get("Chip ID")
    logic_id_idx = col_idx.get("Chip Logic ID")
    if logic_id_idx is None:
        logic_id_idx = col_idx.get("Chip Phy-ID")

    entries: list[tuple[int, int, int]] = []
    chips_per_card: dict[int, int] = {}
    for line in lines[1:]:
        parts = line.split()
        if len(parts) <= npu_id_idx or not parts[npu_id_idx].isdigit():
            continue
        card_id = int(parts[npu_id_idx])
        chip_id = 0
        if chip_id_idx is not None and len(parts) > chip_id_idx and parts[chip_id_idx].isdigit():
            chip_id = int(parts[chip_id_idx])
        if logic_id_idx is not None:
            if len(parts) <= logic_id_idx or not parts[logic_id_idx].isdigit():
                continue
            logic_id = int(parts[logic_id_idx])
        else:
            logic_id = card_id
        entries.append((logic_id, card_id, chip_id))
        chips_per_card[card_id] = chips_per_card.get(card_id, 0) + 1
    return {logic_id: (card_id, chip_id, chips_per_card[card_id] > 1) for logic_id, card_id, chip_id in entries}


@functools.lru_cache(maxsize=32)
def _npu_pci_bdf_for_id(phys_npu_id: int) -> Optional[str]:
    """PCIe BDF (``dddd:bb:dd.f``) of physical Ascend NPU ``phys_npu_id`` via ``npu-smi``, or None."""
    chip_map = _npu_smi_chip_map()
    cmds: list[list[str]] = []
    if phys_npu_id in chip_map:
        card_id, chip_id, multi_chip = chip_map[phys_npu_id]
        if multi_chip:
            cmds.append(["npu-smi", "info", "-t", "board", "-i", str(card_id), "-c", str(chip_id)])
        cmds.append(["npu-smi", "info", "-t", "board", "-i", str(card_id)])
    else:
        cmds.append(["npu-smi", "info", "-t", "board", "-i", str(phys_npu_id)])

    for cmd in cmds:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        if res.returncode != 0:
            continue
        for line in res.stdout.splitlines():
            if "PCIe Bus Info" in line:
                bdf = line.split()[-1].strip().lower()
                if _PCI_BDF_RE.match(bdf):
                    return bdf
    return None


def _current_npu_pci_bdf(device_id: Optional[int] = None) -> Optional[str]:
    """PCIe BDF of the active Ascend NPU, or None if unavailable."""
    if device_id is None:
        try:
            import torch

            if not (hasattr(torch, "npu") and torch.npu.is_available()):
                return None
            device_id = int(torch.npu.current_device())
        except Exception:  # noqa: BLE001
            return None
    phys_id = _resolve_physical_rank(device_id=device_id)
    return _npu_pci_bdf_for_id(phys_id)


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

    scored: list[tuple[tuple[int, int, float], str]] = []
    for dev_port in devices:
        dev_name = dev_port.split(":", 1)[0]
        try:
            nic_path = (root / dev_name / "device").resolve(strict=True)
        except OSError:
            continue
        depth = _common_pci_depth(gpu_path, nic_path)
        nic_numa = _read_numa_node(nic_path)
        same_numa = 1 if (gpu_numa is not None and nic_numa is not None and gpu_numa == nic_numa) else 0
        rate = _device_rate_gbps(dev_port, root)
        scored.append(((depth, same_numa, rate), dev_port))

    if not scored:
        return []
    best_score = max(score for score, _ in scored)
    if best_score[:2] == (0, 0):
        return []
    return [dev_port for score, dev_port in scored if score == best_score]


def _resolve_physical_rank(device_id: Optional[int] = None) -> int:
    """Resolve the process's physical accelerator index on the node.

    Determines the logical device index from ``device_id`` (if provided) or ``LOCAL_RANK``,
    falling back to the active CUDA/ROCm/NPU device index (for multiprocess workers that call
    ``set_device()`` without exporting ``LOCAL_RANK``) or ``RANK``. When ``*_VISIBLE_DEVICES``
    isolates a subset of devices (e.g. Ray setting ``CUDA_VISIBLE_DEVICES="4"`` with
    ``LOCAL_RANK="0"``), maps the logical index to the true physical slot so ranks do not collide
    on NIC 0.
    """
    if device_id is not None:
        idx: Optional[int] = int(device_id)
    else:
        env_local_rank = os.environ.get("LOCAL_RANK")
        if env_local_rank is not None and env_local_rank.strip() != "":
            idx = int(env_local_rank)
        else:
            idx = None
            try:
                import torch

                if torch.cuda.is_available():
                    idx = int(torch.cuda.current_device())
                elif hasattr(torch, "npu") and torch.npu.is_available():
                    idx = int(torch.npu.current_device())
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


def _select_from_devices(
    devices: list[str],
    root: str,
    *,
    pci_root: str = PCI_ROOT,
    pci_bdf: Optional[str] = None,
    device_id: Optional[int] = None,
) -> Optional[str]:
    if not devices:
        return None
    phys_rank = _resolve_physical_rank(device_id=device_id)
    root_path = Path(root)
    if pci_bdf:
        nearest = _nearest_rdma_devices(devices, root_path, pci_bdf, Path(pci_root))
        if nearest:
            return nearest[phys_rank % len(nearest)]
    candidates = _prefer_max_rate(devices, root_path)
    return candidates[phys_rank % len(candidates)]


def select_rdma_device(
    root: str = IB_ROOT,
    dev_root: str = DEV_ROOT,
    *,
    pci_root: str = PCI_ROOT,
    gpu_pci_bdf: Optional[str] = None,
) -> Optional[str]:
    """The one NIC this process should use, or None when the host has no usable RDMA device.

    Auto-detects the nearest usable NIC to the active GPU via sysfs PCIe / NUMA topology
    (breaking ties by link rate and physical device index), falling back to the highest-rate
    devices indexed by physical rank resolved from ``*_VISIBLE_DEVICES`` and
    ``LOCAL_RANK`` / active device / ``RANK``.
    """
    devices = local_rdma_devices(root, dev_root)
    if not devices:
        return None
    bdf = gpu_pci_bdf if gpu_pci_bdf is not None else _current_gpu_pci_bdf()
    return _select_from_devices(devices, root, pci_root=pci_root, pci_bdf=bdf)


def _nic_name_from_topo_file(path: str, user_device_id: int, phys_device_id: int) -> Optional[str]:
    """Look up preferred RDMA NIC name in a HIXL/Mooncake ``nic_topo.json`` file.

    Expected format: ``{"npu:<id>": [["<nic_name>"], []], ...}``. Checks ``npu:<user_device_id>``
    first (matching HIXL's ``HostRoceEndpointGenerator``) and falls back to ``npu:<phys_device_id>``.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("P2P: failed to read NIC topo file %s: %s", path, exc)
        return None
    if not isinstance(data, dict):
        logger.warning("P2P: NIC topo file %s must contain a JSON object", path)
        return None
    for key in (f"npu:{user_device_id}", f"npu:{phys_device_id}"):
        entry = data.get(key)
        if (
            isinstance(entry, list)
            and len(entry) >= 1
            and isinstance(entry[0], list)
            and len(entry[0]) >= 1
            and isinstance(entry[0][0], str)
            and entry[0][0].strip()
        ):
            return entry[0][0].strip()
    return None


def _select_npu_roce_nic_and_ip(
    device_id: Optional[int] = None,
    *,
    root: str = IB_ROOT,
    dev_root: str = DEV_ROOT,
    pci_root: str = PCI_ROOT,
    npu_pci_bdf: Optional[str] = None,
    nic_topo_path: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Select the affine Host RoCE NIC and its IPv4 address for an Ascend NPU process."""
    user_id = 0 if device_id is None else int(device_id)
    phys_id = _resolve_physical_rank(device_id=device_id)

    if nic_topo_path:
        topo_nic = _nic_name_from_topo_file(nic_topo_path, user_id, phys_id)
        if topo_nic:
            ip = rdma_device_ipv4(topo_nic, root=root)
            if ip:
                return topo_nic, ip
            logger.warning("P2P: NIC %s from topo file %s has no usable IPv4 address", topo_nic, nic_topo_path)

    devices = local_rdma_devices(root, dev_root)
    if not devices:
        return None, None
    ipv4_by_dev: dict[str, str] = {}
    for dev_port in devices:
        ip = rdma_device_ipv4(dev_port, root=root)
        if ip:
            ipv4_by_dev[dev_port] = ip
    if not ipv4_by_dev:
        return None, None

    bdf = npu_pci_bdf if npu_pci_bdf is not None else _current_npu_pci_bdf(device_id=device_id)
    chosen = _select_from_devices(
        list(ipv4_by_dev),
        root,
        pci_root=pci_root,
        pci_bdf=bdf,
        device_id=device_id,
    )
    if chosen is None:
        return None, None
    return chosen, ipv4_by_dev[chosen]


def resolve_npu_roce_ip(
    device_id: Optional[int] = None,
    *,
    root: str = IB_ROOT,
    dev_root: str = DEV_ROOT,
    pci_root: str = PCI_ROOT,
    npu_pci_bdf: Optional[str] = None,
    nic_topo_path: Optional[str] = None,
) -> Optional[str]:
    """IPv4 address of the affine Host RoCE RDMA NIC for this Ascend NPU process, or None."""
    _nic, ip = _select_npu_roce_nic_and_ip(
        device_id=device_id,
        root=root,
        dev_root=dev_root,
        pci_root=pci_root,
        npu_pci_bdf=npu_pci_bdf,
        nic_topo_path=nic_topo_path,
    )
    return ip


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
