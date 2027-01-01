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

import ctypes
import fcntl
import functools
import ipaddress
import json
import logging
import os
import platform
import re
import socket
import struct
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

_ORIG_SUBPROCESS_RUN = subprocess.run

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
        if device.name.startswith(("rxe", "siw")):
            continue
        try:
            if device.is_symlink() and "/devices/virtual/" in str(device.resolve()):
                continue
        except OSError:
            pass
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


def _netdev_ipv6(ifname: str) -> Optional[str]:
    """First usable global/ULA (non-link-local) IPv6 address of Linux interface ``ifname``, or None."""
    try:
        lines = Path("/proc/net/if_inet6").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        parts = line.split()
        if len(parts) < 6 or parts[5] != ifname:
            continue
        hex_addr = parts[0]
        if len(hex_addr) != 32:
            continue
        try:
            addr = ipaddress.IPv6Address(int(hex_addr, 16))
        except ValueError:
            continue
        if not (addr.is_unspecified or addr.is_loopback or addr.is_link_local or addr.is_multicast):
            return str(addr)
    return None


def _rdma_dev_netdevs(dev_port: str, root: str = IB_ROOT) -> list[str]:
    """Return Linux netdev names associated with RDMA ``<dev>[:<port>]`` via sysfs."""
    dev_name, port_name = dev_port.split(":", 1) if ":" in dev_port else (dev_port, "1")
    root_path = Path(root)
    names: list[str] = []

    def _add(name: str) -> None:
        clean = name.strip()
        if clean and clean not in names:
            names.append(clean)

    net_dir = root_path / dev_name / "device" / "net"
    if net_dir.is_dir():
        for iface in sorted(net_dir.iterdir(), key=_natural):
            _add(iface.name)

    ndevs_dir = root_path / dev_name / "ports" / port_name / "gid_attrs" / "ndevs"
    if ndevs_dir.is_dir():
        for entry in sorted(ndevs_dir.iterdir(), key=_natural):
            try:
                _add(entry.read_text(encoding="utf-8"))
            except OSError:
                continue

    if root == IB_ROOT:
        for iface in list(names):
            net_sys = Path("/sys/class/net") / iface
            master = net_sys / "master"
            if master.exists():
                try:
                    _add(master.resolve().name)
                except OSError:
                    pass
            if net_sys.is_dir():
                for lower in sorted(net_sys.glob("lower_*"), key=_natural):
                    try:
                        _add(lower.resolve().name)
                    except OSError:
                        _add(lower.name[len("lower_") :])
    return names


def _rdma_dev_aliases(dev_port: str, root: str = IB_ROOT) -> set[str]:
    """All identifiers (RDMA device/port and associated netdevs/bond members) for ``dev_port``."""
    dev_name = dev_port.split(":", 1)[0]
    aliases = {dev_port, dev_name}
    aliases.update(_rdma_dev_netdevs(dev_port, root=root))
    return aliases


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


def rdma_device_ip(dev_port: str, root: str = IB_ROOT) -> Optional[str]:
    """First usable IPv4 or global/ULA IPv6 address bound to RDMA device ``<dev>[:<port>]``.

    Prefers IPv4 (via :func:`rdma_device_ipv4`), then falls back to non-link-local IPv6 RoCE GIDs
    or associated Linux netdev IPv6 addresses (for IPv6-only RoCE fabrics).
    """
    ipv4 = rdma_device_ipv4(dev_port, root=root)
    if ipv4:
        return ipv4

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
            addr = ipaddress.IPv6Address(raw)
        except ValueError:
            continue
        if addr.ipv4_mapped is not None:
            continue
        if not (addr.is_unspecified or addr.is_loopback or addr.is_link_local or addr.is_multicast):
            return str(addr)

    for iface in _rdma_dev_netdevs(dev_port, root=root):
        ipv6 = _netdev_ipv6(iface)
        if ipv6:
            return ipv6
    return None


@functools.lru_cache(maxsize=1)
def _load_libascendcl() -> Optional[ctypes.CDLL]:
    """Load CANN ``libascendcl.so`` from loader path or standard Ascend directories."""
    try:
        return ctypes.CDLL("libascendcl.so")
    except OSError:
        pass
    machine = platform.machine()
    triplet = {"x86_64": "x86_64-linux", "aarch64": "aarch64-linux"}.get(machine, f"{machine}-linux")
    roots: list[str] = []
    home = os.environ.get("ASCEND_HOME_PATH", "").strip()
    if home:
        roots.append(home)
    roots.extend(("/usr/local/Ascend/ascend-toolkit/latest", "/usr/local/Ascend/nnrt/latest"))
    for root in roots:
        for sub in ("lib64", os.path.join(triplet, "lib64")):
            path = os.path.join(root, sub, "libascendcl.so")
            if os.path.isfile(path):
                try:
                    return ctypes.CDLL(path)
                except OSError:
                    continue
    return None


def _acl_call_int32(lib: Any, symbol: str, dev_id: int) -> Optional[int]:
    fn = getattr(lib, symbol, None)
    if fn is None:
        return None
    try:
        fn.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
        fn.restype = ctypes.c_int32
    except (AttributeError, TypeError):
        pass
    out = ctypes.c_int32(-1)
    try:
        ret = int(fn(ctypes.c_int32(dev_id), ctypes.byref(out)))
    except Exception as exc:  # noqa: BLE001
        logger.debug("P2P: %s(%d) raised: %s", symbol, dev_id, exc)
        return None
    if ret != 0 or out.value < 0:
        logger.warning("P2P: %s(%d) failed (ret=%d, out=%d)", symbol, dev_id, ret, out.value)
        return None
    return int(out.value)


def _acl_resolve_npu_ids(user_dev_id: int) -> tuple[Optional[int], Optional[int]]:
    """Resolve ``(phy_dev_id, logic_dev_id)`` from ``user_dev_id`` via CANN ``libascendcl.so``.

    Matches vLLM-Ascend / HIXL / Mooncake: resolves through CANN runtime APIs rather than
    parsing ``ASCEND_RT_VISIBLE_DEVICES`` so both process visibility and container remapping
    (e.g. ``ASCEND_VISIBLE_DEVICES``) are handled authoritatively.
    """
    lib = _load_libascendcl()
    if lib is None:
        return None, None
    logic_id = _acl_call_int32(lib, "aclrtGetLogicDevIdByUserDevId", user_dev_id)
    phy_id = _acl_call_int32(lib, "aclrtGetPhyDevIdByUserDevId", user_dev_id)
    if phy_id is None and logic_id is not None:
        phy_id = _acl_call_int32(lib, "aclrtGetPhyDevIdByLogicDevId", logic_id)
    return phy_id, logic_id


_ACL_DEV_ATTR_SUPER_POD_ID = 405
_NPU_SUPER_POD_ID_NONE = 0xFFFFFFFF


def _npu_super_pod_id(device_id: Optional[int] = None) -> Optional[int]:
    """Return the Ascend SuperPod ID for ``device_id`` via ``aclrtGetDeviceInfo``, or None.

    Returns ``_NPU_SUPER_POD_ID_NONE`` (``0xFFFFFFFF``) on standalone / non-SuperPod Ascend
    servers, a valid SuperPod ID (``< 0xFFFFFFFF``) on multi-node SuperPods, and ``None`` when
    unsupported (Atlas A2/A3, CPU, or older CANN).
    """
    user_id = int(device_id) if device_id is not None else _active_npu_device()
    if user_id is None:
        return None
    lib = _load_libascendcl()
    if lib is None:
        return None
    fn = getattr(lib, "aclrtGetDeviceInfo", None)
    if fn is None:
        return None
    try:
        fn.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
        fn.restype = ctypes.c_int32
    except (AttributeError, TypeError):
        pass
    out = ctypes.c_int64(-1)
    try:
        ret = int(fn(ctypes.c_uint32(user_id), ctypes.c_int(_ACL_DEV_ATTR_SUPER_POD_ID), ctypes.byref(out)))
    except Exception:  # noqa: BLE001
        return None
    if ret != 0 or out.value < 0:
        return None
    return int(out.value) & 0xFFFFFFFF


def _active_npu_device() -> Optional[int]:
    try:
        import torch

        if hasattr(torch, "npu") and torch.npu.is_available():
            return int(torch.npu.current_device())
    except Exception:  # noqa: BLE001
        return None
    return None


def _resolve_npu_device_ids(device_id: Optional[int] = None) -> tuple[Optional[int], int, Optional[int]]:
    """Resolve ``(phy_id, user_id, logic_id)`` for an Ascend NPU process.

    Never parses ``ASCEND_RT_VISIBLE_DEVICES``: when an NPU runtime is active (or ``device_id``
    is explicitly provided), translates ``user_id`` through CANN ACL APIs. Falls back to
    ``LOCAL_RANK`` / ``RANK`` only on CPU-only processes without an active NPU runtime.
    """
    if device_id is not None:
        user_id = int(device_id)
        has_npu = True
    else:
        active = _active_npu_device()
        if active is not None:
            user_id = active
            has_npu = True
        else:
            has_npu = False
            env_local_rank = os.environ.get("LOCAL_RANK")
            if env_local_rank is not None and env_local_rank.strip() != "":
                user_id = int(env_local_rank)
            else:
                user_id = int(os.environ.get("RANK", 0) or 0)

    phy_id, logic_id = _acl_resolve_npu_ids(user_id) if has_npu else (None, None)
    # An ordinal is a balancing hint, not a physical-table key when ACL translation fails.
    return phy_id, user_id, logic_id


@functools.lru_cache(maxsize=1)
def _load_nvml() -> Optional[ctypes.CDLL]:
    """Load and initialize NVIDIA ``libnvidia-ml.so.1`` once per process, or None."""
    try:
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
        if init_fn is None:
            return None
        init_fn.restype = ctypes.c_int
        if int(init_fn()) != 0:
            return None
        return lib
    except OSError:
        return None


@functools.lru_cache(maxsize=32)
def _nvml_physical_index(pci_bdf: str) -> Optional[int]:
    """Host physical GPU index for ``pci_bdf`` via NVML, or None if unavailable."""
    if not pci_bdf:
        return None
    lib = _load_nvml()
    if lib is None:
        return None
    get_handle = getattr(lib, "nvmlDeviceGetHandleByPciBusId_v2", None) or getattr(
        lib, "nvmlDeviceGetHandleByPciBusId", None
    )
    get_index = getattr(lib, "nvmlDeviceGetIndex", None)
    if get_handle is None or get_index is None:
        return None
    try:
        get_handle.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        get_handle.restype = ctypes.c_int
        get_index.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        get_index.restype = ctypes.c_int
    except (AttributeError, TypeError):
        pass
    handle = ctypes.c_void_p()
    try:
        if int(get_handle(pci_bdf.encode("ascii"), ctypes.byref(handle))) != 0:
            return None
        idx = ctypes.c_uint()
        if int(get_index(handle, ctypes.byref(idx))) != 0:
            return None
        return int(idx.value)
    except Exception:  # noqa: BLE001
        return None


_NPU_SMI_TIMEOUT_S = 30.0
_NPU_SMI_TOPO_TIMEOUT_S = 60.0
_npu_smi_chip_cache: Optional[tuple[str, dict[int, tuple[int, int, bool]]]] = None
_npu_smi_topo_cache: Optional[tuple[dict[int, list[str]], dict[int, frozenset[int]]]] = None
_npu_pci_bdf_cache: dict[tuple[Optional[int], Optional[int]], Optional[str]] = {}


def _npu_smi_chip_table() -> tuple[str, dict[int, tuple[int, int, bool]]]:
    """Parse ``npu-smi info -m`` into ``(id_kind, {id: (card_id, chip_id, is_multi_chip)})``."""
    global _npu_smi_chip_cache
    if _npu_smi_chip_cache is not None:
        return _npu_smi_chip_cache
    try:
        res = subprocess.run(
            ["npu-smi", "info", "-m"], capture_output=True, text=True, timeout=_NPU_SMI_TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired:
        logger.warning("P2P: `npu-smi info -m` timed out after %.0fs; skipping cache", _NPU_SMI_TIMEOUT_S)
        return "card", {}
    except (OSError, subprocess.SubprocessError):
        _npu_smi_chip_cache = ("card", {})
        return _npu_smi_chip_cache
    if res.returncode != 0:
        return "card", {}
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    if not lines:
        return "card", {}

    header = [col.strip() for col in re.split(r"\s{2,}|\t+", lines[0]) if col.strip()]
    col_idx = {name: i for i, name in enumerate(header)}
    npu_id_idx = col_idx.get("NPU ID")
    if npu_id_idx is None:
        return "card", {}
    chip_id_idx = col_idx.get("Chip ID")
    if "Chip Logic ID" in col_idx:
        id_kind = "logic"
        key_idx: Optional[int] = col_idx["Chip Logic ID"]
    elif "Chip Phy-ID" in col_idx:
        id_kind = "phy"
        key_idx = col_idx["Chip Phy-ID"]
    else:
        id_kind = "card"
        key_idx = None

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
        if key_idx is not None:
            if len(parts) <= key_idx or not parts[key_idx].isdigit():
                continue
            row_id = int(parts[key_idx])
        else:
            row_id = card_id
        entries.append((row_id, card_id, chip_id))
        chips_per_card[card_id] = chips_per_card.get(card_id, 0) + 1
    result = (
        id_kind,
        {row_id: (card_id, chip_id, chips_per_card[card_id] > 1) for row_id, card_id, chip_id in entries},
    )
    _npu_smi_chip_cache = result
    return result


def _clear_npu_smi_chip_cache() -> None:
    global _npu_smi_chip_cache
    _npu_smi_chip_cache = None


_npu_smi_chip_table.cache_clear = _clear_npu_smi_chip_cache  # type: ignore[attr-defined]


def _npu_smi_chip_map() -> dict[int, tuple[int, int, bool]]:
    """Map NPU physical/logic chip index to ``(card_id, chip_id, is_multi_chip)`` via ``npu-smi info -m``."""
    return _npu_smi_chip_table()[1]


_npu_smi_chip_map.cache_clear = _clear_npu_smi_chip_cache  # type: ignore[attr-defined]


_NPU_TOPO_NIC_TIER: dict[str, int] = {
    "UB": 0,
    "PIX": 1,
    "PXB": 2,
    "PHB": 3,
    "SIO": 4,
}


def _read_npu_smi_topo_stdout() -> Optional[str]:
    """Run ``npu-smi info -t topo`` with a per-boot cross-process cache under ``/tmp``.

    When 32+ colocated processes initialize concurrently on a multi-NPU host, ``npu-smi``
    serializes on an internal DCMI lock and can exceed 60s if every process invokes it
    simultaneously. Because physical NPU/NIC topology is immutable within a boot, a single
    ``flock``-guarded invocation populates a per-boot cache file and sibling processes read it
    in <1 ms. Bypassed whenever ``subprocess.run`` is monkeypatched (e.g. in unit tests).
    """

    def _invoke() -> Optional[str]:
        try:
            res = subprocess.run(
                ["npu-smi", "info", "-t", "topo"],
                capture_output=True,
                text=True,
                timeout=_NPU_SMI_TOPO_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired:
            logger.warning("P2P: `npu-smi info -t topo` timed out after %.0fs; skipping cache", _NPU_SMI_TOPO_TIMEOUT_S)
            return None
        except (OSError, subprocess.SubprocessError):
            return ""
        if res.returncode != 0:
            return None
        return res.stdout

    if subprocess.run is not _ORIG_SUBPROCESS_RUN:
        return _invoke()

    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        boot_id = ""
    if not boot_id:
        return _invoke()

    tmp_dir = tempfile.gettempdir()
    cache_path = os.path.join(tmp_dir, f"verl_p2p_npu_topo_{boot_id}.txt")
    lock_path = os.path.join(tmp_dir, f"verl_p2p_npu_topo_{boot_id}.lock")

    try:
        cached = Path(cache_path).read_text(encoding="utf-8")
        if cached:
            return cached
    except OSError:
        pass

    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
    except OSError:
        return _invoke()
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            cached = Path(cache_path).read_text(encoding="utf-8")
            if cached:
                return cached
        except OSError:
            pass
        stdout = _invoke()
        if stdout:
            try:
                fd, tmp_name = tempfile.mkstemp(prefix="verl_p2p_npu_topo_", dir=tmp_dir)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fh.write(stdout)
                    os.chmod(tmp_name, 0o644)
                    os.replace(tmp_name, cache_path)
                except OSError:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
            except OSError:
                pass
        return stdout
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)


def _npu_smi_topo_tables() -> tuple[dict[int, list[str]], dict[int, frozenset[int]]]:
    """Parse ``npu-smi info -t topo`` into ``(npu_to_nics, npu_ub_peers)``.

    * ``npu_to_nics`` maps ``npu_id`` to the closest-tier locally affine RDMA NICs
      (``UB``, ``PIX``, ``PXB``, ``PHB``, ``SIO``; excluding cross-NUMA ``SYS`` and ``NA``).
      This resolves UB-attached Host RoCE NIC affinity on Ascend 950 servers even when multiple
      NICs share a PCIe root port or are listed by Linux netdev name.
    * ``npu_ub_peers`` maps ``npu_id`` to other ``npu_id``s connected within the same
      intra-node UB domain (``UB`` or ``UB_SW#`` links, excluding PCIe-only ``PHB``/``SYS``).
    """
    global _npu_smi_topo_cache
    if _npu_smi_topo_cache is not None:
        return _npu_smi_topo_cache
    stdout = _read_npu_smi_topo_stdout()
    if stdout is None:
        return {}, {}
    if stdout == "":
        _npu_smi_topo_cache = ({}, {})
        return _npu_smi_topo_cache

    lines = stdout.splitlines()
    nic_label_to_devs: dict[str, list[str]] = {}
    for line in lines:
        m = re.match(r"^\s*(NIC\d+)\s*:\s*(.*)$", line)
        if m:
            tokens = [tok.strip() for tok in m.group(2).split() if tok.strip()]
            if tokens:
                nic_label_to_devs[m.group(1)] = tokens

    header_cols: list[str] = []
    npu_to_nics: dict[int, list[str]] = {}
    npu_ub_peers: dict[int, frozenset[int]] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if not header_cols:
            if any(p.startswith("NPU") for p in parts):
                header_cols = parts
            continue
        m = re.match(r"^NPU(\d+)$", parts[0])
        if not m:
            continue
        npu_id = int(m.group(1))
        row_vals = parts[1:]
        best_tier: Optional[int] = None
        best_nics: list[str] = []
        ub_peers: set[int] = set()
        for col_name, rel in zip(header_cols, row_vals, strict=False):
            rel_up = rel.upper()
            rel_tokens = rel_up.split("&")
            if col_name.startswith("NIC"):
                tiers = [_NPU_TOPO_NIC_TIER[t] for t in rel_tokens if t in _NPU_TOPO_NIC_TIER]
                if not tiers:
                    continue
                tier = min(tiers)
                dev_names = nic_label_to_devs.get(col_name)
                if not dev_names:
                    continue
                if best_tier is None or tier < best_tier:
                    best_tier = tier
                    best_nics = list(dict.fromkeys(dev_names))
                elif tier == best_tier:
                    for dev_name in dev_names:
                        if dev_name not in best_nics:
                            best_nics.append(dev_name)
            elif any(tok == "UB" or tok.startswith("UB_SW") for tok in rel_tokens):
                peer_m = re.match(r"^NPU(\d+)$", col_name)
                if peer_m:
                    peer_id = int(peer_m.group(1))
                    if peer_id != npu_id:
                        ub_peers.add(peer_id)
        if best_nics:
            npu_to_nics[npu_id] = best_nics
        if ub_peers:
            npu_ub_peers[npu_id] = frozenset(ub_peers)
    result = (npu_to_nics, npu_ub_peers)
    _npu_smi_topo_cache = result
    return result


def _clear_npu_smi_topo_cache() -> None:
    global _npu_smi_topo_cache
    _npu_smi_topo_cache = None


_npu_smi_topo_tables.cache_clear = _clear_npu_smi_topo_cache  # type: ignore[attr-defined]


def _npu_smi_topo_nic_map() -> dict[int, list[str]]:
    """Return ``{npu_id: [rdma_dev_name, ...]}`` for best-tier locally affine NICs."""
    return _npu_smi_topo_tables()[0]


def _npu_smi_topo_ub_peers() -> dict[int, frozenset[int]]:
    """Return ``{npu_id: frozenset({peer_npu_id, ...})}`` for UB-connected peer NPUs."""
    return _npu_smi_topo_tables()[1]


_npu_smi_topo_nic_map.cache_clear = _clear_npu_smi_topo_cache  # type: ignore[attr-defined]
_npu_smi_topo_ub_peers.cache_clear = _clear_npu_smi_topo_cache  # type: ignore[attr-defined]


def _npu_pci_bdf_for_id(phys_npu_id: Optional[int], logic_npu_id: Optional[int] = None) -> Optional[str]:
    """PCIe BDF (``dddd:bb:dd.f``) of Ascend NPU ``(phys_npu_id, logic_npu_id)`` via ``npu-smi``, or None."""
    cache_key = (phys_npu_id, logic_npu_id)
    if cache_key in _npu_pci_bdf_cache:
        return _npu_pci_bdf_cache[cache_key]
    id_kind, chip_map = _npu_smi_chip_table()
    if not chip_map:
        return None
    lookup_key = logic_npu_id if id_kind == "logic" else phys_npu_id
    if lookup_key is None or lookup_key not in chip_map:
        return None

    card_id, chip_id, multi_chip = chip_map[lookup_key]
    cmds: list[list[str]] = []
    if multi_chip:
        cmds.append(["npu-smi", "info", "-t", "board", "-i", str(card_id), "-c", str(chip_id)])
    cmds.append(["npu-smi", "info", "-t", "board", "-i", str(card_id)])

    timed_out = False
    for cmd in cmds:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=_NPU_SMI_TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired:
            logger.warning("P2P: `%s` timed out after %.0fs; skipping cache", " ".join(cmd), _NPU_SMI_TIMEOUT_S)
            timed_out = True
            break
        except (OSError, subprocess.SubprocessError):
            return None
        if res.returncode != 0:
            continue
        for line in res.stdout.splitlines():
            if "PCIe Bus Info" in line:
                bdf = line.split()[-1].strip().lower()
                if _PCI_BDF_RE.match(bdf):
                    _npu_pci_bdf_cache[cache_key] = bdf
                    return bdf
    if not timed_out:
        _npu_pci_bdf_cache[cache_key] = None
    return None


def _clear_npu_pci_bdf_cache() -> None:
    _npu_pci_bdf_cache.clear()


_npu_pci_bdf_for_id.cache_clear = _clear_npu_pci_bdf_cache  # type: ignore[attr-defined]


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


def _nearest_rdma_devices(
    devices: list[str], root: Path, gpu_bdf: str, pci_root: Path, *, min_pci_depth: int = 0
) -> list[str]:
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
    if best_score[0] < min_pci_depth or best_score[:2] == (0, 0):
        return []
    return [dev_port for score, dev_port in scored if score == best_score]


def _active_gpu_device() -> Optional[int]:
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.current_device())
    except Exception:  # noqa: BLE001
        return None
    return None


def _resolve_gpu_physical_rank(pci_bdf: Optional[str] = None) -> int:
    """Resolve the process's physical GPU index on the node.

    Queries NVML ``nvmlDeviceGetHandleByPciBusId`` → ``nvmlDeviceGetIndex`` when a PCIe BDF is
    available (authoritative across ``CUDA_VISIBLE_DEVICES`` integer/UUID isolation and container
    remapping). Never parses ``CUDA_VISIBLE_DEVICES``; falls back to the active GPU ordinal,
    ``LOCAL_RANK``, or ``RANK`` when NVML is unavailable.
    """
    if pci_bdf:
        nvml_idx = _nvml_physical_index(pci_bdf)
        if nvml_idx is not None:
            return nvml_idx

    active = _active_gpu_device()
    if active is not None and active > 0:
        return active
    env_local_rank = os.environ.get("LOCAL_RANK")
    if env_local_rank is not None and env_local_rank.strip() != "":
        return int(env_local_rank)
    if active is not None:
        return active
    return int(os.environ.get("RANK", 0) or 0)


def _select_from_devices(
    devices: list[str],
    root: str,
    *,
    pci_root: str = PCI_ROOT,
    pci_bdf: Optional[str] = None,
    phys_rank: int | Callable[[], int] = 0,
) -> Optional[str]:
    if not devices:
        return None
    root_path = Path(root)
    candidates = _nearest_rdma_devices(devices, root_path, pci_bdf, Path(pci_root)) if pci_bdf else []
    if not candidates:
        candidates = _prefer_max_rate(devices, root_path)
    if len(candidates) == 1:
        return candidates[0]
    rank = phys_rank() if callable(phys_rank) else phys_rank
    return candidates[rank % len(candidates)]


def select_rdma_device(
    root: str = IB_ROOT,
    dev_root: str = DEV_ROOT,
    *,
    pci_root: str = PCI_ROOT,
    gpu_pci_bdf: Optional[str] = None,
) -> Optional[str]:
    """The one NIC this process should use, or None when the host has no usable RDMA device.

    Auto-detects the nearest usable NIC to the active GPU via sysfs PCIe / NUMA topology
    (breaking ties by link rate and NVML physical GPU index), falling back to the highest-rate
    devices indexed by NVML physical GPU index or ``LOCAL_RANK`` / ``RANK``.
    """
    devices = local_rdma_devices(root, dev_root)
    if not devices:
        return None
    bdf = gpu_pci_bdf if gpu_pci_bdf is not None else _current_gpu_pci_bdf()
    return _select_from_devices(
        devices,
        root,
        pci_root=pci_root,
        pci_bdf=bdf,
        phys_rank=lambda: _resolve_gpu_physical_rank(pci_bdf=bdf),
    )


def _nic_name_from_topo_file(path: str, user_device_id: int) -> Optional[str]:
    """Look up preferred RDMA NIC name in a HIXL ``nic_topo.json`` file.

    Matches HIXL's ``comm_resource_config.nic_topo_path`` contract: keys are
    ``npu:<user_device_id>`` (the process-visible ordinal from ``aclrtGetDevice``), formatted as
    ``{"npu:<user_device_id>": [["<nic_name>"], []], ...}``.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("P2P: failed to read NIC topo file %s: %s", path, exc)
        return None
    if not isinstance(data, dict):
        logger.warning("P2P: NIC topo file %s must contain a JSON object", path)
        return None
    entry = data.get(f"npu:{user_device_id}")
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
    phys_id, user_id, logic_id = _resolve_npu_device_ids(device_id=device_id)

    if nic_topo_path:
        topo_nic = _nic_name_from_topo_file(nic_topo_path, user_id)
        if topo_nic:
            ip = rdma_device_ip(topo_nic, root=root)
            if ip:
                return topo_nic, ip
            logger.warning("P2P: NIC %s from topo file %s has no usable IP address", topo_nic, nic_topo_path)

    devices = local_rdma_devices(root, dev_root)
    if not devices:
        return None, None
    ip_by_dev: dict[str, str] = {}
    for dev_port in devices:
        ip = rdma_device_ip(dev_port, root=root)
        if ip:
            ip_by_dev[dev_port] = ip
    if not ip_by_dev:
        return None, None

    # Prefer explicit NPU-to-NIC affinity from `npu-smi info -t topo` on real hosts when no
    # explicit PCIe BDF override is passed (e.g. UB-attached Host RoCE NICs on Ascend 950).
    if root == IB_ROOT and dev_root == DEV_ROOT and npu_pci_bdf is None:
        topo_map = _npu_smi_topo_nic_map()
        lookup_id = phys_id if phys_id is not None else logic_id
        if lookup_id is not None and lookup_id in topo_map:
            preferred_names = set(topo_map[lookup_id])
            topo_candidates = [
                dev_port for dev_port in ip_by_dev if preferred_names & _rdma_dev_aliases(dev_port, root=root)
            ]
            if topo_candidates:
                topo_bdf: Optional[str] = None
                if len(topo_candidates) > 1 and (device_id is not None or _active_npu_device() is not None):
                    topo_bdf = _npu_pci_bdf_for_id(phys_id, logic_id)
                chosen = _select_from_devices(
                    topo_candidates,
                    root,
                    pci_root=pci_root,
                    pci_bdf=topo_bdf,
                    phys_rank=lookup_id,
                )
                if chosen is not None:
                    return chosen, ip_by_dev[chosen]

    bdf = npu_pci_bdf
    if bdf is None and (device_id is not None or _active_npu_device() is not None):
        bdf = _npu_pci_bdf_for_id(phys_id, logic_id)

    # When an NPU has no RoCE NIC directly under its own PCIe switch, inherit direct PCIe-shared
    # NIC(s) from its UB-connected peer NPUs before falling back to whole-NUMA round-robin.
    if root == IB_ROOT and dev_root == DEV_ROOT and npu_pci_bdf is None:
        lookup_id = phys_id if phys_id is not None else logic_id
        dev_list = list(ip_by_dev)
        root_path = Path(root)
        pci_path = Path(pci_root)
        has_direct_pci_nic = bool(bdf and _nearest_rdma_devices(dev_list, root_path, bdf, pci_path, min_pci_depth=1))
        if not has_direct_pci_nic and lookup_id is not None:
            ub_peers = _npu_smi_topo_ub_peers().get(lookup_id, ())
            peer_nic_set: set[str] = set()
            for peer_id in sorted(ub_peers):
                peer_bdf = _npu_pci_bdf_for_id(peer_id, peer_id)
                if not peer_bdf:
                    continue
                peer_nic_set.update(_nearest_rdma_devices(dev_list, root_path, peer_bdf, pci_path, min_pci_depth=1))
            if peer_nic_set:
                ub_group_nics = [d for d in dev_list if d in peer_nic_set]
                chosen = _select_from_devices(
                    ub_group_nics,
                    root,
                    pci_root=pci_root,
                    pci_bdf=None,
                    phys_rank=lookup_id,
                )
                if chosen is not None:
                    return chosen, ip_by_dev[chosen]

    if bdf is None and phys_id is None:
        logger.warning(
            "P2P: NPU physical ID and PCIe topology are unresolved; using user ordinal %d only for NIC balancing. "
            "Use an explicit NIC topology or RoCE IP when automatic affinity is required.",
            user_id,
        )
    chosen = _select_from_devices(
        list(ip_by_dev),
        root,
        pci_root=pci_root,
        pci_bdf=bdf,
        phys_rank=phys_id if phys_id is not None else user_id,
    )
    if chosen is None:
        return None, None
    return chosen, ip_by_dev[chosen]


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
