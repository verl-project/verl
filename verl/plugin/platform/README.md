# verl Platform Abstraction Layer

This package provides a **hardware-agnostic platform interface** so that the
rest of the verl codebase never calls `torch.cuda.*` (or `torch.npu.*`, …)
directly.  Instead, all device-specific logic is routed through a
`PlatformBase` singleton obtained via `get_platform()`.

## Quick Start

```python
from verl.plugin.platform import get_platform

platform = get_platform()            # auto-detected singleton
platform.manual_seed(42)
with platform.nvtx_range("train"):
    ...
```

The platform is **auto-detected** on first call. Detection order:

1. `VERL_PLATFORM` environment variable (explicit override)
2. Probe all registered platforms via `is_available(use_smi_check=True)`
3. Fall back to `cuda`

```bash
VERL_PLATFORM=npu python train.py      # force NPU
VERL_PLATFORM=metax python train.py    # force MetaX
```

## Package Structure

```
verl/plugin/platform/
├── __init__.py            # Public API: get_platform, set_platform, PlatformRegistry, PlatformBase
├── platform_base.py       # ABC – all methods a backend must implement
├── platform_cuda.py       # NVIDIA CUDA implementation (built-in)
├── platform_rocm.py       # AMD ROCm/HIP implementation (built-in, subclasses PlatformCUDA)
├── platform_npu.py        # Huawei Ascend NPU implementation (built-in)
├── platform_manager.py    # PlatformRegistry + singleton manager with auto-detection
├── p2p/                   # Hardware-neutral one-sided RDMA P2P capability
│   ├── __init__.py        # Public API: P2PEngine, MemHandle, RemoteRegion, P2PBackendRegistry
│   ├── base.py            # P2PEngine intersection contract and P2PBackendRegistry
│   ├── utils.py           # Container-safe RoCE/IB NIC filtering and per-rank UCX binding
│   └── backends/          # Built-in P2PEngine implementations (lazily imported by registry)
│       ├── __init__.py
│       ├── nixl.py        # NIXL backend (CUDA / ROCm default)
│       ├── hixl.py        # Ascend CANN HIXL backend (NPU default)
│       └── loopback.py    # TCP loopback backend for CPU CI and fallback testing
└── README.md              # This file
```

## Design Principles

### Registration uses platform name only (no vendor)

Each platform is registered with a unique **platform name** (e.g. `cuda`, `npu`,
`metax`, `xpu`, `mlu`). The platform name itself is already vendor-distinguishing,
so the registry does not require a separate vendor parameter:

```python
@PlatformRegistry.register(platform="metax")    # platform name is the key
class PlatformMetaX(PlatformBase):
    ...
```

### Platform instances carry vendor info

While registration/lookup only uses the platform name, each platform instance
exposes a `vendor_name` property for informational and display purposes:

```python
platform = get_platform()
print(platform.vendor_name)   # "nvidia", "metax", "huawei", "intel", "cambricon", ...
```

### Model patches are platform-dispatched

Platforms can override `apply_model_patches(model_type)` to apply device-specific
monkey patches (e.g. replacing RMSNorm/RoPE with NPU-optimized ops). The engine
calls this hook during initialization, before model construction.

## Adding a New Chip / Accelerator

New hardware backends are added via **`@PlatformRegistry.register()`** — no changes to
the verl source tree are required.

### Step 1 — Create a platform class in your plugin package

```python
# my_plugin/platform_xpu.py

from contextlib import contextmanager
from types import ModuleType
from typing import Any, Optional

import torch

from verl.plugin.platform import PlatformBase, PlatformRegistry


@PlatformRegistry.register(platform="xpu")
class PlatformXPU(PlatformBase):
    """Platform backend for Intel XPU."""

    @property
    def device_name(self) -> str:
        return "xpu"

    @property
    def vendor_name(self) -> str:
        return "intel"

    @property
    def device_module(self) -> ModuleType:
        return torch.xpu

    def is_available(self, use_smi_check=False) -> bool:
        return torch.xpu.is_available()

    def current_device(self) -> int:
        return torch.xpu.current_device()

    def device_count(self) -> int:
        return torch.xpu.device_count()

    def set_device(self, device_index: int) -> None:
        torch.xpu.set_device(device_index)

    def synchronize(self, device_index: Optional[int] = None) -> None:
        torch.xpu.synchronize(device_index)

    def manual_seed(self, seed: int) -> None:
        torch.xpu.manual_seed(seed)

    def manual_seed_all(self, seed: int) -> None:
        torch.xpu.manual_seed_all(seed)

    def set_allocator_settings(self, settings: str) -> None:
        pass

    def empty_cache(self) -> None:
        torch.xpu.empty_cache()

    def get_device_capability(self, device_index: int = 0) -> tuple[Optional[int], Optional[int]]:
        return (None, None)

    def communication_backend_name(self) -> str:
        return "xccl"

    def visible_devices_envvar(self) -> str:
        return "ZE_AFFINITY_MASK"

    def ray_resource_name(self) -> str:
        return "GPU"

    def ray_noset_envvars(self) -> list[str]:
        return ["RAY_EXPERIMENTAL_NOSET_ZE_AFFINITY_MASK"]

    def is_ipc_supported(self) -> bool:
        return False

    @contextmanager
    def nvtx_range(self, msg: str):
        yield

    def profiler_start(self) -> None:
        pass

    def profiler_stop(self) -> None:
        pass

    def cudart(self) -> Any:
        return None
```

### Step 2 — Load via `VERL_USE_EXTERNAL_MODULES` or entry_points

**Option A: Environment variable (explicit control)**

```bash
export VERL_USE_EXTERNAL_MODULES=my_plugin.platform_xpu
python train.py
```

**Option B: setuptools entry_points (auto-discovery)**

In your plugin's `pyproject.toml`:

```toml
[project.entry-points."verl.plugins"]
my_hardware = "my_plugin.platform_xpu"
```

When `import verl` runs, it auto-discovers all packages registered under the
`verl.plugins` entry_points group and loads them. The `@PlatformRegistry.register()`
decorator fires at import time, making the platform available for auto-detection.

Control plugin loading via `VERL_USE_EXTERNAL_PLUGINS`:

```bash
VERL_USE_EXTERNAL_PLUGINS=auto       # load all (default)
VERL_USE_EXTERNAL_PLUGINS=none       # disable discovery
VERL_USE_EXTERNAL_PLUGINS=pkg1,pkg2  # only load named entry_points
```

## PlatformRegistry API

| Method | Description |
|---|---|
| `PlatformRegistry.register(platform="name")` | Class decorator to register a platform |
| `PlatformRegistry.get("name")` | Look up a platform class by name |
| `PlatformRegistry.registered_names()` | Tuple of all registered platform names |

## PlatformBase Interface Summary

| Category | Method / Property | Description |
|---|---|---|
| **Identity** | `device_name` | Device type string (`'cuda'`, `'npu'`, `'xpu'`, …) |
| | `vendor_name` | Hardware vendor (`'nvidia'`, `'huawei'`, `'intel'`, …) |
| **Device** | `device_module` | `torch.<device>` namespace module |
| | `is_available(use_smi_check)` | Whether the backend is available |
| | `current_device()` | Current device index |
| | `device_count()` | Number of available devices |
| | `set_device(idx)` | Select a device |
| | `synchronize()` | Wait for pending work to complete |
| **RNG** | `manual_seed(seed)` | Seed current device |
| | `manual_seed_all(seed)` | Seed all devices |
| **Memory** | `set_allocator_settings(s)` | Configure memory allocator |
| | `empty_cache()` | Release cached memory |
| **Properties** | `get_device_capability(idx)` | `(major, minor)` or `(None, None)` |
| **Communication** | `communication_backend_name()` | `'nccl'`, `'hccl'`, `'xccl'`, … |
| | `visible_devices_envvar()` | Env var controlling device visibility |
| | `get_collective_module()` | Collective comm module (e.g. `cupy.cuda.nccl`) |
| **Point-to-point RDMA** | `new_p2p_engine(role, backend, **options)` | Create a one-sided RDMA `P2PEngine` (`'target'` or `'initiator'`), or `None` |
| | `default_p2p_backend()` | Platform's default P2P backend name (`'nixl'`, `'hixl'`, or `None`) |
| | `alloc_p2p_device(nbytes)` | Allocate a registerable device buffer as a flat `uint8` tensor |
| | `alloc_pinned_host(nbytes)` | Allocate RDMA-registrable host buffer as a flat `uint8` tensor |
| **Ray** | `ray_resource_name()` | Ray resource name (`'GPU'`, `'NPU'`, …) |
| | `ray_noset_envvars()` | `RAY_EXPERIMENTAL_NOSET_*` env var names |
| | `ray_resource_options(num_gpus)` | Ray actor resource dict |
| **IPC** | `is_ipc_supported()` | Whether IPC tensor sharing is supported |
| **Rollout** | `rollout_env_vars()` | Env vars for rollout engine launch |
| **Model Patches** | `apply_model_patches(model_type)` | Apply platform-specific model monkey patches |
| **Profiling** | `nvtx_range(msg)` | Context manager for profiler ranges |
| | `profiler_start()` | Start device profiler |
| | `profiler_stop()` | Stop device profiler |
| **Low-level** | `cudart()` | CUDA runtime API object or `None` |
| | `check_smi_command(cmd)` | Run SMI command and check exit code |

## Point-to-Point RDMA Capability (`verl.plugin.platform.p2p`)

Alongside collective communication (`nccl`, `hccl`, …), `verl/plugin/platform/p2p`
provides a hardware-neutral one-sided RDMA READ / WRITE abstraction (`P2PEngine`)
designed as the **intersection contract** of symmetric fabrics (NIXL) and
asymmetric client/server fabrics (Ascend CANN HIXL):

```
init -> register local buffers -> connect_info / add_peer -> read_ranges / write_ranges -> quiesce -> close
```

### Usage

```python
from verl.plugin.platform import get_platform

platform = get_platform()

# Target side: binds a reachable endpoint (required on asymmetric fabrics like HIXL)
target = platform.new_p2p_engine(role="target")
slab = platform.alloc_pinned_host(nbytes)
mem = target.register(slab)
region = mem.remote_region          # pickle-safe metadata sent over ZMQ / Ray
info = target.connect_info()

# Initiator side: registers local buffers before first transfer, then reads/writes by byte offset
initiator = platform.new_p2p_engine(role="initiator")
dst_mem = initiator.register(dst_tensor)
initiator.add_peer(info)
await initiator.read_ranges(dst_mem, region, [(local_off, remote_off, size)])
await initiator.write_ranges(dst_mem, region, [(local_off, remote_off, size)])
initiator.quiesce()                 # wait for cancelled/abandoned DMA before reusing buffers
initiator.close()
```

### Built-in Backends

| Backend | Platform Default | Notes |
|---|---|---|
| `nixl` | CUDA, ROCm | Uses NIXL (UCX by default); filters unusable RoCE VFs and binds one NIC per local rank unless `UCX_NET_DEVICES` or `UCX_TLS` is set |
| `hixl` | Ascend NPU | Uses [`cann/hixl`](https://gitcode.com/cann/hixl) Python bindings; see [Ascend HIXL P2P](#ascend-hixl-p2p) below |
| `loopback` | *(explicit only)* | TCP socket implementation of the same target/initiator contract for CPU CI |

### Registering a Custom / Vendor P2P Backend (`P2PBackendRegistry`)

External plugins can register a new backend or override an existing platform's
default by vendor without modifying verl core (for example, overriding ROCm's
inherited CUDA default `nixl` with AMD MoRI-IO):

```python
from verl.plugin.platform.p2p import P2PBackendRegistry, P2PEngine


@P2PBackendRegistry.register("mori", vendor="amd")
class MoriEngine(P2PEngine):
    ...
```

Backend resolution order in `P2PBackendRegistry.resolve(backend, vendor, default)`:

1. Explicit `backend` name (when not `"auto"` — raises `ValueError` if unavailable)
2. Backend registered for `platform.vendor_name`
3. `platform.default_p2p_backend()` (returns `None` if the platform has no backend)

### Ascend HIXL P2P

- **CANN versions** ([`cann/hixl`](https://gitcode.com/cann/hixl)): requires CANN >= 8.5.0 runtime. The `hixl` Python package (`import hixl`) is bundled in CANN >= 9.2.0 and must be installed separately from `cann/hixl` on CANN 8.5–9.1. Optional capabilities: FabricMem requires CANN >= 9.0 and HDK >= 25.5; HixlCS (`version: "1.3"`) requires CANN >= 9.1.0 and HDK >= 25.5.0.
- **Device buffers**: allocate via `platform.alloc_p2p_device(nbytes)` and keep the returned tensor alive so it retains ownership of its dedicated NPU memory pool (needed for HCCS IPC registration).
- **Host buffers**: allocate via `platform.alloc_pinned_host(nbytes)`, which defaults to pinned memory (`aclrtMallocHost`) on Atlas A2/A3 and plain `malloc` on Ascend 950. Override with `VERL_P2P_HOST_ALLOC=pinned|malloc`.
- **Transport options**: default HCCS supports remote device buffers (and local Host to remote device on A3). On Atlas A2/A3, same-server remote Host transfers over RoCE require `HCCL_INTRA_ROCE_ENABLE=1` (and `HCCL_INTRA_PCIE_ENABLE=0` where required by HCCL) on both endpoints with reachable device RoCE links. On Atlas A3 supernodes, FabricMem can be enabled via `hixl_options={"EnableUseFabricMem": "1"}`.
- **Ascend 950 Host RoCE**: on non-SuperPod Ascend 950 servers without UB topology files (e.g. Atlas 350 4P), when default `{"version":"1.3"}` initialization returns `PARAM_INVALID` (`103900`), `HixlEngine` automatically falls back to Host RoCE by selecting the affine RDMA NIC IP (IPv4 or global/ULA IPv6, preferring `npu-smi info -t topo` affinity then highest-rate PCIe/NUMA-nearest ports) and constructing `LocalCommRes` with `placement="host"`. On multi-rack / cross-SuperPod Ascend 950 clusters where local UB init succeeds but cross-rack UB links are unreachable, set `VERL_P2P_HIXL_ROCE_IP=auto` to bind each rank's affine Host RoCE NIC upfront (same-NPU and shared-NIC UB-connected pairs automatically use `torch_npu` IPC to avoid RoCE loopback). Explicit configuration can also be supplied via `VERL_P2P_HIXL_OPTIONS`, `ASCEND_LOCAL_COMM_RES`, `ASCEND_GLOBAL_RESOURCE_CONFIG`, `VERL_P2P_HIXL_ROCE_IP`, or `VERL_P2P_HIXL_NIC_TOPO_PATH`.

## Environment Variables

### Platform & Plugin Discovery

| Variable | Description |
|---|---|
| `VERL_PLATFORM` | Override auto-detection (e.g. `cuda`, `npu`, `metax`, `xpu`, `mlu`) |
| `VERL_USE_EXTERNAL_MODULES` | Comma-separated Python modules imported at startup for plugin registration |
| `VERL_USE_EXTERNAL_PLUGINS` | Control `entry_points` discovery: `auto` (default), `none`, or comma-separated names |

### P2P — General (Shared Across Backends)

| Variable | Applies To | Description |
|---|---|---|
| `VERL_P2P_MAX_READ_BYTES` | All backends | Maximum bytes per RDMA descriptor before splitting (default: `536870912` / 512 MiB) |
| `VERL_P2P_XFER_TIMEOUT` | `nixl`, `hixl` | Per-transfer timeout in seconds (default: `300`) |
| `VERL_P2P_HOST` | `hixl`, `loopback` | Host IP advertised/bound by the engine (auto-detected for `hixl`; `127.0.0.1` for `loopback`) |

### P2P — NIXL / UCX (CUDA & ROCm)

| Variable | Description |
|---|---|
| `UCX_NET_DEVICES` | Explicit RDMA NIC(s) for UCX; when unset (along with `UCX_TLS`), `configure_ucx()` automatically binds the nearest usable PCIe/NUMA NIC per rank |
| `UCX_TLS` | Explicit UCX transports; when unset and no usable mapped RDMA NIC is found, `configure_ucx()` falls back to `cuda_copy,cuda_ipc,sm,tcp` |

### P2P — HIXL (Ascend NPU)

| Variable | Category | Description |
|---|---|---|
| `VERL_P2P_CONNECT_TIMEOUT` | Lifecycle | Link connect/disconnect timeout in seconds (default: `60`) |
| `VERL_P2P_HIXL_ORPHAN_DRAIN` | Lifecycle | Extra seconds to drain an abandoned request after timeout or cancellation (default: `5`) |
| `VERL_P2P_HIXL_CONNECT_WORKERS` | Lifecycle | Worker thread count for concurrent `connect()` / IPC handshake calls (default: `16`) |
| `VERL_P2P_HOST_ALLOC` | Memory | Override `PlatformNPU.alloc_pinned_host()` mode: `pinned` (`aclrtMallocHost`) or `malloc` (default: `pinned` on A2/A3, `malloc` on Ascend 950) |
| `VERL_P2P_HIXL_OPTIONS` | Transport | JSON object of default options forwarded to `Hixl.initialize()` (overridden by explicit `hixl_options`) |
| `ASCEND_LOCAL_COMM_RES` | Transport | Standard Ascend `LocalCommRes` JSON override (compatible with Mooncake and vLLM-Ascend) |
| `ASCEND_GLOBAL_RESOURCE_CONFIG` | Transport | Standard Ascend `GlobalResourceConfig` JSON override (compatible with Mooncake and vLLM-Ascend) |
| `VERL_P2P_HIXL_SAME_NPU_IPC` | Transport | Route same-physical-NPU cross-process device transfers (and Host-RoCE shared-NIC UB-connected pairs) over `torch_npu` IPC (default: `1`) |
| `VERL_P2P_HIXL_ROCE_IP` | Host RoCE | Explicit Host RoCE IP (IPv4 or IPv6) used as `comm_id` in `LocalCommRes`, or `auto` to select each rank's affine RoCE NIC automatically |
| `VERL_P2P_HIXL_NIC_TOPO_PATH` | Host RoCE | Path to a HIXL/Mooncake NIC topology JSON (`{"npu:<id>": [["<nic>"], []]}`) for Host RoCE NIC binding |
| `VERL_P2P_HIXL_NET_INSTANCE_ID` | Host RoCE | `net_instance_id` used for auto-generated Host RoCE `LocalCommRes` (default: `cluster_0`) |
| `HCCL_INTRA_ROCE_ENABLE` | Legacy RoCE | Set to `1` to enable intra-node RoCE on Atlas A2/A3 for Host memory transfers (CANN < 9.2 / non-`hixl_cs`) |
| `VERL_P2P_HIXL_HOST_ONLY` | Testing | Set to `1` to force Host-RoCE-only mode in `test_p2p_contract_on_gpu.py` (skipping Device HBM cases; auto-probed on Ascend 950 by default) |

## Backward Compatibility

`verl/utils/distributed/device.py` is preserved as a thin wrapper. All existing imports
like `from verl.utils.distributed.device import get_device_name` continue to work — they
now delegate to `get_platform()` internally.

Key utility functions in `verl/utils/distributed/device.py`:

- `get_device_name()` → `get_platform().device_name`
- `get_vendor()` → `get_platform().vendor_name`
- `get_visible_devices_keyword()` → `get_platform().visible_devices_envvar()`
- `get_resource_name()` → `get_platform().ray_resource_name()`
