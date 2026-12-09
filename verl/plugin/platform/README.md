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
| `nixl` | CUDA, ROCm | Uses NIXL (UCX by default); `utils.py` filters unmapped / zero-GID RoCE VFs and binds one NIC per local rank unless `UCX_NET_DEVICES` or `UCX_TLS` is already set |
| `hixl` | Ascend NPU | Uses [`cann/hixl`](https://gitcode.com/cann/hixl) Python bindings (CANN >= 9.2.0 bundled, or installed separately on CANN >= 8.5 runtime); defers `connect()` until first transfer (offloaded off the asyncio event loop) and auto-enables HixlCS (`version 1.3`) when supported |
| `loopback` | *(explicit only)* | TCP socket implementation of the same strict target/initiator contract for CPU CI |

> **Host buffer allocation (`alloc_pinned_host`)**: Always allocate host slabs via
> `platform.alloc_pinned_host(nbytes)`. Ascend A2/A3 require `aclrtMallocHost`
> (`pin_memory=True`), whereas Ascend 950 over host RoCE requires plain `malloc`
> (`pin_memory=False`). Set `VERL_P2P_HOST_ALLOC=pinned|malloc` to override.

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

**CANN version requirements** (per [`cann/hixl`](https://gitcode.com/cann/hixl)):

- **Runtime baseline**: CANN >= 8.5.0 ([`version.cmake`](https://gitcode.com/cann/hixl/blob/master/version.cmake), [build guide](https://gitcode.com/cann/hixl/blob/master/docs/en/build.md)).
- **`hixl` Python API (`import hixl`)**: bundled in official CANN >= 9.2.0 packages ([Issue #461](https://gitcode.com/cann/hixl/issues/461)); on CANN 8.5–9.1, install the `hixl` package separately from `cann/hixl`.
- **Optional capabilities**: FabricMem requires CANN >= 9.0 and HDK >= 25.5 ([FabricMem guide](https://gitcode.com/cann/hixl/blob/master/docs/en/FabricMem.md)); HixlCS (`local_comm_res` `version: "1.3"`) requires CANN toolkit/hcomm >= 9.1.0 and HDK >= 25.5.0 ([Python API docs](https://gitcode.com/cann/hixl/blob/master/docs/en/api/python/HIXL-interface.md)).

Use `platform.alloc_p2p_device(nbytes)` for a registered device buffer. Keep
the returned tensor alive and register it directly so it retains ownership
of its NPU memory pool. The default allocator fallback on older
`torch_npu` versions may fail HCCS IPC registration.

Atlas A2/A3 deployments that expose remote Host buffers over same-server
RoCE must configure `HCCL_INTRA_ROCE_ENABLE=1` (and `HCCL_INTRA_PCIE_ENABLE=0`
where required by HCCL) before starting both endpoints and verify device RoCE
reachability. On Atlas A3 supernodes, FabricMem can be enabled via
`hixl_options={"EnableUseFabricMem": "1"}` for high-bandwidth HCCS-plane Host
and Device transfers. Depending on the CANN initialization mode, configure
additional native transport options through `hixl_options` as documented by
the SDK. Default HCCS supports remote device buffers. A3 HCCS also supports
transfers between a local Host buffer and a remote device buffer.

`platform.alloc_pinned_host(nbytes)` normally allocates pinned Host memory on
A2/A3 and ordinary Host memory on Ascend 950. Use `VERL_P2P_HOST_ALLOC=pinned`
or `VERL_P2P_HOST_ALLOC=malloc` to match deployments with different
registration requirements.

## Environment Variables

| Variable | Description |
|---|---|
| `VERL_PLATFORM` | Override auto-detection (e.g. `cuda`, `npu`, `metax`, `xpu`, `mlu`) |
| `VERL_USE_EXTERNAL_PLUGINS` | Control entry_points discovery: `auto` (default), `none`, or comma-separated names |
| `VERL_P2P_MAX_READ_BYTES` | Maximum bytes per RDMA descriptor before splitting (default: `536870912` / 512 MiB) |
| `VERL_P2P_HOST` | Host IP advertised/bound by `hixl` and `loopback` engines (auto-detected by default) |
| `VERL_P2P_CONNECT_TIMEOUT` | Link connect/disconnect timeout in seconds for `hixl` (default: `60`) |
| `VERL_P2P_XFER_TIMEOUT` | Per-transfer timeout in seconds for `nixl` and `hixl` (default: `300`) |
| `VERL_P2P_HIXL_ORPHAN_DRAIN` | Extra seconds for `hixl` to drain an abandoned request after timeout (default: `5`) |
| `VERL_P2P_HOST_ALLOC` | Override Ascend `alloc_pinned_host()` mode: `pinned` or `malloc` (auto-detected by NPU generation) |

## Backward Compatibility

`verl/utils/distributed/device.py` is preserved as a thin wrapper. All existing imports
like `from verl.utils.distributed.device import get_device_name` continue to work — they
now delegate to `get_platform()` internally.

Key utility functions in `verl/utils/distributed/device.py`:

- `get_device_name()` → `get_platform().device_name`
- `get_vendor()` → `get_platform().vendor_name`
- `get_visible_devices_keyword()` → `get_platform().visible_devices_envvar()`
- `get_resource_name()` → `get_platform().ray_resource_name()`
