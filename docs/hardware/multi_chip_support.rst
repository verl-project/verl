Multi-Chip Support
==================

Last updated: 12/06/2026.

Overview
--------

verl supports RL training across multiple hardware platforms through a unified
plugin system. The architecture consists of two main subsystems:

1. **Platform Plugin System** (``verl.plugin.platform``) — A hardware
   abstraction layer with auto-detection and a unified device API.
2. **Engine Plugin System** (``verl.workers.engine.base``) — Training engine
   extensions that add chip-specific optimizations on top of existing
   FSDP/Megatron engines.

Hardware Support
----------------

**Built-in (verl core):**

- NVIDIA GPU (CUDA)
- Huawei Ascend NPU

**Via verl-hardware-plugin (reference implementations):**

Other hardware platforms are supported through the external
`verl-hardware-plugin <https://github.com/verl-project/verl-hardware-plugin>`_
package, which provides reference implementations for vendors to adapt:

- Intel XPU (Data Center GPU Max / Arc)
- Cambricon MLU (MLU370 / MLU590)
- MetaX (CUDA-compatible)
- Google TPU v6e (TorchTitan training + vLLM rollout; GRPO examples in
  `examples/tpu/grpo <https://github.com/verl-project/verl/tree/main/examples/tpu/grpo>`_)

.. note::

   The implementations in verl-hardware-plugin are **examples only**. Full
   production support requires collaboration with the respective hardware
   vendors. Vendors can use these as templates to build and maintain their own
   plugins.

Ascend HIXL point-to-point transfers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

HIXL registers Host or Device buffers directly (allocate device slabs via
``platform.alloc_p2p_device()`` for HCCS IPC). On Atlas A2/A3, same-server
remote Host transfers over RoCE require ``HCCL_INTRA_ROCE_ENABLE=1`` (with
``HCCL_INTRA_PCIE_ENABLE=0`` where required by HCCL) on both endpoints and
reachable device RoCE links; Atlas A3 supernodes can also enable FabricMem via
``hixl_options={"EnableUseFabricMem": "1"}``. Default HCCS supports remote
device buffers (and local Host buffers on A3). For allocator and transport
options, see the ``Ascend HIXL P2P`` section in
``verl/plugin/platform/README.md``.

Design Principles
-----------------

1. **Plugin Architecture**: Platform backends and engine extensions register
   via decorator-based registries (``PlatformRegistry``, ``EngineRegistry``),
   requiring no modifications to verl core code.

2. **Auto-Detection + Manual Override**: The platform auto-detects hardware
   type by probing ``is_available(use_smi_check=True)`` on each registered
   platform. Can be explicitly overridden via the ``VERL_PLATFORM`` environment
   variable.

3. **Two-Dimensional Engine Lookup**: Engines register with both ``device``
   (torch device type) and ``vendor`` (hardware vendor). Lookup priority:

   - Exact match ``(device, vendor)`` — vendor-specific engine
   - Fallback to device-only key — base engine for that device type
   - For CUDA-compatible devices, fallback to base CUDA engine

4. **Backward Compatibility**: The legacy ``verl.utils.distributed.device`` API is
   preserved as a thin wrapper over the platform plugin system. Existing code
   continues to work without modification.

Architecture Overview
---------------------

::

    +-------------------------------------------------------------------+
    |                  verl Multi-Chip Architecture                      |
    +-------------------------------------------------------------------+
    |                                                                    |
    |  +---------------------------------------------------------+      |
    |  |              Platform Plugin System                      |      |
    |  |            (verl.plugin.platform)                        |      |
    |  |                                                          |      |
    |  |  PlatformRegistry                                        |      |
    |  |    ├─ "nvidia"    → PlatformCUDA      (built-in)         |      |
    |  |    ├─ "huawei"    → PlatformNPU       (built-in)         |      |
    |  |    ├─ "intel"     → PlatformXPU       (plugin)           |      |
    |  |    ├─ "cambricon" → PlatformMLU       (plugin)           |      |
    |  |    ├─ "metax"     → PlatformMetaX     (plugin)           |      |
    |  |    └─ "tpu"       → PlatformTPU       (plugin)           |      |
    |  |                                                          |      |
    |  +---------------------------------------------------------+      |
    |                                                                    |
    |  +---------------------------------------------------------+      |
    |  |              Engine Plugin System                        |      |
    |  |            (verl.workers.engine.base)                    |      |
    |  |                                                          |      |
    |  |  EngineRegistry  (device, vendor) → Engine class         |      |
    |  |       |                                                  |      |
    |  |       +-- ("cuda", None)     → FSDPEngineWithLMHead      |      |
    |  |       +-- ("npu", None)      → FSDPNPUEngineWithLMHead   |      |
    |  |       +-- ("cuda", "metax")  → FSDPMetaXEngineWithLMHead |      |
    |  |       +-- ("xpu", "intel")   → FSDPXPUEngineWithLMHead   |      |
    |  |       +-- ("mlu","cambricon")→ FSDPMLUEngineWithLMHead   |      |
    |  |                                                          |      |
    |  +---------------------------------------------------------+      |
    |                                                                    |
    +-------------------------------------------------------------------+

Plugin Loading
--------------

verl discovers plugins through two mechanisms:

1. **setuptools entry_points** (``verl.plugins`` group) — standard Python
   packaging mechanism. After ``pip install``, the plugin is auto-discovered.

2. **``VERL_USE_EXTERNAL_MODULES``** environment variable — for development
   or non-packaged plugins:

   .. code-block:: bash

      export VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin

Platform Registration
---------------------

Each platform class registers via decorator:

.. code-block:: python

   @PlatformRegistry.register(platform="my_vendor")
   class PlatformMyDevice(PlatformBase):
       @property
       def device_name(self) -> str:
           return "my_device"  # torch device type

       @property
       def vendor_name(self) -> str:
           return "my_vendor"  # used for engine lookup

Platform selection priority:

1. ``VERL_PLATFORM`` environment variable (explicit override)
2. Auto-detection via ``is_available(use_smi_check=True)``
3. Fallback to ``"nvidia"``

Engine Registration
-------------------

Engine classes register with device and vendor:

.. code-block:: python

   @EngineRegistry.register(
       model_type="language_model",
       backend=["fsdp", "fsdp2"],
       device="cuda",           # torch device type
       vendor="my_vendor",      # vendor name
   )
   class FSDPMyVendorEngineWithLMHead(FSDPEngineWithLMHead):
       def initialize(self):
           super().initialize()
           # vendor-specific initialization

Engine lookup calls ``get_device_name()`` and ``get_vendor()`` from the active
platform, then resolves the engine by ``(device_name, vendor_name)`` key.

Environment variable overrides for engine selection:

- ``VERL_ENGINE_DEVICE`` — override detected device name
- ``VERL_ENGINE_VENDOR`` — override detected vendor name

P2P RDMA Backend Registration
-----------------------------

Alongside collective communication (``nccl``, ``hccl``, etc.),
``verl.plugin.platform.p2p`` exposes a hardware-neutral one-sided RDMA
READ/WRITE interface (``P2PEngine``) through ``PlatformBase.new_p2p_engine()``,
``default_p2p_backend()``, ``alloc_p2p_device()``, and ``alloc_pinned_host()``.

Built-in backends:

- ``nixl`` — default for CUDA and ROCm (inherited from ``PlatformCUDA``), with
  container-safe RoCE/IB NIC filtering and one-NIC-per-rank UCX binding
- ``hixl`` — default for Huawei Ascend NPU using
  `cann/hixl <https://gitcode.com/cann/hixl>`_ Python bindings (bundled in
  CANN >= 9.2.0 per `Issue #461 <https://gitcode.com/cann/hixl/issues/461>`_,
  or installed separately on CANN >= 8.5 runtime per
  `version.cmake <https://gitcode.com/cann/hixl/blob/master/version.cmake>`_
  and `build.md <https://gitcode.com/cann/hixl/blob/master/docs/en/build.md>`_),
  with deferred connect-after-register and generation-aware host buffer
  allocation
- ``loopback`` — TCP socket backend enforcing the same target/initiator
  contract for CPU testing

External hardware plugins can register a custom P2P backend or override a
built-in platform's default by vendor via ``P2PBackendRegistry`` without
modifying verl core:

.. code-block:: python

   from verl.plugin.platform.p2p import P2PBackendRegistry, P2PEngine


   @P2PBackendRegistry.register("mori", vendor="amd")
   class MoriEngine(P2PEngine):
       ...

Backend resolution priority:

1. Explicit ``backend`` argument (when not ``"auto"``)
2. Vendor-registered backend matching ``platform.vendor_name``
3. ``platform.default_p2p_backend()`` (returns ``None`` if unsupported)

Implementations follow the common intersection lifecycle
(``init -> register local buffers -> connect_info/add_peer -> read_ranges/write_ranges -> quiesce -> close``),
where ``role="target"`` exposes ``MemHandle.remote_region`` and binds a
listening endpoint on asymmetric fabrics. See
``verl/plugin/platform/README.md`` for the full interface and ``VERL_P2P_*``
environment variable reference.

Adding New Hardware
-------------------

For a step-by-step guide on adding support for a new hardware platform, see
the `verl-hardware-plugin Development Guide <https://github.com/verl-project/verl-hardware-plugin/blob/main/docs/development.md>`_.

The core platform and engine registry mechanism is implemented in
`PR #6086 <https://github.com/verl-project/verl/pull/6086>`_.
