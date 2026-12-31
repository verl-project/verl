# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Platform-agnostic upstream vLLM runtime and engine patches."""

import inspect
import logging
import sys
from contextlib import contextmanager
from functools import wraps
from types import SimpleNamespace
from typing import Any

from verl.utils.distributed.net_utils import is_valid_ipv6_address

logger = logging.getLogger(__name__)

_IPV6_COORD_STORE_PATCH_MARKER = "_verl_vllm_ipv6_coord_store_patched"
_LAUNCH_CORE_ENGINES_REEXPORT_MODULES = (
    "vllm.v1.engine.core_client",
    "vllm.entrypoints.cli.serve",
)


@contextmanager
def disable_vllm_ipv6_coord_store(vllm_config: Any):
    """Bypass vLLM's DP coordination TCPStore on IPv6 multi-DP replicas.

    Upstream vLLM's ``ParallelConfig._pick_stateless_dp_port()`` (``vllm/config/parallel.py``)
    hardcodes ``socket.AF_INET`` when ``_coord_store_port`` is non-zero, failing with
    ``socket.gaierror`` on IPv6 addresses inside spawned ``EngineCore`` processes. Keeping
    ``_coord_store_port == 0`` falls back to ``data_parallel_master_port`` directly through
    PyTorch's IPv6-capable ``TCPStore``.
    """
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if (
        parallel_config is None
        or getattr(parallel_config, "data_parallel_size", 1) <= 1
        or getattr(parallel_config, "enable_elastic_ep", False)
        or not is_valid_ipv6_address(getattr(parallel_config, "data_parallel_master_ip", ""))
    ):
        yield
        return

    try:
        import vllm.distributed.utils as vllm_dist_utils
    except ImportError:
        yield
        return

    orig_create_tcp_store = getattr(vllm_dist_utils, "create_tcp_store", None)
    if orig_create_tcp_store is None:
        yield
        return

    def _noop_ipv6_coord_store(host: str, port: int, *args, **kwargs):
        if port == 0 and kwargs.get("world_size") == -1 and is_valid_ipv6_address(host):
            return SimpleNamespace(port=0)
        return orig_create_tcp_store(host, port, *args, **kwargs)

    vllm_dist_utils.create_tcp_store = _noop_ipv6_coord_store
    try:
        yield
    finally:
        vllm_dist_utils.create_tcp_store = orig_create_tcp_store


def _needs_ipv6_dp_coord_store_patch() -> bool:
    """Return True if installed vLLM has the AF_INET-hardcoded ``_pick_stateless_dp_port``."""
    try:
        from vllm.config.parallel import ParallelConfig
    except ImportError:
        return False

    pick_fn = getattr(ParallelConfig, "_pick_stateless_dp_port", None)
    if pick_fn is None:
        return False

    try:
        source = inspect.getsource(pick_fn)
    except (OSError, TypeError):
        return True

    return "AF_INET" in source and "AF_INET6" not in source


def patch_vllm_ipv6_dp_coord_store() -> bool:
    """Wrap ``vllm.v1.engine.utils.launch_core_engines`` to bypass the IPv6 coord store bug.

    Patching in the parent process before ``EngineCore`` workers are spawned ensures
    ``parallel_config._coord_store_port`` stays ``0`` across ``multiprocessing`` spawn
    boundaries (where parent-side monkey-patches on ``ParallelConfig`` are not inherited).
    """
    if not _needs_ipv6_dp_coord_store_patch():
        return False

    try:
        from vllm.v1.engine import utils as engine_utils
    except ImportError:
        return False

    orig_launch_core_engines = getattr(engine_utils, "launch_core_engines", None)
    if orig_launch_core_engines is None:
        return False

    if getattr(orig_launch_core_engines, _IPV6_COORD_STORE_PATCH_MARKER, False):
        # Ensure any by-value imports that happened before patching also point to the wrapper.
        for mod_name in _LAUNCH_CORE_ENGINES_REEXPORT_MODULES:
            mod = sys.modules.get(mod_name)
            existing = getattr(mod, "launch_core_engines", None) if mod is not None else None
            if existing is not None and not getattr(existing, _IPV6_COORD_STORE_PATCH_MARKER, False):
                mod.launch_core_engines = orig_launch_core_engines
        return False

    @contextmanager
    @wraps(orig_launch_core_engines)
    def _patched_launch_core_engines(*args, **kwargs):
        vllm_config = args[0] if args else kwargs.get("vllm_config")
        with disable_vllm_ipv6_coord_store(vllm_config):
            with orig_launch_core_engines(*args, **kwargs) as launch:
                yield launch

    setattr(_patched_launch_core_engines, _IPV6_COORD_STORE_PATCH_MARKER, True)
    engine_utils.launch_core_engines = _patched_launch_core_engines

    for mod_name in _LAUNCH_CORE_ENGINES_REEXPORT_MODULES:
        mod = sys.modules.get(mod_name)
        if mod is not None and getattr(mod, "launch_core_engines", None) is orig_launch_core_engines:
            mod.launch_core_engines = _patched_launch_core_engines

    logger.debug("Applied common vLLM IPv6 DP coord-store patch to launch_core_engines")
    return True


def apply_common_vllm_patches() -> None:
    """Apply platform-agnostic upstream vLLM patches before engine creation."""
    try:
        import vllm  # noqa: F401
    except ImportError:
        return

    patch_vllm_ipv6_dp_coord_store()
