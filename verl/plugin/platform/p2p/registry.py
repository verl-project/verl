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
"""Which :class:`~verl.plugin.platform.p2p.base.P2PEngine` a platform gets.

A platform method alone would not be enough. ROCm's platform class lives in verl core
(``platform_rocm.py``, a ``PlatformCUDA`` subclass) while AMD's own one-sided library (MoRI-IO)
lives in `verl-hardware-plugin <https://github.com/verl-project/verl-hardware-plugin>`_, which
does not own that class. So backends register by name and, optionally, by vendor -- the way the
plugin already registers training engines under a ``(device, vendor)`` key::

    @P2PBackendRegistry.register("mori", vendor="amd")
    class MoriEngine(P2PEngine): ...

Core carries only the contract, this registry, NIXL, HIXL and the loopback backend. Everything
else plugs in from the plugin repository.
"""

from __future__ import annotations

import importlib
import logging
from typing import Optional

from .base import P2PEngine

logger = logging.getLogger(__name__)

__all__ = ["P2PBackendRegistry"]

_CORE_BACKENDS = {
    # name -> (module, class). Imported on resolve, never at import time: NIXL and HIXL are
    # optional dependencies and the platform package is imported by everything.
    "nixl": (".nixl_backend", "NixlEngine"),
    "hixl": (".hixl_backend", "HixlEngine"),
    "loopback": (".loopback", "LoopbackEngine"),
}


class P2PBackendRegistry:
    """Name (and vendor) to :class:`P2PEngine` class."""

    _by_name: dict[str, type[P2PEngine]] = {}
    _by_vendor: dict[str, str] = {}
    _import_errors: dict[str, ImportError] = {}

    @classmethod
    def register(cls, backend: str, vendor: Optional[str] = None):
        """Register a backend class under `backend`, and as `vendor`'s default if given."""

        def wrapper(engine_cls: type[P2PEngine]) -> type[P2PEngine]:
            cls._by_name[backend] = engine_cls
            if vendor is not None:
                cls._by_vendor[vendor] = backend
            return engine_cls

        return wrapper

    @classmethod
    def get(cls, backend: str) -> Optional[type[P2PEngine]]:
        """The class registered under `backend`, importing a core backend on first use."""
        if backend not in cls._by_name and backend in _CORE_BACKENDS:
            module, name = _CORE_BACKENDS[backend]
            try:
                importlib.import_module(module, __package__)
            except ImportError as e:
                cls._import_errors[backend] = e
                logger.debug("P2P backend %s is unavailable: %s", backend, e)
                return None
        return cls._by_name.get(backend)

    @classmethod
    def resolve(
        cls,
        backend: str = "auto",
        vendor: Optional[str] = None,
        default: Optional[str] = None,
    ) -> Optional[type[P2PEngine]]:
        """The backend class for this platform, or None if it has no one-sided library.

        In order: an explicit `backend`, the one registered for `vendor`, the platform `default`.
        An explicit name that is registered but fails to import raises, because silently falling
        back to another fabric is never what the user asked for.
        """
        if backend and backend != "auto":
            engine_cls = cls.get(backend)
            if engine_cls is None:
                error = cls._import_errors.get(backend)
                raise ValueError(
                    f"P2P backend {backend!r} is not available"
                    + (f": {error}" if error else f", registered backends: {sorted(cls.names())}")
                )
            return engine_cls
        for candidate in (cls._by_vendor.get(vendor or ""), default):
            if candidate:
                engine_cls = cls.get(candidate)
                if engine_cls is not None:
                    return engine_cls
        return None

    @classmethod
    def names(cls) -> set[str]:
        """Every backend name that could be resolved, whether or not it has been imported."""
        return set(cls._by_name) | set(_CORE_BACKENDS)
