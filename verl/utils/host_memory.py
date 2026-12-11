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

"""Host memory policies applied when a worker process starts."""

from __future__ import annotations

import ctypes
import logging
import os

logger = logging.getLogger(__name__)

# From <linux/prctl.h>: set the calling process's THP policy.
_PR_SET_THP_DISABLE = 41


def disable_transparent_huge_pages() -> bool:
    """Disable transparent huge pages for the current process.

    Returns whether the kernel accepted the request. The call is a no-op on
    platforms without ``prctl``.
    """
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        result = libc.prctl(
            ctypes.c_int(_PR_SET_THP_DISABLE),
            ctypes.c_ulong(1),
            ctypes.c_ulong(0),
            ctypes.c_ulong(0),
            ctypes.c_ulong(0),
        )
    except OSError:
        return False
    if result != 0:
        logger.warning("prctl(PR_SET_THP_DISABLE) failed: errno=%d", ctypes.get_errno())
        return False
    return True


def apply_host_memory_env() -> None:
    """Apply the host-memory policies requested through the environment.

    ``VERL_DISABLE_THP=1`` disables transparent huge pages for this process.
    Host-swapped optimizer moments and multi-GiB activation buffers live in
    large anonymous mappings; with THP enabled the kernel collapses and zeroes
    pages during allocation, which stalls the update phase.
    """
    if os.getenv("VERL_DISABLE_THP", "0") != "1":
        return
    if disable_transparent_huge_pages():
        logger.info("VERL_DISABLE_THP=1: transparent huge pages disabled for pid %d", os.getpid())
