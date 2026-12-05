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
"""Hardware-neutral one-sided RDMA, next to the platform's collectives.

``verl/plugin/platform`` already answers "collectives are nccl here and hccl there" and "IPC
works here and not there". This answers "a peer can read or write my memory with these calls",
which weight transfer, KV-cache transfer and checkpointing have each been inventing privately::

    engine = get_platform().new_p2p_engine(role="target")
    slab = get_platform().alloc_pinned_host(nbytes)
    mem = engine.register(slab)
    region = mem.remote_region                  # travels to peers through ZMQ or a Ray actor
    ...
    await initiator.read_ranges(dst, region, [(local_off, remote_off, nbytes), ...])
    await initiator.write_ranges(src, region, [(local_off, remote_off, nbytes), ...])
"""

from .base import MemHandle, P2PEngine, ReadRange, RemoteRegion, Role, WriteRange
from .registry import P2PBackendRegistry

__all__ = ["MemHandle", "P2PBackendRegistry", "P2PEngine", "ReadRange", "RemoteRegion", "Role", "WriteRange"]
