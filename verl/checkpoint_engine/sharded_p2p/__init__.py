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
"""Planning (``layout``) and direct in-worker receiver (``receiver``) modules for ``ShardedP2PCheckpointEngine``."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from verl.checkpoint_engine.sharded_p2p.receiver import ShardedP2PWeightReceiver

__all__ = ["ShardedP2PWeightReceiver"]


def __getattr__(name: str):
    if name == "ShardedP2PWeightReceiver":
        from verl.checkpoint_engine.sharded_p2p.receiver import ShardedP2PWeightReceiver

        return ShardedP2PWeightReceiver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
