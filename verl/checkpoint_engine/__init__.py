# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

from verl.utils.distributed.device import is_torch_npu_available

from .base import (
    CheckpointEngine,
    CheckpointEngineManager,
    CheckpointEngineRegistry,
    CheckpointEngineWorker,
    ColocatedCheckpointEngine,
    RolloutPoolHandle,
    TensorMeta,
)

__all__ = [
    "CheckpointEngine",
    "CheckpointEngineRegistry",
    "TensorMeta",
    "ColocatedCheckpointEngine",
    "CheckpointEngineManager",
    "CheckpointEngineWorker",
    "RolloutPoolHandle",
]

# Every engine below is optional: it carries its own transport dependency, and
# the CUDA / NPU engines are mutually exclusive by construction (hccl registers
# the "nccl" backend name on Ascend). Failures are recorded so that asking for a
# backend whose module did not import reports the missing dependency instead of
# just "not registered".
try:
    from .nccl_checkpoint_engine import NCCLCheckpointEngine

    __all__ += ["NCCLCheckpointEngine"]
except ImportError as e:
    CheckpointEngineRegistry.record_import_error("nccl_checkpoint_engine", e)
    NCCLCheckpointEngine = None

try:
    if is_torch_npu_available(check_device=False):
        from .hccl_checkpoint_engine import HCCLCheckpointEngine

        __all__ += ["HCCLCheckpointEngine"]
except ImportError as e:
    CheckpointEngineRegistry.record_import_error("hccl_checkpoint_engine", e)
    HCCLCheckpointEngine = None

try:
    from .nixl_checkpoint_engine import NIXLCheckpointEngine

    __all__ += ["NIXLCheckpointEngine"]
except ImportError as e:
    CheckpointEngineRegistry.record_import_error("nixl_checkpoint_engine", e)
    NIXLCheckpointEngine = None

try:
    from .kimi_checkpoint_engine import KIMICheckpointEngine

    __all__ += ["KIMICheckpointEngine"]
except ImportError as e:
    CheckpointEngineRegistry.record_import_error("kimi_checkpoint_engine", e)
    KIMICheckpointEngine = None

try:
    from .mooncake_checkpoint_engine import MooncakeCheckpointEngine

    __all__ += ["MooncakeCheckpointEngine"]
except ImportError as e:
    CheckpointEngineRegistry.record_import_error("mooncake_checkpoint_engine", e)
    MooncakeCheckpointEngine = None

try:
    from .delta_checkpoint_engine import DeltaShardedCheckpointEngine

    __all__ += ["DeltaShardedCheckpointEngine"]
except ImportError as e:
    CheckpointEngineRegistry.record_import_error("delta_checkpoint_engine", e)
    DeltaShardedCheckpointEngine = None

# Ascend-only HCCL transport subclass; registers the same "delta_sharded" backend
# name on NPU, where the CUDA engine above skips its own registration.
try:
    if is_torch_npu_available(check_device=False):
        from .delta_checkpoint_engine import HCCLDeltaShardedCheckpointEngine

        __all__ += ["HCCLDeltaShardedCheckpointEngine"]
except ImportError as e:
    CheckpointEngineRegistry.record_import_error("delta_checkpoint_engine_npu", e)
    HCCLDeltaShardedCheckpointEngine = None

try:
    from .vllm_weight_transfer import VLLMWeightTransferCheckpointEngine

    __all__ += ["VLLMWeightTransferCheckpointEngine"]
except ImportError as e:
    CheckpointEngineRegistry.record_import_error("vllm_weight_transfer", e)
    VLLMWeightTransferCheckpointEngine = None

try:
    from .sharded_p2p_checkpoint_engine import ShardedP2PCheckpointEngine

    __all__ += ["ShardedP2PCheckpointEngine"]
except ImportError as e:
    CheckpointEngineRegistry.record_import_error("sharded_p2p_checkpoint_engine", e)
    ShardedP2PCheckpointEngine = None

try:
    from .remote_delta_checkpoint_engine import CrossClusterDeltaCheckpointEngine

    __all__ += ["CrossClusterDeltaCheckpointEngine"]
except ImportError as e:
    CheckpointEngineRegistry.record_import_error("remote_delta_checkpoint_engine", e)
    CrossClusterDeltaCheckpointEngine = None
