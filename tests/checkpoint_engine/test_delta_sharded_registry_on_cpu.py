# Copyright 2026 Individual Contributor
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
"""Which engine class the ``delta_sharded`` backend name resolves to.

Both the CUDA engine and its Ascend HCCL subclass live in
``delta_checkpoint_engine.py``; the HCCL subclass must only take over the
backend name on NPU.
"""

import subprocess
import sys

_RESOLVE_BACKEND = """
import verl.utils.distributed.device as device
device.is_torch_npu_available = lambda check_device=True: {npu}
from verl.checkpoint_engine import CheckpointEngineRegistry
print(CheckpointEngineRegistry.get("delta_sharded").__name__)
"""


def _resolve_delta_sharded(npu: bool) -> str:
    # Fresh interpreter: registration happens at import time.
    result = subprocess.run(
        [sys.executable, "-c", _RESOLVE_BACKEND.format(npu=npu)],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip().splitlines()[-1]


def test_delta_sharded_resolves_to_cuda_engine_off_npu():
    assert _resolve_delta_sharded(npu=False) == "DeltaShardedCheckpointEngine"


def test_delta_sharded_resolves_to_hccl_engine_on_npu():
    assert _resolve_delta_sharded(npu=True) == "HCCLDeltaShardedCheckpointEngine"
