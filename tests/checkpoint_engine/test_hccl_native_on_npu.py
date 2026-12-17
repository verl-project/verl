# Copyright 2026 Individual Contributor: ZihaoW123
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
"""Two-NPU checkpoint transfer. Set VERL_ROLLOUT_PYTHON to test a second environment."""

import asyncio
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path


async def _worker(rank: int, rendezvous: str):
    # Neither side may rely on the inference packages, even when installed.
    sys.modules["vllm"] = sys.modules["vllm_ascend"] = None
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    torch.npu.set_device(rank)
    from verl.checkpoint_engine import CheckpointEngineRegistry
    from verl.checkpoint_engine.hccl_checkpoint_engine import HCCLCheckpointEngine, MasterMetadata

    assert CheckpointEngineRegistry.get("nccl") is HCCLCheckpointEngine
    # Each side has a separate default group, just like two independent jobs.
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    store = dist.FileStore(rendezvous, 2)
    print(f"rank={rank} python={sys.executable}", flush=True)
    # Only the trainer sees the override. The receiver must follow the master's metadata.
    runtime = {"py_executable": os.getenv("VERL_ROLLOUT_PYTHON", sys.executable)} if rank == 0 else None
    for rebuild in (False, True):
        engine = CheckpointEngineRegistry.new(
            "nccl", bucket_size=4096, is_master=rank == 0, rebuild_group=rebuild, rollout_runtime=runtime
        )
        for step in range(2):
            metadata = engine.prepare()
            key = f"endpoint-{rebuild}-{step}"
            if rank == 0:
                store.set(key, json.dumps(asdict(metadata)))
            else:
                metadata = MasterMetadata(**json.loads(store.get(key)))
            assert metadata.use_native_hccl
            engine.init_process_group(rank, 2, metadata)
            # Cover packed small tensors and a single tensor spanning eight buckets.
            expected = {
                "bias": torch.arange(32, dtype=torch.float32) + step,
                "ids": torch.arange(16, dtype=torch.int32) + step,
                "weight": (torch.arange(128 * 128).reshape(128, 128) % 127 + step).bfloat16(),
            }
            if rank == 0:
                await engine.send_weights(((k, v.npu()) for k, v in expected.items()), global_steps=step)
            else:
                actual = {k: v.cpu() async for k, v in engine.receive_weights(global_steps=step)}
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                print(f"verified {rebuild=} {step=}", flush=True)
            engine.finalize()
            assert (engine.pyhccl is None) == rebuild
            assert dist.get_world_size() == 1
        if not rebuild:
            engine.pyhccl.close()
    dist.destroy_process_group()


def test_native_hccl(tmp_path):
    import pytest

    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if torch.npu.device_count() < 2:
        pytest.skip("Requires two visible NPUs")

    children = []
    try:
        for rank, python in enumerate((sys.executable, os.getenv("VERL_ROLLOUT_PYTHON", sys.executable))):
            children.append(subprocess.Popen([python, "-u", __file__, str(rank), str(tmp_path / "rendezvous")]))
        deadline = time.monotonic() + 150
        while any(child.poll() is None for child in children):
            assert all(child.poll() in (None, 0) for child in children), "HCCL worker failed"
            assert time.monotonic() < deadline, "HCCL transfer timed out"
            time.sleep(0.1)
        assert all(child.returncode == 0 for child in children)
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()


if __name__ == "__main__":
    # The CI image can have a different verl installed. Test the checkout in both workers.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    os.environ.pop("VERL_USE_EXTERNAL_MODULES", None)
    asyncio.run(_worker(int(sys.argv[1]), sys.argv[2]))
