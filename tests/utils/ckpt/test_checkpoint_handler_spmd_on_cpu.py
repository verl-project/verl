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

import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from verl.trainer.utils.checkpoint_handler import CheckpointHandler, OrchestrationMode
from verl.utils.misc.fs import get_checkpoint_tracker_filename


class _DummyEngine:
    def __init__(self, rank: int):
        self.rank = rank

    def is_mp_src_rank_with_outputs(self) -> bool:
        return True

    def get_data_parallel_rank(self) -> int:
        return self.rank

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        os.makedirs(local_path, exist_ok=True)


class _DelayedDataLoader:
    def __init__(self, rank: int, local_dir: str, delay_s: float, result_list: list):
        self.rank = rank
        self.local_dir = local_dir
        self.delay_s = delay_s
        self.result_list = result_list

    def state_dict(self):
        if self.delay_s > 0:
            time.sleep(self.delay_s)
            tracker = get_checkpoint_tracker_filename(self.local_dir)
            self.result_list.append(os.path.exists(tracker))
        return {"rank": self.rank}


def _spmd_worker(rank: int, world_size: int, init_file: str, local_dir: str, hdfs_dir: str, out_queue):
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        tracker_seen_early = []
        handler = CheckpointHandler(
            engine=_DummyEngine(rank=rank),
            train_dataloader=_DelayedDataLoader(
                rank=rank,
                local_dir=local_dir,
                delay_s=0.35 if rank == 1 else 0.0,
                result_list=tracker_seen_early,
            ),
            default_local_dir=local_dir,
            default_hdfs_dir=hdfs_dir,
            mode=OrchestrationMode.SPMD,
        )
        handler.save_checkpoint(step=1)
        out_queue.put((rank, tracker_seen_early))
    finally:
        dist.destroy_process_group()


def test_spmd_save_checkpoint_waits_for_all_ranks_before_tracker_and_upload(tmp_path):
    init_file = str(tmp_path / "gloo_init")
    local_dir = str(tmp_path / "local_ckpt")
    hdfs_dir = str(tmp_path / "remote_ckpt")
    os.makedirs(local_dir, exist_ok=True)
    os.makedirs(hdfs_dir, exist_ok=True)

    ctx = mp.get_context("spawn")
    out_queue = ctx.Queue()
    procs = [
        ctx.Process(target=_spmd_worker, args=(rank, 2, init_file, local_dir, hdfs_dir, out_queue))
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0

    results = dict(out_queue.get(timeout=5) for _ in range(2))
    assert results[1] == [False], "Tracker file was published before rank 1 finished saving dataloader state"
    assert os.path.exists(os.path.join(hdfs_dir, "data_0.pt"))
    assert os.path.exists(os.path.join(hdfs_dir, "data_1.pt"))
