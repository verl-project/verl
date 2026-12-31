# Copyright 2026 Amazon.com Inc and/or its affiliates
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

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torchdata.stateful_dataloader import StatefulDataLoader

from verl.trainer.utils.checkpoint_handler import CheckpointHandler
from verl.utils.misc.fs import get_checkpoint_tracker_filename


class _CheckpointEngine:
    """Only the engine boundary is stubbed; the handler and data writes are real."""

    def is_mp_src_rank_with_outputs(self):
        return True

    def get_data_parallel_rank(self):
        return dist.get_rank()

    def save_checkpoint(self, local_path, **kwargs):
        Path(local_path).mkdir(parents=True, exist_ok=True)


def _save_rank(rank, root, copy_dir, init_file, peer_waiting, release_peer, rank_zero_at_barrier):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    original_barrier = dist.barrier
    try:
        loader = StatefulDataLoader(list(range(8)), batch_size=2)
        next(iter(loader))
        if rank == 1:
            original_state_dict = loader.state_dict

            def delayed_state_dict():
                peer_waiting.set()
                assert release_peer.wait(30), "rank 1 was not released"
                return original_state_dict()

            loader.state_dict = delayed_state_dict
        else:
            assert peer_waiting.wait(30), "rank 1 did not reach its dataloader save"

            def observed_barrier(*args, **kwargs):
                # Signal arrival without changing the real collective's semantics.
                rank_zero_at_barrier.set()
                return original_barrier(*args, **kwargs)

            dist.barrier = observed_barrier

        handler = CheckpointHandler(_CheckpointEngine(), loader, default_local_dir=root, default_hdfs_dir=copy_dir)
        handler.save_checkpoint(7)
    finally:
        dist.barrier = original_barrier
        dist.destroy_process_group()


@pytest.mark.parametrize("copy_checkpoint", [False, True])
def test_tracker_waits_for_all_dataloader_states(tmp_path, copy_checkpoint):
    context = mp.get_context("spawn")
    peer_waiting, release_peer, rank_zero_at_barrier = [context.Event() for _ in range(3)]
    processes = [
        context.Process(
            target=_save_rank,
            args=(
                rank,
                str(tmp_path),
                str(tmp_path / "copied") if copy_checkpoint else None,
                str(tmp_path / "gloo"),
                peer_waiting,
                release_peer,
                rank_zero_at_barrier,
            ),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    try:
        assert rank_zero_at_barrier.wait(30), "rank 0 did not reach its save barrier"
        assert (tmp_path / "global_step_7" / "data_0.pt").exists()
        assert not (tmp_path / "global_step_7" / "data_1.pt").exists()
        assert not Path(get_checkpoint_tracker_filename(str(tmp_path))).exists()
        assert not (tmp_path / "copied").exists()
    finally:
        release_peer.set()
        for process in processes:
            process.join(timeout=35)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    assert [process.exitcode for process in processes] == [0, 0]
    assert Path(get_checkpoint_tracker_filename(str(tmp_path))).read_text() == "7"
    for rank in range(2):
        state = torch.load(tmp_path / "global_step_7" / f"data_{rank}.pt", weights_only=False)
        restored = StatefulDataLoader(list(range(8)), batch_size=2)
        restored.load_state_dict(state)
        assert next(iter(restored)).tolist() == [2, 3]
        if copy_checkpoint:
            assert (tmp_path / "copied" / f"data_{rank}.pt").exists()
