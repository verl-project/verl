# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-ascend tests/e2e/common/rlhf/weight_transfer/
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Exercise verl's native vllm_ipc checkpoint engine on two colocated GPUs or NPUs."""

import asyncio
import multiprocessing
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from tests.workers.rollout.rollout_vllm.weight_transfer.checkpoint import CheckpointActor
from tests.workers.rollout.rollout_vllm.weight_transfer.reference import (
    OfflineWeightSyncClient,
    check_update,
    cold_signatures,
    rollout,
    signature,
    weight_snapshot,
)


def _train(rank: int, paths: tuple[Path, Path], store: Path, backend: str, packed: bool, llm=None, references=None):
    from verl.checkpoint_engine import CheckpointEngineRegistry
    from verl.plugin.platform import get_platform
    from verl.workers.config import CheckpointEngineConfig

    platform = get_platform()
    platform.set_device(rank)
    actor = CheckpointActor(paths[0], torch.device(platform.device_name, rank))
    config = CheckpointEngineConfig(backend="vllm_ipc")
    engine = CheckpointEngineRegistry.new(
        config.backend,
        bucket_size=config.update_weights_bucket_megabytes << 20,
        is_master=rank == 0,
        rebuild_group=True,
        packed=packed,
    )
    assert engine.is_colocated and engine.vllm_backend == backend
    # Replace only the Ray control plane. vLLM merges both ranks' IPC handles
    # and invokes the offline client on rank zero.
    engine._client = OfflineWeightSyncClient(llm, total_workers=2)
    dist.init_process_group("gloo", init_method=store.as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=300))
    try:
        path_a, path_b = paths
        if rank == 0:
            dummy_scales = weight_snapshot(llm, 2, scales_only=True)
        for step, path in enumerate((path_a, path_b, path_a), start=1):
            actor.path = path
            if rank == 0:
                llm.sleep(level=2)
                llm.wake_up(tags=["weights"])
            dist.barrier()
            asyncio.run(engine.send_weights(actor, global_steps=step))
            platform.empty_cache()
            dist.barrier()
            if rank == 0:
                fully_awake = llm.wake_up(tags=["kv_cache"])
                assert fully_awake, f"IPC update {step} did not fully wake the rollout"
                check_update(llm, references[path], step, dummy_scales)
    finally:
        try:
            engine.finalize()
        finally:
            dist.destroy_process_group()


def test_vllm_ipc(transfer_case, ipc_device, packed, tmp_path):
    from verl.checkpoint_engine.vllm_weight_transfer import resolve_vllm_weight_transfer_backend

    paths, model_kwargs = transfer_case
    backend = resolve_vllm_weight_transfer_backend("vllm_ipc")
    assert backend == {"cuda": "ipc", "npu": "npu_ipc"}[ipc_device]
    references = cold_signatures(paths, tensor_parallel_size=2, **model_kwargs)

    with rollout(paths[0], tensor_parallel_size=2, backend=backend, **model_kwargs) as llm:
        assert signature(llm) != references[paths[0]].generation, "Dummy weights match the first checkpoint"
        args = (paths, tmp_path / "ipc_store", backend, packed)
        peer = multiprocessing.get_context("spawn").Process(target=_train, args=(1, *args))
        peer.start()
        try:
            _train(0, *args, llm, references)
            peer.join(timeout=60)
            assert peer.exitcode == 0, f"IPC peer failed or hung: {peer.exitcode=}"
        finally:
            if peer.is_alive():
                peer.kill()
            peer.join()
