# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-ascend tests/e2e/common/rlhf/weight_transfer/
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Exercise verl's native vllm_ipc checkpoint engine on two colocated GPUs or NPUs."""

import asyncio
import math
import multiprocessing
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from tests.workers.rollout.rollout_vllm.weight_transfer.checkpoint import CheckpointActor
from tests.workers.rollout.rollout_vllm.weight_transfer.reference import OfflineWeightSyncClient, rollout, signature


def _train(rank: int, path: Path, backend: str, llm=None, expected=None):
    from verl.checkpoint_engine import CheckpointEngineRegistry
    from verl.plugin.platform import get_platform
    from verl.workers.config import CheckpointEngineConfig

    platform = get_platform()
    platform.set_device(rank)
    actor = CheckpointActor(path, torch.device(platform.device_name, rank))
    config = CheckpointEngineConfig(backend="vllm_ipc")
    engine = CheckpointEngineRegistry.new(
        config.backend,
        bucket_size=config.update_weights_bucket_megabytes << 20,
        is_master=rank == 0,
        rebuild_group=True,
    )
    assert engine.is_colocated and engine.vllm_backend == backend
    # Replace only the Ray control plane. vLLM merges both ranks' IPC handles
    # and invokes the offline client on rank zero.
    engine._client = OfflineWeightSyncClient(llm)
    dist.init_process_group(
        "gloo", init_method=(path / "ipc_store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=300)
    )
    try:
        for step in (1, 2):
            if rank == 0:
                llm.sleep(level=2)
                llm.wake_up(tags=["weights"])
            dist.barrier()
            asyncio.run(engine.send_weights(actor, global_steps=step))
            platform.empty_cache()
            dist.barrier()
            if rank == 0:
                llm.wake_up(tags=["kv_cache"])
                assert signature(llm) == expected, f"IPC update {step} differs from cold loading"
    finally:
        try:
            engine.finalize()
        finally:
            dist.destroy_process_group()


def check_ipc(path: Path, **model_kwargs):
    from verl.checkpoint_engine.vllm_weight_transfer import resolve_vllm_weight_transfer_backend

    backend = resolve_vllm_weight_transfer_backend("vllm_ipc")
    assert backend in ("ipc", "npu_ipc")
    with rollout(path, **model_kwargs) as reference:
        expected = signature(reference)
        assert all(math.isfinite(logprob) for seq in expected for _, logprob in seq)

    with rollout(path, backend=backend, **model_kwargs) as llm:
        assert signature(llm) != expected, "The prompts cannot distinguish dummy from checkpoint weights"
        peer = multiprocessing.get_context("spawn").Process(target=_train, args=(1, path, backend))
        peer.start()
        try:
            _train(0, path, backend, llm, expected)
            peer.join(timeout=60)
            assert peer.exitcode == 0, f"IPC peer failed or hung: {peer.exitcode=}"
        finally:
            if peer.is_alive():
                peer.kill()
            peer.join()
