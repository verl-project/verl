# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-ascend tests/e2e/common/rlhf/weight_transfer/hccl.py
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Broadcast full checkpoints from one trainer to a separate TP1 rollout."""

import asyncio

import torch

from tests.workers.rollout.rollout_vllm.weight_transfer.checkpoint import CheckpointActor
from tests.workers.rollout.rollout_vllm.weight_transfer.reference import (
    OfflineWeightSyncClient,
    check_update,
    cold_signatures,
    rollout,
    signature,
    weight_snapshot,
)


def test_vllm_broadcast(transfer_case, two_devices, packed):
    from verl.checkpoint_engine import CheckpointEngineRegistry
    from verl.checkpoint_engine.vllm_weight_transfer import resolve_vllm_weight_transfer_backend
    from verl.workers.config import CheckpointEngineConfig

    paths, model_kwargs = transfer_case
    config = CheckpointEngineConfig(backend="vllm_nccl")
    backend = resolve_vllm_weight_transfer_backend(config.backend)
    assert backend == {"cuda": "nccl", "npu": "hccl"}[two_devices.device_name]
    path_a, path_b = paths
    references = cold_signatures(paths, tensor_parallel_size=1, **model_kwargs)

    # The spawned TP1 worker occupies logical device 0. Only the trainer on
    # device 1 joins the transfer group as rank 0, independently of device ID.
    with rollout(path_a, tensor_parallel_size=1, backend=backend, **model_kwargs) as llm:
        assert signature(llm) != references[path_a].generation, "Dummy weights match the first checkpoint"
        dummy_scales = weight_snapshot(llm, 1, scales_only=True)
        two_devices.set_device(1)
        actor = CheckpointActor(path_a, torch.device(two_devices.device_name, 1))
        engine = CheckpointEngineRegistry.new(
            config.backend,
            bucket_size=config.update_weights_bucket_megabytes << 20,
            is_master=True,
            rebuild_group=True,
            packed=packed,
        )
        assert not engine.is_colocated and engine.vllm_backend == backend
        engine._client = OfflineWeightSyncClient(llm, total_workers=1)
        try:
            # Reuse the same communicator and metadata while changing the payload.
            for step, path in enumerate((path_a, path_b, path_a), start=1):
                actor.path = path
                asyncio.run(engine.send_weights(actor, global_steps=step))
                check_update(llm, references[path], step, dummy_scales)
        finally:
            engine.finalize()
