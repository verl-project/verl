# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""GLM-5.3-Flash TP2 reload through vLLM-Ascend's native NPU IPC engine."""

import pytest
import torch

from tests.workers.rollout.rollout_vllm.weight_transfer.checkpoint import write_checkpoint
from tests.workers.rollout.rollout_vllm.weight_transfer.ipc.runner import check_npu_ipc
from tests.workers.rollout.rollout_vllm.weight_transfer.models.glm53_flash import checkpoint_shapes, flash_config


def test_glm53_flash_ipc(tmp_path, monkeypatch):
    pytest.importorskip("torch_npu")
    if torch.npu.device_count() < 2:
        pytest.skip("GLM-5.3-Flash TP2 requires two NPUs")

    from verl.utils.distributed.device import is_support_ipc

    if not is_support_ipc():
        pytest.skip("This test requires device IPC support")

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    config = flash_config()
    config.save_pretrained(tmp_path)
    write_checkpoint(tmp_path, checkpoint_shapes(config))
    check_npu_ipc(tmp_path, block_size=128)
