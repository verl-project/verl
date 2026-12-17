# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""GLM-5.3-Flash TP2 reload through native vLLM IPC on CUDA and Ascend."""

from tests.workers.rollout.rollout_vllm.weight_transfer.checkpoint import write_checkpoint
from tests.workers.rollout.rollout_vllm.weight_transfer.ipc.runner import check_ipc
from tests.workers.rollout.rollout_vllm.weight_transfer.models.glm53_flash import checkpoint_shapes, flash_config


def test_glm53_flash_ipc(tmp_path, ipc_device):
    config = flash_config()
    config.save_pretrained(tmp_path)
    write_checkpoint(tmp_path, checkpoint_shapes(config))
    kwargs = {"block_size": 128, "additional_config": {"weight_nz_mode": 0}} if ipc_device == "npu" else {}
    check_ipc(tmp_path, **kwargs)
