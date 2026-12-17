# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""GLM-5.3-Flash full-weight broadcast through native NCCL or HCCL."""

from tests.workers.rollout.rollout_vllm.weight_transfer.checkpoint import write_checkpoint
from tests.workers.rollout.rollout_vllm.weight_transfer.hccl.runner import check_broadcast
from tests.workers.rollout.rollout_vllm.weight_transfer.models.glm53_flash import (
    checkpoint_shapes,
    flash_config,
    rollout_kwargs,
)


def test_glm53_flash_broadcast(tmp_path, two_devices):
    config = flash_config()
    shapes = checkpoint_shapes(config)
    path_a, path_b = tmp_path / "a", tmp_path / "b"
    for path, seed in ((path_a, 42), (path_b, 43)):
        config.save_pretrained(path)
        write_checkpoint(path, shapes, seed=seed)
    check_broadcast(path_a, path_b, two_devices, **rollout_kwargs(two_devices.device_name))
