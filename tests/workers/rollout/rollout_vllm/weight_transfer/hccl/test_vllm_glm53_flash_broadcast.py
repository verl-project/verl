# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""GLM-5.3-Flash full-weight broadcast through native NCCL or HCCL."""

from tests.workers.rollout.rollout_vllm.weight_transfer.hccl.runner import check_broadcast
from tests.workers.rollout.rollout_vllm.weight_transfer.models.glm53_flash import rollout_kwargs


def test_glm53_flash_broadcast(glm53_flash_checkpoints, two_devices, packed):
    check_broadcast(glm53_flash_checkpoints, two_devices, packed, **rollout_kwargs(two_devices.device_name))
