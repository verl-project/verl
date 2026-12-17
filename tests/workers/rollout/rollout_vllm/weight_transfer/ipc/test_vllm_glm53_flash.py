# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""GLM-5.3-Flash TP2 reload through native vLLM IPC on CUDA and Ascend."""

from tests.workers.rollout.rollout_vllm.weight_transfer.ipc.runner import check_ipc
from tests.workers.rollout.rollout_vllm.weight_transfer.models.glm53_flash import rollout_kwargs


def test_glm53_flash_ipc(tmp_path, glm53_flash_checkpoints, ipc_device, packed):
    check_ipc(glm53_flash_checkpoints, tmp_path / "ipc_store", ipc_device, packed, **rollout_kwargs(ipc_device))
