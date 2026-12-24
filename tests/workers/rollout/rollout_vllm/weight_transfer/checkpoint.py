# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""Deterministic BF16 checkpoints shared by the startup and live reload tests."""

from pathlib import Path

import torch


def write_checkpoint(path: Path, shapes: dict[str, tuple[int, ...]], *, seed: int = 20260915):
    """Sample once on CPU. Both rollout startup and live updates read the same BF16 shards."""
    from huggingface_hub import save_torch_state_dict

    generator = torch.Generator().manual_seed(seed)
    state = {}
    for name, shape in shapes.items():
        low, high = (0.9, 1.1) if name.endswith("norm.weight") else (-0.02, 0.02)
        state[name] = torch.empty(shape, dtype=torch.bfloat16).uniform_(low, high, generator=generator)
    save_torch_state_dict(state, path, max_shard_size="1GB", metadata={"format": "pt"})


def iter_weights(path: Path, device: torch.device):
    from safetensors import safe_open

    for shard in sorted(path.glob("model*.safetensors")):
        with safe_open(shard, framework="pt") as tensors:
            for name in tensors.keys():
                yield name, tensors.get_tensor(name).to(device)


class CheckpointActor:
    """Expose a checkpoint through the same full-weight iterator as a verl actor."""

    def __init__(self, path: Path, device: torch.device):
        self.path = path
        self.device = device

    def get_per_tensor_param(self, *, layered_summon: bool, base_sync_done: bool):
        return iter_weights(self.path, self.device), None
