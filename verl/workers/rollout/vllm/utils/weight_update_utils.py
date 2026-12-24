# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Parameter and buffer split/copy helpers for vLLM weight updates."""

import logging

import torch

logger = logging.getLogger(__name__)

WeightUpdate = tuple[str, torch.Tensor]


class FullWeightLoader:
    """Learn the full-tensor manifest from one IPC update, then reuse vLLM's direct load plan."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.metadata = {}
        self.plan = None
        self.layout = None
        self.invalidated = False

    def begin_reload(self) -> None:
        """Bind destinations only after start_reload has restored the checkpoint layout."""
        from vllm.model_executor.model_loader.reload import plan_loads
        from vllm.model_executor.model_loader.reload.direct import loadable_tensors

        if not self.metadata:
            return
        # Plans hold live views. A replaced storage must never receive a later update.
        layout = {n: (t.data_ptr(), t.shape, t.stride(), t.dtype) for n, t in loadable_tensors(self.model)}
        if self.layout != layout:
            self.plan = plan_loads(self.model, self.metadata.values())
            self.layout = layout

    def load_weights(self, weights: list[WeightUpdate]) -> None:
        """Consume one bucket synchronously. Only metadata may outlive the IPC buffer."""
        from vllm.distributed.weight_transfer.base import ParamMeta
        from vllm.model_executor.model_loader.reload import load_planned

        if self.invalidated:
            self.model.load_weights(weights)
            return
        if self.plan is None:
            for name, tensor in weights:
                self.metadata[name] = ParamMeta(name, tensor.dtype, tuple(tensor.shape))
            self.model.load_weights(weights)
            return

        for name, tensor in weights:
            meta = self.metadata.get(name)
            if meta is None or meta.shape != tensor.shape or meta.dtype != tensor.dtype:
                logger.warning("vLLM load plan metadata changed for %s, reverting to load_weights", name)
                self.invalidated = True
                self.model.load_weights(weights)
                return
        load_planned(self.model, self.plan, weights)


def split_buffer_updates(
    model: torch.nn.Module, weights: list[WeightUpdate]
) -> tuple[list[WeightUpdate], list[WeightUpdate], dict[str, torch.Tensor]]:
    """Split incoming weight updates into parameter and buffer updates.

    Returns the parameter updates, the buffer updates, and the model's
    ``named_buffers`` map so callers can reuse it without re-iterating.
    """
    named_buffers = dict(model.named_buffers())
    param_updates, buffer_updates = [], []
    for name, tensor in weights:
        if name in named_buffers:
            buffer_updates.append((name, tensor))
        else:
            param_updates.append((name, tensor))
    return param_updates, buffer_updates, named_buffers


@torch.no_grad()
def apply_buffer_updates(
    model: torch.nn.Module,
    buffer_updates: list[WeightUpdate],
    named_buffers: dict[str, torch.Tensor] | None = None,
) -> int:
    """Copy updated buffer tensors into the target model in-place."""
    if not buffer_updates:
        return 0

    if named_buffers is None:
        named_buffers = dict(model.named_buffers())
    loaded = 0
    for name, tensor in buffer_updates:
        if name not in named_buffers:
            continue

        target = named_buffers[name]
        if target.shape != tensor.shape:
            raise ValueError(
                f"Buffer shape mismatch for {name}: expected {tuple(target.shape)}, got {tuple(tensor.shape)}"
            )

        source = tensor.to(device=target.device, dtype=target.dtype, non_blocking=False)
        target.copy_(source, non_blocking=False)
        loaded += 1

    return loaded
