# Copyright 2026 The verl team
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
"""Adapt the native vLLM direct reload plan to verl's BoxSource."""

import logging
from collections.abc import Iterable

import torch

from verl.workers.rollout.box_source import BoxSource, Weight

logger = logging.getLogger(__name__)


class PlanLoadsSource(BoxSource):
    """Learn the manifest from IPC or accept a manifest from a pull receiver.

    Planning must see the checkpoint layout inside a real direct reload. A dry
    start/finish pair with no writes would violate vLLM's completeness check.
    """

    name = "plan_loads"

    def __init__(self, model: torch.nn.Module, metadata=()):
        super().__init__(model)
        self.metadata = {meta.name: meta for meta in metadata}
        self.plan = None
        self.pending = True
        self._layout = None
        self._targets = {}
        self._learning = {}
        self._invalidated = False

    def begin(self) -> None:
        from vllm.model_executor.model_loader.reload import plan_loads
        from vllm.model_executor.model_loader.reload.direct import loadable_tensors

        self._learning.clear()
        self._invalidated = False
        if not self.metadata:
            return
        # A plan holds live views. Rebind when the backing storage changes.
        layout = {n: (t.data_ptr(), t.shape, t.stride(), t.dtype) for n, t in loadable_tensors(self.model)}
        if layout == self._layout:
            return
        plan = plan_loads(self.model, self.metadata.values())
        boxes, targets = {}, {}
        for name, meta in self.metadata.items():
            parts = plan.get_boxes(name)
            if parts is None:
                boxes[name] = None
                continue
            dest = plan.get_dest(name)
            if len(parts) != 1 or not dest or len(dest) != 1 or dest[0][0] != parts[0]:
                continue
            box = tuple((start, stop - start) for start, stop in parts[0])
            shape = tuple(length for _, length in box)
            if shape == meta.shape:
                continue  # keep whole-tensor copies batched in load_planned
            try:
                targets[name] = dest[0][1].view(shape)
            except RuntimeError:
                continue  # reshaping with a copy would silently lose the write
            boxes[name] = box

        if self.plan is not None and boxes != self.boxes:
            raise RuntimeError("vLLM checkpoint slices changed after planning; restart weight sync")
        self.plan, self._layout = plan, layout
        self.boxes, self._targets = boxes, targets
        self.full_shapes = {n: meta.shape for n, meta in self.metadata.items()}

    def targets(self, names: Iterable[str] | None = None) -> dict[str, torch.Tensor]:
        if names is None:
            return self._targets
        return {n: self._targets[n] for n in names if n in self._targets}

    def mark_loaded(self, name: str) -> None:
        from vllm.model_executor.model_loader.reload.direct import mark_loaded

        for write in self.plan.entries[name].writes:
            mark_loaded(self.model, f"{write.module}.{write.tensor}" if write.module else write.tensor)

    def load_weights(self, weights: list[Weight]) -> None:
        from vllm.distributed.weight_transfer.base import ParamMeta
        from vllm.model_executor.model_loader.reload import load_planned

        if self.plan is None:
            for name, tensor in weights:
                self._learning[name] = ParamMeta(name, tensor.dtype, tuple(tensor.shape))
        elif not self._invalidated:
            for name, tensor in weights:
                meta = self.metadata.get(name)
                if meta is None or meta.shape != tensor.shape or meta.dtype != tensor.dtype:
                    logger.warning("vLLM load plan metadata changed for %s, reverting to load_weights", name)
                    self._invalidated = True
                    break
            else:
                load_planned(self.model, self.plan, weights)
                return
        self.model.load_weights(weights)

    def end(self) -> None:
        if self.plan is None:
            self.metadata, self._learning = self._learning, {}
        else:
            # Keep negotiated boxes on full-tensor fallback. A later bucket may
            # still contain a slice, and the trainer caches these offsets.
            self.pending = False
