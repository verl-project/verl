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
import os
from collections.abc import Iterable, Mapping

import torch

from verl.utils.distributed.device import is_cuda_available, is_npu_available
from verl.workers.rollout.box_source import BoxSource, Weight

logger = logging.getLogger(__name__)


def create_box_source(model: torch.nn.Module, cfg, *, for_layout: bool, is_engram: bool) -> BoxSource | None:
    """Prefer a native plan when requested. Only ownership queries need a bake."""
    if getattr(cfg, "lora_config", None) is not None or getattr(cfg, "speculative_config", None) is not None:
        return None

    extra = getattr(cfg, "additional_config", None)
    native = (
        isinstance(extra, Mapping)
        and extra.get("use_load_plan", False)
        and is_cuda_available
        and not is_npu_available
        and torch.version.hip is None
        and not is_engram
    )
    if native:
        from vllm.model_executor.model_loader.reload import check_plannable

        try:
            check_plannable(model)
        except RuntimeError as exc:
            logger.warning("Skipping vLLM load plan: %s", exc)
            return None

    bake_source = None
    model_path = getattr(getattr(cfg, "model_config", None), "model", None)
    if (
        for_layout
        and cfg.parallel_config.tensor_parallel_size > 1
        and cfg.parallel_config.pipeline_parallel_size == 1
        and cfg.quant_config is None
        and model_path
        and os.path.isdir(model_path)
    ):
        from vllm.model_executor.model_loader.reload import direct

        from verl.workers.rollout.rank_local_bake import RankLocalBakeSource, bake

        # vLLM 0.35 tracks direct writes by parameter name. 0.34 has no hook.
        bake_source = RankLocalBakeSource(
            model, bake(model, model_path), mark_loaded=getattr(direct, "mark_loaded", None)
        )
    return PlanLoadsSource(model, warmup=bake_source) if native else bake_source


class LoadPlanError(RuntimeError):
    """Incoming weights cannot be loaded using the agreed checkpoint manifest."""


class PlanLoadsSource(BoxSource):
    """Learn the manifest from IPC or accept a manifest from a pull receiver.

    Planning must see the checkpoint layout inside a real direct reload. A dry
    start/finish pair with no writes would violate vLLM's completeness check.
    """

    name = "plan_loads"

    def __init__(self, model: torch.nn.Module, metadata=(), *, warmup: BoxSource | None = None):
        super().__init__(model)
        self._warmup = warmup
        self.metadata = {meta.name: meta for meta in metadata}
        self.plan = None
        self.fixed_manifest = bool(self.metadata)
        self.pending = True
        self._layout = None
        self._next_layout = None
        self._targets = {}
        self._learning = {}
        self._invalidated = False

    @property
    def slices(self) -> dict:
        # Only advertise committed native destinations, including after a failed reload.
        if self.pending and not self.fixed_manifest:
            return self._warmup.slices if self._warmup is not None else {}
        return super().slices

    def apply(self, weights: list[Weight], names: frozenset[str] | None = None) -> list[Weight]:
        if self._warmup is None:
            return super().apply(weights, names)

        from vllm.distributed.weight_transfer.base import ParamMeta

        # The sender still uses the baked boxes during the trace update. Record
        # checkpoint shapes, not TP-local shapes, for slices consumed before load_weights.
        for name, tensor in weights:
            box = self._warmup.boxes.get(name)
            if box is None or (names is not None and name not in names):
                continue
            shape = self._warmup.full_shapes[name]
            local_shape = tuple(length for _, length in box)
            if tensor.shape not in (shape, local_shape):
                raise LoadPlanError(f"Unexpected warm-up shape for {name}: {tuple(tensor.shape)}")
            self._learning[name] = ParamMeta(name, tensor.dtype, shape)
        return self._warmup.apply(weights, names)

    def begin(self) -> None:
        from vllm.model_executor.model_loader.reload import plan_loads
        from vllm.model_executor.model_loader.reload.direct import loadable_tensors

        self._learning.clear()
        self._invalidated = False
        if not self.metadata:
            return
        # A plan holds live views. Rebind when the backing storage changes.
        layout = {n: (t.data_ptr(), t.shape, t.stride(), t.dtype) for n, t in loadable_tensors(self.model)}
        self._next_layout = layout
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

        if not self.pending and boxes != self.boxes:
            raise RuntimeError("vLLM checkpoint slices changed after planning; restart weight sync")
        # Keep the binding provisional until the outer finish_reload succeeds.
        # A failed attempt never calls end(), so a retry must trace again.
        self.plan, self._layout = plan, None
        self.boxes, self._targets = boxes, targets
        self.full_shapes = {n: meta.shape for n, meta in self.metadata.items()}

    def targets(self, names: Iterable[str] | None = None) -> dict[str, torch.Tensor]:
        if names is None:
            return self._targets
        return {n: self._targets[n] for n in names if n in self._targets}

    def _copy_slice(self, name: str, target: torch.Tensor, tensor: torch.Tensor) -> None:
        expected = self.metadata[name].dtype
        if tensor.dtype != expected:
            raise LoadPlanError(
                f"Checkpoint slice {name} has dtype {tensor.dtype}, expected {expected}. Restart weight sync."
            )
        super()._copy_slice(name, target, tensor)

    def mark_loaded(self, name: str) -> None:
        from vllm.model_executor.model_loader.reload.direct import mark_loaded

        for write in self.plan.entries[name].writes:
            mark_loaded(self.model, f"{write.module}.{write.tensor}" if write.module else write.tensor)

    def load_weights(self, weights: list[Weight]) -> None:
        from vllm.distributed.weight_transfer.base import ParamMeta
        from vllm.model_executor.model_loader.reload import load_planned

        if self.pending and not self.fixed_manifest:
            for name, tensor in weights:
                self._learning[name] = ParamMeta(name, tensor.dtype, tuple(tensor.shape))
        if self.plan is not None and not self._invalidated:
            for name, tensor in weights:
                meta = self.metadata.get(name)
                if meta is None or meta.shape != tensor.shape or meta.dtype != tensor.dtype:
                    if self.fixed_manifest:
                        raise LoadPlanError(f"Checkpoint metadata changed for {name}. Restart weight sync.")
                    logger.warning("vLLM load plan metadata changed for %s, reverting to load_weights", name)
                    self._invalidated = True
                    break
            else:
                load_planned(self.model, self.plan, weights)
                return
        self.model.load_weights(weights)

    def end(self) -> None:
        # During warm-up we saw a complete manifest. A later change may occur
        # mid-stream, so learn a fresh manifest on the next full update.
        if self._invalidated or (self.pending and not self.fixed_manifest and self._learning != self.metadata):
            self.pending = True
            self.metadata, self._learning = self._learning, {}
            self.plan = self._layout = None
            self.boxes.clear()
            self._targets.clear()
            self.full_shapes.clear()
            return
        self._learning.clear()
        self._layout = self._next_layout
        self._warmup = None
        self.pending = False
