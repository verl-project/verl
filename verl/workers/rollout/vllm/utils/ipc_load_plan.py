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
"""Reuse vLLM Direct Reload plans for full checkpoint tensors received over IPC."""

import logging
import re

import torch

logger = logging.getLogger(__name__)


class IPCLoadPlan:
    """Learn one complete update, then bind the plan inside the next real reload."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.metadata = {}
        self.plan = None
        self._layout = None
        self.disabled = False
        self.invalidated = False

    def begin(self) -> None:
        """Called after start_reload, before the sender's first bucket is consumed."""
        if self.disabled:
            return

        from vllm.model_executor.model_loader.reload import check_plannable, plan_loads
        from vllm.model_executor.model_loader.reload.direct import loadable_tensors

        if not self.metadata:
            try:
                check_plannable(self.model)
            except RuntimeError as exc:
                self.disable(exc)
            return

        # A plan holds live views, which may be stale after weights move.
        layout = {n: (t.data_ptr(), t.shape, t.stride(), t.dtype) for n, t in loadable_tensors(self.model)}
        if layout == self._layout:
            return
        try:
            self.plan = plan_loads(self.model, self.metadata.values())
        except RuntimeError as exc:
            # vLLM 0.35 has no typed rejection for loaders combining several inputs.
            # A failed trace (or OOM) can leave partial writes and must propagate.
            if not re.match(r"load plan: \d+ fallback names write nothing themselves\b", str(exc)):
                raise
            self.disable(exc)
            return
        self._layout = layout

    def disable(self, exc: Exception) -> None:
        logger.warning("Disabling the IPC load plan for this model: %s", exc)
        self.disabled = True
        self.metadata.clear()
        self.plan = self._layout = None

    def load_weights(self, weights: list[tuple[str, torch.Tensor]]) -> None:
        """Finish all copies before the sender is allowed to overwrite this bucket."""
        if self.disabled:
            self.model.load_weights(weights)
            return

        from vllm.distributed.weight_transfer.base import ParamMeta
        from vllm.model_executor.model_loader.reload import load_planned

        if self.plan is None:
            for name, tensor in weights:
                self.metadata[name] = ParamMeta(name, tensor.dtype, tuple(tensor.shape))
        elif not self.invalidated:
            for name, tensor in weights:
                meta = self.metadata.get(name)
                if meta is None or meta.shape != tensor.shape or meta.dtype != tensor.dtype:
                    # A change can arrive mid-stream. Relearn on the next complete update.
                    self.invalidated = True
                    break
            else:
                load_planned(self.model, self.plan, weights)
                return
        self.model.load_weights(weights)
