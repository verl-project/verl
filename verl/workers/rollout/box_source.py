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
"""Worker-local checkpoint slices shared by rollout backends and weight transports."""

from collections.abc import Iterable

import torch

Box = tuple[tuple[int, int], ...]  # (start, length) per checkpoint dimension
Weight = tuple[str, torch.Tensor]


class BoxSource:
    """A missing name needs a whole tensor, None skips it, a box selects one slice.

    Only serialize slices for the trainer. Targets are writable views local to
    the worker, valid inside the backend's existing weight reload context.
    """

    name = "none"
    pending = False
    fixed_manifest = False  # Set once the sender can rely on the advertised slices.

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.boxes: dict[str, Box | None] = {}
        self.full_shapes: dict[str, tuple[int, ...]] = {}

    @property
    def slices(self) -> dict:
        """Export the subset representable by RolloutLayout. P2P has no per-name SKIP."""
        return {
            name: {"full_shape": list(self.full_shapes[name]), "box": [list(dim) for dim in box]}
            for name, box in self.boxes.items()
            if box is not None and len(box) <= 2
        }

    def begin(self) -> None:
        """Prepare destinations after the backend restores the checkpoint layout."""

    def end(self) -> None:
        """Commit a successful update. The backend owns the outer reload lifecycle."""

    def targets(self, names: Iterable[str] | None = None) -> dict[str, torch.Tensor]:
        """Return writable views shaped like the requested checkpoint slices."""
        return {}

    def mark_loaded(self, name: str) -> None:
        """Report an out-of-loader write to a backend tracking reload completeness."""

    def _copy_slice(self, name: str, target: torch.Tensor, tensor: torch.Tensor) -> None:
        target.copy_(tensor)
        self.mark_loaded(name)

    @torch.no_grad()
    def apply(self, weights: list[Weight], names: frozenset[str] | None = None) -> list[Weight]:
        """Copy received slices and return the whole tensors for the backend loader."""
        targets = self.targets(name for name, _ in weights if names is None or name in names)
        whole = []
        for name, tensor in weights:
            target = targets.get(name)
            if target is None or target.shape != tensor.shape:
                whole.append((name, tensor))
            else:
                self._copy_slice(name, target, tensor)
        return whole

    def load_weights(self, weights: list[Weight]) -> None:
        """Load the remaining whole tensors."""
        self.model.load_weights(weights)
