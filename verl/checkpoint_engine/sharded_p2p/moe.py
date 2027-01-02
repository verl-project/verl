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
"""Stacked MoE experts on the wire, per-expert names on arrival.

transformers v5 keeps a layer's experts stacked -- ``gate_up_proj [E, 2I, H]`` and ``down_proj
[E, H, I]`` -- while inference loaders name them one by one. Stacking is load-bearing under the
canonical layout: descriptor count scales with tensor count, so a layer travels as two tensors
rather than ``3E``.

* ``gate_up_proj`` travels described as ``[2E, I, H]`` (row ``2e`` is expert ``e``'s
  ``gate_proj``, ``2e + 1`` its ``up_proj``): the same memory, letting a reader request any subset
  of experts or projections directly.
* ``down_proj`` is cut by rollout TP on its last dim, so the canonical layout stores it with its
  last two dims swapped, matching 2-D ``down_proj``.
* A reader's per-expert boxes fold into maximal contiguous row runs (one box per contiguous run of
  identical inner cuts). Contiguous EP folds into a single box; non-contiguous EP (strided or
  load-balanced expert placement) emits one exact box per contiguous expert run rather than
  falling back to pulling the entire layer.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Sequence

from verl.workers.engine.hf_shard import Box, HFShardMeta

__all__ = [
    "SKIP",
    "WHOLE",
    "expand_metas",
    "expand_shapes",
    "expert_names",
    "is_stacked",
    "split_gate_up",
    "stacked_boxes",
    "stacked_kind",
    "unstack",
]

WHOLE = object()
"""Sentinel: reader takes the whole tensor and slices it itself."""

SKIP = object()
"""Sentinel: ``boxes[name] = SKIP`` means reader does not own this tensor and reads 0 bytes."""

_STACKED = re.compile(r"^(?P<prefix>.+)\.mlp\.experts\.(?P<kind>gate_up_proj|down_proj)(?:\.(?P<key>\w+))?$")


def stacked_kind(name: str) -> Optional[tuple[str, str, str]]:
    """``(layer prefix, "gate_up_proj" | "down_proj", key)`` of a stacked expert name, else None.

    ``key`` is ``"weight"``, or a quantized suffix such as ``"weight_scale"``.
    """
    match = _STACKED.match(name)
    return (match["prefix"], match["kind"], match["key"] or "weight") if match else None


def is_stacked(name: str, shape: Sequence[int]) -> bool:
    """Return True if ``(name, shape)`` denotes a 3-D stacked MoE expert tensor."""
    return len(shape) == 3 and stacked_kind(name) is not None


def _rows_per_expert(kind: str) -> int:
    return 2 if kind == "gate_up_proj" else 1


def expert_names(prefix: str, kind: str, expert: int, key: str = "weight") -> list[str]:
    """The per-expert names a stacked tensor's rows stand for, in row order."""
    base = f"{prefix}.mlp.experts.{expert}."
    if kind == "gate_up_proj":
        return [f"{base}gate_proj.{key}", f"{base}up_proj.{key}"]
    return [f"{base}down_proj.{key}"]


def split_gate_up(meta: HFShardMeta) -> Optional[HFShardMeta]:
    """``[E, 2I, H]`` stacked gate/up described as ``[2E, I, H]``, or None if not applicable.

    Only a box holding whole experts (cut on dim 0 only) can be re-described this way.
    """
    if getattr(meta, "preserve_fused", False):
        return None
    kind = stacked_kind(meta.name)
    if kind is None or kind[1] != "gate_up_proj" or len(meta.global_shape) != 3:
        return None
    if meta.global_shape[1] % 2:
        return None
    rows, inner = meta.global_shape[1], meta.global_shape[2]
    if tuple(meta.offset[1:]) != (0, 0) or tuple(meta.local_shape[1:]) != (rows, inner):
        return None
    return HFShardMeta(
        meta.name,
        (2 * meta.global_shape[0], rows // 2, inner),
        meta.dtype,
        (2 * meta.offset[0], 0, 0),
        (2 * meta.local_shape[0], rows // 2, inner),
    )


def _normalize_box_entry(entry: Any, whole_box: Box) -> Optional[tuple[Box, ...]]:
    """Normalize a per-expert entry from ``boxes`` to ``None`` (skip) or a tuple of inner boxes."""
    if entry is SKIP:
        return None
    if entry is WHOLE:
        return (whole_box,)
    if (
        isinstance(entry, tuple)
        and len(entry) == 2
        and isinstance(entry[0], Sequence)
        and isinstance(entry[1], Sequence)
        and (len(entry[0]) == 0 or isinstance(entry[0][0], int))
    ):
        return ((tuple(int(x) for x in entry[0]), tuple(int(x) for x in entry[1])),)
    out = tuple((tuple(int(x) for x in b[0]), tuple(int(x) for x in b[1])) for b in entry)
    return out or None


def stacked_boxes(
    name: str,
    global_shape: Sequence[int],
    boxes: Mapping[str, Any],
) -> Any:
    """Resolve what a reader wants from a stacked expert tensor via its per-expert boxes.

    Returns:
        - ``WHOLE`` when the reader named no expert of this tensor at all (so it expects the full
          tensor and slices for itself).
        - ``SKIP`` when every per-expert name is ``SKIP``.
        - ``tuple[Box, ...]``: minimal list of maximal contiguous row-run boxes covering the exact
          wanted rows and inner cuts. Contiguous EP produces a 1-element tuple; non-contiguous EP
          produces one box per contiguous run instead of pulling unowned experts.
    """
    kind = stacked_kind(name)
    if kind is None or len(global_shape) != 3:
        return WHOLE
    prefix, projection, key = kind
    rows_per_expert = _rows_per_expert(projection)
    if global_shape[0] % rows_per_expert != 0:
        return WHOLE
    num_experts = global_shape[0] // rows_per_expert
    rest = tuple(int(d) for d in global_shape[1:])
    whole_expert: Box = ((0,) * len(rest), rest)

    named = False
    # Collect per-row wanted inner boxes: (row_idx, inner_box).
    row_wants: list[tuple[int, Box]] = []
    for expert in range(num_experts):
        for part, expert_name in enumerate(expert_names(prefix, projection, expert, key)):
            raw = boxes.get(expert_name, WHOLE)
            if raw is not WHOLE:
                named = True
            inner_boxes = _normalize_box_entry(raw, whole_expert)
            if inner_boxes is None:
                continue
            row = expert * rows_per_expert + part
            for inner in inner_boxes:
                row_wants.append((row, inner))

    if not named:
        return WHOLE
    if not row_wants:
        return SKIP

    # Fold adjacent rows with identical inner boxes into maximal contiguous 3-D runs.
    # For the common case (each row has 1 inner box), preserve row order; when a row has multiple
    # inner boxes, merge consecutive rows sharing the same inner box.
    runs: list[tuple[int, int, Box]] = []
    active: dict[Box, int] = {}
    for row, inner in row_wants:
        prev_idx = active.get(inner)
        if prev_idx is not None:
            start_row, count, _ = runs[prev_idx]
            if start_row + count == row:
                runs[prev_idx] = (start_row, count + 1, inner)
                continue
        active[inner] = len(runs)
        runs.append((row, 1, inner))

    return tuple(((start_row, *inner[0]), (count, *inner[1])) for start_row, count, inner in runs)


def unstack(name: str, offset: Sequence[int], shape: Sequence[int]) -> list[tuple[str, Box]]:
    """``(per-expert name, box in that expert's tensor)`` per row of a box of a stacked tensor."""
    kind = stacked_kind(name)
    assert kind is not None, f"Expected stacked MoE tensor name, got {name!r}"
    prefix, projection, key = kind
    rows = _rows_per_expert(projection)
    out: list[tuple[str, Box]] = []
    for row in range(shape[0]):
        expert, part = divmod(offset[0] + row, rows)
        out.append((expert_names(prefix, projection, expert, key)[part], (tuple(offset[1:]), tuple(shape[1:]))))
    return out


def expand_shapes(shapes: Mapping[str, Sequence[int]]) -> dict[str, tuple[int, ...]]:
    """Expand stacked expert wire names into per-expert names a loader recognizes.

    Raises ``ValueError`` if a layer's stacked experts are not in the v5 layout (e.g. gpt_oss
    interleaved ``[E, H, 2I]``), so an incompatible layout fails loudly rather than silently
    skipping weights.
    """
    for name, shape in shapes.items():
        kind = stacked_kind(name) if len(shape) == 3 else None
        if kind is None or kind[1] != "gate_up_proj" or kind[2] != "weight":
            continue
        down = shapes.get(f"{kind[0]}.mlp.experts.down_proj{'' if name.endswith('_proj') else '.weight'}")
        if down is None or len(down) != 3:
            continue
        # On the wire gate_up_proj is [2E, I, H]; down_proj is [E, H, I].
        if (shape[0], shape[1], shape[2]) != (2 * down[0], down[2], down[1]):
            raise ValueError(
                f"{name} {tuple(shape)} does not pair with down_proj {tuple(down)} as stacked experts "
                f"[2E, I, H] and [E, H, I]; cannot unstack this layout"
            )
    out: dict[str, tuple[int, ...]] = {}
    for name, shape in shapes.items():
        if not is_stacked(name, shape):
            out[name] = tuple(int(d) for d in shape)
            continue
        kind = stacked_kind(name)
        assert kind is not None
        prefix, projection, key = kind
        rows = _rows_per_expert(projection)
        for expert in range(shape[0] // rows):
            for expert_name in expert_names(prefix, projection, expert, key):
                out[expert_name] = tuple(int(d) for d in shape[1:])
    return out


def expand_metas(metas: Mapping[str, tuple[Sequence[int], Any]]) -> dict[str, tuple[tuple[int, ...], Any]]:
    """Like :func:`expand_shapes`, preserving each tensor's dtype alongside its expanded shape."""
    expanded_shapes = expand_shapes({name: shape for name, (shape, _) in metas.items()})
    out: dict[str, tuple[tuple[int, ...], Any]] = {}
    for name, (shape, dtype) in metas.items():
        if not is_stacked(name, shape):
            out[name] = (expanded_shapes[name], dtype)
            continue
        kind = stacked_kind(name)
        assert kind is not None
        prefix, projection, key = kind
        rows = _rows_per_expert(projection)
        for expert in range(shape[0] // rows):
            for expert_name in expert_names(prefix, projection, expert, key):
                out[expert_name] = (expanded_shapes[expert_name], dtype)
    return out
