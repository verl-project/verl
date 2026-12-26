# Copyright 2026 Individual Contributor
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

"""Checkpoint layout for one explicitly selected, untied embedding."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EmbeddingLayout:
    path: str
    rows: int
    dim: int
    chunk_rows: int

    def __post_init__(self):
        if not self.path or min(self.rows, self.dim, self.chunk_rows) < 1:
            raise ValueError("Invalid chunked embedding layout")

    @classmethod
    def from_model(cls, model):
        path = getattr(model, "_verl_chunked_embedding_path", None)
        if not isinstance(path, str):
            return None
        table = model.get_submodule(path)
        return cls(path, table.num_embeddings, table.embedding_dim, table.chunk_rows)

    @property
    def weight_name(self):
        return f"{self.path}.weight"

    def chunks(self):
        for index, start in enumerate(range(0, self.rows, self.chunk_rows)):
            yield f"{self.path}.chunks.{index}.weight", slice(start, min(start + self.chunk_rows, self.rows))


def read_chunked_config(config):
    """Read the versioned shard count and layout before opening any model shards."""
    record = config.get("chunked_embedding")
    if "world_size" in config or not isinstance(record, dict) or record.get("version") != 1:
        raise ValueError("Unsupported chunked embedding checkpoint format")
    world_size = record.get("world_size")
    if type(world_size) is not int or world_size < 1:
        raise ValueError("Invalid chunked embedding world size")
    fields = {k: v for k, v in record.items() if k not in ("version", "world_size")}
    return world_size, EmbeddingLayout(**fields)


def validate_embedding_resume(config, layout, world_size):
    """Optimizer parameter IDs depend on the original row partition and world size."""
    if read_chunked_config(config) != (world_size, layout):
        raise ValueError("Resuming a chunked embedding requires the same layout and world size")


def merge_embedding_stream(items, layout, *, dtype=None, rename=None):
    """Copy each gathered chunk directly into its final CPU rows before advancing.

    Only the writer consumes this wrapper. Other ranks still drain the original
    collective stream. At most one complete table is allocated on the writer.
    """

    def exported(name):
        return rename(name) if rename else name

    target = exported(layout.weight_name)
    pending = {exported(key): rows for key, rows in layout.chunks()}
    if len(pending) != (layout.rows + layout.chunk_rows - 1) // layout.chunk_rows or target in pending:
        raise ValueError("Ambiguous chunked embedding export names")
    expected = set(pending)
    weight = None
    for name, tensor in items:
        if name == target or name in expected and name not in pending:
            raise ValueError(f"Duplicate embedding weight: {name}")
        if name not in pending:
            if name.startswith(f"{layout.path}.chunks."):
                raise ValueError(f"Unexpected embedding chunk: {name}")
            yield name, tensor
            continue
        rows = pending.pop(name)
        if tensor.shape != (rows.stop - rows.start, layout.dim):
            raise ValueError(f"Incorrect embedding chunk shape for {name}: {tuple(tensor.shape)}")
        if weight is None:
            weight = torch.empty((layout.rows, layout.dim), device="cpu", dtype=dtype or tensor.dtype)
        weight[rows].copy_(tensor.detach())
        if not pending:
            yield target, weight
            weight = None  # Release before requesting the next collective. Keep checking for duplicates.
    if pending:
        raise ValueError(f"Missing embedding chunks: {sorted(pending)}")


def merge_embedding_state_dict(state_dict, layout=None):
    """Restore the original key after the offline merger has resolved DTensor shards."""
    if layout is None:
        return state_dict
    return dict(merge_embedding_stream(state_dict.items(), layout))
