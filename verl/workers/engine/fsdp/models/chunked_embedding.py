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

"""Trainable row chunks for an untied, dense embedding under eager FSDP2."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class _Chunk(nn.Module):
    """Own its FSDP boundary without matching the engine's generic nn.Embedding wrap policy."""

    def __init__(self, weight, padding_idx):
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.padding_idx = padding_idx

    def forward(self, ids, edge):
        rows = F.embedding(ids.to(self.weight.device), self.weight, self.padding_idx)
        # Integer IDs cannot carry an FSDP input-gradient hook. A differentiable
        # zero-row input gives each child its own post-backward boundary. It adds
        # no lookup IDs or trainable parameters and works even for an empty hit set.
        return torch.cat((rows, edge.to(rows)), 0) if edge is not None else rows


class ChunkedEmbedding(nn.Module):
    """Partition before optimizer construction. The caller owns the table selection.

    Only for a plain, untied FP32 embedding whose consumers call it for lookup.
    The byte limit applies to one FP32 parameter chunk, excluding other tensors.
    All ranks must execute the same lookup calls. All rows still participate in
    collectives, including on ranks with no hits for a particular chunk.
    """

    def __init__(self, table: nn.Embedding, max_chunk_bytes: int):
        super().__init__()
        if type(table) is not nn.Embedding or table.max_norm is not None or table.sparse or table.scale_grad_by_freq:
            raise ValueError("Expected a dense nn.Embedding without normalization or frequency scaling")
        if table.weight.dtype != torch.float32 or not table.weight.requires_grad:
            raise ValueError("Expected trainable FP32 embedding weights")
        self.num_embeddings, self.embedding_dim = table.weight.shape
        if self.num_embeddings < 1 or self.embedding_dim < 1:
            raise ValueError("Expected a nonempty table")
        row_bytes = self.embedding_dim * table.weight.element_size()
        if not isinstance(max_chunk_bytes, int) or max_chunk_bytes < row_bytes:
            raise ValueError("The chunk budget must fit at least one row")
        self.chunk_rows = max_chunk_bytes // row_bytes
        self.chunks = nn.ModuleList()
        for start in range(0, self.num_embeddings, self.chunk_rows):
            end = min(start + self.chunk_rows, self.num_embeddings)
            pad = table.padding_idx
            pad = pad - start if pad is not None and start <= pad < end else None
            weight = table.weight[start:end].detach().clone()
            self.chunks.append(_Chunk(weight, pad))
        self._sharded = False

    def shard_children(self, *, mesh, **options):
        """Call once, before fully_shard on this module or its ancestors."""
        from torch.distributed.fsdp import FSDPModule, fully_shard

        if not hasattr(FSDPModule, "set_unshard_in_backward"):
            raise RuntimeError("Embedding chunks require FSDPModule.set_unshard_in_backward")
        if self._sharded or mesh.ndim != 1 or options.get("reshard_after_forward", True) is not True:
            raise ValueError("Expected unwrapped chunks, a 1D mesh and reshard_after_forward=True")
        options["reshard_after_forward"] = True
        for chunk in self.chunks:
            fully_shard(chunk, mesh=mesh, **options)
            # Embedding backward only needs indices and the table dimensions.
            chunk.set_unshard_in_backward(False)
        self._sharded = True

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("Embedding indices must be int32 or int64")
        flat = ids.reshape(-1).long()
        if ((flat < 0) | (flat >= self.num_embeddings)).any():
            raise IndexError("Embedding index outside table")
        groups = flat // self.chunk_rows
        order = groups.argsort(stable=True)
        grouped_ids = flat[order]
        boundaries = torch.arange(len(self.chunks) + 1, device=ids.device)
        offsets = torch.searchsorted(groups[order], boundaries).tolist()
        edge = None
        if self._sharded and torch.is_grad_enabled():
            edge = torch.empty((0, self.embedding_dim), device=ids.device, requires_grad=True)
        rows = torch.cat(
            [
                chunk(grouped_ids[offsets[i] : offsets[i + 1]] - i * self.chunk_rows, edge)
                for i, chunk in enumerate(self.chunks)
            ]
        )
        inverse = torch.empty_like(order)
        inverse.scatter_(0, order, torch.arange(order.numel(), device=ids.device))
        return rows[inverse.to(rows.device).reshape(ids.shape)]


@dataclass(frozen=True)
class _WeightLocation:
    device: torch.device


class _NGramEmbedding(ChunkedEmbedding):
    @property
    def weight(self) -> _WeightLocation:
        # The Transformers n-gram lookup only reads weight.device to place IDs.
        # Do not expose one chunk as though it were the full parameter.
        return _WeightLocation(self.chunks[0].weight.device)


def _ple_decoder(model: nn.Module, path: str):
    suffix = ".ple.ple_embedding.ngram_embedding"
    if not path.endswith(suffix) or getattr(model.config, "model_type", None) != "qwen4_moe_text":
        return None

    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeForCausalLM,
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextNGramEmbedding,
    )

    decoder = model.get_submodule(path.removesuffix(suffix))
    if (
        type(model) is Qwen4MoeForCausalLM
        and type(decoder) is Qwen4MoeTextDecoderLayer
        and type(decoder.ple.ple_embedding) is Qwen4MoeTextNGramEmbedding
    ):
        return decoder
    return None


def replace_input_embedding(model: nn.Module, path: str, max_chunk_bytes: int) -> ChunkedEmbedding:
    """Replace exactly one user-selected, lookup-only table before sharding."""
    table = model.get_submodule(path)
    decoder = _ple_decoder(model, path)
    if type(table) is not nn.Embedding or (decoder is None and table is not model.get_input_embeddings()):
        raise ValueError("Select a plain input embedding or a supported PLE n-gram table")
    if getattr(model.config, "tie_word_embeddings", False):
        raise ValueError("Embedding chunks require untied weights")
    for name, param in model.named_parameters(remove_duplicate=False):
        if name == f"{path}.weight":
            continue
        if param is table.weight or (
            not table.weight.is_meta
            and param.device == table.weight.device
            and param.untyped_storage().data_ptr() == table.weight.untyped_storage().data_ptr()
        ):
            raise ValueError("Embedding chunks cannot replace shared weights")
    cls = ChunkedEmbedding if decoder is None else _NGramEmbedding
    replacement = cls(table, max_chunk_bytes).train(table.training)
    if decoder is not None:
        # Replaying the parent also replays every child all-gather. Keep other
        # decoder layers' activation checkpointing settings unchanged.
        decoder.gradient_checkpointing = False
    model.set_submodule(path, replacement)
    return replacement
