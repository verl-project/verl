# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch reference for Kimi K3.1's non-quantized, NoPE DSA indexer."""

import torch
from torch import nn
from torch.nn import functional as F


class KimiK31Indexer(nn.Module):
    """Checkpoint-compatible indexer; discrete Top-K has no policy gradient."""

    def __init__(self, config):
        super().__init__()
        dsa = config.dsa_config
        if dsa.get("index_rope_dim", 0) != 0 or dsa.get("indexer_use_fp8", False):
            raise ValueError("The BF16 training adapter requires NoPE, non-FP8 indexer projections")
        if dsa.get("index_k_norm_type", "layernorm") != "layernorm":
            raise ValueError("Kimi K3.1 requires LayerNorm on indexer keys")
        self.num_heads = dsa["index_num_heads"]
        self.head_dim = dsa["index_head_dim"]
        self.topk = dsa["index_topk"]
        self.wq_b = nn.Linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.weights_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states, query_latent, visible):
        """Return selected causal keys as a boolean [batch, query, key] mask."""
        queries = self.wq_b(query_latent).unflatten(-1, (self.num_heads, self.head_dim))
        raw_keys = self.wk(hidden_states)
        keys = F.layer_norm(
            raw_keys.float(),
            (self.head_dim,),
            self.k_norm.weight.float(),
            self.k_norm.bias.float(),
            self.k_norm.eps,
        ).to(raw_keys.dtype)
        weights = self.weights_proj(hidden_states).float() * (self.num_heads * self.head_dim) ** -0.5
        selected = torch.zeros_like(visible)
        # Chunk only the query axis: all causal keys participate in every Top-K.
        query_chunk_size = 64
        for start in range(0, hidden_states.shape[1], query_chunk_size):
            end = start + query_chunk_size
            scores = torch.einsum("bqhd,bkd->bqhk", queries[:, start:end].float(), keys.float())
            scores = (scores.relu() * weights[:, start:end, :, None]).sum(-2)
            scores = scores.masked_fill(~visible[:, start:end], float("-inf"))
            indices = scores.topk(min(self.topk, keys.shape[1]), dim=-1).indices
            selected[:, start:end].scatter_(-1, indices, True)
        return selected & visible
