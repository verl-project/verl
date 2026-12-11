# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Align executed K3.1 route rows after multimodal expansion."""

import torch


def align_kimi_full_model_routes(routes, weights, source_mask, model_mask):
    """Keep IDs, weights and the replay mask aligned across padding and image rows."""
    if routes.ndim != 4 or model_mask.ndim != 2 or routes.shape[0] != model_mask.shape[0]:
        raise ValueError("Kimi R3 requires [batch, rows, layers, topk] routes and a 2-D model mask")
    if weights is None or weights.shape != routes.shape:
        raise ValueError("Kimi R3 IDs and weights must share one row layout")
    valid = model_mask.bool()
    source_mask = (
        torch.ones(routes.shape[:2], dtype=torch.bool, device=routes.device)
        if source_mask is None
        else source_mask.bool()
    )
    if source_mask.shape != routes.shape[:2]:
        raise ValueError("Kimi R3 IDs, weights and source mask must share one row layout")
    counts = source_mask.sum(dim=1)
    expected = valid.sum(dim=1) - 1
    if not torch.equal(counts, expected):
        raise ValueError(
            "Kimi R3 executed causal row count differs after image expansion: "
            f"captured={counts.tolist()}, expected={expected.tolist()}"
        )
    # Route transport right-pads each sample. Interior holes cannot be replayed.
    prefix_mask = torch.arange(routes.shape[1], device=routes.device)[None, :] < counts[:, None]
    if not torch.equal(source_mask, prefix_mask):
        raise ValueError("Kimi R3 source routes must form a contiguous valid prefix")
    ordinal = valid.long().cumsum(dim=1) - 1
    replay = valid & (ordinal < counts[:, None])
    if routes.shape[1] == 0:
        shape = (*model_mask.shape, *routes.shape[2:])
        return routes.new_zeros(shape), weights.new_zeros(shape), replay
    indices = ordinal.clamp(min=0, max=routes.shape[1] - 1)
    indices = indices[:, :, None, None].expand(-1, -1, routes.shape[2], routes.shape[3])
    mask = replay[:, :, None, None]
    return routes.gather(1, indices).masked_fill(~mask, 0), weights.gather(1, indices).masked_fill(~mask, 0), replay
