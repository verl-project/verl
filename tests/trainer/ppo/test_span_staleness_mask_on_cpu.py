# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""CPU unit tests for build_token_weight_versions and compute_span_staleness_mask."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from verl.trainer.ppo.rollout_corr_helper import (
    build_token_weight_versions,
    compute_span_staleness_mask,
)


def test_build_token_weight_versions_basic_and_edge_cases():
    """build_token_weight_versions handles multi-span rows, step 0, None, clipping, and numpy object arrays."""
    spans = np.empty(4, dtype=object)
    spans[:] = [
        [(0, 2, 0), (2, 5, 2)],
        [(1, 3, 4), (4, 10, 6)],  # end exceeds response_length=6
        None,
        [(-2, 2, 1), (4, 3, 9)],  # negative start clamped to 0; inverted span ignored
    ]

    versions = build_token_weight_versions(spans, response_length=6)

    assert versions.shape == (4, 6)
    assert versions.dtype == torch.int64
    assert versions[0].tolist() == [0, 0, 2, 2, 2, -1]
    assert versions[1].tolist() == [-1, 4, 4, -1, 6, 6]
    assert versions[2].tolist() == [-1, -1, -1, -1, -1, -1]
    assert versions[3].tolist() == [1, 1, -1, -1, -1, -1]


def test_build_token_weight_versions_empty_and_validation():
    """Empty batches or zero response length return empty int64 tensors; negative length raises."""
    assert build_token_weight_versions([], response_length=4).shape == (0, 4)
    assert build_token_weight_versions([[(0, 2, 1)]], response_length=0).shape == (1, 0)
    with pytest.raises(ValueError, match="response_length"):
        build_token_weight_versions([], response_length=-1)


@pytest.mark.parametrize("dtype", [torch.bool, torch.int64, torch.float32, torch.bfloat16])
def test_compute_span_staleness_mask_selective_prefix_masking_and_dtype_preservation(dtype):
    """Stale prefix tokens are masked while fresh suffix tokens on the same sequence are preserved."""
    response_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 0],  # 2 stale tokens (v=1) + 3 fresh tokens (v=4), 1 pad
            [1, 1, 0, 1, 1, 1],  # 2 fresh assistant tokens (v=3), 1 tool token (mask=0), 3 fresh tokens (v=5)
        ],
        dtype=dtype,
    )
    versions = build_token_weight_versions(
        [
            [(0, 2, 1), (2, 5, 4)],
            [(0, 2, 3), (3, 6, 5)],
        ],
        response_length=6,
    )

    filtered, metrics = compute_span_staleness_mask(
        response_mask=response_mask,
        token_weight_versions=versions,
        current_step=5,
        max_token_staleness=2,
    )

    assert filtered.dtype == dtype
    expected = torch.tensor(
        [
            [0, 0, 1, 1, 1, 0],
            [1, 1, 0, 1, 1, 1],
        ],
        dtype=dtype,
    )
    torch.testing.assert_close(filtered, expected)
    assert metrics["rollout_corr/span_staleness_masked_token_fraction"] == pytest.approx(2.0 / 10.0)
    assert metrics["rollout_corr/span_staleness_kept_token_fraction"] == pytest.approx(8.0 / 10.0)
    assert metrics["rollout_corr/span_staleness_versioned_token_fraction"] == pytest.approx(1.0)
    assert metrics["rollout_corr/span_staleness_seq_masked_fraction"] == pytest.approx(0.5)
    # Staleness values across the 10 valid tokens: [4, 4, 1, 1, 1, 2, 2, 0, 0, 0] -> sum=15, mean=1.5, max=4.0
    assert metrics["rollout_corr/span_staleness_mean"] == pytest.approx(1.5)
    assert metrics["rollout_corr/span_staleness_max"] == pytest.approx(4.0)


def test_compute_span_staleness_mask_zero_budget_step_zero_and_future_versions():
    """max_token_staleness=0 keeps step 0 == current_step and versions ahead of current_step, masking older tokens."""
    response_mask = torch.tensor([[1, 1, 1]], dtype=torch.float32)
    versions = torch.tensor([[0, 1, 2]], dtype=torch.int64)

    filtered, metrics = compute_span_staleness_mask(
        response_mask=response_mask,
        token_weight_versions=versions,
        current_step=1,
        max_token_staleness=0,
    )

    assert filtered.tolist() == [[0.0, 1.0, 1.0]]
    assert metrics["rollout_corr/span_staleness_masked_token_fraction"] == pytest.approx(1.0 / 3.0)
    # Staleness for versions [0, 1, 2] at current_step=1 is [1, 0, 0].
    assert metrics["rollout_corr/span_staleness_mean"] == pytest.approx(1.0 / 3.0)
    assert metrics["rollout_corr/span_staleness_max"] == pytest.approx(1.0)


def test_compute_span_staleness_mask_missing_version_policy():
    """Unversioned tokens (-1) are kept by default and masked when mask_missing_versions=True."""
    response_mask = torch.tensor([[1, 1, 1, 1]], dtype=torch.int64)
    versions = torch.tensor([[-1, -1, 2, 5]], dtype=torch.int64)

    kept_default, metrics_default = compute_span_staleness_mask(
        response_mask=response_mask,
        token_weight_versions=versions,
        current_step=5,
        max_token_staleness=1,
        mask_missing_versions=False,
    )
    assert kept_default.tolist() == [[1, 1, 0, 1]]
    assert metrics_default["rollout_corr/span_staleness_versioned_token_fraction"] == pytest.approx(0.5)
    assert metrics_default["rollout_corr/span_staleness_masked_token_fraction"] == pytest.approx(0.25)

    masked_missing, metrics_missing = compute_span_staleness_mask(
        response_mask=response_mask,
        token_weight_versions=versions,
        current_step=5,
        max_token_staleness=1,
        mask_missing_versions=True,
    )
    assert masked_missing.tolist() == [[0, 0, 0, 1]]
    assert metrics_missing["rollout_corr/span_staleness_masked_token_fraction"] == pytest.approx(0.75)


def test_compute_span_staleness_mask_empty_rows_and_all_zero_mask():
    """Empty rows do not dilute seq_masked_fraction, and all-zero masks produce finite zero metrics."""
    response_mask = torch.tensor(
        [
            [1, 1, 1, 1],
            [0, 0, 0, 0],  # padded empty row
            [0, 0, 0, 0],  # padded empty row
        ],
        dtype=torch.float32,
    )
    versions = torch.tensor(
        [
            [0, 0, 5, 5],
            [-1, -1, -1, -1],
            [0, 0, 0, 0],
        ],
        dtype=torch.int64,
    )

    filtered, metrics = compute_span_staleness_mask(
        response_mask=response_mask,
        token_weight_versions=versions,
        current_step=5,
        max_token_staleness=1,
    )
    assert filtered.tolist() == [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    # Only the 1 valid row is counted in sequence-level fraction.
    assert metrics["rollout_corr/span_staleness_seq_masked_fraction"] == pytest.approx(1.0)

    all_zero = torch.zeros((2, 4), dtype=torch.float32)
    filtered_zero, metrics_zero = compute_span_staleness_mask(
        response_mask=all_zero,
        token_weight_versions=torch.full((2, 4), -1, dtype=torch.int64),
        current_step=3,
        max_token_staleness=1,
    )
    assert torch.count_nonzero(filtered_zero) == 0
    assert all(v == 0.0 for v in metrics_zero.values())


def test_compute_span_staleness_mask_validation():
    """Negative max_token_staleness or mismatched shapes raise ValueError."""
    mask = torch.ones((2, 4), dtype=torch.float32)
    versions = torch.zeros((2, 4), dtype=torch.int64)

    with pytest.raises(ValueError, match="max_token_staleness"):
        compute_span_staleness_mask(mask, versions, current_step=2, max_token_staleness=-1)

    with pytest.raises(ValueError, match="shape"):
        compute_span_staleness_mask(mask, torch.zeros((2, 3), dtype=torch.int64), current_step=2, max_token_staleness=1)
