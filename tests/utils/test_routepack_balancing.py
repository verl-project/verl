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

from statistics import median
from time import perf_counter

import numpy as np
import pytest
import torch

from verl.utils.tensor.seqlen_balancing import (
    get_seqlen_balanced_partitions,
    get_window_balanced_layout,
    karmarkar_karp,
    log_edp_unbalance,
)


@pytest.mark.parametrize("equal_size", [False, True])
def test_default_matches_kk(equal_size):
    for seed in range(50):
        rng = np.random.default_rng(seed)
        k = int(rng.integers(1, 17))
        n = k * int(rng.integers(1, 10)) + (0 if equal_size else int(rng.integers(k)))
        lengths = rng.integers(1, 8193, n).tolist()
        expected = [sorted(p) for p in karmarkar_karp(lengths, k, equal_size)]
        assert get_seqlen_balanced_partitions(lengths, k, equal_size) == expected
        assert get_seqlen_balanced_partitions(lengths, k, equal_size, expert_loads=None) == expected


@pytest.mark.parametrize("n,k,e", [(128, 8, 8), (512, 16, 16), (512, 16, 32)])
@pytest.mark.parametrize("equal_size", [True, False])
def test_domain_skew(n, k, e, equal_size):
    # Each domain has its own hot rank, overlapping Zipf tails and a length bias.
    rng = np.random.default_rng(0)
    domains = rng.integers(e, size=n)
    lengths = rng.integers(256, 1537, n) + domains * 128
    probs = np.arange(1, e + 1, dtype=float) ** -2
    probs /= probs.sum()
    loads = np.array([rng.multinomial(t, np.roll(probs, r)) for t, r in zip(lengths, domains, strict=True)])
    args = lengths.tolist(), k, equal_size
    before = get_seqlen_balanced_partitions(*args)
    after = get_seqlen_balanced_partitions(*args, expert_loads=loads)

    def measure(parts):
        dense = np.array([lengths[p].sum() for p in parts])
        peak = np.array([loads[p].sum(axis=0).max() for p in parts])
        joint = (dense / dense.mean() + peak / (loads.sum(axis=0).max() / k)) / 2
        return peak.max(), joint.max(), dense.max() / dense.mean()

    peak, joint, _ = measure(before)
    new_peak, new_joint, dense_ratio = measure(after)
    assert new_peak <= 0.8 * peak
    assert new_joint < joint
    assert dense_ratio < 1.05
    if n == 512:
        times = []
        for _ in range(5):
            start = perf_counter()
            repeated = get_seqlen_balanced_partitions(*args, expert_loads=loads)
            times.append(perf_counter() - start)
            assert repeated == after
        assert median(times) < 0.05


@pytest.mark.parametrize("n,k,equal_size", [(9, 1, True), (9, 9, False), (12, 3, True), (13, 4, False)])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("value", [0, 1])
def test_replay_invariants(n, k, equal_size, alpha, value):
    x = torch.full((n, 4), float(value), dtype=torch.bfloat16, requires_grad=True)
    parts = get_seqlen_balanced_partitions([0] * n, k, equal_size, expert_loads=x, edp_alpha=alpha)
    assert len(parts) == k
    assert all(p and p == sorted(p) for p in parts)
    assert sorted(i for p in parts for i in p) == list(range(n))
    if equal_size:
        assert all(len(p) == n // k for p in parts)
    assert parts == get_seqlen_balanced_partitions([0] * n, k, equal_size, expert_loads=x.tolist(), edp_alpha=alpha)


def test_alpha_endpoints_and_dense_override():
    lengths = [1, 1, 1, 1]
    loads = [[9, 0], [0, 1], [8, 0], [0, 2]]
    dense = [10, 9, 1, 2]
    kwargs = dict(expert_loads=loads, dense_weights=dense)
    dense_only = get_seqlen_balanced_partitions(lengths, 2, True, **kwargs, edp_alpha=0)
    ep_only = get_seqlen_balanced_partitions(lengths, 2, True, **kwargs, edp_alpha=1)
    assert [sum(dense[i] for i in p) for p in dense_only] == [11, 11]
    assert max(np.sum(np.array(loads)[p], axis=0).max() for p in ep_only) == 9
    assert ep_only == get_seqlen_balanced_partitions(lengths, 2, True, expert_loads=loads, edp_alpha=1)


@pytest.mark.parametrize("loads", [[], [1, 2], [[1]], [[], []], [[1], [1, 2]], [[-1], [1]], [[np.nan], [np.inf]]])
def test_invalid_replay(loads):
    with pytest.raises(ValueError):
        get_seqlen_balanced_partitions([1, 2], 2, True, expert_loads=loads)


@pytest.mark.parametrize(
    "dense,alpha", [([1], 0.5), ([1, -2], 0.5), ([1, np.inf], 0.5), (None, -0.1), (None, 1.1), (None, np.nan)]
)
def test_invalid_costs(dense, alpha):
    with pytest.raises(ValueError):
        get_seqlen_balanced_partitions([1, 2], 2, True, expert_loads=[[1], [2]], dense_weights=dense, edp_alpha=alpha)


def test_invalid_partition_count():
    for k in (0, 2):
        with pytest.raises(ValueError):
            get_seqlen_balanced_partitions([1, 1, 1], k, True, expert_loads=[[1]] * 3)


def test_edp_metrics():
    loads = [[6, 0], [4, 0], [0, 2], [0, 4]]
    parts = [[0, 1], [2, 3]]
    metrics = log_edp_unbalance([1, 1, 3, 3], loads, parts, "before")
    assert metrics == pytest.approx(
        {
            "before/dense_peak_to_mean": 1.5,
            "before/ep_peak": 10,
            "before/ep_peak_to_mean": 2.5,
            "before/joint_makespan": 1.35,
        }
    )
    zeros = log_edp_unbalance([0] * 4, [[0]] * 4, parts)
    assert zeros["edp/ep_peak_to_mean"] == zeros["edp/dense_peak_to_mean"] == 1
    assert zeros["edp/joint_makespan"] == zeros["edp/ep_peak"] == 0
    with pytest.raises(ValueError):
        log_edp_unbalance([1] * 4, loads, [[0, 1], [1, 2]])


def test_window_groups_follow_global_replay_rows():
    windows = [[6, 7, 2, 3, 0, 1, 4, 5], [8, 9, 10, 11]]
    loads = np.zeros((12, 2))
    loads[[1, 3, 9], 0] = 10
    loads[[5, 7, 11], 1] = 10
    layout = get_window_balanced_layout([1] * 12, windows, 2, group_size=2, expert_loads=loads)
    for window, shards in zip(windows, layout, strict=True):
        assert sorted(shards[0] + shards[1]) == sorted(window)
        for shard in shards:
            assert all(i % 2 == 0 and j == i + 1 for i, j in zip(shard[::2], shard[1::2], strict=True))
            assert loads[shard].sum(axis=0).max() == 10
