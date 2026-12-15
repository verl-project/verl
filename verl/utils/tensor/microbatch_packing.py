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

"""Controller-side micro-batch row compaction and sync-domain workload balancing.

Combines the engine-to-controller packing contract (``PackingSpec``) with a fast
length-only 2D planner (``plan_microbatch_pack``) that:

1. Tries increasing synchronized row counts via LPT/BFD/FFD without forcing equal
   trajectory counts per DP rank. These heuristics do not guarantee an optimum.
2. Groups iso-cost cells into lockstep rows per synchronization domain (``sync_domains``) and
   balances cumulative domain load.
3. Applies iterative intra-row rebalancing, cross-domain row swaps, cumulative DP-slot
   equalization, and allocator/pipeline-friendly row ordering.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from verl.utils.tensor.seqlen_balancing import align_token_budget, calculate_workload, ceildiv, roundup_divisible

_SCORE_EPS = 1e-9

# Shared wire-protocol keys between controller-side prepacking and worker-side admission.
PREPACKED_SIZES_KEY = "prepacked_micro_batch_sizes"
LOCAL_PREPACKED_SIZES_KEY = "local_prepacked_micro_batch_sizes"
PREPACKED_GLOBAL_TOKEN_NUMS_KEY = "prepacked_global_token_nums"


@dataclass(frozen=True)
class PackingSpec:
    """Packing contract published by a training engine for inference or update execution.

    ``max_token_len`` already includes the worker's packing SP multiplier; ``None`` leaves
    partitioning to the worker's standard dynamic-batch splitter.
    """

    max_token_len: int | None = None
    sp_size: int = 1
    pp_size: int = 1
    num_batches_divided_by: int = 1
    min_num_micro_batch: int = 1
    sequence_length_alignment: int = 1
    batch_length_alignment: int = 1

    @property
    def can_pack(self) -> bool:
        return all(
            type(n) is int and n > 0
            for n in (
                self.max_token_len,
                self.sp_size,
                self.pp_size,
                self.num_batches_divided_by,
                self.min_num_micro_batch,
                self.sequence_length_alignment,
                self.batch_length_alignment,
            )
        )

    def is_valid_num_rows(self, rows: int) -> bool:
        return (
            type(rows) is int and rows >= max(1, self.min_num_micro_batch) and rows % self.num_batches_divided_by == 0
        )

    def validate_cells(self, cells, num_rows: int, lengths: list[int], dp_size: int) -> None:
        """Validate final cells before serializing any packed window."""
        if len(cells) != dp_size or not self.is_valid_num_rows(num_rows):
            raise ValueError("invalid number of DP ranks or execution rows")
        lengths, cap = align_token_budget(
            lengths, self.max_token_len, self.sequence_length_alignment, self.batch_length_alignment
        )
        seen = set()
        for rows in cells:
            if len(rows) != num_rows:
                raise ValueError("DP ranks have unequal execution row counts")
            for cell in rows:
                if not cell:
                    raise ValueError("empty prepacked cell")
                tokens = 0
                for i in cell:
                    if type(i) is not int or not 0 <= i < len(lengths) or i in seen:
                        raise ValueError(f"duplicate or out-of-window trajectory index {i!r}")
                    seen.add(i)
                    tokens += lengths[i]
                if tokens > cap:
                    raise ValueError(f"prepacked cell has {tokens} tokens, cap is {cap}")
        if len(seen) != len(lengths):
            raise ValueError("prepacked cells do not cover the optimizer window")


@dataclass(frozen=True)
class MicrobatchPackPlan:
    """Result of ``plan_microbatch_pack`` for one optimizer or inference window."""

    cells: list[list[list[int]]]  # [dp_size][num_rows] -> list of sample indices
    num_rows: int
    dp_size: int
    sync_domains: list[list[int]]  # equal-sized disjoint partition of range(dp_size)
    score: tuple[float, float, float]  # (max_domain_cost, sum_domain_cost, worst_row_cost)
    dense_straggler: float
    plan_ms: float

    @property
    def dp_partitions(self) -> list[list[int]]:
        """Flat ordered trajectory indices per DP rank (micro-batch contiguous)."""
        return [[idx for cell in self.cells[d] for idx in cell] for d in range(self.dp_size)]

    @property
    def dp_chunk_sizes(self) -> list[int]:
        """Number of trajectories assigned to each DP rank (supports ragged DP counts)."""
        return [sum(len(cell) for cell in self.cells[d]) for d in range(self.dp_size)]

    @property
    def micro_batch_sizes_per_dp(self) -> list[list[int]]:
        """Explicit prepacked micro-batch sizes per DP rank (length ``num_rows`` each)."""
        return [[len(cell) for cell in self.cells[d]] for d in range(self.dp_size)]


def _score_less(a: tuple[float, float, float], b: tuple[float, float, float], eps: float = _SCORE_EPS) -> bool:
    for x, y in zip(a, b, strict=True):
        if x < y - eps:
            return True
        if x > y + eps:
            return False
    return False


def _compute_normalized_costs(seqlens: Sequence[int], *, hf_config=None) -> list[float]:
    """Compute dimensionless per-sample workloads via ``calculate_workload``, normalized to ``[0, 1]``."""
    raw = calculate_workload(torch.tensor(seqlens, dtype=torch.int64), hf_config=hf_config).to(torch.float64).tolist()
    scale = max(raw, default=0.0)
    return [v / scale for v in raw] if scale > 0.0 else [0.0] * len(raw)


def _pack_fixed_cells(
    seqlens: Sequence[int],
    costs: Sequence[float],
    order: Sequence[int],
    num_cells: int,
    max_token_len: int,
    *,
    policy: str,
) -> list[list[int]] | None:
    """Deterministically pack ``N`` items into ``num_cells`` non-empty token-capped cells."""
    cells = [[order[k]] for k in range(num_cells)]
    cell_tok = [int(seqlens[order[k]]) for k in range(num_cells)]
    cell_cost = [float(costs[order[k]]) for k in range(num_cells)] if policy == "lpt" else None

    for item in order[num_cells:]:
        t_i = int(seqlens[item])
        best_k = -1
        if policy == "ffd":
            for k in range(num_cells):
                if cell_tok[k] + t_i <= max_token_len:
                    best_k = k
                    break
        elif policy == "bfd":
            best_slack = max_token_len + 1
            for k in range(num_cells):
                slack = max_token_len - (cell_tok[k] + t_i)
                if 0 <= slack < best_slack:
                    best_slack = slack
                    best_k = k
        else:  # "lpt"
            assert cell_cost is not None
            best_key: tuple[float, int, int] | None = None
            for k in range(num_cells):
                if cell_tok[k] + t_i <= max_token_len:
                    key = (cell_cost[k], cell_tok[k], k)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_k = k
        if best_k < 0:
            return None
        cells[best_k].append(item)
        cell_tok[best_k] += t_i
        if cell_cost is not None:
            cell_cost[best_k] += float(costs[item])
    return cells


def _build_sync_domain_grid(
    flat_cells: list[list[int]],
    costs: Sequence[float],
    num_rows: int,
    sync_domains: Sequence[Sequence[int]],
) -> list[list[list[int]]]:
    """Group iso-cost cells into lockstep domain rows and LPT-assign rows across equal-sized sync domains."""
    dp_size = sum(len(dom) for dom in sync_domains)
    num_domains = len(sync_domains)
    dom_size = len(sync_domains[0])
    cell_a = [sum(costs[i] for i in c) for c in flat_cells]
    ranked = sorted(range(len(flat_cells)), key=lambda k: (-cell_a[k], k))

    num_dom_rows = num_rows * num_domains
    # ``ranked`` is already descending by cell_a, so each slice's first element is its row max
    # and ``dom_rows`` is already ordered from heaviest row to lightest.
    dom_rows = [ranked[s * dom_size : (s + 1) * dom_size] for s in range(num_dom_rows)]

    dom_u = [0.0] * num_domains
    dom_assigned: list[list[int]] = [[] for _ in range(num_domains)]
    for s, row in enumerate(dom_rows):
        best_c = min((c for c in range(num_domains) if len(dom_assigned[c]) < num_rows), key=lambda c: (dom_u[c], c))
        dom_assigned[best_c].append(s)
        dom_u[best_c] += cell_a[row[0]]

    grid: list[list[list[int]]] = [[[] for _ in range(num_rows)] for _ in range(dp_size)]
    for c, dom in enumerate(sync_domains):
        for r, s in enumerate(dom_assigned[c]):
            for d, k in zip(dom, dom_rows[s], strict=True):
                grid[d][r] = list(flat_cells[k])
    return grid


class _PackGridState:
    """Mutable grid state for sync-domain balancing and row ordering."""

    def __init__(
        self,
        cells: list[list[list[int]]],
        seqlens: Sequence[int],
        costs: Sequence[float],
        sync_domains: Sequence[Sequence[int]],
        max_token_len: int,
    ) -> None:
        self.cells: list[list[list[int]]] = [[list(c) for c in dp_rows] for dp_rows in cells]
        self.seqlens = [int(x) for x in seqlens]
        self.costs = [float(x) for x in costs]
        self.sync_domains = [list(dom) for dom in sync_domains]
        self.dp_size = len(self.cells)
        self.num_rows = len(self.cells[0])
        self.num_domains = len(self.sync_domains)
        self.max_token_len = int(max_token_len)

        self.cell_tok = np.zeros((self.dp_size, self.num_rows), dtype=np.int64)
        self.cell_a = np.zeros((self.dp_size, self.num_rows), dtype=np.float64)
        for d in range(self.dp_size):
            for r in range(self.num_rows):
                idxs = self.cells[d][r]
                self.cell_tok[d, r] = sum(self.seqlens[i] for i in idxs)
                self.cell_a[d, r] = sum(self.costs[i] for i in idxs)

        self.dom_a = np.zeros((self.num_rows, self.num_domains), dtype=np.float64)
        for c, dom in enumerate(self.sync_domains):
            for r in range(self.num_rows):
                self.dom_a[r, c] = float(self.cell_a[dom, r].max())
        self.dom_u = self.dom_a.sum(axis=0).copy()

    def score(self) -> tuple[float, float, float]:
        return (float(self.dom_u.max()), float(self.dom_u.sum()), float(self.dom_a.max()))

    def intra_row_rebalance_pass(self) -> bool:
        """Relocate or swap trajectories within the same ``(row, sync_domain)`` to shrink row peak."""
        any_improved = False
        for c, dom in enumerate(self.sync_domains):
            if len(dom) <= 1:
                continue
            for r in range(self.num_rows):
                while True:
                    d_max = max(dom, key=lambda d: self.cell_a[d, r])
                    d_min = min(dom, key=lambda d: self.cell_a[d, r])
                    if d_max == d_min:
                        break
                    best_a = float(self.dom_a[r, c])
                    best_action: tuple[str, int, int] | None = None
                    other_max = max(
                        (float(self.cell_a[od, r]) for od in dom if od != d_max and od != d_min), default=0.0
                    )

                    if len(self.cells[d_max][r]) > 1:
                        for pos_i, item_i in enumerate(self.cells[d_max][r]):
                            if self.cell_tok[d_min, r] + self.seqlens[item_i] <= self.max_token_len:
                                cand = max(
                                    self.cell_a[d_max, r] - self.costs[item_i],
                                    self.cell_a[d_min, r] + self.costs[item_i],
                                    other_max,
                                )
                                if cand < best_a - _SCORE_EPS:
                                    best_a = cand
                                    best_action = ("reloc", pos_i, -1)

                    for pos_i, item_i in enumerate(self.cells[d_max][r]):
                        ti, ai = self.seqlens[item_i], self.costs[item_i]
                        for pos_j, item_j in enumerate(self.cells[d_min][r]):
                            tj, aj = self.seqlens[item_j], self.costs[item_j]
                            if ai <= aj:
                                continue
                            if (
                                self.cell_tok[d_max, r] - ti + tj <= self.max_token_len
                                and self.cell_tok[d_min, r] - tj + ti <= self.max_token_len
                            ):
                                cand = max(
                                    self.cell_a[d_max, r] - ai + aj,
                                    self.cell_a[d_min, r] - aj + ai,
                                    other_max,
                                )
                                if cand < best_a - _SCORE_EPS:
                                    best_a = cand
                                    best_action = ("swap", pos_i, pos_j)

                    if best_action is None:
                        break
                    kind, pos_i, pos_j = best_action
                    if kind == "reloc":
                        item_i = self.cells[d_max][r].pop(pos_i)
                        self.cells[d_min][r].append(item_i)
                        self.cell_tok[d_max, r] -= self.seqlens[item_i]
                        self.cell_tok[d_min, r] += self.seqlens[item_i]
                        self.cell_a[d_max, r] -= self.costs[item_i]
                        self.cell_a[d_min, r] += self.costs[item_i]
                    else:
                        item_i = self.cells[d_max][r][pos_i]
                        item_j = self.cells[d_min][r][pos_j]
                        self.cells[d_max][r][pos_i] = item_j
                        self.cells[d_min][r][pos_j] = item_i
                        dt = self.seqlens[item_j] - self.seqlens[item_i]
                        da = self.costs[item_j] - self.costs[item_i]
                        self.cell_tok[d_max, r] += dt
                        self.cell_tok[d_min, r] -= dt
                        self.cell_a[d_max, r] += da
                        self.cell_a[d_min, r] -= da
                    self.dom_a[r, c] = best_a
                    self.dom_u[c] = float(self.dom_a[:, c].sum())
                    any_improved = True
        return any_improved

    def cross_domain_row_swap_pass(self) -> bool:
        """Swap matched domain rows between the bottleneck domain and lighter domains."""
        if self.num_domains <= 1:
            return False
        any_improved = False
        for _ in range(self.num_rows * self.num_domains):
            c_max = int(np.argmax(self.dom_u))
            best_max_u = float(self.dom_u[c_max])
            best_swap: tuple[int, int, int] | None = None

            for r1 in range(self.num_rows):
                a1 = float(self.dom_a[r1, c_max])
                for c2 in range(self.num_domains):
                    if c2 == c_max:
                        continue
                    other_max = max(
                        (float(self.dom_u[c]) for c in range(self.num_domains) if c != c_max and c != c2),
                        default=0.0,
                    )
                    for r2 in range(self.num_rows):
                        a2 = float(self.dom_a[r2, c2])
                        if a1 <= a2 + _SCORE_EPS:
                            continue
                        cand_max = max(
                            float(self.dom_u[c_max]) - a1 + a2,
                            float(self.dom_u[c2]) - a2 + a1,
                            other_max,
                        )
                        if cand_max < best_max_u - _SCORE_EPS:
                            best_max_u = cand_max
                            best_swap = (r1, c2, r2)

            if best_swap is None:
                break
            r1, c2, r2 = best_swap
            for d1, d2 in zip(self.sync_domains[c_max], self.sync_domains[c2], strict=True):
                self.cells[d1][r1], self.cells[d2][r2] = self.cells[d2][r2], self.cells[d1][r1]
                self.cell_tok[d1, r1], self.cell_tok[d2, r2] = self.cell_tok[d2, r2], self.cell_tok[d1, r1]
                self.cell_a[d1, r1], self.cell_a[d2, r2] = self.cell_a[d2, r2], self.cell_a[d1, r1]
            self.dom_a[r1, c_max], self.dom_a[r2, c2] = self.dom_a[r2, c2], self.dom_a[r1, c_max]
            self.dom_u[c_max] = float(self.dom_a[:, c_max].sum())
            self.dom_u[c2] = float(self.dom_a[:, c2].sum())
            any_improved = True
        return any_improved

    def balance_cumulative_dp_slots(self) -> None:
        """Permute cells within each ``(row, sync_domain)`` to equalize cumulative per-DP load."""
        for dom in self.sync_domains:
            m = len(dom)
            if m <= 1:
                continue
            cum_a = [0.0] * m
            for r in range(self.num_rows):
                old_cells = [self.cells[d][r] for d in dom]
                old_tok = [int(self.cell_tok[d, r]) for d in dom]
                old_a = [float(self.cell_a[d, r]) for d in dom]
                cell_desc = sorted(range(m), key=lambda k: (-old_a[k], k))
                dp_asc = sorted(range(m), key=lambda j: (cum_a[j], j))
                for src_k, dst_j in zip(cell_desc, dp_asc, strict=True):
                    dst_d = dom[dst_j]
                    self.cells[dst_d][r] = old_cells[src_k]
                    self.cell_tok[dst_d, r] = old_tok[src_k]
                    self.cell_a[dst_d, r] = old_a[src_k]
                    cum_a[dst_j] += old_a[src_k]

    def reorder_rows(self, mode: str = "largest_first") -> None:
        """Order rows per sync domain (``largest_first``) or globally (``small_big_small``)."""
        if self.num_rows <= 1 or mode == "none":
            return
        if mode == "largest_first":
            for c, dom in enumerate(self.sync_domains):
                row_keys = [
                    (-int(self.cell_tok[dom, r].max()), -float(self.dom_a[r, c]), r) for r in range(self.num_rows)
                ]
                order = [k[2] for k in sorted(row_keys)]
                for d in dom:
                    self.cells[d] = [self.cells[d][r] for r in order]
                    self.cell_tok[d] = self.cell_tok[d, order]
                    self.cell_a[d] = self.cell_a[d, order]
                self.dom_a[:, c] = self.dom_a[order, c]
            return

        if self.num_rows <= 2:
            return
        row_peaks = self.dom_a.max(axis=1).tolist()
        desc = sorted(range(self.num_rows), key=lambda r: (-row_peaks[r], r))
        order = desc[::2][::-1] + desc[1::2]
        for d in range(self.dp_size):
            self.cells[d] = [self.cells[d][r] for r in order]
        self.cell_tok = self.cell_tok[:, order]
        self.cell_a = self.cell_a[:, order]
        self.dom_a = self.dom_a[order]

    def summary_straggler(self) -> float:
        mean_dom_a = sum(float(self.cell_a[dom, :].sum()) / float(len(dom)) for dom in self.sync_domains)
        return float(self.dom_a.sum()) / mean_dom_a if mean_dom_a > 0.0 else 1.0


def plan_microbatch_pack(
    seqlen_list: Sequence[int] | torch.Tensor,
    *,
    dp_size: int | None = None,
    sync_domains: Sequence[Sequence[int]] | None = None,
    max_token_len: int,
    hf_config=None,
    pp_size: int = 1,
    num_batches_divided_by: int | None = None,
    min_num_micro_batch: int | None = None,
    balance_row_order: bool = True,
    row_order_mode: str = "auto",
    sequence_length_alignment: int = 1,
    batch_length_alignment: int = 1,
) -> MicrobatchPackPlan:
    """Return the first synchronized layout found by the packing heuristics."""
    t0 = time.perf_counter()

    if sync_domains is None:
        if type(dp_size) is not int or dp_size <= 0:
            raise ValueError("Either sync_domains or positive int dp_size must be provided")
        resolved_domains = [list(range(dp_size))]
    else:
        if not sync_domains or any(not dom for dom in sync_domains):
            raise ValueError(f"sync_domains must be non-empty lists of DP ranks, got {sync_domains}")
        if len({len(dom) for dom in sync_domains}) != 1:
            raise ValueError(f"sync_domains must have equal sizes, got {sync_domains}")
        all_dp = [d for dom in sync_domains for d in dom]
        inferred_dp = len(all_dp)
        if sorted(all_dp) != list(range(inferred_dp)):
            raise ValueError(f"sync_domains must partition range({inferred_dp}) without overlap, got {sync_domains}")
        resolved_domains = [list(dom) for dom in sync_domains]
        dp_size = inferred_dp

    seqlens = [int(x) for x in (seqlen_list.tolist() if isinstance(seqlen_list, torch.Tensor) else seqlen_list)]
    n = len(seqlens)
    if n < dp_size:
        raise ValueError(f"Window size {n} must be >= dp_size {dp_size}")
    if type(max_token_len) is not int or max_token_len <= 0:
        raise ValueError(f"max_token_len must be a positive int, got {max_token_len!r}")
    if min(seqlens) < 0:
        raise ValueError(f"seqlens must be non-negative, got min={min(seqlens)}")
    raw_seqlens = seqlens
    seqlens, max_token_len = align_token_budget(
        raw_seqlens, max_token_len, sequence_length_alignment, batch_length_alignment
    )
    if max(seqlens) > max_token_len:
        raise ValueError(f"max(seqlens)={max(seqlens)} exceeds max_token_len={max_token_len}")
    if num_batches_divided_by is not None and (type(num_batches_divided_by) is not int or num_batches_divided_by < 1):
        raise ValueError(f"invalid {num_batches_divided_by=}")
    if min_num_micro_batch is not None and (type(min_num_micro_batch) is not int or min_num_micro_batch < 0):
        raise ValueError(f"invalid {min_num_micro_batch=}")
    if row_order_mode not in ("auto", "largest_first", "small_big_small", "none"):
        raise ValueError(f"Unsupported row_order_mode={row_order_mode!r}")

    costs = _compute_normalized_costs(raw_seqlens, hf_config=hf_config)
    order = sorted(range(n), key=lambda i: (-seqlens[i], -costs[i], i))

    # Stage 1: Every sequence larger than half a cell needs a distinct cell.
    max_feasible_r = n // dp_size
    step = num_batches_divided_by or 1
    large_items = sum(2 * length > max_token_len for length in seqlens)
    min_cells = max(ceildiv(sum(seqlens), max_token_len), large_items)
    lower = max(ceildiv(min_cells, dp_size), min_num_micro_batch or 1)
    start_r = roundup_divisible(lower, step)

    candidates: list[list[list[int]]] = []
    for r_cur in range(start_r, max_feasible_r + 1, step):
        k_cells = r_cur * dp_size
        lpt_try = _pack_fixed_cells(seqlens, costs, order, k_cells, max_token_len, policy="lpt")
        bfd_try = _pack_fixed_cells(seqlens, costs, order, k_cells, max_token_len, policy="bfd")
        candidates = [c for c in (lpt_try, bfd_try) if c is not None]
        if candidates:
            break
        ffd_try = _pack_fixed_cells(seqlens, costs, order, k_cells, max_token_len, policy="ffd")
        if ffd_try is not None:
            candidates = [ffd_try]
            break
    else:
        raise ValueError(
            f"Failed to pack {n} samples into non-empty cells under max_token_len={max_token_len} "
            f"for {dp_size=} ({max_feasible_r=}, {min_num_micro_batch=}, {num_batches_divided_by=})."
        )
    num_rows = r_cur

    # Stage 2: Sync-domain iso-cost tier alignment & LPT assignment across domains
    best_state = _PackGridState(
        _build_sync_domain_grid(candidates[0], costs, num_rows, resolved_domains),
        seqlens,
        costs,
        resolved_domains,
        max_token_len,
    )
    best_score = best_state.score()
    for cell_set in candidates[1:]:
        cand_state = _PackGridState(
            _build_sync_domain_grid(cell_set, costs, num_rows, resolved_domains),
            seqlens,
            costs,
            resolved_domains,
            max_token_len,
        )
        cand_score = cand_state.score()
        if _score_less(cand_score, best_score):
            best_state = cand_state
            best_score = cand_score

    # Stage 3: Intra-row rebalance, cross-domain row swaps, DP slot balance and row order.
    best_state.intra_row_rebalance_pass()
    best_state.cross_domain_row_swap_pass()
    best_state.balance_cumulative_dp_slots()

    if balance_row_order:
        effective_mode = (
            ("small_big_small" if int(pp_size) > 1 else "largest_first") if row_order_mode == "auto" else row_order_mode
        )
        best_state.reorder_rows(mode=effective_mode)

    return MicrobatchPackPlan(
        cells=best_state.cells,
        num_rows=num_rows,
        dp_size=dp_size,
        sync_domains=resolved_domains,
        score=best_state.score(),
        dense_straggler=best_state.summary_straggler(),
        plan_ms=(time.perf_counter() - t0) * 1000.0,
    )


def log_microbatch_pack_metrics(plan: MicrobatchPackPlan, prefix: str = "microbatch_pack") -> dict[str, float]:
    """Return scalar logging metrics summarizing a ``MicrobatchPackPlan``."""
    return {
        f"{prefix}/num_rows": float(plan.num_rows),
        f"{prefix}/dense_straggler": float(plan.dense_straggler),
        f"{prefix}/plan_ms": float(plan.plan_ms),
    }
