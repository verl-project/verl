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

"""CPU execution plans using the same KK partitions as the legacy splitter."""

from dataclasses import asdict, dataclass
from itertools import chain

import torch
from tensordict import TensorDict

DISPATCH_PLAN_KEY = "driver_batch_plan"
MINI_PLAN_KEY = "driver_mini_batch_plan"
MICRO_PLAN_KEY = "driver_micro_batch_plan"


@dataclass(frozen=True)
class BatchPlanSpec:
    """Batching constraints published by a worker, independently of its engine API."""

    use_dynamic_bsz: bool = True
    max_token_len: int | None = None
    micro_batch_size: int | None = None
    num_batches_divided_by: int | None = None
    sequence_length_alignment: int = 1
    batch_length_alignment: int = 1
    force_group_size: int = 1


def plan_micro_batches(
    lengths_by_rank: list[list[int]], spec: BatchPlanSpec, *, hf_config=None
) -> list[list[list[int]]]:
    """Apply local KK with a common micro count and the legacy hard token limit."""
    # Lazy import avoids the protocol -> batch_plan -> seqlen_balancing -> protocol cycle.
    from verl.utils.tensor.seqlen_balancing import (
        calculate_workload,
        ceildiv,
        get_seqlen_balanced_partitions,
        roundup_divisible,
    )

    group_size = spec.force_group_size
    if group_size <= 0 or spec.sequence_length_alignment <= 0 or spec.batch_length_alignment <= 0:
        raise ValueError("Group size and token alignments must be positive")
    if not lengths_by_rank or any(not lengths or len(lengths) % group_size for lengths in lengths_by_rank):
        raise ValueError("Every DP mini-batch must contain a positive integral number of forced groups")
    if not spec.use_dynamic_bsz:
        size = (spec.micro_batch_size or 0) * group_size
        if size <= 0 or any(len(lengths) % size for lengths in lengths_by_rank):
            raise ValueError("Static mini-batches must be divisible by micro_batch_size * force_group_size")
        plans = [
            [list(range(start, start + size)) for start in range(0, len(lengths), size)] for lengths in lengths_by_rank
        ]
        if len({len(plan) for plan in plans}) != 1:
            raise ValueError("Static micro-batch counts must agree across DP ranks")
        if spec.num_batches_divided_by and len(plans[0]) % spec.num_batches_divided_by:
            raise ValueError("Static micro-batch count must be divisible by the virtual pipeline group size")
        return plans

    capacity = (spec.max_token_len or 0) // spec.batch_length_alignment * spec.batch_length_alignment
    if capacity <= 0:
        raise ValueError("Token capacity must accommodate batch_length_alignment")
    token_lengths, workloads = [], []
    for lengths in lengths_by_rank:
        if any(length < 0 for length in lengths):
            raise ValueError("Sequence lengths cannot be negative")
        aligned = roundup_divisible(torch.tensor(lengths, dtype=torch.int64), spec.sequence_length_alignment)
        token_lengths.append(aligned.view(-1, group_size).sum(1).tolist())
        workloads.append(calculate_workload(aligned, hf_config=hf_config).view(-1, group_size).sum(1).tolist())
    if any(max(lengths) > capacity for lengths in token_lengths):
        raise ValueError("A forced group exceeds max_token_len and cannot be split")
    count = max(min(len(lengths), ceildiv(sum(lengths), capacity)) for lengths in token_lengths)
    step = spec.num_batches_divided_by or 1
    if step <= 0:
        raise ValueError("num_batches_divided_by must be positive")
    count = roundup_divisible(max(1, count), step)
    while count <= min(map(len, token_lengths)):
        partitions = [get_seqlen_balanced_partitions(costs, count, equal_size=False) for costs in workloads]
        if all(
            sum(lengths[i] for i in part) <= capacity
            for lengths, rank_parts in zip(token_lengths, partitions, strict=True)
            for part in rank_parts
        ):
            break
        count += step
    else:
        raise ValueError("Cannot satisfy the token limit with a common non-empty micro-batch count")
    result = []
    for costs, rank_parts in zip(workloads, partitions, strict=True):
        rank_parts.sort(key=lambda part: (sum(costs[i] for i in part), part[0]), reverse=True)
        rank_parts = rank_parts[::2][::-1] + rank_parts[1::2]
        result.append(
            [
                list(chain.from_iterable(range(i * group_size, (i + 1) * group_size) for i in part))
                for part in rank_parts
            ]
        )
    return result


def build_batch_plan(
    lengths: list[int],
    dp_size: int,
    mini_batch_size: int,
    spec: BatchPlanSpec,
    epochs: int = 1,
    seed: int = 42,
    dataloader_kwargs: dict | None = None,
    padding_mask: list[bool] | None = None,
    *,
    hf_config=None,
) -> list[dict]:
    """Balance each legacy global optimizer mini-batch, then plan all local micros.

    Reproduce each rank's seeded DataLoader before redistribution, so the union of
    samples in each optimizer step is unchanged, including when epochs shuffle.
    Dispatch each rank's unique sample union once; mini plans index that union.
    """
    from torch.utils.data import DataLoader

    from verl.utils.tensor.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions

    if dp_size <= 0 or epochs <= 0 or mini_batch_size <= 0:
        raise ValueError("DP size, epochs and mini_batch_size must be positive")
    if not lengths or len(lengths) % mini_batch_size or mini_batch_size % dp_size:
        raise ValueError("Global batch must divide into whole mini-batches divisible by DP size")
    if padding_mask is not None and len(padding_mask) != len(lengths):
        raise ValueError("Padding mask must describe every global sample")
    kwargs = dict(dataloader_kwargs or {})
    if set(kwargs) - {"shuffle", "num_workers", "pin_memory", "drop_last"}:
        raise ValueError("Driver plans support the standard seeded DataLoader, without custom samplers")
    group_size = spec.force_group_size
    local_mini = mini_batch_size // dp_size
    local_batch = len(lengths) // dp_size
    if group_size <= 0 or local_mini % group_size:
        raise ValueError("Local mini-batch must be divisible by force_group_size")
    if group_size != 1 and kwargs.get("shuffle", False):
        raise ValueError("Sample shuffling cannot preserve forced groups; disable shuffle for grouped plans")
    # Iterating the same DataLoader across epochs consumes the same RNG draws as the worker.
    loaders = [
        DataLoader(
            torch.arange(local_batch),
            batch_size=local_mini,
            collate_fn=list,
            generator=torch.Generator().manual_seed(seed + rank),
            **kwargs,
        )
        for rank in range(dp_size)
    ]
    plans = [{"sample_indices": [], "mini_batches": []} for _ in range(dp_size)]
    local_indices = [{} for _ in range(dp_size)]
    all_costs = calculate_workload(torch.tensor(lengths, dtype=torch.int64), hf_config=hf_config).tolist()
    for _ in range(epochs):
        for rank_minis in zip(*loaders, strict=True):
            global_indices = [rank * local_batch + int(i) for rank, mini in enumerate(rank_minis) for i in mini]
            groups = [global_indices[start : start + group_size] for start in range(0, len(global_indices), group_size)]
            costs = [sum(all_costs[i] for i in group) for group in groups]
            dp_partitions = get_seqlen_balanced_partitions(costs, dp_size, equal_size=True)
            rank_samples = [list(chain.from_iterable(groups[i] for i in part)) for part in dp_partitions]
            micros = plan_micro_batches(
                [[lengths[i] for i in samples] for samples in rank_samples], spec, hf_config=hf_config
            )
            for rank, (samples, micro_indices) in enumerate(zip(rank_samples, micros, strict=True)):
                indices = local_indices[rank]
                for sample in samples:
                    if sample not in indices:
                        indices[sample] = len(plans[rank]["sample_indices"])
                        plans[rank]["sample_indices"].append(sample)
                plans[rank]["mini_batches"].append(
                    {
                        "indices": [indices[i] for i in samples],
                        "micro_plan": {"spec": asdict(spec), "indices": micro_indices},
                        "global_batch_size": max(
                            1, sum(not padding_mask[i] for i in global_indices) if padding_mask else len(global_indices)
                        ),
                        "global_token_num": [lengths[i] for part in rank_samples for i in part],
                    }
                )
    return plans


def build_window_batch_plan(
    lengths: list[int],
    windows: list[list[int]],
    dp_size: int,
    spec: BatchPlanSpec,
    epochs: int = 1,
    real_size: int | None = None,
    *,
    hf_config=None,
) -> list[dict]:
    """Keep explicit optimizer membership, including variable fixed-sample windows."""
    from verl.utils.tensor.seqlen_balancing import calculate_workload, get_window_balanced_partitions

    if dp_size <= 0 or epochs <= 0 or not windows:
        raise ValueError("DP size, epochs and optimizer windows must be positive")
    real_size = len(lengths) if real_size is None else real_size
    costs = calculate_workload(torch.tensor(lengths, dtype=torch.int64), hf_config=hf_config)
    plans = [{"sample_indices": [], "mini_batches": []} for _ in range(dp_size)]
    local_indices = [{} for _ in range(dp_size)]
    for window in windows:
        samples_by_rank = get_window_balanced_partitions(costs, [window], dp_size, spec.force_group_size)
        micros = plan_micro_batches(
            [[lengths[i] for i in samples] for samples in samples_by_rank], spec, hf_config=hf_config
        )
        tokens = [lengths[i] for samples in samples_by_rank for i in samples]
        for rank, (samples, micro_indices) in enumerate(zip(samples_by_rank, micros, strict=True)):
            indices = local_indices[rank]
            for sample in samples:
                if sample not in indices:
                    indices[sample] = len(plans[rank]["sample_indices"])
                    plans[rank]["sample_indices"].append(sample)
            plans[rank]["mini_batches"].append(
                {
                    "indices": [indices[i] for i in samples],
                    "micro_plan": {"spec": asdict(spec), "indices": micro_indices},
                    "global_batch_size": max(1, sum(i < real_size for i in window)),
                    "global_token_num": tokens,
                }
            )
    for plan in plans:
        plan["mini_batches"] *= epochs
    return plans


def consume_micro_batch_plan(data: TensorDict, expected: BatchPlanSpec) -> list[list[int]] | None:
    """Validate a driver plan using CPU metadata only, without DP collectives or token copies."""
    from verl.utils.tensor import tensordict_utils as tu

    plan = tu.get(data, MICRO_PLAN_KEY, default=None)
    if plan is None:
        return None
    expected_spec = asdict(expected)
    keys = expected_spec if expected.use_dynamic_bsz else ("use_dynamic_bsz", "micro_batch_size", "force_group_size")
    if any(plan["spec"][key] != expected_spec[key] for key in keys):
        raise ValueError("Driver micro-batch plan does not match the engine batching constraints")
    indices = plan["indices"]
    if (
        not indices
        or any(not part for part in indices)
        or sorted(chain.from_iterable(indices)) != list(range(len(data)))
    ):
        raise ValueError("Driver micro-batch plan must cover every sample exactly once")
    tu.pop(data, MICRO_PLAN_KEY)
    return indices


def iterate_batch_plan(data: TensorDict, plan: dict):
    """Yield preselected mini-batches; workers do not shuffle or repartition them."""
    from verl.utils.tensor import tensordict_utils as tu

    for mini in plan["mini_batches"]:
        indices = mini["indices"]
        if not indices or min(indices) < 0 or max(indices) >= len(data):
            raise ValueError("Driver mini-batch plan indexes outside its dispatched shard")
        batch = tu.index_select_tensor_dict(data, indices)
        tu.assign_non_tensor_data(batch, MICRO_PLAN_KEY, mini["micro_plan"])
        for key in ("global_batch_size", "global_token_num"):
            if key in mini:
                tu.assign_non_tensor_data(batch, key, mini[key])
        yield batch
