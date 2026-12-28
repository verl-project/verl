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
"""Manage idle communicators. Never use a suspended group for coordination."""

import logging
import os
import time
from dataclasses import dataclass
from datetime import timedelta

import torch.distributed as dist

from verl.plugin.platform import CommSuspendHandle, get_platform

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@dataclass(frozen=True)
class CommSuspendPlan:
    """Which engines may suspend idle communicators for a rollout pool."""

    training: bool = False
    rollout: bool = False


def resolve_comm_suspend_plan(config, *, pool: str, backend: str) -> CommSuspendPlan:
    """Allow suspension when training and rollout take turns on the same devices."""
    trainer = config.get("trainer", {})
    if not trainer.get("enable_comm_suspend", False) or pool != "hybrid":
        return CommSuspendPlan()
    if trainer.get("v1", {}).get("trainer_mode") not in ("sync", "colocate_async"):
        return CommSuspendPlan()

    rollout = config.actor_rollout_ref.rollout
    if not rollout.free_cache_engine:
        return CommSuspendPlan()
    if (rollout.get("disaggregation") or {}).get("enabled", False):
        return CommSuspendPlan()
    if rollout.name == "vllm":
        if backend not in ("naive", "vllm_ipc") or not rollout.get("enable_sleep_mode", True):
            return CommSuspendPlan()
    elif rollout.name != "sglang" or backend != "naive":
        return CommSuspendPlan()

    platform = get_platform()
    return CommSuspendPlan(
        training=platform.supports_training_comm_suspend(),
        rollout=platform.supports_rollout_comm_suspend(rollout.name, backend),
    )


def iter_groups(value):
    """Read existing process groups without constructing or warming any new groups."""
    if isinstance(value, dist.ProcessGroup):
        yield value
    elif isinstance(value, dict):
        yield from iter_groups(tuple(value.values()))
    elif isinstance(value, tuple | list):
        for item in value:
            yield from iter_groups(item)
    elif isinstance(value, dist.DeviceMesh):
        yield from value.get_all_groups()


def iter_megatron_groups(mpu):
    """Enumerate existing Megatron Core process groups without importing the training engine."""
    for name, value in vars(mpu).items():
        if not name.startswith("_") or name.startswith("__") or "GLOO" in name:
            continue
        # Megatron's timeout registry also includes groups outside model parallelism.
        if name != "_global_process_group_list":
            yield from iter_groups(value)


def iter_veomni_groups(ps):
    """Enumerate existing VeOmni meshes and flattened process groups without importing the training engine."""
    if ps is None or ps.device_mesh is None:
        return
    yield from iter_groups(ps.device_mesh)
    if ps.fsdp_enabled:
        yield from iter_groups(ps.fsdp_mesh)
    for name, enabled in (
        ("dp", ps.dp_size > 1),
        ("dp_shard_sp", ps.dp_shard_enabled or ps.sp_enabled),
        ("dp_sp", ps.dp_size > 1 or ps.sp_enabled),
        ("sp", ps.sp_enabled),
    ):
        if enabled:
            yield ps.device_mesh.get_group(name)
    yield from iter_groups(getattr(ps, "extra_parallel_fsdp_device_mesh", None))
    yield from iter_groups(getattr(ps, "extra_parallel_flat_device_mesh", None))


def _switch(handle: CommSuspendHandle, suspend: bool, *, domain, group):
    start = time.perf_counter()
    if suspend:
        handle.suspend()
    else:
        handle.resume()
    stats = handle.stats()
    if stats.suspended != suspend:
        raise RuntimeError(f"Communicator did not reach requested suspended={suspend}")
    logger.info(
        "comm_suspend domain=%s group=%s suspended=%d duration_ms=%.3f suspendable_bytes=%s",
        domain,
        group,
        suspend,
        (time.perf_counter() - start) * 1000,
        stats.suspendable_bytes,
    )


def _disjoint_batches(keys):
    """Build identical batches on every rank, with at most one group per rank in each batch."""
    pending = sorted(keys)
    while pending:
        occupied = set()
        batch, deferred = [], []
        for key in pending:
            ranks = key[1]
            if occupied.isdisjoint(ranks):
                batch.append(key)
                occupied.update(ranks)
            else:
                deferred.append(key)
        yield batch
        pending = deferred


class TrainingCommCoordinator:
    """Switch only live communicators reported by every member of a group."""

    domain = "training"

    def __init__(self, platform):
        self.platform = platform
        self.control = dist.new_group(backend="gloo", timeout=timedelta(seconds=120))
        self.control_ranks = dist.get_process_group_ranks(self.control)
        self.held = {}
        self.idle = False
        self.failed = False

    def _gather(self, value):
        result = [None] * len(self.control_ranks)
        dist.all_gather_object(result, value, group=self.control)
        return result

    def _candidates(self, groups):
        seen, candidates = set(), {}
        for pg in groups:
            if pg.size() <= 1:
                continue
            handle = self.platform.get_comm_suspend_handle(pg)
            if handle is None:
                continue
            # A shared mesh can appear in both the actor and the reference engine.
            if handle.handle_key in seen:
                continue
            seen.add(handle.handle_key)
            key = (pg.group_name, tuple(dist.get_process_group_ranks(pg)))
            candidates[key] = handle
        return candidates

    def transition(self, suspend, groups=()):
        if self.failed:
            raise RuntimeError("Cannot reuse a failed communication group. Restart all workers.")
        if self.idle == suspend:
            return
        self.failed = True
        candidates, error = {}, None
        try:
            self.platform.synchronize()
            candidates = self._candidates(groups) if suspend else self.held.copy()
        except Exception as exc:
            error = repr(exc)
        reports = self._gather((suspend, list(candidates), error))
        if any(direction != suspend or err for direction, _, err in reports):
            raise RuntimeError(f"{self.domain} communication preflight failed: {reports}")
        # Every rank validates the same plan before anyone switches a communicator.
        members = {}
        for rank, (_, keys, _) in zip(self.control_ranks, reports, strict=True):
            for key in keys:
                members.setdefault(key, set()).add(rank)
        incomplete = {key for key, ready in members.items() if ready != set(key[1])}
        if incomplete and not suspend:
            raise RuntimeError(f"Inconsistent resume set for {incomplete}")
        local_plan = candidates.keys() - incomplete
        # Disjoint groups can switch concurrently. All ranks must agree on the
        # outcome before any rank enters an overlapping group in the next batch.
        for batch in _disjoint_batches(members.keys() - incomplete):
            key = next((key for key in batch if key in local_plan), None)
            try:
                if key is not None:
                    handle = candidates[key]
                    _switch(handle, suspend, domain=self.domain, group=key[0])
                    self.platform.synchronize()
                    if suspend:
                        self.held[key] = handle
                    else:
                        del self.held[key]
            except Exception as exc:
                error = f"group={key}: {exc!r}"
            errors = self._gather(error)
            if any(errors):
                raise RuntimeError(f"{self.domain} communication transition failed: {errors}")
        self.idle = suspend
        self.failed = False
        logger.info(
            "%s groups suspended=%s, local count=%d, incomplete=%d",
            self.domain,
            suspend,
            len(local_plan),
            len(incomplete),
        )
