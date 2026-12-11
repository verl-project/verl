# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
from datetime import timedelta

import torch
import torch.distributed as dist
import vllm.distributed.parallel_state as ps

from verl.workers.rollout.vllm.utils.vllm_utils import vLLMColocateWorkerExtension

_original = getattr(ps.init_world_group, "_k31_original", ps.init_world_group)


def gated_init_world_group(ranks, local_rank, backend):
    rank = dist.get_rank()
    store = dist.distributed_c10d._get_default_store()
    prefix = "k31-two19-vllm-world-ready"
    store.set(f"{prefix}-{rank}", b"1")
    store.wait([f"{prefix}-{r}" for r in ranks], timedelta(seconds=120))
    group = _original(ranks, local_rank, backend)
    check = torch.tensor([rank], dtype=torch.int64, device="cpu")
    dist.all_reduce(check, group=group.cpu_group)
    if check.item() != sum(ranks):
        raise RuntimeError(f"Gloo warmup returned {check.item()}, expected {sum(ranks)}")
    dist.barrier(group=group.cpu_group)
    if rank == ranks[0]:
        print(f"K31_VLLM_GLOO_WARMUP_OK world={len(ranks)}", flush=True)
    return group


gated_init_world_group._k31_original = _original
ps.init_world_group = gated_init_world_group


class GatedWorkerExtension(vLLMColocateWorkerExtension):
    pass


# Optional CPU-control diagnostics. Device/HCCL groups retain their normal
# initialization and graph capture; only DP CPU/Gloo groups get PyTorch's
# collective sequence/shape checker.
import functools  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

if os.environ.get("VERL_KIMI_DP_GLOO_VALIDATE") == "1":
    _group_factory = ps.init_model_parallel_group

    @functools.wraps(_group_factory)
    def _checked_dp_group_factory(*args, **kwargs):
        # Ascend replaces GroupCoordinator after worker-extension import, so
        # intercept the stable factory rather than one constructor class.
        group_name = kwargs.get("group_name", args[4] if len(args) > 4 else None)
        if group_name != "dp":
            return _group_factory(*args, **kwargs)

        original_new_group = dist.new_group

        @functools.wraps(original_new_group)
        def checked_new_group(*group_args, **group_kwargs):
            backend = group_kwargs.get("backend", group_args[2] if len(group_args) > 2 else None)
            if str(backend).lower() != "gloo":
                return original_new_group(*group_args, **group_kwargs)
            previous_level = dist.get_debug_level()
            dist.set_debug_level(dist.DebugLevel.DETAIL)
            try:
                return original_new_group(*group_args, **group_kwargs)
            finally:
                dist.set_debug_level(previous_level)

        dist.new_group = checked_new_group
        try:
            result = _group_factory(*args, **kwargs)
            backend_class = type(result.cpu_group._get_backend(torch.device("cpu"))).__name__
            if backend_class != "_ProcessGroupWrapper":
                raise RuntimeError("DP Gloo validation requested but inactive: " + backend_class)
            audit_dir = os.environ.get("VERL_KIMI_DP_SYNC_AUDIT_DIR")
            if audit_dir:
                path = Path(audit_dir)
                path.mkdir(parents=True, exist_ok=True)
                (path / f"cpu-validation-rank{dist.get_rank():03d}-pid{os.getpid()}.json").write_text(
                    json.dumps(
                        {
                            "rank": dist.get_rank(),
                            "backend_class": backend_class,
                            "group_ranks": dist.get_process_group_ranks(result.cpu_group),
                        }
                    )
                )
            print(f"K31_DP_GLOO_VALIDATE_ENABLED rank={dist.get_rank()}", flush=True)
            return result
        finally:
            dist.new_group = original_new_group

    ps.init_model_parallel_group = _checked_dp_group_factory
