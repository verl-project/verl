# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
"""Compare HCCL Host NIC choices on the user's two-node Ascend runtime."""

import argparse
import json
import os
import statistics
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
parser.add_argument("--warmup", type=int, default=5)
parser.add_argument("--iterations", type=int, default=30)
args = parser.parse_args()
rank = int(os.environ["RANK"])
local_rank = int(os.environ["LOCAL_RANK"])
started = time.perf_counter()
torch.npu.set_device(local_rank)
set_device_ms = (time.perf_counter() - started) * 1000
started = time.perf_counter()
dist.init_process_group("hccl", timeout=timedelta(seconds=120))
init_pg_ms = (time.perf_counter() - started) * 1000
assert dist.get_world_size() == 16
started = time.perf_counter()
for ranks in [list(range(8)), list(range(8, 16))]:
    group = dist.new_group(ranks, backend="hccl")
    if rank in ranks:
        tp = group
create_tp_ms = (time.perf_counter() - started) * 1000


def synchronize():
    torch.npu.synchronize()


scalar = torch.ones(1, device=f"npu:{local_rank}", dtype=torch.float32)
synchronize()
started = time.perf_counter()
dist.all_reduce(scalar)
synchronize()
first_world_ms = (time.perf_counter() - started) * 1000
assert scalar.item() == 16
scalar.fill_(1)
synchronize()
started = time.perf_counter()
dist.all_reduce(scalar, group=tp)
synchronize()
first_tp_ms = (time.perf_counter() - started) * 1000
assert scalar.item() == 8

cases = []
for operation, group_size, group in [
    ("all_reduce_tp8", 8, tp),
    ("all_reduce_world16", 16, None),
    ("all_to_all_world16", 16, None),
]:
    for payload_bytes in [4096, 1048576, 16777216, 67108864]:
        elements = payload_bytes // 2
        source = torch.zeros(elements, dtype=torch.bfloat16, device=f"npu:{local_rank}")
        target = torch.empty_like(source) if operation.startswith("all_to_all") else None

        def collective(target=target, source=source, group=group):
            if target is None:
                dist.all_reduce(source, group=group)
            else:
                dist.all_to_all_single(target, source)

        # Check nonzero values separately, then use zeros to avoid repeated
        # in-place sums overflowing BF16 during the timing loop.
        source.fill_(rank + 1)
        collective()
        synchronize()
        if target is None:
            expected = 36 if group_size == 8 and rank < 8 else 100 if group_size == 8 else 136
            assert source[0].item() == expected, (rank, operation, source[0].item())
        else:
            observed = target.view(16, -1)[:, 0].cpu().tolist()
            assert observed == list(range(1, 17)), (rank, operation, observed)
        source.zero_()
        for _ in range(args.warmup):
            collective()
        synchronize()
        dist.barrier()
        synchronize()
        started = time.perf_counter()
        for _ in range(args.iterations):
            collective()
        synchronize()
        seconds = time.perf_counter() - started
        cases.append(
            {
                "operation": operation,
                "group_size": group_size,
                "payload_bytes_per_rank": payload_bytes,
                "iterations": args.iterations,
                "seconds": seconds,
            }
        )
        if rank == 0:
            print("HCCL_NIC_CASE", operation, payload_bytes, round(seconds * 1000 / args.iterations, 5), flush=True)
        del source, target

row = {
    "rank": rank,
    "host_nic": os.environ["HCCL_SOCKET_IFNAME"],
    "gloo_nic": os.environ["GLOO_SOCKET_IFNAME"],
    "torch": torch.__version__,
    "torch_npu": torch_npu.__version__,
    "set_device_ms": set_device_ms,
    "init_pg_ms": init_pg_ms,
    "create_tp_ms": create_tp_ms,
    "first_world_ms": first_world_ms,
    "first_tp_ms": first_tp_ms,
    "cases": cases,
}
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / f"rank{rank:02d}.json").write_text(json.dumps(row, indent=2))
# A fixed, separate CPU communicator only exports measurements after all NPU
# timings are finished. Its creation is outside the measured initialization.
cpu = dist.new_group(backend="gloo", timeout=timedelta(seconds=90))
rows = [None] * 16
dist.all_gather_object(rows, row, group=cpu)
if rank == 0:
    summary = {
        "host_nic": row["host_nic"],
        "gloo_nic": row["gloo_nic"],
        "ranks": 16,
        "correctness": "passed",
        "startup_ms": {},
        "cases": [],
    }
    for key in ["set_device_ms", "init_pg_ms", "create_tp_ms", "first_world_ms", "first_tp_ms"]:
        values = [v[key] for v in rows]
        summary["startup_ms"][key] = {"median": statistics.median(values), "max": max(values)}
    for index, case in enumerate(cases):
        # Effective algorithm bandwidth is payload per rank divided by the
        # slowest rank's average operation time, not physical link capacity.
        seconds_per_op = max(v["cases"][index]["seconds"] for v in rows) / args.iterations
        summary["cases"].append(
            {k: v for k, v in case.items() if k != "seconds"}
            | {
                "worst_rank_ms_per_op": seconds_per_op * 1000,
                "effective_payload_GBps": case["payload_bytes_per_rank"] / seconds_per_op / 1e9,
            }
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("HCCL_NIC_BENCHMARK_PASS", str(out / "summary.json"), flush=True)
dist.barrier(group=cpu)
dist.destroy_process_group()
