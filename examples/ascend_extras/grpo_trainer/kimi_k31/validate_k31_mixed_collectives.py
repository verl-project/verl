# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
"""Weight-free, two-node TP8/DP2 CPU-control/device-collective stress check."""

import argparse
import json
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=20000)
parser.add_argument("--device-sync-every", type=int, default=1)
args = parser.parse_args()
rank = int(os.environ["RANK"])
local_rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(local_rank)
dist.init_process_group("hccl", timeout=timedelta(seconds=120))
assert dist.get_world_size() == 16
world_cpu = dist.new_group(list(range(16)), backend="gloo", timeout=timedelta(seconds=90))
for ranks in [list(range(8)), list(range(8, 16))]:
    device_group = dist.new_group(ranks, backend="hccl")
    cpu_group = dist.new_group(ranks, backend="gloo", timeout=timedelta(seconds=90))
    if rank in ranks:
        tp = device_group
for offset in range(8):
    ranks = [offset, offset + 8]
    device_group = dist.new_group(ranks, backend="hccl")
    cpu_group = dist.new_group(ranks, backend="gloo", timeout=timedelta(seconds=90))
    if rank in ranks:
        dp = cpu_group
dist.barrier(group=world_cpu)
started = time.monotonic()
device_tensor = torch.empty(1, device=f"npu:{local_rank}", dtype=torch.float32)
for step in range(args.steps):
    values = [step % 2048, 2, 1, -1, 0, step % 32]
    tensor = torch.zeros((6, 2), dtype=torch.int32, device="cpu")
    tensor[:, rank // 8] = torch.tensor(values, dtype=torch.int32)
    dist.all_reduce(tensor, group=dp)
    expected = torch.tensor(values, dtype=torch.int32)[:, None].expand(6, 2)
    assert torch.equal(tensor, expected), (rank, step, tensor.tolist())
    if args.device_sync_every and step % args.device_sync_every == 0:
        device_tensor.fill_(1)
        dist.all_reduce(device_tensor, group=tp)
        assert device_tensor.item() == 8, (rank, step)
    if rank == 0 and (step + 1) % 1000 == 0:
        print("MIXED_PROGRESS", step + 1, round(time.monotonic() - started, 3), flush=True)
print("MIXED_PASS", json.dumps({"rank": rank, "steps": args.steps, "seconds": time.monotonic() - started}), flush=True)
dist.barrier(group=world_cpu)
dist.destroy_process_group()
