# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
import os
from datetime import timedelta

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
local = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(local)
dist.init_process_group("gloo", timeout=timedelta(seconds=90))
for i in range(8):
    g = dist.new_group([i, i + 8], backend="gloo", timeout=timedelta(seconds=60))
    if rank in (i, i + 8):
        group = g
for step in range(300):
    dp = rank // 8
    t = torch.zeros((6, 2), dtype=torch.int32, device="cpu")
    values = [step % 2048, 2, 1, -1, 0, step % 32]
    t[:, dp] = torch.tensor(values, dtype=torch.int32)
    dist.all_reduce(t, group=group)
    expect = torch.tensor(values, dtype=torch.int32)[:, None].expand(6, 2)
    assert torch.equal(t, expect), (rank, step, t.tolist(), expect.tolist())
    assert t[1].min().item() == 2, (rank, step, t.tolist())
    if step == 100:
        x = torch.ones((1024, 1024), device=f"npu:{local}", dtype=torch.bfloat16)
        y = x @ x
        assert y[0, 0].cpu().item() == 1024
print("CPU_DP_INT32_REDUCE_PASS", rank, 300, flush=True)
dist.barrier()
dist.destroy_process_group()
