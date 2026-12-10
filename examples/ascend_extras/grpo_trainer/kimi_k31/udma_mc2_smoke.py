"""Intra-host UDMA forward/backward smoke before the reduced-model benchmark."""

import json
import os

import torch
import torch.distributed as dist
from fsdp_turbo.ops.npu.grouped_matmul_udma import all2all_grouped_matmul, grouped_matmul_all2all
from fsdp_turbo.ops.npu.udma_group import destroy_udma_group, initialize_udma_group

rank = int(os.environ["RANK"])
local = int(os.environ["LOCAL_RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.npu.set_device(local)
dist.init_process_group("hccl")
group = dist.group.WORLD
initialize_udma_group(group)
e = 16
hidden = 7168
inter = 3584
tokens = 16
x = (torch.randn(e * tokens, hidden, device=f"npu:{local}", dtype=torch.bfloat16) * 0.01).requires_grad_()
w1 = (torch.randn(e // world, hidden, inter * 2, device=f"npu:{local}", dtype=torch.bfloat16) * 0.01).requires_grad_()
w2 = (torch.randn(e // world, inter, hidden, device=f"npu:{local}", dtype=torch.bfloat16) * 0.01).requires_grad_()
counts = torch.full((e,), tokens, device=f"npu:{local}", dtype=torch.int64)
y = all2all_grouped_matmul(x, w1, group, counts, counts)
a = torch.nn.functional.silu(y[:, :inter]) * y[:, inter:]
out = grouped_matmul_all2all(a, w2, group, counts, counts)
loss = out.float().square().mean()
loss.backward()
torch.npu.synchronize()
assert all(t.grad is not None and torch.isfinite(t.grad).all().item() for t in [x, w1, w2])
print(
    "UDMA_FORWARD_BACKWARD_PASS",
    json.dumps(
        {"rank": rank, "output": list(out.shape), "loss": loss.item(), "grad_x_norm": x.grad.float().norm().item()}
    ),
    flush=True,
)
dist.barrier()
destroy_udma_group()
dist.destroy_process_group()
