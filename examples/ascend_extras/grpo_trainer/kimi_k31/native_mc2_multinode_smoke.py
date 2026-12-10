"""Native MC2 kernel smoke at reduced-Kimi dimensions, before the paired trainer run."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from fsdp_turbo.distributed.expert_parallel.expert_parallel import expert_parallelize_modules
from fsdp_turbo.fsdp_turbo_config import EPPlanConfig
from fsdp_turbo.models.kimi.kimi_k31.moe import KimiMoeExperts
from torch.distributed.device_mesh import DeviceMesh

rank = int(os.environ["RANK"])
local = int(os.environ["LOCAL_RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.npu.set_device(local)
dist.init_process_group("hccl")
raw = json.loads(
    Path(
        "/mnt/share/g00815994/kimi-k31/runtime-multinode/models/Kimi-K3.1-top16-bf16-4layers-r3-fp32-view/config.json"
    ).read_text()
)
raw = raw.get("text_config", raw)
cfg = SimpleNamespace(**raw)
cfg.num_experts = 32
model = torch.nn.Module()
model.experts = KimiMoeExperts(cfg, hidden_size=3584).to(device=f"npu:{local}", dtype=torch.bfloat16)
mesh = DeviceMesh("npu", torch.arange(world), mesh_dim_names=("ep",))
expert_parallelize_modules(
    model,
    mesh,
    EPPlanConfig(apply_modules=["experts"], dispatcher=os.environ.get("SMOKE_DISPATCHER", "custom_ep_forward_mc2")),
)
for t in [512, 2305]:
    x = (torch.randn(t, 3584, device=f"npu:{local}", dtype=torch.bfloat16) * 0.01).requires_grad_()
    indices = (
        (
            torch.arange(16, device=f"npu:{local}", dtype=torch.int64).unsqueeze(0)
            + torch.arange(t, device=f"npu:{local}", dtype=torch.int64).unsqueeze(1)
        )
        % 32
    ).contiguous()
    probs = torch.full((t, 16), 1 / 16, device=f"npu:{local}", dtype=torch.float32)
    y = model.experts(x, indices, probs)
    loss = y.float().square().mean()
    loss.backward()
    torch.npu.synchronize()
    assert torch.isfinite(y).all().item() and torch.isfinite(x.grad).all().item()
    print("NATIVE_MC2_SMOKE_PASS", rank, t, tuple(y.shape), float(loss), flush=True)
    model.zero_grad(set_to_none=True)
dist.barrier()
dist.destroy_process_group()
