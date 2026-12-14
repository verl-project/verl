"""Record two layer-0 policy tensors without running an extra collective."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import torch


_calls = Counter()


def record_prompts(prompts, step):
    root = os.getenv("Q4_EXACT_EVIDENCE")
    if not root:
        return
    rows = [
        row.reshape(-1).detach().to(device="cpu", dtype=torch.int32).contiguous()
        for row in prompts.unbind()
    ]
    digests = [hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in rows]
    path = Path(root) / f"prompts-{step:04d}"
    torch.save(rows, path.with_suffix(".pt"))
    path.with_suffix(".json").write_text(json.dumps(digests))


@torch.no_grad()
def record(model, phase):
    root = os.getenv("Q4_EXACT_EVIDENCE")
    if not root:
        return
    sequence = _calls[phase]
    _calls[phase] += 1
    steps = int(os.environ.get("Q4_POLICY_STEPS", "2"))
    if sequence >= {"actor_before": 1, "actor_after": steps, "rollout": steps + 1}[phase]:
        return
    block = next(
        (m for name, m in model.named_modules() if name.endswith("layers.0.attn_hyper_connection")),
        None,
    )
    if block is None:
        print("Q4_POLICY_MISSING_LAYER", phase, sequence, flush=True)
        return
    dest = Path(root) / "policy"
    dest.mkdir(exist_ok=True)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
    weights, layout = {}, {}
    for name in ("hc_norm", "input_mix_weight_up"):
        param = getattr(block, name).weight.detach()
        placements = getattr(param, "placements", ())
        mesh = getattr(param, "device_mesh", None)
        local = param.to_local() if hasattr(param, "to_local") else param
        weights[name] = local.to(dtype=torch.bfloat16).contiguous().cpu()
        layout[name] = dict(
            global_shape=list(param.shape),
            local_shape=list(local.shape),
            placements=[str(s) for s in placements],
            mesh_ranks=mesh.mesh.flatten().tolist() if mesh is not None else None,
        )
    gamma = getattr(block, "_textgr_gamma", None)
    gamma_ok = None
    if phase == "rollout" and gamma is not None:
        gamma_ok = torch.equal(gamma, block.hc_norm.weight.detach().float())
    path = dest / f"{phase}-{sequence}-{rank}-{os.getpid()}.pt"
    digests = {}
    if phase == "rollout" and steps > 2:
        digests = {
            name: hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()
            for name, t in weights.items()
        }
        weights = {}
    torch.save(
        dict(
            phase=phase,
            sequence=sequence,
            rank=rank,
            pid=os.getpid(),
            weights=weights,
            digests=digests,
            layout=layout,
            gamma_matches_current_weight=gamma_ok,
        ),
        path,
    )
    print("Q4_POLICY", phase, sequence, rank, path.name, gamma_ok, flush=True)
