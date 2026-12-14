"""Read-only per-token evidence. Only active in the numerical run."""

import torch, os, hashlib, uuid, json
from pathlib import Path


def capture(old, current, mask, phase, ids=None, step=None):
    target = os.getenv("Q4_EXACT_EVIDENCE")
    if not target:
        return
    assert old.shape == current.shape == mask.shape and old.ndim == 2
    if ids is not None:
        assert ids.shape == old.shape
    root = Path(target)
    assert root.is_dir()
    mask = mask.bool()
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
    assert old.dtype == current.dtype == torch.float32, (old.dtype, current.dtype)
    rows = []
    bad = total = 0
    peak = 0.0
    for j in range(len(mask)):
        keep = mask[j]
        a = old[j].detach()[keep].contiguous().cpu()
        b = current[j].detach()[keep].contiguous().cpu()
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        nz = (a.view(torch.int32) != b.view(torch.int32)).nonzero().flatten()
        bad += len(nz)
        total += len(a)
        if len(a):
            peak = max(peak, float((a - b).abs().max()))
        token_ids = None if ids is None else ids[j].detach()[keep].cpu()
        if token_ids is not None:
            assert not torch.isin(
                token_ids, torch.tensor([248056, 248057], dtype=token_ids.dtype)
            ).any()
        rows.append(
            dict(
                index=j,
                positions=keep.nonzero().flatten().cpu(),
                ids=token_ids,
                base=a,
                independent=b,
                first=nz[:10],
            )
        )
    key = f"{phase}-{rank}-{uuid.uuid4().hex}.pt"
    torch.save(
        dict(phase=phase, step=step, rank=rank, rows=rows, total=total, bad=bad, peak=peak),
        root / key,
    )
    print("Q4_EXACT", phase, step, rank, total, bad, peak, key, flush=True)
    if bad and (root / "FAIL_ON_NONZERO").is_file():
        raise RuntimeError(f"Saved {bad} bitwise differences during {phase} at {root / key}")
