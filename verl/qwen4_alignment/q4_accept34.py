"""Observe raw FP32 policy scores. A failed comparison stops the current run."""

import hashlib
import json
import os
import uuid
from pathlib import Path

import torch


def digest(prompt, response):
    ids = torch.cat([prompt.cpu().flatten(), response.cpu().flatten()]).to(torch.int32)
    return hashlib.sha256(ids.numpy().tobytes()).hexdigest()


def record_actor_rows(data):
    target = os.getenv("Q4_EXACT_EVIDENCE")
    if not target:
        return
    step = data.get("q4_policy_step", None)
    rank = torch.distributed.get_rank()
    if step is None or "responses" not in data or "prompts" not in data:
        print("Q4_RANK_FIELDS", rank, tuple(data.keys()), flush=True)
        return
    step = int(getattr(step, "data", step))
    keys = [digest(p, r) for p, r in zip(data["prompts"].unbind(), data["responses"].unbind(), strict=True)]
    dest = Path(target) / "rank_map"
    dest.mkdir(exist_ok=True)
    (dest / f"{step}-{rank}.json").write_text(json.dumps(keys))


@torch.no_grad()
def capture(old, current, mask, phase, ids=None, step=None, questions=None, prompts=None):
    target = os.getenv("Q4_EXACT_EVIDENCE")
    if not target:
        return
    root = Path(target)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
    if old.dtype != torch.float32 or current.dtype != torch.float32:
        raise TypeError((old.dtype, current.dtype))
    assert old.shape == current.shape == mask.shape and old.ndim == 2
    old, current, mask = old.cpu(), current.cpu(), mask.bool().cpu()
    if ids is not None:
        ids = ids.cpu()
        assert ids.shape == mask.shape
    rows, bad, total, peak = [], 0, 0, 0.0
    first = None
    for j, keep in enumerate(mask):
        a, b = old[j][keep], current[j][keep]
        nz = (
            ((a.view(torch.int32) != b.view(torch.int32)) | ~torch.isfinite(a) | ~torch.isfinite(b)).nonzero().flatten()
        )
        bad += len(nz)
        total += len(a)
        if len(a):
            peak = max(peak, float((a - b).abs().max()))
        tokens = ids[j][keep] if ids is not None else None
        positions = keep.nonzero().flatten()
        row = dict(index=j, positions=positions, ids=tokens, base=a, independent=b, first=nz[:10])
        if len(nz):
            row["valid_mask"] = keep
            if questions is not None:
                info = questions[j]
                info = getattr(info, "data", info)
                if isinstance(info, dict):
                    row["question_id"] = info.get("question_id", info.get("index"))
            if prompts is not None:
                row["prompt_ids"] = prompts[j].detach().cpu()
                row["first_causal_positions"] = positions[nz[:10]] + len(row["prompt_ids"]) - 1
            if first is None:
                k = int(nz[0])
                first = dict(
                    row=j,
                    question_id=row.get("question_id"),
                    response_position=int(positions[k]),
                    token_id=int(tokens[k]) if tokens is not None else None,
                    causal_position=int(row["first_causal_positions"][0]) if prompts is not None else None,
                    valid_mask=keep.tolist(),
                    base_fp32=float(a[k]),
                    independent_fp32=float(b[k]),
                    base_bits=int(a.view(torch.int32)[k]),
                    independent_bits=int(b.view(torch.int32)[k]),
                )
        rows.append(row)
    key = f"{phase}-{rank}-{uuid.uuid4().hex}.pt"
    desc = dict(
        phase=phase,
        step=step,
        policy_version=step - 1 if step is not None else None,
        rank=rank,
        total=total,
        bad=bad,
        peak=peak,
    )
    torch.save(dict(**desc, rows=rows), root / key)
    print("Q4_EXACT", phase, step, rank, total, bad, peak, key, flush=True)
    if first is not None:
        actor_ranks = [rank] if phase == "update" else []
        if phase == "old" and prompts is not None and ids is not None:
            j = first["row"]
            signature = digest(prompts[j], rows[j]["ids"])
            for path in sorted((root / "rank_map").glob(f"{step}-*.json")):
                if signature in json.loads(path.read_text()):
                    actor_ranks.append(int(path.stem.split("-")[-1]))
        detail = dict(
            **desc,
            **first,
            actor_ranks=actor_ranks,
            raw=key,
            config="../hydra/.hydra/config.yaml",
            log="../stdout.log",
            status="FAILED",
        )
        (root / (key + ".json")).write_text(json.dumps(detail, default=str))
        try:
            with (root / "first_logprob_difference.json").open("x") as f:
                json.dump(detail, f, default=str)
        except FileExistsError:
            pass
        if (root / "FAIL_ON_NONZERO").exists():
            raise RuntimeError(f"Saved {bad} bitwise differences in {root / key}")
