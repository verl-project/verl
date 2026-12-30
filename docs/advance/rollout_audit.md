# Dump and Audit Validation and Rollout Generations

Last updated: 12/29/2026.

verl can write per-step validation and training rollout generations to local JSONL
files through `trainer.validation_data_dir` and `trainer.rollout_data_dir`.
Inspecting these dumps helps distinguish genuine reasoning gains from format,
stop-boundary, and reward-modeling confounds.

## 1. Enable JSONL Generation Dumps

Set `trainer.validation_data_dir` (and optionally `trainer.rollout_data_dir`)
when launching `verl.trainer.main_ppo`:

```bash
python3 -m verl.trainer.main_ppo \
    trainer.resume_mode=disable \
    trainer.val_before_train=True \
    trainer.test_freq=10 \
    trainer.validation_data_dir=./val_dumps \
    trainer.rollout_data_dir=./rollout_dumps \
    actor_rollout_ref.rollout.val_kwargs.n=32 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    ...
```

- `trainer.val_before_train=True` with `trainer.resume_mode=disable` dumps step
  `0.jsonl` before the first policy update, giving a clean baseline from the
  initial checkpoint. When `trainer.resume_mode=auto` (the default) resumes
  from an existing checkpoint, the initial validation dump is named
  `<resumed_step>.jsonl` instead of `0.jsonl`.
- Setting `actor_rollout_ref.rollout.val_kwargs.n=32` (or higher) with non-zero
  `temperature` collects enough rollouts per validation prompt to estimate
  `pass@1`, `Maj@k`, and an unclamped `pass@32` (`rlcheck` clamps `pass@32` to
  `pass@n` when fewer than 32 samples are present, so smaller `n` such as `8`
  limits both the reported `pass@32` and its regime diagnosis to `n` samples).
  Note that custom validation loaders can override `val_kwargs.n` per prompt via
  `__rollout_n__` (`verl/trainer/ppo/v1/agent_loop_tq.py`), so verify there are
  no smaller per-prompt overrides and check actual rollout counts per prompt
  before relying on `pass@32`.

At each step, verl writes `<step>.jsonl` asynchronously from a background
thread; wait for the `Dumped generations to <path>` log message (or for the run
to finish) before reading or converting a dump during training. Each line is a
single generation record:

```json
{
  "input": "What is 14 + 29?",
  "output": "14 + 29 = 43. #### 43",
  "gts": "43",
  "score": 1.0,
  "step": 100,
  "uid": "p1_0_0"
}
```

Validation dumps also include any per-sample keys returned in
`reward_extra_info` alongside `input`, `output`, `gts`, `score`,
`step`, and `uid`.

For interactive single-sample inspection in a terminal, you can use the bundled
TUI viewer (requires `textual==0.52.1`):

```bash
python3 scripts/rollout_viewer.py ./rollout_dumps
```

## 2. Audit Dumped Rollouts Offline

When comparing a base model against an RL-trained checkpoint on verifiable math
or reasoning tasks, raw string-matching curves can conflate two different effects:

1. **Format and stop-boundary confounds**: an unlocked base checkpoint often solves
   a problem correctly and then keeps generating (for example,
   `Question: ... Answer: ...`) or omits a strict delimiter such as `####`.
   Naive last-number or strict-delimiter scoring marks those completions wrong,
   making a post-RL checkpoint that learned when to stop look like a large
   reasoning gain.
2. **Latent reach vs. reliable reasoning**: checking `pass@1` alongside majority
   voting (`Maj@k`) and multi-sample reach (`pass@32`) shows whether the base
   checkpoint already reaches the answer occasionally (recovery headroom) or lacks
   latent reach altogether.

You can audit dumped `validation_data_dir` or `rollout_data_dir` files offline
with [rlcheck](https://github.com/mynotwo/rlcheck) (pure Python `>=3.9`, zero
external dependencies):

```bash
pip install "git+https://github.com/mynotwo/rlcheck.git"
```

### Convert verl JSONL Dumps to Grouped Prompt Records

verl writes one JSON object per trajectory, whereas `rlcheck` reads one JSON
object per prompt with a `rollouts` list. Save the following snippet as
`group_verl_dumps.py` to keep only the final trajectory per session (matching
verl's validation metrics for multi-output agent loops), drop `uid` (which is a
per-run/per-trajectory key rather than a stable cross-checkpoint prompt ID),
and group rows by `(input, str(gts))` while skipping rows without `gts`.
This grouping key assumes the final trajectory's `input` is identical across
sessions of the same original prompt. For multi-output agent loops where
different sessions can produce different final `prompt_ids`
(`verl/trainer/ppo/v1/agent_loop_tq.py`), carry a stable original prompt ID
across both baseline and RL dumps (for example, in `reward_extra_info`) and
group by that ID instead so sessions of one prompt are not split into smaller
records:

```python
import json
import sys
from pathlib import Path


def parse_trajectory_key(uid):
    if not isinstance(uid, str):
        return None
    parts = uid.rsplit("_", 2)
    if len(parts) != 3:
        return None
    try:
        return parts[0], int(parts[1]), int(parts[2])
    except ValueError:
        return None


src, dst = Path(sys.argv[1]), Path(sys.argv[2])
sessions = {}
with src.open(encoding="utf-8") as f:
    for line_no, line in enumerate(f):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("gts") is None:
            continue
        parsed = parse_trajectory_key(row.get("uid"))
        if parsed is not None:
            session_id = (parsed[0], parsed[1])
            traj_idx = parsed[2]
            if session_id not in sessions or traj_idx > sessions[session_id][0]:
                sessions[session_id] = (traj_idx, row)
        else:
            sessions[("__row__", line_no)] = (0, row)

grouped = {}
for _, row in sessions.values():
    key = (row["input"], str(row["gts"]))
    if key not in grouped:
        grouped[key] = {"prompt": key[0], "gold": key[1], "rollouts": []}
    grouped[key]["rollouts"].append(row["output"])

dst.write_text(
    "\n".join(json.dumps(v, ensure_ascii=False) for v in grouped.values()) + "\n",
    encoding="utf-8",
)
```

Convert your baseline and trained dumps (plus an optional random-reward or
length-only control run):

```bash
python3 group_verl_dumps.py ./val_dumps/0.jsonl base_step0.jsonl
python3 group_verl_dumps.py ./val_dumps/100.jsonl rl_step100.jsonl
```

### Run Single-Checkpoint and Paired Audits

Verify the CLI installation:

```bash
rlcheck --help
```

Inspect a base checkpoint before launching a long RL run:

```bash
rlcheck check --rollouts base_step0.jsonl
```

Compare step `0` against a post-RL checkpoint (and optionally `--random` for a
random-reward control, or `--json report.json` to save structured metrics):

```bash
rlcheck audit --base base_step0.jsonl --rl rl_step100.jsonl
```

Example output on a synthetic 2-problem, 8-rollout-per-problem dump formatted
with verl's `_write_generations` schema (where the base checkpoint hits correct
answers before runaway continuations and the RL checkpoint learns `####`
stopping; because this toy dump has 8 rollouts per problem, `rlcheck` clamps the
`p@32` row and regime diagnosis to `pass@8`):

```text
rlcheck · Verifiable RL Audit
==============================================================
  Metric                       Base       RLVR        Delta
--------------------------------------------------------------
  Raw pass@1                   0.0%      87.5%      +87.5 pp
  Audited pass@1              18.8%      87.5%      +68.8 pp
  Audited Maj@k               56.2%     100.0%      +43.8 pp
  Latent reach (p@32)        100.0%     100.0%       +0.0 pp
--------------------------------------------------------------
  Format/stop confound : +18.8 pp  (Base runaway:  18.8%)
  Regime               : mid_recovery
  Verdict              : Recovery window: sparse latent reach (100.0%) with 81.2 pp headroom for RLVR. Observed pass@1 recovery: +68.8 pp.
==============================================================
```

In this example, naive last-number parsing reports `0.0% -> 87.5%`
(`+87.5 pp`), whereas segmenting each rollout at its first answer boundary
shows `18.8%` base `pass@1` and attributes `+18.8 pp` of the apparent jump
to the format/stop-boundary confound. For methodology details on first-answer
segmentation and regime thresholds, see
[Latent Reach and Reliable Reasoning Under Reinforcement Learning](https://arxiv.org/abs/2610.01066).
