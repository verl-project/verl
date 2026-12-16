# Copyright 2026 Individual Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check every completed verl step in a console log against the Qwen4 RL target."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import fmean

METRIC = "training/rollout_logprobs_diff_mean"
LIMIT = 0.01


def read_steps(path):
    digest = hashlib.sha256()
    steps = []
    mismatches = []
    with path.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            if b"training/global_step:" not in raw:
                continue
            line = raw.decode("utf-8", errors="replace")
            fields = dict(re.findall(r"(?:^| - )([\w/]+):([^\s]+)", line))
            number = int(float(fields["training/global_step"]))
            if number != len(steps) + 1:
                raise ValueError(f"Expected step {len(steps) + 1}, got {number}")
            if float(fields["training/rollout_probs_diff_valid"]) != 1:
                raise ValueError(f"Step {number} has no valid response tokens")
            value = float(fields[METRIC])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {METRIC} at step {number}")
            mismatch = float(fields["actor/old_logprobs_mismatch_count"])
            if not math.isfinite(mismatch) or mismatch < 0:
                raise ValueError(f"Invalid actor mismatch count at step {number}")
            mismatches.append(mismatch)
            steps.append(value)
    if not steps:
        raise ValueError("No completed steps in the log")
    return steps, mismatches, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--min-steps", type=int, required=True)
    args = parser.parse_args()
    if args.min_steps < 1:
        parser.error("--min-steps must be positive")
    values, mismatches, digest = read_steps(args.log)
    failures = [step for step, value in enumerate(values, 1) if value >= LIMIT]
    passed = len(values) >= args.min_steps and not failures and not any(mismatches)
    result = {
        "metric": METRIC,
        "limit_exclusive": LIMIT,
        "log_sha256": digest,
        "completed_steps": len(values),
        "min_steps": args.min_steps,
        "mean_of_step_means": fmean(values),
        "max_of_step_means": max(values),
        "steps_at_or_above_limit": failures,
        "per_step": values,
        "actor_mismatch_count": sum(mismatches),
        "passed": passed,
    }
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
