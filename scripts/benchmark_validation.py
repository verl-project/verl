# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compare V1 validation schedules with the same model, data and sampling overrides.

Replace `python -m verl.trainer.main_ppo` in a working local Ray launch with
`python scripts/benchmark_validation.py --limit 64 --repeats 3 --`. Use the built-in
loader and deterministic validation data. Each run loads the model afresh. The
timer covers _validate only, including scoring and metrics. It excludes startup.
"""

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


def run(overrides, batch_size, limit):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "metrics.jsonl"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "verl.trainer.main_ppo",
                *overrides,
                "trainer.val_before_train=true",
                "trainer.val_only=true",
                "trainer.logger=[file]",
                "trainer.validation_data_dir=null",
                "data.validation_shuffle=false",
                f"data.val_batch_size={batch_size}",
                f"trainer.v1.max_inflight_val_prompts={limit}",
                f"++ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH={path}",
            ],
            check=True,
        )
        return json.loads(path.read_text().splitlines()[-1])["data"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.limit < 1 or args.repeats < 1:
        parser.error("limit and repeats must be positive")
    overrides = args.overrides
    if overrides[:1] == ["--"]:
        overrides = overrides[1:]
    cases = [("full", "null", "null"), ("fixed", args.limit, "null"), ("continuous", args.limit, args.limit)]
    times = {name: [] for name, _, _ in cases}
    counts = set()
    for i in range(args.repeats):
        start = i % len(cases)
        for name, size, cap in cases[start:] + cases[:start]:
            metrics = run(overrides, size, cap)
            expected = metrics["val-aux/expected_sessions"]
            completed = metrics["val-aux/completed_sessions"]
            if completed != expected:
                raise RuntimeError(f"Incomplete {name} validation: completed {completed} of {expected} sessions")
            counts.add((metrics["val-aux/prompts"], completed))
            times[name].append(metrics["val-aux/elapsed_s"])
            print(name, "validation seconds", times[name][-1], flush=True)
    if len(counts) != 1:
        raise RuntimeError(f"Unequal prompt/session counts across runs: {counts}")
    prompts, sessions = counts.pop()
    if prompts <= args.limit or not sessions:
        raise RuntimeError("Use more prompts than --limit and check for failed sessions.")
    print(f"{prompts} prompts, {sessions} completed sessions, limit {args.limit}")
    print("schedule     median_s   prompts/s   vs_fixed")
    baseline = statistics.median(times["fixed"])
    for name, samples in times.items():
        elapsed = statistics.median(samples)
        print(f"{name:12} {elapsed:8.2f} {prompts / elapsed:11.2f} {baseline / elapsed:9.2f}x")


if __name__ == "__main__":
    main()
