# Copyright 2026 Individual Contributor: Frank1E666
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

"""Compare the complete historical and current validation metric implementations.

Run remotely from an installed checkout with:
    python -m scripts.benchmark_bootstrap_metrics --output-dir evidence/benchmark-1

Inputs, output/RNG checks, warmup, and baseline loading are outside measurement.
These synthetic CPU module measurements are not end-to-end training speedups.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import struct
import subprocess
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from types import ModuleType

# Apply the same single-thread setting before importing numerical libraries.
for _thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402

from verl.trainer.ppo import metric_utils as candidate  # noqa: E402

BASELINE_REF = "acaee214fc1a9af4802718effb02e6995a30dfab"
SOURCE_PATH = "verl/trainer/ppo/metric_utils.py"
REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Case:
    name: str
    scope: str
    n_data: int = 0
    subset_size: int = 0
    n_bootstrap: int = 1000
    reducer: str = "extrema"
    n_uids: int = 0
    n_responses: int = 0
    variables: int = 1
    pred_mode: str = "absent"
    nullable: bool = False
    expected_counts: bool = False


CASES = (
    *(Case(f"bootstrap_k{k}", "bootstrap_metric", n_data=max(8, k), subset_size=k) for k in (2, 8, 32, 128, 8192)),
    Case("bootstrap_mixed_mean", "bootstrap_metric", n_data=32, subset_size=32, reducer="mixed_mean"),
    Case("bootstrap_dict_majority", "bootstrap_metric", n_data=32, subset_size=8, reducer="majority"),
    Case("bootstrap_numpy_scalars", "bootstrap_metric", n_data=32, subset_size=32, reducer="numpy_scalars"),
    Case("bootstrap_one_repeat", "bootstrap_metric", n_data=8, subset_size=8, n_bootstrap=1),
    Case("bootstrap_four_repeats", "bootstrap_metric", n_data=8, subset_size=2, n_bootstrap=4),
    *(
        Case(
            f"pipeline_u{uids}_n{responses}",
            "process_validation_metrics",
            n_uids=uids,
            n_responses=responses,
            variables=2 if (uids, responses) == (32, 8) else 1,
        )
        for uids in (1, 32, 128)
        for responses in (1, 4, 8, 32)
    ),
    Case("pipeline_pred_small", "process_validation_metrics", n_uids=1, n_responses=4, pred_mode="present"),
    Case(
        "pipeline_pred_medium",
        "process_validation_metrics",
        n_uids=32,
        n_responses=8,
        variables=2,
        pred_mode="present",
    ),
    Case(
        "pipeline_nullable",
        "process_validation_metrics",
        n_uids=32,
        n_responses=8,
        variables=2,
        pred_mode="nullable",
        nullable=True,
    ),
    Case(
        "pipeline_expected_counts",
        "process_validation_metrics",
        n_uids=4,
        n_responses=4,
        variables=2,
        nullable=True,
        expected_counts=True,
    ),
    Case("bootstrap_large_input_one_repeat", "bootstrap_metric", n_data=65536, subset_size=2, n_bootstrap=1),
    Case("bootstrap_large_input_four_repeats", "bootstrap_metric", n_data=65536, subset_size=2, n_bootstrap=4),
)


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True, encoding="utf-8").strip()


def load_baseline(ref: str) -> tuple[ModuleType, str, str]:
    """Execute the complete historical module; never substitute a simplified loop."""
    sha = git_output("rev-parse", f"{ref}^{{commit}}")
    source = git_output("show", f"{sha}:{SOURCE_PATH}")
    module = ModuleType("_benchmark_upstream_metric_utils")
    module.__file__ = f"git:{sha}/{SOURCE_PATH}"
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module, sha, hashlib.sha256(source.encode()).hexdigest()


def digest(value) -> str:
    """Hash JSON-compatible inputs or outputs using a stable representation."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def make_input(case: Case, seed: int) -> tuple[dict, dict]:
    """Construct Python scalar inputs without coercing sampled objects to typed arrays."""
    rng = random.Random(seed)
    if case.scope == "bootstrap_metric":
        scores = [rng.uniform(-2.0, 3.0) for _ in range(case.n_data)]
        data = scores
        if case.reducer == "majority":
            data = [{"pred": f"answer-{index % 3}", "val": value} for index, value in enumerate(scores)]
        elif case.reducer == "numpy_scalars":
            data = [np.float32(value) for value in scores]
        payload = {"data": data, "subset_size": case.subset_size, "n_bootstrap": case.n_bootstrap, "seed": seed}
        # JSON does not encode np.float32; preserve its exact rounded value and
        # record the original element type separately instead of changing data.
        encoded_data = [float(value) for value in data] if case.reducer == "numpy_scalars" else data
        metadata = {
            "input_sha256": digest({**asdict(case), "seed": seed, "data": encoded_data}),
            "element_type": type(data[0]).__name__,
            "n_bootstrap": case.n_bootstrap,
            "index_array_bytes": case.n_bootstrap * case.subset_size * np.dtype(np.intp).itemsize,
            "full_sample_reference_bytes": case.n_bootstrap * case.subset_size * np.dtype(object).itemsize,
        }
        return payload, metadata

    sources, uids = [], []
    infos = {"acc": []}
    if case.variables == 2:
        infos["reward"] = []
    if case.pred_mode != "absent":
        infos["pred"] = []
    expected = {}
    for uid_index in range(case.n_uids):
        source = "math" if uid_index % 2 == 0 else "reasoning"
        if case.expected_counts and uid_index % 2:
            source = "reward_only"
        uid = f"uid-{uid_index}"
        if case.expected_counts:
            expected[(source, uid)] = case.n_responses + 2
        for response in range(case.n_responses):
            sources.append(source)
            uids.append(uid)
            missing = case.nullable and response % 3 == 0
            acc = float(rng.randrange(2))
            infos["acc"].append(None if missing or source == "reward_only" else acc)
            if "reward" in infos:
                infos["reward"].append(None if missing else rng.uniform(-1.0, 2.0))
            if "pred" in infos:
                pred = f"answer-{response % 3}"
                infos["pred"].append(None if case.pred_mode == "nullable" and response == 0 else pred)
    if case.expected_counts:
        # Exercise wholly absent sessions and a source without any observed acc.
        expected[("math", "missing-uid")] = case.n_responses
        expected[("unobserved-source", "missing-uid")] = case.n_responses
    payload = {
        "data_sources": sources,
        "sample_uids": uids,
        "infos_dict": infos,
        "seed": seed,
        "expected_acc_counts": expected or None,
    }
    metadata = {
        "input_sha256": digest(
            {
                **payload,
                "expected_acc_counts": [[list(key), value] for key, value in sorted(expected.items())],
            }
        ),
        "observed_rows": len(uids),
        "observed_sources": sorted(set(sources)),
        "numeric_fields": [key for key in infos if key != "pred"],
        "n_bootstrap_per_estimate": 1000,
    }
    return payload, metadata


def call_for(module: ModuleType, case: Case, payload: dict):
    if case.scope == "process_validation_metrics":
        return partial(module.process_validation_metrics, **payload)
    reducers = [np.max, np.min]
    if case.reducer == "mixed_mean":
        reducers = [np.max, np.mean, np.min]
    elif case.reducer == "majority":
        reducers = [partial(module.calc_maj_val, vote_key="pred", val_key="val")]
    return partial(module.bootstrap_metric, **payload, reduce_fns=reducers)


def assert_same_output(actual, expected) -> None:
    """Compare every key and scalar exactly, including float signed-zero bits."""
    if isinstance(expected, Mapping):
        assert isinstance(actual, Mapping) and list(actual) == list(expected)
        for key in expected:
            assert_same_output(actual[key], expected[key])
    elif isinstance(expected, list | tuple):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_same_output(left, right)
    elif isinstance(expected, float | np.floating):
        assert struct.pack("!d", float(actual)) == struct.pack("!d", float(expected))
    else:
        assert actual == expected


def check_correctness(calls: dict, seed: int) -> dict:
    """Require complete output, global RandomState, and next-draw equivalence."""
    observations = {}
    for label, call in calls.items():
        np.random.seed(seed)
        output = call()
        state = np.random.get_state()
        next_draw = np.random.random_sample(8)
        observations[label] = (output, state, next_draw)
    baseline, candidate_result = observations["baseline"], observations["candidate"]
    assert_same_output(candidate_result[0], baseline[0])
    assert candidate_result[1][0] == baseline[1][0]
    np.testing.assert_array_equal(candidate_result[1][1], baseline[1][1])
    assert candidate_result[1][2:] == baseline[1][2:]
    np.testing.assert_array_equal(candidate_result[2], baseline[2])
    state = baseline[1]
    return {
        "complete_output_equal": True,
        "global_rng_state_equal": True,
        "next_draw_equal": True,
        "output_sha256": digest(baseline[0]),
        "rng_state_sha256": digest([state[0], state[1].tolist(), *state[2:]]),
        "next_draw": baseline[2].tolist(),
    }


def timed_block(call, iterations: int) -> float:
    """Milliseconds per real API call, including allocations but excluding cyclic GC."""
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        start = time.perf_counter_ns()
        for _ in range(iterations):
            result = call()
        elapsed = time.perf_counter_ns() - start
        del result
    finally:
        if gc_was_enabled:
            gc.enable()
    return elapsed / iterations / 1e6


def measure(case: Case, modules: dict, args, index: int) -> dict:
    payload, metadata = make_input(case, args.seed + index)
    calls = {label: call_for(module, case, payload) for label, module in modules.items()}
    correctness = check_correctness(calls, args.seed)
    iterations = {}
    for label, call in calls.items():
        elapsed_ms = timed_block(call, args.warmup)
        iterations[label] = min(args.max_iterations, max(1, math.ceil(args.target_ms / elapsed_ms)))

    raw_rounds = []
    for round_index in range(args.rounds):
        order = ["baseline", "candidate"] if round_index % 2 == 0 else ["candidate", "baseline"]
        samples = {}
        for label in order:
            samples[label] = {
                "ms_per_call": timed_block(calls[label], iterations[label]),
                "iterations": iterations[label],
            }
        raw_rounds.append(
            {
                "round": round_index,
                "order": order,
                "samples": samples,
                "paired_speedup": samples["baseline"]["ms_per_call"] / samples["candidate"]["ms_per_call"],
            }
        )
    statistics = {}
    for label in calls:
        values = [row["samples"][label]["ms_per_call"] for row in raw_rounds]
        statistics[label] = {
            "median_ms": float(np.median(values)),
            "p10_ms": float(np.percentile(values, 10)),
            "p90_ms": float(np.percentile(values, 90)),
            "samples_ms": values,
            "iterations_per_round": iterations[label],
        }
    speedup = statistics["baseline"]["median_ms"] / statistics["candidate"]["median_ms"]
    print(
        f"{case.name}: baseline={statistics['baseline']['median_ms']:.4f} ms, "
        f"candidate={statistics['candidate']['median_ms']:.4f} ms, speedup={speedup:.3f}x",
        flush=True,
    )
    return {
        "case": asdict(case),
        "input": metadata,
        "correctness": correctness,
        "statistics": statistics,
        "speedup": speedup,
        "speedup_definition": "ratio_of_baseline_and_candidate_medians_within_this_process",
        "paired_round_speedup_median": float(np.median([row["paired_speedup"] for row in raw_rounds])),
        "rounds": raw_rounds,
    }


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def write_report(report: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    env = report["environment"]
    lines = [
        "# Validation metric CPU benchmark",
        "",
        "Synthetic module/pipeline measurements; not end-to-end training throughput.",
        "The baseline is the complete historical module loaded with git show.",
        "Inputs, correctness checks, RNG checks and warmup are outside timing.",
        "All samples retain the production object-array semantics; fallback cases are included.",
        "p10/p90 describe timing blocks, not confidence intervals. Keep regressions in the report.",
        "Speedup is the ratio of the two medians within this process; raw paired round ratios are also saved.",
        "Index/reference byte counts describe array sizes, not measured process peak memory.",
        "",
        f"- Baseline: `{env['baseline_sha']}`.",
        f"- Candidate: `{env['candidate_sha']}`.",
        f"- CPU: {env['cpu_model']}; NumPy: {env['numpy']}; PyTorch: {env['torch']}.",
        f"- Threads: {env['torch_threads']}; interop: {env['torch_interop_threads']}.",
        f"- Rounds: {report['parameters']['rounds']}; warmup: {report['parameters']['warmup']}.",
        "",
        "| Case | API | Baseline ms (p10–p90) | Candidate ms (p10–p90) | Speedup |",
        "|---|---|---:|---:|---:|",
    ]
    for row in report["results"]:
        cells = [
            f"{row['statistics'][label]['median_ms']:.4f} "
            f"({row['statistics'][label]['p10_ms']:.4f}–{row['statistics'][label]['p90_ms']:.4f})"
            for label in ("baseline", "candidate")
        ]
        lines.append(
            f"| {row['case']['name']} | {row['case']['scope']} | {cells[0]} | {cells[1]} | {row['speedup']:.3f}x |"
        )
    lines.extend(
        ["", "Full input parameters, raw rounds, correctness/RNG hashes and environment are in benchmark.json.", ""]
    )
    (output_dir / "benchmark.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=BASELINE_REF)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/bootstrap-metrics-benchmark"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--target-ms", type=float, default=20.0)
    parser.add_argument("--max-iterations", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--cases", nargs="+", choices=[case.name for case in CASES])
    args = parser.parse_args()
    if args.rounds < 3 or args.warmup < 1 or args.target_ms <= 0 or args.max_iterations < 1:
        parser.error("Use at least 3 rounds, 1 warmup, positive target-ms and positive max-iterations.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    baseline, baseline_sha, baseline_hash = load_baseline(args.baseline_ref)
    source = Path(candidate.__file__).read_text(encoding="utf-8").strip()
    environment = {
        "baseline_sha": baseline_sha,
        "baseline_source_sha256": baseline_hash,
        "candidate_sha": git_output("rev-parse", "HEAD"),
        "candidate_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "working_tree_status": git_output("status", "--porcelain"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "tensordict": importlib.metadata.version("tensordict"),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "thread_environment": {
            key: os.environ[key]
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        },
        "device": "cpu",
    }
    print(json.dumps(environment, indent=2), flush=True)
    modules = {"baseline": baseline, "candidate": candidate}
    results = [
        measure(case, modules, args, index)
        for index, case in enumerate(CASES)
        if args.cases is None or case.name in args.cases
    ]
    parameters = vars(args).copy()
    parameters["output_dir"] = str(args.output_dir)
    write_report({"environment": environment, "parameters": parameters, "results": results}, args.output_dir)


if __name__ == "__main__":
    main()
