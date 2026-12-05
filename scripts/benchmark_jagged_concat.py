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

"""Compare actual upstream and working-tree CPU jagged concatenation implementations.

Run from an installed checkout with ``python -m scripts.benchmark_jagged_concat``.
The baseline module is loaded verbatim with ``git show``; no simplified reference
algorithm is substituted. Inputs are built outside measurement, verified against
both implementations, and reused for alternating baseline/candidate rounds.

This synthetic module benchmark does not measure end-to-end training speed.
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
import subprocess
import time
import tracemalloc
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from tensordict import TensorDict

from verl.protocol import BatchData
from verl.utils.tensor import tensordict_utils as candidate

BASELINE_REF = "acaee214fc1a9af4802718effb02e6995a30dfab"
SOURCE_PATH = "verl/utils/tensor/tensordict_utils.py"
REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Case:
    name: str
    batch_size: int
    shards: int
    mean_length: int
    ragged_dim: int = 1


CASES = (
    Case("tiny_one_row_per_shard", 8, 8, 4),
    Case("short_128", 128, 8, 32),
    Case("medium_512", 512, 8, 256),
    Case("large_2048", 2048, 8, 256),
    Case("many_shards", 512, 32, 32),
    Case("long_two_shards", 128, 2, 1024),
    Case("position_ids_128", 128, 8, 256, 2),
    Case("position_ids_long_512", 512, 8, 1024, 2),
    # Append new cases to preserve the original cases' seed + index inputs.
    # Hold P=8 and mean length=32 fixed around the small-batch crossover.
    Case("crossover_8", 8, 8, 32),
    Case("crossover_16", 16, 8, 32),
    Case("crossover_32", 32, 8, 32),
    Case("crossover_64", 64, 8, 32),
    Case("single_shard_512", 512, 1, 256),
)
SCOPES = ("concat_nested_tensors", "concat_tensordict", "BatchData.concat")


def git_output(*args: str) -> str:
    """Read repository metadata or historical source without changing the checkout."""
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True, encoding="utf-8").strip()


def load_baseline(ref: str) -> tuple[ModuleType, str, str]:
    """Execute the complete historical module in an independent namespace."""
    sha = git_output("rev-parse", f"{ref}^{{commit}}")
    source = git_output("show", f"{sha}:{SOURCE_PATH}")
    module = ModuleType("_benchmark_upstream_tensordict_utils")
    module.__file__ = f"git:{sha}/{SOURCE_PATH}"
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module, sha, hashlib.sha256(source.encode()).hexdigest()


def make_inputs(case: Case, seed: int) -> tuple[list[torch.Tensor], list[TensorDict], dict]:
    """Build packed CPU shards and realistic mixed-field TensorDicts outside timing."""
    generator = torch.Generator().manual_seed(seed)
    lengths = torch.randint(
        max(1, case.mean_length // 2), case.mean_length * 3 // 2 + 1, (case.batch_size,), generator=generator
    ).tolist()
    if case.ragged_dim == 1:
        primary_rows = [torch.randn(length, generator=generator) for length in lengths]
        primary_name = "log_probs"
    else:
        primary_rows = [torch.arange(length).expand(3, -1).clone() for length in lengths]
        primary_name = "position_ids"
    token_rows = [torch.randint(0, 32000, (length,), generator=generator) for length in lengths]
    nested_shards, td_shards = [], []
    shard_size = case.batch_size // case.shards
    assert shard_size * case.shards == case.batch_size
    for start in range(0, case.batch_size, shard_size):
        stop = start + shard_size
        primary = candidate.nested_tensor_from_tensor_list(primary_rows[start:stop], ragged_idx=case.ragged_dim)
        tokens = candidate.nested_tensor_from_tensor_list(token_rows[start:stop], ragged_idx=1)
        nested_shards.append(primary)
        td_shards.append(
            TensorDict(
                {primary_name: primary, "input_ids": tokens, "scores": torch.arange(start, stop, dtype=torch.float32)},
                batch_size=[shard_size],
            )
        )
    primary_bytes = sum(t.values().numel() * t.values().element_size() for t in nested_shards)
    td_value_bytes = sum(
        (
            value.values().numel() * value.values().element_size()
            if value.is_nested
            else value.numel() * value.element_size()
        )
        for td in td_shards
        for value in td.values()
    )
    metadata = {
        "total_tokens": sum(lengths),
        "min_length": min(lengths),
        "max_length": max(lengths),
        "lengths_sha256": hashlib.sha256(json.dumps(lengths).encode()).hexdigest(),
        "primary_field": primary_name,
        "primary_dtype": str(nested_shards[0].dtype),
        "nested_value_bytes": primary_bytes,
        "tensordict_value_bytes": td_value_bytes,
        "tensordict_nested_fields": 2,
        "tensordict_dense_fields": 1,
        "input_requires_grad": False,
    }
    return nested_shards, td_shards, metadata


@contextmanager
def dispatch_implementation(implementation: ModuleType):
    """Select BatchData's real lazy-import target outside the timed region.

    Only the helper binding is replaced temporarily. BatchData.concat itself is
    always the real implementation, including its dispatch and constructor cost.
    This single-threaded harness restores the binding before the next variant.
    """
    original = candidate.concat_tensordict
    candidate.concat_tensordict = implementation.concat_tensordict
    try:
        yield
    finally:
        candidate.concat_tensordict = original


def call_for(implementation: ModuleType, scope: str, nested_shards, td_shards):
    """Return a callable using the actual requested API."""
    if scope == "concat_nested_tensors":
        function = implementation.concat_nested_tensors
        return lambda: function(nested_shards)
    if scope == "concat_tensordict":
        function = implementation.concat_tensordict
        return lambda: function(td_shards)
    return lambda: BatchData(td_shards).concat()


def assert_equal_outputs(left, right) -> None:
    """Check both data and jagged layout without comparing symbolic shape IDs."""
    if isinstance(left, TensorDict):
        assert isinstance(right, TensorDict)
        assert left.batch_size == right.batch_size
        assert set(left.keys()) == set(right.keys())
        for key in left.keys():
            assert_equal_outputs(left[key], right[key])
        return
    assert left.dtype == right.dtype and left.device == right.device
    assert left.is_nested == right.is_nested
    if left.is_nested:
        assert left._ragged_idx == right._ragged_idx
        assert left.size(0) == right.size(0)
        assert left.is_contiguous() and right.is_contiguous()
        assert torch.equal(left.offsets(), right.offsets())
        assert torch.equal(left.values(), right.values())
        assert left.lengths() is None and right.lengths() is None
    else:
        assert torch.equal(left, right)


def timed_block(call, iterations: int) -> float:
    """Return milliseconds per call, excluding GC collection and input creation."""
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


def measure_case(case: Case, implementations: dict, args, case_index: int) -> list[dict]:
    """Check outputs, warm up, and measure alternating variants on identical inputs."""
    nested_shards, td_shards, metadata = make_inputs(case, args.seed + case_index)
    selected = list(implementations) if args.variant == "compare" else [args.variant]
    results = []
    for scope in SCOPES:
        calls = {label: call_for(impl, scope, nested_shards, td_shards) for label, impl in implementations.items()}

        def context(label, scope=scope):
            return dispatch_implementation(implementations[label]) if scope == "BatchData.concat" else nullcontext()

        with context("baseline"):
            expected = calls["baseline"]()
        with context("candidate"):
            actual = calls["candidate"]()
        assert_equal_outputs(expected, actual)
        del expected, actual

        iterations = {}
        for label in selected:
            with context(label):
                for _ in range(args.warmup):
                    calls[label]()
                elapsed_ms = timed_block(calls[label], 1)
                iterations[label] = min(args.max_iterations, max(1, math.ceil(args.target_ms / elapsed_ms)))

        raw_rounds = []
        for round_index in range(args.rounds):
            order = selected if round_index % 2 == 0 else selected[::-1]
            samples = {}
            for label in order:
                with context(label):
                    ms = timed_block(calls[label], iterations[label])
                samples[label] = {"ms_per_call": ms, "iterations": iterations[label]}
            raw_rounds.append({"round": round_index, "order": order, "samples": samples})

        statistics = {}
        for label in selected:
            values = [row["samples"][label]["ms_per_call"] for row in raw_rounds]
            statistics[label] = {
                "median_ms": float(np.median(values)),
                "p10_ms": float(np.percentile(values, 10)),
                "p90_ms": float(np.percentile(values, 90)),
                "samples_ms": values,
                "iterations_per_round": iterations[label],
            }
            if args.measure_python_memory:
                gc.collect()
                with context(label):
                    tracemalloc.start()
                    output = calls[label]()
                    _, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                del output
                statistics[label]["python_tracemalloc_peak_bytes"] = peak

        speedup = None
        if args.variant == "compare":
            speedup = statistics["baseline"]["median_ms"] / statistics["candidate"]["median_ms"]
        results.append(
            {
                "case": asdict(case),
                "scope": scope,
                "input": metadata,
                "correctness": "equal_values_offsets_dtype_batch_and_fields",
                "statistics": statistics,
                "speedup": speedup,
                "rounds": raw_rounds,
            }
        )
        medians = ", ".join(f"{label}={statistics[label]['median_ms']:.4f} ms" for label in selected)
        print(f"{case.name} / {scope}: {medians}", flush=True)
    return results


def write_report(report: dict, output_dir: Path) -> None:
    """Save machine-readable raw measurements and a readable comparison table."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    environment = report["environment"]
    lines = [
        "# CPU jagged concatenation benchmark",
        "",
        "Synthetic CPU module/dispatch measurements; these are not end-to-end training speedups.",
        "Inputs are constructed outside timing. Each measured case passed exact output comparison.",
        "p10/p90 summarize repeated timing blocks; they are not confidence intervals.",
        "Optional tracemalloc counts Python allocations only, not tensor storage or process RSS.",
        "",
        f"- Baseline: `{environment['baseline_sha']}` (complete source loaded with git show).",
        f"- Candidate HEAD: `{environment['candidate_sha']}`.",
        f"- PyTorch: `{environment['torch']}`; TensorDict: `{environment['tensordict']}`.",
        f"- Torch threads: {environment['torch_threads']}; interop threads: {environment['torch_interop_threads']}.",
        f"- Rounds: {report['parameters']['rounds']}; seed: {report['parameters']['seed']}.",
        "",
        "| Case | API | B / shards / mean length / ragged dim | Baseline ms (p10–p90) "
        "| Candidate ms (p10–p90) | Speedup |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in report["results"]:
        case = row["case"]
        cells = []
        for label in ("baseline", "candidate"):
            stats = row["statistics"].get(label)
            cells.append(f"{stats['median_ms']:.4f} ({stats['p10_ms']:.4f}–{stats['p90_ms']:.4f})" if stats else "—")
        speedup = f"{row['speedup']:.2f}x" if row["speedup"] is not None else "—"
        shape = f"{case['batch_size']} / {case['shards']} / {case['mean_length']} / {case['ragged_dim']}"
        lines.append(f"| {case['name']} | {row['scope']} | {shape} | {cells[0]} | {cells[1]} | {speedup} |")
    lines.extend(["", "Raw timing blocks, input sizes, source hashes, and environment are in `benchmark.json`.", ""])
    (output_dir / "benchmark.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run a repeatable, single-threaded CPU comparison without modifying source files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=BASELINE_REF)
    parser.add_argument("--variant", choices=("compare", "baseline", "candidate"), default="compare")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/jagged-concat-benchmark"))
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--target-ms", type=float, default=50.0)
    parser.add_argument("--max-iterations", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--cases", nargs="+", choices=[case.name for case in CASES])
    parser.add_argument("--measure-python-memory", action="store_true")
    args = parser.parse_args()
    if args.rounds < 7 or args.warmup < 1 or args.target_ms <= 0 or args.max_iterations < 1:
        parser.error("Use at least 7 rounds, 1 warmup, positive target-ms, and positive max-iterations.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    baseline, baseline_sha, baseline_hash = load_baseline(args.baseline_ref)
    implementations = {"baseline": baseline, "candidate": candidate}
    source = Path(candidate.__file__).read_text(encoding="utf-8").strip()
    environment = {
        "baseline_sha": baseline_sha,
        "baseline_source_sha256": baseline_hash,
        "candidate_sha": git_output("rev-parse", "HEAD"),
        "candidate_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "working_tree_status": git_output("status", "--porcelain"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "tensordict": importlib.metadata.version("tensordict"),
        "numpy": np.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "torch_build": torch.__config__.show(),
        "device": "cpu",
    }
    print(json.dumps(environment, indent=2), flush=True)
    results = []
    for index, case in enumerate(CASES):
        if args.cases is None or case.name in args.cases:
            results.extend(measure_case(case, implementations, args, index))
    parameters = vars(args).copy()
    parameters["output_dir"] = str(args.output_dir)
    write_report({"environment": environment, "parameters": parameters, "results": results}, args.output_dir)


if __name__ == "__main__":
    main()
