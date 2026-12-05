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

"""Compare complete historical/current engine postprocessing on synthetic CPU outputs.

Run remotely with python -m scripts.benchmark_engine_postprocess --rounds 7.
This measures the actual postprocess_batch_func, not GPU execution or training
throughput. Input construction, correctness checks and profiling are not timed.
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
import struct
import subprocess
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from types import ModuleType

for _thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from verl.utils.dataset.dataset_utils import DatasetPadMode  # noqa: E402
from verl.utils.tensor import tensordict_utils as tu  # noqa: E402
from verl.workers.engine import utils as candidate  # noqa: E402

BASELINE_REF = "acaee214fc1a9af4802718effb02e6995a30dfab"
SOURCE_PATH = "verl/workers/engine/utils.py"
REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Case:
    name: str
    batch_size: int
    micro_batches: int
    mean_length: int
    kind: str = "scalar"
    fields: int = 1
    dynamic: bool = True
    identity: bool = False
    mixed_dtype: bool = False
    tuple_indices: bool = False


CASES = (
    Case("scalar_b1_p1", 1, 1, 128),
    Case("scalar_b4_p1", 4, 1, 128),
    Case("scalar_b4_p4", 4, 4, 128),
    Case("scalar_b32_p1", 32, 1, 128),
    Case("scalar_b32_p8", 32, 8, 128),
    Case("scalar_b128_p8", 128, 8, 128),
    Case("scalar_b512_p8", 512, 8, 128),
    Case("scalar_b2048_p8", 2048, 8, 128),
    Case("scalar_b512_p32", 512, 32, 128),
    Case("scalar_b128_p8_l512", 128, 8, 512),
    Case("scalar_b512_p8_l512", 512, 8, 512),
    Case("three_fields_b128", 128, 8, 128, fields=3),
    Case("three_fields_b512", 512, 8, 512, fields=3),
    Case("three_fields_b2048", 2048, 32, 128, fields=3),
    Case("teacher_b32_p8", 32, 8, 128, kind="teacher"),
    Case("teacher_b128_p8_l512", 128, 8, 512, kind="teacher"),
    Case("teacher_b512_p32_l512", 512, 32, 512, kind="teacher"),
    Case("router_b32_p8", 32, 8, 128, kind="router"),
    Case("router_b128_p8_l512", 128, 8, 512, kind="router"),
    Case("nonlast_ragged_b128", 128, 8, 512, kind="nonlast"),
    Case("identity_b128", 128, 8, 128, identity=True),
    Case("static_b128", 128, 8, 128, dynamic=False),
    Case("static_three_fields_b512", 512, 32, 512, fields=3, dynamic=False),
    Case("loss_metrics_only", 128, 8, 128, kind="none", fields=0),
    Case("empty_output_list", 1, 1, 128, kind="empty", fields=0),
    Case("mixed_dtype_teacher", 128, 8, 128, kind="teacher", mixed_dtype=True),
    Case("tuple_indices_fallback", 128, 8, 128, tuple_indices=True),
)


def git_output(*args: str, strip: bool = True) -> str:
    output = subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True, encoding="utf-8")
    return output.strip() if strip else output


def load_baseline(ref: str) -> tuple[ModuleType, str, str]:
    """Load the complete historical engine module without changing the checkout."""
    sha = git_output("rev-parse", f"{ref}^{{commit}}")
    source = git_output("show", f"{sha}:{SOURCE_PATH}", strip=False)
    module = ModuleType("_benchmark_upstream_engine_utils")
    module.__file__ = f"git:{sha}/{SOURCE_PATH}"
    module.__package__ = "verl.workers.engine"
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module, sha, hashlib.sha256(source.encode()).hexdigest()


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    # numpy() changes storage resizability. Hash a copy to leave the actual
    # benchmark inputs untouched, including noncontiguous row views.
    return tensor.detach().contiguous().clone().reshape(-1).view(torch.uint8).numpy().tobytes()


def make_inputs(case: Case, seed: int):
    """Build genuine per-microbatch jagged outputs, losses and metrics outside timing."""
    generator = torch.Generator().manual_seed(seed)
    lengths = torch.randint(
        case.mean_length // 2, case.mean_length * 3 // 2 + 1, (case.batch_size,), generator=generator
    )
    lengths = lengths.tolist()
    order = (
        list(range(case.batch_size))
        if case.identity
        else torch.randperm(case.batch_size, generator=generator).tolist()
    )
    assert case.batch_size % case.micro_batches == 0
    size = case.batch_size // case.micro_batches
    indices = [order[start : start + size] for start in range(0, case.batch_size, size)]
    names = {
        "scalar": ["log_probs", "entropy", "values"][: case.fields],
        "teacher": ["teacher_topk_log_probs"],
        "router": ["routed_experts"],
        "nonlast": ["position_ids"],
        "none": [],
        "empty": [],
    }[case.kind]
    ragged_dim = 2 if case.kind == "nonlast" else 1
    rows_by_field = {}
    for field_index, name in enumerate(names):
        rows = []
        for row_index, length in enumerate(lengths):
            if case.kind == "router":
                row = torch.randint(0, 128, (length, 16, 4), dtype=torch.int16, generator=generator)
            elif case.kind == "nonlast":
                row = torch.arange(length).expand(3, -1).clone() + row_index * 7
            else:
                shape = (length, 32) if case.kind == "teacher" else (length,)
                row = torch.randn(shape, generator=generator) + row_index / 16 + field_index
            rows.append(row)
        rows_by_field[name] = rows

    output_list = []
    for rank, row_ids in enumerate(indices):
        entry = {}
        if names:
            fields = {}
            for name, rows in rows_by_field.items():
                selected = [rows[row_id] for row_id in row_ids]
                if case.mixed_dtype and rank % 2:
                    selected = [row.to(torch.float64) for row in selected]
                fields[name] = tu.nested_tensor_from_tensor_list(selected, ragged_idx=ragged_dim)
            entry["model_output"] = fields
        entry["loss"] = torch.tensor(rank / max(case.micro_batches, 1), dtype=torch.float32)
        entry["metrics"] = {"tokens": sum(lengths[row_id] for row_id in row_ids), "scale": rank + 0.5}
        if rank % 2 == 0:
            entry["metrics"]["even_rank"] = rank
        output_list.append(entry)
    if case.kind == "empty":
        output_list = []
    if case.tuple_indices:
        indices = tuple(tuple(part) for part in indices)
    if not case.dynamic:
        indices = None
    data = TensorDict({}, batch_size=[case.batch_size])
    tu.assign_non_tensor_data(data, "use_dynamic_bsz", case.dynamic)
    tu.assign_non_tensor_data(data, "pad_mode", DatasetPadMode.NO_PADDING)

    fingerprint = hashlib.sha256(json.dumps({"case": asdict(case), "lengths": lengths, "indices": indices}).encode())
    field_info = {}
    for name in names:
        shards = [entry["model_output"][name] for entry in output_list]
        for shard in shards:
            fingerprint.update(str(shard.dtype).encode())
            fingerprint.update(tensor_bytes(shard.values()))
            fingerprint.update(tensor_bytes(shard.offsets()))
        field_info[name] = {
            "ragged_dim": ragged_dim,
            "row_shape": {"scalar": "[L]", "teacher": "[L,32]", "router": "[L,16,4]", "nonlast": "[3,L]"}[
                case.kind
            ],
            "shard_dtypes": [str(shard.dtype) for shard in shards],
            "value_bytes": sum(shard.values().numel() * shard.values().element_size() for shard in shards),
        }
    metadata = {
        "input_sha256": fingerprint.hexdigest(),
        "lengths_sha256": hashlib.sha256(json.dumps(lengths).encode()).hexdigest(),
        "total_tokens": sum(lengths),
        "min_length": min(lengths),
        "max_length": max(lengths),
        "fields": field_info,
        "input_requires_grad": False,
        "loss_and_metrics": case.kind != "empty",
    }
    return (output_list, indices, data), metadata


def assert_tensor_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype and actual.device == expected.device
    assert actual.layout == expected.layout and actual.is_nested == expected.is_nested
    if actual.is_nested:
        assert actual.size(0) == expected.size(0) and actual.dim() == expected.dim()
        assert actual._ragged_idx == expected._ragged_idx
        assert actual.is_contiguous() == expected.is_contiguous()
        assert_tensor_equal(actual.values(), expected.values())
        assert_tensor_equal(actual.offsets(), expected.offsets())
        assert actual.lengths() is None and expected.lengths() is None
        for attr in ("_min_seqlen_tensor", "_max_seqlen_tensor"):
            assert_output_equal(getattr(actual, attr, None), getattr(expected, attr, None))
        for left, right in zip(actual.unbind(), expected.unbind(), strict=True):
            assert_tensor_equal(left, right)
    else:
        assert actual.shape == expected.shape
        actual_bytes = actual.detach().contiguous().reshape(-1).view(torch.uint8)
        expected_bytes = expected.detach().contiguous().reshape(-1).view(torch.uint8)
        assert torch.equal(actual_bytes, expected_bytes)


def assert_output_equal(actual, expected) -> None:
    """Compare every model-output row, loss and metric; avoid jagged symbolic-ID equality."""
    if isinstance(expected, torch.Tensor):
        assert_tensor_equal(actual, expected)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict) and list(actual) == list(expected)
        for key in expected:
            assert_output_equal(actual[key], expected[key])
    elif isinstance(expected, list | tuple):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_output_equal(left, right)
    elif isinstance(expected, float):
        assert struct.pack("!d", actual) == struct.pack("!d", expected)
    else:
        assert actual == expected


def assert_independent_storage(output: dict, inputs: list) -> None:
    source_pointers = {
        buffer.untyped_storage().data_ptr()
        for entry in inputs
        for tensor in entry.get("model_output", {}).values()
        for buffer in (tensor.values(), tensor.offsets())
    }
    for tensor in output["model_output"].values():
        for buffer in (tensor.values(), tensor.offsets()):
            if buffer.numel():
                assert buffer.untyped_storage().data_ptr() not in source_pointers


def timed_block(call, iterations: int) -> float:
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        start = time.perf_counter_ns()
        for _ in range(iterations):
            output = call()
        elapsed = time.perf_counter_ns() - start
        del output
    finally:
        if gc_was_enabled:
            gc.enable()
    return elapsed / iterations / 1e6


def profile_call(call) -> dict:
    """One separate CPU profile with pack counts; these counters never enter timing."""
    original = tu.nested_tensor_from_tensor_list
    counts: dict = {"pack_calls": 0, "pack_input_logical_value_bytes": 0}

    def record_pack(tensors, *args, **kwargs):
        counts["pack_calls"] += 1
        counts["pack_input_logical_value_bytes"] += sum(tensor.numel() * tensor.element_size() for tensor in tensors)
        return original(tensors, *args, **kwargs)

    tu.nested_tensor_from_tensor_list = record_pack
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profiler:
            output = call()
        del output
    finally:
        tu.nested_tensor_from_tensor_list = original
    counts["aten_events"] = {
        event.key: {"count": event.count, "self_cpu_memory_usage_bytes": event.self_cpu_memory_usage}
        for event in profiler.key_averages()
        if event.key in ("aten::cat", "aten::empty", "aten::empty_strided", "aten::copy_")
    }
    counts["memory_note"] = (
        "Profiler allocation accounting and logical pack input bytes; neither is peak memory or RSS."
    )
    return counts


def measure(case: Case, modules: dict, args, index: int) -> dict:
    inputs, metadata = make_inputs(case, args.seed + index)
    calls = {name: partial(module.postprocess_batch_func, *inputs) for name, module in modules.items()}
    expected, actual = calls["baseline"](), calls["candidate"]()
    assert_output_equal(actual, expected)
    assert_independent_storage(expected, inputs[0])
    assert_independent_storage(actual, inputs[0])
    del expected, actual
    iterations = {}
    for label, call in calls.items():
        warmup_ms = timed_block(call, args.warmup)
        iterations[label] = min(args.max_iterations, max(1, math.ceil(args.target_ms / warmup_ms)))
    rounds = []
    for round_index in range(args.rounds):
        order = ["baseline", "candidate"] if round_index % 2 == 0 else ["candidate", "baseline"]
        samples = {
            label: {"ms_per_call": timed_block(calls[label], iterations[label]), "iterations": iterations[label]}
            for label in order
        }
        rounds.append(
            {
                "round": round_index,
                "order": order,
                "samples": samples,
                "paired_speedup": samples["baseline"]["ms_per_call"] / samples["candidate"]["ms_per_call"],
            }
        )
    statistics = {}
    for label in calls:
        values = [row["samples"][label]["ms_per_call"] for row in rounds]
        statistics[label] = {
            "median_ms": float(np.median(values)),
            "p10_ms": float(np.percentile(values, 10)),
            "p90_ms": float(np.percentile(values, 90)),
            "samples_ms": values,
            "iterations_per_round": iterations[label],
        }
    speedup = statistics["baseline"]["median_ms"] / statistics["candidate"]["median_ms"]
    profiles = {label: profile_call(call) for label, call in calls.items()} if case.name in args.profile_cases else None
    print(
        f"{case.name}: baseline={statistics['baseline']['median_ms']:.4f} ms, "
        f"candidate={statistics['candidate']['median_ms']:.4f} ms, speedup={speedup:.3f}x",
        flush=True,
    )
    return {
        "case": asdict(case),
        "input": metadata,
        "correctness": "exact_rows_offsets_dtype_layout_caches_losses_metrics_and_independent_output_storage",
        "statistics": statistics,
        "speedup": speedup,
        "speedup_definition": "ratio_of_baseline_and_candidate_medians_within_this_process",
        "paired_round_speedup_median": float(np.median([row["paired_speedup"] for row in rounds])),
        "rounds": rounds,
        "cpu_profile": profiles,
    }


def cpu_model() -> str:
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def write_report(report: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    env = report["environment"]
    lines = [
        "# Engine postprocessing CPU benchmark",
        "",
        "Complete postprocess_batch_func on synthetic CPU outputs; not GPU or training throughput measurements.",
        "Baseline is the complete historical module. Construction, correctness checks and profiling are not timed.",
        "Speedup is the ratio of the two medians within this process; raw paired round ratios are also saved.",
        "p10/p90 are block quantiles, not confidence intervals. Fallback and small-case regressions are retained.",
        "Profiler byte counts are allocation accounting / logical pack input volume, not process RSS or peak memory.",
        "",
        f"- Baseline: `{env['baseline_sha']}`; candidate: `{env['candidate_sha']}`.",
        f"- CPU: {env['cpu_model']}; PyTorch: {env['torch']}; TensorDict: {env['tensordict']}.",
        f"- Torch threads: {env['torch_threads']}; interop threads: {env['torch_interop_threads']}.",
        f"- Rounds: {report['parameters']['rounds']}; warmup: {report['parameters']['warmup']}.",
        "",
        "| Case | Baseline ms (p10–p90) | Candidate ms (p10–p90) | Speedup |",
        "|---|---:|---:|---:|",
    ]
    for row in report["results"]:
        cells = [
            f"{row['statistics'][label]['median_ms']:.4f} "
            f"({row['statistics'][label]['p10_ms']:.4f}–{row['statistics'][label]['p90_ms']:.4f})"
            for label in ("baseline", "candidate")
        ]
        lines.append(f"| {row['case']['name']} | {cells[0]} | {cells[1]} | {row['speedup']:.3f}x |")
    for row in report["results"]:
        if row["cpu_profile"]:
            lines.extend(["", f"Separate CPU profile: {row['case']['name']}", "", "```json"])
            lines.extend([json.dumps(row["cpu_profile"], indent=2), "```"])
    lines.extend(
        ["", "Full inputs, hashes, environment, raw paired rounds and profiler counters are in benchmark.json.", ""]
    )
    (output_dir / "benchmark.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=BASELINE_REF)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/engine-postprocess-benchmark"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--target-ms", type=float, default=20.0)
    parser.add_argument("--max-iterations", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--cases", nargs="+", choices=[case.name for case in CASES])
    parser.add_argument(
        "--profile-cases", nargs="*", choices=[case.name for case in CASES], default=["teacher_b128_p8_l512"]
    )
    args = parser.parse_args()
    if args.rounds < 3 or args.warmup < 1 or args.target_ms <= 0 or args.max_iterations < 1:
        parser.error("Use at least 3 rounds, 1 warmup, positive target-ms and positive max-iterations.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    baseline, baseline_sha, baseline_hash = load_baseline(args.baseline_ref)
    source = Path(candidate.__file__).read_text(encoding="utf-8")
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
        "torch": torch.__version__,
        "numpy": np.__version__,
        "tensordict": importlib.metadata.version("tensordict"),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "thread_environment": {
            key: os.environ[key] for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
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
