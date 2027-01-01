# `sharded_p2p` Offline Transfer-Plan Synthesis & Verification Suite

Offline, zero-GPU synthesis, concrete certification, and universal protocol verification for `verl`'s `sharded_p2p` sharded weight-transfer subsystem — with zero edits to production code under `verl/verl/`.

---

## What This Suite Can and Cannot Do

This suite lets you **synthesize, export, capture, and certify** `sharded_p2p` transfer plans offline, without allocating GPUs or loading model weights. It also provides an independent, optional Z3 proof of abstract streaming protocol safety.

| Capability | What It Can Do | What It Cannot Do |
|---|---|---|
| **Synthesize & export** (`gen`) | Compile synthetic post-export metadata and virtual scatter storage through the real production planners; export `.plan.json[.gz]` artifacts from presets, local HF `config.json`, JSON specs, or bounded matrix sweeps | Reproduce native framework export hooks or actual GPU parameter storage; generation alone does not certify a plan |
| **Estimate footprint** (`gen --dry-run`) | Validate configuration, topology, and divisibility; estimate logical tensor bytes, trainer shard counts, and reader target counts before compilation | Predict exact runtime memory consumption, GPU utilization, or RDMA/NVLink transfer throughput |
| **Capture live plans** (Python API) | Convert supplied live planner metadata (`ExportGroup`, `StreamWindow`, `BoxSource`, `ReadBatch`) into portable `.plan.json[.gz]` artifacts for offline certification | Automatically instrument training/inference jobs or establish that captured metadata matches actual tensor payloads |
| **Certify concrete plans** (`check`, `gen --check`, `selftest`) | Run 8 deterministic checks covering schema/type integrity, schedule contracts, source coverage, slab packing, exact mixed-radix byte provenance, demand coverage, and applicable scatter-storage safety | Guarantee correctness beyond the supplied source metadata, demands, and storage descriptors, or verify runtime copy/quantization kernels |
| **Certify schedules** (`DAG-PROGRESS`) | Prove acyclicity and compute critical-path depth (`>= 1`) of the encoded event dependency graph | Guarantee unconditional runtime deadlock freedom, external communicator correctness, scheduler fairness, or eventual completion |
| **Prove abstract protocol safety** (`prove-protocol`) | Establish universal inductive safety via Z3 for all positive `M, N, W, Bw, Bp, Br` and arbitrary legal `slot_of` / `need_read` assignments | Prove implementation refinement, runtime liveness, or correctness of any specific concrete plan |

> **Offline certification is not runtime validation.** This suite does not execute GPU weight transfers, load model weights, benchmark RDMA/NVLink performance, or establish end-to-end numerical equivalence.

### Explicit Trusted Computing Base (TCB)

Applying these offline guarantees to a deployed system requires trusting the following components and assumptions, which this suite does **not** verify:

- **Framework export & binding hooks**: that Megatron, FSDP2, or VeOmni actually populate each exported shard with the tensor slice matching its declared `(name, global_shape, offset, local_shape, dtype)` (and identical payloads across declared replicas), and that vLLM / SGLang bind each `scatter_targets` destination tensor to the right live model parameter.
- **Runtime copy & quantization kernels**: the PyTorch/CUDA implementations of publisher packing and `install_segments` (including transpose/unstack slicing) and numerical quantization arithmetic (e.g., FP8 block scaling or NaN checks).
- **Protocol-to-runtime refinement**: equivalence between the abstract Z3 state machine and the real asynchronous Python/C++/CUDA implementation.
- **Hardware & collective runtime**: physical RDMA/NVLink bit integrity, external collective communicator membership and op signatures, scheduler fairness, final drain completion, and GPU kernel completion.

### Recommended Workflow

Use this suite together with a small-scale (e.g., 2–8 GPU) real end-to-end numerical differential test against a trusted reference (using quantization-appropriate tolerances):

- The **small-scale GPU integration test** empirically tests assumptions outside the proof boundary (real framework export/binding hooks, packing/`install_segments` kernels, and real P2P transport).
- This **offline verification suite** then scales planning, byte-provenance, storage-geometry, and schedule-acyclicity certification to large production topologies (e.g., 64-GPU MoE trainer → 16-GPU rollout) without allocating a cluster.

---

## Quick Start

### Prerequisites

- **Concrete checking & synthesis (`check`, `selftest`, `gen`)**: requires a CPU-capable Python environment with `torch` and `verl` importable. Neither a GPU nor `z3-solver` is required.
- **Artifact I/O & pure verdict predicates (`artifact.py`, `verdict.py`)**: pure Python standard library (zero `torch`, `verl`, or `z3` imports; `verify_artifact()` lazily imports `checks/`).
- **Universal protocol proof (`prove-protocol`, `selftest --with-protocol`)**: optional `z3-solver`.

### Four Common Commands

Run all commands from the `verl/` repository root:

```bash
# 1. Run built-in S1-S5 CPU selftest (export -> reload from disk -> 8 checks + DAG; zero Z3)
python3 -m scripts.sharded_p2p_verify selftest --out-dir /tmp/p2p-selftest

# 2. Synthesize a concrete plan and certify it via disk roundtrip reload
python3 -m scripts.sharded_p2p_verify gen \
  --preset tiny-dense --out /tmp/dense.plan.json.gz --check

# 3. Certify one or more exported .plan.json[.gz] files (or non-recursive directories)
python3 -m scripts.sharded_p2p_verify check /tmp/dense.plan.json.gz --require-install

# 4. Run the standalone universal Z3 protocol safety proof (requires z3-solver)
python3 -m scripts.sharded_p2p_verify prove-protocol
```

---

## How Concrete Plan Certification Works

Every concrete certification (`check`, `gen --check`, `selftest`) passes through a **single authoritative fail-closed gate** in `verdict.py`, running **8 deterministic checks** (`checks/structure.py`, `checks/transport.py`) plus **1 schedule acyclicity certifier** (`checks/dag.py`), with zero Z3 dependency:

| Obligation | What It Verifies | Passing Status |
|---|---|---|
| `PLAN-SCHEMA` | Schema version, strict non-bool `int`/`bool` nested types, `layout_mode` consistency across every slab, non-contradictory `demands` (`default_whole` empty entries; no `boxes` on `SKIP`/`WHOLE`; exact `BOX`/`BOXES` arity), and `semantic_plan_id` integrity | `VALIDATED` |
| `PLAN-SCHED` | Active-only `ExportGroup` contract, 1-to-1 order-preserving `advance_groups` partition, collective lockstep across declaring trainers, and active-shard lifecycle | `VALIDATED` |
| `PLAN-SOURCE` | Reconstructed logical source universe, shard conservation, and complete global tensor coverage (overlapping replicas permitted; metadata consistency checked, payload equality assumed) | `VALIDATED` |
| `PLAN-PACK` | Exact source-to-segment coordinate mapping (`PACK-MAP`), legal `transposed` / `split_gate_up` / `unstack_moe` transforms, slab alignment/bounds/disjointness, and `wire_plan_id` roundtrip through the production wire codec | `VALIDATED` |
| `PLAN-READ` | At most one `ReadPlan` per publisher within each `ReadBatch`, strict `ReadBatch.total_bytes` bounds and exact max-local-end equality, RDMA descriptor bounds, zero concurrent local-buffer write overlaps, and exact descriptor-to-receive-segment byte equality | `VALIDATED` |
| `PLAN-PROVENANCE` | **Symbolic byte-origin identity for arbitrary payloads**: independently derives piecewise-affine local→remote runs via mixed-radix stored coordinates and runs a slope-`+1` sweep proving `P_src(remote + j) == D_dst(local + j)` for every descriptor and every `0 <= j < nbytes` | `PROVED` |
| `PLAN-DEMAND` | Exact N-D box-set coverage against the reconstructed source universe for every reader; no `SKIP` leakage, missing holes, or duplicate delivery | `VALIDATED` |
| `PLAN-INSTALL` | Exact scatter-target coverage of `BOX`/`BOXES` demands, dtype/shape match, stride injectivity, storage bounds, and **byte-disjoint writes** across targets sharing underlying storage regions (conservative alias analysis: shared backing buffers are allowed, overlapping writes are rejected) | `VALIDATED` (or `NOT_APPLICABLE` when no `BOX`/`BOXES` demands exist) |
| `DAG-PROGRESS` | Strict schedule pre-checks (`window_id`, `reader_rank`, `all_rank_groups`, `advance_groups`) plus Kahn topological sort on the encoded event dependency graph proving acyclicity and `1 <= critical_path <= nodes` | `VALIDATED` |

> **`PLAN-INSTALL` and `--require-install`**: `PLAN-INSTALL` returns `NOT_APPLICABLE` **only** when the artifact contains no `BOX`/`BOXES` scatter demands (e.g., WHOLE/SKIP-only plans). By default, `NOT_APPLICABLE` is accepted; pass `--require-install` to require `PLAN-INSTALL == VALIDATED` (in `selftest`, S1–S4 always require `VALIDATED`, while S5 tests WHOLE-only assembly).

### Universal Protocol Proof (`prove-protocol`)

Independent of any concrete artifact, `protocol/` encodes the abstract streaming protocol over symbolic positive parameters `M` (trainers), `N` (readers), `W` (windows), `Bw` (per-window batch-index bound), `Bp` (publisher ring slots), and `Br` (receive ring slots), all `>= 1`, with arbitrary legal `slot_of` and `need_read` functions, and verifies **21 Z3 obligations**:

- **18 UNSAT proofs (`PROVED`)**: base case (`Init => Inv`), 12 inductive transition steps, invariant-to-safety implication (publisher slot non-overwrite, demand-complete ACKs, exclusive 4-state receive-slot ownership & slot-bound DMA completeness, session isolation), and 4 forbidden-transition checks.
- **3 SAT witness controls (`VALIDATED`)**: concurrent multi-peer reads, multi-batch same-peer reads, and a deliberately broken premature-release transition (demonstrating that representative concurrency patterns are admitted and that premature release can violate safety).

Any `unknown` solver result fails certification.

---

## Generating Custom Plans (`gen`)

`gen` drives the real production `sharded_p2p` planners using synthetic post-export metadata and virtual scatter storage.

### Examples

```bash
# Megatron 64-GPU MoE -> Rollout 16-GPU (export, reload from disk, and certify)
python3 -m scripts.sharded_p2p_verify gen \
  --preset tiny-moe --layers 4 --num-experts 16 \
  --train-backend megatron --train-world-size 64 \
  --train-tp 4 --train-pp 2 --train-vpp 2 --train-ep 8 --train-etp 2 \
  --rollout-tp 4 --rollout-pp 2 --rollout-dp 2 --rollout-ep 8 \
  --rollout-ep-layout strided --demand scatter --merged-qkv \
  --bucket-mib 4 --out /tmp/megatron_64to16_moe.plan.json.gz --check

# Read a local HuggingFace model directory (reads config.json only; no weights loaded)
# and estimate footprint & validate topology/divisibility without compiling
python3 -m scripts.sharded_p2p_verify gen \
  --model-path /path/to/local/hf_model_dir \
  --train-backend megatron --train-world-size 64 --train-tp 4 --train-pp 4 --train-ep 8 \
  --rollout-tp 8 --rollout-pp 2 --rollout-ep 8 \
  --dry-run

# Batch matrix sweep with bounded expansion, artifact export, and roundtrip certification
python3 -m scripts.sharded_p2p_verify gen \
  --matrix matrix.json --out-dir /tmp/matrix_plans --check --report /tmp/matrix_summary.json
```

### Configuration Sources, Parallelism Rules & Guardrails

- **Mutually exclusive sources**: `--preset` (`tiny-dense` [default], `tiny-fp8`, `tiny-gpt-oss`, `tiny-gqa`, `tiny-moe`), `--model-path` (alias `--hf-config`, local directory or `config.json` file), `--spec` (JSON object), or `--matrix` (JSON with `cases` and/or `grid`).
- **No silently ignored overrides**: combining `--spec` or `--matrix` with CLI model/topology/planner/resource override flags fails with exit code `2`.
- **`--check` vs. `--dry-run`**:
  - `--check` (alias `--verify`) certifies in memory when no output path is given, or reloads and verifies exact JSON-domain roundtrip identity from disk when `--out` / `--out-dir` is given.
  - Unchecked generation honestly reports `"certification_status": "NOT_RUN"`.
  - `--dry-run` validates config/topology/divisibility and estimates footprint without compiling or writing artifacts; it is mutually exclusive with `--check`, `--out`, and `--out-dir`.
- **Rollout EP convention**: when `rollout_ep > 1`, `rollout_ep == rollout_tp * rollout_dp` (EP shards across the existing `TP × DP` ranks rather than multiplying world size).
- **Resource & matrix guards**: `--max-cases` (default `256`, `--matrix` only) bounds Cartesian grid expansion *before* materialization; `--max-shards` and `--max-targets` (default `500,000` each) guard both heuristic estimates and actual materialized counts (these are plan-size guards, not hard OS memory caps).
- **Path-collision protection**: the CLI rejects detected collisions between any output path (`--out`, `--out-dir` plan files, `selftest` plans, `--report`) and any input file (including `--spec`, `--matrix`, `--model-path` / resolved `config.json`, `grid.model_path`/`hf_config` entries, and `check` inputs, resolving symlinks and hardlinks) as well as output-vs-output collisions.
- **Directory scanning in `check`**: passing a directory to `check` scans `.plan.json` and `.plan.json.gz` files **non-recursively**.

---

## Interpreting Results, JSON Reports & Exit Codes

- **Stdout / stderr contract**: completed commands write **only valid JSON** to `stdout`; suite progress logs and error messages go to `stderr`. Passing `--json` suppresses suite progress logs (it does not silence unrelated third-party library warnings such as PyTorch deprecation warnings).
- **Exit codes**:
  - `0` — command succeeded (and certification/proof passed when requested).
  - `1` — concrete certification or protocol proof failed (JSON failure report emitted on `stdout`, including counterexample details when available).
  - `2` — CLI argument, missing/invalid file, path collision, or missing dependency error (printed to `stderr`; no JSON report is guaranteed).
- **Uniform report shapes**:
  - `check` always returns a batch envelope (`total_artifacts`, `passed`, `failed`, `overall_pass`, `artifacts`) for both 1 and N artifacts.
  - `selftest` uses `--out-dir` `/tmp/sharded_p2p_selftest` by default, writing exported plans to `<out-dir>/plans/` and the summary report to `<out-dir>/selftest_results.json` unless `--report` overrides it; pass `--with-protocol` to include the Z3 proof.
  - `prove-protocol` wraps the proof under `protocol_proof` with top-level `overall_pass`.

---

## Python API

Lightweight imports (`artifact`, `verdict`) load eagerly with zero `torch`/`verl`/`z3` dependencies; heavy subsystems (`checks`, `synthesis`, `protocol`) resolve lazily on attribute access.

```python
from scripts.sharded_p2p_verify import (
    config_from_dict,
    generate_plan,
    is_protocol_proof_passed,
    load_artifact,
    prove_protocol,
    verify_artifact,
    verify_saved_artifact_roundtrip,
)

# 1. Certify any exported .plan.json[.gz] (8 checks + DAG-PROGRESS)
art = load_artifact("/tmp/dense.plan.json.gz")
cert = verify_artifact(art, require_install_validated=True)
assert cert["overall_pass"]

# 2. Synthesize a plan, save it, and certify via lossless disk roundtrip
cfg = config_from_dict({"scenario": "demo_dense", "preset": "tiny-dense"})
art, summary = generate_plan(cfg, out_path="/tmp/demo_dense.plan.json.gz")
rt_cert = verify_saved_artifact_roundtrip(art, "/tmp/demo_dense.plan.json.gz")
assert rt_cert["overall_pass"] and rt_cert["roundtrip_exact"]

# 3. Run the standalone universal Z3 protocol proof (requires z3-solver)
proof = prove_protocol()
assert is_protocol_proof_passed(proof)
```

### Live-Plan Capture Bridges (`capture.py`)

There is no separate `capture` CLI subcommand; live plans are captured programmatically from Python via `scripts.sharded_p2p_verify.capture`:

- `build_artifact_from_live_plan(...)` — wraps already-compiled `ExportGroup`s, `StreamWindow`s, `BoxSource`/demands, and `ReadBatch`es into a `TransferPlanArtifact` (also callable via `TransferPlanArtifact.from_live_plan(...)`).
- `compile_and_capture_plan(...)` — runs the production `sharded_p2p` stream/read planners on supplied `ExportGroup`s and `BoxSource`s and returns `(artifact, windows, reader_batches)`.

Note: `check_transfer_plan(artifact)` runs only the 8 plan checks; call `verify_artifact(artifact)` to run both the 8 checks and `DAG-PROGRESS` through the authoritative fail-closed verdict gate.

---

## Architecture & Module Layout

```text
Synthetic model/topology ──→ synthesis/ ──→ production planners ──┐
Existing live plan ──────────────────────→ capture.py ────────────┤
                                                                  ↓
                                                           artifact.py
                                                                  ↓
                                                checks/ (8 checks + DAG)
                                                                  ↓
                                                verdict.py ──→ certification

Abstract protocol ──→ protocol/ + Z3 ────────→ verdict.py ──→ proof verdict
```

```text
scripts/sharded_p2p_verify/
├── README.md            # This document
├── __init__.py          # Eager stdlib exports (artifact/verdict) + lazy heavy exports
├── __main__.py          # Package entrypoint delegating to cli.main()
├── cli.py               # Unified 4-subcommand CLI (gen / check / selftest / prove-protocol)
├── artifact.py          # Pure-stdlib TransferPlanArtifact, dtype table, magic-byte gzip I/O, check-ID contract
├── capture.py           # Production planner capture bridges + built-in S1-S5 CPU fixtures
├── verdict.py           # Single authoritative fail-closed leaf predicates, verify_artifact(), roundtrip gate
├── checks/              # Concrete plan checks (zero Z3; never imports synthesis/capture/protocol)
│   ├── __init__.py
│   ├── geometry.py      # N-D box/interval, mixed-radix, MoE expansion, stride/alias math, report types
│   ├── structure.py     # PLAN-SCHEMA, PLAN-SCHED, PLAN-SOURCE, PLAN-PACK
│   ├── transport.py     # PLAN-READ, PLAN-PROVENANCE, PLAN-DEMAND, PLAN-INSTALL + check_transfer_plan()
│   └── dag.py           # Standalone concrete schedule DAG acyclicity & critical path (DAG-PROGRESS)
├── synthesis/           # Synthetic plan compiler (synthesizes only; never renders PASS/FAIL)
│   ├── __init__.py
│   ├── config.py        # ModelSpec, PlanGenConfig, PRESETS, local HF config.json parsing
│   ├── topology.py      # Megatron / FSDP2 / VeOmni / Rollout rank tables & logical inventory
│   ├── builders.py      # Trainer ExportGroups + Rollout demands & virtual scatter storage
│   └── runner.py        # Single-pass topology/inventory resolution, dry-run validation, bounded matrix runner
└── protocol/            # Standalone universal Z3 protocol proof (lazy Z3; zero artifact coupling)
    ├── __init__.py
    ├── model.py         # Symbolic state, Init/Inv/Safety, and 12 transitions
    └── proof.py         # 21 obligations (18 UNSAT proofs + 3 SAT controls)
```

### Dependency Discipline

- **Pure stdlib core**: `artifact.py` and the pure leaf predicates in `verdict.py` have zero `torch`, `verl`, or `z3` imports.
- **Strict one-way DAG**: inside `checks/`, dependencies flow strictly `transport -> structure -> geometry` (with `dag` standalone); `checks/` never imports `synthesis`, `capture`, `protocol`, or `z3`.
- **Single certification authority**: `verdict.py` owns all PASS/FAIL leaf predicates, concrete certification, saved-artifact roundtrip identity checks, and `selftest` aggregation. The concrete checker and the universal Z3 protocol proof are completely decoupled.
