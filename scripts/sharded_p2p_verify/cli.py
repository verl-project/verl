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
"""Unified 4-subcommand offline CLI for ``sharded_p2p`` plan synthesis, certification & protocol proof.

Subcommands:
  - ``gen``:            Synthesize custom ``.plan.json[.gz]`` artifacts (single or ``--matrix``),
                        estimate footprint (``--dry-run``), or certify via the single authoritative
                        gate (``--check``).
  - ``check``:          Certify one or more exported ``.plan.json[.gz]`` files or directories
                        (8-check byte provenance + schedule DAG acyclicity; zero Z3).
  - ``selftest``:       Export, reload, and certify all 5 built-in CPU fixtures (S1–S5),
                        optionally also running the standalone Z3 protocol proof (``--with-protocol``).
  - ``prove-protocol``: Run the standalone universal Z3 inductive safety proof over ALL
                        ``M, N, W, Bw, Bp, Br >= 1`` (18 UNSAT proofs + 3 SAT controls).

Exit codes:
  0 = pass / success
  1 = verification or proof failed
  2 = CLI argument, input file, or environment dependency error

Stdout/stderr contract:
  stdout emits ONLY valid JSON; human-readable progress & error messages go to stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from .artifact import SCHEMA_VERSION, load_artifact, save_artifact
from .verdict import (
    EXPECTED_SYNTHETIC_SCENARIOS,
    REPORT_VERSION,
    compute_selftest_verdict,
    is_protocol_proof_passed,
    verify_artifact,
    verify_saved_artifact_roundtrip,
)

# Override flags forbidden when --spec or --matrix is supplied (prevents silent flag ignoring).
_GEN_OVERRIDE_FIELDS: tuple[tuple[str, str], ...] = (
    ("scenario", "--scenario"),
    ("layers", "--layers"),
    ("dense_layers", "--dense-layers"),
    ("hidden_size", "--hidden-size"),
    ("intermediate_size", "--intermediate-size"),
    ("num_heads", "--num-heads"),
    ("num_kv_heads", "--num-kv-heads"),
    ("head_dim", "--head-dim"),
    ("vocab_size", "--vocab-size"),
    ("num_experts", "--num-experts"),
    ("moe_intermediate_size", "--moe-intermediate-size"),
    ("shared_experts", "--shared-experts"),
    ("dtype", "--dtype"),
    ("quant", "--quant"),
    ("block_shape", "--block-shape"),
    ("expert_format", "--expert-format"),
    ("train_backend", "--train-backend"),
    ("train_world_size", "--train-world-size"),
    ("train_dp", "--train-dp"),
    ("train_tp", "--train-tp"),
    ("train_pp", "--train-pp"),
    ("train_cp", "--train-cp"),
    ("train_vpp", "--train-vpp"),
    ("train_ep", "--train-ep"),
    ("train_etp", "--train-etp"),
    ("train_fsdp", "--train-fsdp"),
    ("train_ulysses", "--train-ulysses"),
    ("emit_replicas", "--emit-replicas"),
    ("rollout_world_size", "--rollout-world-size"),
    ("rollout_tp", "--rollout-tp"),
    ("rollout_pp", "--rollout-pp"),
    ("rollout_dp", "--rollout-dp"),
    ("rollout_replicas", "--rollout-replicas"),
    ("rollout_ep", "--rollout-ep"),
    ("rollout_ep_layout", "--rollout-ep-layout"),
    ("demand", "--demand"),
    ("merged_qkv", "--merged-qkv"),
    ("strided_gate_up", "--strided-gate-up"),
    ("bucket_mib", "--bucket-mib"),
    ("bucket_bytes", "--bucket-bytes"),
    ("layout", "--layout"),
    ("align", "--align"),
    ("num_buffers", "--num-buffers"),
    ("recv_buffers", "--recv-buffers"),
    ("deterministic_order", "--deterministic-order"),
    ("max_targets", "--max-targets"),
    ("max_shards", "--max-shards"),
)


def _git_info() -> dict[str, str]:
    repo = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True).strip()
        branch = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
        return {"commit": commit, "branch": branch}
    except Exception:
        return {"commit": "unknown", "branch": "unknown"}


def _require_nonempty_path(raw: Optional[str], flag: str) -> Optional[str]:
    if raw is None:
        return None
    if not str(raw).strip():
        raise ValueError(f"{flag} path cannot be empty")
    return str(raw)


def _paths_collide(a: Path, b: Path) -> bool:
    ra = a.expanduser().resolve(strict=False)
    rb = b.expanduser().resolve(strict=False)
    if ra == rb:
        return True
    try:
        if ra.exists() and rb.exists() and os.path.samefile(ra, rb):
            return True
    except OSError:
        pass
    return False


def _resolve_hf_input_paths(raw: Optional[str]) -> list[Path]:
    if raw is None:
        return []
    p = Path(raw)
    out = [p]
    if p.is_dir():
        out.append(p / "config.json")
    return out


def _collect_model_paths_from_obj(obj: Any) -> list[Path]:
    found: list[Path] = []
    if isinstance(obj, dict):
        for k in ("model_path", "hf_config"):
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                found.extend(_resolve_hf_input_paths(v))
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and item.strip():
                        found.extend(_resolve_hf_input_paths(item))
        for val in obj.values():
            found.extend(_collect_model_paths_from_obj(val))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_collect_model_paths_from_obj(item))
    return found


def _assert_no_path_collisions(
    outputs: Sequence[tuple[str, Path]],
    inputs: Sequence[Path] = (),
) -> None:
    """Verify no output path overwrites any input path, another output path, or an existing directory."""
    for label, out_p in outputs:
        if out_p.exists() and out_p.is_dir():
            raise ValueError(f"{label} path {str(out_p)!r} points to an existing directory")
        for in_p in inputs:
            if _paths_collide(out_p, in_p):
                raise ValueError(
                    f"{label} path {str(out_p)!r} collides with input file {str(in_p)!r} "
                    f"and would overwrite it."
                )
    for i in range(len(outputs)):
        lbl_a, pa = outputs[i]
        for j in range(i + 1, len(outputs)):
            lbl_b, pb = outputs[j]
            if _paths_collide(pa, pb):
                raise ValueError(
                    f"{lbl_a} path {str(pa)!r} collides with {lbl_b} path {str(pb)!r} "
                    f"and would overwrite it."
                )


def _emit_report(payload: dict[str, Any], *, report_path: Optional[str] = None) -> None:
    text = json.dumps(payload, indent=2)
    if report_path is not None:
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)


def _collect_artifact_paths(raw_paths: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for raw in raw_paths:
        if not str(raw).strip():
            raise ValueError("Artifact path cannot be empty")
        p = Path(raw)
        if p.is_dir():
            found = sorted(
                f
                for f in p.iterdir()
                if f.is_file() and (f.name.endswith(".plan.json") or f.name.endswith(".plan.json.gz"))
            )
            if not found:
                raise FileNotFoundError(f"No .plan.json[.gz] files found in directory: {p}")
            paths.extend(found)
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Artifact path not found: {p}")
    return paths


def _summarize_cert(cert: dict[str, Any]) -> dict[str, Any]:
    pc = cert["plan_check"]
    dag = cert["schedule_dag"]
    obs = pc.get("obligations", [])
    summary: dict[str, Any] = {
        "overall_pass": cert["overall_pass"],
        "plan_check_passed": cert["plan_check_passed"],
        "schedule_dag_passed": cert["schedule_dag_passed"],
        "bytes_provenance_proved": pc.get("stats", {}).get("bytes_provenance_proved", 0),
        "plan_check_wall_time_s": pc.get("stats", {}).get("wall_time_s", 0.0),
        "dag_status": dag.get("status"),
        "dag_nodes": dag.get("nodes", 0),
        "dag_critical_path": dag.get("critical_path"),
        "obligations": {o["obligation_id"]: o["status"] for o in obs},
    }
    if "roundtrip_exact" in cert:
        summary["roundtrip_exact"] = cert["roundtrip_exact"]
    if "roundtrip_error" in cert:
        summary["roundtrip_error"] = cert["roundtrip_error"]
    failed = [
        {"id": o["obligation_id"], "status": o["status"], "summary": o["summary"], "counterexample": o["counterexample"]}
        for o in obs
        if o["status"] not in ("PROVED", "VALIDATED", "NOT_APPLICABLE")
    ]
    if failed:
        summary["failed_obligations"] = failed
    return summary


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _cmd_check(args: argparse.Namespace) -> int:
    _require_nonempty_path(args.report, "--report")
    paths = _collect_artifact_paths(args.paths)
    outputs = [("--report", Path(args.report))] if args.report is not None else []
    _assert_no_path_collisions(outputs, inputs=paths)
    results: list[dict[str, Any]] = []
    for p in paths:
        art = load_artifact(p)
        cert = verify_artifact(art, require_install_validated=args.require_install)
        cert["artifact_path"] = str(p)
        results.append(cert)
        if not args.json:
            status = "PASS" if cert["overall_pass"] else "FAIL"
            prov = cert["plan_check"]["stats"].get("bytes_provenance_proved", 0)
            print(
                f"[check] {status} {p} (scenario={cert['scenario']}, prov={prov:,}B, dag={cert['schedule_dag']['status']})",
                file=sys.stderr,
            )

    passed = sum(1 for r in results if r["overall_pass"])
    failed = len(results) - passed
    envelope = {
        "report_version": REPORT_VERSION,
        "command": "check",
        "require_install_validated": bool(args.require_install),
        "total_artifacts": len(results),
        "passed": passed,
        "failed": failed,
        "overall_pass": failed == 0,
        "artifacts": results,
    }
    _emit_report(envelope, report_path=args.report)
    return 0 if failed == 0 else 1


def _cmd_prove_protocol(args: argparse.Namespace) -> int:
    _require_nonempty_path(args.report, "--report")
    outputs = [("--report", Path(args.report))] if args.report is not None else []
    _assert_no_path_collisions(outputs)
    try:
        import z3  # noqa: F401
    except ImportError:
        print(
            "[prove-protocol ERROR] z3-solver is required for universal protocol proofs; "
            "install z3-solver (concrete plan 'check' and 'selftest' do not require Z3).",
            file=sys.stderr,
        )
        return 2

    from .protocol import prove_protocol

    if not args.json:
        print("[prove-protocol] Running universal Z3 inductive safety proof (18 UNSAT proofs + 3 SAT controls)...", file=sys.stderr)
    proof = prove_protocol()
    ok = is_protocol_proof_passed(proof)
    payload = {
        "report_version": REPORT_VERSION,
        "command": "prove-protocol",
        "overall_pass": ok,
        "protocol_proof": proof,
    }
    if not args.json:
        print(
            f"[prove-protocol] {'PASS' if ok else 'FAIL'} ({len(proof['obligations'])} obligations, {proof['wall_time_s']}s)",
            file=sys.stderr,
        )
    _emit_report(payload, report_path=args.report)
    return 0 if ok else 1


def _cmd_selftest(args: argparse.Namespace) -> int:
    _require_nonempty_path(args.out_dir, "--out-dir")
    _require_nonempty_path(args.report, "--report")
    out_dir = Path(args.out_dir)
    plans_dir = out_dir / "plans"
    default_report = args.report if args.report is not None else str(out_dir / "selftest_results.json")
    selftest_outputs = [
        ("selftest plan", plans_dir / f"{name}.plan.json") for name in sorted(EXPECTED_SYNTHETIC_SCENARIOS)
    ] + [("--report", Path(default_report))]
    _assert_no_path_collisions(selftest_outputs)

    if args.with_protocol:
        try:
            import z3  # noqa: F401
        except ImportError:
            print(
                "[selftest ERROR] --with-protocol requires z3-solver; omit --with-protocol for zero-Z3 selftest.",
                file=sys.stderr,
            )
            return 2

    from .capture import build_synthetic_scenarios

    plans_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if not args.json:
        print("[selftest] Exporting, reloading, and certifying S1–S5 synthetic fixtures...", file=sys.stderr)

    scenario_results: list[dict[str, Any]] = []
    for art in build_synthetic_scenarios():
        saved = save_artifact(art, plans_dir / f"{art.scenario}.plan.json")
        cert = verify_saved_artifact_roundtrip(art, saved)
        cert["metadata"] = art.metadata
        scenario_results.append(cert)
        if not args.json:
            prov = cert["plan_check"]["stats"]["bytes_provenance_proved"]
            ms = cert["plan_check"]["stats"]["wall_time_s"] * 1000.0
            print(
                f"  - {art.scenario}: {'PASS' if cert['overall_pass'] else 'FAIL'} "
                f"(prov={prov:,}B, {ms:.2f}ms, dag={cert['schedule_dag']['status']}, "
                f"roundtrip={cert['roundtrip_exact']})",
                file=sys.stderr,
            )

    protocol_block: Optional[dict[str, Any]] = None
    if args.with_protocol:
        from .protocol import prove_protocol

        if not args.json:
            print("[selftest] Running standalone universal Z3 protocol proof (--with-protocol)...", file=sys.stderr)
        protocol_block = prove_protocol()
        if not args.json:
            ok_p = is_protocol_proof_passed(protocol_block)
            print(
                f"  - protocol_proof: {'PASS' if ok_p else 'FAIL'} "
                f"({len(protocol_block['obligations'])} obligations, {protocol_block['wall_time_s']}s)",
                file=sys.stderr,
            )

    report: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "command": "selftest",
        "git": _git_info(),
        "host": platform.node(),
        "python": platform.python_version(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "protocol_requested": bool(args.with_protocol),
        "scenarios": scenario_results,
        "protocol_proof": protocol_block,
        "total_wall_time_s": round(time.perf_counter() - t0, 3),
    }
    verdict = compute_selftest_verdict(report)
    report["verdict"] = verdict
    report["overall_pass"] = verdict["overall_pass"]

    _emit_report(report, report_path=default_report)
    if not args.json:
        print(
            f"[selftest] OVERALL VERDICT: {'PASS' if verdict['overall_pass'] else 'FAIL'} -> {json.dumps(verdict)}",
            file=sys.stderr,
        )
    return 0 if verdict["overall_pass"] else 1


def _cmd_gen(args: argparse.Namespace) -> int:
    _require_nonempty_path(args.spec, "--spec")
    _require_nonempty_path(args.matrix, "--matrix")
    _require_nonempty_path(args.model_path, "--model-path")
    _require_nonempty_path(args.out, "--out")
    _require_nonempty_path(args.out_dir, "--out-dir")
    _require_nonempty_path(args.report, "--report")

    if args.require_install and not args.check:
        raise ValueError("--require-install requires --check")

    if args.dry_run and (args.out is not None or args.out_dir is not None):
        raise ValueError("--out/--out-dir cannot be used with --dry-run (dry-run does not write plan artifacts)")

    if args.matrix is not None:
        if args.out is not None:
            raise ValueError("--out is for single plans; use --out-dir with --matrix")
    else:
        if args.out_dir is not None:
            raise ValueError("--out-dir is for --matrix; use --out for single plans")
        if args.max_cases is not None:
            raise ValueError("--max-cases is only valid with --matrix")

    if args.spec is not None or args.matrix is not None:
        bad_flags = [flag for attr, flag in _GEN_OVERRIDE_FIELDS if getattr(args, attr) is not None]
        if bad_flags:
            src_flag = "--spec" if args.spec is not None else "--matrix"
            raise ValueError(
                f"Override flags {bad_flags} cannot be combined with {src_flag} "
                f"(edit the JSON file directly so overrides are never silently ignored)."
            )

    from .synthesis import config_from_dict, estimate_plan_footprint, expand_matrix_configs, generate_plan

    if args.matrix is not None:
        max_cases = 256 if args.max_cases is None else args.max_cases
        matrix_raw = json.loads(Path(args.matrix).read_text(encoding="utf-8"))
        configs = expand_matrix_configs(
            args.matrix,
            max_cases=max_cases,
            validate_filenames=(args.out_dir is not None),
        )
        out_base = Path(args.out_dir) if args.out_dir is not None else None
        matrix_inputs: list[Path] = [Path(args.matrix)] + _collect_model_paths_from_obj(matrix_raw)
        matrix_outputs: list[tuple[str, Path]] = []
        if out_base is not None:
            matrix_outputs.extend(("--out-dir plan", out_base / f"{cfg.scenario}.plan.json.gz") for cfg in configs)
        if args.report is not None:
            matrix_outputs.append(("--report", Path(args.report)))
        _assert_no_path_collisions(matrix_outputs, inputs=matrix_inputs)
        if out_base is not None and not args.dry_run:
            out_base.mkdir(parents=True, exist_ok=True)

        cases_out: list[dict[str, Any]] = []
        failed_count = 0
        for cfg in configs:
            if args.dry_run:
                cases_out.append(estimate_plan_footprint(cfg))
                continue
            art_out = (out_base / f"{cfg.scenario}.plan.json.gz") if out_base is not None else None
            art, summary = generate_plan(cfg, out_path=art_out)
            if args.check:
                cert = (
                    verify_saved_artifact_roundtrip(art, art_out, require_install_validated=args.require_install)
                    if art_out is not None
                    else verify_artifact(art, require_install_validated=args.require_install)
                )
                summary["certification_status"] = "PASS" if cert["overall_pass"] else "FAIL"
                summary["certification"] = _summarize_cert(cert)
                if not cert["overall_pass"]:
                    failed_count += 1
            else:
                summary["certification_status"] = "NOT_RUN"
            cases_out.append(summary)

        if args.check:
            cert_status = "PASS" if failed_count == 0 else "FAIL"
        else:
            cert_status = "NOT_RUN"

        payload: dict[str, Any] = {
            "report_version": REPORT_VERSION,
            "command": "gen",
            "mode": "matrix",
            "matrix_file": str(args.matrix),
            "dry_run": bool(args.dry_run),
            "total_cases": len(cases_out),
            "certification_status": cert_status,
            "cases": cases_out,
        }
        if args.check:
            payload["passed"] = len(cases_out) - failed_count
            payload["failed"] = failed_count
            payload["overall_pass"] = failed_count == 0
        _emit_report(payload, report_path=args.report)
        return 0 if (not args.check or failed_count == 0) else 1

    # Single plan mode
    single_inputs: list[Path] = _resolve_hf_input_paths(args.model_path)
    single_outputs: list[tuple[str, Path]] = []
    if args.out is not None:
        single_outputs.append(("--out", Path(args.out)))
    if args.report is not None:
        single_outputs.append(("--report", Path(args.report)))

    if args.spec is not None:
        single_inputs.append(Path(args.spec))
        spec_dict = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        if not isinstance(spec_dict, dict):
            raise ValueError(f"--spec file {args.spec!r} must be a JSON object")
        single_inputs.extend(_collect_model_paths_from_obj(spec_dict))
        _assert_no_path_collisions(single_outputs, inputs=single_inputs)
        cfg = config_from_dict(spec_dict)
    else:
        _assert_no_path_collisions(single_outputs, inputs=single_inputs)
        preset_name = args.preset or (None if args.model_path is not None else "tiny-dense")
        d: dict[str, Any] = {
            "preset": preset_name,
            "model_path": args.model_path,
            "scenario": args.scenario,
            "num_layers": args.layers,
            "dense_layers": args.dense_layers,
            "hidden_size": args.hidden_size,
            "intermediate_size": args.intermediate_size,
            "num_heads": args.num_heads,
            "num_kv_heads": args.num_kv_heads,
            "head_dim": args.head_dim,
            "vocab_size": args.vocab_size,
            "num_experts": args.num_experts,
            "moe_intermediate_size": args.moe_intermediate_size,
            "shared_experts": args.shared_experts,
            "dtype": args.dtype,
            "quant": args.quant,
            "block_shape": args.block_shape,
            "expert_format": args.expert_format,
            "train_backend": args.train_backend or "megatron",
            "train_world_size": args.train_world_size,
            "train_dp": args.train_dp,
            "train_tp": args.train_tp if args.train_tp is not None else 1,
            "train_pp": args.train_pp if args.train_pp is not None else 1,
            "train_cp": args.train_cp if args.train_cp is not None else 1,
            "train_vpp": args.train_vpp if args.train_vpp is not None else 1,
            "train_ep": args.train_ep if args.train_ep is not None else 1,
            "train_etp": args.train_etp if args.train_etp is not None else 1,
            "train_fsdp": args.train_fsdp if args.train_fsdp is not None else -1,
            "train_ulysses": args.train_ulysses if args.train_ulysses is not None else 1,
            "emit_replicas": bool(args.emit_replicas),
            "rollout_world_size": args.rollout_world_size,
            "rollout_tp": args.rollout_tp if args.rollout_tp is not None else 1,
            "rollout_pp": args.rollout_pp if args.rollout_pp is not None else 1,
            "rollout_dp": args.rollout_dp if args.rollout_dp is not None else 1,
            "rollout_replicas": args.rollout_replicas if args.rollout_replicas is not None else 1,
            "rollout_ep": args.rollout_ep if args.rollout_ep is not None else 1,
            "rollout_ep_layout": args.rollout_ep_layout or "contiguous",
            "demand": args.demand or "scatter",
            "merged_qkv": bool(args.merged_qkv),
            "strided_gate_up": bool(args.strided_gate_up),
            "bucket_bytes": args.bucket_bytes,
            "bucket_mib": args.bucket_mib,
            "layout_mode": args.layout or "canonical",
            "num_buffers": args.num_buffers if args.num_buffers is not None else 2,
            "recv_buffers": args.recv_buffers if args.recv_buffers is not None else 2,
            "deterministic_order": bool(args.deterministic_order),
            "max_targets": args.max_targets if args.max_targets is not None else 500_000,
            "max_shards": args.max_shards if args.max_shards is not None else 500_000,
        }
        if args.align is not None:
            d["align"] = args.align
        cfg = config_from_dict(d)

    if args.dry_run:
        est = estimate_plan_footprint(cfg)
        est["report_version"] = REPORT_VERSION
        est["command"] = "gen"
        est["dry_run"] = True
        est["certification_status"] = "NOT_RUN"
        _emit_report(est, report_path=args.report)
        return 0

    art, summary = generate_plan(cfg, out_path=args.out)
    summary["report_version"] = REPORT_VERSION
    summary["command"] = "gen"
    summary["dry_run"] = False
    if args.check:
        cert = (
            verify_saved_artifact_roundtrip(art, args.out, require_install_validated=args.require_install)
            if args.out is not None
            else verify_artifact(art, require_install_validated=args.require_install)
        )
        summary["certification_status"] = "PASS" if cert["overall_pass"] else "FAIL"
        summary["overall_pass"] = cert["overall_pass"]
        summary["certification"] = _summarize_cert(cert)
        ok = cert["overall_pass"]
    else:
        summary["certification_status"] = "NOT_RUN"
        ok = True

    _emit_report(summary, report_path=args.report)
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# Argument Parser
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="python3 -m scripts.sharded_p2p_verify",
        description="Offline zero-GPU transfer-plan synthesis, certification & universal protocol proof suite.",
    )
    sub = root.add_subparsers(dest="command", required=True)

    # --- check ---
    p_chk = sub.add_parser(
        "check",
        help="Certify one or more exported .plan.json[.gz] files or directories (zero Z3).",
    )
    p_chk.add_argument("paths", nargs="+", metavar="PATH", help="Artifact file(s) or directory(ies) to certify")
    p_chk.add_argument(
        "--require-install",
        action="store_true",
        help="Fail if PLAN-INSTALL is NOT_APPLICABLE instead of VALIDATED (requires scatter_targets).",
    )
    p_chk.add_argument("--report", type=str, default=None, help="Write JSON report to this path")
    p_chk.add_argument("--json", action="store_true", help="Suppress stderr progress logs; emit JSON on stdout only")

    # --- selftest ---
    p_self = sub.add_parser(
        "selftest",
        help="Export, reload, and certify all 5 built-in CPU fixtures (S1–S5; zero Z3 by default).",
    )
    p_self.add_argument(
        "--out-dir",
        type=str,
        default="/tmp/sharded_p2p_selftest",
        help="Output directory for exported plans and selftest_results.json",
    )
    p_self.add_argument(
        "--with-protocol",
        action="store_true",
        help="Also run the standalone universal Z3 protocol proof (requires z3-solver)",
    )
    p_self.add_argument("--report", type=str, default=None, help="Override JSON report output path")
    p_self.add_argument("--json", action="store_true", help="Suppress stderr progress logs; emit JSON on stdout only")

    # --- prove-protocol ---
    p_proto = sub.add_parser(
        "prove-protocol",
        help="Run standalone universal Z3 inductive safety proof (18 UNSAT proofs + 3 SAT controls).",
    )
    p_proto.add_argument("--report", type=str, default=None, help="Write JSON report to this path")
    p_proto.add_argument("--json", action="store_true", help="Suppress stderr progress logs; emit JSON on stdout only")

    # --- gen ---
    p_gen = sub.add_parser(
        "gen",
        help="Synthesize synthetic .plan.json[.gz] artifact(s) via production planners, with optional --check or --dry-run.",
    )
    src = p_gen.add_mutually_exclusive_group()
    src.add_argument(
        "--preset",
        choices=("tiny-dense", "tiny-fp8", "tiny-gpt-oss", "tiny-gqa", "tiny-moe"),
        help="Built-in synthetic model preset (default: tiny-dense)",
    )
    src.add_argument(
        "--model-path",
        "--hf-config",
        dest="model_path",
        type=str,
        help="Local HuggingFace model directory (reads config.json) or config.json file; CLI overrides allowed",
    )
    src.add_argument("--spec", type=str, help="JSON file specifying full model + topology + planner config")
    src.add_argument("--matrix", type=str, help="JSON matrix file (cases and/or grid) for batch generation")

    # Model overrides (all default=None so --spec/--matrix can fail-closed on ignored overrides)
    m = p_gen.add_argument_group("Model Overrides (allowed with --preset or --model-path)")
    m.add_argument("--scenario", type=str, default=None)
    m.add_argument("--layers", type=int, default=None)
    m.add_argument("--dense-layers", type=int, default=None)
    m.add_argument("--hidden-size", type=int, default=None)
    m.add_argument("--intermediate-size", type=int, default=None)
    m.add_argument("--num-heads", type=int, default=None)
    m.add_argument("--num-kv-heads", type=int, default=None)
    m.add_argument("--head-dim", type=int, default=None)
    m.add_argument("--vocab-size", type=int, default=None)
    m.add_argument("--num-experts", type=int, default=None)
    m.add_argument("--moe-intermediate-size", type=int, default=None)
    m.add_argument("--shared-experts", type=int, default=None)

    rep = p_gen.add_argument_group("Representation")
    rep.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default=None)
    rep.add_argument("--quant", choices=("none", "fp8-block"), default=None)
    rep.add_argument("--block-shape", type=str, default=None, help="FP8 block shape RxC, e.g. 128x128")
    rep.add_argument("--expert-format", choices=("per-expert", "stacked", "preserve-fused"), default=None)

    tr = p_gen.add_argument_group("Trainer Topology")
    tr.add_argument("--train-backend", choices=("megatron", "fsdp2", "veomni"), default=None)
    tr.add_argument("--train-world-size", type=int, default=None)
    tr.add_argument("--train-dp", type=int, default=None)
    tr.add_argument("--train-tp", type=int, default=None)
    tr.add_argument("--train-pp", type=int, default=None)
    tr.add_argument("--train-cp", type=int, default=None)
    tr.add_argument("--train-vpp", type=int, default=None)
    tr.add_argument("--train-ep", type=int, default=None)
    tr.add_argument("--train-etp", type=int, default=None)
    tr.add_argument("--train-fsdp", type=int, default=None)
    tr.add_argument("--train-ulysses", type=int, default=None)
    tr.add_argument("--emit-replicas", action="store_true", default=None)

    ro = p_gen.add_argument_group("Rollout Topology & Virtual Demands")
    ro.add_argument("--rollout-world-size", type=int, default=None)
    ro.add_argument("--rollout-tp", type=int, default=None)
    ro.add_argument("--rollout-pp", type=int, default=None)
    ro.add_argument("--rollout-dp", type=int, default=None)
    ro.add_argument("--rollout-replicas", type=int, default=None)
    ro.add_argument("--rollout-ep", type=int, default=None)
    ro.add_argument("--rollout-ep-layout", choices=("contiguous", "strided"), default=None)
    ro.add_argument("--demand", choices=("whole", "ownership", "scatter"), default=None)
    ro.add_argument("--merged-qkv", action="store_true", default=None)
    ro.add_argument("--strided-gate-up", action="store_true", default=None)

    pl = p_gen.add_argument_group("Planner & Protocol Knobs")
    bkt = pl.add_mutually_exclusive_group()
    bkt.add_argument("--bucket-mib", type=float, default=None, help="Bucket/slab size in MiB (default: 64)")
    bkt.add_argument("--bucket-bytes", type=int, default=None, help="Exact bucket/slab size in bytes")
    pl.add_argument("--layout", choices=("canonical", "raw"), default=None)
    pl.add_argument("--align", type=int, default=None)
    pl.add_argument("--num-buffers", type=int, default=None)
    pl.add_argument("--recv-buffers", type=int, default=None)
    pl.add_argument("--deterministic-order", action="store_true", default=None)

    out = p_gen.add_argument_group("Output, Certification & Guards")
    out.add_argument("--out", type=str, default=None, help="Output .plan.json[.gz] path (single plan)")
    out.add_argument("--out-dir", type=str, default=None, help="Output directory for --matrix plans")
    act = out.add_mutually_exclusive_group()
    act.add_argument(
        "--check",
        "--verify",
        dest="check",
        action="store_true",
        help="Certify plan via the single authoritative fail-closed gate (reloads from disk when --out/--out-dir given)",
    )
    act.add_argument("--dry-run", action="store_true", help="Estimate footprint & validate topology without compiling")
    out.add_argument(
        "--require-install",
        action="store_true",
        help="With --check, require PLAN-INSTALL == VALIDATED",
    )
    out.add_argument("--report", type=str, default=None, help="Write JSON report to this path")
    out.add_argument("--json", action="store_true", help="Suppress stderr progress logs; emit JSON on stdout only")
    out.add_argument("--max-cases", type=int, default=None, help="Maximum matrix expansion cardinality (default: 256; --matrix only)")
    out.add_argument("--max-targets", type=int, default=None, help="Guard limit on reader targets (default: 500,000)")
    out.add_argument("--max-shards", type=int, default=None, help="Guard limit on trainer shards (default: 500,000)")

    return root


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            return _cmd_check(args)
        if args.command == "selftest":
            return _cmd_selftest(args)
        if args.command == "prove-protocol":
            return _cmd_prove_protocol(args)
        if args.command == "gen":
            return _cmd_gen(args)
        parser.error(f"Unknown command: {args.command!r}")
        return 2
    except SystemExit:
        raise
    except Exception as exc:
        print(f"[{args.command} ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
