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

"""AST-based import boundary checker across ``engine``, ``rollout``, ``worker``, ``trainer``, and ``utils``.

Enforced architectural boundaries (ignoring ``if TYPE_CHECKING:`` blocks):

1. ``engine_rollout_isolation``:
   ``verl/workers/engine/**`` and ``verl/workers/rollout/**`` must never import each other.
2. ``sibling_engine_isolation``:
   ``verl/workers/engine/<backend>/**`` must not import another training backend ``engine.<other_backend>.*``.
3. ``sibling_rollout_isolation``:
   ``verl/workers/rollout/<backend>/**`` must not import another rollout backend ``rollout.<other_backend>.*``.
4. ``cross_utils_isolation``:
   Domain ``utils`` modules (``engine`` / ``rollout`` / ``workers`` / ``trainer``) must not import each other.
5. ``backend_encapsulation``:
   Modules outside ``verl/workers/engine/**`` (except ``verl/model_merger/**``, whose sole role is offline
   conversion of backend-sharded checkpoints) and outside ``verl/workers/rollout/**`` must depend on abstract
   interfaces (``base``, ``spec``, ``replica``, ``llm_server``, ``router``) rather than concrete backend
   subpackages or ``engine.utils`` / ``rollout.utils``.
6. ``layer_hierarchy``:
   Foundational ``verl/utils/**`` must not import upward into ``workers`` / ``trainer`` / ``experimental`` /
   ``checkpoint_engine`` / ``model_merger``; ``engine``, ``rollout``, and ``worker`` layers must not import
   upward into ``verl/trainer/**`` (nor may ``engine`` / ``rollout`` import ``engine_workers``).

Intentional semantic exceptions are explicitly listed in ``IMPORT_BOUNDARY_WHITELIST`` below as
``(source_file_or_dir_prefix, target_module_prefix)`` pairs.
"""

from __future__ import annotations

import ast
import sys
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Explicit Whitelist: (source_path_or_dir_prefix, target_module_prefix)
#   - If source ends with "/", matches any file under that directory prefix.
#   - Otherwise, matches that exact relative file path.
#   - Target matches `target_module == prefix` or `target_module.startswith(prefix + ".")`.
# ---------------------------------------------------------------------------

# 1. Sibling training engine inheritance / helper reuse (engine.<A> -> engine.<B>)
SIBLING_ENGINE_WHITELIST: list[tuple[str, str]] = [
    # VeOmni subclasses FSDPEngine and reuses FSDP2 checkpoint and Ulysses SP helpers
    ("verl/workers/engine/veomni/transformer_impl.py", "verl.workers.engine.fsdp"),
    # TorchTitan reuses PyTorch FSDP2 CPU offload and sharded snapshot helpers
    ("verl/workers/engine/torchtitan/transformer_impl.py", "verl.workers.engine.fsdp.utils.fsdp_utils"),
    # MindSpeed subclasses MegatronEngine for Ascend NPU adaptation
    ("verl/workers/engine/mindspeed/transformer_impl.py", "verl.workers.engine.megatron"),
]

# 2. Cross-domain utils imports (engine/rollout/worker/trainer utils importing each other)
CROSS_UTILS_WHITELIST: list[tuple[str, str]] = []

# 3. Direct access to concrete engine/rollout backends from outside that backend
BACKEND_ENCAPSULATION_WHITELIST: list[tuple[str, str]] = [
    # The worker batching adapter reads the Megatron THD alignment helper only for Megatron configs;
    # reusing this pure packing rule avoids duplicating it or extending the abstract engine API.
    ("verl/workers/utils/batch_plan.py", "verl.workers.engine.megatron.models.util"),
    # Forward-fused distillation & score-centering losses execute inside sharded engine forwards
    ("verl/trainer/distillation/fsdp/losses.py", "verl.workers.engine.fsdp.utils.ulysses"),
    ("verl/trainer/distillation/megatron/losses.py", "verl.workers.engine.megatron.models.util"),
    ("verl/trainer/ppo/score_centering.py", "verl.workers.engine.fsdp.utils.ulysses"),
    ("verl/trainer/ppo/score_centering.py", "verl.workers.engine.megatron.models.util"),
]

# 4. Upward cross-layer imports (utils -> experimental, engine/worker -> trainer)
LAYER_HIERARCHY_WHITELIST: list[tuple[str, str]] = [
    # RLHFDataset lazily loads optional tool schemas when tool_config_path is configured
    ("verl/utils/dataset/rl_dataset.py", "verl.experimental.agent_loop.tools.tool_registry"),
    # DistillationLossConfig resolves trainer-side loss registry settings
    ("verl/workers/config/distillation.py", "verl.trainer.distillation.losses"),
    # ActorRolloutRefWorker wires forward-fused distillation and score-centering loss functions
    ("verl/workers/engine_workers.py", "verl.trainer.distillation"),
    ("verl/workers/engine_workers.py", "verl.trainer.ppo.score_centering"),
    # Worker loss wrapper delegates pure policy/value/KL math to core_algos
    ("verl/workers/utils/losses.py", "verl.trainer.ppo.core_algos"),
]

IMPORT_BOUNDARY_WHITELIST: list[tuple[str, str]] = (
    SIBLING_ENGINE_WHITELIST + CROSS_UTILS_WHITELIST + BACKEND_ENCAPSULATION_WHITELIST + LAYER_HIERARCHY_WHITELIST
)


@dataclass(frozen=True)
class BoundaryViolation:
    """Represents a single non-whitelisted import boundary violation."""

    source_file: str
    lineno: int
    target_module: str
    rule: str
    message: str

    def format(self) -> str:
        """Format violation for CLI output."""
        return f"{self.source_file}:{self.lineno}: imports '{self.target_module}' [{self.rule}: {self.message}]"


def discover_subpackages(parent_dir: Path) -> set[str]:
    """Return immediate subdirectory names under ``parent_dir`` that contain Python files."""
    if not parent_dir.is_dir():
        return set()
    return {
        child.name
        for child in parent_dir.iterdir()
        if child.is_dir() and not child.name.startswith((".", "__")) and any(child.rglob("*.py"))
    }


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name):
        return test.value.id == "typing" and test.attr == "TYPE_CHECKING"
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_type_checking_guard(v) for v in test.values)
    return False


def _is_python_module_or_package(repo_root: Path, dotted_module: str) -> bool:
    rel_path = repo_root.joinpath(*dotted_module.split("."))
    if rel_path.with_suffix(".py").is_file():
        return True
    return rel_path.is_dir() and any(rel_path.rglob("*.py"))


def extract_runtime_verl_imports(py_file: Path, repo_root: Path) -> list[tuple[int, str]]:
    """Parse ``py_file`` via AST and return ``(lineno, target_verl_module)`` outside ``TYPE_CHECKING``."""
    rel_no_ext = py_file.relative_to(repo_root).with_suffix("")
    pkg_parts = list(rel_no_ext.parts[:-1])
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=py_file.relative_to(repo_root).as_posix())

    collected: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()

    def _record(lineno: int, mod: str) -> None:
        if (mod == "verl" or mod.startswith("verl.")) and (lineno, mod) not in seen:
            seen.add((lineno, mod))
            collected.append((lineno, mod))

    def _visit(node: ast.AST, in_tc: bool = False) -> None:
        if isinstance(node, ast.If):
            branch_tc = in_tc or _is_type_checking_guard(node.test)
            for stmt in node.body:
                _visit(stmt, branch_tc)
            for stmt in node.orelse:
                _visit(stmt, in_tc)
            return

        if not in_tc:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    _record(node.lineno, alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level > 0:
                    up = node.level - 1
                    base = pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts
                    base_mod = ".".join(base + ([mod] if mod else []))
                else:
                    base_mod = mod

                if base_mod == "verl" or base_mod.startswith("verl."):
                    resolved_submodule = False
                    for alias in node.names:
                        if alias.name != "*":
                            candidate = f"{base_mod}.{alias.name}"
                            if _is_python_module_or_package(repo_root, candidate):
                                _record(node.lineno, candidate)
                                resolved_submodule = True
                    if not resolved_submodule:
                        _record(node.lineno, base_mod)

        for child in ast.iter_child_nodes(node):
            _visit(child, in_tc)

    _visit(tree, False)
    return collected


def _utils_domain_from_parts(parts: list[str] | tuple[str, ...]) -> str | None:
    if parts[:3] == ["verl", "workers", "engine"]:
        if (len(parts) >= 4 and parts[3] == "utils") or (len(parts) >= 5 and parts[4] == "utils"):
            return "engine.utils"
    if parts[:3] == ["verl", "workers", "rollout"]:
        if (len(parts) >= 4 and parts[3] == "utils") or (len(parts) >= 5 and parts[4] == "utils"):
            return "rollout.utils"
    if parts[:3] == ["verl", "workers", "utils"]:
        return "workers.utils"
    if parts[:3] == ["verl", "trainer", "utils"]:
        return "trainer.utils"
    return None


def classify_edge(
    source_rel: str,
    target_mod: str,
    engine_backends: set[str],
    rollout_backends: set[str],
) -> tuple[str, str] | None:
    """Return ``(rule_id, message)`` if ``source_rel -> target_mod`` violates a boundary rule, else ``None``."""
    sp = source_rel[:-3].split("/") if source_rel.endswith(".py") else source_rel.split("/")
    dp = target_mod.split(".")
    if dp[0] != "verl":
        return None

    src_is_base_utils = sp[:2] == ["verl", "utils"]
    src_is_model_merger = sp[:2] == ["verl", "model_merger"]
    src_is_engine = sp[:3] == ["verl", "workers", "engine"]
    src_is_rollout = sp[:3] == ["verl", "workers", "rollout"]
    src_is_worker = sp[:2] == ["verl", "workers"] and not src_is_engine and not src_is_rollout

    dst_is_engine = dp[:3] == ["verl", "workers", "engine"]
    dst_is_rollout = dp[:3] == ["verl", "workers", "rollout"]
    dst_is_worker = dp[:2] == ["verl", "workers"] and not dst_is_engine and not dst_is_rollout
    dst_is_trainer = dp[:2] == ["verl", "trainer"]

    # Rule 1: engine <-> rollout isolation
    if src_is_engine and dst_is_rollout:
        return ("engine_rollout_isolation", "training engine must not import rollout modules")
    if src_is_rollout and dst_is_engine:
        return ("engine_rollout_isolation", "rollout must not import training engine modules")

    # Rule 2: sibling training engine isolation
    if src_is_engine and len(sp) >= 4 and sp[3] in engine_backends:
        if dst_is_engine and len(dp) >= 4 and dp[3] in engine_backends and dp[3] != sp[3]:
            return ("sibling_engine_isolation", f"engine.{sp[3]} must not import sibling engine.{dp[3]}")

    # Rule 3: sibling rollout engine isolation
    if src_is_rollout and len(sp) >= 4 and sp[3] in rollout_backends:
        if dst_is_rollout and len(dp) >= 4 and dp[3] in rollout_backends and dp[3] != sp[3]:
            return ("sibling_rollout_isolation", f"rollout.{sp[3]} must not import sibling rollout.{dp[3]}")

    # Rule 4: cross-domain utils isolation (engine / rollout / workers / trainer utils)
    src_utils = _utils_domain_from_parts(sp)
    dst_utils = _utils_domain_from_parts(dp)
    if src_utils is not None and dst_utils is not None and src_utils != dst_utils:
        return ("cross_utils_isolation", f"{src_utils} must not import {dst_utils}")

    # Rule 5: concrete backend & private engine/rollout utils encapsulation
    if not src_is_engine and not src_is_model_merger:
        if dst_is_engine and len(dp) >= 4 and dp[3] in engine_backends:
            return (
                "backend_encapsulation",
                f"external module must use abstract engine interfaces rather than concrete engine.{dp[3]}",
            )
        if dst_utils == "engine.utils":
            return ("backend_encapsulation", "external module must not import verl.workers.engine.utils")
    if not src_is_rollout:
        if dst_is_rollout and len(dp) >= 4 and dp[3] in rollout_backends:
            return (
                "backend_encapsulation",
                f"external module must use abstract rollout interfaces rather than concrete rollout.{dp[3]}",
            )
        if dst_utils == "rollout.utils":
            return ("backend_encapsulation", "external module must not import verl.workers.rollout.utils")

    # Rule 6: upward layer hierarchy
    if (
        src_is_base_utils
        and len(dp) >= 2
        and dp[1]
        in (
            "workers",
            "trainer",
            "experimental",
            "checkpoint_engine",
            "model_merger",
        )
    ):
        return ("layer_hierarchy", f"verl/utils must not import upward from verl.{dp[1]}")

    if (src_is_engine or src_is_rollout) and dst_is_trainer:
        layer = "engine" if src_is_engine else "rollout"
        return ("layer_hierarchy", f"{layer} must not import upward from verl.trainer")

    if (
        (src_is_engine or src_is_rollout)
        and dst_is_worker
        and (len(dp) < 3 or dp[2] not in ("config", "kernel", "qat", "utils"))
    ):
        layer = "engine" if src_is_engine else "rollout"
        return ("layer_hierarchy", f"{layer} must not import worker orchestration module '{target_mod}'")

    if src_is_worker and dst_is_trainer:
        return ("layer_hierarchy", "verl/workers must not import upward from verl.trainer")

    return None


def match_whitelist_index(
    source_rel: str,
    target_mod: str,
    whitelist: list[tuple[str, str]],
) -> int | None:
    """Return index of the first matching ``(src_pattern, dst_prefix)`` entry in ``whitelist``, or ``None``."""
    for idx, (src_pat, dst_prefix) in enumerate(whitelist):
        src_ok = source_rel.startswith(src_pat) if src_pat.endswith("/") else source_rel == src_pat
        if not src_ok:
            continue
        if target_mod == dst_prefix or target_mod.startswith(dst_prefix + "."):
            return idx
    return None


def check_directory(
    directory: Path,
    repo_root: Path,
    whitelist: list[tuple[str, str]] | None = None,
) -> tuple[list[BoundaryViolation], set[int], int]:
    """Scan all Python files under ``directory`` and return ``(violations, used_whitelist_indices, file_count)``."""
    active_whitelist = IMPORT_BOUNDARY_WHITELIST if whitelist is None else whitelist
    verl_root = repo_root / "verl"
    engine_backends = discover_subpackages(verl_root / "workers" / "engine")
    rollout_backends = discover_subpackages(verl_root / "workers" / "rollout")

    violations: list[BoundaryViolation] = []
    used_indices: set[int] = set()
    py_files = sorted(p for p in directory.rglob("*.py") if p.is_file())

    for py_file in py_files:
        source_rel = py_file.relative_to(repo_root).as_posix()
        for lineno, target_mod in extract_runtime_verl_imports(py_file, repo_root):
            verdict = classify_edge(source_rel, target_mod, engine_backends, rollout_backends)
            if verdict is None:
                continue
            wl_idx = match_whitelist_index(source_rel, target_mod, active_whitelist)
            if wl_idx is not None:
                used_indices.add(wl_idx)
                continue
            rule_id, msg = verdict
            violations.append(
                BoundaryViolation(
                    source_file=source_rel,
                    lineno=lineno,
                    target_module=target_mod,
                    rule=rule_id,
                    message=msg,
                )
            )

    return violations, used_indices, len(py_files)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for pre-commit and sanity CI."""
    parser = ArgumentParser(description="Check AST import boundaries across engine, rollout, worker, trainer, utils.")
    parser.add_argument(
        "--directory",
        "-d",
        type=Path,
        default=Path("./verl"),
        help="Target directory to scan (default: ./verl)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root containing 'verl/' (auto-inferred from --directory when omitted)",
    )
    parser.add_argument(
        "--check-unused-whitelist",
        action="store_true",
        help="Also fail if any entry in IMPORT_BOUNDARY_WHITELIST is no longer triggered",
    )
    args = parser.parse_args(argv)

    directory = args.directory.resolve()
    if not directory.is_dir():
        print(f"Target directory '{args.directory}' does not exist or is not a directory.", file=sys.stderr)
        return 2

    if args.repo_root is not None:
        repo_root = args.repo_root.resolve()
    elif directory.name == "verl":
        repo_root = directory.parent
    else:
        repo_root = Path(".").resolve()

    violations, used_indices, file_count = check_directory(directory, repo_root)

    if violations:
        print(f"Import boundary check failed ({len(violations)} violation(s)):\n", file=sys.stderr)
        for v in violations:
            print(f"  - {v.format()}", file=sys.stderr)
        print(
            "\nPlease refactor the cross-boundary import (e.g. move shared pure helpers to verl/utils/ or depend on "
            "abstract BaseEngine/BaseRollout interfaces), or add a documented semantic exception to "
            "IMPORT_BOUNDARY_WHITELIST in tests/special_sanity/check_import_boundaries.py.",
            file=sys.stderr,
        )
        return 1

    if args.check_unused_whitelist:
        unused = [IMPORT_BOUNDARY_WHITELIST[i] for i in range(len(IMPORT_BOUNDARY_WHITELIST)) if i not in used_indices]
        if unused:
            print(f"Unused IMPORT_BOUNDARY_WHITELIST entries ({len(unused)}):\n", file=sys.stderr)
            for src_pat, dst_prefix in unused:
                print(f"  - ({src_pat!r}, {dst_prefix!r})", file=sys.stderr)
            return 1

    print(
        f"Import boundary check passed across {file_count} files "
        f"({len(used_indices)}/{len(IMPORT_BOUNDARY_WHITELIST)} whitelist rules exercised)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
