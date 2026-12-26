# Copyright 2026 Individual Contributor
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
"""Check prompt/session coverage of a V1 PPO rollout dump.

V1 PPO stores every rollout trajectory in TransferQueue under the key
``{prompt_uid}_{session_id}_{output_index}`` (see ``verl/trainer/ppo/v1/tq_schema.py``)
and writes the keys of the rows used for training to the ``uid`` field of
``<trainer.rollout_data_dir>/<global_steps>.jsonl``. ``session_id`` is the rollout
slot ``0 .. rollout.n - 1`` of the prompt and ``output_index`` counts the
trajectories emitted by that session.

This script checks that every prompt group observed in a dump is complete: all
``rollout.n`` sessions are present, queue keys are not duplicated and output
indices follow the expected pattern. A single-turn run logs one row per session
with output index 0; for agent loops that emit several trajectories per session,
pass ``--allow-multi-output`` to accept contiguous output indices ``0 .. k - 1``.

The checker validates the rows currently present in the file. Run it after the
trainer has finished writing the dump; without ``--expected-groups``, a prompt
group that is wholly missing from the file (for example a not-yet-written group)
is not reported.

Examples:
    python scripts/rollout_dump_checker.py rollout_data/1.jsonl --rollout-n 4 --expected-groups 8
    python scripts/rollout_dump_checker.py rollout_data/ --rollout-n 4

Exit status is 0 when every checked file is complete, 1 when any file is
invalid and 2 on argument or I/O errors.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

ISSUE_FIELDS = (
    "missing_sessions",
    "unexpected_sessions",
    "duplicate_keys",
    "nonzero_outputs",
    "non_contiguous_outputs",
)


def parse_trajectory_key(key: object) -> tuple[str, int, int] | None:
    """Split a trajectory queue key into ``(prompt_uid, session_id, output_index)``.

    Mirrors ``verl.trainer.ppo.v1.tq_schema.parse_trajectory_key`` and additionally
    requires non-negative indices. Returns ``None`` for any other key shape.
    """
    if not isinstance(key, str):
        return None
    parts = key.rsplit("_", 2)
    if len(parts) != 3:
        return None
    prompt_uid, session_text, output_text = parts
    try:
        session_id = int(session_text)
        output_index = int(output_text)
    except ValueError:
        return None
    if not prompt_uid or session_id < 0 or output_index < 0:
        return None
    return prompt_uid, session_id, output_index


@dataclass
class GroupResult:
    """Coverage of one prompt group (all sessions of one prompt uid)."""

    prompt_uid: str
    rows: int
    sessions: list[int]
    missing_sessions: list[int] = field(default_factory=list)
    unexpected_sessions: list[int] = field(default_factory=list)
    duplicate_keys: list[tuple[int, int]] = field(default_factory=list)
    nonzero_outputs: list[tuple[int, int]] = field(default_factory=list)
    non_contiguous_outputs: list[tuple[int, list[int]]] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not any(getattr(self, name) for name in ISSUE_FIELDS)


@dataclass
class DumpResult:
    """Result of checking one rollout dump file."""

    path: Path
    step: int | None = None
    rows: int = 0
    groups: dict[str, GroupResult] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def invalid_groups(self) -> list[GroupResult]:
        return [group for group in self.groups.values() if not group.complete]

    @property
    def valid(self) -> bool:
        return not self.errors and not self.invalid_groups


def check_dump(
    path: Path,
    rollout_n: int,
    expected_groups: int | None = None,
    allow_multi_output: bool = False,
) -> DumpResult:
    """Read one rollout dump and validate its queue keys without loading verl."""
    result = DumpResult(path=path)
    expected_sessions = set(range(rollout_n))
    keys_by_prompt: dict[str, Counter[tuple[int, int]]] = defaultdict(Counter)
    step: int | None = None

    try:
        with path.open(encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    result.errors.append(f"line {line_number}: invalid JSON ({exc.msg})")
                    continue
                except ValueError as exc:
                    # e.g. Python's integer-string conversion limit on huge numbers
                    result.errors.append(f"line {line_number}: invalid JSON ({exc})")
                    continue
                except RecursionError as exc:
                    result.errors.append(f"line {line_number}: invalid JSON (nesting too deep: {exc})")
                    continue
                if not isinstance(row, dict):
                    result.errors.append(f"line {line_number}: expected a JSON object")
                    continue

                parsed = parse_trajectory_key(row.get("uid"))
                if parsed is None:
                    result.errors.append(
                        f"line {line_number}: uid must look like <prompt_uid>_<session_id>_<output_index>, "
                        f"got {row.get('uid')!r}"
                    )
                    continue

                row_step = row.get("step")
                if type(row_step) is not int or row_step < 0:
                    result.errors.append(f"line {line_number}: step must be a non-negative integer, got {row_step!r}")
                    continue
                if step is None:
                    step = row_step
                elif row_step != step:
                    result.errors.append(f"line {line_number}: expected step {step}, got {row_step}")
                    continue

                prompt_uid, session_id, output_index = parsed
                keys_by_prompt[prompt_uid][(session_id, output_index)] += 1
                result.rows += 1
    except UnicodeDecodeError as exc:
        result.errors.append(f"file is not valid UTF-8: {exc}")
        return result

    result.step = step
    if result.rows == 0 and not result.errors:
        result.errors.append("dump contains no rows")
    if step is not None and path.stem.isdecimal() and int(path.stem) != step:
        result.errors.append(f"file name implies step {path.stem}, but rows record step {step}")

    for prompt_uid, counts in keys_by_prompt.items():
        keys = sorted(counts)
        sessions = sorted({session_id for session_id, _ in keys})
        group = GroupResult(prompt_uid=prompt_uid, rows=sum(counts.values()), sessions=sessions)
        group.missing_sessions = sorted(expected_sessions - set(sessions))
        group.unexpected_sessions = sorted(set(sessions) - expected_sessions)
        group.duplicate_keys = [key for key, count in sorted(counts.items()) if count > 1]
        if allow_multi_output:
            outputs_by_session: dict[int, list[int]] = defaultdict(list)
            for session_id, output_index in keys:
                outputs_by_session[session_id].append(output_index)
            group.non_contiguous_outputs = [
                (session_id, outputs)
                for session_id, outputs in sorted(outputs_by_session.items())
                if outputs != list(range(len(outputs)))
            ]
        else:
            group.nonzero_outputs = [
                (session_id, output_index) for session_id, output_index in keys if output_index != 0
            ]
        result.groups[prompt_uid] = group

    if expected_groups is not None and len(result.groups) != expected_groups:
        result.errors.append(f"expected {expected_groups} prompt groups, found {len(result.groups)}")
    return result


def collect_dump_files(paths: Iterable[Path]) -> list[Path]:
    """Expand file and directory arguments into the list of JSONL dumps to check."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            children = [child for child in path.glob("*.jsonl") if child.is_file()]
            children.sort(key=lambda child: (0, int(child.stem)) if child.stem.isdecimal() else (1, child.stem))
            if not children:
                raise FileNotFoundError(f"no *.jsonl files found in directory {path}")
            files.extend(children)
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"no such file or directory: {path}")
    return files


def print_report(result: DumpResult, verbose: bool) -> None:
    """Print one file report; by default only issues are listed per group."""
    status = "OK" if result.valid else "INVALID"
    print(f"{result.path}: {status} (step={result.step}, groups={len(result.groups)}, rows={result.rows})")
    for error in result.errors:
        print(f"  {error}")
    for group in result.groups.values():
        details = [f"{name}={getattr(group, name)}" for name in ISSUE_FIELDS if getattr(group, name)]
        if not details and not verbose:
            continue
        if not details:
            details = [f"sessions={group.sessions}", f"rows={group.rows}"]
        print(f"  group {group.prompt_uid}: " + ", ".join(details))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="rollout dump JSONL file(s), or directories containing *.jsonl files",
    )
    parser.add_argument("--rollout-n", type=int, required=True, help="expected rollouts per prompt (rollout.n)")
    parser.add_argument(
        "--expected-groups",
        type=int,
        help=(
            "optional expected number of prompt groups in a file; without it, "
            "a wholly missing prompt group is not reported"
        ),
    )
    parser.add_argument(
        "--allow-multi-output",
        action="store_true",
        help="allow several trajectories per session (contiguous output indices 0..k-1)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="print every prompt group, not only invalid ones")
    args = parser.parse_args(argv)
    if args.rollout_n < 1:
        parser.error("--rollout-n must be positive")
    if args.expected_groups is not None and args.expected_groups < 1:
        parser.error("--expected-groups must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        files = collect_dump_files(args.paths)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    results: list[DumpResult] = []
    try:
        for path in files:
            result = check_dump(path, args.rollout_n, args.expected_groups, args.allow_multi_output)
            results.append(result)
            print_report(result, args.verbose)
    except OSError as exc:
        print(f"error: failed to read {path}: {exc}", file=sys.stderr)
        return 2

    invalid = sum(not result.valid for result in results)
    print(
        f"{len(results)} file(s) checked: {len(results) - invalid} ok, {invalid} invalid "
        f"({sum(len(result.groups) for result in results)} groups, {sum(result.rows for result in results)} rows)"
    )
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
