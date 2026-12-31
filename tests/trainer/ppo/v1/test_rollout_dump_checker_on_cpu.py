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

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "rollout_dump_checker.py"


def _write_dump(path: Path, keys: list[str], step: int = 1) -> Path:
    rows = [{"uid": key, "step": step, "input": "q", "output": "a", "gts": "42", "score": 1.0} for key in keys]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _run(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)


def _single_turn_keys(prompt_uid: str, rollout_n: int = 4) -> list[str]:
    return [f"{prompt_uid}_{session}_0" for session in range(rollout_n)]


def test_complete_dump_passes(tmp_path):
    dump = _write_dump(tmp_path / "1.jsonl", _single_turn_keys("p0") + _single_turn_keys("p1"))

    proc = _run(dump, "--rollout-n", 4, "--expected-groups", 2)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK (step=1, groups=2, rows=8)" in proc.stdout
    assert "1 file(s) checked: 1 ok, 0 invalid (2 groups, 8 rows)" in proc.stdout
    # complete groups stay quiet unless --verbose is set
    assert "group p0" not in proc.stdout

    verbose = _run(dump, "--rollout-n", 4, "--verbose")
    assert verbose.returncode == 0
    assert "group p0: sessions=[0, 1, 2, 3], rows=4" in verbose.stdout


def test_reports_missing_duplicate_and_nonzero_outputs(tmp_path):
    keys = [
        "p0_0_0",
        "p0_1_0",
        "p0_1_0",
        "p0_3_0",
        "p1_0_0",
        "p1_1_0",
        "p1_2_1",
        "p1_3_0",
    ]
    dump = _write_dump(tmp_path / "2.jsonl", keys, step=2)

    proc = _run(dump, "--rollout-n", 4)

    assert proc.returncode == 1
    assert "INVALID (step=2, groups=2, rows=8)" in proc.stdout
    assert "group p0: missing_sessions=[2], duplicate_keys=[(1, 0)]" in proc.stdout
    assert "group p1: nonzero_outputs=[(2, 1)]" in proc.stdout
    assert "0 ok, 1 invalid" in proc.stdout


def test_expected_groups_and_unexpected_sessions(tmp_path):
    dump = _write_dump(tmp_path / "1.jsonl", _single_turn_keys("p0", rollout_n=3))

    proc = _run(dump, "--rollout-n", 2)

    assert proc.returncode == 1
    assert "group p0: unexpected_sessions=[2]" in proc.stdout

    proc = _run(dump, "--rollout-n", 3, "--expected-groups", 2)
    assert proc.returncode == 1
    assert "expected 2 prompt groups, found 1" in proc.stdout


def test_multi_output_requires_contiguous_indices(tmp_path):
    good_keys = ["p0_0_0", "p0_0_1", "p0_1_0", "p0_1_1", "p0_2_0", "p0_3_0"]
    bad_keys = ["p1_0_0", "p1_1_0", "p1_1_2", "p1_2_0", "p1_3_0"]
    dump = _write_dump(tmp_path / "4.jsonl", good_keys + bad_keys, step=4)

    proc = _run(dump, "--rollout-n", 4, "--allow-multi-output")

    assert proc.returncode == 1
    assert "group p1: non_contiguous_outputs=[(1, [0, 2])]" in proc.stdout

    good_dump = _write_dump(tmp_path / "5.jsonl", good_keys, step=5)
    assert _run(good_dump, "--rollout-n", 4, "--allow-multi-output").returncode == 0

    single_turn = _run(good_dump, "--rollout-n", 4)
    assert single_turn.returncode == 1
    assert "group p0: nonzero_outputs=[(0, 1), (1, 1)]" in single_turn.stdout


def test_rejects_malformed_rows_and_inconsistent_steps(tmp_path):
    dump = tmp_path / "1.jsonl"
    lines = [
        json.dumps({"uid": "p0_0_0", "step": 1}),
        "{not json",
        json.dumps({"uid": "p0_1", "step": 1}),
        json.dumps({"uid": "p0_1_0", "step": 2}),
        json.dumps({"uid": "p0_2_0", "step": True}),
    ]
    dump.write_text("\n".join(lines) + "\n", encoding="utf-8")

    proc = _run(dump, "--rollout-n", 4)

    assert proc.returncode == 1
    assert "line 2: invalid JSON" in proc.stdout
    assert "line 3: uid must look like <prompt_uid>_<session_id>_<output_index>" in proc.stdout
    assert "line 4: expected step 1, got 2" in proc.stdout
    assert "line 5: step must be a non-negative integer, got True" in proc.stdout
    assert "INVALID (step=1, groups=1, rows=1)" in proc.stdout


def test_rejects_filename_step_mismatch_and_empty_dump(tmp_path):
    mismatch = _write_dump(tmp_path / "7.jsonl", _single_turn_keys("p0"), step=1)
    proc = _run(mismatch, "--rollout-n", 4)
    assert proc.returncode == 1
    assert "file name implies step 7, but rows record step 1" in proc.stdout

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    proc = _run(empty, "--rollout-n", 4)
    assert proc.returncode == 1
    assert "dump contains no rows" in proc.stdout


def test_directory_input_and_missing_path(tmp_path):
    dumps = tmp_path / "dumps"
    dumps.mkdir()
    _write_dump(dumps / "1.jsonl", _single_turn_keys("p0"), step=1)
    _write_dump(dumps / "2.jsonl", ["p1_0_0"], step=2)

    proc = _run(dumps, "--rollout-n", 4)

    assert proc.returncode == 1
    assert "1.jsonl: OK (step=1, groups=1, rows=4)" in proc.stdout
    assert "2.jsonl: INVALID (step=2, groups=1, rows=1)" in proc.stdout
    assert "2 file(s) checked: 1 ok, 1 invalid" in proc.stdout

    missing = _run(tmp_path / "missing.jsonl", "--rollout-n", 4)
    assert missing.returncode == 2
    assert "no such file or directory" in missing.stderr


def test_invalid_utf8_file_is_reported_and_other_files_still_checked(tmp_path):
    dumps = tmp_path / "dumps"
    dumps.mkdir()
    (dumps / "1.jsonl").write_bytes(b"\xff\xfe\n")
    _write_dump(dumps / "2.jsonl", _single_turn_keys("p0"), step=2)

    proc = _run(dumps, "--rollout-n", 4)

    assert proc.returncode == 1
    assert "1.jsonl: INVALID" in proc.stdout
    assert "file is not valid UTF-8" in proc.stdout
    assert "2.jsonl: OK" in proc.stdout
    assert "1 ok, 1 invalid" in proc.stdout


def test_huge_integer_json_is_reported_as_row_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONINTMAXSTRDIGITS", "4300")
    dump = tmp_path / "1.jsonl"
    huge = "1" * 5000
    dump.write_text('{"uid": "p0_0_0", "step": 1, "value": ' + huge + "}\n", encoding="utf-8")

    proc = _run(dump, "--rollout-n", 4)

    assert proc.returncode == 1
    assert "line 1: invalid JSON" in proc.stdout
    assert "INVALID" in proc.stdout


def test_unreadable_file_returns_io_error_status(tmp_path):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root can read chmod 000 files")
    dump = _write_dump(tmp_path / "1.jsonl", _single_turn_keys("p0"))
    dump.chmod(0)

    try:
        proc = _run(dump, "--rollout-n", 4)
    finally:
        dump.chmod(0o600)

    assert proc.returncode == 2
    assert "failed to read" in proc.stderr


def test_nonnumeric_superscript_filename_is_not_treated_as_step(tmp_path):
    dump = _write_dump(tmp_path / "².jsonl", _single_turn_keys("p0"), step=1)

    proc = _run(dump, "--rollout-n", 4)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK (step=1, groups=1, rows=4)" in proc.stdout


def test_deeply_nested_json_is_reported_as_row_error(tmp_path):
    dump = tmp_path / "1.jsonl"
    nested = "[" * 10000 + "0" + "]" * 10000
    dump.write_text('{"uid": "p0_0_0", "step": 1, "value": ' + nested + "}\n", encoding="utf-8")

    proc = _run(dump, "--rollout-n", 4)

    assert proc.returncode == 1
    assert "line 1: invalid JSON" in proc.stdout
    assert "nesting too deep" in proc.stdout
    assert "INVALID" in proc.stdout
