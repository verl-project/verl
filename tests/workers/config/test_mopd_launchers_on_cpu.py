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

import shutil
import subprocess
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "on_policy_distillation_trainer"


@pytest.mark.skipif(not shutil.which("bash"), reason="the launchers require Bash")
@pytest.mark.parametrize("backend", ["fsdp", "veomni"])
@pytest.mark.parametrize(
    ("nodes", "geo3k_replicas", "per_node"),
    [("1", "1", 4), ("2", "1", 2), ("2", "3", 4), ("3", "1", None), ("0", "1", None)],
)
def test_mopd_teacher_pool(tmp_path, backend, nodes, geo3k_replicas, per_node):
    """Split the global TP=2 teacher pool without changing the replicas."""
    launcher = EXAMPLES / f"run_qwen3_8b_mopd_{backend}.sh"
    python = tmp_path / "python3"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    python.chmod(0o755)
    result = subprocess.run(
        [shutil.which("bash"), launcher],
        env={
            "HOME": str(tmp_path),
            "PATH": str(tmp_path),
            "VERL_USE_UV": "0",
            "TEACHER_NNODES": nodes,
            "TEACHER_NUM_REPLICAS_GEO3K": geo3k_replicas,
        },
        text=True,
        capture_output=True,
    )
    if per_node is None:
        assert result.returncode == 2
        assert "TEACHER_NNODES must" in result.stderr
        assert not result.stdout
    else:
        assert result.returncode == 0, result.stderr
        args = result.stdout.splitlines()
        assert args[:2] == ["-m", "verl.trainer.main_ppo"]
        assert f"distillation.nnodes={nodes}" in args
        assert f"distillation.n_gpus_per_node={per_node}" in args
        assert "+distillation.teacher_models.gsm8k.num_replicas=1" in args
        assert f"+distillation.teacher_models.geo3k.num_replicas={geo3k_replicas}" in args
