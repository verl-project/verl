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

"""Unit tests for ``tests/special_sanity/check_import_boundaries.py``."""

from __future__ import annotations

from pathlib import Path

from tests.special_sanity.check_import_boundaries import check_directory, main


def _write_py(root: Path, rel_path: str, content: str) -> None:
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    for parent in target.relative_to(root).parents:
        if str(parent) != ".":
            init_py = root / parent / "__init__.py"
            if not init_py.exists():
                init_py.write_text("", encoding="utf-8")
    target.write_text(content, encoding="utf-8")


def _seed_minimal_layout(root: Path) -> None:
    _write_py(root, "verl/utils/tensor/ops.py", "X = 1\n")
    _write_py(root, "verl/workers/utils/losses.py", "LOSS = 1\n")
    _write_py(root, "verl/workers/engine/base.py", "class BaseEngine:\n    pass\n")
    _write_py(root, "verl/workers/engine/utils.py", "ENG_UTIL = 1\n")
    _write_py(root, "verl/workers/engine/fsdp/transformer_impl.py", "class FSDPEngine:\n    pass\n")
    _write_py(root, "verl/workers/engine/fsdp/utils/fsdp_utils.py", "FSDP_UTIL = 1\n")
    _write_py(root, "verl/workers/engine/megatron/transformer_impl.py", "class MegatronEngine:\n    pass\n")
    _write_py(root, "verl/workers/rollout/base.py", "class BaseRollout:\n    pass\n")
    _write_py(root, "verl/workers/rollout/utils.py", "ROLL_UTIL = 1\n")
    _write_py(root, "verl/workers/rollout/vllm/vllm_rollout.py", "class vLLMRollout:\n    pass\n")
    _write_py(root, "verl/workers/rollout/sglang/sglang_rollout.py", "class SGLangRollout:\n    pass\n")
    _write_py(root, "verl/workers/engine_workers.py", "from verl.workers.engine.base import BaseEngine\n")
    _write_py(root, "verl/trainer/utils/config.py", "CFG = 1\n")
    _write_py(root, "verl/trainer/ppo/ray_trainer.py", "from verl.workers.rollout.base import BaseRollout\n")


def test_repo_verl_passes_and_whitelist_has_no_dead_entries():
    """Live ``verl/`` package must pass with zero violations and zero stale whitelist entries."""
    rc = main(["--directory", "./verl", "--check-unused-whitelist"])
    assert rc == 0


def test_engine_rollout_cross_import_rejected(tmp_path: Path):
    """Training and rollout engines must never import each other."""
    _seed_minimal_layout(tmp_path)
    _write_py(
        tmp_path,
        "verl/workers/engine/fsdp/bad.py",
        "from verl.workers.rollout.vllm.vllm_rollout import vLLMRollout\n",
    )
    violations, _, _ = check_directory(tmp_path / "verl", tmp_path, whitelist=[])
    assert len(violations) == 1
    assert violations[0].rule == "engine_rollout_isolation"


def test_sibling_engine_and_rollout_imports_rejected(tmp_path: Path):
    """Sibling training backends and sibling rollout backends must not import each other unless whitelisted."""
    _seed_minimal_layout(tmp_path)
    _write_py(tmp_path, "verl/workers/engine/megatron/bad.py", "from ..fsdp import transformer_impl\n")
    _write_py(
        tmp_path,
        "verl/workers/rollout/sglang/bad.py",
        "from verl.workers.rollout.vllm.vllm_rollout import vLLMRollout\n",
    )
    violations, _, _ = check_directory(tmp_path / "verl", tmp_path, whitelist=[])
    rules = {v.rule for v in violations}
    assert rules == {"sibling_engine_isolation", "sibling_rollout_isolation"}

    # Whitelisting the exact source file + target prefix clears only that edge.
    violations_wl, used, _ = check_directory(
        tmp_path / "verl",
        tmp_path,
        whitelist=[("verl/workers/engine/megatron/bad.py", "verl.workers.engine.fsdp")],
    )
    assert used == {0}
    assert len(violations_wl) == 1
    assert violations_wl[0].rule == "sibling_rollout_isolation"


def test_cross_utils_and_upward_imports_rejected(tmp_path: Path):
    """Cross-utils imports and upward imports from workers/utils into trainer are rejected."""
    _seed_minimal_layout(tmp_path)
    _write_py(tmp_path, "verl/trainer/utils/bad.py", "from verl.workers.utils.losses import LOSS\n")
    _write_py(tmp_path, "verl/workers/bad_worker.py", "from verl.trainer.ppo.ray_trainer import BaseRollout\n")
    _write_py(tmp_path, "verl/utils/tensor/bad_util.py", "from verl.workers.utils.losses import LOSS\n")

    violations, _, _ = check_directory(tmp_path / "verl", tmp_path, whitelist=[])
    by_file = {v.source_file: v.rule for v in violations}
    assert by_file == {
        "verl/trainer/utils/bad.py": "cross_utils_isolation",
        "verl/workers/bad_worker.py": "layer_hierarchy",
        "verl/utils/tensor/bad_util.py": "layer_hierarchy",
    }


def test_concrete_backend_encapsulation_and_type_checking_exemption(tmp_path: Path):
    """Trainer importing concrete backend fails at runtime, while TYPE_CHECKING imports are exempt."""
    _seed_minimal_layout(tmp_path)
    _write_py(
        tmp_path,
        "verl/trainer/ppo/bad_trainer.py",
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from verl.workers.rollout.vllm.vllm_rollout import vLLMRollout\n"
        "from verl.workers.engine.fsdp.utils.fsdp_utils import FSDP_UTIL\n",
    )
    violations, _, _ = check_directory(tmp_path / "verl", tmp_path, whitelist=[])
    assert len(violations) == 1
    assert violations[0].rule == "backend_encapsulation"
    assert violations[0].target_module == "verl.workers.engine.fsdp.utils.fsdp_utils"


def test_model_merger_allowed_engine_backends_but_not_rollout_backends(tmp_path: Path):
    """Offline model_merger may read engine checkpoint backends, while rollout backends stay encapsulated."""
    _seed_minimal_layout(tmp_path)
    _write_py(
        tmp_path,
        "verl/model_merger/fsdp_merger.py",
        "from verl.workers.engine.fsdp.utils.fsdp_utils import FSDP_UTIL\n",
    )
    _write_py(
        tmp_path,
        "verl/model_merger/bad_rollout_merger.py",
        "from verl.workers.rollout.vllm.vllm_rollout import vLLMRollout\n",
    )
    violations, _, _ = check_directory(tmp_path / "verl", tmp_path, whitelist=[])
    assert len(violations) == 1
    assert violations[0].source_file == "verl/model_merger/bad_rollout_merger.py"
    assert violations[0].rule == "backend_encapsulation"
