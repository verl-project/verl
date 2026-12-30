# Copyright 2026 Individual Contributor: Zhibo Zhang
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
"""CPU tests for SGLang deterministic-inference wiring and per-request sampling seeds."""

import os
import subprocess
import sys

import pytest

from verl.workers.rollout.sglang.utils import deterministic_sampling
from verl.workers.rollout.sglang.utils.deterministic_sampling import (
    apply_full_determinism,
    derive_sampling_seed,
    inject_sampling_seed,
    uses_deterministic_sampling,
)


def test_full_determinism_enables_sglang_deterministic_inference():
    engine_kwargs = {"attention_backend": "fa3"}
    apply_full_determinism(engine_kwargs, full_determinism=True)
    assert engine_kwargs == {"attention_backend": "fa3", "enable_deterministic_inference": True}
    assert uses_deterministic_sampling(engine_kwargs)


def test_full_determinism_off_leaves_engine_kwargs_untouched():
    engine_kwargs = {"attention_backend": "fa3"}
    apply_full_determinism(engine_kwargs, full_determinism=False)
    assert engine_kwargs == {"attention_backend": "fa3"}
    assert not uses_deterministic_sampling(engine_kwargs)


def test_full_determinism_accepts_explicit_true():
    engine_kwargs = {"enable_deterministic_inference": True}
    apply_full_determinism(engine_kwargs, full_determinism=True)
    assert engine_kwargs == {"enable_deterministic_inference": True}


def test_full_determinism_rejects_explicit_false():
    with pytest.raises(ValueError, match="enable_deterministic_inference"):
        apply_full_determinism({"enable_deterministic_inference": False}, full_determinism=True)


@pytest.mark.parametrize(
    "engine_kwargs",
    [
        {"enable_deterministic_inference": True},
        # SGLang turns on deterministic inference for the on-policy target on its own.
        {"rl_on_policy_target": "fsdp"},
    ],
)
def test_engine_kwargs_alone_also_trigger_seeded_sampling(engine_kwargs):
    # Users who pass the SGLang flags directly (without rollout.full_determinism) hit the
    # same default-seed collapse, so they get per-request seeds too.
    assert uses_deterministic_sampling(engine_kwargs)


def test_seed_is_reproducible_and_in_sglang_range():
    seed = derive_sampling_seed(42, "det-7")
    assert seed == derive_sampling_seed(42, "det-7")
    assert isinstance(seed, int)
    assert -(2**63) <= seed <= 2**63 - 1


def test_seeds_differ_across_group_samples_and_base_seeds():
    # The agent loop gives each of the n samples of a prompt its own det-{priority} id.
    group = [derive_sampling_seed(42, f"det-{priority}") for priority in range(64)]
    assert len(set(group)) == len(group)
    assert derive_sampling_seed(42, "det-0") != derive_sampling_seed(43, "det-0")


def test_seed_does_not_depend_on_pythonhashseed():
    # Load the module file directly so the child process does not import the whole package.
    code = (
        "import importlib.util, sys;"
        "spec = importlib.util.spec_from_file_location('m', sys.argv[1]);"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
        "print(m.derive_sampling_seed(42, 'det-3'))"
    )
    outputs = set()
    for hash_seed in ("0", "1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        result = subprocess.run(
            [sys.executable, "-c", code, deterministic_sampling.__file__],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.add(result.stdout.strip())
    assert outputs == {str(derive_sampling_seed(42, "det-3"))}


def test_inject_respects_caller_seed():
    params = {"temperature": 1.0, "sampling_seed": 123}
    inject_sampling_seed(params, base_seed=42, request_id="det-0")
    assert params["sampling_seed"] == 123


def test_inject_fills_missing_or_none_seed():
    for params in ({"temperature": 1.0}, {"temperature": 1.0, "sampling_seed": None}):
        inject_sampling_seed(params, base_seed=42, request_id="det-0")
        assert params["sampling_seed"] == derive_sampling_seed(42, "det-0")
