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
"""The ``veomni`` extra must name a VeOmni release that has Qwen4-Exp, installed deps-free.

0.1.14 is the first PyPI release with ``qwen4_exp``. uv's dependency-metadata override applies only to
the exact version it names; with any other, VeOmni's own ``datasets<=2.21.0`` pin comes back.
"""

from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

tomllib = pytest.importorskip("tomllib")  # Python 3.11+

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_veomni_extra_pins_a_qwen4_release_that_uv_installs_deps_free():
    pyproject = tomllib.loads(PYPROJECT.read_text())
    extra = [Requirement(line) for line in pyproject["project"]["optional-dependencies"]["veomni"]]
    [pin] = [requirement for requirement in extra if requirement.name == "veomni"]
    [specifier] = pin.specifier
    assert specifier.operator == "=="
    assert Version(specifier.version) >= Version("0.1.14")

    overrides = pyproject["tool"]["uv"]["dependency-metadata"]
    assert [entry["version"] for entry in overrides if entry["name"] == "veomni"] == [specifier.version]
