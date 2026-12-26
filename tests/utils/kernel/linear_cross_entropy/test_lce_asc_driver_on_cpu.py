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
"""CPU tests for the triton-ascend driver selection helper in the Ascend LCE."""

import types

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")

import triton.backends  # noqa: E402

from verl.workers.kernel.linear_cross_entropy.triton import lce_asc  # noqa: E402


class _LazyProxy:
    def __init__(self):
        self._obj = None


class _Triton32DriverConfig:
    """triton-ascend 3.2: no private _active slot, public active/default."""

    def __init__(self):
        self.default = _LazyProxy()
        self.active = self.default

    def set_active(self, driver):
        self.active = driver


class _Triton33DriverConfig:
    """Triton >= 3.3: private _active slot, lazily populated."""

    def __init__(self):
        self._active = None

    def set_active(self, driver):
        self._active = driver


class _ActiveDriver:
    @staticmethod
    def is_active():
        return True


@pytest.fixture
def fake_ascend_backend(monkeypatch):
    monkeypatch.setattr(
        triton.backends,
        "backends",
        {"ascend": types.SimpleNamespace(driver=_ActiveDriver)},
    )


def test_ensure_ascend_driver_handles_triton_32(monkeypatch, fake_ascend_backend):
    config = _Triton32DriverConfig()
    monkeypatch.setattr(lce_asc, "_triton_driver", config)

    lce_asc._ensure_ascend_triton_driver()
    selected = config.active
    assert isinstance(selected, _ActiveDriver)

    # A second call must keep the already-selected driver instance.
    lce_asc._ensure_ascend_triton_driver()
    assert config.active is selected


def test_ensure_ascend_driver_handles_triton_33(monkeypatch, fake_ascend_backend):
    config = _Triton33DriverConfig()
    monkeypatch.setattr(lce_asc, "_triton_driver", config)

    lce_asc._ensure_ascend_triton_driver()
    selected = config._active
    assert isinstance(selected, _ActiveDriver)

    lce_asc._ensure_ascend_triton_driver()
    assert config._active is selected


def test_ensure_ascend_driver_preserves_existing_triton_32_driver(monkeypatch, fake_ascend_backend):
    config = _Triton32DriverConfig()
    existing = object()
    config.set_active(existing)
    monkeypatch.setattr(lce_asc, "_triton_driver", config)

    lce_asc._ensure_ascend_triton_driver()
    assert config.active is existing


def test_ensure_ascend_driver_is_noop_without_triton_driver(monkeypatch):
    monkeypatch.setattr(lce_asc, "_triton_driver", None)
    lce_asc._ensure_ascend_triton_driver()