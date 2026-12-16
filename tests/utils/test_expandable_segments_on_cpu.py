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
"""CPU tests for the expandable_segments state tracking used by weight sync."""

import pytest

from verl.utils.distributed import device

_ENV_VARS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_NPU_ALLOC_CONF", "PYTORCH_ALLOC_CONF")


class _FakePlatform:
    def __init__(self, calls):
        self.calls = calls

    def set_allocator_settings(self, settings):
        self.calls.append(settings)


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setattr(device, "_expandable_segments", None)
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_set_and_get_round_trip(monkeypatch):
    calls = []
    monkeypatch.setattr(device, "get_platform", lambda: _FakePlatform(calls))
    assert device.get_expandable_segments() is False
    device.set_expandable_segments(True)
    assert device.get_expandable_segments() is True
    assert calls == ["expandable_segments:True"]
    device.set_expandable_segments(False)
    assert device.get_expandable_segments() is False
    assert calls[-1] == "expandable_segments:False"


def test_env_fallback(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,expandable_segments:True")
    assert device.get_expandable_segments() is True


def test_env_fallback_false(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    assert device.get_expandable_segments() is False


def test_env_fallback_selects_the_active_config_var(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    assert device.get_expandable_segments() is False


def test_env_fallback_last_value_wins(monkeypatch):
    monkeypatch.setenv(
        "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False,expandable_segments:True"
    )
    assert device.get_expandable_segments() is True
