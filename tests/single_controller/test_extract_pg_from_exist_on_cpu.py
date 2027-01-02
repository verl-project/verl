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
from types import SimpleNamespace

import pytest

from verl.single_controller.ray.base import extract_pg_from_exist


class _FakePlacementGroup:
    def __init__(self, name: str, bundle_count: int):
        self.name = name
        self.bundle_count = bundle_count


class _FakeResourcePool:
    def __init__(self, pgs: list[_FakePlacementGroup] | None = None, fail_if_called: bool = False):
        self._pgs = pgs or []
        self._fail_if_called = fail_if_called
        self.calls = 0

    def get_placement_groups(self) -> list[_FakePlacementGroup]:
        self.calls += 1
        if self._fail_if_called:
            raise AssertionError("get_placement_groups() must not be called on excluded resource pools")
        return list(self._pgs)


def test_extract_pg_from_exist_skips_excluded_pools():
    pg_small = _FakePlacementGroup("small", bundle_count=2)
    pg_large = _FakePlacementGroup("large", bundle_count=4)
    included = _FakeResourcePool([pg_small, pg_large])
    excluded = _FakeResourcePool(fail_if_called=True)
    target = SimpleNamespace(store=[2, 4])

    result = extract_pg_from_exist(
        resource_pools={"actor": included, "cold": excluded},
        src_role_names=["actor"],
        resource_pool=target,
    )

    assert included.calls == 1
    assert excluded.calls == 0
    assert result == [pg_small, pg_large]


def test_extract_pg_from_exist_selects_multiple_roles_without_touching_excluded():
    pg_a = _FakePlacementGroup("a", bundle_count=2)
    pg_b = _FakePlacementGroup("b", bundle_count=8)
    pool_a = _FakeResourcePool([pg_a])
    pool_b = _FakeResourcePool([pg_b])
    excluded = _FakeResourcePool(fail_if_called=True)
    target = SimpleNamespace(store=[1, 4])

    result = extract_pg_from_exist(
        resource_pools={"actor": pool_a, "rollout": pool_b, "excluded": excluded},
        src_role_names=["actor", "rollout"],
        resource_pool=target,
    )

    assert pool_a.calls == 1
    assert pool_b.calls == 1
    assert excluded.calls == 0
    assert result == [pg_a, pg_b]


def test_extract_pg_from_exist_empty_src_role_names_touches_no_pools():
    excluded = _FakeResourcePool(fail_if_called=True)
    target = SimpleNamespace(store=[1])

    with pytest.raises(AssertionError, match="no enough nodes"):
        extract_pg_from_exist(
            resource_pools={"cold": excluded},
            src_role_names=[],
            resource_pool=target,
        )

    assert excluded.calls == 0
