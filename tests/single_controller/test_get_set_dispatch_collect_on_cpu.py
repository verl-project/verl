# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import os
from unittest.mock import patch

import pytest

from verl.single_controller.base import Worker
from verl.single_controller.base.worker import CollectInfo, DispatchInfo


def _set_worker_env():
    os.environ["RANK"] = "0"
    os.environ["LOCAL_RANK"] = "0"
    os.environ["WORLD_SIZE"] = "2"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12345"


@patch.dict(os.environ)
def test_get_set_dispatch_collect_cpu():
    _set_worker_env()

    ref = Worker()
    ref._register_dispatch_collect_info(mesh_name="actor", dp_rank=0, is_collect=True)

    actor = Worker()
    actor._register_dispatch_collect_info(mesh_name="actor", dp_rank=1, is_collect=False)

    actor_rollout_ref = Worker()
    actor_rollout_ref.set_dispatch_collect(mesh_name="ref", **ref.get_dispatch_collect())
    actor_rollout_ref.set_dispatch_collect(mesh_name="actor", **actor.get_dispatch_collect())

    assert actor_rollout_ref._query_dispatch_info("ref").dp_rank == 0
    assert actor_rollout_ref._query_collect_info("ref").is_collect
    assert actor_rollout_ref._query_dispatch_info("actor").dp_rank == 1
    assert not actor_rollout_ref._query_collect_info("actor").is_collect

    # test conflict mesh_name
    actor2 = Worker()
    actor2._register_dispatch_collect_info(mesh_name="actor", dp_rank=1, is_collect=False)
    with pytest.raises(AssertionError):
        actor_rollout_ref.set_dispatch_collect(mesh_name="actor", **actor2.get_dispatch_collect())


@patch.dict(os.environ)
def test_set_dispatch_collect_rejects_ambiguous_multi_mesh_and_supports_src_mesh_name():
    _set_worker_env()

    # Different dict insertion orders would previously cross-pair dispatch from
    # one mesh with collect from another.
    dispatch_info = {
        "actor": DispatchInfo(dp_rank=1, is_mp_src=True),
        "ref": DispatchInfo(dp_rank=3, is_mp_src=False),
    }
    collect_info = {
        "ref": CollectInfo(is_collect=False),
        "actor": CollectInfo(is_collect=True),
    }

    dst = Worker()
    with pytest.raises(ValueError, match="Ambiguous source meshes"):
        dst.set_dispatch_collect(mesh_name="combined", dispatch_info=dispatch_info, collect_info=collect_info)

    # Failed call must not leave partial state.
    with pytest.raises(AssertionError):
        dst._query_dispatch_info("combined")
    with pytest.raises(AssertionError):
        dst._query_collect_info("combined")

    # Explicit src_mesh_name pairs entries from the same source mesh regardless
    # of dictionary iteration order.
    dst.set_dispatch_collect(
        mesh_name="target_actor",
        dispatch_info=dispatch_info,
        collect_info=collect_info,
        src_mesh_name="actor",
    )
    dst.set_dispatch_collect(
        mesh_name="target_ref",
        dispatch_info=dispatch_info,
        collect_info=collect_info,
        src_mesh_name="ref",
    )

    assert dst._query_dispatch_info("target_actor") == DispatchInfo(dp_rank=1, is_mp_src=True)
    assert dst._query_collect_info("target_actor") == CollectInfo(is_collect=True)
    assert dst._query_dispatch_info("target_ref") == DispatchInfo(dp_rank=3, is_mp_src=False)
    assert dst._query_collect_info("target_ref") == CollectInfo(is_collect=False)


@patch.dict(os.environ)
def test_set_dispatch_collect_rejects_mismatched_empty_and_unknown_source_mesh():
    _set_worker_env()

    dst = Worker()

    # Mismatched keys
    with pytest.raises(ValueError, match="do not match"):
        dst.set_dispatch_collect(
            mesh_name="mismatched",
            dispatch_info={"actor": DispatchInfo(dp_rank=0, is_mp_src=True)},
            collect_info={"ref": CollectInfo(is_collect=True)},
        )

    # Empty tables
    with pytest.raises(ValueError, match="empty"):
        dst.set_dispatch_collect(mesh_name="empty", dispatch_info={}, collect_info={})

    # Unknown explicit src_mesh_name on single-mesh tables
    with pytest.raises(ValueError, match="not found"):
        dst.set_dispatch_collect(
            mesh_name="missing",
            dispatch_info={"actor": DispatchInfo(dp_rank=0, is_mp_src=True)},
            collect_info={"actor": CollectInfo(is_collect=True)},
            src_mesh_name="ref",
        )

    # None of the invalid calls should have mutated dst.
    assert dst.get_dispatch_collect() == {"dispatch_info": {}, "collect_info": {}}


@patch.dict(os.environ)
def test_get_dispatch_collect_returns_defensive_copies():
    _set_worker_env()

    src = Worker()
    src._register_dispatch_collect_info(mesh_name="actor", dp_rank=2, is_collect=True)
    exported = src.get_dispatch_collect()
    exported["dispatch_info"]["injected"] = DispatchInfo(dp_rank=9, is_mp_src=False)
    exported["collect_info"]["injected"] = CollectInfo(is_collect=False)

    assert "injected" not in src.get_dispatch_collect()["dispatch_info"]
    assert "injected" not in src.get_dispatch_collect()["collect_info"]
