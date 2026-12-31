# Copyright 2026 Individual Contributor: Yang Hao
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

"""Real FSDP/Gloo regression for gathered root parameters retained after eval."""

from datetime import timedelta
from itertools import product

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from verl.workers.config import FSDPEngineConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
from verl.workers.engine.fsdp.utils.fsdp_utils import get_sharding_strategy


def _eval_reshard_worker(rank, rendezvous_file, strategy):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        empty_root = strategy == "fsdp_empty_root"
        fresh_root = strategy == "fsdp_fresh_root"
        if empty_root or fresh_root:
            strategy = "fsdp"
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("fsdp",))
        single_shard_mesh = init_device_mesh("cpu", (2, 1), mesh_dim_names=("ddp", "fsdp"))
        for fsdp_size, reshard_after_forward, fail_forward in product([-1, 2, 1], [True, False], [False, True]):
            case_mesh = single_shard_mesh if fsdp_size == 1 else mesh
            torch.manual_seed(0)
            model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Linear(16, 8))
            inputs = torch.ones(2, 8)
            if fresh_root:
                expected = model(inputs).detach()
            if strategy == "fsdp":
                kwargs = dict(
                    mesh=case_mesh,
                    device_id=torch.device("cpu"),
                    sharding_strategy=get_sharding_strategy(case_mesh, zero3_enable=reshard_after_forward),
                )
                kwargs["device_mesh"] = kwargs.pop("mesh")
                model[0] = FSDP(model[0], **kwargs)
                if empty_root:
                    model[1] = FSDP(model[1], **kwargs)
                model = FSDP(model, **kwargs)
                if empty_root:
                    assert model._handle is None
            else:
                # Production explicitly passes this bool; None has different root semantics in newer torch.
                fully_shard(model[0], mesh=case_mesh, reshard_after_forward=reshard_after_forward)
                fully_shard(model, mesh=case_mesh, reshard_after_forward=reshard_after_forward)

            # Exercise the real context and module; only bypass engine/model loading.
            engine = object.__new__(FSDPEngine)
            engine.engine_config = FSDPEngineConfig(
                strategy=strategy, fsdp_size=fsdp_size, reshard_after_forward=reshard_after_forward
            )
            engine.device_mesh = case_mesh
            engine.module = model
            engine.ulysses_parallel_group = None
            engine._is_offload_param = False
            engine._is_offload_optimizer = False
            exit_error = RuntimeError("evaluation failed")

            try:
                with engine.eval_mode(disable_auto_offload=True), torch.no_grad():
                    if not fresh_root:
                        expected = model(inputs)
                    if strategy == "fsdp" and fsdp_size != 1 and not empty_root and not fresh_root:
                        gathered_weight = model._handle.flat_param._full_param_padded
                        assert gathered_weight.untyped_storage().nbytes() > 0
                    elif strategy == "fsdp2" and not reshard_after_forward:
                        gathered_weight = model[1].weight
                        assert not isinstance(gathered_weight, DTensor)
                    if fail_forward:
                        raise exit_error
            except RuntimeError as error:
                assert fail_forward and error is exit_error

            if fresh_root:
                assert model._is_root is None
            elif fsdp_size != 1:
                if strategy == "fsdp":
                    if not empty_root:
                        assert gathered_weight.untyped_storage().nbytes() == 0, "evaluation retained the root buffer"
                else:
                    assert isinstance(model[1].weight, DTensor), "evaluation retained the gathered root weight"
                    if not reshard_after_forward:
                        assert gathered_weight.untyped_storage().nbytes() == 0
            assert engine.mode is None
            with engine.eval_mode(disable_auto_offload=True), torch.no_grad():
                torch.testing.assert_close(model(inputs), expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2", "fsdp_empty_root", "fsdp_fresh_root"])
def test_eval_releases_root_parameters_with_resolved_shard_size(tmp_path, strategy):
    mp.spawn(
        _eval_reshard_worker,
        args=(str(tmp_path / "rendezvous"), strategy),
        nprocs=2,
        join=True,
    )
