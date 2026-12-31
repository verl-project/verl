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

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy

from verl.workers.engine.fsdp.utils.fsdp_utils import fsdp1_sharded_load_from_cpu, fsdp1_sharded_save_to_cpu

WORLD_SIZE = 2


def _build(strategy, use_orig_params):
    torch.manual_seed(0)
    kwargs = dict(device_id=torch.device("cpu"), sharding_strategy=strategy, use_orig_params=use_orig_params)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 4))
    # The first layer is its own unit, the second one belongs to the root.
    model[0] = FSDP(model[0], **kwargs)
    return FSDP(model, **kwargs)


def _check_policy_switch(rank, strategy, use_orig_params):
    model = _build(strategy, use_orig_params)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.arange(8.0).view(2, 4) + rank

    def infer():
        with torch.no_grad():
            return model(x).clone()

    old_policy = fsdp1_sharded_save_to_cpu(model)
    old_output = infer()
    model(x).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad()

    current_policy = fsdp1_sharded_save_to_cpu(model)
    current_output = infer()
    assert not torch.allclose(current_output, old_output)

    fsdp1_sharded_load_from_cpu(model, old_policy)
    torch.testing.assert_close(infer(), old_output, rtol=0, atol=0)
    fsdp1_sharded_load_from_cpu(model, current_policy)
    torch.testing.assert_close(model(x).detach(), current_output, rtol=0, atol=0)


def _worker(rank, rendezvous_file, strategy):
    dist.init_process_group("gloo", init_method=f"file://{rendezvous_file}", rank=rank, world_size=WORLD_SIZE)
    try:
        for use_orig_params in (False, True):
            _check_policy_switch(rank, strategy, use_orig_params)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("strategy", [ShardingStrategy.FULL_SHARD, ShardingStrategy.SHARD_GRAD_OP])
def test_restored_policy_is_used_by_the_next_forward(tmp_path, strategy):
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"), strategy), nprocs=WORLD_SIZE)
