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
"""Exercise real Megatron Core and VeOmni process groups with torchrun on supported accelerators.

Example: PYTHONPATH=. NCCL_CUMEM_ENABLE=1 torchrun --standalone --nproc-per-node=8 \
    tests/special_distributed/check_parallel_comm_suspend.py megatron --tp 2 --pp 2 --ep 2
This checks collective communication, not a model training step or PP-specific P2P groups.
"""

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from verl.plugin.platform import get_platform
from verl.utils.distributed.comm_suspend import TrainingCommCoordinator, iter_megatron_groups, iter_veomni_groups


def topology(args):
    if args.backend == "megatron":
        from megatron.core import parallel_state

        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=args.tp,
            pipeline_model_parallel_size=args.pp,
            context_parallel_size=args.cp,
            expert_model_parallel_size=args.ep,
            expert_tensor_parallel_size=args.etp,
            distributed_timeout_minutes=3,
        )
        return list(iter_megatron_groups(parallel_state))

    from veomni.distributed.parallel_state import _init_parallel_state

    dp = dist.get_world_size() // (args.sp * args.cp)
    state = _init_parallel_state(
        dp_size=dp,
        dp_shard_size=dp,
        ulysses_size=args.sp,
        cp_size=args.cp,
        extra_parallel_sizes=(args.ep,),
        name=None,
    )
    return list(iter_veomni_groups(state))


def check_collectives(groups, device):
    for pg in groups:
        tensor = torch.tensor([dist.get_rank() + 1], device=device)
        dist.all_reduce(tensor, group=pg)
        assert tensor.item() == sum(rank + 1 for rank in dist.get_process_group_ranks(pg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["megatron", "veomni"])
    for key in ("tp", "pp", "cp", "ep", "etp", "sp"):
        parser.add_argument(f"--{key}", type=int, default=1)
    args = parser.parse_args()
    platform = get_platform()
    if not platform.supports_training_comm_suspend():
        raise RuntimeError(f"Training communicator suspension is unavailable on {platform.vendor_name}")
    backend = platform.communication_backend_name()
    platform.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device(platform.device_name, platform.current_device())
    dist.init_process_group(backend, timeout=timedelta(seconds=180))
    try:
        unique = {pg.group_name: pg for pg in topology(args) if pg.size() > 1 and dist.get_backend(pg) == backend}
        groups = [unique[key] for key in sorted(unique)]
        assert groups, "No groups discovered"
        check_collectives(groups, device)
        ctrl = TrainingCommCoordinator(platform)
        for cycle in range(2):
            before = platform.device_module.mem_get_info()[0]
            ctrl.transition(True, groups)
            released = platform.device_module.mem_get_info()[0] - before
            count = len(ctrl.held)
            assert count == len(groups), (count, len(groups))
            ctrl.transition(False)
            assert not ctrl.held
            check_collectives(groups, device)
            print(
                f"rank={dist.get_rank()} cycle={cycle} groups={count} free_delta_mib={released / 2**20:.1f}", flush=True
            )
        dist.barrier(group=ctrl.control)
        if dist.get_rank() == 0:
            print("PASS", vars(args), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
