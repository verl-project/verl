# Copyright 2026 Individual Contributor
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
from megatron.core import parallel_state as mpu
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig

from verl.workers.engine.megatron.utils.megatron_utils import (
    copy_megatron_model_to_cpu,
    restore_megatron_model_from_cpu,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_policy_snapshot_buffers(device):
    model = torch.nn.Module()
    model.register_buffer("counter", torch.tensor(1, device=device))
    model.register_buffer("cache", torch.tensor(0, device=device), persistent=False)
    model.register_buffer("optional", None)

    first = copy_megatron_model_to_cpu([model])
    model.counter.add_(1)
    second = copy_megatron_model_to_cpu([model])
    model.cache.add_(1)

    for snapshot, expected in [(first, 1), (second, 2), (first, 1)]:
        restore_megatron_model_from_cpu([model], snapshot)
        assert model.counter.item() == expected
        assert model.cache.item() == 1


def test_ddp_policy_snapshot_restores_router_bias(tmp_path):
    dist.init_process_group("gloo", init_method=(tmp_path / "rdzv").as_uri(), rank=0, world_size=1)
    try:
        mpu.initialize_model_parallel()
        config = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=1,
            num_moe_experts=4,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
        )
        router = TopKRouter(config, pg_collection=ProcessGroupCollection.use_mpu_process_groups()).cuda()
        model = DistributedDataParallel(config, DistributedDataParallelConfig(use_distributed_optimizer=True), router)
        with torch.no_grad():
            bias = router.expert_bias
            logits = bias.new_tensor([[[3.0, 2.0, 1.0, 0.0]]])
            _, original_route = router.routing(logits)
            snapshot = copy_megatron_model_to_cpu([model])
            bias[-1] = 1
            _, changed_route = router.routing(logits)
            assert not torch.equal(changed_route, original_route)
            router.local_tokens_per_expert.add_(1)

            restore_megatron_model_from_cpu([model], snapshot)
            assert router.expert_bias is bias
            torch.testing.assert_close(bias, torch.zeros_like(bias))
            torch.testing.assert_close(router.local_tokens_per_expert, torch.ones_like(bias))
            _, restored_route = router.routing(logits)
            torch.testing.assert_close(restored_route, original_route)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
