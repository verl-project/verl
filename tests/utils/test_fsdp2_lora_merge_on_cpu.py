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
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from verl.workers.engine.fsdp.utils.fsdp_utils import merged_lora_context

peft = pytest.importorskip("peft")


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        # out_features 1 and 2 are smaller than the FSDP size (4); 16 is not.
        self.shared_expert_gate = nn.Linear(32, 1, bias=False)
        self.narrow_proj = nn.Linear(32, 2, bias=True)
        self.proj = nn.Linear(32, 16, bias=False)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _Block()


def _worker(rank, world_size, rendezvous_file, backup_adapters, base_dtype):
    from peft.tuners.lora import LoraLayer

    dist.init_process_group("gloo", init_method=f"file://{rendezvous_file}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        # Base weights may be bf16 while LoRA weights stay fp32, as in training.
        model = peft.get_peft_model(
            _Model().to(base_dtype),
            peft.LoraConfig(r=8, lora_alpha=16, target_modules=["shared_expert_gate", "narrow_proj", "proj"]),
        )
        layers = {name: m for name, m in model.named_modules() if isinstance(m, LoraLayer)}
        base, expected = {}, {}
        with torch.no_grad():
            for name, m in layers.items():
                m.lora_A["default"].weight.uniform_(0.1, 0.2)
                m.lora_B["default"].weight.uniform_(0.3, 0.4)
                base[name] = m.get_base_layer().weight.detach().clone()
                expected[name] = (base[name] + m.get_delta_weight("default")).to(base_dtype)

        mesh = init_device_mesh("cpu", (world_size,))
        fully_shard(model.base_model.model.block, mesh=mesh)
        fully_shard(model, mesh=mesh)
        tol = {} if base_dtype == torch.float32 else {"rtol": 1e-2, "atol": 2e-2}

        with merged_lora_context(model, backup_adapters=backup_adapters):
            for name, m in layers.items():
                assert m.merged
                torch.testing.assert_close(m.get_base_layer().weight.full_tensor(), expected[name], **tol)

        for name, m in layers.items():
            assert not m.merged
            restored = m.get_base_layer().weight.full_tensor()
            if backup_adapters:
                torch.testing.assert_close(restored, base[name], rtol=0, atol=0)
            else:
                torch.testing.assert_close(restored, base[name], **tol)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("backup_adapters", [True, False])
@pytest.mark.parametrize("base_dtype", [torch.float32, torch.bfloat16])
def test_fsdp2_lora_merge_narrow_linear(tmp_path, backup_adapters, base_dtype):
    """LoRA merge/unmerge under FSDP2 for linear layers with out_features < FSDP size."""
    world_size = 4
    mp.spawn(
        _worker,
        args=(world_size, str(tmp_path / "rdzv"), backup_adapters, base_dtype),
        nprocs=world_size,
        join=True,
    )
