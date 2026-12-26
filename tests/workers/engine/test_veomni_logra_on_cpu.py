# Copyright 2026 Individual Contributor: LoGRA contributors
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

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import checkpoint

from verl.workers.engine.veomni.logra import LoGRALinear, LoGRARowAdam, install_logra, parameter_coverage


def _make_layer():
    torch.manual_seed(31)
    layer = install_logra(nn.Linear(8, 6).double(), rank=2)
    return layer, LoGRARowAdam(layer, lr=0.01, weight_decay=0.03)


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_accumulated_sketch_matches_dense_gradient(use_reentrant):
    layer, optimizer = _make_layer()
    dense = nn.Linear(8, 6).double()
    dense.load_state_dict(layer.state_dict())
    x = torch.randn(4, 3, 8, dtype=torch.float64, requires_grad=True)
    ref = x.detach().clone().requires_grad_()
    dense(ref).square().sum().backward()
    for micro in x.chunk(2):
        checkpoint(layer, micro, use_reentrant=use_reentrant).square().sum().backward()

    state = optimizer.state[layer.weight]
    assert layer.weight.requires_grad and layer.weight.grad is None
    torch.testing.assert_close(state["sketch"], dense.weight.grad @ state["projection"].T)
    torch.testing.assert_close(layer.bias.grad, dense.bias.grad)
    torch.testing.assert_close(x.grad, ref.grad)
    optimizer.zero_grad()
    assert layer.bias.grad is None and not state["sketch"].count_nonzero()


def test_rowadam_and_dense_adamw_match_reference():
    layer, optimizer = _make_layer()
    bias = nn.Parameter(layer.bias.detach().clone())
    adamw = torch.optim.AdamW([bias], lr=0.01, weight_decay=0.03)
    state = optimizer.state[layer.weight]
    moment = torch.zeros_like(bias)
    for step in range(1, 5):
        optimizer.zero_grad()
        layer(torch.randn(5, 8, dtype=torch.float64)).square().sum().backward()
        sketch, projection = state["sketch"], state["projection"].clone()
        moment = 0.95 * moment + 0.05 * sketch.square().mean(dim=1)
        rms = (moment / (1 - 0.95**step)).sqrt()
        update = sketch / (rms[:, None] + 1e-8 * rms.mean())
        update *= sketch.norm() / update.norm()
        expected = layer.weight.detach() * (1 - 0.01 * 0.03) - 0.01 * update @ projection
        bias.grad = layer.bias.grad.clone()
        adamw.step()
        optimizer.step()
        torch.testing.assert_close(layer.weight, expected)
        torch.testing.assert_close(layer.bias, bias)
        torch.testing.assert_close(state["row_second_moment"], moment)
        assert not torch.equal(state["projection"], projection)
        assert "exp_avg" not in state and "exp_avg_sq" not in state


def test_joint_gradient_clipping():
    layer, optimizer = _make_layer()
    layer(torch.randn(5, 8, dtype=torch.float64)).sum().backward()
    state = optimizer.state[layer.weight]
    sketch, bias = state["sketch"].clone(), layer.bias.grad.clone()
    norm = torch.cat([(sketch @ state["projection"]).flatten(), bias]).norm()
    torch.testing.assert_close(optimizer.clip_grad_norm_(0.1), norm)
    scale = 0.1 / (norm + 1e-6)
    torch.testing.assert_close(state["sketch"], sketch * scale)
    torch.testing.assert_close(layer.bias.grad, bias * scale)


def test_module_selection_and_coverage():
    model = nn.ModuleDict({"embed": nn.Embedding(8, 8), "proj": nn.Linear(8, 8), "head": nn.Linear(8, 8)})
    model["head"].weight = model["embed"].weight
    model["head"].bias.requires_grad_(False)
    original = {name: id(p) for name, p in model.named_parameters()}
    install_logra(model, rank=2)
    assert isinstance(model["proj"], LoGRALinear) and type(model["head"]) is nn.Linear
    assert {name: id(p) for name, p in model.named_parameters()} == original
    assert {row["name"]: row["update"] for row in parameter_coverage(model)} == {
        "embed.weight": "adamw",
        "proj.weight": "logra_rowadam",
        "proj.bias": "adamw",
        "head.bias": "frozen",
    }


def _fsdp_worker(rank, tmp_path):
    device = os.environ.get("LOGRA_TEST_DEVICE", "cpu")
    if device != "cpu":
        torch.get_device_module(device).set_device(rank)
    dist.init_process_group(
        dist.get_default_backend_for_device(device), init_method=f"file://{tmp_path}/rdzv", rank=rank, world_size=2
    )
    try:
        mesh = init_device_mesh(device, (2,))
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

        def build(sharded):
            torch.manual_seed(73)
            # Odd output sizes exercise uneven row shards.
            model = nn.Sequential(nn.Linear(8, 7, bias=False), nn.Tanh(), nn.Linear(7, 5)).to(device)
            install_logra(model, rank=2)
            if sharded:
                fully_shard(model, mesh=mesh, mp_policy=policy)
            group = mesh.get_group() if sharded else None
            return model, LoGRARowAdam(model, lr=0.01, fused=True, process_group=group)

        model, optimizer = build(True)
        reference, ref_optimizer = build(False)
        inputs = torch.arange(64, device=device).float().reshape(8, 8) / 31
        for step in range(2):
            if step == 1:
                path = tmp_path / f"rank{rank}.pt"
                torch.save((model.state_dict(), optimizer.state_dict()), path)
                model, optimizer = build(True)
                model_state, optim_state = torch.load(path, weights_only=False)
                model.load_state_dict(model_state)
                optimizer.load_state_dict(optim_state)

            model(inputs.chunk(2)[rank]).float().square().mean().backward()
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = reference(inputs).float().square().mean()
            loss.backward()
            norm = optimizer.clip_grad_norm_(0.1)
            ref_norm = ref_optimizer.clip_grad_norm_(0.1)
            torch.testing.assert_close(norm, ref_norm, rtol=0.02, atol=0.002)
            for opt in (optimizer, ref_optimizer):
                opt.step()
                opt.zero_grad()
            for p, q in zip(model.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(p.full_tensor(), q, rtol=0.02, atol=0.002)
    finally:
        dist.destroy_process_group()


def test_two_rank_fsdp2_matches_unsharded_after_resume(tmp_path):
    mp.spawn(_fsdp_worker, args=(tmp_path,), nprocs=2)
