# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""CPU tests for the host-swapped AdamW used by the DSV4.1 device-param layout.

``AdamWSwap`` itself needs an accelerator (it creates streams and zero-storage
device DTensors at construction), so these tests cover the parts that decide
what the engine and a checkpoint see: the parameter filter, the optimizer
resolution and the explicit refusal of optimizer checkpoints.
"""

import importlib
import inspect

import pytest
import torch

pytest.importorskip("fsdp_turbo")

from verl.workers.engine.fsdp.utils import dsv41_swap_optim as swap_optim  # noqa: E402


@pytest.mark.parametrize("value", [0.0, -0.1, 1.5])
def test_validate_mem_fraction_rejects_out_of_range(value):
    with pytest.raises(ValueError):
        swap_optim.validate_mem_fraction(value, "mem_fraction_static")


@pytest.mark.parametrize("value", [0.25, 1.0])
def test_validate_mem_fraction_accepts_in_range(value):
    assert swap_optim.validate_mem_fraction(value, "mem_fraction_static") == value


def test_state_dict_and_load_state_dict_refuse_optimizer_checkpoints():
    """Both directions raise: the host moments cannot round-trip through a checkpoint."""
    optimizer = swap_optim.AdamWSwapSafe.__new__(swap_optim.AdamWSwapSafe)

    with pytest.raises(RuntimeError, match="save_freq=-1"):
        optimizer.state_dict()
    with pytest.raises(RuntimeError, match="save_freq=-1"):
        optimizer.load_state_dict({})


def test_optimizer_is_resolvable_like_build_optimizer():
    """``build_optimizer`` resolves ``optimizer_impl`` + ``optimizer`` dynamically."""
    module = importlib.import_module("verl.workers.engine.fsdp.utils.dsv41_swap_optim")
    optimizer_cls = getattr(module, "AdamWSwapSafe")

    from fsdp_turbo.memory.swap_optimizer import AdamWSwap

    assert issubclass(optimizer_cls, AdamWSwap)

    # build_optimizer passes lr/weight_decay (+ betas for names containing "adam").
    parameters = inspect.signature(optimizer_cls.__init__).parameters
    for name in ("lr", "weight_decay", "betas"):
        assert name in parameters


class _FakeShardedParam:
    """Stands in for an FSDP2 DTensor: the swapper only needs ``to_local``."""

    def __init__(self, requires_grad=True):
        self.requires_grad = requires_grad

    def to_local(self):
        return torch.zeros(1)


def test_split_swap_params_keeps_only_trainable_sharded_params():
    sharded = _FakeShardedParam()
    frozen_sharded = _FakeShardedParam(requires_grad=False)
    frozen_plain = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    engram = torch.nn.Parameter(torch.zeros(3), requires_grad=True)
    engram._engram_host_offload = True

    managed, skipped = swap_optim.split_swap_params(iter([sharded, frozen_sharded, frozen_plain, engram]))

    assert managed == [sharded]
    assert len(skipped) == 3
    assert skipped[0] is frozen_sharded
    assert skipped[1] is frozen_plain
    assert skipped[2] is engram


def test_split_swap_params_rejects_unknown_trainable_plain_param():
    plain = torch.nn.Parameter(torch.zeros(2), requires_grad=True)

    with pytest.raises(ValueError, match="neither FSDP-managed"):
        swap_optim.split_swap_params([plain])


def test_split_swap_params_skips_host_engram_before_sharding():
    """A host Engram table is never swapped, even if it is sharded and trainable."""
    engram = _FakeShardedParam()
    engram._engram_host_offload = True

    managed, skipped = swap_optim.split_swap_params([engram])

    assert managed == []
    assert skipped == [engram]
