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
"""Which data-parallel mode the VeOmni engine picks. One process with accelerator init cannot use FSDP2.

``veomni.*`` is stubbed as in ``test_veomni_optimizer_build_on_cpu.py`` when VeOmni is not installed; what
``__init__`` calls from VeOmni is patched either way.
"""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

for _mod in (
    "veomni",
    "veomni.arguments",
    "veomni.distributed",
    "veomni.distributed.offloading",
    "veomni.distributed.torch_parallelize",
    "veomni.models",
    "veomni.models.auto",
    "veomni.models.checkpoint",
    "veomni.optim",
    "veomni.utils",
    "veomni.utils.moe_router_replay",
    "veomni.utils.seqlen_pos_transform_utils",
):
    sys.modules.setdefault(_mod, MagicMock())

from verl.utils.distributed.device import get_device_name  # noqa: E402
from verl.workers.config import VeOmniEngineConfig  # noqa: E402
from verl.workers.engine.veomni import transformer_impl  # noqa: E402

DEVICE = get_device_name()


def _build(world_size, **engine_options):
    """Run the engine's ``__init__`` for a job of ``world_size`` processes, without starting one."""
    engine_config = VeOmniEngineConfig(use_torch_compile=False, **engine_options)
    model_config = SimpleNamespace(use_remove_padding=True, lora_rank=0)

    def accelerator(**kwargs):
        return SimpleNamespace(dp_size=kwargs["dp_replicate_size"] * kwargs["dp_shard_size"])

    with (
        patch.object(transformer_impl.dist, "get_world_size", return_value=world_size),
        patch.object(transformer_impl.dist, "get_rank", return_value=0),
        patch.object(transformer_impl, "AcceleratorConfig", side_effect=accelerator),
        patch.object(transformer_impl, "FSDPConfig") as fsdp_config,
        patch.object(transformer_impl, "parallel_state") as parallel_state,
    ):
        parallel_state.get_parallel_state.return_value.sp_enabled = False
        engine = transformer_impl.VeOmniEngine(model_config, engine_config, None, None)
    return engine, fsdp_config


@pytest.mark.parametrize(
    "world_size, init_device, expected",
    [(1, DEVICE, "ddp"), (1, "meta", "fsdp2"), (2, DEVICE, "fsdp2"), (2, "meta", "fsdp2")],
)
def test_data_parallel_mode(world_size, init_device, expected):
    engine, fsdp_config = _build(world_size, init_device=init_device)

    assert engine.data_parallel_mode == expected
    fsdp_config.assert_called_once_with(fsdp_mode=expected)


@pytest.mark.parametrize("offload", ["param_offload", "enable_fsdp_offload"])
def test_only_single_device_mode_rejects_model_offload(offload):
    with pytest.raises(ValueError, match="does not support model offload"):
        _build(1, init_device=DEVICE, **{offload: True})

    assert _build(2, init_device=DEVICE, **{offload: True})[0].data_parallel_mode == "fsdp2"


def test_single_device_snapshot_and_restore():
    engine, _ = _build(1, init_device=DEVICE)
    engine.module = torch.nn.Linear(4, 4)  # plain parameters, as VeOmni leaves them on one device
    before = engine.module.weight.detach().clone()

    saved = engine.save_model_to_cpu()
    with torch.no_grad():
        engine.module.weight.add_(1.0)
    with patch.object(torch.distributed, "barrier"):
        engine.restore_model_from_cpu(saved)

    torch.testing.assert_close(engine.module.weight, before)


def test_single_device_manual_move_to_cpu():
    engine, _ = _build(1, init_device=DEVICE)
    engine.module = torch.nn.Linear(4, 4)  # never wrapped by FSDP2, so it has no reshard()
    engine.optimizer = None

    with patch.object(engine.module, "cpu") as to_cpu:
        engine.to("cpu", optimizer=False)

    to_cpu.assert_called_once_with()
