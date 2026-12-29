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
"""CPU unit tests for VeOmniEngine SP/CP sequence padding and slicing in prepare_model_inputs."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from tensordict import TensorDict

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

from verl.utils.tensor import tensordict_utils as tu  # noqa: E402
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead  # noqa: E402
from verl.workers.engine.veomni import transformer_impl as veomni_impl  # noqa: E402
from verl.workers.engine.veomni.transformer_impl import (  # noqa: E402
    VeOmniEngineWithLMHead,
    VeOmniEngineWithValueHead,
)


def _fake_prepare_fa_kwargs(position_ids: torch.Tensor):
    pos = position_ids.squeeze(0)
    starts = torch.nonzero(pos == 0, as_tuple=False).flatten().tolist()
    cu = torch.tensor(starts + [pos.numel()], dtype=torch.int32)
    max_len = int((cu[1:] - cu[:-1]).max().item())
    return (cu, cu), (max_len, max_len)


def _make_packed_micro_batch() -> TensorDict:
    input_ids = torch.nested.nested_tensor(
        [torch.tensor([11, 12, 13, 14]), torch.tensor([21, 22, 23, 24])],
        layout=torch.jagged,
    )
    position_ids = torch.nested.nested_tensor(
        [torch.tensor([0, 1, 2, 3]), torch.tensor([0, 1, 2, 3])],
        layout=torch.jagged,
    )
    mb = TensorDict(
        {
            "input_ids": input_ids,
            "position_ids": position_ids,
        },
        batch_size=[2],
    )
    tu.assign_non_tensor_data(mb, "temperature", 1.0)
    tu.assign_non_tensor_data(mb, "use_remove_padding", True)
    tu.assign_non_tensor_data(mb, "use_fused_kernels", False)
    return mb


def _make_engine(cls, config, *, sp_size: int = 2):
    eng = cls.__new__(cls)
    eng.module = SimpleNamespace(config=config)
    eng.use_ulysses_sp = True
    eng.ulysses_sequence_parallel_size = sp_size
    eng.pad_to_length = False
    eng.pad_to_length_bucket = 0
    eng._router_replay = None
    eng.model_config = SimpleNamespace(use_remove_padding=True)
    eng.engine_config = SimpleNamespace(use_remove_padding=True)
    return eng


@pytest.mark.parametrize("engine_cls", [VeOmniEngineWithLMHead, VeOmniEngineWithValueHead])
@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(model_type="deepseek_v3"),
        SimpleNamespace(model_type="deepseek_v41"),
        SimpleNamespace(model_type="deepseek_v41", vision_config=SimpleNamespace()),
    ],
)
def test_veomni_cp_keeps_input_ids_and_position_ids_globally_padded(engine_cls, config):
    """Under Context Parallel (cp_enabled=True, ulysses_enabled=False), both non-VLM and VLM
    models must receive globally padded input_ids and position_ids of identical length."""
    eng = _make_engine(engine_cls, config, sp_size=2)
    ps = SimpleNamespace(sp_enabled=True, sp_size=2, sp_rank=0, cp_enabled=True, ulysses_enabled=False)

    with (
        patch.object(veomni_impl.parallel_state, "get_parallel_state", return_value=ps),
        patch.object(veomni_impl, "prepare_fa_kwargs_from_position_ids", side_effect=_fake_prepare_fa_kwargs),
        patch("verl.workers.engine.fsdp.utils.ulysses.dist.get_world_size", return_value=2),
        patch("verl.workers.engine.fsdp.utils.ulysses.dist.get_rank", return_value=0),
    ):
        model_inputs, output_args = eng.prepare_model_inputs(_make_packed_micro_batch())

    assert model_inputs["input_ids"].shape == (1, 8)
    assert model_inputs["position_ids"].shape == (1, 8)
    assert model_inputs["cu_seq_lens_q"].tolist() == [0, 4, 8]
    assert output_args["input_ids_rmpad_rolled"].shape == (4,)


@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(model_type="deepseek_v3"),
        SimpleNamespace(model_type="deepseek_v41"),
        SimpleNamespace(model_type="deepseek_v41", vision_config=SimpleNamespace()),
    ],
)
def test_veomni_ulysses_sp_slices_input_ids_exactly_once(config):
    """Under Ulysses SP (ulysses_enabled=True, cp_enabled=False), VL_TYPE2INDEX models without
    vision_config must not be double-sliced, and non-VLM models remain sliced once."""
    eng = _make_engine(VeOmniEngineWithLMHead, config, sp_size=2)
    ps = SimpleNamespace(sp_enabled=True, sp_size=2, sp_rank=0, cp_enabled=False, ulysses_enabled=True)

    with (
        patch.object(veomni_impl.parallel_state, "get_parallel_state", return_value=ps),
        patch.object(veomni_impl, "prepare_fa_kwargs_from_position_ids", side_effect=_fake_prepare_fa_kwargs),
        patch("verl.workers.engine.fsdp.utils.ulysses.dist.get_world_size", return_value=2),
        patch("verl.workers.engine.fsdp.utils.ulysses.dist.get_rank", return_value=0),
    ):
        model_inputs, output_args = eng.prepare_model_inputs(_make_packed_micro_batch())

    assert model_inputs["input_ids"].shape == (1, 4)
    assert model_inputs["position_ids"].shape == (1, 4)
    assert model_inputs["cu_seq_lens_q"].tolist() == [0, 4, 8]
    assert output_args["input_ids_rmpad_rolled"].shape == (4,)


def test_fsdp_engine_default_ulysses_slicing_unchanged():
    """Plain FSDPEngineWithLMHead preserves existing is_vlm_model slicing behavior."""
    eng = _make_engine(FSDPEngineWithLMHead, SimpleNamespace(model_type="deepseek_v3"), sp_size=2)
    with (
        patch("verl.workers.engine.fsdp.utils.ulysses.dist.get_world_size", return_value=2),
        patch("verl.workers.engine.fsdp.utils.ulysses.dist.get_rank", return_value=0),
    ):
        model_inputs, _ = eng.prepare_model_inputs(_make_packed_micro_batch())
    assert model_inputs["input_ids"].shape == (1, 4)
    assert model_inputs["position_ids"].shape == (1, 4)
