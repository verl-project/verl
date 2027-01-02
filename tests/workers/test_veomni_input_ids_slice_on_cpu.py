# Copyright 2026 Individual Contributor: Zupeng Wang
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

"""Exercise packed input preparation without launching a distributed process group."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from tensordict import TensorDict
from transformers.modeling_flash_attention_utils import prepare_fa_kwargs_from_position_ids

from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.engine.fsdp.utils import ulysses


@pytest.fixture
def veomni(monkeypatch):
    # VeOmni is optional in CPU CI. Keep verl's real input transforms and shard collator.
    for name in (
        "veomni",
        "veomni.arguments",
        "veomni.distributed",
        "veomni.distributed.torch_parallelize",
        "veomni.models.auto",
        "veomni.models.checkpoint",
        "veomni.optim",
        "veomni.utils.seqlen_pos_transform_utils",
    ):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, MagicMock())

    from verl.workers.engine.veomni import transformer_impl

    monkeypatch.setattr(transformer_impl, "prepare_fa_kwargs_from_position_ids", prepare_fa_kwargs_from_position_ids)
    return transformer_impl


@pytest.fixture
def packed_batch(monkeypatch):
    # Use rank 1 so the test also checks which half of the packed tokens survives.
    monkeypatch.setattr(ulysses, "dist", SimpleNamespace(get_world_size=lambda group: 2))
    monkeypatch.setattr(ulysses, "get_ulysses_sequence_parallel_rank", lambda: 1)
    offsets = torch.tensor([0, 4, 8])
    return TensorDict(
        {
            "input_ids": torch.nested.nested_tensor_from_jagged(torch.arange(8), offsets=offsets),
            "position_ids": torch.nested.nested_tensor_from_jagged(torch.arange(4).repeat(2), offsets=offsets),
            "temperature": torch.ones(2),
        },
        batch_size=[2],
    )


def _prepare_inputs(engine_cls, config, batch):
    engine = object.__new__(engine_cls)
    engine.module = SimpleNamespace(config=config)
    engine.pad_to_length = False
    engine.use_ulysses_sp = True
    engine.ulysses_sequence_parallel_size = 2
    engine._router_replay = None
    return engine.prepare_model_inputs(batch)


@pytest.mark.parametrize("head", ["VeOmniEngineWithLMHead", "VeOmniEngineWithValueHead"])
@pytest.mark.parametrize("cp", [True, False], ids=["cp", "ulysses"])
@pytest.mark.parametrize(
    "config, ulysses_input_len",
    [
        pytest.param(SimpleNamespace(model_type="deepseek_v3"), 4, id="deepseek_v3"),
        pytest.param(SimpleNamespace(model_type="deepseek_v41"), 4, id="deepseek_v41"),
        pytest.param(SimpleNamespace(model_type="qwen3_vl", vision_config={}), 4, id="qwen3_vl"),
        # An unlisted VLM still receives global IDs for sharding after embedding.
        pytest.param(SimpleNamespace(model_type="other_vlm", vision_config={}), 8, id="other_vlm"),
    ],
)
def test_veomni_input_sharding(veomni, monkeypatch, packed_batch, head, cp, config, ulysses_input_len):
    state = SimpleNamespace(cp_enabled=cp, ulysses_enabled=not cp, sp_size=2, sp_rank=1)
    monkeypatch.setattr(veomni, "parallel_state", SimpleNamespace(get_parallel_state=lambda: state))

    inputs, output_args = _prepare_inputs(getattr(veomni, head), config, packed_batch)

    assert inputs["cu_seq_lens_q"].tolist() == [0, 4, 8]
    assert inputs["position_ids"].shape == (1, 8 if cp else 4)
    expected_len = 8 if cp else ulysses_input_len
    torch.testing.assert_close(inputs["input_ids"], torch.arange(8 - expected_len, 8).unsqueeze(0))
    if config.model_type in veomni.VL_TYPE2INDEX:
        # The collator needs the global IDs to be available when the masks are built.
        assert inputs["image_mask"].shape == inputs["video_mask"].shape == (1, 8)
    assert output_args["input_ids_rmpad_rolled"].tolist() == [5, 6, 7, 0]
    assert output_args["temperature_rmpad"].shape == (4,)


@pytest.mark.parametrize(
    "config, length",
    [
        (SimpleNamespace(model_type="deepseek_v3"), 4),
        (SimpleNamespace(model_type="deepseek_v41"), 4),
        (SimpleNamespace(model_type="qwen3_vl", vision_config={}), 8),
    ],
)
def test_fsdp_input_sharding(packed_batch, config, length):
    inputs, _ = _prepare_inputs(FSDPEngineWithLMHead, config, packed_batch)
    assert inputs["input_ids"].shape == inputs["position_ids"].shape == (1, length)
