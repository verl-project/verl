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
"""The FSDP delta entry builder must refuse Transformers 5 packed MoE experts.

``_get_per_tensor_param`` (the full / seed export) unfuses ``mlp.experts.gate_up_proj`` and
``mlp.experts.down_proj`` into the per-expert HF keys the rollout loaders consume
(``unfuse_moe_params``); ``get_per_tensor_param_shard``, which the delta export builds on, keeps
the packed name. An identity delta entry for those params therefore references a tensor the
rollout never received during the seed, and the run dies with a ``KeyError`` inside the
receiver's weight loader. Fail fast with an actionable message instead.

GPT-OSS is exempt: ``unfuse_moe_params`` keeps its packed experts as-is, so the full export emits
the same packed name the shard export does and the identity entry is correct.
"""

from types import SimpleNamespace

import pytest
import torch

from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.engine.spec import ShardSpec


def _entry(name, full_shape, model_type="qwen3_moe"):
    # the hook only reads model_config.hf_config.model_type, so skip __init__ and stub that
    engine = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))
    spec = ShardSpec(full_shape=full_shape)
    lidx = torch.tensor([0, 7], dtype=torch.int64)
    lval = torch.zeros(2, dtype=torch.bfloat16)
    return engine._hf_delta_entry(name, spec, 0, lidx, lval)


@pytest.mark.parametrize(
    "name, full_shape",
    [
        ("model.layers.0.mlp.experts.gate_up_proj", (128, 3072, 2048)),
        ("model.layers.0.mlp.experts.down_proj", (128, 2048, 1536)),
    ],
)
def test_packed_moe_delta_entry_raises(name, full_shape):
    with pytest.raises(NotImplementedError, match="packed MoE experts") as exc_info:
        _entry(name, full_shape)
    message = str(exc_info.value)
    assert "checkpoint_engine.backend='nccl'" in message
    assert "'hccl'" not in message


@pytest.mark.parametrize(
    "name, full_shape",
    [
        ("model.layers.0.mlp.experts.gate_up_proj", (128, 3072, 2048)),
        ("model.layers.0.mlp.experts.down_proj", (128, 2048, 1536)),
    ],
)
def test_gpt_oss_packed_moe_delta_entry_passes_through(name, full_shape):
    # the full export leaves gpt_oss experts packed too, so both sides agree on the name
    slots, dtype_str, counts, gidx, _gval = _entry(name, full_shape, model_type="gpt_oss")
    assert slots == [(name, full_shape)]
    assert dtype_str == "bfloat16"
    assert int(counts[0]) == 2
    assert gidx.dtype is torch.int32


def test_unpacked_expert_delta_entry_still_works():
    # already-split experts are 2-D and keep their HF name: the identity path applies
    name = "model.layers.0.mlp.experts.0.gate_proj.weight"
    slots, dtype_str, counts, gidx, _gval = _entry(name, (1536, 2048))
    assert slots == [(name, (1536, 2048))]
    assert dtype_str == "bfloat16"
    assert int(counts[0]) == 2
    assert gidx.dtype is torch.int32


def test_dense_param_delta_entry_still_works():
    name = "model.layers.0.self_attn.o_proj.weight"
    slots, _dtype_str, counts, _gidx, _gval = _entry(name, (2048, 2048))
    assert slots == [(name, (2048, 2048))]
    assert int(counts[0]) == 2
