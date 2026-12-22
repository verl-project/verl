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

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from megatron.core.transformer.moe.moe_utils import z_loss_func
from tensordict import TensorDict

from verl.utils.misc import transferqueue_utils as tq
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.megatron import models, transformer_impl
from verl.workers.engine.megatron.patch.router_replay_patch import patched_routing
from verl.workers.engine.megatron.transformer_impl import MegatronEngineWithLMHead
from verl.workers.engine.megatron.utils import dynamic_cp_scheduler as dcp


@pytest.mark.asyncio
async def test_padding_follows_kv_rows_through_reordering(monkeypatch):
    meta = tq.KVBatchMeta(keys=["a", "b", "c"], tags=[{}, {}, {"is_padding": True}], partition_id="train")
    client = SimpleNamespace(async_get_data=AsyncMock(return_value=TensorDict({"sample": torch.arange(3)}, [3])))
    monkeypatch.setattr(tq.tq, "get_client", lambda: client)
    monkeypatch.setattr(
        tq, "async_kv_batch_meta2batch_meta", AsyncMock(return_value=SimpleNamespace(size=3, extra_info={}))
    )
    batch = await tq._async_meta_to_realdata(meta)
    selected = tu.index_select_tensor_dict(batch, [2, 0])
    assert selected[tu.SYNTHETIC_PADDING].tolist() == [True, False]


def _batch():
    # A real, fully masked example has the same length and EOS ids as the synthetic example.
    ids = torch.nested.as_nested_tensor([torch.full((n,), 2) for n in [3, 4, 4]], layout=torch.jagged)
    return TensorDict(
        {
            "input_ids": ids,
            "loss_mask": torch.tensor([[1], [0], [0]]),
            "temperature": torch.ones(3),
            tu.SYNTHETIC_PADDING: torch.tensor([False, True, False]),
        },
        [3],
    )


@pytest.fixture
def engine(monkeypatch):
    engine = object.__new__(MegatronEngineWithLMHead)
    engine.engine_config = SimpleNamespace(use_fused_kernels=False, pad_to_length=False, dynamic_context_parallel=False)
    engine.model_config = SimpleNamespace(
        model_type="language_model",
        hf_config=SimpleNamespace(),
        tokenizer=SimpleNamespace(pad_token_id=0),
        mtp=SimpleNamespace(enable=False),
    )
    engine.tf_config = SimpleNamespace(sequence_parallel=False, num_moe_experts=2, moe_z_loss_coeff=0.001)
    engine.enable_routing_replay = False
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(transformer_impl.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_impl.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_impl.mpu, "get_context_parallel_rank", lambda: 0)
    return engine


def _forward_mask(monkeypatch, engine, batch, pre_process=True):
    model = SimpleNamespace(config=engine.tf_config, pre_process=pre_process)
    forward = Mock(return_value={})
    monkeypatch.setattr(models, "get_mcore_engine_forward_fn", lambda config: forward)
    engine.forward_step(iter([batch]), model, None, lambda **kwargs: None)
    return forward.call_args.kwargs["router_padding_mask"]


@pytest.mark.parametrize("padded_attention", [False, True])
def test_router_z_loss_ignores_synthetic_rows(monkeypatch, engine, padded_attention):
    batch = _batch()
    if padded_attention:
        batch["attention_mask"] = torch.arange(4) < torch.tensor([[3], [4], [4]])
    assert engine._supports_synthetic_padding_mask()
    mask = _forward_mask(monkeypatch, engine, batch).flatten()
    assert mask.tolist() == [False] * 3 + [True] * 4 + [False] * 4
    count = engine._routed_num_tokens(batch)
    assert count == 7
    assert engine._routed_num_tokens(tu.index_select_tensor_dict(batch, [1])) == 0

    # MCore multiplies the masked mean by its valid count before finalization divides by verl's count.
    logits = torch.arange(22, dtype=torch.float32).reshape(11, 2).requires_grad_()
    reference = torch.cat([logits[:3], logits[7:]]).detach().requires_grad_()
    loss = z_loss_func(logits, 0.001, padding_mask=mask) * (~mask).sum() / count
    loss.backward()
    z_loss_func(reference, 0.001).backward()
    assert logits.grad[mask].count_nonzero() == 0
    torch.testing.assert_close(logits.grad[~mask], reference.grad)


@pytest.mark.parametrize("layout", ["zigzag", "contiguous"])
def test_dynamic_cp_preserves_synthetic_span_without_counting_it(monkeypatch, layout):
    scheduler = Mock()
    scheduler.get_groups_and_subsamples.return_value = [[[1, 2, 0], [1, 2, 0]]]
    monkeypatch.setattr(dcp, "get_megatron_dynamic_cp_scheduler_cls", lambda: lambda **kwargs: scheduler)
    planner = dcp.DynamicCPScheduler(max_seqlen_per_dp_cp_rank=8, dp_size=1, cp_size=2)
    masks = []
    for rank in range(2):
        group = SimpleNamespace(size=lambda: 2, rank=lambda rank=rank: rank)
        (micro,) = planner.schedule(_batch(), group, tp_size=1, cp_layout=layout)
        mask = tu.get_non_tensor_data(micro, dcp.DCP_PADDING_MASK, None)
        assert tu.get_non_tensor_data(micro, dcp.DCP_LOCAL_NUM_TOKENS, None) == (~mask).sum()
        masks.append(mask.tolist())
    if layout == "contiguous":
        assert masks == [[True] * 4 + [False] * 2, [False] * 5 + [True]]
    else:
        assert masks == [[True, True, False, False, False, True], [True, True, False, False, False, False]]


def test_sequence_parallel_mask_on_later_pipeline_stage(monkeypatch, engine):
    engine.tf_config.sequence_parallel = True
    monkeypatch.setattr(transformer_impl.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(transformer_impl.mpu, "get_tensor_model_parallel_rank", lambda: 1)
    batch = _batch()
    # TP alignment adds a fourth position to the first, real sequence.
    full = _forward_mask(monkeypatch, engine, batch)
    assert full.tolist() == [[False] * 3 + [True] * 5 + [False] * 4]
    local = _forward_mask(monkeypatch, engine, batch, pre_process=False)
    torch.testing.assert_close(local, full[:, 6:])


def test_untagged_or_disabled_z_loss(monkeypatch, engine):
    batch = _batch().exclude(tu.SYNTHETIC_PADDING)
    assert _forward_mask(monkeypatch, engine, batch) is None
    assert engine._routed_num_tokens(batch) == 11
    engine.tf_config.moe_z_loss_coeff = None
    assert not engine._supports_synthetic_padding_mask()


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize(
    "balancing_type, coeff, supported",
    [
        ("none", 0.01, True),
        ("aux_loss", 0.0, True),
        ("aux_loss", 0.01, False),
        ("seq_aux_loss", 0.01, False),
        ("global_aux_loss", 0.01, False),
        (["aux_loss", "seq_aux_loss"], [0.0, 0.01], False),
        (["none", "aux_loss"], [0.01, 0.0], True),
    ],
)
def test_synthetic_mask_requires_inactive_aux_losses(engine, replay, balancing_type, coeff, supported):
    engine.enable_routing_replay = replay
    engine.tf_config.moe_router_load_balancing_type = balancing_type
    engine.tf_config.moe_aux_loss_coeff = coeff
    assert engine._supports_synthetic_padding_mask() is supported


def test_replay_forwards_flattened_padding_mask_to_z_loss():
    router = SimpleNamespace(
        config=SimpleNamespace(num_moe_experts=2, moe_expert_capacity_factor=None),
        routing_type="sinkhorn",
        training=False,
        enable_expert_bias=False,
        apply_z_loss=Mock(side_effect=lambda logits, **kwargs: logits),
        sinkhorn_load_balancing=lambda logits: (logits, None),
    )
    mask = torch.tensor([[False], [True]])
    patched_routing(router, torch.ones(2, 1, 2), padding_mask=mask)
    torch.testing.assert_close(router.apply_z_loss.call_args.kwargs["padding_mask"], mask.flatten())
