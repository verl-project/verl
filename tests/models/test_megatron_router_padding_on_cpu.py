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

"""Exercise THD model forwarding with real MCore router auxiliary losses."""

from inspect import signature
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("megatron.core")

from megatron.core import parallel_state as mpu
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler, clear_aux_losses_tracker
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionLayer
from megatron.core.transformer.transformer_config import TransformerConfig

from verl.utils.tensor.model import CausalLMOutputForPPO
from verl.workers.engine.megatron.models.model_forward import gptmodel_forward_model_engine
from verl.workers.engine.megatron.models.model_forward_fused import fused_forward_model_engine
from verl.workers.engine.megatron.models.util import get_thd_padding_mask
from verl.workers.engine.megatron.patch.mtp_patch import patch_engine_mtp


class _RouterModel(torch.nn.Module):
    """Keep the router's real auxiliary-loss autograd path without a CUDA attention layer."""

    def __init__(self, config, groups):
        super().__init__()
        self.config = config
        self.post_process = True
        self.pre_process = True
        self.fused = False
        self.router = TopKRouter(config, pg_collection=groups)
        self.router.set_layer_number(1)
        self.logits = torch.nn.Embedding(16, 4)
        with torch.no_grad():
            generator = torch.Generator().manual_seed(12)
            self.logits.weight.copy_(torch.randn(16, 4, generator=generator))
            self.logits.weight[0].fill_(3.0)

    def forward(self, input_ids, attention_mask, position_ids, packed_seq_params, padding_mask=None, **kwargs):
        self.last_padding_mask = padding_mask
        logits = self.logits(input_ids).transpose(0, 1)
        probabilities, _ = self.router.routing(logits, padding_mask=padding_mask)
        probabilities = probabilities.reshape(logits.shape).transpose(0, 1)
        if self.fused:
            return CausalLMOutputForPPO(log_probs=probabilities.sum(dim=-1))
        return probabilities


@pytest.fixture
def model_parallel(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    mpu.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=1)
    try:
        yield ProcessGroupCollection(
            tp=mpu.get_tensor_model_parallel_group(),
            cp=mpu.get_context_parallel_group(),
            tp_cp=mpu.get_tensor_and_context_parallel_group(),
            tp_dp_cp=mpu.get_tensor_and_data_parallel_group(with_context_parallel=True),
        )
    finally:
        clear_aux_losses_tracker()
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize("aux_coeff,z_coeff", [(0.1, None), (0.0, 0.01), (0.1, 0.01)])
@pytest.mark.parametrize("fused", [False, True])
def test_static_thd_padding_preserves_router_auxiliary_gradients(model_parallel, aux_coeff, z_coeff, fused):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_aux_loss_coeff=aux_coeff,
        moe_z_loss_coeff=z_coeff,
        calculate_per_token_loss=True,
        params_dtype=torch.float32,
    )
    model = _RouterModel(config, model_parallel).train()
    model.fused = fused
    MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(1.0))
    input_ids = torch.nested.as_nested_tensor([torch.tensor([1, 2, 3, 4])], layout=torch.jagged)

    def router_gradients(bucket):
        model.zero_grad(set_to_none=True)
        if fused:
            output = fused_forward_model_engine()(
                model, input_ids, input_ids, {}, 1.0, False, 0, pad_to_length_bucket=bucket
            )["log_probs"]
        else:
            output = gptmodel_forward_model_engine(model, input_ids, {}, pad_to_length_bucket=bucket)
        # Zero main loss isolates the real router's attached aux/z-loss gradients.
        (output.values().sum() * 0).backward()
        clear_aux_losses_tracker()
        return model.logits.weight.grad.detach().clone()

    expected = router_gradients(None)
    assert expected[1:5].norm() > 0
    for bucket in (8, 16):
        actual = router_gradients(bucket)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        assert torch.count_nonzero(actual[0]) == 0


@pytest.mark.parametrize(
    "packing_kwargs,expected_length,valid_positions",
    [
        ({"pad_to_length_bucket": 8}, 8, [0, 1, 2, 3, 4]),
        ({"quant_align_size": 16}, 128, [0, 1, 2, 16, 17]),
    ],
)
def test_router_padding_mask_preserves_real_zero_token_ids(
    model_parallel, packing_kwargs, expected_length, valid_positions
):
    input_ids = torch.nested.as_nested_tensor([torch.tensor([0, 2, 3]), torch.tensor([4, 0])], layout=torch.jagged)
    mask = get_thd_padding_mask(input_ids, **packing_kwargs)
    expected = torch.ones(1, expected_length, dtype=torch.bool)
    expected[0, valid_positions] = False
    torch.testing.assert_close(mask, expected)


def test_explicit_router_padding_mask_is_preserved(model_parallel):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_aux_loss_coeff=0.0,
        moe_z_loss_coeff=0.01,
        calculate_per_token_loss=True,
        params_dtype=torch.float32,
    )
    model = _RouterModel(config, model_parallel).train()
    MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(1.0))
    input_ids = torch.nested.as_nested_tensor([torch.tensor([1, 2, 3, 4])], layout=torch.jagged)
    explicit_mask = torch.ones(1, 8, dtype=torch.bool)
    explicit_mask[0, 1] = False
    output = gptmodel_forward_model_engine(
        model, input_ids, {}, pad_to_length_bucket=8, router_padding_mask=explicit_mask
    )
    (output.values().sum() * 0).backward()
    grad = model.logits.weight.grad
    assert grad[2].norm() > 0
    assert torch.count_nonzero(grad[[0, 1, 3, 4]]) == 0


@pytest.mark.parametrize(
    "routing_type,coefficient,z_coefficient,expect_mask",
    [
        ("none", 0.0, None, False),
        ("aux_loss", 0.0, None, False),
        ("none", 0.1, None, False),
        ("none", 0.0, 0.01, True),
        (["aux_loss", "seq_aux_loss"], [0.0, 0.1], None, True),
        (["aux_loss", "seq_aux_loss"], [0.0, 0.0], None, False),
    ],
)
def test_inactive_router_losses_do_not_add_a_padding_stream(
    model_parallel, routing_type, coefficient, z_coefficient, expect_mask
):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_router_load_balancing_type=routing_type,
        moe_aux_loss_coeff=coefficient,
        moe_z_loss_coeff=z_coefficient,
        params_dtype=torch.float32,
    )
    model = _RouterModel(config, model_parallel).train()
    input_ids = torch.nested.as_nested_tensor([torch.tensor([1, 2, 3, 4])], layout=torch.jagged)
    gptmodel_forward_model_engine(model, input_ids, {}, pad_to_length_bucket=8)
    assert (model.last_padding_mask is not None) == expect_mask


def test_forward_only_router_losses_do_not_add_a_padding_stream(model_parallel):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_aux_loss_coeff=0.1,
        moe_z_loss_coeff=0.01,
        params_dtype=torch.float32,
    )
    model = _RouterModel(config, model_parallel).train()
    input_ids = torch.nested.as_nested_tensor([torch.tensor([1, 2, 3, 4])], layout=torch.jagged)
    with torch.no_grad():
        gptmodel_forward_model_engine(model, input_ids, {}, pad_to_length_bucket=8)
    assert model.last_padding_mask is None


@pytest.mark.parametrize("detach_encoder", [False, True])
def test_mtp_keeps_packed_sequence_ends_masked(detach_encoder):
    if "padding_mask" not in signature(MultiTokenPredictionLayer._get_embeddings).parameters:
        pytest.skip("This MCore version does not pass padding masks through MTP embeddings")

    # Exercise the engine's real patch selection and embedding methods without constructing CUDA layers.
    model = GPTModel.__new__(GPTModel)
    torch.nn.Module.__init__(model)
    layer = MultiTokenPredictionLayer.__new__(MultiTokenPredictionLayer)
    torch.nn.Module.__init__(layer)
    layer.config = SimpleNamespace(mtp_detach_heads=False, sequence_parallel=False, attention_cp_layout="zigzag")
    layer.cp_group = None
    model.mtp = torch.nn.Module()
    model.mtp.layers = torch.nn.ModuleList([layer])
    patch_engine_mtp(model, SimpleNamespace(mtp=SimpleNamespace(detach_encoder=detach_encoder)))

    ids = torch.tensor([[7, 0, 2, 0, 4, 0, 0, 0]])
    positions = torch.tensor([[0, 1, 0, 1, 2, 0, 0, 0]])
    mask = torch.tensor([[False, False, False, False, False, True, True, True]])
    packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=torch.tensor([0, 2, 8], dtype=torch.int32))
    embedding = torch.nn.Embedding(8, 3)
    hidden = torch.zeros(8, 1, 3, requires_grad=True)
    for expected in [
        [False, True, False, False, True, True, True, True],
        [True, True, False, True, True, True, True, True],
    ]:
        ids, positions, mask, *_, decoder_input, hidden = layer._get_embeddings(
            input_ids=ids,
            position_ids=positions,
            embedding=lambda input_ids, position_ids: embedding(input_ids),
            hidden_states=hidden,
            packed_seq_params=packed,
            padding_mask=mask,
        )
        torch.testing.assert_close(mask, torch.tensor([expected]))
        assert decoder_input.requires_grad is (not detach_encoder)
