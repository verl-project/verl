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

import types

import torch

from verl.workers.engine.megatron.patch import mtp_patch


def test_megatron_gptmodel_postprocess_forwards_mtp_input_mask():
    seen_mtp_kwargs = {}

    class _FakeMTP:
        def forward(
            self,
            input_ids,
            position_ids,
            hidden_states,
            attention_mask,
            inference_params,
            rotary_pos_emb,
            rotary_pos_cos,
            rotary_pos_sin,
            packed_seq_params,
            sequence_len_offset,
            embedding,
            mtp_input_mask=None,
            **kwargs,
        ):
            seen_mtp_kwargs["mtp_input_mask"] = mtp_input_mask
            return hidden_states

    model = types.SimpleNamespace(
        share_embeddings_and_output_weights=False,
        mtp=_FakeMTP(),
        embedding=None,
        post_process=False,
        config=types.SimpleNamespace(mtp_num_layers=1),
    )
    mask = torch.tensor([[1, 1, 0]])
    hidden = torch.randn(3, 1, 4)
    out = mtp_patch._megatron_gptmodel_postprocess(
        model,
        hidden_states=hidden,
        input_ids=torch.tensor([[1, 2, 3]]),
        position_ids=torch.tensor([[0, 1, 2]]),
        labels=torch.tensor([[2, 3, 4]]),
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        mtp_in_postprocess=True,
        mtp_input_mask=mask,
    )
    assert out is hidden
    assert seen_mtp_kwargs["mtp_input_mask"] is mask


def test_patched_get_embeddings_for_detach_preserves_tuple_and_cp_group(monkeypatch):
    sentinel_cp = object()
    original_cp = object()
    observed = {}

    class _FakeMTPLayer:
        def __init__(self):
            self.cp_group = original_cp

        def _get_embeddings(self, input_ids, position_ids, embedding, hidden_states, packed_seq_params=None):
            observed["cp_group"] = self.cp_group
            dec = torch.randn(2, 1, 4, requires_grad=True)
            hid = torch.randn(2, 1, 4, requires_grad=False)
            return input_ids, position_ids, "extra_mask", dec, hid

    layer = _FakeMTPLayer()
    layer._get_embeddings_backup = layer._get_embeddings
    monkeypatch.setattr(mtp_patch, "_resolve_cp_group", lambda _self, _psp: sentinel_cp)

    res = mtp_patch._patched_get_embeddings_for_detach(
        layer,
        torch.tensor([[1, 2]]),
        torch.tensor([[0, 1]]),
        None,
        torch.randn(2, 1, 4),
        packed_seq_params="dummy",
    )
    assert len(res) == 5
    assert res[2] == "extra_mask"
    assert not res[-2].requires_grad
    assert res[-1].requires_grad
    assert observed["cp_group"] is sentinel_cp
    assert layer.cp_group is original_cp
