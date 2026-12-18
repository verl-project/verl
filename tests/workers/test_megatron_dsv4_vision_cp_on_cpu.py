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

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from verl.workers.engine.megatron.models import util
from verl.workers.engine.megatron.models.model_forward import gptmodel_forward_model_engine
from verl.workers.engine.megatron.transformer_impl import MegatronEngine


@pytest.mark.parametrize("vision", [False, True])
def test_dsv4_cp_provider_overrides(vision):
    engine = object.__new__(MegatronEngine)
    hf_config = SimpleNamespace(model_type="deepseek_v4")
    if vision:
        hf_config.vision_dim = 1024
    engine.model_config = Mock(model_type="language_model", hf_config=hf_config)
    engine.engine_config = Mock(
        dtype="bfloat16",
        context_parallel_size=2,
        dynamic_context_parallel=False,
        override_transformer_config={},
        virtual_pipeline_model_parallel_size=None,
    )
    engine._real_nvfp4_enabled = False
    engine.enable_routing_replay = False
    bridge = Mock()
    provider = bridge.AutoBridge.from_hf_pretrained.return_value.to_megatron_provider.return_value
    provider.apply_overrides_and_finalize.side_effect = StopIteration

    with (
        patch("verl.workers.engine.megatron.transformer_impl.check_mtp_config"),
        patch.dict(sys.modules, {"verl.workers.engine.megatron.models.bridge": bridge}),
        pytest.raises(StopIteration),
    ):
        engine._build_tf_config()

    overrides = provider.apply_overrides_and_finalize.call_args.kwargs["overrides"]
    assert overrides["context_parallel_size"] == 2
    if vision:
        assert "cp_partition_mode" not in overrides
        assert "sequence_packing_scheduler" not in overrides
    else:
        assert overrides["cp_partition_mode"] == "contiguous"
        assert overrides["sequence_packing_scheduler"] == "default_dynamic_cp"


@pytest.mark.parametrize("rank", [0, 1])
def test_image_straddles_cp_boundary(monkeypatch, rank):
    # The first four rows end inside the image [10, 11, 12, 13]. Each document has one pad row.
    ids = torch.nested.as_nested_tensor([torch.tensor([1, 10, 11, 12, 13]), torch.tensor([2])], layout=torch.jagged)
    packed = torch.tensor([[1, 10, 11, 12, 13, 0, 2, 0]])
    labels = torch.tensor([[10, 11, 12, 13, 1, 0, 2, 0]])
    monkeypatch.setattr(util.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(util.mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(util.mpu, "get_context_parallel_rank", lambda: rank)
    monkeypatch.setattr(util.mpu, "get_context_parallel_group", lambda: None)
    monkeypatch.setattr(util, "_PACKED_SEQ_PARAMS_HAS_CP_PARTITION_MODE", False)
    monkeypatch.setattr(util, "is_npu_available", False)

    # A text model still needs native support for the contiguous partition.
    with pytest.raises(ValueError, match="requires PackedSeqParams.cp_partition_mode"):
        util.preprocess_thd_engine(ids, cp_layout="contiguous")

    def gather(outputs, local, group):
        assert torch.equal(local, labels.chunk(2, dim=1)[rank])
        outputs[1 - rank] = labels.chunk(2, dim=1)[1 - rank]

    monkeypatch.setattr(torch.distributed, "all_gather", gather)

    def forward(input_ids, **kwargs):
        assert torch.equal(input_ids, packed)
        return input_ids.chunk(2, dim=1)[rank]

    model = Mock(config=SimpleNamespace(context_parallel_size=2), post_process=True, side_effect=forward)
    model.build_image_records.return_value = ["image"]
    result = gptmodel_forward_model_engine(
        model,
        ids,
        {"patches": torch.ones(1)},
        logits_processor=lambda logits, label: {"label": label},
        logits_processor_args={"label": ids},
        cp_layout=MegatronEngine._get_context_parallel_layout(model),
    )

    args = model.call_args.kwargs
    assert torch.equal(model.build_image_records.call_args.args[1], packed)
    assert args["images"] == ["image"]
    params = args["packed_seq_params"]
    assert params.dsv4_split_after_embedding
    assert params.cu_seqlens_q.tolist() == params.cu_seqlens_kv.tolist() == [0, 5, 6]
    assert params.cu_seqlens_q_padded.tolist() == params.cu_seqlens_kv_padded.tolist() == [0, 6, 8]
    assert result["label"].values().tolist() == [10, 11, 12, 13, 1, 2]
