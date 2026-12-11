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

import pytest
import torch

pytest.importorskip("megatron")

import verl.workers.engine.megatron.utils.router_replay_utils as router_utils
from verl.workers.engine.megatron.transformer_impl import _attach_dcp_recorded_routes
from verl.workers.engine.megatron.utils.dynamic_cp_scheduler import DCP_SAMPLE_IDS


def _nested(parts):
    return torch.nested.as_nested_tensor(parts, layout=torch.jagged)


def test_router_record_and_replay_use_dynamic_cp_size(monkeypatch):
    calls = []
    gathered_dtypes = []
    router = SimpleNamespace(recorded_topk_idx=torch.tensor([[1], [2]]))
    monkeypatch.setattr(router_utils.RouterReplayHelper, "get_micro_batch_router_list", lambda *_args: [router])
    monkeypatch.setattr(
        router_utils,
        "gather_from_sequence_parallel_region",
        lambda tensor, **_kwargs: gathered_dtypes.append(tensor.dtype) or tensor,
    )
    monkeypatch.setattr(router_utils, "scatter_to_sequence_parallel_region", lambda tensor: tensor)
    monkeypatch.setattr(router_utils, "get_current_rank_layer_info", lambda *_args: {"start": 0, "end": 1})
    monkeypatch.setattr(router_utils, "device_name", "cpu")

    # The route tensor reaches preprocess_thd_engine only on the replay side, and by
    # then it is back to int16; the parallel validity mask arrives as bool.
    def fake_preprocess(value, **kwargs):
        calls.append(kwargs["local_cp_size"])
        if value.dtype == torch.int16:
            value = torch.tensor([[[[1]], [[2]]]], dtype=torch.int16)
        elif value.dtype == torch.bool:
            value = torch.ones((1, 2), dtype=torch.bool)
        return value, object(), None

    # postprocess_thd_engine is dtype- and trailing-shape-preserving, so it hands
    # back the uint8 payload merge_router_topk_indices fed into the collectives.
    payload = torch.tensor([[[1]], [[2]]], dtype=torch.int16).view(torch.uint8)
    monkeypatch.setattr(router_utils, "preprocess_thd_engine", fake_preprocess)
    monkeypatch.setattr(
        router_utils,
        "postprocess_thd_engine",
        lambda output, _packed, _input_ids, _batch_size, **kwargs: (
            calls.append(kwargs["local_cp_size"]) or _nested([payload])
        ),
    )

    input_ids = _nested([torch.arange(2)])
    recorded = []
    config = SimpleNamespace(
        fp8=None,
        num_layers=1,
        num_moe_experts=8,
        expert_model_parallel_size=1,
        moe_layer_freq=1,
    )
    router_utils.merge_router_topk_indices(None, input_ids, recorded, config, local_cp_size=2)

    # int16 has no NCCL datatype, so the collective must see the uint8 view while the
    # recorded routes land back as int16.
    assert gathered_dtypes == [torch.uint8]
    assert recorded[0].dtype == torch.int16

    target = {}
    router.set_target_indices = lambda indices, replay_mask=None: target.update(indices=indices, mask=replay_mask)
    router_utils.set_router_replay_data(recorded[0], None, config, local_cp_size=2)

    assert calls == [2, 2, 2, 2]
    torch.testing.assert_close(target["indices"], torch.tensor([[1], [2]]))


@pytest.mark.parametrize("capacity_factor", [None, 0.5, 1.0])
@pytest.mark.parametrize("quant_align_size", [None, 16, 32])
@pytest.mark.parametrize("nested", [False, True])
def test_r2_padding_before_sequence_parallel_scatter(monkeypatch, quant_align_size, nested, capacity_factor):
    """Balance dropless padding while preserving capacity-limited routes exactly."""
    monkeypatch.setattr(router_utils.mpu, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(router_utils.mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(router_utils.mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(router_utils, "device_name", "cpu")
    monkeypatch.setattr(router_utils, "get_current_rank_layer_info", lambda *_args: {"start": 0, "end": 1})

    target = {}
    router = SimpleNamespace(
        set_target_indices=lambda indices, replay_mask=None: target.update(indices=indices, mask=replay_mask)
    )
    monkeypatch.setattr(router_utils.RouterReplayHelper, "get_micro_batch_router_list", lambda *_args: [router])
    scattered = []
    monkeypatch.setattr(
        router_utils,
        "scatter_to_sequence_parallel_region",
        lambda tensor: scattered.append(tensor.clone()) or tensor,
    )

    valid_routes = torch.arange(9 * 8, dtype=torch.int16).reshape(9, 1, 8).remainder(64)
    routes = _nested([valid_routes]) if nested else valid_routes.unsqueeze(0)
    attention_mask = None if nested else torch.ones((1, 9), dtype=torch.bool)
    monkeypatch.setattr(router_utils, "get_thd_quant_align_size", lambda _config: quant_align_size)
    config = SimpleNamespace(
        fp8=None,
        num_layers=1,
        num_moe_experts=64,
        expert_model_parallel_size=32,
        moe_layer_freq=1,
        moe_expert_capacity_factor=capacity_factor,
    )

    router_utils.set_router_replay_data(routes, attention_mask, config, vp_rank=0)

    assert len(scattered) == 1
    pre_scatter = scattered[0]
    num_rows = 8 if quant_align_size is None else 1024
    assert pre_scatter.shape == (num_rows, 1, 8)
    num_valid = 4 if quant_align_size is None else 9
    torch.testing.assert_close(pre_scatter[:num_valid], valid_routes[:num_valid])
    padding = pre_scatter[num_valid:, 0]
    if capacity_factor is None:
        rank_load = torch.bincount((padding // 2).flatten(), minlength=32)
        assert rank_load.sum() == (num_rows - num_valid) * 8
        assert rank_load.max() - rank_load.min() <= 1
        assert (padding.sort(dim=-1).values.diff(dim=-1) != 0).all()
    else:
        # Exact pre-change dispatch input: both token-dropping policies and
        # pad-to-capacity receive the same routes and scores as before.
        expected = torch.zeros_like(pre_scatter)
        expected[:num_valid] = valid_routes[:num_valid]
        torch.testing.assert_close(pre_scatter, expected)
    assert target["mask"] is None
    torch.testing.assert_close(target["indices"], pre_scatter[:, 0].to(torch.int64))


def test_r3_alignment_mask_and_dcp_collection():
    input_ids = _nested([torch.arange(4), torch.arange(3)])
    routes = _nested(
        [
            torch.full((3, 1, 1), 1, dtype=torch.int16),
            torch.full((3, 1, 1), 2, dtype=torch.int16),
        ]
    )
    aligned = router_utils.align_r3_router_replay_data(routes, input_ids)
    mask = router_utils.build_r3_replay_mask(
        input_ids,
        torch.tensor([[1, 1], [0, 0]], dtype=torch.bool),
    )

    assert [part.shape[0] for part in aligned.unbind()] == [4, 3]
    assert [part.tolist() for part in mask.unbind()] == [
        [True, True, True, False],
        [False, False, False],
    ]

    losses = [{DCP_SAMPLE_IDS: [1]}, {DCP_SAMPLE_IDS: [0]}]
    _attach_dcp_recorded_routes(losses, aligned)
    assert [part.shape[0] for part in losses[0]["model_output"]["routed_experts"].unbind()] == [4]
    assert [part.shape[0] for part in losses[1]["model_output"]["routed_experts"].unbind()] == [3]


def test_r3_replay_uses_transformer_engine_padding_for_nvfp4(monkeypatch):
    calls = []
    target = {}
    router = SimpleNamespace(
        set_target_indices=lambda indices, replay_mask=None: target.update(indices=indices, mask=replay_mask)
    )
    monkeypatch.setattr(router_utils, "iter_model_routers", lambda _model: [(1, router)])
    monkeypatch.setattr(router_utils, "scatter_to_sequence_parallel_region", lambda tensor: tensor)
    monkeypatch.setattr(router_utils, "device_name", "cpu")

    def fake_preprocess(value, **kwargs):
        calls.append(kwargs["quant_align_size"])
        trailing_shape = value.shape[2:] if value.is_nested else value.shape[1:]
        padded = torch.zeros((1, 128, *trailing_shape), dtype=value.dtype)
        padded[0, : value.values().shape[0]] = value.values()
        return padded, object(), None

    monkeypatch.setattr(router_utils, "preprocess_thd_engine", fake_preprocess)

    routes = _nested([torch.ones((95, 1, 1), dtype=torch.int16)])
    replay_mask = _nested([torch.ones(95, dtype=torch.bool)])
    config = SimpleNamespace(
        fp8=None,
        fp4="e2m1",
        num_layers=1,
        moe_layer_freq=1,
        experimental_attention_variant=None,
    )

    router_utils.set_router_replay_data(
        routes,
        None,
        config,
        replay_mask=replay_mask,
        model=object(),
    )

    assert calls == [16, 16]
    assert target["indices"].shape == (128, 1)
    assert target["mask"].shape == (128,)
    assert target["mask"][:95].all()
    assert not target["mask"][95:].any()


def test_pp_gather_normalizes_nested_routes_to_cpu(monkeypatch):
    # The nested branch rides all_gather_object, which pickles the tensor, so int16
    # needs no uint8 reinterpretation here.
    local = _nested([torch.tensor([[[1]], [[2]]], dtype=torch.int16)])
    remote = _nested([torch.tensor([[[3]], [[4]]], dtype=torch.int16)])
    monkeypatch.setattr(router_utils.mpu, "get_pipeline_model_parallel_group", lambda: object())
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _group: 2)

    def fake_all_gather(output, value, _group):
        assert value.device.type == "cpu"
        output[:] = [value, remote]

    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather)
    config = SimpleNamespace(pipeline_model_parallel_size=2, virtual_pipeline_model_parallel_size=None)
    routes = router_utils.pp_gather(local, config)

    assert routes.device.type == "cpu"
    assert routes.dtype == torch.int16
    assert [part.tolist() for part in routes.unbind()] == [[[[1], [3]], [[2], [4]]]]


def test_pp_gather_supports_zero_layer_bshd_stage(monkeypatch):
    local = torch.empty((1, 3, 0, 2), dtype=torch.int16)
    remote = torch.arange(12, dtype=torch.int16).reshape(1, 3, 2, 2)
    collective_calls = []

    monkeypatch.setattr(router_utils, "device_name", "cpu")
    monkeypatch.setattr(router_utils.mpu, "get_pipeline_model_parallel_group", lambda: object())
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _group: 2)

    def fake_all_gather(tensor_list, tensor, group, async_op=False):
        collective_calls.append((tuple(tensor.shape), async_op))
        if tensor.numel() == 1:
            tensor_list[0].fill_(0)
            tensor_list[1].fill_(2)
            return
        tensor_list[0].zero_()
        tensor_list[1].copy_(remote.contiguous().view(torch.uint8))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    config = SimpleNamespace(pipeline_model_parallel_size=2, virtual_pipeline_model_parallel_size=None)

    routes = router_utils.pp_gather(local, config)

    assert collective_calls == [((1,), False), ((1, 3, 2, 4), False)]
    assert routes.shape == remote.shape
    torch.testing.assert_close(routes, remote)


def test_reorder_and_merge_vpp_layers_keeps_dense_chunk_placeholder(monkeypatch):
    empty_chunk = torch.empty((1, 3, 0, 2), dtype=torch.int16)
    moe_chunk = torch.arange(6, dtype=torch.int16).reshape(1, 3, 1, 2)
    monkeypatch.setattr(router_utils, "get_schedule_table", lambda *_args: [(0, 0), (0, 1)])

    routes = router_utils.reorder_and_merge_vpp_layers([empty_chunk, moe_chunk], 1, 2, 1)

    assert routes.shape == moe_chunk.shape
    torch.testing.assert_close(routes, moe_chunk)
