# Copyright 2026 Huawei Technologies Co., Ltd.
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
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead


def _nested(rows):
    return torch.nested.as_nested_tensor(rows, layout=torch.jagged)


def _batch_and_engine():
    ids = [torch.arange(5), torch.arange(3), torch.arange(2)]
    route_rows = [torch.arange(row.numel() * 6, dtype=torch.int16).view(-1, 3, 2) for row in ids]
    # Simulate vLLM unrecorded last token and synthetic filler sample (all-zero rows).
    route_rows[0][-1] = 0
    route_rows[1][-1] = 0
    route_rows[2][:] = 0
    data = TensorDict(
        {
            "input_ids": _nested(ids),
            "position_ids": _nested(ids),
            "routed_experts": _nested(route_rows),
            "response_mask": _nested([torch.ones(2), torch.ones(1), torch.zeros(1)]),
        },
        batch_size=[3],
    )
    tu.assign_non_tensor(data, use_remove_padding=True, enable_routing_replay=True, temperature=1.0)
    engine = object.__new__(FSDPTurboEngineWithLMHead)
    engine.pad_to_length = False
    engine.mode = "train"
    engine.use_ulysses_sp = False
    engine.ulysses_sequence_parallel_size = 1
    engine.engine_config = SimpleNamespace(router_replay={"mode": "R3"})
    return data, engine, route_rows


@pytest.mark.parametrize("pad_to_length", [None, 12])
def test_packed_mode_aligns_and_appends_minus_one_pad_suffix(pad_to_length):
    data, engine, route_rows = _batch_and_engine()
    engine.pad_to_length = bool(pad_to_length)
    engine.pad_to_length_bucket = pad_to_length or 0

    inputs, output_args = engine.prepare_model_inputs(data)
    expected_len = pad_to_length or 10
    assert inputs["input_ids"].shape == (1, expected_len)
    assert output_args["pad_size"] == (expected_len - 10)

    packed = inputs["routed_experts"]
    assert packed.shape == (1, expected_len, 3, 2)
    assert packed.dtype == torch.int32
    expected_valid = torch.cat(route_rows, dim=0).int()
    torch.testing.assert_close(packed[0, :10], expected_valid)
    if pad_to_length:
        assert (packed[0, 10:] == -1).all()


def test_packed_mode_cp_slices_non_vlm_and_keeps_global_for_vlm(monkeypatch):
    data, engine, route_rows = _batch_and_engine()
    engine.use_ulysses_sp = True
    engine.ulysses_sequence_parallel_size = 2
    engine._parallel_state = SimpleNamespace(get_cp_rank=lambda: 1)

    # Non-VLM: super() already sliced input_ids to local shard length 5.
    monkeypatch.setattr(
        FSDPTurboEngineWithLMHead.__bases__[0],
        "prepare_model_inputs",
        lambda self, mb: ({"input_ids": torch.zeros((1, 5), dtype=torch.long)}, {"pad_size": 0}),
    )
    inputs_text, _ = engine.prepare_model_inputs(data)
    expected_all = torch.cat(route_rows, dim=0).int()
    assert inputs_text["routed_experts"].shape == (1, 5, 3, 2)
    torch.testing.assert_close(inputs_text["routed_experts"][0], expected_all[5:10])

    # VLM: super() keeps global length 10 so FSDPTurbo slices post-embedding.
    monkeypatch.setattr(
        FSDPTurboEngineWithLMHead.__bases__[0],
        "prepare_model_inputs",
        lambda self, mb: ({"input_ids": torch.zeros((1, 10), dtype=torch.long)}, {"pad_size": 0}),
    )
    inputs_vlm, _ = engine.prepare_model_inputs(data)
    assert inputs_vlm["routed_experts"].shape == (1, 10, 3, 2)
    torch.testing.assert_close(inputs_vlm["routed_experts"][0], expected_all)


def test_disabled_or_invalid_inputs():
    data, engine, _ = _batch_and_engine()
    routes = data.pop("routed_experts")
    tu.assign_non_tensor(data, enable_routing_replay=False)
    inputs, _ = engine.prepare_model_inputs(data)
    assert "routed_experts" not in inputs

    tu.assign_non_tensor(data, enable_routing_replay=True)
    with pytest.raises(ValueError, match="requires routed_experts"):
        engine.prepare_model_inputs(data)

    data["routed_experts"] = _nested([row[:-1] for row in routes.unbind()])
    with pytest.raises(ValueError, match="absolute input token"):
        engine.prepare_model_inputs(data)


def test_end_to_end_verl_to_fsdp_turbo_rollout_routing_replay_on_unmodified_hf_qwen3_moe():
    transformers = pytest.importorskip("transformers")
    rr = pytest.importorskip("fsdp_turbo.distributed.router_replay")

    torch.manual_seed(123)
    cfg = transformers.Qwen3MoeConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
    )
    model = transformers.Qwen3MoeForCausalLM(cfg)
    rr.router_replay_modules(
        model,
        rr.RouterReplayPlanConfig(
            mode="rollout_routing_replay",
            apply_modules=["model.layers.{*}.mlp.gate"],
            num_experts=4,
            validate_routes=True,
        ),
    )

    ids = [torch.randint(0, 32, (4,)), torch.randint(0, 32, (2,))]
    # Valid distinct routes on prefix tokens, all-zero unrecorded final tokens.
    r0 = torch.tensor([[[2, 3], [0, 3]], [[1, 2], [1, 3]], [[0, 2], [2, 3]], [[0, 0], [0, 0]]], dtype=torch.int16)
    r1 = torch.tensor([[[1, 3], [0, 2]], [[0, 0], [0, 0]]], dtype=torch.int16)
    data = TensorDict(
        {
            "input_ids": _nested(ids),
            "position_ids": _nested([torch.arange(4), torch.arange(2)]),
            "routed_experts": _nested([r0, r1]),
            "response_mask": _nested([torch.ones(2), torch.ones(1)]),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(data, use_remove_padding=True, enable_routing_replay=True, temperature=1.0)
    engine = object.__new__(FSDPTurboEngineWithLMHead)
    engine.pad_to_length = False
    engine.mode = "train"
    engine.use_ulysses_sp = False
    engine.ulysses_sequence_parallel_size = 1
    engine.engine_config = SimpleNamespace(router_replay={"mode": "R3"})

    model_inputs, _ = engine.prepare_model_inputs(data)
    out = model(**model_inputs, use_cache=False).logits
    out.sum().backward()
    assert model.model.layers[0].mlp.gate.weight.grad is not None
    assert model.model.layers[1].mlp.gate.weight.grad is not None


@pytest.mark.parametrize("router_replay_cfg", [{"mode": "R3"}, SimpleNamespace(mode="R3")])
def test_init_turbo_config_accepts_dict_and_dataclass_router_replay(monkeypatch, router_replay_cfg):
    pytest.importorskip("fsdp_turbo.fsdp_turbo_config")
    parallel_state_mod = pytest.importorskip("fsdp_turbo.distributed.parallel_state")
    device_mod = pytest.importorskip("fsdp_turbo.utils.device")

    monkeypatch.setattr(device_mod, "set_accelerator_compatible", lambda: None)
    monkeypatch.setattr(parallel_state_mod, "init_parallel_state", lambda _cfg: None)
    monkeypatch.setattr(
        parallel_state_mod,
        "get_parallel_state",
        lambda: SimpleNamespace(get_cp_group_size=lambda: 1),
    )

    engine = object.__new__(FSDPTurboEngineWithLMHead)
    engine.engine_config = SimpleNamespace(
        turbo_config={
            "distributed": {
                "router_replay_plan": {
                    "apply_modules": ["model.layers.{*}.mlp.gate"],
                    "num_experts": 4,
                }
            }
        },
        offload_policy=False,
        forward_only=False,
        router_replay=router_replay_cfg,
    )
    engine._init_turbo_config()
    assert engine.fsdp_turbo_config.distributed.router_replay_plan.mode == "rollout_routing_replay"
