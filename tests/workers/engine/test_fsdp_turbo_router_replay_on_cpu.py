# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
            "rl_accelerate": {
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
    assert engine.fsdp_turbo_config.rl_accelerate.router_replay_plan.mode == "rollout_routing_replay"


def test_prepare_model_inputs_uses_ulysses_parallel_group_rank_when_present(monkeypatch):
    """Pure verl Ulysses SP must slice routes with ulysses_parallel_group rank, not _parallel_state.get_cp_rank()."""
    from verl.workers.engine.fsdp import transformer_impl

    data, engine, route_rows = _batch_and_engine()
    expected_all = torch.cat(route_rows, dim=0).to(torch.int32)
    engine.use_ulysses_sp = True
    engine.ulysses_sequence_parallel_size = 2
    fake_group = object()
    engine.ulysses_parallel_group = fake_group
    # Simulate pure verl Ulysses SP where FSDPTurbo's own CP size is 1 (get_cp_rank() == 0),
    # while verl's Ulysses SP group reports rank 1.
    engine._parallel_state = SimpleNamespace(get_cp_rank=lambda: 0)
    monkeypatch.setattr(
        torch.distributed,
        "get_rank",
        lambda group=None: 1 if group is fake_group else 0,
    )
    monkeypatch.setattr(
        transformer_impl.FSDPEngineWithLMHead,
        "prepare_model_inputs",
        lambda self, mb: ({"input_ids": torch.zeros((1, 6), dtype=torch.long)}, {"pad_size": 2}),
    )

    inputs, _ = engine.prepare_model_inputs(data)
    expected_padded = torch.cat((expected_all, torch.full((2, 3, 2), -1, dtype=torch.int32)), dim=0)
    torch.testing.assert_close(inputs["routed_experts"][0], expected_padded[6:])


def test_prepare_model_inputs_rejects_cp_non_divisible_and_non_nested_mismatch(monkeypatch):
    from verl.workers.engine.fsdp import transformer_impl

    data, engine, _ = _batch_and_engine()
    # Non-divisible by cp_size=3 (total length 10 + pad_size 0 = 10).
    engine.use_ulysses_sp = True
    engine.ulysses_sequence_parallel_size = 3
    engine.ulysses_parallel_group = None
    engine._parallel_state = SimpleNamespace(get_cp_rank=lambda: 0)
    monkeypatch.setattr(
        transformer_impl.FSDPEngineWithLMHead,
        "prepare_model_inputs",
        lambda self, mb: ({"input_ids": torch.zeros((1, 4), dtype=torch.long)}, {"pad_size": 0}),
    )
    with pytest.raises(ValueError, match="not divisible by CP/SP size"):
        engine.prepare_model_inputs(data)

    # Non-nested routes with mismatched token count vs packed input_ids.
    data2, engine2, _ = _batch_and_engine()
    data2["routed_experts"] = torch.zeros((3, 3, 3, 2), dtype=torch.int16)  # 9 tokens != 10 packed tokens
    monkeypatch.setattr(
        transformer_impl.FSDPEngineWithLMHead,
        "prepare_model_inputs",
        lambda self, mb: ({"input_ids": torch.zeros((1, 10), dtype=torch.long)}, {"pad_size": 0}),
    )
    with pytest.raises(ValueError, match="does not match packed input_ids length"):
        engine2.prepare_model_inputs(data2)


def test_init_turbo_config_rejects_unsupported_mode_and_handles_forward_only_and_mismatch(monkeypatch):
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

    def _make_engine(router_replay, turbo_mode="disabled", forward_only=False):
        engine = object.__new__(FSDPTurboEngineWithLMHead)
        engine.engine_config = SimpleNamespace(
            turbo_config={
                "rl_accelerate": {
                    "router_replay_plan": {
                        "mode": turbo_mode,
                        "apply_modules": ["model.layers.{*}.mlp.gate"],
                        "num_experts": 4,
                    }
                }
            },
            offload_policy=False,
            forward_only=forward_only,
            router_replay=router_replay,
        )
        return engine

    # Unsupported verl mode (R2) fails fast with a clear fsdp_turbo error.
    with pytest.raises(ValueError, match="only supports 'disabled' or 'R3'"):
        _make_engine({"mode": "R2"})._init_turbo_config()

    # Ref worker (forward_only=True) inheriting enabled turbo_config disables router_replay_plan cleanly.
    ref_engine = _make_engine(router_replay=None, turbo_mode="rollout_routing_replay", forward_only=True)
    ref_engine._init_turbo_config()
    assert ref_engine.fsdp_turbo_config.rl_accelerate.router_replay_plan.mode == "disabled"

    # Actor worker with enabled turbo_config but disabled verl router_replay fails fast.
    actor_engine = _make_engine(router_replay={"mode": None}, turbo_mode="rollout_routing_replay", forward_only=False)
    with pytest.raises(ValueError, match="router_replay.mode is 'disabled'"):
        actor_engine._init_turbo_config()


def test_to_cpu_and_optimizer_step_call_turbo_on_step_end(monkeypatch):
    clip_grads_mod = pytest.importorskip("fsdp_turbo.training.clip_grads")
    from verl.workers.engine.fsdp import transformer_impl

    calls = []
    engine = object.__new__(FSDPTurboEngineWithLMHead)
    engine._turbo = SimpleNamespace(on_step_end=lambda: calls.append("on_step_end"))
    monkeypatch.setattr(
        transformer_impl.FSDPEngineWithLMHead, "to", lambda self, **kw: calls.append(("to", kw["device"]))
    )

    engine.to("cuda")
    assert calls == [("to", "cuda")]
    engine.to("cpu")
    assert calls == [("to", "cuda"), "on_step_end", ("to", "cpu")]

    # optimizer_step must also trigger _turbo.on_step_end() on both normal and non-finite grad paths.
    param = torch.nn.Parameter(torch.zeros(1))
    engine.module = SimpleNamespace(parameters=lambda: iter([param]))
    engine.optimizer_config = SimpleNamespace(clip_grad=1.0)
    engine.optimizer = SimpleNamespace(
        step=lambda: calls.append("opt_step"),
        zero_grad=lambda: calls.append("opt_zero"),
    )
    engine.scaler = None
    monkeypatch.setattr(clip_grads_mod, "clip_grad_norm", lambda model, max_norm: 0.5)
    calls.clear()
    assert engine.optimizer_step() == pytest.approx(0.5)
    assert calls == ["opt_step", "on_step_end"]


def test_replay_disabled_tolerates_legacy_fsdp_turbo_without_rl_accelerate_or_on_step_end(monkeypatch):
    """Older FSDPTurbo revisions lacking rl_accelerate / on_step_end must still work when R3 is disabled."""
    fsdp_turbo_cfg_mod = pytest.importorskip("fsdp_turbo.fsdp_turbo_config")
    parallel_state_mod = pytest.importorskip("fsdp_turbo.distributed.parallel_state")
    device_mod = pytest.importorskip("fsdp_turbo.utils.device")
    clip_grads_mod = pytest.importorskip("fsdp_turbo.training.clip_grads")
    from verl.workers.engine.fsdp import transformer_impl

    legacy_cfg = SimpleNamespace(distributed=SimpleNamespace(fsdp_plan=SimpleNamespace(cpu_offload=False)))
    monkeypatch.setattr(device_mod, "set_accelerator_compatible", lambda: None)
    monkeypatch.setattr(fsdp_turbo_cfg_mod, "_dict_to_dataclass", lambda cls, data: legacy_cfg)
    monkeypatch.setattr(parallel_state_mod, "init_parallel_state", lambda cfg: None)
    monkeypatch.setattr(
        parallel_state_mod,
        "get_parallel_state",
        lambda: SimpleNamespace(get_cp_group_size=lambda: 1),
    )

    engine = object.__new__(FSDPTurboEngineWithLMHead)
    engine.engine_config = SimpleNamespace(
        turbo_config={},
        offload_policy=False,
        forward_only=False,
        router_replay={"mode": "disabled"},
    )
    engine._init_turbo_config()

    # Enabling R3 against an older FSDPTurbo without rl_accelerate.router_replay_plan fails clearly.
    engine_r3 = object.__new__(FSDPTurboEngineWithLMHead)
    engine_r3.engine_config = SimpleNamespace(
        turbo_config={},
        offload_policy=False,
        forward_only=False,
        router_replay={"mode": "R3"},
    )
    with pytest.raises(RuntimeError, match="rl_accelerate.router_replay_plan"):
        engine_r3._init_turbo_config()

    # optimizer_step and to("cpu") also skip cleanly when _turbo has no on_step_end().
    calls = []
    engine._turbo = SimpleNamespace()
    monkeypatch.setattr(
        transformer_impl.FSDPEngineWithLMHead, "to", lambda self, **kw: calls.append(("to", kw["device"]))
    )
    engine.to("cpu")
    assert calls == [("to", "cpu")]

    param = torch.nn.Parameter(torch.zeros(1))
    engine.module = SimpleNamespace(parameters=lambda: iter([param]))
    engine.optimizer_config = SimpleNamespace(clip_grad=1.0)
    engine.optimizer = SimpleNamespace(step=lambda: calls.append("opt_step"), zero_grad=lambda: None)
    engine.scaler = None
    monkeypatch.setattr(clip_grads_mod, "clip_grad_norm", lambda model, max_norm: 0.25)
    assert engine.optimizer_step() == pytest.approx(0.25)
    assert calls == [("to", "cpu"), "opt_step"]
