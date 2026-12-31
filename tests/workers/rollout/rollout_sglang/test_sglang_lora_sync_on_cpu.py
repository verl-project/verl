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

"""CPU contract tests for SGLang ServerAdapter LoRA weight synchronization."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]


@dataclass
class _FakeLoadLoRAReq:
    lora_name: str
    config_dict: dict
    serialized_named_tensors: list


async def _ensure_async_iterator(iterable):
    if hasattr(iterable, "__aiter__"):
        async for item in iterable:
            yield item
    else:
        for item in iterable:
            yield item


def _load_sglang_rollout(monkeypatch):
    """Load ``sglang_rollout.py`` with optional runtime deps isolated via stubs.

    All temporary ``sys.modules`` entries are restored via ``monkeypatch`` so no
    stubs leak into other tests in the same pytest process.
    """
    events: list[str] = []

    class _FakeSerializer:
        @staticmethod
        def serialize(obj):
            events.append("serialize")
            return ("serialized", dict(obj))

    class _FakeTorchDevice:
        @staticmethod
        def synchronize():
            events.append("synchronize")

    class _FakeBaseRollout:
        def __init__(self, config, model_config, device_mesh):
            self.config = config
            self.model_config = model_config
            self.device_mesh = device_mesh

    def _normalize_peft_config(peft_config: dict) -> dict:
        out = dict(peft_config)
        tm = out["target_modules"]
        out["target_modules"] = tm if isinstance(tm, str) else list(tm)
        return out

    stubs: dict[str, dict[str, object]] = {
        "ray": {},
        "sglang": {},
        "sglang.srt": {},
        "sglang.srt.utils": {"MultiprocessingSerializer": _FakeSerializer},
        "sglang.srt.weight_sync": {},
        "sglang.srt.weight_sync.utils": {
            "_preprocess_tensor_for_update_weights": lambda t: t.contiguous(),
            "update_weights": AsyncMock(),
        },
        "sglang.srt.managers": {},
        "sglang.srt.managers.io_struct": {"LoadLoRAAdapterFromTensorsReqInput": _FakeLoadLoRAReq},
        "verl": {},
        "verl.utils": {},
        "verl.utils.distributed": {},
        "verl.utils.distributed.device": {
            "get_device_id": lambda: "cpu",
            "get_torch_device": lambda: _FakeTorchDevice,
        },
        "verl.utils.distributed.net_utils": {"is_valid_ipv6_address": lambda host: ":" in host},
        "verl.utils.misc": {},
        "verl.utils.misc.py_functional": {"ensure_async_iterator": _ensure_async_iterator},
        "verl.workers": {},
        "verl.workers.config": {"HFModelConfig": object, "RolloutConfig": object},
        "verl.workers.rollout": {},
        "verl.workers.rollout.base": {"BaseRollout": _FakeBaseRollout},
        "verl.workers.rollout.sglang": {},
        "verl.workers.rollout.sglang.http_server_engine": {"AsyncHttpServerAdapter": object},
        "verl.workers.rollout.sglang.patch": {},
        "verl.workers.rollout.sglang.patch.quant_refit_patch": {"LOADER_FQN": "fake.loader"},
        "verl.workers.rollout.sglang.utils": {},
        "verl.workers.rollout.sglang.utils.quant_utils": {
            "resolve_sglang_quantization_config": lambda cfg, mc: None,
            "uses_sglang_refit_loader": lambda qcfg: False,
        },
        "verl.workers.rollout.sglang.utils.sglang_utils": {
            "DEEPSEEK_V4_FUSION_GROUPS": (),
            "SGLANG_LORA_NAME": "verl_actor_lora_name",
            "get_named_tensor_buckets": AsyncMock(),
            "lora_base_kept_on_sleep": lambda mc: True,
            "normalize_peft_config_for_sglang": _normalize_peft_config,
        },
    }
    for name, attrs in stubs.items():
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    source = _REPO_ROOT / "verl/workers/rollout/sglang/sglang_rollout.py"
    spec = importlib.util.spec_from_file_location("_test_sglang_rollout_lora_sync", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module, events


class _FakeTPMesh:
    def __init__(self, local_rank: int, tp_size: int):
        self._local_rank = local_rank
        self.mesh = torch.arange(tp_size)

    def get_local_rank(self) -> int:
        return self._local_rank


def _make_adapter(
    module,
    *,
    infer_tp_local_rank: int = 0,
    infer_tp_size: int = 2,
    engine=None,
    pd_role: str | None = None,
    pd_tp_local_rank: int | None = None,
    pd_tp_size: int | None = None,
):
    adapter = object.__new__(module.ServerAdapter)
    adapter.config = SimpleNamespace(free_cache_engine=True)
    adapter.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen2"), lora={"rank": 8})
    adapter.device_mesh = {"infer_tp": _FakeTPMesh(infer_tp_local_rank, infer_tp_size)}
    adapter._engine = engine
    adapter._pd_role = pd_role
    adapter._pd_server_index = 0 if pd_role is not None else None
    adapter._pd_tp_local_rank = pd_tp_local_rank
    adapter._pd_tp_size = pd_tp_size
    adapter._has_server = True
    adapter.server_actor = SimpleNamespace(set_global_steps=SimpleNamespace(remote=AsyncMock()))
    adapter._init_server_adapter = AsyncMock()
    return adapter


def _fake_engine(existing_lora: bool = False):
    data = [{"id": "verl_actor_lora_name"}] if existing_lora else []
    return SimpleNamespace(
        available_models=AsyncMock(return_value={"data": data}),
        unload_lora_adapter=AsyncMock(),
        load_lora_adapter_from_tensor=AsyncMock(),
        flush_cache=AsyncMock(),
    )


def _peft_config():
    return {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"]}


def test_lora_update_weights_drains_generator_on_non_leader_ranks(monkeypatch):
    """Non-leader TP ranks must still exhaust the LoRA weights generator to avoid collective deadlocks."""
    module, _ = _load_sglang_rollout(monkeypatch)
    adapter = _make_adapter(module, infer_tp_local_rank=1, infer_tp_size=2, engine=None)

    yielded: list[str] = []

    def collective_weights():
        for name in ("layer0.lora_A.weight", "layer0.lora_B.weight"):
            yielded.append(name)
            yield name, torch.ones(2, 2)

    asyncio.run(
        adapter.update_weights(
            collective_weights(),
            global_steps=3,
            peft_config=_peft_config(),
            base_sync_done=True,
        )
    )

    assert yielded == ["layer0.lora_A.weight", "layer0.lora_B.weight"]


def test_lora_update_weights_drains_async_generator_on_all_ranks(monkeypatch):
    """Async weight generators must be consumed cleanly on both leader and non-leader ranks."""
    module, _ = _load_sglang_rollout(monkeypatch)
    engine = _fake_engine(existing_lora=True)
    leader = _make_adapter(module, infer_tp_local_rank=0, infer_tp_size=2, engine=engine)
    follower = _make_adapter(module, infer_tp_local_rank=1, infer_tp_size=2, engine=None)

    seen_leader: list[str] = []
    seen_follower: list[str] = []

    async def async_weights(log: list[str]):
        for name in ("layer0.lora_A.weight", "layer0.lora_B.weight"):
            log.append(name)
            yield name, torch.zeros(2, 2)

    asyncio.run(
        leader.update_weights(
            async_weights(seen_leader),
            global_steps=5,
            peft_config=_peft_config(),
            base_sync_done=True,
        )
    )
    asyncio.run(
        follower.update_weights(
            async_weights(seen_follower),
            global_steps=5,
            peft_config=_peft_config(),
            base_sync_done=True,
        )
    )

    assert seen_leader == ["layer0.lora_A.weight", "layer0.lora_B.weight"]
    assert seen_follower == ["layer0.lora_A.weight", "layer0.lora_B.weight"]
    engine.unload_lora_adapter.assert_awaited_once_with("verl_actor_lora_name")
    engine.load_lora_adapter_from_tensor.assert_awaited_once()
    req = engine.load_lora_adapter_from_tensor.await_args.args[0]
    assert len(req.serialized_named_tensors) == 2


def test_lora_update_weights_drains_before_leader_http_error(monkeypatch):
    """Draining weights before HTTP RPCs prevents non-leader hangs if the leader's HTTP call fails."""
    module, _ = _load_sglang_rollout(monkeypatch)
    engine = _fake_engine()
    engine.available_models = AsyncMock(side_effect=RuntimeError("http timeout"))
    leader = _make_adapter(module, infer_tp_local_rank=0, infer_tp_size=2, engine=engine)

    drained = False

    def weights():
        nonlocal drained
        yield "layer0.lora_A.weight", torch.ones(2, 2)
        drained = True

    with pytest.raises(RuntimeError, match="http timeout"):
        asyncio.run(
            leader.update_weights(
                weights(),
                global_steps=1,
                peft_config=_peft_config(),
                base_sync_done=True,
            )
        )

    assert drained is True


def test_wrap_lora_params_synchronizes_device_before_ipc_serialization(monkeypatch):
    """Device synchronization must run before serializing CUDA IPC handles."""
    module, events = _load_sglang_rollout(monkeypatch)
    adapter = _make_adapter(module, infer_tp_local_rank=0, infer_tp_size=2, engine=_fake_engine())

    _, serialized = adapter.wrap_lora_params(
        _peft_config(),
        [("layer0.lora_A.weight", torch.randn(4, 2)), ("layer0.lora_B.weight", torch.randn(2, 4))],
    )

    assert len(serialized) == 2
    assert events == ["synchronize", "serialize", "serialize"]


def test_pd_disaggregation_uses_pd_leader_and_role_tp_size_for_lora_sync(monkeypatch):
    """Asymmetric PD disaggregation must dispatch LoRA only on PD role leaders with role TP size."""
    module, _ = _load_sglang_rollout(monkeypatch)

    # Example: prefill_tp=2, decode_tp=3, decode_replicas=2.
    # Decode replica 0 rank 2 (rollout_rank=4): infer_tp local rank is 0, but NOT a PD leader (_engine is None).
    non_leader_decode = _make_adapter(
        module,
        infer_tp_local_rank=0,
        infer_tp_size=2,
        engine=None,
        pd_role="decode",
        pd_tp_local_rank=2,
        pd_tp_size=3,
    )
    non_leader_drained: list[str] = []

    def gen(log: list[str]):
        log.append("layer0.lora_A.weight")
        yield "layer0.lora_A.weight", torch.ones(2, 2)

    asyncio.run(
        non_leader_decode.update_weights(
            gen(non_leader_drained),
            global_steps=7,
            peft_config=_peft_config(),
            base_sync_done=True,
        )
    )
    assert non_leader_drained == ["layer0.lora_A.weight"]

    # Decode replica 1 rank 0 (rollout_rank=5): infer_tp local rank is 1, IS a PD leader with decode_tp=3.
    decode_engine = _fake_engine(existing_lora=False)
    leader_decode = _make_adapter(
        module,
        infer_tp_local_rank=1,
        infer_tp_size=2,
        engine=decode_engine,
        pd_role="decode",
        pd_tp_local_rank=0,
        pd_tp_size=3,
    )
    leader_drained: list[str] = []

    asyncio.run(
        leader_decode.update_weights(
            gen(leader_drained),
            global_steps=7,
            peft_config=_peft_config(),
            base_sync_done=True,
        )
    )
    assert leader_drained == ["layer0.lora_A.weight"]
    decode_engine.load_lora_adapter_from_tensor.assert_awaited_once()
    req = decode_engine.load_lora_adapter_from_tensor.await_args.args[0]
    assert len(req.serialized_named_tensors) == 3
    decode_engine.flush_cache.assert_awaited_once()


def test_server_adapter_init_records_role_tp_size_for_pd(monkeypatch):
    """ServerAdapter.__init__ records each PD rank's server TP size for prefill and decode roles."""
    module, _ = _load_sglang_rollout(monkeypatch)
    disagg = SimpleNamespace(
        enabled=True,
        prefill_replicas=1,
        decode_replicas=2,
        decode_tensor_model_parallel_size=3,
    )
    config = SimpleNamespace(
        tensor_model_parallel_size=2,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        disaggregation=disagg,
    )
    model_config = SimpleNamespace(lora_rank=8, lora={})
    monkeypatch.setenv("RAY_LOCAL_WORLD_SIZE", "8")

    for rank, expected_role, expected_local, expected_tp in [
        (0, "prefill", 0, 2),
        (1, "prefill", 1, 2),
        (2, "decode", 0, 3),
        (4, "decode", 2, 3),
        (5, "decode", 0, 3),
    ]:
        monkeypatch.setenv("RANK", str(rank))
        adapter = module.ServerAdapter(config=config, model_config=model_config, device_mesh=None)
        assert adapter._pd_role == expected_role
        assert adapter._pd_tp_local_rank == expected_local
        assert adapter._server_tp_size() == expected_tp
        assert adapter._is_server_tp_leader() is (expected_local == 0)
