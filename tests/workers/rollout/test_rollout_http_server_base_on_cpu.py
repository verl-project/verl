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
"""CPU unit tests for BaseRolloutHttpServer and vLLM/SGLang subclass contracts."""

import asyncio
import importlib
import inspect
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from verl.workers.rollout.replica import RolloutMode
from verl.workers.rollout.server import BaseRolloutHttpServer


class _DummyServer(BaseRolloutHttpServer):
    def __init__(self, node_rank: int = 0):
        super().__init__(node_rank=node_rank)
        self.dispatched: list[tuple[str, dict]] = []

    async def _dispatch_sharded_p2p(self, op: str, payload: dict):
        self.dispatched.append((op, payload))
        return [{"ok": op}]

    async def resume_weights(self):
        pass

    async def clear_kv_cache(self):
        pass

    async def release_kv_cache(self):
        pass

    async def resume_kv_cache(self):
        pass

    async def abort_all_requests(self, reject_request: bool = False):
        pass

    async def resume_generation(self):
        pass


class _DefaultDispatchServer(BaseRolloutHttpServer):
    async def resume_weights(self):
        pass

    async def clear_kv_cache(self):
        pass

    async def release_kv_cache(self):
        pass

    async def resume_kv_cache(self):
        pass

    async def abort_all_requests(self, reject_request: bool = False):
        pass

    async def resume_generation(self):
        pass


def test_base_class_is_abstract_and_pure_python():
    assert inspect.isabstract(BaseRolloutHttpServer)
    with pytest.raises(TypeError):
        BaseRolloutHttpServer()


def test_object_new_compatibility_and_global_steps():
    srv = object.__new__(_DummyServer)
    assert srv.node_rank == 0
    assert srv.global_steps is None

    asyncio.run(srv.set_global_steps(7))
    assert srv.global_steps == 7


def test_sharded_p2p_rpc_validation_and_dispatch():
    async def _run():
        srv = _DummyServer()
        assert await srv.sharded_p2p_rpc("prepare", {"k": 1}) == [{"ok": "prepare"}]
        assert srv.dispatched == [("prepare", {"k": 1})]

        non_head = _DummyServer(node_rank=1)
        assert await non_head.sharded_p2p_rpc("prepare", {}) == []
        assert non_head.dispatched == []

        with pytest.raises(ValueError, match="Unsupported sharded_p2p_rpc op"):
            await srv.sharded_p2p_rpc("bogus", {})

        default_srv = _DefaultDispatchServer()
        with pytest.raises(NotImplementedError):
            await default_srv.sharded_p2p_rpc("prepare", {})

    asyncio.run(_run())


def test_vllm_server_inherits_base_and_control_ops():
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer

    assert issubclass(vLLMHttpServer, BaseRolloutHttpServer)
    assert not inspect.isabstract(vLLMHttpServer)

    async def _run():
        srv = object.__new__(vLLMHttpServer)
        srv.node_rank = 0
        srv.config = SimpleNamespace(free_cache_engine=True, external_kv_cache_invalidation="reset")
        srv.engine = SimpleNamespace(
            wake_up=AsyncMock(),
            reset_prefix_cache=AsyncMock(return_value=False),
            release_kv_cache_memory=AsyncMock(),
        )
        srv.rollout_mode = RolloutMode.STANDALONE

        # release_kv_cache prefers release_kv_cache_memory when available
        await srv.release_kv_cache()
        srv.engine.release_kv_cache_memory.assert_awaited_once_with(reset_connector=True)

        # resume_weights calls wake_up(tags=["weights"])
        await srv.resume_weights()
        srv.engine.wake_up.assert_awaited_once_with(tags=["weights"])

        # _reset_prefix_cache fails loudly when engine returns False
        with pytest.raises(RuntimeError, match="returned False"):
            await srv._reset_prefix_cache()

    asyncio.run(_run())


def _import_sglang_http_server(monkeypatch):
    """Import SGLangHttpServer with real sglang if present, else minimal sglang stubs."""
    try:
        from verl.workers.rollout.sglang.async_sglang_server import SGLangHttpServer

        return SGLangHttpServer
    except ModuleNotFoundError as exc:
        if exc.name and not exc.name.startswith("sglang"):
            raise

    class _Req:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    stubs = {
        "sglang": ModuleType("sglang"),
        "sglang.srt": ModuleType("sglang.srt"),
        "sglang.srt.entrypoints": ModuleType("sglang.srt.entrypoints"),
        "sglang.srt.entrypoints.engine": ModuleType("sglang.srt.entrypoints.engine"),
        "sglang.srt.entrypoints.http_server": ModuleType("sglang.srt.entrypoints.http_server"),
        "sglang.srt.managers": ModuleType("sglang.srt.managers"),
        "sglang.srt.managers.io_struct": ModuleType("sglang.srt.managers.io_struct"),
        "sglang.srt.managers.tokenizer_manager": ModuleType("sglang.srt.managers.tokenizer_manager"),
    }
    for name, mod in stubs.items():
        if name.count(".") < 3:
            mod.__path__ = []
    stubs["sglang.srt.entrypoints.engine"]._set_envs_and_config = lambda *a, **kw: None
    stubs["sglang.srt.entrypoints.engine"]._launch_subprocesses = lambda *a, **kw: (None, None)
    http_mod = stubs["sglang.srt.entrypoints.http_server"]
    http_mod.Engine = _Req
    http_mod.ServerArgs = _Req
    http_mod._GlobalState = _Req
    http_mod.app = SimpleNamespace(state=SimpleNamespace())
    http_mod.set_global_state = lambda *a, **kw: None
    io_mod = stubs["sglang.srt.managers.io_struct"]
    for cls_name in (
        "ContinueGenerationReqInput",
        "GenerateReqInput",
        "PauseGenerationReqInput",
        "ProfileReq",
        "ReleaseMemoryOccupationReqInput",
        "ResumeMemoryOccupationReqInput",
    ):
        setattr(io_mod, cls_name, _Req)
    stubs["sglang.srt.managers.tokenizer_manager"].ServerStatus = SimpleNamespace(Up="Up")

    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "verl.workers.rollout.sglang.async_sglang_server", raising=False)
    mod = importlib.import_module("verl.workers.rollout.sglang.async_sglang_server")
    return mod.SGLangHttpServer


def test_sglang_server_inherits_base_and_enforces_tags_and_gate(monkeypatch):
    SGLangHttpServer = _import_sglang_http_server(monkeypatch)

    assert issubclass(SGLangHttpServer, BaseRolloutHttpServer)
    assert not inspect.isabstract(SGLangHttpServer)

    async def _run():
        srv = object.__new__(SGLangHttpServer)
        srv.node_rank = 0
        srv.rollout_mode = RolloutMode.STANDALONE
        srv.config = SimpleNamespace(free_cache_engine=True)
        srv.model_config = SimpleNamespace(lora_rank=0, lora={})
        srv._generation_allowed = asyncio.Event()
        srv._generation_allowed.set()
        srv._rejecting = False
        srv._offloaded_tags = None
        srv.tokenizer_manager = SimpleNamespace(
            release_memory_occupation=AsyncMock(),
            resume_memory_occupation=AsyncMock(),
            flush_cache=AsyncMock(return_value=SimpleNamespace(success=True)),
            pause_generation=AsyncMock(),
            continue_generation=AsyncMock(),
        )

        # Standalone resume_weights is a safe no-op (avoids SGLang KeyError('weights'))
        await srv.resume_weights()
        srv.tokenizer_manager.resume_memory_occupation.assert_not_awaited()

        # Releasing kv_cache then calling resume_weights only resumes offloaded tags (none)
        await srv.release_kv_cache()
        assert srv._offloaded_tags == {"kv_cache"}
        await srv.resume_weights()
        srv.tokenizer_manager.resume_memory_occupation.assert_not_awaited()

        # Resuming kv_cache calls resume_memory_occupation(["kv_cache"]) and clears tracking
        await srv.resume_kv_cache()
        srv.tokenizer_manager.resume_memory_occupation.assert_awaited_once()
        assert srv._offloaded_tags == set()

        # Colocate sleep/resume_weights/resume_kv_cache transitions cleanly without double-resuming
        srv.rollout_mode = RolloutMode.HYBRID
        await srv.sleep()
        assert srv._offloaded_tags == {"kv_cache", "weights"}
        await srv.resume_weights()
        assert srv._offloaded_tags == {"kv_cache"}
        await srv.resume_weights()  # second call must not re-call SGLang on already-resident weights
        assert srv.tokenizer_manager.resume_memory_occupation.await_count == 2
        await srv.resume_kv_cache()
        assert srv._offloaded_tags == set()

        # flush_cache failure raises RuntimeError
        srv.tokenizer_manager.flush_cache = AsyncMock(return_value=SimpleNamespace(success=False))
        with pytest.raises(RuntimeError, match="flush_cache"):
            await srv.clear_kv_cache()

        # abort_all_requests(reject_request=True) rejects new arrivals immediately (and before PD decode fan-out)
        await srv.abort_all_requests(reject_request=True)
        out = await srv._park_until_admitted("req-reject")
        assert out is not None and out.stop_reason == "aborted"

        decode_peer = SimpleNamespace(generate=SimpleNamespace(remote=AsyncMock()))
        srv._disaggregation_role = "prefill"
        srv._pd_decode_peers = [decode_peer]
        pd_out = await srv.generate([1, 2], {}, "req-pd-reject")
        assert pd_out.stop_reason == "aborted"
        decode_peer.generate.remote.assert_not_called()
        srv._disaggregation_role = "null"
        srv._pd_decode_peers = []

        # abort_all_requests(reject_request=False) parks until resume_generation()
        await srv.abort_all_requests(reject_request=False)
        parked = asyncio.create_task(srv._park_until_admitted("req-parked"))
        await asyncio.sleep(0)
        assert not parked.done()
        await srv.resume_generation()
        assert await parked is None

    asyncio.run(_run())


def _import_vllm_http_server(monkeypatch):
    """Import vLLMHttpServer with real vllm if present, else minimal vllm stubs."""
    try:
        from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer

        return vLLMHttpServer
    except ModuleNotFoundError as exc:
        if exc.name and not exc.name.startswith("vllm"):
            raise

    stub_names = (
        "vllm",
        "vllm.engine",
        "vllm.engine.arg_utils",
        "vllm.entrypoints",
        "vllm.entrypoints.cli",
        "vllm.entrypoints.cli.serve",
        "vllm.entrypoints.openai",
        "vllm.entrypoints.openai.api_server",
        "vllm.entrypoints.openai.parser",
        "vllm.entrypoints.openai.parser.harmony_utils",
        "vllm.inputs",
        "vllm.lora",
        "vllm.lora.lora_model",
        "vllm.lora.request",
        "vllm.lora.utils",
        "vllm.lora.worker_manager",
        "vllm.outputs",
        "vllm.sampling_params",
        "vllm.usage",
        "vllm.usage.usage_lib",
        "vllm.utils",
        "vllm.utils.argparse_utils",
        "vllm.v1",
        "vllm.v1.engine",
        "vllm.v1.engine.async_llm",
        "vllm.v1.engine.exceptions",
        "vllm.v1.metrics",
        "vllm.v1.metrics.loggers",
    )
    stubs: dict[str, ModuleType] = {}
    for name in stub_names:
        mod = ModuleType(name)
        mod.__path__ = []
        stubs[name] = mod

    class _EngineDeadError(Exception):
        pass

    import msgspec

    class _LoRARequest(msgspec.Struct):
        pass

    stubs["vllm"].SamplingParams = object
    stubs["vllm.engine.arg_utils"].AsyncEngineArgs = object
    stubs["vllm.entrypoints.cli.serve"].run_headless = lambda *a, **kw: None
    stubs["vllm.entrypoints.openai.api_server"].build_app = lambda *a, **kw: None
    stubs["vllm.entrypoints.openai.api_server"].init_app_state = lambda *a, **kw: None
    stubs["vllm.entrypoints.openai.parser.harmony_utils"].get_encoding = lambda *a, **kw: None
    stubs["vllm.inputs"].TokensPrompt = object
    stubs["vllm.lora.lora_model"].LoRAModel = object
    stubs["vllm.lora.request"].LoRARequest = _LoRARequest
    stubs["vllm.lora.utils"].get_adapter_absolute_path = lambda p: p
    stubs["vllm.lora.worker_manager"].LRUCacheWorkerLoRAManager = object
    stubs["vllm.outputs"].STREAM_FINISHED = object()
    stubs["vllm.outputs"].RequestOutput = object
    stubs["vllm.sampling_params"].RequestOutputKind = SimpleNamespace(FINAL_ONLY="FINAL_ONLY")
    stubs["vllm.usage.usage_lib"].UsageContext = SimpleNamespace(OPENAI_API_SERVER="OPENAI_API_SERVER")
    stubs["vllm.utils.argparse_utils"].FlexibleArgumentParser = object
    stubs["vllm.v1.engine.async_llm"].AsyncLLM = object
    stubs["vllm.v1.engine.exceptions"].EngineDeadError = _EngineDeadError
    stubs["vllm.v1.metrics.loggers"].PrometheusStatLogger = object

    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "verl.workers.rollout.vllm.vllm_async_server", raising=False)
    mod = importlib.import_module("verl.workers.rollout.vllm.vllm_async_server")
    return mod.vLLMHttpServer


def test_vllm_server_reject_request_wakes_parked_requests(monkeypatch):
    vLLMHttpServer = _import_vllm_http_server(monkeypatch)

    async def _run():
        srv = object.__new__(vLLMHttpServer)
        srv.node_rank = 0
        srv.global_steps = 7
        srv.config = SimpleNamespace(external_kv_cache_invalidation="reset")
        srv._submission_paused = False
        srv._admitting = 0
        srv._resume_event = asyncio.Event()
        srv._resume_event.set()
        srv._rejecting = False
        srv.engine = SimpleNamespace(
            output_processor=SimpleNamespace(request_states={}, parent_requests={}),
            pause_generation=AsyncMock(),
            resume_generation=AsyncMock(),
        )

        # Plain pause parks concurrent submissions.
        await srv.abort_all_requests(reject_request=False)
        parked_1 = asyncio.create_task(srv._park_until_admitted("req-1"))
        parked_2 = asyncio.create_task(srv._park_until_admitted("req-2"))
        await asyncio.sleep(0.05)
        assert not parked_1.done() and not parked_2.done()

        # Upgrading to reject_request=True must wake and fail over already-parked requests.
        await srv.abort_all_requests(reject_request=True)
        out_1, out_2 = await asyncio.wait_for(asyncio.gather(parked_1, parked_2), timeout=2)
        for out in (out_1, out_2):
            assert out is not None and out.stop_reason == "aborted"
            assert out.token_ids == []
            assert out.extra_fields["global_steps"] == 7
        assert srv._admitting == 0
        assert srv._submission_paused is True

        # Following plain pause parks new arrivals until resume_generation() opens the gate.
        await srv.abort_all_requests(reject_request=False)
        parked_3 = asyncio.create_task(srv._park_until_admitted("req-3"))
        await asyncio.sleep(0.05)
        assert not parked_3.done()
        await srv.resume_generation()
        assert await asyncio.wait_for(parked_3, timeout=2) is None
        assert srv._admitting == 1

    asyncio.run(_run())
