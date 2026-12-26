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
