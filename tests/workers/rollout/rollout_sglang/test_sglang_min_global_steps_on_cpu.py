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
"""GPU-free tests for SGLangHttpServer admission weight-version tracking (min_global_steps)."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("ray")


class _GenerateRequest:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _SimpleReq:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


@pytest.fixture
def sglang_server_module(monkeypatch):
    # Stub SGLang engine imports and load under an isolated module name so other tests
    # remain unaffected if real sglang is installed.
    module_symbols = {
        "sglang": {},
        "sglang.srt": {},
        "sglang.srt.entrypoints": {},
        "sglang.srt.entrypoints.engine": {},
        "sglang.srt.entrypoints.http_server": dict.fromkeys(
            ("Engine", "ServerArgs", "_GlobalState", "app", "set_global_state"), object()
        ),
        "sglang.srt.managers.io_struct": {
            "ContinueGenerationReqInput": _SimpleReq,
            "GenerateReqInput": _GenerateRequest,
            "PauseGenerationReqInput": _SimpleReq,
            "ProfileReq": _SimpleReq,
            "ReleaseMemoryOccupationReqInput": _SimpleReq,
            "ResumeMemoryOccupationReqInput": _SimpleReq,
        },
        "sglang.srt.managers.tokenizer_manager": {"ServerStatus": object()},
    }
    for name, symbols in module_symbols.items():
        module = ModuleType(name)
        module.__dict__.update(symbols)
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["sglang"].srt = sys.modules["sglang.srt"]
    sys.modules["sglang.srt"].entrypoints = sys.modules["sglang.srt.entrypoints"]
    sys.modules["sglang.srt.entrypoints"].engine = sys.modules["sglang.srt.entrypoints.engine"]

    source = Path(__file__).resolve().parents[4] / "verl/workers/rollout/sglang/async_sglang_server.py"
    spec = importlib.util.spec_from_file_location("_sglang_min_global_steps_server_for_test", source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.ray, "get_runtime_context", lambda: SimpleNamespace(get_actor_name=lambda: "test"))
    return module


def _make_server(server_module, *, mode: str = "reset", on_generate=None):
    requests = []
    pauses = []
    resumes = []

    async def pause_generation(req):
        pauses.append(req)

    async def continue_generation(req):
        resumes.append(req)

    def generate_request(request, _):
        requests.append(request)

        async def _stream():
            if on_generate is not None:
                await on_generate(request)
            yield {"output_ids": [5, 9], "meta_info": {"finish_reason": {"type": "stop"}}}

        return _stream()

    server = object.__new__(server_module.SGLangHttpServer)
    server.node_rank = 0
    server._disaggregation_role = "null"
    server._deterministic_sampling = False
    server._default_stop_token_ids = ()
    server._topk_budget_warnings = set()
    server._topk_coverage_warnings = set()
    server.config = server_module.RolloutConfig(
        name="sglang",
        max_model_len=64,
        prompt_length=32,
        response_length=16,
        external_kv_cache_invalidation=mode,
        prefix_cache_namespace="run",
    )
    server.model_config = SimpleNamespace(hf_config=SimpleNamespace(vocab_size=8), lora={})
    server.tokenizer_manager = SimpleNamespace(
        generate_request=generate_request,
        pause_generation=pause_generation,
        continue_generation=continue_generation,
    )
    server.global_steps = 7
    server._generation_allowed = asyncio.Event()
    server._generation_allowed.set()
    return server, requests, pauses, resumes


@pytest.mark.parametrize("mode", ["reset", "salt"])
def test_sglang_request_spanning_weight_update_reports_start_and_end_versions(sglang_server_module, mode):
    async def main():
        async def advance_weights(_request):
            await server.set_global_steps(8)

        server, requests, _, _ = _make_server(sglang_server_module, mode=mode, on_generate=advance_weights)

        output = await server.generate([1, 2, 3], {"max_tokens": 4}, "spans")

        assert output.token_ids == [5, 9]
        assert output.extra_fields["min_global_steps"] == 7
        assert output.extra_fields["global_steps"] == 8
        (request,) = requests
        if mode == "salt":
            assert request.cache_salt == "run:7"
        else:
            assert not hasattr(request, "cache_salt")

    asyncio.run(main())


@pytest.mark.parametrize("mode", ["reset", "salt"])
def test_sglang_request_parked_during_pause_waits_unconditionally_and_captures_new_version(sglang_server_module, mode):
    """Even in reset mode, a request arriving during a pause waits at _generation_allowed before snapshotting
    start_global_steps, so it does not capture the pre-sync weight version."""

    async def main():
        server, requests, pauses, resumes = _make_server(sglang_server_module, mode=mode)
        await server.abort_all_requests()
        assert len(pauses) == 1

        task = asyncio.create_task(server.generate([1, 2, 3], {"max_tokens": 4}, "parked"))
        await asyncio.sleep(0.05)
        assert not task.done()
        assert requests == []

        await server.set_global_steps(8)
        await server.resume_generation()
        assert len(resumes) == 1

        output = await asyncio.wait_for(task, timeout=5)
        assert output.extra_fields["min_global_steps"] == 8
        assert output.extra_fields["global_steps"] == 8
        (request,) = requests
        if mode == "salt":
            assert request.cache_salt == "run:8"
        else:
            assert not hasattr(request, "cache_salt")

    asyncio.run(main())


def test_sglang_request_admitted_before_first_weight_version_reports_end_version(sglang_server_module):
    """Admitted while global_steps is None and finished after the first set_global_steps: min_global_steps
    falls back to the end version rather than reporting None."""

    async def main():
        async def first_version_mid_request(_request):
            await server.set_global_steps(0)

        server, _, _, _ = _make_server(sglang_server_module, mode="reset", on_generate=first_version_mid_request)
        server.global_steps = None

        output = await server.generate([1, 2, 3], {"max_tokens": 4}, "early")

        assert output.extra_fields["min_global_steps"] == 0
        assert output.extra_fields["global_steps"] == 0

    asyncio.run(main())


def test_sglang_local_prefix_cache_salt_decoupled_from_external_invalidation(sglang_server_module):
    async def main():
        server, requests, _, _ = _make_server(sglang_server_module, mode="reset")
        server.config = sglang_server_module.RolloutConfig(
            name="sglang",
            max_model_len=64,
            prompt_length=32,
            response_length=16,
            external_kv_cache_invalidation="reset",
            prefix_cache_salt={"enable": True, "carried_max_age": 0},
            prefix_cache_namespace="run",
        )

        output = await server.generate([1, 2, 3], {"max_tokens": 4}, "local-salt")

        assert requests[0].cache_salt == "run:7"
        assert output.extra_fields["salt_global_steps"] == 7
        assert output.extra_fields["min_global_steps"] == 7

    asyncio.run(main())
