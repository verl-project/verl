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
"""SGLang PD abort/resume must reach the decode servers, not only prefill.

AST extraction deliberately limits these to Python contract tests. Hardware,
worker initialization and engine integration require separate validation.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = "verl/workers/rollout/sglang/async_sglang_server.py"
PD = "verl/workers/rollout/sglang/sglang_pd_replica.py"


def _load_functions(path, names, owner=None, **namespace):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    body = tree.body if owner is None else next(n for n in tree.body if getattr(n, "name", None) == owner).body
    nodes = [n for n in body if getattr(n, "name", None) in names]
    assert len(nodes) == len(names)
    for node in nodes:
        node.decorator_list = []
    module = ast.Module(body=[*ast.parse("from __future__ import annotations").body, *nodes], type_ignores=[])
    scope = {"asyncio": asyncio, "logger": logging.getLogger(__name__), **namespace}
    exec(compile(ast.fix_missing_locations(module), str(ROOT / path), "exec"), scope)
    return types.SimpleNamespace(**{name: scope[name] for name in names})


def _remote(function):
    async def invoke(*args, **kwargs):
        return function(*args, **kwargs)

    return types.SimpleNamespace(remote=invoke)


def _server(name, events):
    return types.SimpleNamespace(
        abort_all_requests=_remote(lambda: events.append(("abort", name))),
        resume_generation=_remote(lambda: events.append(("resume", name))),
    )


def _base_lifecycle():
    return _load_functions(BASE, ["abort_all_requests", "resume_generation"], "SGLangReplica")


def _pd_lifecycle(base):
    try:
        return _load_functions(PD, ["abort_all_requests", "resume_generation"], "SGLangPDReplica", SGLangReplica=base)
    except AssertionError:
        # Without an override the PD replica inherits the prefill-only base methods.
        return base


def _replica(events):
    prefill = _server("prefill", events)
    decodes = [_server(f"decode-{index}", events) for index in range(2)]
    return types.SimpleNamespace(servers=[prefill, *decodes], _decode_servers=decodes)


def test_pd_abort_reaches_prefill_and_every_decode():
    methods = _pd_lifecycle(_base_lifecycle())
    events = []

    asyncio.run(methods.abort_all_requests(_replica(events)))

    assert set(events) == {("abort", "prefill"), ("abort", "decode-0"), ("abort", "decode-1")}


def test_pd_abort_with_reject_request_still_reaches_every_decode():
    methods = _pd_lifecycle(_base_lifecycle())
    events = []

    asyncio.run(methods.abort_all_requests(_replica(events), reject_request=True))

    assert set(events) == {("abort", "prefill"), ("abort", "decode-0"), ("abort", "decode-1")}


def test_pd_resume_reaches_prefill_and_every_decode():
    methods = _pd_lifecycle(_base_lifecycle())
    events = []

    asyncio.run(methods.resume_generation(_replica(events)))

    assert set(events) == {("resume", "prefill"), ("resume", "decode-0"), ("resume", "decode-1")}
