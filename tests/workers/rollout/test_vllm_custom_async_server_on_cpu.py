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
"""``rollout.agent.custom_async_server`` selects a vLLMHttpServer subclass for vLLM replicas."""

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer, vLLMReplica  # noqa: E402


class CustomServer(vLLMHttpServer):
    pass


class NotAServer:
    pass


def _resolve(path, name):
    replica = SimpleNamespace(
        config=SimpleNamespace(agent=SimpleNamespace(custom_async_server=SimpleNamespace(path=path, name=name)))
    )
    return vLLMReplica._resolve_server_class(replica)


def test_default_server():
    assert _resolve(None, None) is vLLMHttpServer


def test_custom_subclass():
    assert _resolve(f"pkg://{__name__}", "CustomServer") is CustomServer


def test_custom_server_must_subclass_vllm_server():
    with pytest.raises(TypeError, match="vLLMHttpServer subclass"):
        _resolve(f"pkg://{__name__}", "NotAServer")


@pytest.mark.parametrize("path,name", [("pkg://somewhere", None), (None, "Server")])
def test_custom_server_needs_path_and_name(path, name):
    with pytest.raises(ValueError, match="both path and name"):
        _resolve(path, name)
