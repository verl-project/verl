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
from unittest.mock import Mock

import pytest

from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.transformer_impl import EngineEvalModeCtx, FSDPEngine


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("fsdp_size,mesh_size", [(-1, 16), (4, 4), (-1, 1), (1, 1)])
@pytest.mark.parametrize("failed", [False, True])
def test_eval_reshards_before_offload(monkeypatch, version, fsdp_size, mesh_size, failed):
    events = []
    reshard = Mock(side_effect=lambda *args: events.append("reshard"))
    engine = object.__new__(FSDPEngine)
    engine.engine_config = SimpleNamespace(fsdp_size=fsdp_size)
    engine.device_mesh = {"fsdp": SimpleNamespace(size=lambda: mesh_size)}
    engine.module = SimpleNamespace(eval=lambda: None, _handle=SimpleNamespace(reshard=reshard), reshard=reshard)
    engine.ulysses_parallel_group = None
    engine._is_offload_param = True
    engine._is_offload_optimizer = False
    engine.to = lambda device, **kwargs: events.append(device)
    monkeypatch.setattr(transformer_impl, "fsdp_version", lambda _: version)
    monkeypatch.setattr(transformer_impl, "get_ulysses_sequence_parallel_group", lambda: None)
    monkeypatch.setattr(transformer_impl, "set_ulysses_sequence_parallel_group", lambda _: None)

    def run_eval():
        with EngineEvalModeCtx(engine):
            events.clear()
            if failed:
                raise ValueError("eval failed")

    if failed:
        with pytest.raises(ValueError, match="eval failed"):
            run_eval()
    else:
        run_eval()

    assert events == (["reshard", "cpu"] if mesh_size > 1 else ["cpu"])
    assert engine.mode is None
    if mesh_size > 1:
        reshard.assert_called_once_with(*([True] if version == 1 else []))
    else:
        reshard.assert_not_called()
