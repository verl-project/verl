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

pytest.importorskip("megatron.core")

from verl.workers.engine.megatron.utils import megatron_utils  # noqa: E402


@pytest.mark.parametrize("shared", [False, True])
def test_registers_aggregate_grad_sync_once_per_config(monkeypatch, shared):
    monkeypatch.setattr(megatron_utils, "_get_megatron_grad_finalizer", lambda _: None)
    configs = [SimpleNamespace(no_sync_func=None), SimpleNamespace(no_sync_func=None)]
    chunks = [Mock(spec=megatron_utils.DDP), Mock(spec=megatron_utils.DDP)]
    for index, chunk in enumerate(chunks):
        chunk.config = configs[0 if shared else index]
        chunk.ddp_config = SimpleNamespace(overlap_grad_reduce=True)
    optimizer = SimpleNamespace(config=SimpleNamespace(), scale_loss=Mock())
    megatron_utils.register_megatron_training_hooks(chunks, optimizer)
    for chunk in chunks:
        assert chunk.config.no_sync_func == [model.no_sync for model in chunks]
        assert chunk.config.grad_sync_func == [model.start_grad_sync for model in chunks]


def test_rejects_existing_custom_no_sync(monkeypatch):
    monkeypatch.setattr(megatron_utils, "_get_megatron_grad_finalizer", lambda _: None)
    chunk = Mock(spec=megatron_utils.DDP)
    chunk.config = SimpleNamespace(no_sync_func=Mock())
    chunk.ddp_config = SimpleNamespace(overlap_grad_reduce=True)
    with pytest.raises(AssertionError, match="custom no_sync_func"):
        megatron_utils.register_megatron_training_hooks(
            [chunk], SimpleNamespace(config=SimpleNamespace(), scale_loss=Mock())
        )
