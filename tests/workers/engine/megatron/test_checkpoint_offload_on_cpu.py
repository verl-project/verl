# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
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
import torch

from verl.utils import megatron_utils
from verl.workers.engine.megatron import transformer_impl


@pytest.mark.parametrize(
    ("is_offload_param", "origin_module_device"),
    [(True, "cuda"), (False, "cpu"), (False, "cuda")],
)
def test_save_checkpoint_gradient_loading(monkeypatch, is_offload_param, origin_module_device):
    engine = object.__new__(transformer_impl.MegatronEngine)
    engine.module = [object()]
    engine._is_offload_param = is_offload_param
    engine.checkpoint_mananager = Mock()
    load_model = Mock()
    offload_model = Mock()
    monkeypatch.setattr(transformer_impl, "get_megatron_module_device", Mock(return_value=origin_module_device))
    monkeypatch.setattr(transformer_impl, "load_megatron_model_to_gpu", load_model)
    monkeypatch.setattr(transformer_impl, "offload_megatron_model_to_cpu", offload_model)
    monkeypatch.setattr(torch.distributed, "barrier", Mock())

    engine.save_checkpoint(local_path="checkpoint", global_step=42)

    engine.checkpoint_mananager.save_checkpoint.assert_called_once_with(
        local_path="checkpoint", hdfs_path=None, global_step=42, max_ckpt_to_keep=None
    )
    if is_offload_param:
        load_model.assert_called_once_with(engine.module, load_grad=False)
    elif origin_module_device == "cpu":
        load_model.assert_called_once_with(engine.module, load_grad=True)
    else:
        load_model.assert_not_called()
    if is_offload_param:
        offload_model.assert_called_once_with(engine.module)
    else:
        offload_model.assert_not_called()


def test_load_megatron_model_without_gradients_restores_parameter_storage(monkeypatch):
    cpu_data = torch.tensor([1.0, -2.0, 3.0], dtype=torch.bfloat16)
    param_data = torch.empty_like(cpu_data)
    grad_data = torch.empty_like(cpu_data, dtype=torch.float32)
    param_data.cpu_data = cpu_data
    buffer = SimpleNamespace(
        param_data=param_data,
        param_data_size=param_data.numel(),
        grad_data=grad_data,
        grad_data_size=grad_data.numel(),
    )
    param_data.untyped_storage().resize_(0)
    grad_data.untyped_storage().resize_(0)
    model = SimpleNamespace(buffers=[buffer], expert_parallel_buffers=[], module=torch.nn.Module())
    monkeypatch.setattr(megatron_utils, "DDP", SimpleNamespace)
    monkeypatch.setattr(megatron_utils, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(megatron_utils, "get_torch_device", lambda: SimpleNamespace(empty_cache=Mock()))

    megatron_utils.load_megatron_model_to_gpu([model], load_grad=False)

    assert grad_data.untyped_storage().nbytes() == 0
    assert param_data.untyped_storage().nbytes() == cpu_data.untyped_storage().nbytes()
    torch.testing.assert_close(param_data, cpu_data)
