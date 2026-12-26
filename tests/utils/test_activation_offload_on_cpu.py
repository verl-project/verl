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

import pytest
import torch

from verl.workers.engine.fsdp.utils.activation_offload import (
    ActivationHandler,
    CpuOffloadHookWithOffloadHandler,
    OffloadHandler,
)


class _RecordingOffloadHandler(OffloadHandler):
    def __init__(self):
        self.pushed = 0

    def tensor_push(self, tensor: torch.Tensor, **kwargs):
        self.pushed += 1
        return tensor

    def tensor_pop(self, tensor_tag, **kwargs):
        return tensor_tag


class _NoOpFilter:
    def update_model_parameters(self, module):
        pass


class _FailingModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.should_fail = False

    def forward(self, x):
        y = self.linear(x)
        if self.should_fail:
            raise RuntimeError("injected forward failure")
        return y


def test_activation_handler_restores_saved_tensors_hooks_on_forward_exception():
    offload_handler = _RecordingOffloadHandler()
    offload_ctx = CpuOffloadHookWithOffloadHandler(offload_handler=offload_handler)
    handler = ActivationHandler(
        offload_ctx=offload_ctx,
        sync_func=lambda t: t,
        tensor_filter=_NoOpFilter(),
        enable_ckpt=False,
    )

    module = _FailingModule()
    module.train()
    handler.wrap_module_forward_method(module)

    # Normal forward enters and exits the offload hook cleanly.
    x = torch.randn(2, 4, requires_grad=True)
    out = module(x)
    assert out.shape == (2, 4)
    assert offload_ctx.inside_context is False

    # Forward raising an exception must still exit the offload context and restore default hooks.
    module.should_fail = True
    try:
        with pytest.raises(RuntimeError, match="injected forward failure"):
            module(x)

        assert offload_ctx.inside_context is False

        pushed_before_unrelated = offload_handler.pushed
        unrelated = torch.randn(2, 4, requires_grad=True)
        _ = unrelated * unrelated
        assert offload_handler.pushed == pushed_before_unrelated
    finally:
        if offload_ctx.inside_context:
            offload_ctx.__exit__(None, None, None)
