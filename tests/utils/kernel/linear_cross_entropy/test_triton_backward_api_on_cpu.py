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

import inspect

import pytest


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_backward_backends_accept_weight_gradient_selection(device_type):
    pytest.importorskip("triton")
    from verl.workers.kernel.linear_cross_entropy.triton import _get_backend_kernels

    backward = _get_backend_kernels(device_type).efficient_entropy_backward
    signature = inspect.signature(backward)
    # The shared autograd wrapper must be able to pass the new option to either
    # backend, while existing callers that request both gradients keep working.
    legacy_call = signature.bind(*([None] * 12))
    legacy_call.apply_defaults()
    assert legacy_call.arguments["compute_weight_grad"] is True
    frozen_call = signature.bind(*([None] * 12), compute_weight_grad=False)
    assert frozen_call.arguments["compute_weight_grad"] is False
    # Bias/softcap callers keep their positional arguments when the new option
    # is omitted or passed by keyword.
    bias = object()
    main_call = signature.bind(*([None] * 12), bias, 3.0, object(), True, compute_weight_grad=False)
    assert main_call.arguments["bias"] is bias
    assert main_call.arguments["softcap"] == 3.0
    assert main_call.arguments["compute_bias_grad"] is True
    assert main_call.arguments["compute_weight_grad"] is False
