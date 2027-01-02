# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import importlib.util
import os

from .base import BaseEngine, EngineRegistry

# Backend engine modules are loaded lazily via `EngineRegistry`. On Ascend NPU
# environments where MindSpeed is installed, run its runtime/Megatron adaptor early
# (and initialize `veomni.utils.device` beforehand so `transfer_to_npu` does not
# cause VeOmni to misdetect NPU as GPU).
#
# Preserve `ASCEND_CUSTOM_OPP_PATH` across the MindSpeed/Megatron import: Megatron
# transitively imports `modelopt -> vllm -> vllm_ascend`, whose `bootstrap_custom_op_env()`
# prepends vLLM-Ascend's inference custom OPP (`_cann_ops_custom/vendors/custom_transformer`)
# ahead of CANN 9.3.0 built-in operators, causing ABI mismatches / segfaults in CANN
# training operators such as `aclnnInplacePartialRotaryMul`.
if importlib.util.find_spec("mindspeed") is not None:
    if importlib.util.find_spec("veomni") is not None:
        try:
            import veomni.utils.device  # noqa: F401
        except Exception:
            pass
    _saved_custom_opp_path = os.environ.get("ASCEND_CUSTOM_OPP_PATH")
    try:
        import mindspeed.megatron_adaptor  # noqa: F401
    except ImportError:
        pass
    finally:
        if _saved_custom_opp_path is None:
            os.environ.pop("ASCEND_CUSTOM_OPP_PATH", None)
        else:
            os.environ["ASCEND_CUSTOM_OPP_PATH"] = _saved_custom_opp_path

    # megatron_adaptor wraps torch.Tensor.view with ensure_contiguous_wrapper, which
    # calls tensor.contiguous() on non-contiguous tensors even for same-width dtype views
    # (e.g. vLLM-Ascend's cache.view(torch.float8_e4m3fn) on a 4+ GiB non-contiguous KV
    # cache slice in write_attention_cache), allocating a huge temporary copy AND breaking
    # in-place writes. Preserve zero-copy semantics for same-element-size dtype views.
    try:
        from functools import wraps

        import torch

        _wrapped_view = torch.Tensor.view
        _orig_view = getattr(_wrapped_view, "_verl_orig_view", None)
        if _orig_view is None:
            _orig_view = _wrapped_view
            while hasattr(_orig_view, "__wrapped__"):
                _orig_view = _orig_view.__wrapped__
        if _orig_view is not _wrapped_view and not getattr(_wrapped_view, "_verl_dtype_view_fixed", False):

            @wraps(_orig_view)
            def _verl_fixed_tensor_view(tensor, *args, **kwargs):
                if type(tensor) is not torch.Tensor:
                    return _orig_view(tensor, *args, **kwargs)
                if not kwargs and len(args) == 1 and isinstance(args[0], torch.dtype):
                    if args[0].itemsize == tensor.element_size():
                        return _orig_view(tensor, args[0])
                return _wrapped_view(tensor, *args, **kwargs)

            _verl_fixed_tensor_view._verl_dtype_view_fixed = True
            _verl_fixed_tensor_view._verl_orig_view = _orig_view
            torch.Tensor.view = _verl_fixed_tensor_view
    except Exception:
        pass

__all__ = [
    "BaseEngine",
    "EngineRegistry",
]
