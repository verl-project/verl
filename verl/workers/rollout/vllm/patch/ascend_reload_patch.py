# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Ascend compatibility for vLLM's native Direct and Layerwise weight reloads."""

from contextlib import ExitStack, contextmanager
from copy import copy

import torch


def _reloads_directly(model: torch.nn.Module) -> bool:
    """Whether ``model`` reloads directly (per-model on vLLM >= 0.35, global on 0.34)."""
    from vllm.model_executor.model_loader.reload import direct as reload_direct

    reloads_directly = getattr(reload_direct, "reloads_directly", None)
    if reloads_directly is not None:
        return reloads_directly(model)
    return reload_direct.direct_reload_enabled()


def _materialize_mxfp4(layer):
    """Restore checkpoint loaders after Direct has switched the model to loading mode."""
    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
    from vllm.model_executor.model_loader.reload.meta import materialize_meta_tensor
    from vllm.model_executor.model_loader.reload.sanitize import restore_layer_refs

    # NZ storage cannot be viewed as ND, and split experts lost their parameters.
    # Use the same checkpoint metadata that Layerwise captured at construction.
    info = get_layerwise_info(layer)
    with info.restore_device:
        for name in layer._mxfp4_original_shapes:
            param = restore_layer_refs(info.restore_metadata[0][name], layer)
            setattr(layer, name, materialize_meta_tensor(param))


@contextmanager
def _preserve_mxfp4_buffers(layer, direct):
    """Keep graph references when Ascend 0.34 repacks a W4A8 layer."""
    params, lists = {}, {}
    for name in layer._mxfp4_original_shapes:
        if hasattr(layer, name):
            param = getattr(layer, name)
            params[name] = (param, param.detach())
        else:
            lists[name + "_list"] = getattr(layer, name + "_list")

    method = layer.quant_method

    def repack(module):
        method.process_weights_after_loading(module)
        for name, original in lists.items():
            for dst, src in zip(original, getattr(module, name), strict=True):
                dst.copy_(src)
            setattr(module, name, original)
        for name, (param, data) in params.items():
            loaded = getattr(module, name)
            dst, src = data, loaded.detach()
            if name.endswith("weight"):
                # Ascend 950 only copies contiguous, non-view NZ tensors.
                dst = dst.transpose(-1, -2).detach()
                src = src.transpose(-1, -2).detach()
            if direct:
                dst.copy_(src)
                param.data = data
                setattr(module, name, param)
            elif name.endswith("weight"):
                # Layerwise does its own copy immediately after this callback.
                param.data, loaded.data = dst, src

    # Adapt only this layer for this update. Release each layer's staging
    # tensors as it is processed, without retaining a second packed model.
    layer.quant_method = copy(method)
    layer._mxfp4_transformed = False
    try:
        layer.quant_method.process_weights_after_loading = repack
        yield
    finally:
        layer.quant_method = method
        for name, (param, data) in params.items():
            param.data = data
            setattr(layer, name, param)


def _prepare_quantized_reload(models, patches):
    direct_mxfp4 = []
    for model, _ in models:
        direct = _reloads_directly(model)
        for layer in model.modules():
            # One norm bias in a ModelSlim description creates zero biases on
            # every Ascend RMSNorm. Dummy randomizes even the absent ones.
            if getattr(layer, "bias_loaded", None) is False and getattr(layer, "bias", None) is not None:
                from vllm_ascend.ops.layernorm import AscendRMSNorm

                if isinstance(layer, AscendRMSNorm):
                    with torch.no_grad():
                        layer.bias.zero_()

            # ModelSlim and compressed-tensors share Ascend's one-shot repacking guards.
            if getattr(layer, "_mxfp4_transformed", False):
                if hasattr(layer, "_mxfp4_original_shapes"):
                    patches.enter_context(_preserve_mxfp4_buffers(layer, direct))
                    if direct:
                        direct_mxfp4.append(layer)
                else:
                    layer._mxfp4_transformed = False
            if getattr(layer, "_mxfp8_transformed", False):
                # Direct needs the deleted expert parameters before start_reload.
                # Layerwise recreates them from its own metadata.
                if direct and hasattr(layer, "_mxfp8_moe_parameters") and not hasattr(layer, "w2_weight"):
                    layer.quant_method.quant_method.restore_weights_for_rl_loading(layer)
                else:
                    layer._mxfp8_transformed = False
    return direct_mxfp4


@contextmanager
def ascend_weight_reload(runner, models, reload_context):
    """Adapt Ascend quantization around the native vLLM reload lifecycle."""
    with ExitStack() as patches:
        direct_mxfp4 = _prepare_quantized_reload(models, patches) if runner.vllm_config.quant_config is not None else ()
        with reload_context as copy_views:
            for layer in direct_mxfp4:
                _materialize_mxfp4(layer)
            yield copy_views
