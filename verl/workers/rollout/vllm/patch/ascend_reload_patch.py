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
from inspect import signature

import torch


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
    """Keep graph and EPLB references when Ascend 0.34 repacks a W4A8 layer."""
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
        for param, data in params.values():
            param.data = data


def _prepare_quantized_reload(models, patches):
    from vllm.model_executor.model_loader.reload.direct import direct_reload_enabled

    direct = direct_reload_enabled()
    direct_mxfp4 = []
    for model, _ in models:
        for layer in model.modules():
            # One norm bias in a ModelSlim description creates zero biases on
            # every Ascend RMSNorm. Dummy randomizes even the absent ones.
            if getattr(layer, "bias_loaded", None) is False and getattr(layer, "bias", None) is not None:
                from vllm_ascend.ops.layernorm import AscendRMSNorm

                if isinstance(layer, AscendRMSNorm):
                    layer.bias.zero_()

            # ModelSlim and compressed-tensors share Ascend's one-shot repacking guards.
            if getattr(layer, "_mxfp4_transformed", False):
                patches.enter_context(_preserve_mxfp4_buffers(layer, direct))
                if direct:
                    direct_mxfp4.append(layer)
            if getattr(layer, "_mxfp8_transformed", False):
                # Direct needs the deleted expert parameters before start_reload.
                # Layerwise recreates them from its own metadata.
                if direct and hasattr(layer, "_mxfp8_moe_parameters") and not hasattr(layer, "w2_weight"):
                    layer.quant_method.quant_method.restore_weights_for_rl_loading(layer)
                else:
                    layer._mxfp8_transformed = False
    return direct_mxfp4


def _initial_expert_map(eplb, model, ep_size: int):
    # Ascend's builder also takes the group size to distribute redundant experts.
    build_map = eplb.build_initial_global_physical_to_logical_map
    kwargs = {"ep_size": ep_size} if "ep_size" in signature(build_map).parameters else {}
    return build_map(model.num_routed_experts, model.num_redundant_experts, **kwargs)


def _expert_moves(eplb, models, ep_size: int):
    """Find checkpoint slots that differ from the live EPLB routing order."""
    from vllm.config.utils import hash_config_cached

    for _, model_config in models:
        state = eplb.model_states.get(hash_config_cached(model_config))
        if state is None:
            continue
        current = state.physical_to_logical_map
        slots = _initial_expert_map(eplb, state.model, ep_size)
        # Elastic EP reserves extra columns. Only live slots participate in rearrangement.
        active = ep_size * state.model.num_local_physical_experts
        if len(slots) != active or current.size(1) < active:
            raise ValueError(f"Expected {active} expert slots, got {len(slots)} checkpoint and {current.size(1)} live")
        if current.size(1) > active:
            if not torch.all(current[:, active:] == -1):
                raise ValueError("Unexpected active experts beyond the current EP group")
            current = current[:, :active]
        initial = current.new_tensor(slots).expand_as(current)
        if not torch.equal(initial, current):
            yield state, initial, current


@contextmanager
def _check_ep_success(group):
    """Keep the original local error and prevent peers from reporting a partial update as successful."""
    success = torch.zeros((), device="cpu", dtype=torch.int32)
    try:
        yield
        success.fill_(1)
    finally:
        torch.distributed.all_reduce(success, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    if not success.item():
        raise RuntimeError("An EP peer failed weight reload. Restart the rollout workers before retrying.")


@contextmanager
def _preserve_eplb_placement(eplb, models, reload_context):
    # Static EPLB already loads checkpoint experts into their configured slots.
    if eplb is None or getattr(eplb, "static_mode", False):
        with reload_context as copy_views:
            yield copy_views
        return

    from vllm.distributed import get_ep_group
    from vllm.distributed.eplb.rebalance_execute import rearrange_expert_weights_inplace

    group = get_ep_group()
    with ExitStack() as loading:
        # Decide before any IPC handshake can release a sender into a trainer collective.
        with _check_ep_success(group):
            eplb.drain_async()
            copy_views = loading.enter_context(reload_context)
        with _check_ep_success(group):
            # Finish native loading inside the second vote, including on local failure.
            with loading.pop_all():
                yield copy_views
            moves = list(_expert_moves(eplb, models, group.world_size))
            # HIXL reads peers' buffers directly. Finish repacking before advertising readiness.
            if moves:
                torch.accelerator.synchronize()

    for state, initial, current in moves:
        with _check_ep_success(group):
            # The async worker binds its own stream again on the next rebalance.
            state.communicator.set_stream(None)
            rearrange_expert_weights_inplace(
                initial,
                current,
                state.model.expert_weights,
                state.expert_buffer,
                group.device_group,
                state.communicator,
            )
            torch.accelerator.synchronize()


@contextmanager
def _prepare_ascend_reload(runner, models, reload_context):
    if error := getattr(runner, "_verl_reload_error", None):
        raise RuntimeError(error)
    with ExitStack() as patches:
        direct_mxfp4 = _prepare_quantized_reload(models, patches) if runner.vllm_config.quant_config is not None else ()
        with reload_context as copy_views:
            for layer in direct_mxfp4:
                _materialize_mxfp4(layer)
            yield copy_views


@contextmanager
def ascend_weight_reload(runner, models, reload_context):
    """Apply Ascend quantization and EPLB workarounds around vLLM reload."""
    eplb = getattr(runner, "eplb_state", None)
    prepared = _prepare_ascend_reload(runner, models, reload_context)
    try:
        with _preserve_eplb_placement(eplb, models, prepared) as copy_views:
            yield copy_views
    except BaseException:
        # vLLM has no abort API to undo a partially started or finished reload.
        runner._verl_reload_error = "Previous weight reload failed. Restart the rollout workers before retrying."
        raise
