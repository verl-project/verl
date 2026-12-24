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

from contextlib import contextmanager
from inspect import signature

import torch


def _prepare_mxfp8_reload(model: torch.nn.Module) -> None:
    from vllm.model_executor.model_loader.reload.direct import direct_reload_enabled

    direct = direct_reload_enabled()
    for layer in model.modules():
        if not getattr(layer, "_mxfp8_transformed", False):
            continue
        # Ascend 0.34 splits EPLB weights into lists and removes the parameters.
        # Direct needs them back before start_reload. Layerwise recreates them.
        split_experts = hasattr(layer, "_mxfp8_moe_parameters") and not hasattr(layer, "w2_weight")
        if direct and split_experts:
            scheme = layer.quant_method.quant_method
            scheme.restore_weights_for_rl_loading(layer)
        else:
            layer._mxfp8_transformed = False


@contextmanager
def _quant_config_context(config):
    quant = getattr(config, "quant_config", None)
    if quant is None:
        yield None
        return

    from vllm.config import set_current_vllm_config

    with set_current_vllm_config(config):
        yield quant


def _initial_expert_map(eplb, model, ep_size: int):
    # Ascend's builder also takes the group size to distribute redundant experts.
    build_map = eplb.build_initial_global_physical_to_logical_map
    kwargs = {"ep_size": ep_size} if "ep_size" in signature(build_map).parameters else {}
    return build_map(model.num_routed_experts, model.num_redundant_experts, **kwargs)


def _restore_expert_placement(eplb, model_config) -> None:
    """Move freshly loaded checkpoint slots to the live EPLB routing order."""
    from vllm.config.utils import hash_config_cached
    from vllm.distributed import get_ep_group
    from vllm.distributed.eplb.rebalance_execute import rearrange_expert_weights_inplace

    state = eplb.model_states.get(hash_config_cached(model_config))
    if state is None:
        return
    model = state.model
    group = get_ep_group()
    slots = _initial_expert_map(eplb, model, group.world_size)
    current = state.physical_to_logical_map
    initial = current.new_tensor(slots).expand_as(current)
    if torch.equal(initial, current):
        return

    # HIXL reads the peer's live buffers without a matching send. Publish the
    # repacked weights on every rank before any rank can issue a remote read.
    if current.device.type == "npu":
        torch.accelerator.synchronize()
    group.barrier()
    # Synchronous transfers reuse the same staging buffer across layers.
    # The async worker binds its own stream again on the next rebalance.
    state.communicator.set_stream(None)
    rearrange_expert_weights_inplace(
        initial, current, model.expert_weights, state.expert_buffer, group.device_group, state.communicator
    )


@contextmanager
def _preserve_eplb_placement(eplb, models):
    # Static EPLB already loads checkpoint experts into their configured slots.
    if eplb is None or getattr(eplb, "static_mode", False):
        yield
        return

    eplb.drain_async()
    yield
    # Only a successful full reload leaves all checkpoint slots ready to move.
    for _, model_config in models:
        _restore_expert_placement(eplb, model_config)


@contextmanager
def ascend_weight_reload(runner, models):
    """Apply Ascend quantization and EPLB workarounds around vLLM reload."""
    eplb = getattr(runner, "eplb_state", None)
    with _quant_config_context(runner.vllm_config) as quant, _preserve_eplb_placement(eplb, models):
        if quant is not None and quant.get_name() == "compressed-tensors":
            for model, _ in models:
                _prepare_mxfp8_reload(model)
        yield
