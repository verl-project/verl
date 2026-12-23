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


def _expert_moves(eplb, models, ep_size: int):
    """Find checkpoint slots that differ from the live EPLB routing order."""
    from vllm.config.utils import hash_config_cached

    for _, model_config in models:
        state = eplb.model_states.get(hash_config_cached(model_config))
        if state is None:
            continue
        current = state.physical_to_logical_map
        slots = _initial_expert_map(eplb, state.model, ep_size)
        initial = current.new_tensor(slots).expand_as(current)
        if not torch.equal(initial, current):
            yield state, initial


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

    for state, initial in moves:
        with _check_ep_success(group):
            # The async worker binds its own stream again on the next rebalance.
            state.communicator.set_stream(None)
            rearrange_expert_weights_inplace(
                initial,
                state.physical_to_logical_map,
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
    with _quant_config_context(runner.vllm_config) as quant:
        if quant is not None and quant.get_name() == "compressed-tensors":
            for model, _ in models:
                _prepare_mxfp8_reload(model)
        with reload_context as copy_views:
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
