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
"""Shared vLLM weight-reload workarounds."""

from contextlib import ExitStack, contextmanager
from functools import wraps
from inspect import signature
from itertools import chain

import torch
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

WeightUpdate = tuple[str, torch.Tensor]


def tied_embedding_aliases(model: torch.nn.Module) -> set[str]:
    """Names of tied word-embedding parameters vLLM skips when loading.

    Mirrors vLLM's own alias detection (``_get_tied_embedding_params``): only
    ``VocabParallelEmbedding`` parameters count, and the first qualname reached
    by traversal is the canonical one every alias defers to.
    """
    canonical: dict[int, str] = {}
    aliases: set[str] = set()
    for prefix, submodule in model.named_modules(remove_duplicate=False):
        if not isinstance(submodule, VocabParallelEmbedding):
            continue
        for name, param in submodule.named_parameters(remove_duplicate=False):
            qualname = f"{prefix}.{name}" if prefix else name
            if canonical.setdefault(id(param), qualname) != qualname:
                aliases.add(qualname)
    return aliases


def drop_tied_alias_updates(model: torch.nn.Module, weights: list[WeightUpdate]) -> list[WeightUpdate]:
    """Drop tied-embedding aliases (e.g. ``lm_head.weight``) from ``weights``.

    ``state_dict()`` on the trainer side lists every qualname of a tied
    parameter, so a refit bucket can carry ``lm_head.weight`` without the
    ``model.embed_tokens.weight`` it aliases. vLLM skips the alias and then
    rejects the bucket because the canonical name never loaded in it. The alias
    is the same storage, so dropping it loses nothing.

    ``aliases`` holds vLLM qualnames, while ``weights`` arrives in checkpoint
    naming, so names go through the model's ``hf_to_vllm_mapper`` first — the
    same order ``AutoWeightsLoader.load_weights`` uses. Without it a wrapped
    model never matches: Qwen3.5-VL sends ``lm_head.weight`` for what vLLM calls
    ``language_model.lm_head.weight``.
    """
    aliases = tied_embedding_aliases(model)
    if not aliases:
        return weights

    mapper = getattr(model, "hf_to_vllm_mapper", None)

    def is_alias(name: str) -> bool:
        if mapper is not None:
            # An empty result means the mapper drops the weight outright; leave
            # that to vLLM rather than treating it as an alias.
            mapped = mapper.apply_list([name])
            name = mapped[0] if mapped else name
        return name in aliases

    return [(name, tensor) for name, tensor in weights if not is_alias(name)]


def _initial_expert_map(eplb, model, ep_size: int):
    # Ascend's builder also takes the group size to distribute redundant experts.
    build_map = eplb.build_initial_global_physical_to_logical_map
    kwargs = {"ep_size": ep_size} if "ep_size" in signature(build_map).parameters else {}
    return build_map(model.num_routed_experts, model.num_redundant_experts, **kwargs)


def _placement_loader(loader, destinations, use_global_sf):
    """Route a named expert to every local replica before Layerwise buffers the call."""
    params = signature(loader)

    @wraps(loader)
    def load(*args, **kwargs):
        call = params.bind(*args, **kwargs)
        source = call.arguments.get("expert_id")
        # Fused shared experts and global activation scales keep their original IDs.
        if (
            source is None
            or source >= len(destinations)
            or (use_global_sf and "input_scale" in call.arguments.get("weight_name", ""))
        ):
            return loader(*args, **kwargs)
        loaded = False
        for slot in destinations[source]:
            call.arguments["expert_id"] = slot
            loaded = loader(*call.args, **call.kwargs) or loaded
        return loaded if call.arguments.get("return_success") else None

    return load


def _expert_destinations(state, initial, ep_size):
    """Map each checkpoint slot to this rank's live slots, once per MoE layer."""
    model = state.model
    active = ep_size * model.num_local_physical_experts
    # Ascend interleaves redundant slots. Only the first checkpoint entry
    # for each logical expert should fan out, even when it is non-local.
    sources = {}
    for slot, expert in enumerate(initial):
        sources.setdefault(expert, slot)
    if len(initial) != active or set(sources) != set(range(model.num_routed_experts)):
        raise ValueError("Invalid initial EPLB expert placement")

    for moe, row in zip(model.moe_layers, state.physical_to_logical_map.tolist(), strict=True):
        # Elastic EP may reserve trailing slots for future ranks.
        live = row[:active]
        if len(live) != active or any(x != -1 for x in row[active:]) or set(live) != sources.keys():
            raise ValueError("Invalid live EPLB expert placement")
        layer = getattr(moe, "routed_experts", moe)
        if hasattr(layer, "_eplb_slots") or (live == initial and not model.num_redundant_experts):
            continue

        # Read the rank map once instead of synchronizing the device for every slot.
        local = layer.expert_map_manager.expert_map
        local = local.tolist() if local is not None else None
        destinations = [[] for _ in initial]
        for slot, expert in enumerate(live):
            if local is None or local[slot] >= 0:
                destinations[sources[expert]].append(slot)
        yield layer, destinations


def _patch_expert_loaders(eplb, models, ep_size, patches):
    """Backport vLLM #71474 for 0.34's per-expert checkpoint mappings."""
    from vllm.config.utils import hash_config_cached

    for _, config in models:
        state = eplb.model_states.get(hash_config_cached(config))
        if state is None:
            continue
        initial = _initial_expert_map(eplb, state.model, ep_size)
        for layer, destinations in _expert_destinations(state, initial, ep_size):
            method = getattr(layer.quant_method, "requantization_source", None) or layer.quant_method
            use_global_sf = getattr(method, "use_global_sf", False)
            for param in chain(layer.parameters(recurse=False), layer.buffers(recurse=False)):
                loader = getattr(param, "weight_loader", None)
                if loader is not None and "expert_id" in signature(loader).parameters:
                    patches.callback(setattr, param, "weight_loader", loader)
                    param.weight_loader = _placement_loader(loader, destinations, use_global_sf)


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
def guarded_weight_reload(runner, models, reload_context):
    """Keep dynamic EPLB placement stable across native Direct and Layerwise reloads."""
    if error := getattr(runner, "_verl_reload_error", None):
        raise RuntimeError(error)
    eplb = getattr(runner, "eplb_state", None)
    try:
        # Static EPLB already loads checkpoint experts into their configured slots.
        if eplb is None or getattr(eplb, "static_mode", False):
            with reload_context as copy_views:
                yield copy_views
            return

        from vllm.distributed import get_ep_group

        group = get_ep_group()
        with ExitStack() as loading:
            # Install on the actual loading tensors after start_reload, before the first bucket.
            with _check_ep_success(group):
                eplb.drain_async()
                copy_views = loading.enter_context(reload_context)
                _patch_expert_loaders(eplb, models, group.world_size, loading)
            # Restore the loaders before finish_reload and include it in the success vote.
            with _check_ep_success(group), loading.pop_all():
                yield copy_views
    except BaseException:
        # vLLM has no abort API to undo a partially started or finished reload.
        runner._verl_reload_error = "Previous weight reload failed. Restart the rollout workers before retrying."
        raise
