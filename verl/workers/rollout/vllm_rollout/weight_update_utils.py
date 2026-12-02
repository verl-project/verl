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

from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

WeightUpdate = tuple[str, torch.Tensor]


def normalize_pixtral_weight_updates(
    model: torch.nn.Module, weights: list[WeightUpdate], *, quant_config: object | None = None
) -> list[WeightUpdate]:
    """Route HF training weights into vLLM's native Pixtral/Mistral loader.

    Pixtral's custom loader expects its native namespace and does not apply
    hf_to_vllm_mapper. Its projector norm and patch merger also live outside
    vision_language_adapter, unlike the HF model's multi_modal_projector.
    Only native static per-tensor FP8 needs the HF scale suffixes translated;
    block FP8 retains its weight_scale_inv parameter names.
    Other models keep their own loader/mapping behavior.
    """
    # CUDA-graph wrappers delegate loading but hide the underlying model type.
    if callable(unwrap := getattr(model, "unwrap", None)):
        model = unwrap()
    if type(model).__name__ != "PixtralForConditionalGeneration":
        return weights
    static_per_tensor_fp8 = (
        getattr(quant_config, "activation_scheme", None) == "static"
        and getattr(quant_config, "weight_block_size", None) is None
    )
    prefixes = (
        ("model.multi_modal_projector.patch_merger.", "patch_merger."),
        ("multi_modal_projector.patch_merger.", "patch_merger."),
        ("model.multi_modal_projector.norm.", "pre_mm_projector_norm."),
        ("multi_modal_projector.norm.", "pre_mm_projector_norm."),
        ("model.multi_modal_projector.", "vision_language_adapter."),
        ("multi_modal_projector.", "vision_language_adapter."),
        ("model.vision_tower.", "vision_encoder."),
        ("vision_tower.", "vision_encoder."),
        ("model.language_model.", "language_model.model."),
    )
    normalized = []
    for name, tensor in weights:
        for source, target in prefixes:
            if name.startswith(source):
                name = target + name.removeprefix(source)
                break
        if name.startswith("vision_language_adapter."):
            name = name.replace(".linear_1.", ".w_in.").replace(".linear_2.", ".w_out.")
        elif static_per_tensor_fp8 and name.startswith(("language_model.", "model.layers.")):
            if name.endswith(".weight_scale_inv"):
                name = name.removesuffix(".weight_scale_inv") + ".weight_scale"
            elif name.endswith(".activation_scale"):
                name = name.removesuffix(".activation_scale") + ".input_scale"
        normalized.append((name, tensor))
    return normalized


@contextmanager
def _stage_expert_layer(layer, metadata):
    """Expose checkpoint-shaped views of the live expert weights for vLLM's bucket loads.

    Keep the views installed through the final bucket so Ascend's post-processor
    receives the checkpoint layout it expects when it rebuilds the inference layout.
    """
    from vllm.model_executor.model_loader.reload.sanitize import restore_layer_refs

    live_weights = {}

    def restore():
        for name, live in live_weights.items():
            setattr(layer, name, live)

    process = layer.quant_method.process_weights_after_loading
    folded = False

    def process_and_fold(module):
        """Run Ascend's layout conversion, then return the result to the live parameters.

        The conversion can allocate new storage. Copy its output back when needed
        so captured inference graphs read the updated weights at their original addresses.
        """
        nonlocal folded
        process(module)
        if module is not layer:
            return
        for name, live in live_weights.items():
            processed = getattr(layer, name)
            if live.shape != processed.shape or live.dtype != processed.dtype:
                raise RuntimeError(f"{type(layer).__name__}.{name} changed layout during weight reload")
            if live.data_ptr() != processed.data_ptr():
                live.data.copy_(processed)
        restore()
        folded = True

    try:
        for name, layout in metadata.items():
            live = layer._parameters[name]
            data = live.detach()
            # Ascend transposes both expert projections even when their last two dimensions are equal.
            square_ascend_expert = (
                data.ndim == 3 and data.shape[1] == data.shape[2] and process.__module__.startswith("vllm_ascend.")
            )
            if data.shape == layout.shape and data.dtype == layout.dtype and not square_ascend_expert:
                continue
            if data.ndim != 3 or data.transpose(1, 2).shape != layout.shape or data.dtype != layout.dtype:
                raise RuntimeError(f"Unexpected Ascend expert layout for {type(layer).__name__}.{name}")
            staged = torch.nn.Parameter(data.transpose(1, 2), requires_grad=False)
            staged.__class__ = type(layout)
            staged.__dict__.update(layout.__dict__)
            restore_layer_refs(staged, layer)
            if hasattr(live, "weight_loader"):
                staged.weight_loader = live.weight_loader
            live_weights[name] = live
            setattr(layer, name, staged)

        if live_weights:
            # Fold each layer immediately so replacement tensors can be freed before
            # processing the next layer. Keep graph-captured parameters.
            with patch.object(layer.quant_method, "process_weights_after_loading", process_and_fold):
                yield
                if not folded:
                    raise RuntimeError(f"{type(layer).__name__} skipped expert post-processing during weight reload")
        else:
            yield
    finally:
        restore()


@contextmanager
def ascend_moe_reload(models: Iterable[torch.nn.Module]):
    """Stage transposed Ascend experts across bucket loads and one post-processing pass."""
    try:
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
        from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO
    except ImportError:
        # Older releases predate checkpoint-layout metadata and used the ordinary loader.
        yield
        return

    with ExitStack() as stack:
        seen = set()
        for model in models:
            for layer in model.modules():
                if layer in seen or not isinstance(getattr(layer, "quant_method", None), UnquantizedFusedMoEMethod):
                    continue
                seen.add(layer)
                info = LAYERWISE_INFO.get(layer)
                if info is None:
                    continue
                params, _ = info.restore_metadata
                # Only dense expert parameters with a recorded checkpoint layout need staging.
                layouts = {
                    name: params[name]
                    for name in ("w13_weight", "w2_weight")
                    if name in params and layer._parameters.get(name) is not None
                }
                if layouts:
                    stack.enter_context(_stage_expert_layer(layer, layouts))
        yield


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


def split_buffer_updates(
    model: torch.nn.Module, weights: list[WeightUpdate]
) -> tuple[list[WeightUpdate], list[WeightUpdate], dict[str, torch.Tensor]]:
    """Split incoming weight updates into parameter and buffer updates.

    Returns the parameter updates, the buffer updates, and the model's
    ``named_buffers`` map so callers can reuse it without re-iterating.
    """
    named_buffers = dict(model.named_buffers())
    param_updates, buffer_updates = [], []
    for name, tensor in weights:
        if name in named_buffers:
            buffer_updates.append((name, tensor))
        else:
            param_updates.append((name, tensor))
    return param_updates, buffer_updates, named_buffers


@torch.no_grad()
def apply_buffer_updates(
    model: torch.nn.Module,
    buffer_updates: list[WeightUpdate],
    named_buffers: dict[str, torch.Tensor] | None = None,
) -> int:
    """Copy updated buffer tensors into the target model in-place."""
    if not buffer_updates:
        return 0

    if named_buffers is None:
        named_buffers = dict(model.named_buffers())
    loaded = 0
    for name, tensor in buffer_updates:
        if name not in named_buffers:
            continue

        target = named_buffers[name]
        if target.shape != tensor.shape:
            raise ValueError(
                f"Buffer shape mismatch for {name}: expected {tuple(target.shape)}, got {tuple(tensor.shape)}"
            )

        source = tensor.to(device=target.device, dtype=target.dtype, non_blocking=False)
        target.copy_(source, non_blocking=False)
        loaded += 1

    return loaded
