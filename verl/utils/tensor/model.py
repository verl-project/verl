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
"""
Utilities to create common models from huggingface
"""

import copy
import json
import logging
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Optional

import huggingface_hub
import numpy as np
import torch
from safetensors import safe_open
from tensordict.tensorclass import NonTensorData
from torch import nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    GenerationConfig,
    PreTrainedModel,
)
from transformers.modeling_outputs import CausalLMOutputWithPast

from verl.utils.misc.import_utils import is_trl_available

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

_VARLEN_MULTI_MODAL_KEYS = {"input_features", "feature_attention_mask", "mm_token_type_ids"}


class LambdaLayer(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


def squeeze(x):
    return torch.squeeze(x, dim=-1)


def update_model_config(module_config, override_config_kwargs):
    """Update the module config with the override_config_kwargs.

    Args:
        module_config: The module config from Huggingface Transformers (or a nested dict).
        override_config_kwargs: The kwargs to override the module config.
    """
    for key, val in override_config_kwargs.items():
        if isinstance(module_config, dict):
            if isinstance(val, dict) and isinstance(module_config.get(key), dict):
                update_model_config(module_config[key], val)
            else:
                module_config[key] = copy.deepcopy(val) if isinstance(val, dict) else val
        elif isinstance(val, dict):
            current = getattr(module_config, key, None)
            if current is None:
                setattr(module_config, key, copy.deepcopy(val))
            else:
                update_model_config(current, val)
        else:
            setattr(module_config, key, val)


def get_huggingface_actor_config(model_name: str, override_config_kwargs=None, trust_remote_code=False) -> dict:
    if override_config_kwargs is None:
        override_config_kwargs = {}
    assert isinstance(override_config_kwargs, dict), (
        f"override_config_kwargs must be a dict, got {type(override_config_kwargs)}"
    )
    try:
        module_config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    except ValueError as error:
        lookup_error = error.__cause__ or error.__context__
        if not isinstance(lookup_error, KeyError) or lookup_error.args != ("deepseek_v41",):
            raise
        from veomni.models.auto import build_config

        module_config = build_config(model_name, trust_remote_code=trust_remote_code)
    update_model_config(module_config, override_config_kwargs)

    return module_config


def get_generation_config(
    model: str,
    trust_remote_code: bool = False,
) -> Optional[GenerationConfig]:
    try:
        return GenerationConfig.from_pretrained(model)
    except OSError:  # Not found
        try:
            config = get_huggingface_actor_config(
                model,
                trust_remote_code=trust_remote_code,
            )
            return GenerationConfig.from_model_config(config)
        except OSError:  # Not found
            return None


def create_huggingface_actor(model_name: str, override_config_kwargs=None, automodel_kwargs=None) -> nn.Module:
    """

    Args:
        model_name:
        override_config_kwargs:

    Returns:

    """
    if override_config_kwargs is None:
        override_config_kwargs = {}
    if automodel_kwargs is None:
        automodel_kwargs = {}
    assert isinstance(override_config_kwargs, dict), (
        f"override_config_kwargs must be a dict, got {type(override_config_kwargs)}"
    )
    module_config = get_huggingface_actor_config(
        model_name, override_config_kwargs, trust_remote_code=automodel_kwargs.get("trust_remote_code", False)
    )
    module: nn.Module = AutoModelForCausalLM.from_config(module_config, **automodel_kwargs)
    return module


def create_huggingface_critic(model_name: str, override_config_kwargs=None, automodel_kwargs=None) -> nn.Module:
    """

    Args:
        model_name:
        override_config_kwargs:

    Returns:

    """
    critic_module: nn.Module = create_huggingface_actor(
        model_name, override_config_kwargs=override_config_kwargs, automodel_kwargs=automodel_kwargs
    )
    if automodel_kwargs is None:
        automodel_kwargs = {}
    torch_dtype = automodel_kwargs.get("torch_dtype", torch.float32)
    critic_module.lm_head = nn.Sequential(
        nn.Linear(critic_module.config.hidden_size, 1, dtype=torch_dtype), LambdaLayer(fn=squeeze)
    )
    return critic_module


def get_model_size(model: nn.Module, scale="auto"):
    n_params = sum(p.numel() for p in model.parameters())

    if scale == "auto":
        if n_params > 1e9:
            scale = "B"
        elif n_params > 1e6:
            scale = "M"
        elif n_params > 1e3:
            scale = "K"
        else:
            scale = ""

    if scale == "B":
        n_params = n_params / 1e9
    elif scale == "M":
        n_params = n_params / 1e6
    elif scale == "K":
        n_params = n_params / 1e3
    elif scale == "":
        pass
    else:
        raise NotImplementedError(f"Unknown scale {scale}")

    return n_params, scale


def print_model_size(model: nn.Module, name: str = None):
    n_params, scale = get_model_size(model, scale="auto")
    if name is None:
        name = model.__class__.__name__
    print(f"{name} contains {n_params:.2f}{scale} parameters")


def create_random_mask(
    input_ids: torch.Tensor,
    max_ratio_of_valid_token: float,
    max_ratio_of_left_padding: float,
    min_ratio_of_valid_token: float = 0,
):
    """Create a random mask given input_ids. Support left padding and right padding.
    Process:
    - Sample valid token length
    - Sample left_padding length
    - Generate padding

    Args:
        input_ids:
            shape (batch_size, seq_len)

    Returns:

    """
    assert max_ratio_of_valid_token > 0 and max_ratio_of_valid_token <= 1.0
    assert max_ratio_of_left_padding >= 0 and max_ratio_of_left_padding < 1.0
    assert min_ratio_of_valid_token <= max_ratio_of_valid_token

    batch_size, sequence_length = input_ids.shape
    max_num_valid_tokens = int(sequence_length * max_ratio_of_valid_token)
    min_num_valid_tokens = max(1, int(sequence_length * min_ratio_of_valid_token))
    max_left_padding = int(sequence_length * max_ratio_of_left_padding)
    assert max_num_valid_tokens + max_left_padding <= sequence_length
    assert max_num_valid_tokens > 0 and max_ratio_of_valid_token <= sequence_length
    masks = torch.ones_like(input_ids, dtype=torch.int64)
    # TODO: we can make this faster
    for i in range(batch_size):
        num_left_padding = np.random.randint(low=0, high=max_left_padding + 1, dtype=np.int64)
        num_valid = np.random.randint(low=min_num_valid_tokens, high=max_num_valid_tokens + 1, dtype=np.int64)

        for index in range(num_left_padding):
            masks[i, index] = 0

        for index in range(num_left_padding + num_valid, sequence_length):
            masks[i, index] = 0
    return masks


def compute_position_id_with_mask(mask):
    return torch.clip(torch.cumsum(mask, dim=-1) - 1, min=0, max=None)


def _checkpoint_file(checkpoint_path: str, name: str) -> Optional[str]:
    """The path of a file in a checkpoint folder or in the cache of a model ID, None if there is no such file."""
    if os.path.isdir(checkpoint_path):
        file = os.path.join(checkpoint_path, name)
        return file if os.path.exists(file) else None
    try:
        return huggingface_hub.hf_hub_download(checkpoint_path, name, local_files_only=True)
    except FileNotFoundError:
        return None


def record_checkpoint_sources(model: PreTrainedModel, checkpoint_path: str) -> None:
    """Record which tensors of its checkpoint each parameter of a freshly loaded ``model`` comes from.

    transformers 5 renames, splits and merges tensors while loading. Rollout engines and ``from_pretrained`` expect
    the names and shapes of the checkpoint: :func:`convert_weight_keys` and :func:`convert_weight_layout` restore them.
    """
    from transformers.core_model_loading import WeightConverter, rename_source_key

    conversions = getattr(model, "_weight_conversions", None)
    if not conversions:
        return
    weights_file = _checkpoint_file(checkpoint_path, "model.safetensors")
    index_file = _checkpoint_file(checkpoint_path, "model.safetensors.index.json")
    if weights_file:  # transformers prefers it too: save_pretrained leaves the index of an earlier save
        weights_files = [weights_file]
    elif index_file:
        with open(index_file) as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
        weights_files = [os.path.join(os.path.dirname(index_file), file) for file in files]
    else:
        return

    renamings = [conversion for conversion in conversions if not isinstance(conversion, WeightConverter)]
    converters = [conversion for conversion in conversions if isinstance(conversion, WeightConverter)]
    params = model.state_dict()
    sources = defaultdict(dict)
    for weights_file in weights_files:
        with safe_open(weights_file, framework="numpy") as f:  # reads only the header
            for checkpoint_name in f.keys():
                name, _ = rename_source_key(checkpoint_name, renamings, converters, model.base_model_prefix, params)
                if name not in params and checkpoint_name in params:  # as transformers does
                    name = checkpoint_name
                if name in params:
                    sources[name][checkpoint_name] = tuple(f.get_slice(checkpoint_name).get_shape())
    model._checkpoint_sources = dict(sources)


def _checkpoint_converters(model: PreTrainedModel) -> list:
    """The conversions that split or merge tensors, in the direction from ``model`` to its checkpoint."""
    from transformers.core_model_loading import WeightConverter

    if not hasattr(model, "_checkpoint_sources"):
        return []
    conversions = reversed(model._weight_conversions)
    converters = [entry.reverse_transform() for entry in conversions if isinstance(entry, WeightConverter)]
    # Qwen3-VL-MoE's Transpose(check_dims=True) leaves a tensor alone that has the shape in the model, as all have here.
    # It would look that shape up in the model, which fails under PEFT and FSDP1.
    return [entry for entry in converters if not all(getattr(op, "check_dims", False) for op in entry.operations)]


def _conversion_group(name: str, converters: list) -> Optional[str]:
    """Key shared by the tensors that one conversion needs together, ``None`` for a tensor that is at most renamed."""
    for converter in converters:
        group, pattern = converter.rename_source_key(name)
        if pattern is not None:
            return group
    return None


def convert_weight_keys(state_dict: dict[str, torch.Tensor], model: PreTrainedModel):
    """Give the entries of ``state_dict`` the names that they have in the checkpoint of ``model``.

    Entries that the checkpoint stores split or merged keep the names of the model, see :func:`convert_weight_layout`.
    """
    if hasattr(model, "_checkpoint_sources"):
        converters = _checkpoint_converters(model)

        def checkpoint_name(name: str) -> str:
            param_name = name.replace(".base_layer.", ".")  # from replace_lora_wrapper
            if _conversion_group(param_name, converters):
                return param_name  # a wrapped name would not match the conversion
            if param_name not in model._checkpoint_sources:
                return name
            source = next(iter(model._checkpoint_sources[param_name]))
            return source if param_name == name else ".base_layer.".join(source.rsplit(".", 1))

        return {checkpoint_name(name): value for name, value in state_dict.items()}

    # convert state dict keys: https://github.com/huggingface/transformers/pull/38385
    if not hasattr(model, "_checkpoint_conversion_mapping"):
        return state_dict

    reverse_key_mapping = {v: k for k, v in model._checkpoint_conversion_mapping.items()}
    original_weights = {}
    for key, value in state_dict.items():
        for pattern, replacement in reverse_key_mapping.items():
            replacement = replacement.lstrip("^")  # strip off un-needed chars and patterns
            replacement = re.sub(r"\(.*\)", "", replacement)
            key, n_replace = re.subn(pattern, replacement, key)
            # Early exit of the loop
            if n_replace > 0:
                break

        original_weights[key] = value

    return original_weights


def convert_weight_layout(
    weights: Iterable[tuple[str, torch.Tensor]], model: PreTrainedModel, names: Iterable[str]
) -> Iterator[tuple[str, torch.Tensor]]:
    """Split or merge full tensors into those of the checkpoint of ``model``, e.g. packed experts into one per expert.

    ``weights`` and ``names``, all the names in ``weights``, come from :func:`convert_weight_keys`. Only the tensors
    of unfinished conversions are held.
    """
    from transformers.core_model_loading import revert_weight_conversion

    converters = _checkpoint_converters(model)
    missing = Counter(_conversion_group(name, converters) for name in names)
    pending = defaultdict(dict)
    for name, tensor in weights:
        group = _conversion_group(name, converters)
        if group is None:
            yield name, tensor
            continue
        pending[group][name] = tensor
        missing[group] -= 1
        if missing[group]:
            continue
        tensors = pending.pop(group)
        shapes = {}
        for param_name in tensors:
            shapes.update(model._checkpoint_sources.get(param_name, {}))
        parts = revert_weight_conversion(model, tensors)
        if len(parts) == len(shapes):
            parts = _match_checkpoint(parts, shapes)
        for part_name, part in parts.items():
            yield part_name, part.contiguous()


def _match_checkpoint(parts: dict[str, torch.Tensor], shapes: dict[str, tuple]) -> dict[str, torch.Tensor]:
    """Correct what transformers cannot revert exactly: some names, and sizes, as it splits into equal parts."""
    # a wrong name differs from the one in the checkpoint in the same way for all parts, so the order is the same
    names = dict(zip(sorted(parts), sorted(shapes), strict=True))
    parts = {names[name]: part for name, part in parts.items()}
    dims = {
        dim
        for name, part in parts.items()
        for dim, (size, expected) in enumerate(zip(part.shape, shapes[name], strict=False))
        if size != expected
    }
    if len(dims) != 1:
        return parts
    dim = dims.pop()
    sizes = [shapes[name][dim] for name in parts]
    if sum(sizes) != sum(part.shape[dim] for part in parts.values()):
        return parts
    return dict(zip(parts, torch.cat(list(parts.values()), dim).split(sizes, dim), strict=True))


def check_exclude_modules(config, key: str) -> bool:
    """
    A helper method to check if the passed module's key name matches any of the exclude modules in the adapter_config.
    Adapted from https://github.com/huggingface/peft/blob/main/src/peft/tuners/tuners_utils.py

    Args:
        config (`LoraConfig` | `LycorisConfig`): A config to match exclude modules from
        key (`str`): A key to search any matches in config

    Returns:
        True of match object if key matches any exclude modules from config, False if no match found
    """
    if hasattr(config, "exclude_modules") and config.exclude_modules:
        if isinstance(config.exclude_modules, str):
            if re.fullmatch(config.exclude_modules, key):
                return True
        elif key in config.exclude_modules:
            return True
        elif any(key.endswith(f".{exclude_key}") for exclude_key in config.exclude_modules):
            return True
    return False


def check_target_modules(config, key: str) -> bool:
    """
    A helper method to check if the passed module's key name matches any of the target modules in the adapter_config.
    Adapted from https://github.com/huggingface/peft/blob/main/src/peft/tuners/tuners_utils.py

    Args:
        config (`LoraConfig` | `LycorisConfig`): A config to match target modules from
        key (`str`): A key to search any matches in config

    Returns:
        True of match object if key matches any target modules from config, False if no match found
    """
    if isinstance(config.target_modules, str):
        target_module_found = re.fullmatch(config.target_modules, key)
    elif key in config.target_modules:
        # this module is specified directly in target_modules
        target_module_found = True
    else:
        target_module_found = any(key.endswith(f".{target_key}") for target_key in config.target_modules)

        layer_indexes = getattr(config, "layers_to_transform", None)
        layers_pattern = getattr(config, "layers_pattern", None)

        is_using_layer_indexes = layer_indexes is not None and (
            len(layer_indexes) != 0 if isinstance(layer_indexes, list) else True
        )
        if is_using_layer_indexes and target_module_found:
            layer_index = None
            # TODO: It's still unclear how empty layers_pattern (None, [], or "") should behave
            # For now, empty layers_pattern means any layer pattern is ok
            if layers_pattern is None or len(layers_pattern) == 0:
                layer_index = re.match(r".*\.[^.]*\.(\d+)\.", key)
            else:
                layers_pattern = [layers_pattern] if isinstance(layers_pattern, str) else layers_pattern
                for pattern in layers_pattern:
                    layer_index = re.match(rf".*\.{pattern}\.(\d+)\.", key)
                    if layer_index is not None:
                        break

            if layer_index is None:
                target_module_found = False
            else:
                layer_index = int(layer_index.group(1))
                if isinstance(layer_indexes, int):
                    target_module_found = layer_index == layer_indexes
                else:
                    target_module_found = layer_index in layer_indexes

    return target_module_found


# pad input_ids_rmpad, cu_seqlens and max_seqlen_in_batch to be divisible by tp
def pad_packed_inputs(unpad_tokens: torch.Tensor, cu_seqlens, max_seqlen_in_batch, size):
    """pad the tokens such that the total length is a multiple of size.
    This function is useful when applying sequence parallel and context parallel

    Args:
        unpad_tokens: (total_nnz, ...). Tokens after removing padding
        cu_seqlens: (total_nnz + 1,)
        max_seqlen_in_batch: int

    Returns:

    """
    F = nn.functional

    total_nnz = unpad_tokens.shape[0]

    pad_size = 0 if total_nnz % size == 0 else size - total_nnz % size

    # we assume adding a new data in the batch with seqlen pad_size
    if pad_size > 0:
        if unpad_tokens.ndim == 1:
            unpad_tokens = F.pad(unpad_tokens, (0, pad_size))
        elif unpad_tokens.ndim == 2:
            unpad_tokens = F.pad(unpad_tokens, (0, 0, 0, pad_size))
        else:
            raise NotImplementedError(f"Padding dim {unpad_tokens.ndim()} is not supported")

        cu_seqlens = F.pad(cu_seqlens, (0, 1), value=pad_size + cu_seqlens[-1])
        max_seqlen_in_batch = max(max_seqlen_in_batch, pad_size)

    return unpad_tokens, cu_seqlens, max_seqlen_in_batch


def patch_valuehead_model(model) -> None:
    from types import MethodType

    from transformers import PreTrainedModel

    try:
        from trl.experimental.ppo import AutoModelForCausalLMWithValueHead  # type: ignore
    except ImportError:
        from trl import AutoModelForCausalLMWithValueHead  # type: ignore

    def tie_weights(self: "AutoModelForCausalLMWithValueHead") -> None:
        if isinstance(self.pretrained_model, PreTrainedModel):
            self.pretrained_model.tie_weights()

    def get_input_embeddings(self: "AutoModelForCausalLMWithValueHead") -> torch.nn.Module:
        if isinstance(self.pretrained_model, PreTrainedModel):
            return self.pretrained_model.get_input_embeddings()

    def get_output_embeddings(self: "AutoModelForCausalLMWithValueHead") -> torch.nn.Module:
        if isinstance(self.pretrained_model, PreTrainedModel):
            return self.pretrained_model.get_output_embeddings()

    def can_generate(self):
        return False

    def state_dict(self, *args, **kwargs):
        return torch.nn.Module.state_dict(self, *args, **kwargs)

    ignore_modules = [name for name, _ in model.named_parameters() if "pretrained_model" in name]
    model._keys_to_ignore_on_save = ignore_modules
    model.tie_weights = MethodType(tie_weights, model)
    model.get_input_embeddings = MethodType(get_input_embeddings, model)
    model.get_output_embeddings = MethodType(get_output_embeddings, model)
    model.can_generate = MethodType(can_generate, model)
    model.state_dict = MethodType(state_dict, model)
    model._no_split_modules = getattr(model.pretrained_model, "_no_split_modules", [])


def load_valuehead_model(local_path, torch_dtype, model_config, trust_remote_code):
    from transformers import AutoModelForCausalLM, AutoModelForTokenClassification

    try:
        model = AutoModelForTokenClassification.from_pretrained(
            pretrained_model_name_or_path=local_path,
            torch_dtype=torch_dtype,
            config=model_config,
            attn_implementation="flash_attention_2",
            trust_remote_code=trust_remote_code,
        )
        return model
    except BaseException as e:
        if not is_trl_available():
            raise RuntimeError(
                f"model({local_path}) is not a value head model, please install trl to make it valid"
            ) from e

    assert is_trl_available()

    try:
        from trl.experimental.ppo import AutoModelForCausalLMWithValueHead  # type: ignore
    except ImportError:
        from trl import AutoModelForCausalLMWithValueHead  # type: ignore

    if type(model_config) in AutoModelForImageTextToText._model_mapping.keys():
        module_class = AutoModelForImageTextToText
    else:
        module_class = AutoModelForCausalLM
    ori_model = module_class.from_pretrained(
        pretrained_model_name_or_path=local_path,
        torch_dtype=torch_dtype,
        config=model_config,
        attn_implementation="flash_attention_2",
        trust_remote_code=trust_remote_code,
    )
    # vlm models
    if hasattr(model_config, "text_config"):
        ori_model.config.hidden_size = model_config.text_config.hidden_size
    model = AutoModelForCausalLMWithValueHead.from_pretrained(ori_model)
    patch_valuehead_model(model)
    return model


_architecture_to_auto_class = {
    "ForCausalLM": AutoModelForCausalLM,
    "ForVision2Seq": AutoModelForImageTextToText,
    "ForTokenClassification": AutoModelForTokenClassification,
    "ForSequenceClassification": AutoModelForSequenceClassification,
}


def get_hf_auto_model_class(hf_config):
    has_remote_code = hasattr(hf_config, "auto_map") and any(
        hf_config.architectures[0] in val for val in hf_config.auto_map.values()
    )
    if has_remote_code:
        auto_class = next(k for k, v in hf_config.auto_map.items() if hf_config.architectures[0] in v)
        match auto_class:
            case "AutoModelForVision2Seq" | "AutoModelForImageTextToText":
                actor_module_class = AutoModelForImageTextToText
            case "AutoModelForCausalLM":
                actor_module_class = AutoModelForCausalLM
            case _:
                actor_module_class = AutoModel
    else:
        actor_module_class = AutoModel
        # For VLM models, we use type to check instead of architecture
        if type(hf_config) in AutoModelForImageTextToText._model_mapping.keys():
            actor_module_class = AutoModelForImageTextToText
        else:
            for key, cls in _architecture_to_auto_class.items():
                if key in hf_config.architectures[0]:
                    actor_module_class = cls
                    break

    return actor_module_class


def _pad_last_dim_and_cat(values: list[torch.Tensor], key: str) -> torch.Tensor:
    if not values:
        raise ValueError(f"Cannot merge empty multi-modal input list for key {key!r}.")

    def _format_tensor_shapes(values: list[torch.Tensor]) -> str:
        return ", ".join(str(tuple(value.shape)) for value in values)

    rank = values[0].dim()
    if rank < 2:
        raise RuntimeError(
            f"Cannot pad multi-modal input {key!r} with rank {rank}; shapes: {_format_tensor_shapes(values)}"
        )

    middle_shape = values[0].shape[1:-1]
    for value in values:
        if value.dim() != rank or value.shape[1:-1] != middle_shape:
            raise RuntimeError(
                f"Cannot pad multi-modal input {key!r}; expected matching rank and non-batch/non-time "
                f"dimensions, got shapes: {_format_tensor_shapes(values)}"
            )

    max_len = max(value.shape[-1] for value in values)
    if all(value.shape[-1] == max_len for value in values):
        return torch.cat(values, dim=0)

    padded_values = []
    for value in values:
        if value.shape[-1] == max_len:
            padded_values.append(value)
            continue
        padded_value = value.new_zeros((*value.shape[:-1], max_len))
        padded_value[..., : value.shape[-1]] = value
        padded_values.append(padded_value)

    return torch.cat(padded_values, dim=0)


def extract_multi_modal_inputs(
    batch_data: list[dict[str, torch.Tensor]],
    indices: Optional[list[int]] = None,
) -> dict[str, torch.Tensor | list[torch.Tensor]]:
    """
    Extract and process multi-modal inputs from a batch.

    Args:
        batch_data (list[dict[str, torch.Tensor]]): The batch containing potential multi-modal inputs
        indices (Optional[list[int]]): If provided, only extract inputs at these indices

    Returns:
        dict[str, torch.Tensor | list[torch.Tensor]]: Processed multi-modal inputs ready for model consumption

    """
    multi_modal_inputs = {}
    multi_modal_inputs_collected = {}
    has_image_bound = False

    selected_batch_data = batch_data
    if indices is not None:
        selected_batch_data = [batch_data[i] for i in indices if i < len(batch_data)]

    for inputs in selected_batch_data:
        inputs = inputs.data if isinstance(inputs, NonTensorData) else inputs
        # Mixed pure text and multi-modal dataset.
        if inputs is None:
            continue
        if "image_bound" in inputs:
            has_image_bound = True
        for key, value in inputs.items():
            if value is not None:
                if key not in multi_modal_inputs_collected:
                    multi_modal_inputs_collected[key] = []
                multi_modal_inputs_collected[key].append(value)

    for key, values in multi_modal_inputs_collected.items():
        if has_image_bound:  # minicpm-o logic
            multi_modal_inputs[key] = values
        elif key in _VARLEN_MULTI_MODAL_KEYS:
            # some multi-modal keys with variable length are put in non-tensor batch,
            # so we need to pad them manually.
            multi_modal_inputs[key] = _pad_last_dim_and_cat(values, key)
        else:
            try:
                multi_modal_inputs[key] = torch.cat(values, dim=0)
            except RuntimeError as e:
                shapes = ", ".join(str(tuple(value.shape)) for value in values)
                raise RuntimeError(f"Failed to concatenate multi-modal input {key!r}; shapes: {shapes}") from e

    return multi_modal_inputs


def get_lora_rank_from_adapter(adapter_path: str | os.PathLike) -> int:
    """
    Extract LoRA rank from adapter configuration file.

    Args:
        adapter_path: Path to LoRA adapter directory

    Returns:
        LoRA rank value from adapter_config.json

    Raises:
        FileNotFoundError: If adapter path or config file doesn't exist
        ValueError: If config file is invalid or missing rank
    """
    adapter_path = os.path.abspath(os.path.expanduser(str(adapter_path)))

    if not os.path.exists(adapter_path):
        raise FileNotFoundError(f"LoRA adapter path not found: {adapter_path}")

    config_path = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"adapter_config.json not found in {adapter_path}")

    try:
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
            if "r" not in config:
                raise ValueError(f"LoRA rank 'r' not found in {config_path}")
            return int(config["r"])
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {config_path}: {e}") from e
    except (KeyError, ValueError) as e:
        raise ValueError(f"Cannot parse LoRA rank from {config_path}: {e}") from e


@dataclass
class CausalLMOutputForPPO(CausalLMOutputWithPast):
    log_probs: Optional[torch.FloatTensor] = None
    topk_log_probs: Optional[torch.FloatTensor] = None
    entropy: Optional[torch.FloatTensor] = None


def copy_generation_config(model_path: str, save_dir: str) -> None:
    """Copy the generation config of the model at ``model_path`` to ``save_dir/generation_config.json``.

    ``GenerationConfig.save_pretrained`` refuses a config that fails its strict validation, as some published ones
    do (GLM-5's sets ``top_p`` without ``do_sample``); such a config is written the way ``save_pretrained`` writes
    after its check. A failure to load or save is logged as a warning, so the caller's save goes on.
    """
    try:
        generation_config = GenerationConfig.from_pretrained(model_path)
        try:
            generation_config.save_pretrained(save_dir)
        except ValueError as e:
            # TODO: drop once verl requires a transformers release with huggingface/transformers#49914.
            generation_config.to_json_file(
                os.path.join(save_dir, "generation_config.json"), keys_to_pop=["compile_config"]
            )
            logger.info(f"Saved generation_config.json to {save_dir} as loaded; transformers refuses to save it: {e}")
    except Exception as e:
        logger.warning(f"Saved no generation_config.json to {save_dir}: {e}")
