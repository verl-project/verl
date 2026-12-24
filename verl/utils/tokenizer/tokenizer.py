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
"""Utils for tokenization."""

import inspect
import sys
import types
import warnings
from functools import lru_cache

import numpy as np

_VISION_PAD_PROCESSORS = frozenset({"Qwen2VLProcessor", "Qwen2_5_VLProcessor", "Qwen3VLProcessor"})

__all__ = [
    "hf_tokenizer",
    "hf_processor",
    "normalize_token_ids",
    "build_multimodal_processor_inputs",
    "get_processor_token_id",
    "collapse_vision_tokens",
    "uses_vision_token_expansion",
]


def normalize_token_ids(tokenized_output) -> list[int]:
    """Normalize tokenizer outputs into a flat ``list[int]``.

    This handles Transformers 4/5 differences where ``apply_chat_template(tokenize=True)``
    may return either ``list[int]`` or a ``BatchEncoding``/mapping with ``input_ids``.
    """

    token_ids = tokenized_output
    if isinstance(tokenized_output, dict):
        if "input_ids" in tokenized_output:
            token_ids = tokenized_output["input_ids"]
    elif hasattr(tokenized_output, "input_ids"):
        token_ids = tokenized_output.input_ids

    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()

    if isinstance(token_ids, tuple):
        token_ids = list(token_ids)

    if isinstance(token_ids, list) and len(token_ids) == 1 and isinstance(token_ids[0], list | tuple):
        token_ids = list(token_ids[0])

    if not isinstance(token_ids, list):
        raise TypeError(f"token_ids must be list-like token ids, got {type(token_ids).__name__}: {token_ids!r}")

    normalized_ids = []
    for idx, token_id in enumerate(token_ids):
        if hasattr(token_id, "item"):
            token_id = token_id.item()
        try:
            normalized_ids.append(int(token_id))
        except (TypeError, ValueError) as e:
            raise TypeError(f"token_id must be int-convertible, got {type(token_id).__name__}: {token_id!r}") from e
    return normalized_ids


@lru_cache
def _accepts_input_ids(processor_type: type) -> bool:
    """Only pass trajectory IDs to processors with an explicit keyword for them."""
    try:
        params = inspect.signature(processor_type.__call__).parameters
    except (TypeError, ValueError):
        return False
    ids = params.get("input_ids")
    text = params.get("text")
    return (
        ids is not None
        and ids.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and (text is None or text.default is not inspect.Parameter.empty)
    )


def uses_vision_token_expansion(processor) -> bool:
    """Recognize processors whose repeated image/video pads expand from one placeholder."""
    if any(cls.__name__ in _VISION_PAD_PROCESSORS for cls in type(processor).__mro__):
        return True
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and any(
        "Qwen2VLImageProcessor" in cls.__name__ for cls in type(image_processor).__mro__
    ):
        return True
    # A checkpoint may supply a custom processor for a known HF processor family.
    model_type = getattr(getattr(processor, "config", None), "model_type", None)
    if model_type is None:
        return False
    from transformers.models.auto.processing_auto import PROCESSOR_MAPPING_NAMES

    return PROCESSOR_MAPPING_NAMES.get(model_type) in _VISION_PAD_PROCESSORS


def get_processor_token_id(processor, token_name: str) -> int | None:
    """Resolve a multimodal special token id from a processor.

    Newer processors may expose ``image_token``/``video_token`` strings instead
    of ``image_token_id``/``video_token_id`` integers. Fall back to tokenizer
    conversion so rollout code can stay processor-agnostic.
    """

    if processor is None:
        return None

    token_id_attr = f"{token_name}_token_id"
    token_id = getattr(processor, token_id_attr, None)
    if token_id is not None:
        return int(token_id)

    token_attr = f"{token_name}_token"
    token = getattr(processor, token_attr, None)
    tokenizer = getattr(processor, "tokenizer", None)
    if token is not None and tokenizer is not None:
        converted = tokenizer.convert_tokens_to_ids(token)
        if converted is not None:
            return int(converted)

    return None


def collapse_vision_tokens(token_ids: list[int], processor) -> list[int]:
    """Collapse runs of the same visual placeholder, preserving media boundaries."""
    image_id = get_processor_token_id(processor, "image")
    video_id = get_processor_token_id(processor, "video")
    if image_id is None and video_id is None:
        return token_ids
    ids = np.asarray(token_ids)
    visual = (ids == image_id) | (ids == video_id)
    keep = np.ones(len(ids), dtype=bool)
    keep[1:] = ~(visual[1:] & (ids[1:] == ids[:-1]))
    return ids[keep].tolist()


def _split_videos_and_metadata(videos):
    if videos is None:
        return None, None
    videos = list(videos)
    if len(videos) > 0 and isinstance(videos[0], tuple):
        video_values, video_metadata = zip(*videos, strict=False)
        return list(video_values), list(video_metadata)
    return videos, None


def build_multimodal_processor_inputs(
    processor,
    *,
    text=None,
    input_ids=None,
    tokenizer=None,
    images=None,
    videos=None,
    audio=None,
    mm_processor_kwargs=None,
    return_tensors: str = "pt",
):
    """Process text or trajectory IDs together with the associated media.

    Preserve special tokens when decoding IDs for text-only processor interfaces.
    """
    processor_kwargs = dict(mm_processor_kwargs or {})
    if audio is not None and "sampling_rate" not in processor_kwargs:
        sampling_rate = getattr(getattr(processor, "feature_extractor", None), "sampling_rate", None)
        if sampling_rate is not None:
            processor_kwargs["sampling_rate"] = int(sampling_rate)

    videos, video_metadata = _split_videos_and_metadata(videos)
    processor_kwargs.setdefault("return_tensors", return_tensors)

    if video_metadata is not None:
        processor_kwargs.setdefault("video_metadata", video_metadata)
        processor_kwargs.setdefault("do_sample_frames", False)

    if input_ids is not None and not _accepts_input_ids(type(processor)):
        decoder = tokenizer if tokenizer is not None else processor.tokenizer
        text = [decoder.decode(input_ids, skip_special_tokens=False)]
        input_ids = None
    sequence_input = {"text": text} if input_ids is None else {"input_ids": input_ids}
    processor_inputs = {**sequence_input, "images": images, "videos": videos, **processor_kwargs}
    if audio is not None:
        processor_inputs["audio"] = audio

    return processor(**processor_inputs)


def set_pad_token_id(tokenizer):
    """Set pad_token_id to eos_token_id if it is None.

    Args:
        tokenizer (transformers.PreTrainedTokenizer): The tokenizer to be set.

    """
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        warnings.warn(f"tokenizer.pad_token_id is None. Now set to {tokenizer.eos_token_id}", stacklevel=1)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        warnings.warn(f"tokenizer.pad_token is None. Now set to {tokenizer.eos_token}", stacklevel=1)


def hf_tokenizer(name_or_path, correct_pad_token=True, correct_gemma2=True, **kwargs):
    """Create a huggingface pretrained tokenizer which correctness handles eos and pad tokens.

    Args:

        name (str): The name of the tokenizer.
        correct_pad_token (bool): Whether to correct the pad token id.
        correct_gemma2 (bool): Whether to correct the gemma2 tokenizer.

    Returns:

        transformers.PreTrainedTokenizer: The pretrained tokenizer.

    """
    from transformers import AutoTokenizer

    if correct_gemma2 and isinstance(name_or_path, str) and "gemma-2-2b-it" in name_or_path:
        # the EOS token in gemma2 is ambiguious, which may worsen RL performance.
        # https://huggingface.co/google/gemma-2-2b-it/commit/17a01657f5c87135bcdd0ec7abb4b2dece04408a
        warnings.warn(
            "Found gemma-2-2b-it tokenizer. Set eos_token and eos_token_id to <end_of_turn> and 107.", stacklevel=1
        )
        kwargs["eos_token"] = "<end_of_turn>"
        kwargs["eos_token_id"] = 107
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, **kwargs)
    if correct_pad_token:
        set_pad_token_id(tokenizer)
    return tokenizer


def _unwrap_rope_owner_model_class(cls):
    """Prefer a sibling base ``*Model`` class when a wrapper class lacks or delegates ``get_rope_index``."""
    from transformers import PreTrainedModel

    rope_fn = getattr(cls, "get_rope_index", None)
    if rope_fn is not None:
        try:
            src = inspect.getsource(rope_fn)
        except (OSError, TypeError):
            src = ""
        if "self.model.get_rope_index" not in src:
            return cls

    mod = sys.modules.get(cls.__module__)
    if mod is not None:
        for cand in vars(mod).values():
            if (
                isinstance(cand, type)
                and cand is not cls
                and issubclass(cand, PreTrainedModel)
                and "get_rope_index" in cand.__dict__
            ):
                try:
                    cand_src = inspect.getsource(cand.get_rope_index)
                except (OSError, TypeError):
                    cand_src = ""
                if "self.model.get_rope_index" not in cand_src:
                    return cand
    return cls if rope_fn is not None else None


def _try_resolve_dynamic_rope_model_class(name_or_path, config, **kwargs):
    """Resolve ``(model_class, handled)`` for ``trust_remote_code=True`` ``auto_map`` checkpoints."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    model_type = getattr(config, "model_type", None)
    auto_map = getattr(config, "auto_map", None) or {}
    if model_type in CONFIG_MAPPING or not auto_map or not kwargs.get("trust_remote_code", False):
        return None, False

    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    preferred_keys = (
        "AutoModel",
        "AutoModelForImageTextToText",
        "AutoModelForVision2Seq",
        "AutoModelForMultimodalLM",
        "AutoModelForCausalLM",
    )
    candidate_refs = [auto_map[k] for k in preferred_keys if isinstance(auto_map.get(k), str)]
    candidate_refs.extend(
        v for k, v in auto_map.items() if k not in preferred_keys and k.startswith("AutoModel") and isinstance(v, str)
    )
    seen_refs: set[str] = set()
    resolved_any_model = False
    for class_ref in candidate_refs:
        if class_ref in seen_refs:
            continue
        seen_refs.add(class_ref)
        cls = get_class_from_dynamic_module(class_ref, name_or_path, **kwargs)
        resolved_any_model = True
        owner = _unwrap_rope_owner_model_class(cls)
        if owner is not None and hasattr(owner, "get_rope_index"):
            return owner, True

    return None, resolved_any_model


def _resolve_custom_rope_model_class(name_or_path, config, **kwargs):
    """Resolve the VLM model class providing ``get_rope_index`` for built-in or dynamic-module checkpoints."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from transformers.models.auto.modeling_auto import MODEL_MAPPING

    model_type = getattr(config, "model_type", None)
    if model_type in CONFIG_MAPPING:
        config_cls = CONFIG_MAPPING[model_type]
        if config_cls in MODEL_MAPPING:
            return MODEL_MAPPING[config_cls]

    dynamic_cls, handled = _try_resolve_dynamic_rope_model_class(name_or_path, config, **kwargs)
    if handled:
        return dynamic_cls

    raise KeyError(f"Unable to resolve VLM model class with get_rope_index for model_type={model_type!r}")


def hf_processor(name_or_path, **kwargs):
    """Create a huggingface processor to process multimodal data.

    Args:
        name_or_path (str): The name of the processor.

    Returns:
        Optional[transformers.ProcessorMixin]: The pretrained multimodal processor.
        Returns ``None`` for text-only models (including AutoProcessor fallbacks to
        tokenizer backends such as ``TokenizersBackend``).
    """
    from transformers import AutoConfig, AutoProcessor, PreTrainedTokenizerBase

    try:
        processor = AutoProcessor.from_pretrained(name_or_path, **kwargs)
        # In newer transformers, AutoProcessor may legitimately fall back to a
        # tokenizer backend (e.g. TokenizersBackend) for text-only models.
        # Treat it as "no multimodal processor" and let callers use hf_tokenizer.
        if isinstance(processor, PreTrainedTokenizerBase):
            return None

        config = AutoConfig.from_pretrained(name_or_path, **kwargs)

        # Bind vlm model's get_rope_index method to processor.
        processor.config = config
        model_class, handled_dynamic = _try_resolve_dynamic_rope_model_class(name_or_path, config, **kwargs)
        if not handled_dynamic:
            match processor.__class__.__name__:
                case "Qwen2VLProcessor":
                    from transformers.models.qwen2_vl import Qwen2VLModel

                    model_class = Qwen2VLModel
                case "Qwen2_5_VLProcessor":
                    from transformers.models.qwen2_5_vl import Qwen2_5_VLModel

                    model_class = Qwen2_5_VLModel
                case "Qwen3VLProcessor":
                    from transformers.models.qwen3_vl import Qwen3VLModel

                    model_class = Qwen3VLModel
                case "Glm4vProcessor":
                    from transformers.models.glm4v import Glm4vModel

                    model_class = Glm4vModel
                case "Glm46VProcessor":
                    from transformers.models.glm46v import Glm46VModel

                    model_class = Glm46VModel
                case "MllamaProcessor":
                    pass  # MllamaProcessor and MllamaModel doesn't have get_rope_index property
                case "Gemma4Processor":
                    # Gemma4 uses standard 1D RoPE -> no get_rope_index to bind. Disable its strict
                    # per-image-token check (which Qwen's processor lacks).
                    processor.validate_inputs = lambda *args, **kwargs: None
                case _ if uses_vision_token_expansion(processor):
                    model_class = _resolve_custom_rope_model_class(name_or_path, config, **kwargs)
                case _:
                    raise ValueError(f"Unsupported processor type: {processor.__class__.__name__}")

        if model_class is not None:
            processor.get_rope_index = types.MethodType(model_class.get_rope_index, processor)
            if hasattr(model_class, "get_vision_position_ids"):
                processor.get_vision_position_ids = types.MethodType(model_class.get_vision_position_ids, processor)
    except Exception as e:
        processor = None
        # TODO(haibin.lin): try-catch should be removed after adding transformer version req to setup.py to avoid
        # silent failure
        warnings.warn(f"Failed to create processor: {e}. This may affect multimodal processing", stacklevel=1)
    return processor
