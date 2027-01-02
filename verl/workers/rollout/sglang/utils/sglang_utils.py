# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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

import base64
import logging
import pickle
from collections.abc import Mapping, Sequence
from itertools import groupby
from typing import Any, Iterator, Literal, Optional

import numpy as np
import torch
import torch.distributed as dist

from verl.utils.distributed.device import get_device_name
from verl.utils.misc.py_functional import ensure_async_iterator
from verl.utils.tokenizer import build_multimodal_processor_inputs, get_processor_token_id, normalize_token_ids
from verl.workers.config.rollout import validate_sglang_score_centering_sampling
from verl.workers.rollout.utils import (
    validate_complete_topk_head,
    validate_deepseek_v41_route_count,
    validate_ranked_topk_rows,
    validate_topk_head_mass,
    validate_topk_logprobs,
    validate_topk_sampled_logprobs,
    validate_topk_token_ids,
    validate_topk_unit_mass,
)

logger = logging.getLogger(__name__)

SGLANG_LORA_NAME = "verl_actor_lora_name"


def extract_sglang_generation_output(
    output: dict,
    *,
    return_logprob: bool,
    enable_routing_replay: bool,
    hf_config,
    has_images: bool,
    request_id: str,
) -> tuple[list[int], list[float] | None, np.ndarray | None]:
    """Validate routes against the engine output before discarding tokens with missing log-probs."""
    meta_info = output.get("meta_info", {})
    if return_logprob or (meta_info.get("finish_reason") or {}).get("type") == "abort":
        token_ids = list(output.get("output_ids", []))
    else:
        token_ids = output["output_ids"]
    log_probs = None
    routed_experts = None
    capture = meta_info.get("routed_experts")
    if (meta_info.get("finish_reason") or {}).get("type") == "abort" and capture == "":
        # SGLang drops the capture when aborting a request with no KV cache.
        capture = None
    if enable_routing_replay and capture is not None:
        from sglang.srt.state_capturer.routed_experts import extract_routed_experts_from_meta_info

        text_config = getattr(hf_config, "text_config", hf_config)
        if not hasattr(text_config, "num_hidden_layers") or not hasattr(text_config, "num_experts_per_tok"):
            raise AttributeError(
                "enable_rollout_routing_replay requires an MoE model config with "
                "`num_hidden_layers` and `num_experts_per_tok`"
            )
        routed_experts = extract_routed_experts_from_meta_info(output).reshape(
            -1, text_config.num_hidden_layers, text_config.num_experts_per_tok
        )
        if getattr(hf_config, "model_type", None) == "deepseek_v41" and has_images:
            validate_deepseek_v41_route_count(routed_experts.shape[0], meta_info.get("prompt_tokens"), len(token_ids))

    if return_logprob:
        output_token_logprobs = meta_info.get("output_token_logprobs") or []
        if len(output_token_logprobs) != len(token_ids):
            # Aborts can return tokens without log-probs. Routes for discarded
            # tokens cannot be passed along as if they covered the retained IDs.
            logger.error(
                "output_token_logprobs length (%s) != output_ids length (%s) for request %s",
                len(output_token_logprobs),
                len(token_ids),
                request_id,
            )
            return [], [], None
        log_probs = [float(log_prob) for log_prob, _, _ in output_token_logprobs]

    return token_ids, log_probs, routed_experts


_DEEPSEEK_V4_FUSION_MEMBERS = (
    ("wo_a.weight", "wo_a.scale"),
    ("wq_a.weight", "wkv.weight"),
    ("wq_a.scale", "wkv.scale"),
    ("wq_a.weight_scale_inv", "wkv.weight_scale_inv"),
    ("compressor.wkv.weight", "compressor.wgate.weight"),
    ("indexer.compressor.wkv.weight", "indexer.compressor.wgate.weight"),
)
DEEPSEEK_V4_FUSION_GROUPS = tuple(
    tuple(f".{attention}.{member}" for member in members)
    for attention in ("self_attn", "attn")
    for members in _DEEPSEEK_V4_FUSION_MEMBERS
)


def validate_sglang_topk_request(
    sampling_params: Mapping[str, Any],
    topk_log_probs: int,
    *,
    prompt_logprobs: int | None = None,
    return_original_logprob: bool = False,
) -> Literal["logprob", "sampling_mask"]:
    """Select the SGLang response that measures the effective sampling distribution."""
    if topk_log_probs <= 0:
        raise ValueError("rollout.topk_log_probs must be positive")
    if prompt_logprobs is not None:
        raise ValueError("prompt_logprobs cannot be combined with rollout.topk_log_probs in SGLang")
    temperature = sampling_params.get("temperature", 1.0)
    top_p, min_p = sampling_params.get("top_p", 1.0), sampling_params.get("min_p", 0.0)
    top_k = sampling_params.get("top_k", -1)
    validate_sglang_score_centering_sampling(top_k, top_p, min_p, temperature=temperature)
    if top_k > 0:
        return "sampling_mask"
    if return_original_logprob:
        raise ValueError("Unset SGLANG_RETURN_ORIGINAL_LOGPROB to record temperature-scaled SGLang log-probs")
    return "logprob"


def _has_nonempty_flat_field(meta_info: Mapping[str, Any], name: str) -> bool:
    b64_value = meta_info.get(f"{name}_b64")
    if b64_value is not None:
        return isinstance(b64_value, str | bytes) and len(b64_value) > 0
    value = meta_info.get(name)
    if value is None or isinstance(value, str | bytes):
        return False
    return isinstance(value, Sequence | np.ndarray) and len(value) > 0


def has_complete_sglang_topk_records(
    meta_info: Mapping[str, Any],
    num_tokens: int,
    topk_mode: Literal["logprob", "sampling_mask"],
) -> bool:
    """Return whether an aborted SGLang response carries complete records for ``num_tokens`` tokens."""
    if num_tokens <= 0:
        return True
    if topk_mode == "sampling_mask":
        mask_key = "output_token_sampling_mask"
        logprobs_key = "output_token_sampling_logprobs"
        length_key = f"{mask_key}_length"
        is_flat = f"{mask_key}_flat" in meta_info or f"{mask_key}_flat_b64" in meta_info
        if (is_flat or length_key in meta_info) and meta_info.get(length_key) != num_tokens:
            return False
        if is_flat:
            return all(
                _has_nonempty_flat_field(meta_info, name)
                for name in (f"{mask_key}_flat", f"{mask_key}_row_lengths", f"{logprobs_key}_flat")
            )
        masks = meta_info.get(mask_key)
        lps = meta_info.get(logprobs_key)
        return (
            isinstance(masks, Sequence)
            and not isinstance(masks, str | bytes)
            and isinstance(lps, Sequence)
            and not isinstance(lps, str | bytes)
            and len(masks) == num_tokens
            and len(lps) == num_tokens
        )

    sampled = meta_info.get("output_token_logprobs")
    if not isinstance(sampled, Sequence) or isinstance(sampled, str | bytes) or len(sampled) != num_tokens:
        return False
    if "output_top_logprobs_shape" in meta_info:
        shape = meta_info.get("output_top_logprobs_shape")
        if (
            not isinstance(shape, Sequence)
            or isinstance(shape, str | bytes)
            or len(shape) != 2
            or shape[0] != num_tokens
        ):
            return False
        return all(
            _has_nonempty_flat_field(meta_info, name)
            for name in ("output_top_logprobs_idx_flat", "output_top_logprobs_val_flat")
        )
    top_rows = meta_info.get("output_top_logprobs")
    return isinstance(top_rows, Sequence) and not isinstance(top_rows, str | bytes) and len(top_rows) == num_tokens


def sglang_vocab_size(model_config: Any, tokenizer_manager: Any = None) -> int | None:
    """Get the sampler's vocabulary size. Tokenizer length can omit padded model IDs."""
    engine_config = getattr(tokenizer_manager, "model_config", None)
    hf_config = getattr(model_config, "hf_config", model_config)
    for config in (engine_config, getattr(hf_config, "text_config", None), hf_config):
        size = getattr(config, "vocab_size", None)
        if isinstance(size, int | np.integer) and not isinstance(size, bool) and size > 0:
            return int(size)
    return None


def _response_field(meta_info: Mapping[str, Any], name: str) -> Any:
    if name not in meta_info:
        raise ValueError(f"Missing SGLang response field {name}")
    return meta_info[name]


def _flat_response_array(meta_info: Mapping[str, Any], name: str, dtype: str) -> np.ndarray:
    b64_key = f"{name}_b64"
    if b64_key in meta_info:
        # SGLang sends float32 and int32 binary arrays in little-endian order.
        binary_dtype = np.dtype(dtype)
        if meta_info.get(f"{b64_key}_dtype", binary_dtype.name) != binary_dtype.name:
            raise ValueError(f"Invalid SGLang dtype for {b64_key}, expected {binary_dtype.name}")
        try:
            return np.frombuffer(base64.b64decode(meta_info[b64_key], validate=True), dtype=binary_dtype)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid SGLang base64 array in {b64_key}") from error
    values = np.asarray(_response_field(meta_info, name))
    if values.ndim != 1:
        raise ValueError(f"SGLang {name} must be flat")
    return values


def _topk_output(token_ids: Sequence[int], k: int, vocab_size: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if k <= 0 or (vocab_size is not None and k > vocab_size):
        raise ValueError("SGLang head size must be positive and no larger than the model vocabulary")
    return (
        np.empty((len(token_ids), k), dtype=np.int32),
        np.empty((len(token_ids), k), dtype=np.float32),
        np.empty(len(token_ids), dtype=np.bool_),
    )


def extract_sglang_topk_logprobs_with_coverage(
    meta_info: Mapping[str, Any],
    token_ids: Sequence[int],
    k: int,
    vocab_size: int | None = None,
    *,
    mass_atol: float = 1e-5,
) -> tuple[list[float], np.ndarray, np.ndarray, np.ndarray]:
    """Extract the sampled log-probs and ranked head of an untruncated SGLang response."""
    ids, logprobs, complete = _topk_output(token_ids, k, vocab_size)
    if len(token_ids) == 0:
        return [], ids, logprobs, complete

    sampled_ids = np.asarray(token_ids)
    validate_topk_token_ids(sampled_ids, vocab_size)
    sampled_entries = _response_field(meta_info, "output_token_logprobs")
    if len(sampled_entries) != len(token_ids):
        raise ValueError("SGLang sampled log-probs must align with generated token ids")
    sampled_values, reported_ids, _ = zip(*sampled_entries, strict=True)
    sampled = np.asarray(sampled_values)
    reported_ids = np.asarray(reported_ids)
    validate_topk_logprobs(sampled)
    validate_topk_token_ids(reported_ids, vocab_size)
    if not np.array_equal(reported_ids, sampled_ids) or not np.all(np.isfinite(sampled)):
        raise ValueError("SGLang sampled log-probs must be finite and align with generated token ids")

    if "output_top_logprobs_shape" in meta_info:
        if (
            tuple(meta_info["output_top_logprobs_shape"]) != ids.shape
            or _response_field(meta_info, "output_top_logprobs_null_prefix") != 0
        ):
            raise ValueError("SGLang output top log-probs must have shape (generated tokens, k) and no null prefix")
        head_ids = _flat_response_array(meta_info, "output_top_logprobs_idx_flat", "<i4").reshape(ids.shape)
        head_logprobs = _flat_response_array(meta_info, "output_top_logprobs_val_flat", "<f4").reshape(ids.shape)
    else:
        rows = _response_field(meta_info, "output_top_logprobs")
        if len(rows) != len(token_ids) or any(row is None or len(row) != k for row in rows):
            raise ValueError("SGLang output top log-probs must have shape (generated tokens, k)")
        head_logprobs, head_ids, _ = zip(*(zip(*row, strict=True) for row in rows), strict=True)
        head_ids, head_logprobs = np.asarray(head_ids), np.asarray(head_logprobs)

    validate_topk_token_ids(head_ids, vocab_size)
    validate_topk_logprobs(head_logprobs)
    validate_ranked_topk_rows(head_ids, head_logprobs, rank_atol=1e-6)
    mass = np.exp(head_logprobs, dtype=np.float32).sum(axis=-1)
    if not np.all(np.isfinite(head_logprobs).any(axis=-1)):
        raise ValueError("SGLang head must have at least one finite log-prob")
    validate_topk_head_mass(mass, mass_atol=mass_atol, label="SGLang head")
    validate_topk_sampled_logprobs(head_ids, head_logprobs, sampled_ids, sampled, atol=1e-5, rtol=0)
    # SGLang clamps -inf masked logits to finfo(dtype).min (<= -65504), which stays finite
    # and would falsely mark excluded tokens in-support if certified complete.
    has_clamped = np.isfinite(head_logprobs) & (head_logprobs <= -65504.0)
    complete[:] = (k == vocab_size) & ~has_clamped.any(axis=-1)
    if np.any(complete):
        validate_complete_topk_head(
            head_ids[complete], head_logprobs[complete], sampled_ids[complete], mass[complete], mass_atol=mass_atol
        )
    ids[:] = head_ids
    logprobs[:] = head_logprobs
    return sampled.astype(float, copy=False).tolist(), ids, logprobs, complete


def extract_sglang_sampling_mask_with_coverage(
    meta_info: Mapping[str, Any], token_ids: Sequence[int], k: int, vocab_size: int | None = None
) -> tuple[list[float], np.ndarray, np.ndarray, np.ndarray]:
    """Extract the head and sampled log-probs from the same full, normalized sampling support."""
    ids, logprobs, complete = _topk_output(token_ids, k, vocab_size)
    if len(token_ids) == 0:
        return [], ids, logprobs, complete
    sampled_ids = np.asarray(token_ids)
    validate_topk_token_ids(sampled_ids, vocab_size)

    mask_key = "output_token_sampling_mask"
    logprobs_key = "output_token_sampling_logprobs"
    length_key = f"{mask_key}_length"
    flat_length_error = "SGLang flat sampling mask lengths must align with generated tokens and support entries"
    if f"{mask_key}_flat" in meta_info or f"{mask_key}_flat_b64" in meta_info:
        lengths = _flat_response_array(meta_info, f"{mask_key}_row_lengths", "<i4")
        flat_ids = _flat_response_array(meta_info, f"{mask_key}_flat", "<i4")
        flat_logprobs = _flat_response_array(meta_info, f"{logprobs_key}_flat", "<f4")
        if (
            _response_field(meta_info, length_key) != len(token_ids)
            or len(lengths) != len(token_ids)
            or lengths.dtype.kind not in "iu"
            or np.any(lengths <= 0)
            or np.any(lengths > len(flat_ids))
            or len(flat_ids) != len(flat_logprobs)
        ):
            raise ValueError(flat_length_error)
        lengths = lengths.astype(np.int64, copy=False)
    else:
        id_rows = _response_field(meta_info, mask_key)
        logprob_rows = _response_field(meta_info, logprobs_key)
        if (
            meta_info.get(length_key, len(token_ids)) != len(token_ids)
            or len(id_rows) != len(token_ids)
            or len(logprob_rows) != len(token_ids)
        ):
            raise ValueError("SGLang sampling mask row counts must match the number of generated tokens")
        lengths = np.empty(len(token_ids), dtype=np.int64)
        ids_by_row, logprobs_by_row = [], []
        for t, (row_ids, row_logprobs) in enumerate(zip(id_rows, logprob_rows, strict=True)):
            row_error = f"SGLang sampling mask row {t} must have one log-prob for each support token"
            try:
                row_ids, row_logprobs = np.asarray(row_ids), np.asarray(row_logprobs)
            except (TypeError, ValueError) as error:
                raise ValueError(row_error) from error
            if row_ids.ndim != 1 or row_ids.size == 0 or row_ids.shape != row_logprobs.shape:
                raise ValueError(row_error)
            # Check kinds before concatenation can promote a malformed row to a numeric dtype.
            if row_ids.dtype.kind not in "iu":
                raise ValueError("sampler top-k ids must be nonnegative int32 integers")
            if row_logprobs.dtype.kind not in "fiu":
                raise ValueError("sampler top-k log-probs must be nonpositive and finite or -inf")
            lengths[t] = row_ids.size
            ids_by_row.append(row_ids)
            logprobs_by_row.append(row_logprobs)
        # A uniform integer dtype keeps mixed unsigned and signed rows integral. Unsigned values
        # above int64 max become negative and fail the same int32-range validation.
        flat_ids = np.concatenate(ids_by_row, dtype=np.int64)
        flat_logprobs = np.concatenate(logprobs_by_row)

    ends = np.cumsum(lengths, dtype=np.int64)
    if ends[-1] != len(flat_ids) or np.any(ends <= 0):
        raise ValueError(flat_length_error)
    starts = ends - lengths

    validate_topk_token_ids(flat_ids, vocab_size)
    validate_topk_logprobs(flat_logprobs)
    ascending = flat_logprobs[:-1] + 1e-6 < flat_logprobs[1:]
    ascending[ends[:-1] - 1] = False
    if np.any(ascending):
        raise ValueError("sampler top-k log-probs must be ordered by rank")

    row_idx = np.repeat(np.arange(len(token_ids)), lengths)
    order = np.lexsort((flat_ids, row_idx))
    sorted_ids, sorted_rows = flat_ids[order], row_idx[order]
    if np.any((sorted_rows[:-1] == sorted_rows[1:]) & (sorted_ids[:-1] == sorted_ids[1:])):
        raise ValueError("sampler top-k ids must be unique within each row")

    zero_probabilities = np.isneginf(flat_logprobs)
    if np.any(zero_probabilities):
        t = row_idx[zero_probabilities.argmax()]
        raise ValueError(f"SGLang sampling mask row {t} must contain only positive-probability support tokens")
    support_mass_atol = 1e-4
    weights = np.exp(flat_logprobs, dtype=np.float32)
    support_mass = np.add.reduceat(weights, starts)
    validate_topk_unit_mass(support_mass, mass_atol=support_mass_atol, label="SGLang sampling mask support")

    pos_in_row = np.arange(len(flat_ids)) - starts[row_idx]
    head = pos_in_row < k
    head_rows, head_cols = row_idx[head], pos_in_row[head]
    head_mass = np.bincount(head_rows, weights=weights[head], minlength=len(token_ids))
    validate_topk_head_mass(head_mass, mass_atol=support_mass_atol, label="SGLang sampling mask head")

    matches = flat_ids == sampled_ids[row_idx]
    missing = np.bincount(row_idx[matches], minlength=len(token_ids)) == 0
    if np.any(missing):
        t = missing.argmax()
        raise ValueError(f"SGLang sampled token {sampled_ids[t]} is missing from the sampling mask support at row {t}")
    sampled = flat_logprobs[matches].astype(float, copy=False).tolist()

    complete[:] = lengths <= k
    logprobs.fill(-np.inf)
    ids[head_rows, head_cols] = flat_ids[head]
    logprobs[head_rows, head_cols] = flat_logprobs[head]
    for t in np.flatnonzero(lengths < k):
        width = lengths[t]
        row_ids = flat_ids[starts[t] : ends[t]]
        available = np.ones(k, dtype=np.bool_)
        available[row_ids[row_ids < k]] = False
        ids[t, width:] = np.flatnonzero(available)[: k - width]
    return sampled, ids, logprobs, complete


def build_sglang_image_payload(processor, images, prompt_ids, mm_processor_kwargs):
    """Apply the trajectory's processor options and send SGLang the resulting image features."""
    # Only vision features and their span widths are needed. Never re-tokenize the rollout text.
    image_token_id = get_processor_token_id(processor, "image")
    image_token = getattr(processor, "image_token", None)
    if image_token_id is None or image_token is None:
        raise ValueError(f"Cannot align custom image features for {type(processor).__name__}: missing image token")
    image_prompt = " ".join([image_token] * len(images))
    processed = build_multimodal_processor_inputs(
        processor, text=[image_prompt], images=images, mm_processor_kwargs=mm_processor_kwargs
    )

    def span_lengths(ids):
        return [len(list(run)) for token, run in groupby(ids) if token == image_token_id]

    expected = span_lengths(prompt_ids)
    actual = span_lengths(normalize_token_ids(processed["input_ids"]))
    if actual != expected or len(actual) != len(images):
        raise ValueError(f"SGLang image feature spans {actual} do not match trajectory spans {expected}")
    features = {k: processed[k] for k in processor.image_processor.model_input_names if k in processed}
    return [{"format": "processor_output", **features}]


def get_deepseek_v4_fusion_groups(hf_config) -> tuple[tuple[str, ...], ...]:
    model_type = getattr(hf_config, "model_type", None)
    if model_type not in {"deepseek_v4", "deepseek_v41"}:
        return ()
    text_config = getattr(hf_config, "text_config", None) or hf_config
    ratios = getattr(text_config, "compress_ratios", None)
    if model_type != "deepseek_v41" or ratios is None:
        return DEEPSEEK_V4_FUSION_GROUPS

    # V4.1's ratio-1 compressor has only wkv; staging it for a nonexistent
    # wgate would prevent the full base stream from completing.
    groups = [group for group in DEEPSEEK_V4_FUSION_GROUPS if ".compressor." not in group[0]]
    kv_sources = set(getattr(text_config, "kv_source_layer_ids", ()))
    depth = getattr(text_config, "num_hidden_layers", len(ratios))
    for layer, ratio in enumerate(ratios[:depth]):
        compressors = []
        if ratio in (4, 128) or (ratio == 2 and layer in kv_sources):
            compressors.append("compressor")
        if ratio == 4:
            compressors.append("indexer.compressor")
        for attention in ("self_attn", "attn"):
            for compressor in compressors:
                groups.append(
                    tuple(f"layers.{layer}.{attention}.{compressor}.{member}.weight" for member in ("wkv", "wgate"))
                )
    return tuple(groups)


def _fusion_key(name: str, dtype: torch.dtype, groups: tuple[tuple[str, ...], ...]):
    matches = [
        (index, suffix, len(group)) for index, group in enumerate(groups) for suffix in group if name.endswith(suffix)
    ]
    if len(matches) > 1:
        raise ValueError(f"{name!r} matches multiple fusion groups: {matches}")
    if not matches:
        return None
    index, suffix, size = matches[0]
    # Bridge can stream native FP8 through either loader. Only quantized wo_a
    # weights have a scale companion; floating-point base weights load directly.
    if suffix.endswith(".wo_a.weight") and dtype in (torch.bfloat16, torch.float16, torch.float32):
        return None
    return name[: -len(suffix)], index, size


def normalize_peft_config_for_sglang(peft_config: dict) -> dict:
    """Normalize an engine's adapter config (enums to strings) for SGLang's adapter loader."""
    normalized = dict(peft_config)
    for key in ("task_type", "peft_type"):
        if key in normalized:
            normalized[key] = getattr(normalized[key], "value", normalized[key])
    if "peft_type" not in normalized:
        raise ValueError(
            "adapter config has no 'peft_type', which SGLang's adapter loader requires. See "
            "BaseEngine.get_per_tensor_param for the keys. Keys present: " + ", ".join(sorted(normalized))
        )
    # A bare string must stay one: list() would tear "all-linear" into characters.
    target_modules = normalized["target_modules"]
    normalized["target_modules"] = target_modules if isinstance(target_modules, str) else list(target_modules)
    return normalized


def normalize_lora_weight_name_for_sglang(name: str, model_type: str | None) -> str:
    """Map DeepSeek-V4.1 checkpoint adapter names to SGLang's module names."""
    if model_type != "deepseek_v41":
        return name
    name = name.replace(".attn.", ".self_attn.").replace(".ffn.", ".mlp.")
    for source, target in (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")):
        name = name.replace(f".{source}.lora_", f".{target}.lora_")
    return name


def lora_rank_of(model_config) -> int:
    """The LoRA rank, from whichever block carries it: megatron sets ``model.lora.rank``, fsdp
    the flat ``model.lora_rank``."""
    return max(int(getattr(model_config, "lora_rank", 0) or 0), int(model_config.lora.get("rank", 0) or 0))


def lora_served_as_adapter(model_config) -> bool:
    """Whether SGLang should serve LoRA as a hot-swappable adapter.

    ``HFModelConfig`` carries two LoRA config blocks that are never synced: megatron
    runs set ``model.lora.rank`` (dict) while fsdp runs set the flat ``model.lora_rank``,
    so both must be checked to detect that LoRA is enabled at all.

    With ``model.lora.merge=True`` the trainer merges the adapter into the base weights
    and pushes a full HF-keyed weight update (``peft_config=None``), so no adapter is ever
    loaded into SGLang: the engine must not be launched with ``enable_lora`` and requests
    must not carry a ``lora_path``.
    """
    lora_enabled = lora_rank_of(model_config) > 0
    return lora_enabled and not model_config.lora.get("merge", False)


def lora_base_kept_on_sleep(model_config) -> bool:
    """Whether sleep keeps the base weights on GPU and releases only the kv_cache.

    True in adapter mode (see :func:`lora_served_as_adapter`), where the trainer pushes only
    the adapter after the first sync. With ``model.lora.resync_base=True`` the trainer re-syncs
    the base before the adapter on every update, so sleep releases the weights too.
    """
    return lora_served_as_adapter(model_config) and not model_config.lora.get("resync_base", False)


def sglang_lora_target_modules(target_modules: Any, *, override: list[str] | None = None) -> list[str]:
    """Use the rollout's explicit targets, or translate the training model's targets for SGLang."""
    if override is not None:
        return override
    if target_modules == "all-linear":
        return ["all"]
    if isinstance(target_modules, str):
        raise ValueError(
            f"SGLang cannot serve a regex `target_modules` ({target_modules!r}); PEFT matches it "
            f"against the whole parameter key. Use `all-linear`, or list the module names."
        )
    return list(target_modules)


def default_stop_token_ids(model_config: Any) -> tuple[int, ...]:
    """Collect default EOS token IDs from ``HFModelConfig`` for SGLang rollout.

    ``SGLangHttpServer`` defaults to ``skip_tokenizer_init=True``, so SGLang's scheduler runs
    with ``tokenizer=None`` and reads ``hf_eos_token_id`` only from top-level ``config.json``
    and ``generation_config.json`` on disk. Collecting from ``model_config`` preserves
    ``tokenizer.eos_token_id``, nested VLM ``text_config.eos_token_id``, and in-memory
    ``model.override_config`` / ``tokenizer_path`` / ``hf_config_path`` overrides.
    """
    hf_config = getattr(model_config, "hf_config", None)
    sources = (
        getattr(hf_config, "eos_token_id", None),
        getattr(getattr(hf_config, "text_config", None), "eos_token_id", None),
        getattr(getattr(model_config, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model_config, "tokenizer", None), "eos_token_id", None),
    )
    stop_ids: list[int] = []
    for src in sources:
        if src is None or isinstance(src, bool):
            continue
        items = (src,) if isinstance(src, int | np.integer) else src
        for item in items:
            if isinstance(item, int | np.integer) and not isinstance(item, bool):
                token_id = int(item)
                if token_id not in stop_ids:
                    stop_ids.append(token_id)
    return tuple(stop_ids)


def broadcast_pyobj(
    data: list[Any],
    rank: int,
    dist_group: Optional[torch.distributed.ProcessGroup] = None,
    src: int = 0,
    force_cpu_device: bool = False,
):
    """from https://github.com/sgl-project/sglang/blob/844e2f227ab0cce6ef818a719170ce37b9eb1e1b/python/sglang/srt/utils.py#L905

    Broadcast inputs from src rank to all other ranks with torch.dist backend.
    The `rank` here refer to the source rank on global process group (regardless
    of dist_group argument).
    """
    device = torch.device(get_device_name() if not force_cpu_device else "cpu")

    if rank == src:
        if len(data) == 0:
            tensor_size = torch.tensor([0], dtype=torch.long, device=device)
            dist.broadcast(tensor_size, src=src, group=dist_group)
        else:
            serialized_data = pickle.dumps(data)
            size = len(serialized_data)

            tensor_data = torch.ByteTensor(np.frombuffer(serialized_data, dtype=np.uint8)).to(device)
            tensor_size = torch.tensor([size], dtype=torch.long, device=device)

            dist.broadcast(tensor_size, src=src, group=dist_group)
            dist.broadcast(tensor_data, src=src, group=dist_group)
        return data
    else:
        tensor_size = torch.tensor([0], dtype=torch.long, device=device)
        dist.broadcast(tensor_size, src=src, group=dist_group)
        size = tensor_size.item()

        if size == 0:
            return []

        tensor_data = torch.empty(size, dtype=torch.uint8, device=device)
        dist.broadcast(tensor_data, src=src, group=dist_group)

        serialized_data = bytes(tensor_data.cpu().numpy())
        data = pickle.loads(serialized_data)
        return data


def _compact_for_bucket(tensor: torch.Tensor) -> torch.Tensor:
    """Return a tensor safe to retain in a weight-sync bucket without pinning extra memory.

    ``get_named_tensor_buckets`` keeps every tensor alive until its bucket is flushed. A tensor
    that is a *view* into a larger backing buffer would therefore keep that whole buffer resident
    (and ship the whole buffer downstream), so such views must be compacted with ``clone()``.

    However the weights synced here come from ``DTensor.full_tensor()`` (a fresh all-gather) and
    already own tight, contiguous storage. Cloning those allocates a second full-size buffer and
    transiently doubles the tensor's footprint -- which OOMs on multi-GiB fused MoE weights
    (e.g. ``[num_experts, ...]`` ``gate_up_proj``/``qkv``) while the actor params and rollout
    weights are both already resident. Skip the clone when the tensor already owns its storage.
    """
    return tensor.clone() if tensor._base is not None else tensor


async def get_named_tensor_buckets(
    iterable: Iterator[tuple[str, torch.Tensor]],
    bucket_bytes: int,
    fusion_groups: tuple[tuple[str, ...], ...] = (),
) -> Iterator[list[tuple[str, torch.Tensor]]]:
    """
    Group tensors into buckets based on a specified size in megabytes.

    Args:
        iterable: An iterator of tuples containing tensor names and tensors.
        bucket_bytes: The maximum size of each bucket in bytes.

    Yields:
        Lists of tuples, where each tuple contains a tensor name and its corresponding tensor.

    Example:
        >>> tensors = [('tensor1', torch.randn(1000, 1000)), ('tensor2', torch.randn(2000, 2000))]
        >>> for bucket in get_named_tensor_buckets(tensors, bucket_size_mb=10):
        ...     print(bucket)
        [('tensor1', tensor(...)), ('tensor2', tensor(...))]

    """
    if bucket_bytes <= 0:
        raise ValueError(f"bucket_bytes must be greater than 0, got {bucket_bytes}")

    current_bucket = []
    current_size = 0
    # Members of a fused destination param (SGLang's DSv4 wqkv_a / wkv_gate) are
    # held here until the group is whole, then placed in one bucket: that loader
    # cats both halves inside a single load_weights call and asserts its cache
    # empty on return, so a bucket boundary between them makes it fire. A full
    # sync contains every member by construction, so this only ever delays a
    # tensor by its sibling -- nothing is dropped.
    staged: dict = {}

    def _place(entries):
        """Put an indivisible run of entries in a bucket, cutting before it if
        it would not fit rather than partway through."""
        nonlocal current_bucket, current_size
        total = sum(sz for _, _, sz in entries)
        if current_bucket and current_size + total > bucket_bytes:
            out, current_bucket, current_size = current_bucket, [], 0
            return out, entries
        return None, entries

    async for name, tensor in ensure_async_iterator(iterable):
        tensor_size = tensor.element_size() * tensor.numel()
        match = _fusion_key(name, tensor.dtype, fusion_groups)
        if match is not None:
            prefix, group_index, expected_size = match
            key = (prefix, group_index)
            slot = staged.setdefault(key, [])
            slot.append((name, _compact_for_bucket(tensor), tensor_size))
            if len(slot) < expected_size:
                continue
            entries = staged.pop(key)
        else:
            entries = [(name, _compact_for_bucket(tensor), tensor_size)]

        flushed, entries = _place(entries)
        if flushed:
            yield flushed
        for n, t, sz in entries:
            current_bucket.append((n, t))
            current_size += sz

    if staged:
        raise ValueError(f"fused parameter groups never completed in this sync: {sorted(staged)}")
    if current_bucket:
        yield current_bucket
