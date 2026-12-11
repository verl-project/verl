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

import argparse
import copy
import fnmatch
import json
import os
import re
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from accelerate import init_empty_weights
from safetensors.torch import save
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForTokenClassification,
    GenerationConfig,
)
from transformers.dynamic_module_utils import custom_object_save

from verl.utils import hf_processor, hf_tokenizer
from verl.utils.tensor.model import copy_generation_config

from .output_validation import validate_hf_model_output

EXPORT_DTYPES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def resolve_export_dtype(dtype: str | torch.dtype | None) -> torch.dtype:
    """Normalize a CLI/config export dtype selector into a ``torch.dtype``."""
    if dtype is None:
        return torch.bfloat16
    if isinstance(dtype, torch.dtype):
        if dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(f"Unsupported export dtype {dtype}; expected bfloat16, float16, or float32")
        return dtype
    key = str(dtype).strip().lower()
    if key not in EXPORT_DTYPES:
        raise ValueError(f"Unsupported export dtype {dtype!r}; choose from {sorted(EXPORT_DTYPES)}")
    return EXPORT_DTYPES[key]


def _set_hf_config_dtype(model_config, export_dtype: torch.dtype):
    """Return a deep-copied HF config recording ``export_dtype`` across root and sub-configs."""
    updated = copy.deepcopy(model_config)
    sub_keys = getattr(updated, "sub_configs", None) or ()
    for cfg in (updated, *(getattr(updated, k, None) for k in sub_keys)):
        if cfg is not None:
            cfg.dtype = export_dtype
    return updated


_SHARDED_SAFETENSORS_RE = re.compile(r"model-\d{5}-of-\d{5}\.safetensors")
_REMOTE_WEIGHT_DELETE_PATTERNS: tuple[str, ...] = (
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*-of-*.safetensors",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    "pytorch_model-*-of-*.bin",
)


def collect_dtype_preserved_names(
    model: torch.nn.Module,
    *,
    export_dtype: Optional[torch.dtype] = None,
    canonical_hf_keys: bool = True,
) -> set[str]:
    """Collect parameter and buffer names that must keep their stored dtype (e.g. FP32) during export."""
    preserved = {name for name, _ in model.named_buffers()}
    if export_dtype is not None:
        preserved.update(name for name, p in model.named_parameters() if p.dtype != export_dtype)
        get_dtype_plan = getattr(model, "_get_dtype_plan", None)
        if callable(get_dtype_plan):
            dtype_plan = get_dtype_plan(export_dtype) or {}
            keep_patterns = [pat for pat, dt in dtype_plan.items() if dt != export_dtype]
            if keep_patterns:
                try:
                    from transformers.core_model_loading import build_glob_alternation

                    keep_re, _, _ = build_glob_alternation(keep_patterns)
                    preserved.update(name for name, _ in model.named_parameters() if keep_re.search(name))
                except ImportError:
                    preserved.update(
                        name for name, _ in model.named_parameters() if any(pat in name for pat in keep_patterns)
                    )

    get_ignored_modules = getattr(model, "get_ignore_modules_in_mixed_precision", None)
    ignored_classes = get_ignored_modules() if callable(get_ignored_modules) else None
    if ignored_classes:
        if isinstance(ignored_classes, list):
            ignored_classes = tuple(ignored_classes)
        for module_name, module in model.named_modules():
            if isinstance(module, ignored_classes):
                prefix = f"{module_name}." if module_name else ""
                preserved.update(f"{prefix}{name}" for name, _ in module.named_parameters())

    strict_fp32_patterns: set[str] = set()
    for _, module in model.named_modules():
        keep_strict = getattr(module, "_keep_in_fp32_modules_strict", None)
        if keep_strict:
            strict_fp32_patterns.update(str(p) for p in keep_strict if p)
    if strict_fp32_patterns:
        strict_re = re.compile(
            "|".join(
                r"(?:^|\.)" + re.escape(pat).replace(r"\*", ".*") + r"(?:\.|$)" for pat in sorted(strict_fp32_patterns)
            )
        )
        for param_name, _ in model.named_parameters(remove_duplicate=False):
            if strict_re.search(param_name):
                preserved.add(param_name)

    if canonical_hf_keys and preserved:
        from .fsdp_model_merger import _map_internal_keys_to_hf

        preserved = _map_internal_keys_to_hf(model, preserved)
    return preserved


class SafetensorsShardWriter:
    """Write tensors into ``model-XXXXX-of-YYYYY.safetensors`` shards plus the index file.

    Each shard is saved in the background so disk writes overlap with merging; at most one save is in flight,
    which bounds host memory to about two shards.
    """

    def __init__(self, target_dir: str, max_shard_bytes: int = 5 * 1024**3):
        self.target_dir = str(target_dir)
        self.max_shard_bytes = max_shard_bytes
        self.shard: dict[str, torch.Tensor] = {}
        self._shard_storage_ptrs: set[int] = set()
        self.shard_bytes = 0
        self.total_size = 0
        self.tmp_shards: list[tuple[str, list[str]]] = []
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending: Optional[Future] = None
        self._closed = False
        self._weight_map: dict[str, str] = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self._abort()
            return False
        if not self._closed:
            self.close()
        return False

    def _abort(self) -> None:
        self.shard.clear()
        self._shard_storage_ptrs.clear()
        self.shard_bytes = 0
        self.executor.shutdown(wait=True)
        for tmp_path, _ in self.tmp_shards:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass
        self._closed = True

    def add(self, name: str, tensor: torch.Tensor):
        nbytes = tensor.numel() * tensor.element_size()
        if self.shard and self.shard_bytes + nbytes > self.max_shard_bytes:
            self._flush()
        cpu_tensor = tensor.detach().contiguous().cpu()
        if cpu_tensor.numel() > 0:
            storage_ptr = cpu_tensor.untyped_storage().data_ptr()
            if storage_ptr in self._shard_storage_ptrs:
                cpu_tensor = cpu_tensor.clone()
                storage_ptr = cpu_tensor.untyped_storage().data_ptr()
            self._shard_storage_ptrs.add(storage_ptr)
        self.shard[name] = cpu_tensor
        self.shard_bytes += nbytes
        self.total_size += nbytes

    @staticmethod
    def _save(shard: dict[str, torch.Tensor], path: str):
        # Serialize in memory and write sequentially: save_file seeks, which FUSE mounts like HDFS reject.
        data = save(shard, metadata={"format": "pt"})
        with open(path, "wb") as f:
            f.write(data)

    def _flush(self):
        if self.pending is not None:
            self.pending.result()
        tmp_path = os.path.join(self.target_dir, f"model-{len(self.tmp_shards) + 1:05d}.safetensors.tmp")
        self.tmp_shards.append((tmp_path, list(self.shard)))
        self.pending = self.executor.submit(self._save, self.shard, tmp_path)
        self.shard, self.shard_bytes = {}, 0
        self._shard_storage_ptrs = set()

    def close(self) -> dict[str, str]:
        if self._closed:
            return self._weight_map
        try:
            if self.shard:
                self._flush()
            if self.pending is not None:
                self.pending.result()
        except BaseException:
            self._abort()
            raise
        self.executor.shutdown(wait=True)

        weight_map = {}
        for i, (tmp_path, names) in enumerate(self.tmp_shards, start=1):
            file_name = f"model-{i:05d}-of-{len(self.tmp_shards):05d}.safetensors"
            os.replace(tmp_path, os.path.join(self.target_dir, file_name))
            weight_map.update(dict.fromkeys(names, file_name))
        if weight_map:
            with open(os.path.join(self.target_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump({"metadata": {"total_size": self.total_size}, "weight_map": weight_map}, f, indent=2)
            active_shards = set(weight_map.values())
            for entry in os.listdir(self.target_dir):
                full_path = os.path.join(self.target_dir, entry)
                if not os.path.isfile(full_path):
                    continue
                is_stale = (
                    entry in {"model.safetensors", "pytorch_model.bin", "pytorch_model.bin.index.json"}
                    or fnmatch.fnmatch(entry, "pytorch_model-*-of-*.bin")
                    or (_SHARDED_SAFETENSORS_RE.fullmatch(entry) is not None and entry not in active_shards)
                )
                if is_stale:
                    os.unlink(full_path)
        self._weight_map = weight_map
        self._closed = True
        return weight_map


def drop_tied_target_keys(state_dict, model, model_config) -> None:
    """Drop tied alias keys (e.g. ``lm_head.weight``) from ``state_dict``.

    FSDP gather and the model merger materialise one independent CPU tensor
    per state_dict key, which defeats ``save_pretrained``'s storage-pointer-
    based dedup. When both keys end up in safetensors, ``transformers>=5``
    silently refuses to re-tie on reload. Detects aliases by ``Parameter``
    identity after ``tie_weights()``.

    Only drops the alias when the canonical name has been confirmed to exist
    in ``state_dict``; otherwise the alias is promoted to canonical so we
    never accidentally remove every entry for a tied parameter.
    """
    if not getattr(model_config, "tie_word_embeddings", False):
        return
    model.tie_weights()
    canonical_by_id: dict[int, str] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        pid = id(param)
        if pid not in canonical_by_id:
            canonical_by_id[pid] = name
            continue
        if canonical_by_id[pid] in state_dict:
            state_dict.pop(name, None)
        else:
            # Canonical name absent: promote the alias instead of erasing it.
            canonical_by_id[pid] = name


def parse_args(argv: Optional[list[str]] = None):
    parser = argparse.ArgumentParser(description="verl model merger")
    subparsers = parser.add_subparsers(dest="operation", required=True, help="Specify 'merge' or 'test' operation.")

    base_op_parser = argparse.ArgumentParser(add_help=False)
    base_op_parser.add_argument(
        "--backend",
        type=str,
        required=True,
        choices=["fsdp", "megatron", "veomni", "hf"],
        help="The backend of the model ('hf' reads an existing HuggingFace checkpoint directory directly)",
    )
    base_op_parser.add_argument("--local_dir", type=str, default=None, help="Path to the saved model checkpoints.")
    base_op_parser.add_argument(
        "--base_model_path",
        type=str,
        default=None,
        help="Path to the HuggingFace model the training started from. Required by the veomni backend for models "
        "exported in their original quantized layout (DeepSeek-V4).",
    )
    base_op_parser.add_argument(
        "--dtype",
        dest="export_dtype",
        type=str,
        default="bf16",
        choices=sorted(EXPORT_DTYPES),
        help="Floating-point precision for exported HuggingFace weights (default: bf16; set fp32 to preserve "
        "lossless FP32 master weights from training checkpoints).",
    )
    base_op_parser.add_argument(
        "--tie-word-embedding",
        action="store_true",
        help="Whether to tie word embedding weights (currently only Megatron supported)",
    )
    base_op_parser.add_argument("--trust-remote-code", action="store_true", help="Whether to trust remote code")
    base_op_parser.add_argument(
        "--is-value-model",
        action="store_true",
        help="Whether the model is a value model (currently only Megatron supported)",
    )
    base_op_parser.add_argument(
        "--use_cpu_initialization",
        action="store_true",
        help="Whether to use CPU initialization for the model. This is useful for large models that cannot "
        "fit into GPU memory during initialization.",
    )

    merge_parser = subparsers.add_parser("merge", parents=[base_op_parser], help="Merge model checkpoints and save.")
    merge_parser.add_argument(
        "--target_dir", default="tmp", type=str, help="Directory to save the merged huggingface model"
    )
    merge_parser.add_argument(
        "--hf_upload_path", default=None, type=str, help="Hugging Face repository ID to upload the model"
    )
    merge_parser.add_argument(
        "--private", action="store_true", help="Whether to upload the model to a private Hugging Face repository"
    )
    merge_parser.add_argument(
        "--quant-linear",
        dest="quant_linear",
        default=None,
        type=str,
        help="Directly quantize dense linear layers from FP32 master weights (e.g. FP8_BLOCK, MXFP8).",
    )
    merge_parser.add_argument(
        "--quant-moe",
        dest="quant_moe",
        default=None,
        type=str,
        help="Directly quantize routed MoE experts from FP32 master weights (e.g. FP8_BLOCK, MXFP8, MXFP4, NVFP4).",
    )
    merge_parser.add_argument(
        "--quant-moe-activation",
        dest="quant_moe_activation",
        default=None,
        type=str,
        help="Optional routed-expert activation scheme override (e.g. nvfp4_per_token).",
    )
    merge_parser.add_argument(
        "--quant-ignore",
        dest="quant_ignore",
        default=[],
        nargs="*",
        action="extend",
        type=str,
        help="Extra module names or 're:<regex>' patterns kept in --dtype during offline quantization.",
    )
    merge_parser.add_argument(
        "--quant-config-file",
        dest="quant_config_file",
        default=None,
        type=str,
        help="Path to a compressed-tensors quantization_config JSON for offline quantization.",
    )
    merge_parser.add_argument(
        "--target-engine",
        dest="target_engine",
        default="vllm",
        choices=["vllm", "sglang"],
        type=str,
        help="Target inference engine wire format when --quant-* is enabled (default: vllm).",
    )

    test_parser = subparsers.add_parser(
        "test", parents=[base_op_parser], help="Test merged model against a reference Hugging Face model"
    )
    test_parser.add_argument(
        "--test_hf_dir", type=str, required=True, help="Path to the reference Hugging Face model directory for testing"
    )

    args = parser.parse_args(argv)
    return args


@dataclass
class ModelMergerConfig:
    """Configuration for model merger operations.

    Args:
        operation (str): Operation type - 'merge' or 'test'.
        backend (str): Backend type for the model ('fsdp', 'megatron' or 'veomni').
        target_dir (Optional[str]): Directory to save the merged huggingface model. Defaults to "tmp".
        hf_upload_path (Optional[str]): Hugging Face repository ID to upload the model. Defaults to None.
        private (bool): Whether to upload the model to a private Hugging Face repository. Defaults to False.
        test_hf_dir (Optional[str]): Path to the reference Hugging Face model directory for testing. Defaults to None.
        tie_word_embedding (bool): Whether to tie word embedding weights (currently only Megatron
            supported). Defaults to False.
        trust_remote_code (bool): Whether to trust remote code. Defaults to False.
        is_value_model (bool): Whether the model is a value model (currently only Megatron
            supported). Defaults to False.
        local_dir (Optional[str]): Path to the saved model checkpoints. Defaults to None.
        hf_model_config_path (Optional[str]): Path to HuggingFace model configuration files. Defaults to None.
        hf_upload (bool): Whether to upload to HuggingFace (computed automatically). Not for initialization.
        use_cpu_initialization (bool): Whether to use CPU initialization for large models. Defaults to False.
        base_model_path (Optional[str]): Path to the HuggingFace model the training started from. Defaults to None.
        export_dtype (str): Floating-point precision for exported HuggingFace weights ('bf16', 'fp16', or 'fp32').
            Defaults to 'bf16'.
    """

    operation: str  # 'merge' or 'test'
    backend: str
    target_dir: Optional[str] = "tmp"
    hf_upload_path: Optional[str] = None
    private: bool = False
    test_hf_dir: Optional[str] = None
    tie_word_embedding: bool = False
    trust_remote_code: bool = False
    is_value_model: bool = False
    local_dir: Optional[str] = None
    hf_model_config_path: Optional[str] = None
    hf_upload: bool = field(init=False)
    use_cpu_initialization: bool = False
    base_model_path: Optional[str] = None
    export_dtype: str = "bf16"
    quant_linear: Optional[str] = None
    quant_moe: Optional[str] = None
    quant_moe_activation: Optional[str] = None
    quant_ignore: list[str] = field(default_factory=list)
    quant_config_file: Optional[str] = None
    target_engine: str = "vllm"

    def __post_init__(self):
        resolve_export_dtype(self.export_dtype)
        self.quant_ignore = list(self.quant_ignore or [])
        if self.target_engine not in ("vllm", "sglang"):
            raise ValueError(f"Unsupported target_engine={self.target_engine!r}; choose from ('vllm', 'sglang').")
        self.hf_upload = self.operation == "merge" and bool(self.hf_upload_path)
        if self.operation == "test":
            if self.has_quantization or self.quant_ignore or self.quant_moe_activation:
                raise ValueError("--quant-* options are only supported with the 'merge' operation.")
            self.target_dir = None
            self.hf_upload_path = None
            self.private = False
        else:
            if not self.has_quantization and (self.quant_ignore or self.quant_moe_activation):
                raise ValueError(
                    "--quant-ignore and --quant-moe-activation require at least one of "
                    "--quant-linear, --quant-moe, or --quant-config-file."
                )
            if self.target_dir is not None:
                target_resolved = _resolve_local_path_for_collision(self.target_dir)
                for field_name, src_path in (
                    ("local_dir", self.local_dir),
                    ("hf_model_config_path", self.hf_model_config_path),
                    ("base_model_path", self.base_model_path),
                ):
                    if src_path is None:
                        continue
                    src_resolved = _resolve_local_path_for_collision(src_path)
                    if src_path == self.target_dir or (target_resolved is not None and src_resolved == target_resolved):
                        raise ValueError(
                            f"target_dir ({self.target_dir!r}) must differ from {field_name} ({src_path!r})."
                        )

    @property
    def resolved_export_dtype(self) -> torch.dtype:
        return resolve_export_dtype(self.export_dtype)

    @property
    def has_quantization(self) -> bool:
        """Return True when one-step direct offline quantization is enabled."""
        return bool(self.quant_linear or self.quant_moe or self.quant_config_file)


def _resolve_local_path_for_collision(path_str: str) -> Optional[Path]:
    if "://" in path_str:
        return None
    try:
        return Path(os.path.expanduser(path_str)).resolve()
    except OSError:
        return None


def _default_hf_model_config_path(backend: str, local_dir: str, base_model_path: Optional[str] = None) -> str:
    """Return the default path to HuggingFace config/tokenizer artifacts.

    - HF: ``<local_dir>`` directly.
    - FSDP / VeOmni: ``<local_dir>/huggingface`` (falling back to ``--base_model_path`` when absent).
    - Megatron (v2 layout): ``<local_dir>/model/huggingface`` (falling back to ``--base_model_path`` when absent).
    """
    if backend == "hf":
        return local_dir
    if backend == "megatron":
        candidate = os.path.join(local_dir, "model", "huggingface")
    else:
        candidate = os.path.join(local_dir, "huggingface")
    if base_model_path and not os.path.isdir(candidate):
        return base_model_path
    return candidate


def generate_config_from_args(args: argparse.Namespace) -> ModelMergerConfig:
    common_config_args = {
        "operation": args.operation,
        "backend": args.backend,
        "tie_word_embedding": args.tie_word_embedding,
        "trust_remote_code": args.trust_remote_code,
        "is_value_model": args.is_value_model,
        "local_dir": args.local_dir,
        "hf_model_config_path": _default_hf_model_config_path(args.backend, args.local_dir, args.base_model_path),
        "use_cpu_initialization": args.use_cpu_initialization,
        "base_model_path": args.base_model_path,
        "export_dtype": getattr(args, "export_dtype", "bf16"),
    }

    if args.operation == "merge":
        config = ModelMergerConfig(
            **common_config_args,
            target_dir=args.target_dir,
            hf_upload_path=args.hf_upload_path,
            private=args.private,
            test_hf_dir=None,
            quant_linear=getattr(args, "quant_linear", None),
            quant_moe=getattr(args, "quant_moe", None),
            quant_moe_activation=getattr(args, "quant_moe_activation", None),
            quant_ignore=list(getattr(args, "quant_ignore", None) or []),
            quant_config_file=getattr(args, "quant_config_file", None),
            target_engine=getattr(args, "target_engine", "vllm"),
        )
        os.makedirs(config.target_dir, exist_ok=True)
    elif args.operation == "test":
        config = ModelMergerConfig(
            **common_config_args,
            test_hf_dir=args.test_hf_dir,
            # the following args are not used by test operation
            target_dir=None,
            hf_upload_path=None,
            private=False,
        )
    else:
        raise NotImplementedError(f"Unknown operation: {args.operation}")
    return config


class BaseModelMerger(ABC):
    """
    Abstract base class for merging distributed model checkpoints into HuggingFace format.

    This class provides common functionality for converting model checkpoints from different
    distributed training backends (FSDP, Megatron) into standard HuggingFace format that
    can be easily loaded and used for inference or further training.

    The merger supports two main operations:
    - merge: Convert and save checkpoints to HuggingFace format
    - test: Validate merged checkpoints against a reference model

    Args:
        config (ModelMergerConfig): Configuration object containing paths, backend type,
            and operation parameters.

    Attributes:
        config (ModelMergerConfig): The configuration object passed during initialization.
        hf_model_config_path (str): Path to the HuggingFace model configuration files.
        model_config (PretrainedConfig): Loaded HuggingFace model configuration.
    """

    def __init__(self, config: ModelMergerConfig):
        self.config = config
        self.hf_model_config_path = config.hf_model_config_path
        self.model_config = AutoConfig.from_pretrained(
            self.hf_model_config_path, trust_remote_code=self.config.trust_remote_code
        )
        self._dtype_preserved_names: Optional[set[str]] = None

    @property
    def export_dtype(self) -> torch.dtype:
        return resolve_export_dtype(getattr(self.config, "export_dtype", "bf16"))

    def get_dtype_preserved_names(self) -> set[str]:
        """Return parameter/buffer names that must keep their stored dtype rather than narrowing to ``export_dtype``."""
        if self._dtype_preserved_names is not None:
            return set(self._dtype_preserved_names)
        try:
            auto_model_class = self.get_transformers_auto_model_class()
            with init_empty_weights():
                meta_model = auto_model_class.from_config(
                    copy.deepcopy(self.model_config),
                    torch_dtype=self.export_dtype,
                    trust_remote_code=self.config.trust_remote_code,
                )
        except Exception:
            self._dtype_preserved_names = set()
            return set()
        self._dtype_preserved_names = collect_dtype_preserved_names(
            meta_model,
            export_dtype=self.export_dtype,
            canonical_hf_keys=True,
        )
        return set(self._dtype_preserved_names)

    def iter_hf_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield full HuggingFace-keyed tensors prior to export-dtype narrowing."""
        raise NotImplementedError(f"{type(self).__name__} does not implement streaming iter_hf_tensors()")

    def get_transformers_auto_model_class(self):
        has_remote_code = (
            hasattr(self.model_config, "auto_map")
            and bool(self.model_config.auto_map)
            and any(
                val is not None and self.model_config.architectures[0] in val
                for val in self.model_config.auto_map.values()
            )
        )
        if has_remote_code:
            auto_class = next(
                k
                for k, v in self.model_config.auto_map.items()
                if k is not None and v is not None and self.model_config.architectures[0] in v
            )
            match auto_class:
                case "AutoModelForCausalLM":
                    return AutoModelForCausalLM
                case "AutoModelForTokenClassification":
                    return AutoModelForTokenClassification
                case "AutoModelForVision2Seq" | "AutoModelForImageTextToText":
                    return AutoModelForImageTextToText
                case _:
                    raise NotImplementedError(f"Unknown auto class {auto_class}")
        else:
            if "ForTokenClassification" in self.model_config.architectures[0]:
                return AutoModelForTokenClassification
            elif "ForCausalLM" in self.model_config.architectures[0]:
                return AutoModelForCausalLM
            elif "ForConditionalGeneration" in self.model_config.architectures[0]:
                return AutoModelForImageTextToText

            raise NotImplementedError(f"Unknown architecture {self.model_config.architectures}")

    def patch_model_generation_config(self, model):
        """
        The generation_config created from model config may be different to the pretrained model,
        this may lead to error when generating: https://github.com/verl-project/verl/issues/1246

        This function patch the generation_config created from model config to the pretrained model.
        """
        if model.can_generate():
            generation_config = self.load_generation_config()
            if generation_config is not None:
                model.generation_config = generation_config
        return model

    def load_generation_config(self, warn_if_missing: bool = True):
        """Load the generation config stored alongside the pretrained model config."""
        generation_config_path = os.path.join(self.hf_model_config_path, "generation_config.json")
        if not os.path.isfile(generation_config_path):
            if warn_if_missing:
                print(
                    f"Warning: Generation config file not found in {self.hf_model_config_path}, using a "
                    f"generation config created from the model config."
                )
            return None
        return GenerationConfig.from_pretrained(self.hf_model_config_path)

    def save_generation_config(self, target_dir):
        """Preserve the pretrained generation config in a merged model directory."""
        generation_config = self.load_generation_config(warn_if_missing=False)
        if generation_config is not None:
            try:
                generation_config.save_pretrained(target_dir)
            except ValueError:
                copy_generation_config(self.hf_model_config_path, target_dir)
        else:
            stale_config_path = os.path.join(target_dir, "generation_config.json")
            if os.path.isfile(stale_config_path):
                os.remove(stale_config_path)

    def _load_lora_train_meta(self) -> Optional[dict[str, object]]:
        if not self.config.local_dir:
            return None

        meta_path = os.path.join(self.config.local_dir, "lora_train_meta.json")
        if not os.path.exists(meta_path):
            return None

        try:
            with open(meta_path, encoding="utf-8") as f:
                lora_meta = json.load(f)
        except Exception as e:
            warnings.warn(f"Failed to read LoRA metadata from {meta_path}: {e}", stacklevel=2)
            return None

        result = {}
        if "r" in lora_meta:
            try:
                result["r"] = int(lora_meta["r"])
            except (TypeError, ValueError):
                warnings.warn(f"Invalid LoRA rank in {meta_path}: {lora_meta['r']}", stacklevel=2)

        if "lora_alpha" in lora_meta:
            try:
                result["lora_alpha"] = int(lora_meta["lora_alpha"])
            except (TypeError, ValueError):
                warnings.warn(f"Invalid lora_alpha in {meta_path}: {lora_meta['lora_alpha']}", stacklevel=2)

        if "task_type" in lora_meta:
            task_type = lora_meta["task_type"]
            if task_type is None:
                pass
            elif isinstance(task_type, str):
                result["task_type"] = task_type
            else:
                warnings.warn(f"Invalid task_type in {meta_path}: {task_type}", stacklevel=2)

        return result if len(result) > 0 else None

    def save_lora_adapter(self, state_dict: dict[str, torch.Tensor]):
        """
        Save lora adapter to safetensors.

        Returns:
            lora_path: str, the path to the lora adapter. None if no lora adapter found.

        Note:
            This function change the 'state_dict' in place.
        """
        lora_params_names = [name for name in state_dict.keys() if "lora_" in name]

        if len(lora_params_names) == 0:
            return None

        from typing import OrderedDict

        import peft
        from safetensors.torch import save_file

        lora_params = OrderedDict()
        target_modules = set()
        lora_key = None

        for name in lora_params_names:
            lora_key = name.replace(".default.weight", ".weight")
            target_modules.add(lora_key.split(".")[-3])
            lora_params[lora_key] = state_dict.pop(name)

        inferred_lora_rank = min(lora_params[lora_key].shape[0], lora_params[lora_key].shape[1])
        lora_meta = self._load_lora_train_meta()

        lora_rank = inferred_lora_rank
        lora_alpha = 0
        task_type = None

        if lora_meta is not None:
            meta_rank = lora_meta.get("r")
            if meta_rank is not None and meta_rank > 0:
                if meta_rank != inferred_lora_rank:
                    warnings.warn(
                        f"LoRA rank mismatch between metadata ({meta_rank}) and adapter weights "
                        f"({inferred_lora_rank}); using metadata rank.",
                        stacklevel=2,
                    )
                lora_rank = meta_rank

            meta_alpha = lora_meta.get("lora_alpha")
            if meta_alpha is not None:
                lora_alpha = meta_alpha

            meta_task_type = lora_meta.get("task_type")
            if meta_task_type is not None:
                task_type = meta_task_type

        if lora_alpha == 0:
            warnings.warn(
                "LoRA alpha metadata is missing or equals 0; falling back to lora_alpha=0. "
                "Please verify checkpoint LoRA metadata (lora_train_meta.json).",
                stacklevel=2,
            )

        peft_dict = {
            "r": lora_rank,
            "lora_alpha": lora_alpha,
            "target_modules": list(target_modules),
        }
        if task_type is not None:
            peft_dict["task_type"] = task_type
        peft_config = peft.LoraConfig(**peft_dict).to_dict()
        peft_config["task_type"] = (
            peft_config["task_type"].value
            if hasattr(peft_config["task_type"], "value")
            else (peft_config["task_type"] or None)
        )
        peft_config["peft_type"] = (
            peft_config["peft_type"].value
            if hasattr(peft_config["peft_type"], "value")
            else (peft_config["peft_type"] or None)
        )
        peft_config["target_modules"] = list(peft_config["target_modules"])

        lora_path = os.path.join(self.config.target_dir, "lora_adapter")
        os.makedirs(lora_path, exist_ok=True)
        with open(os.path.join(lora_path, "adapter_config.json"), "w", encoding="utf-8") as f:
            json.dump(peft_config, f, ensure_ascii=False, indent=4)
        save_file(lora_params, os.path.join(lora_path, "adapter_model.safetensors"))

        for name in list(state_dict.keys()):
            key = (
                name.replace("base_model.model.", "")
                .replace(".base_layer.weight", ".weight")
                .replace(".base_layer.bias", ".bias")
            )
            state_dict[key] = state_dict.pop(name)

        return lora_path

    def save_hf_config_and_tokenizer(
        self,
        *,
        model=None,
        export_dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Save HF ``config.json``, ``generation_config.json``, custom remote-code files, processor, and tokenizer."""
        target_dtype = export_dtype or self.export_dtype
        cfg_to_save = _set_hf_config_dtype(self.model_config, target_dtype)
        if getattr(cfg_to_save, "auto_map", None):
            cfg_to_save.auto_map = {k: v for k, v in cfg_to_save.auto_map.items() if k is not None and v is not None}
        os.makedirs(self.config.target_dir, exist_ok=True)
        if model is not None:
            save_obj = model.get_base_model() if hasattr(model, "get_base_model") else model
            is_remote = (
                save_obj.is_remote_code()
                if hasattr(save_obj, "is_remote_code")
                else (getattr(save_obj, "_auto_class", None) is not None)
            )
            if is_remote:
                custom_object_save(save_obj, self.config.target_dir, config=cfg_to_save)
        cfg_to_save.save_pretrained(self.config.target_dir)
        self.save_generation_config(self.config.target_dir)

        processor = hf_processor(self.hf_model_config_path, trust_remote_code=self.config.trust_remote_code)
        tokenizer = hf_tokenizer(self.hf_model_config_path, trust_remote_code=self.config.trust_remote_code)
        if processor is not None:
            print(f"Saving processor to {self.config.target_dir}")
            processor.save_pretrained(self.config.target_dir)
        if tokenizer is not None:
            print(f"Saving tokenizer to {self.config.target_dir}")
            tokenizer.save_pretrained(self.config.target_dir)

    def save_streamed_hf_model_and_tokenizer(
        self,
        weights: Iterator[tuple[str, torch.Tensor]],
        *,
        model=None,
        tied_aliases: Optional[set[str]] = None,
        preserved_names: Optional[set[str]] = None,
        max_shard_bytes: int = 5 * 1024**3,
    ) -> None:
        """Stream merged ``(name, tensor)`` pairs to sharded safetensors in ``self.export_dtype``."""
        target_dtype = self.export_dtype
        skip_tied = tied_aliases or set()
        keep_dtype = preserved_names or set()

        os.makedirs(self.config.target_dir, exist_ok=True)
        exported = 0
        with SafetensorsShardWriter(self.config.target_dir, max_shard_bytes=max_shard_bytes) as writer:
            for name, tensor in weights:
                if name in skip_tied:
                    continue
                if tensor.is_floating_point() and tensor.dtype != target_dtype and name not in keep_dtype:
                    tensor = tensor.to(target_dtype)
                writer.add(name, tensor)
                exported += 1
            writer.close()
        print(f"Saved {exported} tensors ({target_dtype}) to {self.config.target_dir}")

        self.save_hf_config_and_tokenizer(model=model, export_dtype=target_dtype)
        validate_hf_model_output(self.config.target_dir)

    def save_hf_model_and_tokenizer(self, state_dict: dict[str, torch.Tensor]):
        target_dtype = self.export_dtype
        cfg_for_save = _set_hf_config_dtype(self.model_config, target_dtype)
        auto_model_class = self.get_transformers_auto_model_class()
        with init_empty_weights():
            model = auto_model_class.from_config(
                cfg_for_save, torch_dtype=target_dtype, trust_remote_code=self.config.trust_remote_code
            )
        model.to_empty(device="cpu")
        model = self.patch_model_generation_config(model)

        lora_path = self.save_lora_adapter(state_dict)
        if lora_path:
            print(f"Saving lora adapter to {lora_path}")

        drop_tied_target_keys(state_dict, model, cfg_for_save)

        print(f"Saving model to {self.config.target_dir}")
        refused_generation_config = False
        if model.can_generate():
            try:
                model.generation_config.validate(strict=True)
            except ValueError:
                # model.save_pretrained saves the generation config before the weights, and raises for one that
                # transformers refuses to save (GLM-5's sets top_p without do_sample). Save the model with a
                # generation config built from the model config, then write the pretrained one after it.
                # TODO: drop once verl requires a transformers release with huggingface/transformers#49914.
                refused_generation_config = True
                model.generation_config = GenerationConfig.from_model_config(model.config)
        model.save_pretrained(self.config.target_dir, state_dict=state_dict)
        if refused_generation_config:
            copy_generation_config(self.hf_model_config_path, self.config.target_dir)
        del state_dict
        del model

        processor = hf_processor(self.hf_model_config_path, trust_remote_code=self.config.trust_remote_code)
        tokenizer = hf_tokenizer(self.hf_model_config_path, trust_remote_code=self.config.trust_remote_code)
        if processor is not None:
            print(f"Saving processor to {self.config.target_dir}")
            processor.save_pretrained(self.config.target_dir)
        if tokenizer is not None:
            print(f"Saving tokenizer to {self.config.target_dir}")
            tokenizer.save_pretrained(self.config.target_dir)

        validate_hf_model_output(self.config.target_dir)

    def upload_to_huggingface(self):
        import requests
        from huggingface_hub import HfApi
        from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError

        api = HfApi()
        try:
            # Attempt to create repository
            api.create_repo(repo_id=self.config.hf_upload_path, private=self.config.private, exist_ok=True)
        except HfHubHTTPError as e:
            # Handle authentication/API errors
            if e.response.status_code == 401:
                raise PermissionError(
                    "Hugging Face authentication failed. Verify your token is valid and has write permissions."
                ) from e
            elif e.response.status_code == 404:
                raise RepositoryNotFoundError(f"Repository path not found: {self.config.hf_upload_path}") from e
            else:
                raise ConnectionError(f"Failed to create repository ({e.response.status_code}): {e}") from e
        except requests.exceptions.ConnectionError as e:
            raise ConnectionError("Network connection failed. Check your internet connection.") from e

        try:
            # Attempt folder upload, atomically deleting stale remote weight files not present in target_dir.
            api.upload_folder(
                folder_path=self.config.target_dir,
                repo_id=self.config.hf_upload_path,
                repo_type="model",
                delete_patterns=list(_REMOTE_WEIGHT_DELETE_PATTERNS),
            )
        except HfHubHTTPError as e:
            if e.response.status_code == 401:
                raise PermissionError("Authentication failed during upload. Token may have expired.") from e
            else:
                raise RuntimeError(f"Upload failed ({e.response.status_code}): {e}") from e
        except requests.exceptions.ConnectionError as e:
            raise ConnectionError("Network interruption during upload. Try again with stable connection.") from e
        except OSError as e:
            raise FileNotFoundError(f"Local folder error: {self.config.target_dir} - {str(e)}") from e
        except Exception as e:
            raise RuntimeError(f"Unexpected error during upload: {str(e)}") from e

    @abstractmethod
    def merge_and_save(self):
        raise NotImplementedError("Subclasses should implement this method")

    @abstractmethod
    def cleanup(self):
        raise NotImplementedError("Subclasses should implement this method to clean up resources if needed")
