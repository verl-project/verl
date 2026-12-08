# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Backend-agnostic direct FP32-to-quantized HuggingFace checkpoint exporter for offline evaluation.

During RL training with ``rollout.quantization``, ``verl`` streams FP32 master weights from the
trainer directly into :class:`~verl.workers.qat.compressed_tensors.CompressedTensorsWeightQuantizer`
(or its NVFP4 / SGLang MXFP8 counterparts) without narrowing through BF16 first.  Saving a separate
FP32 ``hf_model`` during training is redundant because training checkpoints already persist FP32
master weights (``model_world_size_*_rank_*.pt`` in FSDP/VeOmni; ``optimizer/dist_ckpt`` in Megatron).

This module reuses the exact same trainer-side quantizers and TileLang CUDA/NPU kernels offline to
produce a self-contained pre-quantized HuggingFace checkpoint (plus ``verl_serve_config.json`` with
rollout-aligned ``vllm`` / ``sglang`` launch settings) in a single streaming pass.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
from collections.abc import Iterable, Iterator, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from transformers import AutoConfig, GenerationConfig

from verl.model_merger.base_model_merger import SafetensorsShardWriter, resolve_export_dtype
from verl.model_merger.output_validation import validate_hf_model_output
from verl.utils.distributed.device import get_device_id, get_device_name, is_device_available
from verl.utils.tensor.model import copy_generation_config
from verl.utils.tokenizer import hf_processor, hf_tokenizer
from verl.workers.qat.compressed_tensors import (
    CompressedTensorsWeightQuantizer,
    NVFP4PerTokenWeightQuantizer,
    SGLangMxfp8WeightQuantizer,
)
from verl.workers.qat.quant_config import (
    MOE_ACTIVATIONS,
    SUPPORTED_SCHEMES,
    _check_required_activations,
    build_compressed_tensors_config,
    is_all_mxfp8_config,
    is_nvfp4_per_token_config,
    qat_modes_for_config,
    translate_mxfp8_to_sglang_fp8_config,
)

__all__ = [
    "VLLM_WORKER_EXTENSION_FQN",
    "build_offline_serve_metadata",
    "export_quantized_hf_checkpoint",
    "iter_hf_safetensors",
    "select_offline_weight_quantizer",
]

VLLM_WORKER_EXTENSION_FQN = "verl.workers.rollout.vllm.utils.vllm_utils.vLLMColocateWorkerExtension"

_QUANT_AUX_SUFFIXES = (
    ".weight_scale",
    ".weight_scale_inv",
    ".weight_global_scale",
    ".input_global_scale",
    ".weight_zero_point",
)

_DTYPE_TO_HF_STR: dict[torch.dtype, str] = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}


def iter_hf_safetensors(hf_dir: str | Path) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream ``(name, tensor)`` pairs lazily on CPU from a single or sharded HuggingFace checkpoint."""
    root = Path(hf_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"HuggingFace checkpoint directory does not exist: {root}")

    st_index = root / "model.safetensors.index.json"
    st_single = root / "model.safetensors"
    bin_index = root / "pytorch_model.bin.index.json"
    bin_single = root / "pytorch_model.bin"

    if st_index.is_file():
        weight_map = json.loads(st_index.read_text(encoding="utf-8")).get("weight_map") or {}
        shards_to_keys: dict[str, list[str]] = {}
        for key, shard_name in weight_map.items():
            shards_to_keys.setdefault(shard_name, []).append(key)
        for shard_name, keys in shards_to_keys.items():
            shard_path = root / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing safetensors shard {shard_path} referenced by {st_index}")
            with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                for key in keys:
                    yield key, handle.get_tensor(key)
        return

    if st_single.is_file():
        with safe_open(str(st_single), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                yield key, handle.get_tensor(key)
        return

    if bin_index.is_file():
        weight_map = json.loads(bin_index.read_text(encoding="utf-8")).get("weight_map") or {}
        shards_to_keys = {}
        for key, shard_name in weight_map.items():
            shards_to_keys.setdefault(shard_name, []).append(key)
        for shard_name, keys in shards_to_keys.items():
            shard_path = root / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing PyTorch shard {shard_path} referenced by {bin_index}")
            shard_sd = torch.load(shard_path, map_location="cpu", weights_only=True)
            for key in keys:
                yield key, shard_sd[key]
            del shard_sd
        return

    if bin_single.is_file():
        shard_sd = torch.load(bin_single, map_location="cpu", weights_only=True)
        for key, tensor in shard_sd.items():
            yield key, tensor
        return

    raise FileNotFoundError(
        f"No HuggingFace model weights found in {root} "
        "(expected model.safetensors[.index.json] or pytorch_model.bin[.index.json])."
    )


def _uses_fp32_block_scales(quantization_config: Mapping[str, Any]) -> bool:
    for group in (quantization_config.get("config_groups") or {}).values():
        weights = group.get("weights") or {}
        if weights.get("strategy") == "block" and weights.get("scale_dtype") in {None, "torch.float32"}:
            return True
    block_size = quantization_config.get("weight_block_size")
    return block_size == [128, 128] and quantization_config.get("scale_fmt") not in {"ue8m0", "e8m0"}


def _nvfp4_kernel_supports_fp32() -> bool:
    try:
        from verl.workers.qat.kernel.nvfp4 import quantize_nvfp4
    except ImportError:
        return False
    return "allow_fp32" in inspect.signature(quantize_nvfp4).parameters


def select_offline_weight_quantizer(
    ct_config: Mapping[str, Any],
    *,
    target_engine: str = "vllm",
) -> tuple[Any, dict[str, Any]]:
    """Select the offline weight quantizer and serialized HF ``quantization_config`` for ``target_engine``."""
    engine = target_engine.lower()
    if engine not in ("vllm", "sglang"):
        raise ValueError(f"Unsupported target_engine={target_engine!r}; choose from ('vllm', 'sglang').")
    if ct_config.get("quant_method") != "compressed-tensors":
        raise ValueError(f"Expected compressed-tensors quantization_config, got {ct_config.get('quant_method')!r}")

    _check_required_activations(ct_config, "offline quantization_config")
    per_token_nvfp4 = is_nvfp4_per_token_config(ct_config)
    if per_token_nvfp4 and engine != "vllm":
        raise ValueError("Per-token NVFP4 routed experts (moe=NVFP4) are supported only with target_engine='vllm'.")

    if engine == "sglang":
        modes = qat_modes_for_config(ct_config)
        if "mxfp4_mxfp8" in modes:
            raise ValueError("SGLang does not support MXFP8 dense linear layers with MXFP4 routed experts.")
        if is_all_mxfp8_config(ct_config):
            return SGLangMxfp8WeightQuantizer(ct_config), translate_mxfp8_to_sglang_fp8_config(ct_config)
        hf_quant_cfg = deepcopy(dict(ct_config))
        if any(mode is not None and "mxfp4" in mode for mode in modes):
            ignore_list = list(hf_quant_cfg.get("ignore") or [])
            if r"re:.*" not in ignore_list:
                ignore_list.append(r"re:.*")
            hf_quant_cfg["ignore"] = ignore_list
        return CompressedTensorsWeightQuantizer(ct_config), hf_quant_cfg

    if per_token_nvfp4:
        return NVFP4PerTokenWeightQuantizer(ct_config), deepcopy(dict(ct_config))
    return CompressedTensorsWeightQuantizer(ct_config), deepcopy(dict(ct_config))


def build_offline_serve_metadata(
    *,
    quantization_config: Mapping[str, Any],
    effective_hf_quantization_config: Mapping[str, Any],
    target_engine: str,
    target_dir: str | Path,
    non_quant_dtype: torch.dtype,
    source_dtypes: Iterable[str],
    export_device: str,
) -> dict[str, Any]:
    """Build ``verl_serve_config.json`` describing rollout-aligned offline serving parameters."""
    engine = target_engine.lower()
    dtype_str = _DTYPE_TO_HF_STR.get(non_quant_dtype, str(non_quant_dtype).replace("torch.", ""))
    per_token_nvfp4 = is_nvfp4_per_token_config(quantization_config)
    out_path = str(target_dir)

    if engine == "vllm":
        if per_token_nvfp4:
            engine_kwargs: dict[str, Any] = {
                "moe_backend": "flashinfer_trtllm",
                "compilation_config": {"cudagraph_mode": "PIECEWISE"},
            }
            recommended_env: dict[str, str] = {}
            notes = ["Per-token NVFP4 routed experts require vLLM with FlashInfer TRT-LLM MoE backend on Blackwell."]
            cli_example = (
                f"vllm serve {out_path} --dtype {dtype_str} "
                f"--worker-extension-cls {VLLM_WORKER_EXTENSION_FQN} "
                "--moe-backend flashinfer_trtllm "
                '--compilation-config \'{"cudagraph_mode":"PIECEWISE"}\''
            )
        else:
            engine_kwargs = {
                "linear_backend": "deep_gemm",
                "moe_backend": "deep_gemm",
            }
            recommended_env = {}
            notes = []
            env_prefix = ""
            if _uses_fp32_block_scales(quantization_config):
                recommended_env["VLLM_USE_DEEP_GEMM_E8M0"] = "0"
                env_prefix = "VLLM_USE_DEEP_GEMM_E8M0=0 "
                notes.append(
                    "Set VLLM_USE_DEEP_GEMM_E8M0=0 on Hopper (SM90) GPUs so DeepGEMM preserves FP32 block scales."
                )
            cli_example = (
                f"{env_prefix}vllm serve {out_path} --dtype {dtype_str} "
                f"--worker-extension-cls {VLLM_WORKER_EXTENSION_FQN} "
                "--linear-backend deep_gemm --moe-backend deep_gemm"
            )
        return {
            "schema_version": 1,
            "target_engine": "vllm",
            "source_dtypes": sorted(set(source_dtypes)),
            "non_quant_dtype": dtype_str,
            "export_device": export_device,
            "worker_extension_cls": VLLM_WORKER_EXTENSION_FQN,
            "engine_kwargs": engine_kwargs,
            "recommended_env": recommended_env,
            "notes": notes,
            "cli_example": cli_example,
        }

    recommended_env = {}
    notes = []
    ignored_layers = effective_hf_quantization_config.get("ignored_layers")
    env_prefix = ""
    if isinstance(ignored_layers, list) and ignored_layers:
        joined = ",".join(str(x) for x in ignored_layers)
        recommended_env["SGLANG_FP8_IGNORED_LAYERS"] = joined
        env_prefix = f"SGLANG_FP8_IGNORED_LAYERS={joined} "
    engine_kwargs = {
        "fp8_gemm_runner_backend": "deep_gemm",
        "moe_runner_backend": "deep_gemm",
    }
    cli_example = (
        f"{env_prefix}python -m sglang.launch_server --model-path {out_path} --dtype {dtype_str} "
        "--fp8-gemm-runner-backend deep_gemm --moe-runner-backend deep_gemm"
    )
    return {
        "schema_version": 1,
        "target_engine": "sglang",
        "source_dtypes": sorted(set(source_dtypes)),
        "non_quant_dtype": dtype_str,
        "export_device": export_device,
        "worker_extension_cls": None,
        "engine_kwargs": engine_kwargs,
        "recommended_env": recommended_env,
        "notes": notes,
        "cli_example": cli_example,
    }


def _resolve_export_device(device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    dev_name = get_device_name()
    if dev_name in ("cuda", "npu") and is_device_available():
        return torch.device(f"{dev_name}:{get_device_id()}")
    return torch.device("cpu")


def _save_offline_config_and_assets(
    *,
    hf_config_path: Path,
    target_dir: Path,
    hf_quantization_config: Mapping[str, Any],
    non_quant_dtype: torch.dtype,
    trust_remote_code: bool,
) -> None:
    cfg = AutoConfig.from_pretrained(str(hf_config_path), trust_remote_code=trust_remote_code)
    if hasattr(cfg, "auto_map") and cfg.auto_map and None in cfg.auto_map:
        cfg.auto_map = {k: v for k, v in cfg.auto_map.items() if v is not None}
    cfg.save_pretrained(str(target_dir))

    cfg_json_path = target_dir / "config.json"
    raw_cfg = json.loads(cfg_json_path.read_text(encoding="utf-8"))
    dtype_str = _DTYPE_TO_HF_STR.get(non_quant_dtype, str(non_quant_dtype).replace("torch.", ""))
    raw_cfg["dtype"] = dtype_str
    raw_cfg.pop("torch_dtype", None)
    raw_cfg["quantization_config"] = dict(hf_quantization_config)
    if isinstance(raw_cfg.get("text_config"), dict) and "dtype" in raw_cfg["text_config"]:
        raw_cfg["text_config"]["dtype"] = dtype_str
        raw_cfg["text_config"].pop("torch_dtype", None)
    cfg_json_path.write_text(json.dumps(raw_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    gen_cfg_src = hf_config_path / "generation_config.json"
    if gen_cfg_src.is_file():
        try:
            gen_cfg = GenerationConfig.from_pretrained(str(hf_config_path))
            gen_cfg.save_pretrained(str(target_dir))
        except ValueError:
            copy_generation_config(str(hf_config_path), str(target_dir))

    if trust_remote_code and hf_config_path.resolve() != target_dir.resolve():
        for entry in hf_config_path.iterdir():
            if entry.is_file() and entry.suffix == ".py":
                shutil.copy2(entry, target_dir / entry.name)

    processor = hf_processor(str(hf_config_path), trust_remote_code=trust_remote_code)
    tokenizer = hf_tokenizer(str(hf_config_path), trust_remote_code=trust_remote_code)
    if processor is not None:
        processor.save_pretrained(str(target_dir))
    if tokenizer is not None:
        tokenizer.save_pretrained(str(target_dir))


def export_quantized_hf_checkpoint(
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    hf_config_path: str | Path,
    target_dir: str | Path,
    linear: str | None = None,
    moe: str | None = None,
    moe_activation: str | None = None,
    ignore: Iterable[str] = (),
    config_file: str | None = None,
    non_quant_dtype: torch.dtype = torch.bfloat16,
    target_engine: str = "vllm",
    trust_remote_code: bool = False,
    preserved_names: Iterable[str] = (),
    device: torch.device | str | None = None,
    max_shard_bytes: int = 5 * 1024**3,
) -> dict[str, Any]:
    """Stream high-precision (FP32) HF weights directly into a pre-quantized HuggingFace checkpoint.

    Returns the generated ``verl_serve_config.json`` dictionary.
    """
    src_cfg_dir = Path(hf_config_path)
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ct_config = build_compressed_tensors_config(
        linear=linear,
        moe=moe,
        ignore=list(ignore or ()),
        config_file=config_file,
        model_path=str(src_cfg_dir),
        moe_activation=moe_activation,
    )
    quantizer, hf_quant_cfg = select_offline_weight_quantizer(ct_config, target_engine=target_engine)
    exec_device = _resolve_export_device(device)
    nvfp4_fp32_ok = _nvfp4_kernel_supports_fp32()
    keep_names = set(preserved_names or ())
    seen_source_dtypes: set[str] = set()

    def _device_stream() -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in weights:
            seen_source_dtypes.add(str(tensor.dtype).replace("torch.", ""))
            staged = tensor.detach()
            if staged.device != exec_device:
                staged = staged.to(device=exec_device)
            if (
                isinstance(quantizer, NVFP4PerTokenWeightQuantizer)
                and not nvfp4_fp32_ok
                and staged.dtype == torch.float32
                and quantizer._is_per_token_expert(name, staged)
            ):
                staged = staged.to(dtype=torch.bfloat16)
            yield name, staged

    writer = SafetensorsShardWriter(str(out_dir), max_shard_bytes=max_shard_bytes)
    exported = 0
    for out_name, out_tensor in quantizer(_device_stream()):
        cpu_tensor = out_tensor.detach()
        if (
            cpu_tensor.is_floating_point()
            and cpu_tensor.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and not out_name.endswith(_QUANT_AUX_SUFFIXES)
            and out_name not in keep_names
            and cpu_tensor.dtype != non_quant_dtype
        ):
            cpu_tensor = cpu_tensor.to(dtype=non_quant_dtype)
        if cpu_tensor.device.type != "cpu":
            cpu_tensor = cpu_tensor.to(device="cpu")
        writer.add(out_name, cpu_tensor)
        exported += 1
    writer.close()
    if exported == 0:
        raise ValueError("No tensors were yielded to export_quantized_hf_checkpoint().")

    _save_offline_config_and_assets(
        hf_config_path=src_cfg_dir,
        target_dir=out_dir,
        hf_quantization_config=hf_quant_cfg,
        non_quant_dtype=non_quant_dtype,
        trust_remote_code=trust_remote_code,
    )

    serve_meta = build_offline_serve_metadata(
        quantization_config=ct_config,
        effective_hf_quantization_config=hf_quant_cfg,
        target_engine=target_engine,
        target_dir=out_dir,
        non_quant_dtype=non_quant_dtype,
        source_dtypes=seen_source_dtypes,
        export_device=str(exec_device),
    )
    (out_dir / "verl_serve_config.json").write_text(
        json.dumps(serve_meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    validate_hf_model_output(str(out_dir))
    return serve_meta


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone ``python -m verl.workers.qat.offline_export``."""
    parser = argparse.ArgumentParser(
        description="Directly quantize an FP32/high-precision HuggingFace checkpoint using verl rollout quantizers."
    )
    parser.add_argument("--model-path", type=str, required=True, help="Source HuggingFace checkpoint directory.")
    parser.add_argument("--target-dir", type=str, required=True, help="Output pre-quantized HuggingFace directory.")
    parser.add_argument(
        "--quant-linear",
        type=str,
        default=None,
        help=f"Preset for dense linear layers ({sorted(SUPPORTED_SCHEMES)}).",
    )
    parser.add_argument(
        "--quant-moe",
        type=str,
        default=None,
        help=f"Preset for routed MoE experts ({sorted(SUPPORTED_SCHEMES)}).",
    )
    parser.add_argument(
        "--quant-moe-activation",
        type=str,
        default=None,
        choices=sorted(MOE_ACTIVATIONS),
        help="Optional routed-expert activation override.",
    )
    parser.add_argument(
        "--quant-ignore",
        type=str,
        nargs="*",
        action="extend",
        default=[],
        help="Extra module names or 're:<pattern>' entries kept in non-quantized dtype.",
    )
    parser.add_argument(
        "--quant-config-file",
        type=str,
        default=None,
        help="Path to a compressed-tensors quantization_config JSON (exclusive with --quant-linear/--quant-moe).",
    )
    parser.add_argument(
        "--target-engine",
        type=str,
        default="vllm",
        choices=["vllm", "sglang"],
        help="Target inference engine wire format (default: vllm).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        help="Floating-point precision for unquantized pass-through layers (default: bf16).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for quantization kernels (defaults to cuda/npu if available, else cpu).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom HuggingFace remote code when loading config/tokenizer.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for ``python -m verl.workers.qat.offline_export``."""
    args = parse_cli_args(argv)
    non_quant_dtype = resolve_export_dtype(args.dtype)
    serve_meta = export_quantized_hf_checkpoint(
        iter_hf_safetensors(args.model_path),
        hf_config_path=args.model_path,
        target_dir=args.target_dir,
        linear=args.quant_linear,
        moe=args.quant_moe,
        moe_activation=args.quant_moe_activation,
        ignore=args.quant_ignore,
        config_file=args.quant_config_file,
        non_quant_dtype=non_quant_dtype,
        target_engine=args.target_engine,
        trust_remote_code=args.trust_remote_code,
        device=args.device,
    )
    print(f"Exported quantized HF checkpoint to {os.path.abspath(args.target_dir)}")
    print(f"Recommended launch command:\n  {serve_meta['cli_example']}")


if __name__ == "__main__":
    main()
