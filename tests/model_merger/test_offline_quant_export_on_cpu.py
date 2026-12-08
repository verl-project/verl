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

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, Qwen2Config

from verl.model_merger import base_model_merger
from verl.model_merger.__main__ import run_model_merger
from verl.model_merger.base_model_merger import (
    ModelMergerConfig,
    SafetensorsShardWriter,
    generate_config_from_args,
    parse_args,
)
from verl.workers.qat import offline_export
from verl.workers.qat.offline_export import (
    VLLM_WORKER_EXTENSION_FQN,
    export_quantized_hf_checkpoint,
    iter_hf_safetensors,
    select_offline_weight_quantizer,
)
from verl.workers.qat.quant_config import build_compressed_tensors_config


def _load_safetensors_dir(model_dir: Path) -> dict[str, torch.Tensor]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        out: dict[str, torch.Tensor] = {}
        for shard_name in sorted(set(index["weight_map"].values())):
            with safe_open(str(model_dir / shard_name), framework="pt", device="cpu") as f:
                for key in f.keys():
                    out[key] = f.get_tensor(key)
        return out
    with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        return {key: f.get_tensor(key) for key in f.keys()}


def _write_fp32_fsdp_and_hf_checkpoints(root: Path) -> tuple[Path, Path, str]:
    fsdp_dir = root / "fsdp_ckpt"
    fsdp_hf_cfg = fsdp_dir / "huggingface"
    fsdp_hf_cfg.mkdir(parents=True)
    hf_fp32_dir = root / "hf_fp32"
    hf_fp32_dir.mkdir(parents=True)

    # Use 128x128-aligned hidden/intermediate dimensions so block-128 FP8 needs no padding surprises.
    cfg = Qwen2Config(
        architectures=["Qwen2ForCausalLM"],
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        tie_word_embeddings=False,
    )
    cfg.save_pretrained(fsdp_hf_cfg)
    cfg.save_pretrained(hf_fp32_dir)

    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    full_sd = {k: v.detach().clone().to(torch.float32) for k, v in model.state_dict().items()}
    q_key = "model.layers.0.self_attn.q_proj.weight"

    (fsdp_dir / "fsdp_config.json").write_text(json.dumps({"FSDP_version": 2, "world_size": 1}), encoding="utf-8")
    torch.save(full_sd, fsdp_dir / "model_world_size_1_rank_0.pt")

    # Write a 2-shard FP32 HF checkpoint to exercise sharded iter_hf_safetensors().
    writer = SafetensorsShardWriter(str(hf_fp32_dir), max_shard_bytes=32 * 1024)
    for k, v in full_sd.items():
        writer.add(k, v)
    writer.close()
    assert (hf_fp32_dir / "model.safetensors.index.json").is_file()
    return fsdp_dir, hf_fp32_dir, q_key


def test_parse_args_quant_options_and_validation(tmp_path: Path):
    args = parse_args(
        [
            "merge",
            "--backend",
            "hf",
            "--local_dir",
            str(tmp_path),
            "--target_dir",
            str(tmp_path / "out"),
            "--quant-linear",
            "FP8_BLOCK",
            "--quant-moe",
            "FP8_BLOCK",
            "--quant-ignore",
            "re:.*linear_attn\\.in_proj_a$",
            "--quant-ignore",
            "re:.*linear_attn\\.in_proj_b$",
            "--target-engine",
            "vllm",
        ]
    )
    cfg = generate_config_from_args(args)
    assert cfg.backend == "hf"
    assert cfg.hf_model_config_path == str(tmp_path)
    assert cfg.has_quantization is True
    assert cfg.quant_linear == "FP8_BLOCK"
    assert cfg.quant_moe == "FP8_BLOCK"
    assert cfg.quant_ignore == ["re:.*linear_attn\\.in_proj_a$", "re:.*linear_attn\\.in_proj_b$"]

    with pytest.raises(ValueError, match="only supported with the 'merge' operation"):
        ModelMergerConfig(
            operation="test",
            backend="hf",
            local_dir=str(tmp_path),
            hf_model_config_path=str(tmp_path),
            test_hf_dir=str(tmp_path),
            quant_linear="FP8_BLOCK",
        )


def test_one_step_fsdp_and_hf_fp32_to_fp8_export_on_cpu(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(base_model_merger, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(base_model_merger, "hf_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_tokenizer", lambda *a, **k: None)
    # Force CPU device execution path explicitly for this CPU unit test.
    monkeypatch.setattr(offline_export, "_resolve_export_device", lambda _d: torch.device("cpu"))

    fsdp_dir, hf_fp32_dir, q_key = _write_fp32_fsdp_and_hf_checkpoints(tmp_path)

    # 1. Verify sharded iter_hf_safetensors streams exact FP32 tensors.
    streamed_hf = dict(iter_hf_safetensors(hf_fp32_dir))
    assert streamed_hf[q_key].dtype == torch.float32

    # 2. One-step FSDP FP32 shards -> pre-quantized FP8_BLOCK HF checkpoint via model_merger.
    out_fsdp_quant = tmp_path / "fsdp_fp8"
    serve_meta = run_model_merger(
        ModelMergerConfig(
            operation="merge",
            backend="fsdp",
            local_dir=str(fsdp_dir),
            hf_model_config_path=str(fsdp_dir / "huggingface"),
            target_dir=str(out_fsdp_quant),
            quant_linear="FP8_BLOCK",
            target_engine="vllm",
        )
    )
    assert serve_meta is not None
    assert serve_meta["target_engine"] == "vllm"
    assert serve_meta["worker_extension_cls"] == VLLM_WORKER_EXTENSION_FQN
    assert serve_meta["engine_kwargs"] == {"linear_backend": "deep_gemm", "moe_backend": "deep_gemm"}
    assert serve_meta["recommended_env"] == {"VLLM_USE_DEEP_GEMM_E8M0": "0"}
    assert "float32" in serve_meta["source_dtypes"]

    saved_fsdp_quant = _load_safetensors_dir(out_fsdp_quant)
    assert saved_fsdp_quant[q_key].dtype == torch.float8_e4m3fn
    # Block FP32 scale MUST stay float32 and never get narrowed to bfloat16!
    q_scale_key = "model.layers.0.self_attn.q_proj.weight_scale"
    assert saved_fsdp_quant[q_scale_key].dtype == torch.float32
    assert saved_fsdp_quant[q_scale_key].shape == (1, 1)
    # Unquantized pass-through weights (embed_tokens, lm_head, norms) narrow to non_quant_dtype (bfloat16).
    assert saved_fsdp_quant["model.embed_tokens.weight"].dtype == torch.bfloat16
    assert saved_fsdp_quant["lm_head.weight"].dtype == torch.bfloat16
    assert saved_fsdp_quant["model.layers.0.input_layernorm.weight"].dtype == torch.bfloat16

    exported_cfg = json.loads((out_fsdp_quant / "config.json").read_text(encoding="utf-8"))
    assert exported_cfg["dtype"] == "bfloat16"
    assert exported_cfg["quantization_config"]["quant_method"] == "compressed-tensors"
    assert (out_fsdp_quant / "verl_serve_config.json").is_file()

    # 3. Standalone HF FP32 -> Quantized export produces bit-identical tensors to one-step FSDP export.
    out_hf_quant = tmp_path / "hf_fp8"
    export_quantized_hf_checkpoint(
        iter_hf_safetensors(hf_fp32_dir),
        hf_config_path=hf_fp32_dir,
        target_dir=out_hf_quant,
        linear="FP8_BLOCK",
        target_engine="vllm",
        device="cpu",
    )
    saved_hf_quant = _load_safetensors_dir(out_hf_quant)
    assert set(saved_hf_quant.keys()) == set(saved_fsdp_quant.keys())
    for key in saved_fsdp_quant:
        assert torch.equal(saved_hf_quant[key], saved_fsdp_quant[key]), f"Mismatch for {key}"

    # 4. Also verify HFModelMerger non-quantized dtype conversion + test operation.
    out_hf_bf16 = tmp_path / "hf_bf16"
    run_model_merger(
        ModelMergerConfig(
            operation="merge",
            backend="hf",
            local_dir=str(hf_fp32_dir),
            hf_model_config_path=str(hf_fp32_dir),
            target_dir=str(out_hf_bf16),
            export_dtype="bf16",
        )
    )
    run_model_merger(
        ModelMergerConfig(
            operation="test",
            backend="hf",
            local_dir=str(hf_fp32_dir),
            hf_model_config_path=str(hf_fp32_dir),
            test_hf_dir=str(out_hf_bf16),
            export_dtype="bf16",
        )
    )


def test_sglang_mxfp8_and_engine_guardrails(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(offline_export, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_tokenizer", lambda *a, **k: None)

    _, hf_fp32_dir, _ = _write_fp32_fsdp_and_hf_checkpoints(tmp_path)

    # SGLang all-MXFP8 translates quantization_config to native mxfp8 and renames weight_scale -> weight_scale_inv.
    out_sglang = tmp_path / "sglang_mxfp8"
    serve_meta = export_quantized_hf_checkpoint(
        iter_hf_safetensors(hf_fp32_dir),
        hf_config_path=hf_fp32_dir,
        target_dir=out_sglang,
        linear="MXFP8",
        moe="MXFP8",
        ignore=["re:.*linear_attn\\.in_proj_[ab]$"],
        target_engine="sglang",
        device="cpu",
    )
    saved = _load_safetensors_dir(out_sglang)
    assert "model.layers.0.self_attn.q_proj.weight_scale_inv" in saved
    assert "model.layers.0.self_attn.q_proj.weight_scale" not in saved

    cfg_json = json.loads((out_sglang / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["quantization_config"]["quant_method"] == "mxfp8"
    assert "in_proj_ba" in cfg_json["quantization_config"]["ignored_layers"]
    assert "SGLANG_FP8_IGNORED_LAYERS" in serve_meta["recommended_env"]
    assert serve_meta["engine_kwargs"] == {
        "fp8_gemm_runner_backend": "deep_gemm",
        "moe_runner_backend": "deep_gemm",
    }

    # Engine compatibility guardrails:
    nvfp4_ct = build_compressed_tensors_config(linear=None, moe="NVFP4", ignore=[], config_file=None)
    with pytest.raises(ValueError, match="supported only with target_engine='vllm'"):
        select_offline_weight_quantizer(nvfp4_ct, target_engine="sglang")

    mixed_ct = build_compressed_tensors_config(linear="MXFP8", moe="MXFP4", ignore=[], config_file=None)
    with pytest.raises(ValueError, match="does not support MXFP8 dense linear layers with MXFP4"):
        select_offline_weight_quantizer(mixed_ct, target_engine="sglang")
