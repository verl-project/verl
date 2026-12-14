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
import shutil
import sys
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, DeepseekV3Config, GenerationConfig, Qwen2Config, Qwen3MoeConfig

from verl.model_merger import base_model_merger
from verl.model_merger.__main__ import run_model_merger
from verl.model_merger.base_model_merger import (
    ModelMergerConfig,
    SafetensorsShardWriter,
    collect_dtype_preserved_names,
    generate_config_from_args,
    parse_args,
)
from verl.model_merger.veomni_model_merger import VeOmniModelMerger
from verl.workers.qat import offline_export
from verl.workers.qat.compressed_tensors import CompressedTensorsWeightQuantizer, SGLangMxfp4WeightQuantizer
from verl.workers.qat.kernel.nvfp4 import _check_input as nvfp4_check_input
from verl.workers.qat.offline_export import (
    VLLM_WORKER_EXTENSION_FQN,
    build_offline_serve_metadata,
    export_quantized_hf_checkpoint,
    iter_hf_safetensors,
    select_offline_weight_quantizer,
    validate_offline_quant_export_config,
)
from verl.workers.qat.quant_config import (
    MOE_TARGET,
    build_compressed_tensors_config,
    is_mxfp4_w4a16_config,
    is_mxfp4_w4a16_scheme,
)
from verl.workers.rollout.sglang.utils.quant_utils import _sglang_refit_kind
from verl.workers.rollout.vllm.patch import quant_patch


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


def _make_w4a16_ct_config(*, with_mxfp8_linear: bool = False) -> dict:
    config_groups = {
        "group_moe": {
            "targets": [MOE_TARGET],
            "weights": {
                "num_bits": 4,
                "type": "float",
                "symmetric": True,
                "strategy": "group",
                "group_size": 32,
                "dynamic": False,
                "scale_dtype": "torch.uint8",
            },
            "format": "mxfp4-pack-quantized",
        }
    }
    if with_mxfp8_linear:
        mxfp8_linear = build_compressed_tensors_config(linear="MXFP8", moe=None, ignore=[], config_file=None)
        config_groups["group_linear"] = mxfp8_linear["config_groups"]["group_linear"]
    return {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision" if with_mxfp8_linear else "mxfp4-pack-quantized",
        "quantization_status": "compressed",
        "config_groups": config_groups,
        "ignore": ["re:.*lm_head$", "re:.*embed_tokens$"],
    }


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

    # Orphan --quant-ignore / --quant-moe-activation without any quant scheme is rejected.
    with pytest.raises(ValueError, match="require at least one of --quant-linear, --quant-moe"):
        ModelMergerConfig(
            operation="merge",
            backend="hf",
            local_dir=str(tmp_path),
            hf_model_config_path=str(tmp_path),
            target_dir=str(tmp_path / "out"),
            quant_ignore=["lm_head"],
        )
    with pytest.raises(ValueError, match="require at least one of --quant-linear, --quant-moe"):
        ModelMergerConfig(
            operation="merge",
            backend="hf",
            local_dir=str(tmp_path),
            hf_model_config_path=str(tmp_path),
            target_dir=str(tmp_path / "out"),
            quant_moe_activation="nvfp4_per_token",
        )

    # In-place target_dir colliding with local_dir, hf_model_config_path, or base_model_path is rejected
    # across ALL backends and quantized/non-quantized modes.
    with pytest.raises(ValueError, match="must differ from local_dir"):
        ModelMergerConfig(
            operation="merge",
            backend="hf",
            local_dir=str(tmp_path),
            hf_model_config_path=str(tmp_path / "cfg"),
            target_dir=str(tmp_path),
            quant_linear="FP8_BLOCK",
        )
    with pytest.raises(ValueError, match="must differ from hf_model_config_path"):
        ModelMergerConfig(
            operation="merge",
            backend="fsdp",
            local_dir=str(tmp_path / "ckpt"),
            hf_model_config_path=str(tmp_path / "ckpt" / "huggingface"),
            target_dir=str(tmp_path / "ckpt" / "huggingface"),
        )
    base_dir = tmp_path / "veomni_base"
    base_dir.mkdir()
    with pytest.raises(ValueError, match="must differ from base_model_path"):
        ModelMergerConfig(
            operation="merge",
            backend="veomni",
            local_dir=str(tmp_path / "veomni_ckpt"),
            hf_model_config_path=str(tmp_path / "veomni_ckpt" / "huggingface"),
            base_model_path=str(base_dir),
            target_dir=str(base_dir / "."),
        )

    # Raw W4A16 numerics validation & SGLang W4A16 rejection work without compressed_tensors installed.
    w4a16_raw = _make_w4a16_ct_config(with_mxfp8_linear=False)
    assert is_mxfp4_w4a16_config(w4a16_raw) is True
    assert _sglang_refit_kind({"quant_method": "fp8"}) is None
    with pytest.raises(ValueError, match="supported only with vLLM, not SGLang"):
        _sglang_refit_kind(w4a16_raw)
    with pytest.raises(ValueError, match="supported only with target_engine='vllm'"):
        select_offline_weight_quantizer(w4a16_raw, target_engine="sglang")

    # Format string alone cannot bypass W4A16 weight numerics checks (group_size=32, symmetric, uint8 scale_dtype).
    valid_w = w4a16_raw["config_groups"]["group_moe"]["weights"]
    assert is_mxfp4_w4a16_scheme({k: v for k, v in valid_w.items() if k != "symmetric"}, None) is True
    assert is_mxfp4_w4a16_scheme({**valid_w, "scale_dtype": "uint8"}, None) is True
    assert (
        is_mxfp4_w4a16_scheme({**valid_w, "scale_dtype": "torch.float32"}, None, group_format="mxfp4-pack-quantized")
        is False
    )
    assert is_mxfp4_w4a16_scheme({**valid_w, "symmetric": False}, None, group_format="mxfp4-pack-quantized") is False
    assert is_mxfp4_w4a16_scheme({**valid_w, "group_size": None}, None, group_format="mxfp4-pack-quantized") is False
    assert is_mxfp4_w4a16_scheme(valid_w, None, group_format="float-quantized") is False
    assert is_mxfp4_w4a16_config({"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}) is False

    # Verify nvfp4._check_input accepts FP32 when allow_fp32=True (rejecting non-CUDA only), while
    # allow_fp32=False still rejects FP32.
    cpu_fp32 = torch.zeros((16, 16), dtype=torch.float32)
    with pytest.raises(ValueError, match="BF16/FP16 CUDA tensor"):
        nvfp4_check_input(cpu_fp32, "NVFP4 fake quantization", allow_fp32=False)
    with pytest.raises(ValueError, match="BF16/FP16/FP32 CUDA tensor"):
        nvfp4_check_input(cpu_fp32, "NVFP4 quantization", allow_fp32=True)


def test_hf_model_merger_dtype_conversion_shared_storage_and_remote_code_on_cpu(monkeypatch, tmp_path: Path):
    """Unconditional CPU test (no compressed_tensors) for HFModelMerger, shard paths, tied weights, and remote code."""
    monkeypatch.setattr(base_model_merger, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(base_model_merger, "hf_tokenizer", lambda *a, **k: None)

    _, hf_fp32_dir, q_key = _write_fp32_fsdp_and_hf_checkpoints(tmp_path)

    # 1. Sharded iter_hf_safetensors streams exact FP32 tensors and rejects path traversal in shard indices.
    streamed_hf = dict(iter_hf_safetensors(hf_fp32_dir))
    assert streamed_hf[q_key].dtype == torch.float32

    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        for bad_shard in ("../outside.safetensors", "/abs/path.safetensors"):
            bad_dir = tmp_path / f"bad_{index_name}_{abs(hash(bad_shard))}"
            bad_dir.mkdir()
            (bad_dir / index_name).write_text(
                json.dumps({"weight_map": {"model.embed_tokens.weight": bad_shard}}),
                encoding="utf-8",
            )
            with pytest.raises(ValueError, match="Unsafe shard path"):
                list(iter_hf_safetensors(bad_dir))

    # 2. Non-quantized HFModelMerger dtype conversion + test operation.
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

    # 3. pytorch_model.bin with shared-storage tied embed_tokens.weight & lm_head.weight in the target export_dtype:
    # tie_word_embeddings=True drops the tied lm_head.weight alias; tie_word_embeddings=False clones shared storage
    # in SafetensorsShardWriter.add() so safetensors.torch.save never raises "Some tensors share memory".
    for tie_flag in (True, False):
        bin_dir = tmp_path / f"bin_shared_{tie_flag}"
        bin_dir.mkdir()
        tied_cfg = Qwen2Config(
            architectures=["Qwen2ForCausalLM"],
            vocab_size=32,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            tie_word_embeddings=tie_flag,
        )
        tied_cfg.save_pretrained(bin_dir)
        tied_model = AutoModelForCausalLM.from_config(tied_cfg, dtype=torch.bfloat16)
        bin_sd = {k: v.detach().clone().to(torch.bfloat16) for k, v in tied_model.state_dict().items()}
        # Force identical untyped_storage between embed_tokens.weight and lm_head.weight without dtype change.
        bin_sd["lm_head.weight"] = bin_sd["model.embed_tokens.weight"]
        torch.save(bin_sd, bin_dir / "pytorch_model.bin")

        out_bin = tmp_path / f"out_bin_shared_{tie_flag}"
        run_model_merger(
            ModelMergerConfig(
                operation="merge",
                backend="hf",
                local_dir=str(bin_dir),
                hf_model_config_path=str(bin_dir),
                target_dir=str(out_bin),
                export_dtype="bf16",
            )
        )
        saved_bin = _load_safetensors_dir(out_bin)
        assert "model.embed_tokens.weight" in saved_bin
        if tie_flag:
            assert "lm_head.weight" not in saved_bin
        else:
            assert "lm_head.weight" in saved_bin
            assert torch.equal(saved_bin["lm_head.weight"], saved_bin["model.embed_tokens.weight"])
        run_model_merger(
            ModelMergerConfig(
                operation="test",
                backend="hf",
                local_dir=str(bin_dir),
                hf_model_config_path=str(bin_dir),
                test_hf_dir=str(out_bin),
                export_dtype="bf16",
            )
        )

    # 4. --backend hf --trust-remote-code non-quantized conversion copies custom modeling_*.py and relative imports.
    remote_src = tmp_path / "remote_src"
    remote_src.mkdir()
    (remote_src / "configuration_tiny_remote.py").write_text(
        "from transformers import PretrainedConfig\n\n"
        "class TinyRemoteConfig(PretrainedConfig):\n"
        "    model_type = 'tiny_remote_verl_test'\n"
        "    def __init__(self, vocab_size=32, hidden_size=16, **kwargs):\n"
        "        super().__init__(**kwargs)\n"
        "        self.vocab_size = vocab_size\n"
        "        self.hidden_size = hidden_size\n",
        encoding="utf-8",
    )
    (remote_src / "tiny_remote_helper.py").write_text(
        "def scale_hidden(x):\n    return x\n",
        encoding="utf-8",
    )
    (remote_src / "modeling_tiny_remote.py").write_text(
        "import torch\n"
        "from transformers import PreTrainedModel\n"
        "from .configuration_tiny_remote import TinyRemoteConfig\n"
        "from .tiny_remote_helper import scale_hidden\n\n"
        "class TinyRemoteForCausalLM(PreTrainedModel):\n"
        "    config_class = TinyRemoteConfig\n"
        "    def __init__(self, config):\n"
        "        super().__init__(config)\n"
        "        self.embed = torch.nn.Embedding(config.vocab_size, config.hidden_size)\n"
        "        self.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)\n"
        "        self.post_init()\n"
        "    def forward(self, input_ids):\n"
        "        return self.lm_head(scale_hidden(self.embed(input_ids)))\n",
        encoding="utf-8",
    )
    (remote_src / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["TinyRemoteForCausalLM"],
                "model_type": "tiny_remote_verl_test",
                "vocab_size": 32,
                "hidden_size": 16,
                "tie_word_embeddings": False,
                "auto_map": {
                    "AutoConfig": "configuration_tiny_remote.TinyRemoteConfig",
                    "AutoModelForCausalLM": "modeling_tiny_remote.TinyRemoteForCausalLM",
                },
            }
        ),
        encoding="utf-8",
    )
    remote_writer = SafetensorsShardWriter(str(remote_src))
    remote_writer.add("embed.weight", torch.randn((32, 16), dtype=torch.float32))
    remote_writer.add("lm_head.weight", torch.randn((32, 16), dtype=torch.float32))
    remote_writer.close()

    remote_out = tmp_path / "remote_out_bf16"
    run_model_merger(
        ModelMergerConfig(
            operation="merge",
            backend="hf",
            local_dir=str(remote_src),
            hf_model_config_path=str(remote_src),
            target_dir=str(remote_out),
            export_dtype="bf16",
            trust_remote_code=True,
        )
    )
    assert (remote_out / "configuration_tiny_remote.py").is_file()
    assert (remote_out / "modeling_tiny_remote.py").is_file()
    assert (remote_out / "tiny_remote_helper.py").is_file()
    shutil.rmtree(remote_src)
    reloaded_remote = AutoModelForCausalLM.from_pretrained(remote_out, trust_remote_code=True)
    assert reloaded_remote.lm_head.weight.dtype == torch.bfloat16


def test_one_step_fsdp_and_hf_fp32_to_fp8_export_on_cpu(monkeypatch, tmp_path: Path):
    pytest.importorskip("compressed_tensors")
    monkeypatch.setattr(base_model_merger, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(base_model_merger, "hf_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "_resolve_export_device", lambda _d: torch.device("cpu"))

    fsdp_dir, hf_fp32_dir, q_key = _write_fp32_fsdp_and_hf_checkpoints(tmp_path)

    # 1. One-step FSDP FP32 shards -> pre-quantized FP8_BLOCK HF checkpoint via model_merger.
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
    # Only linear_backend is set because moe=None; VLLM_USE_DEEP_GEMM_E8M0=0 is Hopper-scoped, not unconditional.
    assert serve_meta["engine_kwargs"] == {"linear_backend": "deep_gemm"}
    assert serve_meta["recommended_env"] == {}
    assert serve_meta["recommended_env_by_arch"] == {"sm90": {"VLLM_USE_DEEP_GEMM_E8M0": "0"}}
    assert "VLLM_USE_DEEP_GEMM_E8M0=0" in serve_meta["cli_example"]
    assert any("NVIDIA CUDA" in note for note in serve_meta["notes"])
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

    # 2. Standalone HF FP32 -> Quantized export produces bit-identical tensors to one-step FSDP export,
    # and unlinks any stale generation_config.json when reusing target_dir with a source lacking one.
    out_hf_quant = tmp_path / "hf_fp8"
    out_hf_quant.mkdir()
    GenerationConfig(eos_token_id=99).save_pretrained(out_hf_quant)
    assert (out_hf_quant / "generation_config.json").is_file()
    (hf_fp32_dir / "generation_config.json").unlink(missing_ok=True)

    export_quantized_hf_checkpoint(
        iter_hf_safetensors(hf_fp32_dir),
        hf_config_path=hf_fp32_dir,
        target_dir=out_hf_quant,
        linear="FP8_BLOCK",
        target_engine="vllm",
        device="cpu",
    )
    assert not (out_hf_quant / "generation_config.json").exists()
    saved_hf_quant = _load_safetensors_dir(out_hf_quant)
    assert set(saved_hf_quant.keys()) == set(saved_fsdp_quant.keys())
    for key in saved_fsdp_quant:
        assert torch.equal(saved_hf_quant[key], saved_fsdp_quant[key]), f"Mismatch for {key}"

    # Rejects target_dir == hf_config_path directly in export_quantized_hf_checkpoint.
    with pytest.raises(ValueError, match="must differ from"):
        export_quantized_hf_checkpoint(
            iter_hf_safetensors(hf_fp32_dir),
            hf_config_path=hf_fp32_dir,
            target_dir=hf_fp32_dir,
            linear="FP8_BLOCK",
            device="cpu",
        )


def test_serve_metadata_nvfp4_w4a16_qwen35_and_sglang_guardrails(monkeypatch, tmp_path: Path):
    pytest.importorskip("compressed_tensors")

    # 1. Per-token NVFP4 uses FULL_DECODE_ONLY cudagraph_mode and documents dp=1.
    nvfp4_ct = build_compressed_tensors_config(linear=None, moe="NVFP4", ignore=[], config_file=None)
    _, nvfp4_hf_cfg = select_offline_weight_quantizer(nvfp4_ct, target_engine="vllm")
    nvfp4_meta = build_offline_serve_metadata(
        quantization_config=nvfp4_ct,
        effective_hf_quantization_config=nvfp4_hf_cfg,
        target_engine="vllm",
        target_dir=tmp_path / "nvfp4",
        non_quant_dtype=torch.bfloat16,
        source_dtypes=["float32"],
        export_device="cuda:0",
    )
    assert nvfp4_meta["engine_kwargs"] == {
        "moe_backend": "flashinfer_trtllm",
        "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
    }
    assert '"cudagraph_mode":"FULL_DECODE_ONLY"' in nvfp4_meta["cli_example"]
    assert any("dp=1" in note for note in nvfp4_meta["notes"])

    # 2. Weight-only MXFP4 (W4A16) selects moe_backend="marlin" AND pins worker_extension_cls in engine_kwargs
    # so Blackwell installs CompressedTensorsW4A16Mxfp4MoEMethod rather than running stock W4A4 CUTLASS.
    w4a16_moe_only = _make_w4a16_ct_config(with_mxfp8_linear=False)
    assert is_mxfp4_w4a16_config(w4a16_moe_only) is True
    _, w4a16_hf_cfg = select_offline_weight_quantizer(w4a16_moe_only, target_engine="vllm")
    w4a16_meta = build_offline_serve_metadata(
        quantization_config=w4a16_moe_only,
        effective_hf_quantization_config=w4a16_hf_cfg,
        target_engine="vllm",
        target_dir=tmp_path / "w4a16",
        non_quant_dtype=torch.bfloat16,
        source_dtypes=["float32"],
        export_device="cuda:0",
    )
    assert w4a16_meta["engine_kwargs"] == {
        "moe_backend": "marlin",
        "worker_extension_cls": VLLM_WORKER_EXTENSION_FQN,
    }
    assert f"--worker-extension-cls {VLLM_WORKER_EXTENSION_FQN}" in w4a16_meta["cli_example"]
    assert "--moe-backend marlin" in w4a16_meta["cli_example"]
    assert "--linear-backend" not in w4a16_meta["cli_example"]
    assert any("Blackwell" in note and "Marlin" in note for note in w4a16_meta["notes"])

    w4a16_with_linear = _make_w4a16_ct_config(with_mxfp8_linear=True)
    w4a16_mixed_meta = build_offline_serve_metadata(
        quantization_config=w4a16_with_linear,
        effective_hf_quantization_config=w4a16_with_linear,
        target_engine="vllm",
        target_dir=tmp_path / "w4a16_mixed",
        non_quant_dtype=torch.bfloat16,
        source_dtypes=["float32"],
        export_device="cuda:0",
    )
    assert w4a16_mixed_meta["engine_kwargs"] == {
        "linear_backend": "deep_gemm",
        "moe_backend": "marlin",
        "worker_extension_cls": VLLM_WORKER_EXTENSION_FQN,
    }

    # Qwen3.5 / Qwen3.5-MoE omits hard-pinned deep_gemm backends, while keeping marlin + worker_extension_cls for W4A16.
    qwen35_cfg = SimpleNamespace(model_type="qwen3_5_moe", text_config=SimpleNamespace(model_type="qwen3_5_moe_text"))
    fp8_both = build_compressed_tensors_config(linear="FP8_BLOCK", moe="FP8_BLOCK", ignore=[], config_file=None)
    qwen35_fp8_meta = build_offline_serve_metadata(
        quantization_config=fp8_both,
        effective_hf_quantization_config=fp8_both,
        target_engine="vllm",
        target_dir=tmp_path / "qwen35_fp8",
        non_quant_dtype=torch.bfloat16,
        source_dtypes=["float32"],
        export_device="cuda:0",
        hf_config=qwen35_cfg,
    )
    assert qwen35_fp8_meta["engine_kwargs"] == {}
    assert qwen35_fp8_meta["recommended_env"] == {}
    assert qwen35_fp8_meta["recommended_env_by_arch"] == {"sm90": {"VLLM_USE_DEEP_GEMM_E8M0": "0"}}

    qwen35_w4a16_meta = build_offline_serve_metadata(
        quantization_config=w4a16_with_linear,
        effective_hf_quantization_config=w4a16_with_linear,
        target_engine="vllm",
        target_dir=tmp_path / "qwen35_w4a16",
        non_quant_dtype=torch.bfloat16,
        source_dtypes=["float32"],
        export_device="cuda:0",
        hf_config=qwen35_cfg,
    )
    assert qwen35_w4a16_meta["engine_kwargs"] == {
        "moe_backend": "marlin",
        "worker_extension_cls": VLLM_WORKER_EXTENSION_FQN,
    }

    # ROCm / NPU exports do not hard-pin NVIDIA-only deep_gemm backends.
    npu_vllm_meta = build_offline_serve_metadata(
        quantization_config=fp8_both,
        effective_hf_quantization_config=fp8_both,
        target_engine="vllm",
        target_dir=tmp_path / "npu_fp8",
        non_quant_dtype=torch.bfloat16,
        source_dtypes=["float32"],
        export_device="npu:0",
    )
    assert npu_vllm_meta["engine_kwargs"] == {}
    assert "--linear-backend deep_gemm" not in npu_vllm_meta["cli_example"]

    monkeypatch.setattr(torch.version, "hip", "6.3")
    rocm_sglang_meta = build_offline_serve_metadata(
        quantization_config=fp8_both,
        effective_hf_quantization_config=fp8_both,
        target_engine="sglang",
        target_dir=tmp_path / "rocm_sglang_fp8",
        non_quant_dtype=torch.bfloat16,
        source_dtypes=["float32"],
        export_device="cuda:0",
    )
    assert rocm_sglang_meta["engine_kwargs"] == {}
    assert "deep_gemm" not in rocm_sglang_meta["cli_example"]
    monkeypatch.setattr(torch.version, "hip", None)

    # 3. SGLang MXFP8: all-MXFP8, linear-only MXFP8 (MOE_TARGET translation), and selective MoE-only MXFP8.
    mxfp8_ct = build_compressed_tensors_config(
        linear="MXFP8", moe="MXFP8", ignore=[r"re:.*linear_attn\.in_proj_[ab]$"], config_file=None
    )
    sglang_q, sglang_hf_cfg = select_offline_weight_quantizer(mxfp8_ct, target_engine="sglang")
    assert sglang_hf_cfg["quant_method"] == "mxfp8"
    assert "in_proj_ba" in sglang_hf_cfg["ignored_layers"]
    sglang_meta = build_offline_serve_metadata(
        quantization_config=mxfp8_ct,
        effective_hf_quantization_config=sglang_hf_cfg,
        target_engine="sglang",
        target_dir=tmp_path / "sglang_mxfp8",
        non_quant_dtype=torch.bfloat16,
        source_dtypes=["float32"],
        export_device="cuda:0",
    )
    assert "SGLANG_FP8_IGNORED_LAYERS" in sglang_meta["recommended_env"]
    assert sglang_meta["engine_kwargs"] == {
        "fp8_gemm_runner_backend": "deep_gemm",
        "moe_runner_backend": "deep_gemm",
    }
    del sglang_q

    linear_only_mxfp8 = build_compressed_tensors_config(linear="MXFP8", moe=None, ignore=[], config_file=None)
    _, linear_only_sglang_cfg = select_offline_weight_quantizer(linear_only_mxfp8, target_engine="sglang")
    assert "mlp.experts" in linear_only_sglang_cfg["ignored_layers"]
    assert "block_sparse_moe.experts" in linear_only_sglang_cfg["ignored_layers"]

    moe_only_mxfp8 = build_compressed_tensors_config(linear=None, moe="MXFP8", ignore=[], config_file=None)
    with pytest.raises(ValueError, match="requires a HuggingFace meta_model"):
        select_offline_weight_quantizer(moe_only_mxfp8, target_engine="sglang", meta_model=None)

    moe_cfg_dir = tmp_path / "sglang_moe_mxfp8_cfg"
    moe_cfg_dir.mkdir()
    Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=2,
        num_experts_per_tok=2,
        tie_word_embeddings=False,
    ).save_pretrained(moe_cfg_dir)
    _, _, sglang_moe_hf_cfg, _, _, _ = validate_offline_quant_export_config(
        hf_config_path=moe_cfg_dir,
        target_dir=tmp_path / "sglang_moe_mxfp8_out",
        linear=None,
        moe="MXFP8",
        target_engine="sglang",
        check_device=False,
    )
    ignored_moe_only = set(sglang_moe_hf_cfg["ignored_layers"])
    assert {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.qkv_proj",
        "model.layers.0.self_attn.o_proj",
    }.issubset(ignored_moe_only)
    assert "model.layers.0.mlp.experts" not in ignored_moe_only

    # Verify Qwen3.5 linear_attn in_proj_a / in_proj_b fuse to in_proj_ba in selective SGLang MXFP8 ignored_layers.
    class _SyntheticQwen35Meta(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            layer0 = torch.nn.Module()
            layer0.linear_attn = torch.nn.Module()
            layer0.linear_attn.in_proj_a = torch.nn.Linear(64, 16, bias=False)
            layer0.linear_attn.in_proj_b = torch.nn.Linear(64, 16, bias=False)
            layer0.linear_attn.out_proj = torch.nn.Linear(16, 64, bias=False)
            layer0.mlp = torch.nn.Module()
            layer0.mlp.experts = torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {
                            "gate_proj": torch.nn.Linear(64, 64, bias=False),
                            "up_proj": torch.nn.Linear(64, 64, bias=False),
                            "down_proj": torch.nn.Linear(64, 64, bias=False),
                        }
                    )
                ]
            )
            self.model.layers = torch.nn.ModuleList([layer0])

    _, qwen35_moe_sglang_cfg = select_offline_weight_quantizer(
        moe_only_mxfp8,
        target_engine="sglang",
        meta_model=_SyntheticQwen35Meta(),
    )
    assert "model.layers.0.linear_attn.in_proj_ba" in qwen35_moe_sglang_cfg["ignored_layers"]
    assert "model.layers.0.linear_attn.out_proj" in qwen35_moe_sglang_cfg["ignored_layers"]

    # 4. SGLang MXFP4 cold-loader weight naming (*.experts.<id>.<proj>.weight instead of *.weight_packed).
    sglang_mxfp4_ct = build_compressed_tensors_config(linear=None, moe="MXFP4", ignore=[], config_file=None)
    sglang_mxfp4_q, sglang_mxfp4_hf_cfg = select_offline_weight_quantizer(sglang_mxfp4_ct, target_engine="sglang")
    assert isinstance(sglang_mxfp4_q, SGLangMxfp4WeightQuantizer)
    assert r"re:.*" in sglang_mxfp4_hf_cfg["ignore"]
    with torch.compiler.set_stance("force_eager"):
        sglang_mxfp4_out = dict(
            sglang_mxfp4_q(
                [
                    ("model.layers.0.mlp.experts.0.gate_proj.weight", torch.randn((64, 64), dtype=torch.float32)),
                    ("model.layers.0.mlp.experts.0.down_proj.weight", torch.randn((64, 64), dtype=torch.float32)),
                    ("model.layers.0.self_attn.q_proj.weight", torch.randn((64, 64), dtype=torch.float32)),
                ]
            )
        )
    assert "model.layers.0.mlp.experts.0.gate_proj.weight" in sglang_mxfp4_out
    assert "model.layers.0.mlp.experts.0.gate_proj.weight_packed" not in sglang_mxfp4_out
    assert sglang_mxfp4_out["model.layers.0.mlp.experts.0.gate_proj.weight"].dtype == torch.uint8
    assert sglang_mxfp4_out["model.layers.0.mlp.experts.0.gate_proj.weight_scale"].dtype == torch.uint8
    assert "model.layers.0.mlp.experts.0.down_proj.weight" in sglang_mxfp4_out
    assert "model.layers.0.mlp.experts.0.down_proj.weight_packed" not in sglang_mxfp4_out
    assert sglang_mxfp4_out["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float32

    # 5. Engine compatibility & config_file format contradiction guardrails:
    with pytest.raises(ValueError, match="supported only with target_engine='vllm'"):
        select_offline_weight_quantizer(nvfp4_ct, target_engine="sglang")

    mixed_mxfp8_mxfp4 = build_compressed_tensors_config(linear="MXFP8", moe="MXFP4", ignore=[], config_file=None)
    with pytest.raises(ValueError, match="does not support MXFP8 dense linear layers with MXFP4"):
        select_offline_weight_quantizer(mixed_mxfp8_mxfp4, target_engine="sglang")

    mixed_fp8_mxfp4 = build_compressed_tensors_config(linear="FP8_BLOCK", moe="MXFP4", ignore=[], config_file=None)
    with pytest.raises(ValueError, match="MoE-only routed experts without quantized dense linear layers"):
        select_offline_weight_quantizer(mixed_fp8_mxfp4, target_engine="sglang")
    with pytest.raises(ValueError, match="MoE-only routed experts without quantized dense linear layers"):
        _sglang_refit_kind(mixed_fp8_mxfp4)

    contradictory_file = tmp_path / "contradictory_format.json"
    bad_ct = build_compressed_tensors_config(linear="FP8_BLOCK", moe=None, ignore=[], config_file=None)
    bad_ct["config_groups"]["group_linear"]["format"] = "mxfp8-quantized"
    contradictory_file.write_text(json.dumps(bad_ct), encoding="utf-8")
    with pytest.raises(ValueError, match="contradicts inferred format"):
        build_compressed_tensors_config(linear=None, moe=None, ignore=[], config_file=str(contradictory_file))


def test_vllm_w4a16_quant_patch_dispatches_marlin_on_blackwell(monkeypatch):
    """Verify vLLMColocateWorkerExtension's quant patch routes W4A16 to Marlin rather than stock W4A4 CUTLASS."""

    class _FakeBackend(Enum):
        MARLIN = "marlin"
        BATCHED_MARLIN = "batched_marlin"
        CUTLASS = "cutlass"

    class _FakeFusedMoEMethodBase:
        def __init__(self, moe):
            self.moe = moe

    class _FakeMxfp4MoEMethod(_FakeFusedMoEMethodBase):
        pass

    class _FakeCTMoEMethod:
        @staticmethod
        def get_moe_method(quant_config, layer, layer_name):
            return "stock_w4a4_cutlass"

    class _FakeCTW4A4Method:
        @staticmethod
        def create_weights(*args, **kwargs):
            return None

    fake_modules = {
        "vllm": ModuleType("vllm"),
        "vllm.platforms": ModuleType("vllm.platforms"),
        "vllm.model_executor": ModuleType("vllm.model_executor"),
        "vllm.model_executor.utils": ModuleType("vllm.model_executor.utils"),
        "vllm.model_executor.layers": ModuleType("vllm.model_executor.layers"),
        "vllm.model_executor.layers.fused_moe": ModuleType("vllm.model_executor.layers.fused_moe"),
        "vllm.model_executor.layers.fused_moe.oracle": ModuleType("vllm.model_executor.layers.fused_moe.oracle"),
        "vllm.model_executor.layers.fused_moe.oracle.mxfp4": ModuleType(
            "vllm.model_executor.layers.fused_moe.oracle.mxfp4"
        ),
        "vllm.model_executor.layers.quantization": ModuleType("vllm.model_executor.layers.quantization"),
        "vllm.model_executor.layers.quantization.mxfp4": ModuleType("vllm.model_executor.layers.quantization.mxfp4"),
        "vllm.model_executor.layers.quantization.utils": ModuleType("vllm.model_executor.layers.quantization.utils"),
        "vllm.model_executor.layers.quantization.utils.quant_utils": ModuleType(
            "vllm.model_executor.layers.quantization.utils.quant_utils"
        ),
        "vllm.model_executor.layers.quantization.compressed_tensors": ModuleType(
            "vllm.model_executor.layers.quantization.compressed_tensors"
        ),
        "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe": ModuleType(
            "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe"
        ),
    }
    fake_modules["vllm.platforms"].current_platform = SimpleNamespace(
        is_unspecified=lambda: False,
        is_cuda=lambda: True,
        is_device_capability=lambda cap: cap == 100,  # Simulate Blackwell SM100
    )
    fake_modules["vllm.model_executor.utils"].move_parameter = lambda *a, **k: None
    fake_modules["vllm.model_executor.layers.fused_moe"].FusedMoEMethodBase = _FakeFusedMoEMethodBase
    fake_modules["vllm.model_executor.layers.fused_moe.oracle.mxfp4"].Mxfp4MoeBackend = _FakeBackend
    fake_modules["vllm.model_executor.layers.fused_moe.oracle.mxfp4"].select_mxfp4_moe_backend = (
        lambda moe, activation_key=None: (
            _FakeBackend.MARLIN if moe.moe_backend == "marlin" and activation_key is None else _FakeBackend.CUTLASS,
            object,
        )
    )
    fake_modules["vllm.model_executor.layers.quantization.mxfp4"].Mxfp4MoEMethod = _FakeMxfp4MoEMethod
    fake_modules["vllm.model_executor.layers.quantization.utils.quant_utils"].kFp8Dynamic128Sym = "fp8_dyn_128"
    ct_moe_mod = fake_modules["vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe"]
    ct_moe_mod.CompressedTensorsMoEMethod = _FakeCTMoEMethod
    ct_moe_mod.compressed_tensors_moe_w4a4_mxfp4 = SimpleNamespace(
        CompressedTensorsW4A4Mxfp4MoEMethod=_FakeCTW4A4Method
    )

    for name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    quant_patch.install_mxfp4_mxfp8_compressed_tensors_patch()

    fake_quant_cfg = SimpleNamespace(
        _add_fused_moe_to_target_scheme_map=lambda: None,
        get_scheme_dict=lambda _layer, _name: {"weights": "mxfp4_w", "input_activations": None},
        _is_mxfp4=lambda w: w == "mxfp4_w",
        _is_mxfp8=lambda a: a == "mxfp8_a",
    )
    fake_layer = SimpleNamespace(
        moe_config=SimpleNamespace(moe_backend="auto", max_capture_size=64, is_act_and_mul=True),
        ckpt_gate_proj_name="gate_proj",
        ckpt_up_proj_name="up_proj",
        ckpt_down_proj_name="down_proj",
    )
    method = _FakeCTMoEMethod.get_moe_method(fake_quant_cfg, fake_layer, "model.layers.0.mlp.experts")
    assert type(method).__name__ == "CompressedTensorsW4A16Mxfp4MoEMethod"
    assert method.activation_key is None
    assert method.mxfp4_backend == _FakeBackend.MARLIN


def test_packed_moe_cpu_unpacking_and_transposed_3d_experts(monkeypatch, tmp_path: Path):
    pytest.importorskip("compressed_tensors")
    monkeypatch.setattr(offline_export, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_tokenizer", lambda *a, **k: None)

    # 1. Canonical [E, 2I, H] / [E, H, I] 3D packed MoE FP8_BLOCK export works on CPU by unpacking to 2D.
    cfg_dir = tmp_path / "moe_cfg"
    cfg_dir.mkdir()
    moe_cfg = Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=2,
        num_experts_per_tok=2,
        tie_word_embeddings=False,
    )
    moe_cfg.save_pretrained(cfg_dir)

    gate_e0 = torch.full((256, 128), 2.0, dtype=torch.float32)
    up_e0 = torch.full((256, 128), 4.0, dtype=torch.float32)
    down_e0 = torch.full((128, 256), 1.0, dtype=torch.float32)
    canonical_weights = {
        "model.embed_tokens.weight": torch.randn((64, 128), dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn((128, 128), dtype=torch.float32),
        "model.layers.0.mlp.gate.weight": torch.randn((2, 128), dtype=torch.float32),
        "model.layers.0.mlp.experts.gate_up_proj": torch.stack(
            [torch.cat([gate_e0, up_e0], dim=0), torch.cat([gate_e0, up_e0], dim=0)], dim=0
        ),  # [2, 512, 128]
        "model.layers.0.mlp.experts.down_proj": torch.stack([down_e0, down_e0], dim=0),  # [2, 128, 256]
        "lm_head.weight": torch.randn((64, 128), dtype=torch.float32),
    }

    out_canonical = tmp_path / "moe_cpu_canonical"
    export_quantized_hf_checkpoint(
        canonical_weights.items(),
        hf_config_path=cfg_dir,
        target_dir=out_canonical,
        linear="FP8_BLOCK",
        moe="FP8_BLOCK",
        device="cpu",
    )
    saved_canonical = _load_safetensors_dir(out_canonical)
    assert saved_canonical["model.layers.0.mlp.experts.0.gate_proj.weight"].shape == (256, 128)
    assert saved_canonical["model.layers.0.mlp.experts.0.up_proj.weight"].shape == (256, 128)
    assert saved_canonical["model.layers.0.mlp.experts.0.down_proj.weight"].shape == (128, 256)
    assert saved_canonical["model.layers.0.mlp.experts.0.gate_proj.weight_scale"].shape == (2, 1)
    assert saved_canonical["model.layers.0.mlp.experts.0.down_proj.weight_scale"].shape == (1, 2)

    # 2. Transposed [E, H, 2I] / [E, I, H] packed experts (e.g. Llama4 / Qwen3-VL-MoE) transpose to [E, out, in]
    # before quantization, producing identical quantized weights & scales to canonical [E, out, in].
    transposed_weights = dict(canonical_weights)
    transposed_weights["model.layers.0.mlp.experts.gate_up_proj"] = (
        canonical_weights["model.layers.0.mlp.experts.gate_up_proj"].transpose(-1, -2).contiguous()
    )  # [2, 128, 512] == [E, H, 2I]
    transposed_weights["model.layers.0.mlp.experts.down_proj"] = (
        canonical_weights["model.layers.0.mlp.experts.down_proj"].transpose(-1, -2).contiguous()
    )  # [2, 256, 128] == [E, I, H]

    out_transposed = tmp_path / "moe_cpu_transposed"
    export_quantized_hf_checkpoint(
        transposed_weights.items(),
        hf_config_path=cfg_dir,
        target_dir=out_transposed,
        linear="FP8_BLOCK",
        moe="FP8_BLOCK",
        device="cpu",
    )
    saved_transposed = _load_safetensors_dir(out_transposed)
    for key in (
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight_scale",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight_scale",
    ):
        assert torch.equal(saved_transposed[key], saved_canonical[key]), f"Mismatch for {key}"

    # 3. Tie-breaker when H == 2*I (e.g. H=256, I=128): qwen3_vl_moe / llama4 transposes, qwen3_moe does not.
    ambig_tensor = torch.arange(2 * 256 * 256, dtype=torch.float32).reshape(2, 256, 256)
    llama4_cfg = SimpleNamespace(
        model_type="llama4",
        text_config=SimpleNamespace(model_type="llama4_text", hidden_size=256, intermediate_size=128),
    )
    qwen3_cfg = SimpleNamespace(model_type="qwen3_moe", hidden_size=256, moe_intermediate_size=128)
    transposed_res = offline_export._maybe_transpose_packed_expert(
        "model.layers.0.mlp.experts.gate_up_proj", ambig_tensor, llama4_cfg
    )
    untouched_res = offline_export._maybe_transpose_packed_expert(
        "model.layers.0.mlp.experts.gate_up_proj", ambig_tensor, qwen3_cfg
    )
    assert torch.equal(transposed_res, ambig_tensor.transpose(-1, -2))
    assert torch.equal(untouched_res, ambig_tensor)

    # 4. Packed 3D expert export rejects non-uniform per-projection or per-expert selections, while allowing
    # whole-layer ignores.
    down_only_ct = build_compressed_tensors_config(linear=None, moe="FP8_BLOCK", ignore=[], config_file=None)
    down_only_ct["config_groups"]["group_moe"]["targets"] = [r"re:.*\.experts\..*\.down_proj$"]
    down_only_file = tmp_path / "down_only_ct.json"
    down_only_file.write_text(json.dumps(down_only_ct), encoding="utf-8")
    with pytest.raises(ValueError, match="Non-uniform quantization scheme across experts or projections"):
        list(CompressedTensorsWeightQuantizer(down_only_ct)(canonical_weights.items()))
    with pytest.raises(ValueError, match="Non-uniform quantization scheme across experts or projections"):
        export_quantized_hf_checkpoint(
            canonical_weights.items(),
            hf_config_path=cfg_dir,
            target_dir=tmp_path / "moe_down_only_fail",
            config_file=str(down_only_file),
            device="cpu",
        )

    with pytest.raises(ValueError, match="Non-uniform quantization scheme across experts or projections"):
        export_quantized_hf_checkpoint(
            canonical_weights.items(),
            hf_config_path=cfg_dir,
            target_dir=tmp_path / "moe_partial_expert_fail",
            linear="FP8_BLOCK",
            moe="FP8_BLOCK",
            ignore=[r"re:.*\.experts\.1\..*"],
            device="cpu",
        )

    out_whole_layer_ignored = tmp_path / "moe_whole_layer_ignored"
    export_quantized_hf_checkpoint(
        canonical_weights.items(),
        hf_config_path=cfg_dir,
        target_dir=out_whole_layer_ignored,
        linear="FP8_BLOCK",
        moe="FP8_BLOCK",
        ignore=[r"re:.*layers\.0\.mlp\.experts\..*"],
        device="cpu",
    )
    saved_ignored = _load_safetensors_dir(out_whole_layer_ignored)
    assert saved_ignored["model.layers.0.mlp.experts.gate_up_proj"].dtype == torch.bfloat16
    assert saved_ignored["model.layers.0.mlp.experts.down_proj"].dtype == torch.bfloat16

    # 5. One-step FSDP v5 MoE 3D checkpoint -> FP8_BLOCK HF export via run_model_merger streams through
    # _iter_reverted_hf_tensors and produces bit-identical per-expert 2D FP8 weights & scales.
    monkeypatch.setattr(base_model_merger, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(base_model_merger, "hf_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "_resolve_export_device", lambda _d: torch.device("cpu"))
    fsdp_moe_dir = tmp_path / "fsdp_moe_ckpt"
    fsdp_moe_hf = fsdp_moe_dir / "huggingface"
    fsdp_moe_hf.mkdir(parents=True)
    moe_cfg.save_pretrained(fsdp_moe_hf)
    (fsdp_moe_dir / "fsdp_config.json").write_text(json.dumps({"FSDP_version": 2, "world_size": 1}), encoding="utf-8")
    torch.save(canonical_weights, fsdp_moe_dir / "model_world_size_1_rank_0.pt")

    out_fsdp_moe = tmp_path / "fsdp_moe_fp8"
    run_model_merger(
        ModelMergerConfig(
            operation="merge",
            backend="fsdp",
            local_dir=str(fsdp_moe_dir),
            hf_model_config_path=str(fsdp_moe_hf),
            target_dir=str(out_fsdp_moe),
            quant_linear="FP8_BLOCK",
            quant_moe="FP8_BLOCK",
        )
    )
    saved_fsdp_moe = _load_safetensors_dir(out_fsdp_moe)
    assert set(saved_fsdp_moe.keys()) == set(saved_canonical.keys())
    for key in saved_canonical:
        assert torch.equal(saved_fsdp_moe[key], saved_canonical[key]), f"Mismatch for {key}"


def test_device_capability_fail_fast_on_cpu(monkeypatch, tmp_path: Path):
    pytest.importorskip("compressed_tensors")
    _, hf_fp32_dir, _ = _write_fp32_fsdp_and_hf_checkpoints(tmp_path)

    def _never_iterated():
        raise AssertionError("weights iterator must not be consumed when device preflight fails")
        yield  # pragma: no cover

    # MXFP8 / MXFP4 / NVFP4 on CPU fail fast BEFORE iterating weights.
    for kwargs in (
        {"linear": "MXFP8"},
        {"moe": "MXFP4"},
        {"moe": "NVFP4"},
    ):
        with pytest.raises(RuntimeError, match="requires a.*CUDA GPU"):
            export_quantized_hf_checkpoint(
                _never_iterated(),
                hf_config_path=hf_fp32_dir,
                target_dir=tmp_path / "should_not_exist",
                device="cpu",
                **kwargs,
            )

    # CUDA < SM90 (e.g. SM80 A100) also fails fast for MXFP8/MXFP4.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (8, 0))
    with pytest.raises(RuntimeError, match="SM90\\+ CUDA GPU.*got SM80"):
        offline_export._validate_export_device(
            build_compressed_tensors_config(linear="MXFP8", moe=None, ignore=[], config_file=None),
            torch.device("cuda:0"),
        )


def test_quant_config_file_excludes_embeddings_matches_lm_head_and_preserves_strict_fp32(monkeypatch, tmp_path: Path):
    pytest.importorskip("compressed_tensors")
    monkeypatch.setattr(base_model_merger, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(base_model_merger, "hf_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_tokenizer", lambda *a, **k: None)

    # 1. --quant-config-file with targets=["Linear"] and NO embed_tokens/lm_head in ignore must keep BOTH
    # embed_tokens AND untied lm_head in non_quant_dtype (bfloat16), matching vLLM VocabParallelEmbedding &
    # ParallelLMHead; while explicit "lm_head" target quantizes untied lm_head and rejects tie_word_embeddings=True.
    ct_file = tmp_path / "linear_only_ct.json"
    bare_ct = build_compressed_tensors_config(linear="FP8_BLOCK", moe="FP8_BLOCK", ignore=[], config_file=None)
    bare_ct["ignore"] = []  # neither lm_head nor embed_tokens ignored in file
    ct_file.write_text(json.dumps(bare_ct), encoding="utf-8")

    explicit_head_ct_file = tmp_path / "explicit_lm_head_ct.json"
    explicit_head_ct = json.loads(json.dumps(bare_ct))
    explicit_head_ct["config_groups"]["group_0"]["targets"] = ["Linear", "lm_head"]
    explicit_head_ct_file.write_text(json.dumps(explicit_head_ct), encoding="utf-8")

    untied_cfg_dir = tmp_path / "untied_cfg"
    untied_cfg_dir.mkdir()
    Qwen2Config(
        architectures=["Qwen2ForCausalLM"],
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        tie_word_embeddings=False,
    ).save_pretrained(untied_cfg_dir)

    weights = {
        "model.embed_tokens.weight": torch.randn((128, 128), dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn((128, 128), dtype=torch.float32),
        "lm_head.weight": torch.randn((128, 128), dtype=torch.float32),
    }
    out_untied = tmp_path / "out_untied_cfg_file"
    export_quantized_hf_checkpoint(
        weights.items(),
        hf_config_path=untied_cfg_dir,
        target_dir=out_untied,
        config_file=str(ct_file),
        device="cpu",
    )
    saved_untied = _load_safetensors_dir(out_untied)
    # Both nn.Embedding and untied lm_head stay in non_quant_dtype (bfloat16) under class-level "Linear" target!
    assert saved_untied["model.embed_tokens.weight"].dtype == torch.bfloat16
    assert "model.embed_tokens.weight_scale" not in saved_untied
    assert saved_untied["lm_head.weight"].dtype == torch.bfloat16
    assert "lm_head.weight_scale" not in saved_untied
    assert saved_untied["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn

    # Explicit "lm_head" target quantizes untied lm_head.
    out_untied_explicit_head = tmp_path / "out_untied_explicit_head"
    export_quantized_hf_checkpoint(
        weights.items(),
        hf_config_path=untied_cfg_dir,
        target_dir=out_untied_explicit_head,
        config_file=str(explicit_head_ct_file),
        device="cpu",
    )
    saved_explicit_head = _load_safetensors_dir(out_untied_explicit_head)
    assert saved_explicit_head["model.embed_tokens.weight"].dtype == torch.bfloat16
    assert saved_explicit_head["lm_head.weight"].dtype == torch.float8_e4m3fn
    assert "lm_head.weight_scale" in saved_explicit_head

    # Explicit "lm_head" target with tie_word_embeddings=True fails fast because embed_tokens is unquantized.
    tied_cfg_dir = tmp_path / "tied_cfg"
    tied_cfg_dir.mkdir()
    Qwen2Config(
        architectures=["Qwen2ForCausalLM"],
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        tie_word_embeddings=True,
    ).save_pretrained(tied_cfg_dir)

    with pytest.raises(ValueError, match="tie_word_embeddings=True"):
        export_quantized_hf_checkpoint(
            weights.items(),
            hf_config_path=tied_cfg_dir,
            target_dir=tmp_path / "out_tied_fail",
            config_file=str(explicit_head_ct_file),
            device="cpu",
        )

    # 2. _keep_in_fp32_modules_strict (e.g. DeepSeek-V3 e_score_correction_bias) stays FP32 during quantized export!
    dsv3_cfg_dir = tmp_path / "dsv3_cfg"
    dsv3_cfg_dir.mkdir()
    dsv3_cfg = DeepseekV3Config(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=32,
        kv_lora_rank=32,
        q_lora_rank=64,
        n_routed_experts=2,
        num_experts_per_tok=1,
        n_group=1,
        topk_group=1,
        tie_word_embeddings=False,
    )
    dsv3_cfg.save_pretrained(dsv3_cfg_dir)

    dsv3_model = AutoModelForCausalLM.from_config(dsv3_cfg, dtype=torch.float32)
    preserved = collect_dtype_preserved_names(dsv3_model)
    bias_key = "model.layers.1.mlp.gate.e_score_correction_bias"
    assert bias_key in preserved

    dsv3_weights = {
        "model.embed_tokens.weight": torch.randn((64, 128), dtype=torch.float32),
        "model.layers.0.self_attn.q_a_proj.weight": torch.randn((64, 128), dtype=torch.float32),
        bias_key: torch.tensor([0.1234567, -0.7654321], dtype=torch.float32),
    }
    out_dsv3 = tmp_path / "out_dsv3"
    export_quantized_hf_checkpoint(
        dsv3_weights.items(),
        hf_config_path=dsv3_cfg_dir,
        target_dir=out_dsv3,
        linear="FP8_BLOCK",
        device="cpu",
    )
    saved_dsv3 = _load_safetensors_dir(out_dsv3)
    assert saved_dsv3[bias_key].dtype == torch.float32
    assert torch.equal(saved_dsv3[bias_key], dsv3_weights[bias_key])


def test_veomni_quantized_export_carries_over_base_model_tensors_and_preserves_fp32_params(monkeypatch, tmp_path: Path):
    pytest.importorskip("compressed_tensors")
    monkeypatch.setattr(base_model_merger, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(base_model_merger, "hf_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "_resolve_export_device", lambda _d: torch.device("cpu"))

    fsdp_dir, _, q_key = _write_fp32_fsdp_and_hf_checkpoints(tmp_path)
    cfg = Qwen2Config.from_pretrained(fsdp_dir / "huggingface")
    meta_model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    meta_model._keep_in_fp32_modules_strict = ["input_layernorm"]

    # Base model contains an untrained MTP linear weight and MTP config field absent from training hf_model_config_path.
    base_dir = tmp_path / "veomni_base"
    base_dir.mkdir()
    cfg.save_pretrained(base_dir)
    base_cfg_path = base_dir / "config.json"
    base_cfg_json = json.loads(base_cfg_path.read_text(encoding="utf-8"))
    base_cfg_json["num_nextn_predict_layers"] = 1
    base_cfg_path.write_text(json.dumps(base_cfg_json), encoding="utf-8")
    base_writer = SafetensorsShardWriter(str(base_dir))
    untrained_mtp = torch.randn((128, 128), dtype=torch.float32)
    base_writer.add("mtp.layers.0.proj.weight", untrained_mtp)
    base_writer.close()

    monkeypatch.setattr(VeOmniModelMerger, "_build_meta_module", lambda self: meta_model)
    monkeypatch.setattr(VeOmniModelMerger, "_map_to_module_keys", lambda self, module, sd: {k: k for k in sd})
    monkeypatch.setattr(VeOmniModelMerger, "_iter_hf_weights", lambda self, module, tensors: iter(tensors))

    fake_veomni_ckpt = SimpleNamespace(get_checkpoint_tensor_converter=lambda _m: None)
    monkeypatch.setitem(sys.modules, "veomni", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "veomni.models", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "veomni.models.checkpoint", fake_veomni_ckpt)

    out_veomni = tmp_path / "veomni_fp8"
    run_model_merger(
        ModelMergerConfig(
            operation="merge",
            backend="veomni",
            local_dir=str(fsdp_dir),
            hf_model_config_path=str(fsdp_dir / "huggingface"),
            base_model_path=str(base_dir),
            target_dir=str(out_veomni),
            quant_linear="FP8_BLOCK",
            target_engine="vllm",
        )
    )
    saved = _load_safetensors_dir(out_veomni)
    assert saved[q_key].dtype == torch.float8_e4m3fn
    # Base carry-over tensor is yielded by VeOmniModelMerger.iter_hf_tensors() and narrowed to bfloat16.
    assert "mtp.layers.0.proj.weight" in saved
    assert saved["mtp.layers.0.proj.weight"].dtype == torch.bfloat16
    # Strict-FP32 module parameter from VeOmni meta_model stays float32!
    assert saved["model.layers.0.input_layernorm.weight"].dtype == torch.float32
    saved_veomni_cfg = json.loads((out_veomni / "config.json").read_text(encoding="utf-8"))
    assert saved_veomni_cfg["num_nextn_predict_layers"] == 1
