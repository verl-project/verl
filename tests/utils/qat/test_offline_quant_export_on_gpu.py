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

pytest.importorskip("compressed_tensors")

from safetensors import safe_open  # noqa: E402
from transformers import Qwen3MoeConfig  # noqa: E402

from verl.model_merger import base_model_merger  # noqa: E402
from verl.model_merger.__main__ import run_model_merger  # noqa: E402
from verl.model_merger.base_model_merger import ModelMergerConfig  # noqa: E402
from verl.workers.qat import offline_export  # noqa: E402
from verl.workers.qat.compressed_tensors import CompressedTensorsWeightQuantizer  # noqa: E402
from verl.workers.qat.offline_export import export_quantized_hf_checkpoint  # noqa: E402
from verl.workers.qat.quant_config import build_compressed_tensors_config  # noqa: E402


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


def _make_sub_bf16_ulp_fp32_matrix(rows: int, cols: int, *, seed: int) -> torch.Tensor:
    """Construct an FP32 matrix with values straddling FP8/FP4 midpoint boundaries that BF16 rounding flips."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Anchor block amax to exactly 448.0 (so FP8_BLOCK scale is 1.0 and MX E8M0 scale is 1.0 or 2.0)
    # and place interior elements near half-integer midpoints (e.g. 1.5 - 2e-4 vs BF16-rounded 1.5)
    # where BF16 truncation alters round-to-nearest-even quantization!
    mat = torch.randn((rows, cols), generator=gen, dtype=torch.float32) * 0.2
    # Include both FP4 midpoints (0.25, 0.75, 1.25, 1.75, 2.5, 3.5) and FP8 E4M3 midpoints under scale=1.0
    # (1.4375 lies halfway between 1.375 and 1.500; 1.4375 - 3e-4 rounds to 1.375 in FP32, while BF16 rounds
    # 1.4372 -> 1.4375 -> 1.500 under round-to-nearest-even!).
    half_midpoints = torch.tensor([0.25, 0.75, 1.25, 1.4375, 1.6875, 1.75, 2.5, 3.5], dtype=torch.float32)
    grid = half_midpoints[torch.arange(rows * cols) % len(half_midpoints)].reshape(rows, cols)
    # Offset by -3e-4: in FP32, 1.5 - 3e-4 = 1.4997 (< 1.5, rounds down), whereas BF16 rounds 1.4997 -> 1.5000!
    mat = grid - 3e-4
    mat[0, 0] = 6.0  # pins MXFP4 group amax=6.0 -> E8M0 scale=1.0
    if cols >= 128:
        mat[0, 1] = 448.0  # pins FP8_BLOCK / MXFP8 amax=448.0 -> scale=1.0
    return mat


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for TileLang FP8/FP4 kernel parity test")
@pytest.mark.parametrize(
    ("linear_scheme", "moe_scheme"),
    [
        ("FP8_BLOCK", "FP8_BLOCK"),
        ("MXFP8", "MXFP8"),
        (None, "MXFP4"),
        ("MXFP8", "MXFP4"),
    ],
)
def test_offline_fp32_quant_export_matches_online_rollout_bitwise_and_avoids_bf16_double_rounding(
    monkeypatch,
    tmp_path: Path,
    linear_scheme: str | None,
    moe_scheme: str,
):
    pytest.importorskip("tilelang")
    major, minor = torch.cuda.get_device_capability()
    if (linear_scheme in ("MXFP8", "MXFP4") or moe_scheme in ("MXFP8", "MXFP4")) and major < 9:
        pytest.skip(f"MXFP8/MXFP4 offline export requires SM90+ CUDA GPU, got SM{major}{minor}")
    if (major, minor) < (8, 9):
        pytest.skip(f"FP8 E4M3 TileLang kernel requires SM89+ CUDA GPU, got SM{major}{minor}")

    monkeypatch.setattr(base_model_merger, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(base_model_merger, "hf_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_tokenizer", lambda *a, **k: None)

    hf_cfg_dir = tmp_path / "hf_cfg"
    hf_cfg_dir.mkdir()
    cfg = Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        vocab_size=128,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=2,
        num_experts_per_tok=2,
        tie_word_embeddings=False,
    )
    cfg.save_pretrained(hf_cfg_dir)

    # Include dense linear, packed 3D routed experts, MoE router gate (DEFAULT_IGNORE), and norm/lm_head.
    fp32_weights: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn((128, 128), dtype=torch.float32),
        "model.layers.0.input_layernorm.weight": torch.ones((128,), dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": _make_sub_bf16_ulp_fp32_matrix(128, 128, seed=1),
        "model.layers.0.mlp.gate.weight": torch.randn((2, 128), dtype=torch.float32),
        "model.layers.0.mlp.experts.gate_up_proj": torch.stack(
            [
                _make_sub_bf16_ulp_fp32_matrix(256, 128, seed=2),
                _make_sub_bf16_ulp_fp32_matrix(256, 128, seed=3),
            ],
            dim=0,
        ),
        "model.layers.0.mlp.experts.down_proj": torch.stack(
            [
                _make_sub_bf16_ulp_fp32_matrix(128, 128, seed=4),
                _make_sub_bf16_ulp_fp32_matrix(128, 128, seed=5),
            ],
            dim=0,
        ),
        "lm_head.weight": torch.randn((128, 128), dtype=torch.float32),
    }

    out_direct = tmp_path / "direct_from_fp32"
    serve_meta = export_quantized_hf_checkpoint(
        fp32_weights.items(),
        hf_config_path=hf_cfg_dir,
        target_dir=out_direct,
        linear=linear_scheme,
        moe=moe_scheme,
        target_engine="vllm",
    )
    assert serve_meta["export_device"].startswith("cuda")
    saved_direct = _load_safetensors_dir(out_direct)

    # Compare against online rollout CompressedTensorsWeightQuantizer fed with FP32 CUDA tensors directly!
    ct_cfg = build_compressed_tensors_config(
        linear=linear_scheme,
        moe=moe_scheme,
        ignore=[],
        config_file=None,
    )
    online_quantizer = CompressedTensorsWeightQuantizer(ct_cfg)
    online_fp32_out = {k: v.detach().cpu() for k, v in online_quantizer((k, v.cuda()) for k, v in fp32_weights.items())}
    online_bf16_out = {
        k: v.detach().cpu()
        for k, v in online_quantizer((k, v.to(torch.bfloat16).cuda()) for k, v in fp32_weights.items())
    }

    assert set(saved_direct.keys()) == set(online_fp32_out.keys())
    quantized_differs_from_bf16_double_round = False
    for key, online_val in online_fp32_out.items():
        got = saved_direct[key]
        if online_val.dtype == torch.float32 and not key.endswith(".weight_scale"):
            # Unquantized pass-through weights are narrowed to non_quant_dtype (bfloat16) in the saved checkpoint.
            assert got.dtype == torch.bfloat16
            assert torch.equal(got, online_val.to(torch.bfloat16))
        else:
            assert got.dtype == online_val.dtype, f"Dtype mismatch for {key}: {got.dtype} != {online_val.dtype}"
            assert torch.equal(got, online_val), f"Offline export differed from online FP32 rollout quantizer for {key}"
            if not torch.equal(got, online_bf16_out[key]):
                quantized_differs_from_bf16_double_round = True

    assert quantized_differs_from_bf16_double_round, (
        "Direct FP32 -> Quantized export must preserve sub-BF16-ULP boundary values that BF16 double rounding loses"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for one-step FSDP -> GPU Quant test")
def test_model_merger_one_step_fsdp_fp32_to_gpu_quantized_hf(monkeypatch, tmp_path: Path):
    pytest.importorskip("tilelang")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (8, 9):
        pytest.skip(f"FP8 E4M3 TileLang kernel requires SM89+ CUDA GPU, got SM{major}{minor}")

    monkeypatch.setattr(base_model_merger, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(base_model_merger, "hf_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(offline_export, "hf_tokenizer", lambda *a, **k: None)

    ckpt_dir = tmp_path / "fsdp_ckpt"
    hf_dir = ckpt_dir / "huggingface"
    hf_dir.mkdir(parents=True)
    cfg = Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        vocab_size=128,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=2,
        num_experts_per_tok=2,
        tie_word_embeddings=False,
    )
    cfg.save_pretrained(hf_dir)

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    sd = {k: v.detach().clone().to(torch.float32) for k, v in model.state_dict().items()}
    (ckpt_dir / "fsdp_config.json").write_text(json.dumps({"FSDP_version": 2, "world_size": 1}), encoding="utf-8")
    torch.save(sd, ckpt_dir / "model_world_size_1_rank_0.pt")

    out_dir = tmp_path / "fsdp_direct_fp8"
    serve_meta = run_model_merger(
        ModelMergerConfig(
            operation="merge",
            backend="fsdp",
            local_dir=str(ckpt_dir),
            hf_model_config_path=str(hf_dir),
            target_dir=str(out_dir),
            quant_linear="FP8_BLOCK",
            quant_moe="FP8_BLOCK",
            target_engine="vllm",
        )
    )
    assert serve_meta is not None
    assert serve_meta["export_device"].startswith("cuda")
    saved = _load_safetensors_dir(out_dir)
    assert saved["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn
    assert saved["model.layers.0.self_attn.q_proj.weight_scale"].dtype == torch.float32
    assert saved["model.layers.0.mlp.gate.weight"].dtype == torch.bfloat16
