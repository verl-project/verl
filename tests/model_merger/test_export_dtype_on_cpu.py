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
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, Qwen2Config

from verl.model_merger import base_model_merger, veomni_model_merger
from verl.model_merger.base_model_merger import (
    ModelMergerConfig,
    SafetensorsShardWriter,
    generate_config_from_args,
    parse_args,
    resolve_export_dtype,
)
from verl.model_merger.fsdp_model_merger import FSDPModelMerger
from verl.model_merger.veomni_model_merger import VeOmniModelMerger


def _load_sharded_safetensors(model_dir: Path) -> dict[str, torch.Tensor]:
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


def _write_two_rank_fsdp_fp32_checkpoint(ckpt_dir: Path, *, tie_word_embeddings: bool = True):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = ckpt_dir / "huggingface"
    hf_dir.mkdir(parents=True, exist_ok=True)

    cfg = Qwen2Config(
        architectures=["Qwen2ForCausalLM"],
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=tie_word_embeddings,
    )
    cfg.save_pretrained(hf_dir)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    full_sd = {k: v.detach().clone().to(torch.float32) for k, v in model.state_dict().items()}
    # Inject sub-BF16-ULP difference that BF16 truncation destroys.
    q_key = "model.layers.0.self_attn.q_proj.weight"
    full_sd[q_key][0, 0] = torch.tensor(0.046870, dtype=torch.float32)
    full_sd[q_key][0, 1] = torch.tensor(0.046880, dtype=torch.float32)
    assert full_sd[q_key][0, 0].bfloat16() == full_sd[q_key][0, 1].bfloat16()

    # Non-DTensor 2-rank FSDP checkpoint: 1-D/2-D weights sharded on dim 0 when world_size==1 vs plain tensor replica;
    # here use world_size=1 plain tensors AND world_size=2 fake DTensor-free check on world_size=1, plus real DTensor
    # style shard test via world_size=1 so no distributed process group is required on CPU.
    (ckpt_dir / "fsdp_config.json").write_text(json.dumps({"FSDP_version": 2, "world_size": 1}), encoding="utf-8")
    torch.save(full_sd, ckpt_dir / "model_world_size_1_rank_0.pt")
    return cfg, full_sd, q_key


def test_parse_args_and_resolve_export_dtype(tmp_path: Path):
    args_default = parse_args(
        ["merge", "--backend", "fsdp", "--local_dir", str(tmp_path), "--target_dir", str(tmp_path / "out")]
    )
    cfg_default = generate_config_from_args(args_default)
    assert cfg_default.export_dtype == "bf16"
    assert cfg_default.resolved_export_dtype == torch.bfloat16

    for flag, expected in (
        ("fp32", torch.float32),
        ("float32", torch.float32),
        ("fp16", torch.float16),
        ("float16", torch.float16),
        ("bf16", torch.bfloat16),
        ("bfloat16", torch.bfloat16),
    ):
        args = parse_args(
            [
                "merge",
                "--backend",
                "veomni",
                "--dtype",
                flag,
                "--local_dir",
                str(tmp_path),
                "--target_dir",
                str(tmp_path / f"out_{flag}"),
            ]
        )
        cfg = generate_config_from_args(args)
        assert cfg.resolved_export_dtype == expected

    with pytest.raises(ValueError, match="Unsupported export dtype"):
        resolve_export_dtype("fp64")


@pytest.mark.parametrize(
    ("dtype_flag", "expected_dtype"),
    [
        ("bf16", torch.bfloat16),
        ("fp16", torch.float16),
        ("fp32", torch.float32),
    ],
)
def test_fsdp_model_merger_preserves_fp32_and_honors_export_dtype(
    monkeypatch, tmp_path: Path, dtype_flag: str, expected_dtype: torch.dtype
):
    ckpt_dir = tmp_path / "fsdp_ckpt"
    _, full_sd, q_key = _write_two_rank_fsdp_fp32_checkpoint(ckpt_dir, tie_word_embeddings=True)
    monkeypatch.setattr(base_model_merger, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(base_model_merger, "hf_tokenizer", lambda *a, **k: None)

    out_dir = tmp_path / f"merged_{dtype_flag}"
    merge_cfg = ModelMergerConfig(
        operation="merge",
        backend="fsdp",
        local_dir=str(ckpt_dir),
        hf_model_config_path=str(ckpt_dir / "huggingface"),
        target_dir=str(out_dir),
        export_dtype=dtype_flag,
    )
    merger = FSDPModelMerger(merge_cfg)

    # iter_hf_tensors() always yields native FP32 checkpoint weights before narrowing and omits tied aliases.
    raw_stream = dict(merger.iter_hf_tensors())
    assert "lm_head.weight" not in raw_stream
    assert raw_stream[q_key].dtype == torch.float32
    assert torch.equal(raw_stream[q_key], full_sd[q_key])

    merger.merge_and_save()
    saved_tensors = _load_sharded_safetensors(out_dir)
    assert "lm_head.weight" not in saved_tensors
    assert saved_tensors[q_key].dtype == expected_dtype
    if expected_dtype == torch.float32:
        assert torch.equal(saved_tensors[q_key], full_sd[q_key])
        assert saved_tensors[q_key][0, 0] != saved_tensors[q_key][0, 1]
    else:
        assert torch.equal(saved_tensors[q_key], full_sd[q_key].to(expected_dtype))

    reloaded_cfg = AutoConfig.from_pretrained(out_dir)
    assert getattr(reloaded_cfg, "dtype", None) == expected_dtype

    # Verify ``test`` operation validates cleanly at the selected dtype.
    test_cfg = ModelMergerConfig(
        operation="test",
        backend="fsdp",
        local_dir=str(ckpt_dir),
        hf_model_config_path=str(ckpt_dir / "huggingface"),
        test_hf_dir=str(out_dir),
        export_dtype=dtype_flag,
    )
    FSDPModelMerger(test_cfg).merge_and_save()


def test_veomni_model_merger_fp32_with_bf16_base_model_and_converter_guard(monkeypatch, tmp_path: Path):
    ckpt_dir = tmp_path / "veomni_ckpt"
    cfg, full_sd, q_key = _write_two_rank_fsdp_fp32_checkpoint(ckpt_dir, tie_word_embeddings=True)

    # Create a BF16 base model directory containing an extra untrained MTP tensor.
    base_dir = tmp_path / "base_bf16"
    base_dir.mkdir()
    cfg.save_pretrained(base_dir)
    base_writer = SafetensorsShardWriter(str(base_dir))
    for k, v in full_sd.items():
        if k == "lm_head.weight":
            continue
        base_writer.add(k, v.to(torch.bfloat16))
    untrained_mtp = torch.tensor([1.25, -0.5], dtype=torch.bfloat16)
    base_writer.add("mtp.head.weight", untrained_mtp)
    base_writer.close()

    meta_model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)

    monkeypatch.setattr(VeOmniModelMerger, "_build_meta_module", lambda self: meta_model)
    monkeypatch.setattr(
        VeOmniModelMerger,
        "_map_to_module_keys",
        lambda self, module, sd: {k: k for k in sd},
    )
    monkeypatch.setattr(
        VeOmniModelMerger,
        "_iter_hf_weights",
        lambda self, module, tensors: iter(tensors),
    )

    fake_veomni_ckpt = SimpleNamespace(get_checkpoint_tensor_converter=lambda _m: None)
    monkeypatch.setitem(__import__("sys").modules, "veomni", SimpleNamespace())
    monkeypatch.setitem(__import__("sys").modules, "veomni.models", SimpleNamespace())
    monkeypatch.setitem(__import__("sys").modules, "veomni.models.checkpoint", fake_veomni_ckpt)

    # 1. Explicit --dtype fp32 keeps exact FP32 master weights even when --base_model_path is BF16.
    out_fp32 = tmp_path / "veomni_fp32"
    out_fp32.mkdir()
    merger_fp32 = VeOmniModelMerger(
        ModelMergerConfig(
            operation="merge",
            backend="veomni",
            local_dir=str(ckpt_dir),
            hf_model_config_path=str(ckpt_dir / "huggingface"),
            base_model_path=str(base_dir),
            target_dir=str(out_fp32),
            export_dtype="fp32",
        ),
        io_workers=2,
        prefetch_tensors=2,
    )
    try:
        streamed = dict(merger_fp32.iter_hf_tensors())
        assert streamed[q_key].dtype == torch.float32
        assert torch.equal(streamed[q_key], full_sd[q_key])
        assert torch.equal(streamed["mtp.head.weight"], untrained_mtp)

        merger_fp32.merge_and_save()
    finally:
        merger_fp32.cleanup()

    saved_fp32 = _load_sharded_safetensors(out_fp32)
    assert saved_fp32[q_key].dtype == torch.float32
    assert torch.equal(saved_fp32[q_key], full_sd[q_key])
    assert saved_fp32["mtp.head.weight"].dtype == torch.float32
    assert AutoConfig.from_pretrained(out_fp32).dtype == torch.float32

    # 2. Default --dtype bf16 narrows to BF16 as before.
    out_bf16 = tmp_path / "veomni_bf16"
    out_bf16.mkdir()
    merger_bf16 = VeOmniModelMerger(
        ModelMergerConfig(
            operation="merge",
            backend="veomni",
            local_dir=str(ckpt_dir),
            hf_model_config_path=str(ckpt_dir / "huggingface"),
            base_model_path=str(base_dir),
            target_dir=str(out_bf16),
            export_dtype="bf16",
        ),
        io_workers=2,
        prefetch_tensors=2,
    )
    try:
        merger_bf16.merge_and_save()
    finally:
        merger_bf16.cleanup()
    saved_bf16 = _load_sharded_safetensors(out_bf16)
    assert saved_bf16[q_key].dtype == torch.bfloat16

    # 3. Converter-based models reject explicit --dtype fp32 rather than silently ignoring it.
    fake_converter = SimpleNamespace(export_weights=lambda _m: iter(()))
    fake_veomni_ckpt.get_checkpoint_tensor_converter = lambda _m: fake_converter
    monkeypatch.setattr(veomni_model_merger, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(veomni_model_merger, "get_device_id", lambda: 0)
    merger_conv = VeOmniModelMerger(
        ModelMergerConfig(
            operation="merge",
            backend="veomni",
            local_dir=str(ckpt_dir),
            hf_model_config_path=str(ckpt_dir / "huggingface"),
            base_model_path=str(base_dir),
            target_dir=str(tmp_path / "conv_err"),
            export_dtype="fp32",
        ),
        io_workers=1,
        prefetch_tensors=1,
    )
    try:
        with pytest.raises(ValueError, match="do not support --dtype='fp32'"):
            merger_conv.merge_and_save()
    finally:
        merger_conv.cleanup()


def test_megatron_model_merger_rejects_non_bf16_without_optimizer_reconstruction(tmp_path: Path):
    pytest.importorskip("megatron.bridge")
    from verl.model_merger.megatron_model_merger import MegatronModelMerger

    hf_dir = tmp_path / "model" / "huggingface"
    hf_dir.mkdir(parents=True)
    Qwen2Config(
        architectures=["Qwen2ForCausalLM"], vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1
    ).save_pretrained(hf_dir)
    with pytest.raises(NotImplementedError, match="currently exports model/dist_ckpt in bfloat16"):
        MegatronModelMerger(
            ModelMergerConfig(
                operation="merge",
                backend="megatron",
                local_dir=str(tmp_path),
                hf_model_config_path=str(hf_dir),
                target_dir=str(tmp_path / "out"),
                export_dtype="fp32",
            )
        )
