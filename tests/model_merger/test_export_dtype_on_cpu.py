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
from transformers import AutoConfig, AutoModelForCausalLM, Qwen2Config, Qwen3MoeConfig, Qwen3MoeForCausalLM

from verl.model_merger import base_model_merger, veomni_model_merger
from verl.model_merger.base_model_merger import (
    ModelMergerConfig,
    SafetensorsShardWriter,
    generate_config_from_args,
    parse_args,
    resolve_export_dtype,
)
from verl.model_merger.fsdp_model_merger import FSDPModelMerger, _iter_reverted_hf_tensors, _normalize_peft_key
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


def test_megatron_model_merger_rejects_non_bf16_without_optimizer_reconstruction(monkeypatch, tmp_path: Path):
    # Simulate --extra cpu environment where megatron.bridge is not installed.
    monkeypatch.setitem(__import__("sys").modules, "megatron.bridge", None)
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


@pytest.mark.parametrize(
    ("dtype_flag", "expected_dtype"),
    [
        ("fp32", torch.float32),
        ("bf16", torch.bfloat16),
    ],
)
def test_fsdp_model_merger_reverts_v5_moe_3d_weights_to_canonical_hf_keys(
    monkeypatch, tmp_path: Path, dtype_flag: str, expected_dtype: torch.dtype
):
    ckpt_dir = tmp_path / "qwen3_moe_ckpt"
    hf_dir = ckpt_dir / "huggingface"
    hf_dir.mkdir(parents=True)

    cfg = Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=2,
        num_experts_per_tok=1,
        tie_word_embeddings=True,
    )
    cfg.save_pretrained(hf_dir)

    model = Qwen3MoeForCausalLM(cfg).to(torch.float32)
    full_sd = {k: v.detach().clone().to(torch.float32) for k, v in model.state_dict().items()}
    # Confirm transformers v5 internal state_dict uses fused 3D expert tensors.
    fused_gu_key = "model.layers.0.mlp.experts.gate_up_proj"
    fused_down_key = "model.layers.0.mlp.experts.down_proj"
    assert fused_gu_key in full_sd and full_sd[fused_gu_key].ndim == 3
    assert fused_down_key in full_sd and full_sd[fused_down_key].ndim == 3

    # Inject sub-BF16-ULP FP32 difference into expert 0 gate_proj slice.
    full_sd[fused_gu_key][0, 0, 0] = torch.tensor(0.046870, dtype=torch.float32)
    full_sd[fused_gu_key][0, 0, 1] = torch.tensor(0.046880, dtype=torch.float32)
    model.load_state_dict(full_sd)

    ref_dir = tmp_path / f"ref_save_pretrained_{dtype_flag}"
    model.to(expected_dtype).save_pretrained(ref_dir)
    ref_tensors = _load_sharded_safetensors(ref_dir)

    (ckpt_dir / "fsdp_config.json").write_text(json.dumps({"FSDP_version": 2, "world_size": 1}), encoding="utf-8")
    torch.save(full_sd, ckpt_dir / "model_world_size_1_rank_0.pt")

    monkeypatch.setattr(base_model_merger, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(base_model_merger, "hf_tokenizer", lambda *a, **k: None)

    out_dir = tmp_path / f"merged_moe_{dtype_flag}"
    merger = FSDPModelMerger(
        ModelMergerConfig(
            operation="merge",
            backend="fsdp",
            local_dir=str(ckpt_dir),
            hf_model_config_path=str(hf_dir),
            target_dir=str(out_dir),
            export_dtype=dtype_flag,
        )
    )

    expected_expert_keys = {
        f"model.layers.0.mlp.experts.{idx}.{proj}.weight"
        for idx in range(2)
        for proj in ("gate_proj", "up_proj", "down_proj")
    }
    streamed = dict(merger.iter_hf_tensors())
    assert fused_gu_key not in streamed
    assert fused_down_key not in streamed
    assert "lm_head.weight" not in streamed
    assert expected_expert_keys.issubset(streamed.keys())
    for ek in expected_expert_keys:
        assert streamed[ek].ndim == 2
        assert streamed[ek].dtype == torch.float32

    merger.merge_and_save()
    saved_tensors = _load_sharded_safetensors(out_dir)
    assert set(saved_tensors.keys()) == set(ref_tensors.keys())
    assert fused_gu_key not in saved_tensors
    assert fused_down_key not in saved_tensors
    assert "lm_head.weight" not in saved_tensors
    for key, ref_val in ref_tensors.items():
        assert saved_tensors[key].shape == ref_val.shape
        assert saved_tensors[key].dtype == expected_dtype
        assert torch.equal(saved_tensors[key], ref_val)
    if expected_dtype == torch.float32:
        e0_gate = saved_tensors["model.layers.0.mlp.experts.0.gate_proj.weight"]
        assert e0_gate[0, 0] != e0_gate[0, 1]

    # Verify operation="test" passes cleanly against the merged canonical HF directory.
    FSDPModelMerger(
        ModelMergerConfig(
            operation="test",
            backend="fsdp",
            local_dir=str(ckpt_dir),
            hf_model_config_path=str(hf_dir),
            test_hf_dir=str(out_dir),
            export_dtype=dtype_flag,
        )
    ).merge_and_save()


def test_iter_reverted_hf_tensors_buffers_multi_source_siblings_only():
    from transformers.core_model_loading import Chunk, WeightConverter, revert_weight_conversion

    cfg = Qwen2Config(
        architectures=["Qwen2ForCausalLM"],
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    # Attach a forward 1->3 Chunk converter whose reverse is a 3->1 multi-source Concatenate converter.
    model._weight_conversions = [
        WeightConverter(
            source_patterns="self_attn.qkv_proj.weight",
            target_patterns=[
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
            ],
            operations=[Chunk(dim=0)],
        )
    ]
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    expected = revert_weight_conversion(model, dict(sd))
    assert "model.layers.0.self_attn.qkv_proj.weight" in expected
    assert "model.layers.0.self_attn.q_proj.weight" not in expected

    got = dict(_iter_reverted_hf_tensors(model, list(sd.items()), set(sd.keys())))
    assert set(got.keys()) == set(expected.keys())
    for k, v in expected.items():
        assert torch.equal(got[k], v)


def test_safetensors_shard_writer_cleans_stale_weights_and_unlinks_tmp_on_exception(tmp_path: Path):
    out_dir = tmp_path / "writer_target"
    out_dir.mkdir()

    # Seed stale single-file, PyTorch bin, and orphan safetensors shard artifacts alongside config.json.
    stale_files = [
        "model.safetensors",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        "pytorch_model-00001-of-00002.bin",
        "pytorch_model-00002-of-00002.bin",
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    ]
    for name in stale_files:
        (out_dir / name).write_bytes(b"stale")
    (out_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")

    with SafetensorsShardWriter(str(out_dir), max_shard_bytes=16) as writer:
        writer.add("a.weight", torch.ones(4, dtype=torch.float32))
        writer.add("b.weight", torch.zeros(4, dtype=torch.float32))
        weight_map = writer.close()

    assert set(weight_map.values()) == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }
    for stale in stale_files:
        assert not (out_dir / stale).exists(), f"Stale weight artifact {stale} was not removed"
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "model.safetensors.index.json").is_file()
    for active in set(weight_map.values()):
        assert (out_dir / active).is_file()

    # Mid-stream exception must shut down executor and unlink all .safetensors.tmp shards.
    err_dir = tmp_path / "writer_abort"
    err_dir.mkdir()
    with pytest.raises(RuntimeError, match="mid-stream failure"):
        with SafetensorsShardWriter(str(err_dir), max_shard_bytes=16) as abort_writer:
            abort_writer.add("a.weight", torch.ones(4, dtype=torch.float32))
            abort_writer.add("b.weight", torch.ones(4, dtype=torch.float32))  # flushes shard 1 (.tmp)
            raise RuntimeError("mid-stream failure")
    assert list(err_dir.glob("*.tmp")) == []
    assert list(err_dir.glob("*.safetensors")) == []


def test_fsdp_preserved_names_catch_strict_fp32_params_and_peft_prefixes(monkeypatch, tmp_path: Path):
    assert _normalize_peft_key("base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight") == (
        "model.layers.0.self_attn.q_proj.weight"
    )
    assert _normalize_peft_key("model.layers.0.base_layer_norm.weight") == "model.layers.0.base_layer_norm.weight"

    ckpt_dir = tmp_path / "fsdp_strict_fp32"
    cfg, full_sd, q_key = _write_two_rank_fsdp_fp32_checkpoint(ckpt_dir, tie_word_embeddings=True)
    monkeypatch.setattr(base_model_merger, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(base_model_merger, "hf_tokenizer", lambda *a, **k: None)

    merger = FSDPModelMerger(
        ModelMergerConfig(
            operation="merge",
            backend="fsdp",
            local_dir=str(ckpt_dir),
            hf_model_config_path=str(ckpt_dir / "huggingface"),
            target_dir=str(tmp_path / "out"),
            export_dtype="bf16",
        )
    )

    orig_from_config = AutoModelForCausalLM.from_config

    def _from_config_with_fp32_param(config, **kwargs):
        m = orig_from_config(config, **kwargs)
        # Simulate an explicit FP32 parameter (e.g. Mamba A_log / _keep_in_fp32_modules_strict).
        m.model.layers[0].self_attn.q_proj.weight = torch.nn.Parameter(
            m.model.layers[0].self_attn.q_proj.weight.to(torch.float32)
        )
        return m

    monkeypatch.setattr(AutoModelForCausalLM, "from_config", _from_config_with_fp32_param)
    _, _, preserved = merger._build_meta_model_and_key_sets(set(full_sd.keys()))
    assert q_key in preserved

    # Verify PEFT-prefixed shard keys also honor preserved_names in _iter_merged_shard_items.
    peft_key = "base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight"
    peft_sd = [{peft_key: full_sd[q_key].clone()}]
    merged_peft = dict(
        merger._iter_merged_shard_items(
            peft_sd,
            (1,),
            ("fsdp",),
            target_dtype=torch.bfloat16,
            preserved_names=preserved,
        )
    )
    assert merged_peft[peft_key].dtype == torch.float32
    assert torch.equal(merged_peft[peft_key], full_sd[q_key])


def test_veomni_preserves_base_config_fields_and_avoids_fp32_double_cast(monkeypatch, tmp_path: Path):
    ckpt_dir = tmp_path / "veomni_base_preserve_ckpt"
    cfg, full_sd, q_key = _write_two_rank_fsdp_fp32_checkpoint(ckpt_dir, tie_word_embeddings=True)
    # Training hf_model_config_path has num_nextn_predict_layers=0, whereas base_model_path has 1.
    train_cfg_path = ckpt_dir / "huggingface" / "config.json"
    train_cfg_json = json.loads(train_cfg_path.read_text(encoding="utf-8"))
    train_cfg_json["num_nextn_predict_layers"] = 0
    train_cfg_path.write_text(json.dumps(train_cfg_json), encoding="utf-8")

    base_dir = tmp_path / "base_mixed_dtype"
    base_dir.mkdir()
    cfg.save_pretrained(base_dir)
    base_cfg_path = base_dir / "config.json"
    base_cfg_json = json.loads(base_cfg_path.read_text(encoding="utf-8"))
    base_cfg_json["num_nextn_predict_layers"] = 1
    base_cfg_path.write_text(json.dumps(base_cfg_json), encoding="utf-8")

    # Store q_key in FP32 in the base checkpoint (not in preserved_names) and other weights in BF16.
    with SafetensorsShardWriter(str(base_dir)) as base_writer:
        for k, v in full_sd.items():
            if k == "lm_head.weight":
                continue
            base_writer.add(k, v if k == q_key else v.to(torch.bfloat16))
        base_writer.close()

    meta_model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    monkeypatch.setattr(VeOmniModelMerger, "_build_meta_module", lambda self: meta_model)
    monkeypatch.setattr(VeOmniModelMerger, "_map_to_module_keys", lambda self, module, sd: {k: k for k in sd})
    monkeypatch.setattr(VeOmniModelMerger, "_iter_hf_weights", lambda self, module, tensors: iter(tensors))

    fake_veomni_ckpt = SimpleNamespace(get_checkpoint_tensor_converter=lambda _m: None)
    monkeypatch.setitem(__import__("sys").modules, "veomni", SimpleNamespace())
    monkeypatch.setitem(__import__("sys").modules, "veomni.models", SimpleNamespace())
    monkeypatch.setitem(__import__("sys").modules, "veomni.models.checkpoint", fake_veomni_ckpt)

    out_dir = tmp_path / "veomni_default_bf16_out"
    out_dir.mkdir()
    merger = VeOmniModelMerger(
        ModelMergerConfig(
            operation="merge",
            backend="veomni",
            local_dir=str(ckpt_dir),
            hf_model_config_path=str(ckpt_dir / "huggingface"),
            base_model_path=str(base_dir),
            target_dir=str(out_dir),
            export_dtype="bf16",
        ),
        io_workers=2,
        prefetch_tensors=2,
    )
    try:
        merger.merge_and_save()
    finally:
        merger.cleanup()

    saved = _load_sharded_safetensors(out_dir)
    # q_key was FP32 in base_model_path: must remain exact FP32 without fp32 -> bf16 -> fp32 truncation!
    assert saved[q_key].dtype == torch.float32
    assert torch.equal(saved[q_key], full_sd[q_key])
    assert saved[q_key][0, 0] != saved[q_key][0, 1]

    saved_cfg_json = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg_json["num_nextn_predict_layers"] == 1
    assert AutoConfig.from_pretrained(out_dir).dtype == torch.bfloat16
