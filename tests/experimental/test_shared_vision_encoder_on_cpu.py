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
"""CPU unit & numerical-equivalence tests for Shared Vision Encoder (Path A)."""

import os

import pytest
import torch
from hydra import compose, initialize_config_dir
from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from verl.experimental.shared_vision_encoder import (
    LocalVisionEncoder,
    PrecomputedMMResult,
    compute_mm_hash,
    get_vision_encoder_adapter,
)
from verl.utils.tensor.model import extract_multi_modal_inputs
from verl.workers.config import HFModelConfig, SharedVisionEncoderConfig
from verl.workers.engine.fsdp.models.vlm import patch_vlm_model


def _build_tiny_qwen2_5_vl_config() -> Qwen2_5_VLConfig:
    return Qwen2_5_VLConfig(
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "in_chans": 3,
            "out_hidden_size": 128,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "window_size": 28,
            "fullatt_block_indexes": [1],
            "tokens_per_second": 2,
        },
        text_config={
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 512,
            "rope_scaling": {"type": "mrope", "mrope_section": [4, 6, 6]},
        },
        image_token_id=200,
        video_token_id=201,
        vision_start_token_id=202,
        vision_end_token_id=203,
        vision_token_id=204,
    )


def test_hydra_config_loads_shared_vision_encoder():
    config_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../verl/trainer/config")
    )
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(
            config_name="ppo_trainer",
            overrides=[
                "actor_rollout_ref.model.path=/tmp/dummy",
                "actor_rollout_ref.model.shared_vision_encoder.enable=True",
                "actor_rollout_ref.model.shared_vision_encoder.num_workers=2",
                "actor_rollout_ref.model.shared_vision_encoder.device=cpu",
            ],
        )
    sve = cfg.actor_rollout_ref.model.shared_vision_encoder
    assert sve.enable is True
    assert sve.num_workers == 2
    assert sve.device == "cpu"
    assert sve.strip_train_vision_tower is True

    dc = SharedVisionEncoderConfig(enable=True, num_workers=2, device="cpu")
    assert dc.enable is True
    assert "shared_vision_encoder" in HFModelConfig._mutable_fields


def test_vllm_cli_accepts_enable_mm_embeds(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.platforms import current_platform

    if not getattr(current_platform, "device_type", ""):
        monkeypatch.setattr(current_platform, "device_type", "cpu")
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from verl.workers.rollout.vllm.utils.vllm_utils import build_cli_args_from_config

    cli = ["serve", "/tmp/dummy"] + build_cli_args_from_config({"enable_mm_embeds": True})
    assert "--enable_mm_embeds" in cli
    parser = FlexibleArgumentParser()
    subparsers = parser.add_subparsers(dest="subparser")
    cmd = ServeSubcommand()
    cmd.subparser_init(subparsers)
    parsed = parser.parse_args(cli)
    assert parsed.enable_mm_embeds is True


def test_stripped_visual_forward_and_backward_bit_exact():
    """Verify full Qwen2.5-VL vs stripped-visual + mm_encoder_outputs produces bit-identical logits & LLM grads."""
    torch.manual_seed(42)
    cfg = _build_tiny_qwen2_5_vl_config()
    cfg._attn_implementation = "sdpa"
    cfg.vision_config._attn_implementation = "sdpa"
    cfg.text_config._attn_implementation = "sdpa"

    full_model = Qwen2_5_VLForConditionalGeneration(cfg).to(dtype=torch.float32).eval()
    stripped_model = Qwen2_5_VLForConditionalGeneration(cfg).to(dtype=torch.float32).eval()
    stripped_model.load_state_dict(full_model.state_dict())

    adapter = get_vision_encoder_adapter("qwen2_5_vl")

    # 1 image with grid_thw=[1, 4, 4] -> 16 raw patches -> 16 // 4 = 4 merged image tokens
    image_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)
    patch_dim = 3 * 2 * 14 * 14
    pixel_values = torch.randn(16, patch_dim, dtype=torch.float32)

    # Encode once with standalone LocalVisionEncoder wrapping full_model's visual tower
    local_enc = LocalVisionEncoder(
        model_path="",
        dtype="float32",
        device="cpu",
        vision_tower=full_model.model.visual,
        model_type="qwen2_5_vl",
    )
    image_embeds, elapsed = local_enc.encode_images(pixel_values, image_grid_thw)
    assert image_embeds.shape == (4, 128)
    assert elapsed >= 0.0
    assert local_enc.get_stats()["num_calls"] == 1

    # Strip visual tower from training model
    stripped_names = adapter.strip_vision_tower(stripped_model)
    assert stripped_names == ["model.visual"]
    assert stripped_model.model.visual is None

    # Build a sequence containing 4 image_token_id placeholders
    input_ids = torch.tensor([[10, 202, 200, 200, 200, 200, 203, 15, 22, 31]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    # 3D M-RoPE position_ids: (3, B, S)
    pos_1d = torch.arange(input_ids.shape[1], dtype=torch.long).view(1, 1, -1)
    position_ids = pos_1d.expand(3, 1, -1).clone()

    # Apply verl's mixed-batch VLM patch too so we verify the stripped visual guard!
    patch_vlm_model("qwen2_5_vl", ulysses_sp_size=1)

    # Forward + backward on full model (freeze visual so only LLM grads are compared)
    full_model.train()
    for p in full_model.model.visual.parameters():
        p.requires_grad_(False)
    out_full = full_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
    )
    out_full.logits.sum().backward()

    # Forward + backward on stripped model with precomputed mm_encoder_outputs
    stripped_model.train()
    mmi = extract_multi_modal_inputs([{"image_embeds": image_embeds, "image_grid_thw": image_grid_thw}])
    mm_enc = adapter.build_hf_mm_encoder_outputs(mmi.pop("image_embeds"))
    out_stripped = stripped_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        mm_encoder_outputs=mm_enc,
        **mmi,
    )
    out_stripped.logits.sum().backward()

    max_logit_diff = (out_full.logits - out_stripped.logits).abs().max().item()
    assert max_logit_diff == 0.0, f"Expected bit-exact logits, got max diff {max_logit_diff}"

    # Verify every LLM parameter gradient matches bit-for-bit
    full_grads = {n: p.grad for n, p in full_model.named_parameters() if p.grad is not None}
    stripped_grads = {n: p.grad for n, p in stripped_model.named_parameters() if p.grad is not None}
    assert set(full_grads.keys()) == set(stripped_grads.keys())
    for name in full_grads:
        diff = (full_grads[name] - stripped_grads[name]).abs().max().item()
        assert diff == 0.0, f"Grad mismatch on {name}: {diff}"

    # Also verify pure-text microbatch does NOT crash on stripped model with verl vlm patch!
    text_only_ids = torch.tensor([[10, 11, 12, 13, 14]], dtype=torch.long)
    text_only_pos = torch.arange(5, dtype=torch.long).view(1, 1, 5).expand(3, 1, 5).clone()
    out_text = stripped_model(
        input_ids=text_only_ids,
        attention_mask=torch.ones_like(text_only_ids),
        position_ids=text_only_pos,
    )
    assert out_text.logits.shape == (1, 5, 256)


def test_precomputed_result_payloads_and_microbatch_concat():
    emb1 = torch.randn(4, 128, dtype=torch.bfloat16)
    thw1 = torch.tensor([[1, 4, 4]], dtype=torch.long)
    emb2 = torch.randn(6, 128, dtype=torch.bfloat16)
    thw2 = torch.tensor([[1, 4, 6]], dtype=torch.long)

    r1 = PrecomputedMMResult(
        prompt_ids=[1, 200, 200, 200, 200, 2],
        image_embeds=emb1,
        image_grid_thw=thw1,
        has_mm_token_type_ids=True,
        mm_hash=compute_mm_hash(torch.randn(16, 4), thw1),
    )
    r2 = PrecomputedMMResult(
        prompt_ids=[1, 200, 200, 200, 200, 200, 200, 2],
        image_embeds=emb2,
        image_grid_thw=thw2,
        has_mm_token_type_ids=True,
    )

    vllm_payload = r1.to_vllm_image_data()
    assert set(vllm_payload.keys()) == {"image_embeds", "image_grid_thw"}
    assert vllm_payload["image_embeds"].shape == (4, 128)

    mmi1 = r1.to_training_multi_modal_inputs()
    mmi2 = r2.to_training_multi_modal_inputs()
    assert mmi1.pop("_sve_has_mm_token_type_ids") is True
    assert mmi2.pop("_sve_has_mm_token_type_ids") is True

    merged = extract_multi_modal_inputs([mmi1, mmi2])
    assert merged["image_embeds"].shape == (10, 128)
    assert merged["image_grid_thw"].shape == (2, 3)


@pytest.mark.skipif(
    not os.path.isdir(os.environ.get("VERL_TEST_QWEN2_5_VL_PATH", "")),
    reason="Real Qwen2.5-VL-7B-Instruct weights not present",
)
def test_real_qwen2_5_vl_standalone_vision_tower_load_and_encode():
    """Verify shard-selective standalone vision tower loading on real Qwen2.5-VL-7B-Instruct weights."""
    model_path = os.environ["VERL_TEST_QWEN2_5_VL_PATH"]
    hf_config = AutoConfig.from_pretrained(model_path)
    enc = LocalVisionEncoder(model_path=model_path, dtype="bfloat16", device="cpu")
    assert enc.model_type == "qwen2_5_vl"

    # Load 1 real Geometry3K image if available, else synthetic PIL image
    from PIL import Image

    img = Image.new("RGB", (224, 224), color=(120, 80, 200))
    processor = AutoProcessor.from_pretrained(model_path)
    inputs = processor(text=["<|vision_start|><|image_pad|><|vision_end|>hi"], images=[img], return_tensors="pt")
    embeds, elapsed = enc.encode_images(inputs["pixel_values"], inputs["image_grid_thw"])
    expected_tokens = int(inputs["image_grid_thw"].prod(-1).sum().item()) // (
        hf_config.vision_config.spatial_merge_size**2
    )
    assert embeds.shape == (expected_tokens, hf_config.text_config.hidden_size)
    assert embeds.dtype == torch.bfloat16
    assert torch.isfinite(embeds).all()
    print(f"Real Qwen2.5-VL-7B standalone ViT CPU encode OK: shape={tuple(embeds.shape)}, time={elapsed:.2f}s")


def _build_tiny_qwen3_vl_moe_config():
    from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeConfig

    return Qwen3VLMoeConfig(
        vision_config={
            "depth": 3,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "in_channels": 3,
            "out_hidden_size": 128,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 64,
            "deepstack_visual_indexes": [0, 1],
        },
        text_config={
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "moe_intermediate_size": 64,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "norm_topk_prob": True,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "max_position_embeddings": 512,
            "rope_scaling": {"rope_type": "default", "mrope_section": [4, 6, 6], "mrope_interleaved": True},
        },
        image_token_id=200,
        video_token_id=201,
        vision_start_token_id=202,
        vision_end_token_id=203,
    )


def test_qwen3_vl_moe_deepstack_stripped_forward_and_backward_bit_exact():
    """Verify full Qwen3-VL-MoE (with DeepStack) vs stripped + Path B-1 prefetcher is bit-exact."""
    from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeForConditionalGeneration
    from verl.experimental.shared_vision_encoder import (
        InMemoryEmbeddingStore,
        LocalEmbeddingCache,
        SharedEmbeddingPrefetcher,
    )

    torch.manual_seed(7)
    cfg = _build_tiny_qwen3_vl_moe_config()
    cfg._attn_implementation = "sdpa"
    cfg.vision_config._attn_implementation = "sdpa"
    cfg.text_config._attn_implementation = "sdpa"

    full_model = Qwen3VLMoeForConditionalGeneration(cfg).to(dtype=torch.float32).eval()
    stripped_model = Qwen3VLMoeForConditionalGeneration(cfg).to(dtype=torch.float32).eval()
    stripped_model.load_state_dict(full_model.state_dict())

    adapter = get_vision_encoder_adapter("qwen3_vl_moe")
    image_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)
    patch_dim = 3 * 2 * 16 * 16
    pixel_values = torch.randn(16, patch_dim, dtype=torch.float32)

    packed_embeds = adapter.encode_images(full_model.model.visual, pixel_values, image_grid_thw)
    assert packed_embeds.shape == (4, 128 * 3), f"Unexpected packed shape: {packed_embeds.shape}"

    stripped = adapter.strip_vision_tower(stripped_model)
    assert stripped == ["model.visual"]
    assert stripped_model.model.visual is None

    store = InMemoryEmbeddingStore()
    cache = LocalEmbeddingCache()
    key = "sve:qwen3_vl_moe:test_img_0"
    assert store.put_if_absent(key, packed_embeds) is True
    assert store.put_if_absent(key, packed_embeds) is False

    input_ids = torch.tensor([[10, 202, 200, 200, 200, 200, 203, 11, 12, 13]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    pos_1d = torch.arange(input_ids.shape[1], dtype=torch.long).view(1, 1, -1)
    position_ids = pos_1d.expand(3, 1, -1).clone()

    patch_vlm_model("qwen3_vl_moe", ulysses_sp_size=1)

    full_model.train()
    for p in full_model.model.visual.parameters():
        p.requires_grad_(False)
    out_full = full_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
    )
    out_full.logits.sum().backward()

    stripped_model.train()
    mb = {"multi_modal_inputs": [{"mm_embed_key": key, "image_grid_thw": image_grid_thw}]}
    prefetcher = SharedEmbeddingPrefetcher([mb], store=store, local_cache=cache, device="cpu", prefetch_depth=2)
    items = list(prefetcher)
    assert len(items) == 1
    _, _, prefetched_embeds = items[0]
    mmi = extract_multi_modal_inputs(mb["multi_modal_inputs"])
    assert mmi.pop("mm_embed_key") == [key]
    mm_enc = adapter.build_hf_mm_encoder_outputs(prefetched_embeds, hf_config=cfg)
    out_stripped = stripped_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        mm_encoder_outputs=mm_enc,
        **mmi,
    )
    out_stripped.logits.sum().backward()

    max_logit_diff = (out_full.logits - out_stripped.logits).abs().max().item()
    assert max_logit_diff == 0.0, f"Expected bit-exact Qwen3-VL-MoE DeepStack logits, got {max_logit_diff}"

    full_grads = {n: p.grad for n, p in full_model.named_parameters() if p.grad is not None}
    stripped_grads = {n: p.grad for n, p in stripped_model.named_parameters() if p.grad is not None}
    assert set(full_grads.keys()) == set(stripped_grads.keys())
    for name in full_grads:
        diff = (full_grads[name] - stripped_grads[name]).abs().max().item()
        assert diff == 0.0, f"Grad mismatch on {name}: {diff}"

    text_ids = torch.tensor([[10, 11, 12, 13, 14]], dtype=torch.long)
    text_pos = torch.arange(5, dtype=torch.long).view(1, 1, 5).expand(3, 1, 5).clone()
    out_text = stripped_model(input_ids=text_ids, attention_mask=torch.ones_like(text_ids), position_ids=text_pos)
    assert out_text.logits.shape == (1, 5, 256)


def test_path_b1_singleflight_dedup_prefetcher_and_fallback():
    """Verify Singleflight coalescing, cross-stage cache reuse, and Cache Miss fallback."""
    import asyncio
    from verl.experimental.shared_vision_encoder import (
        InMemoryEmbeddingStore,
        LocalEmbeddingCache,
        SharedEmbeddingPrefetcher,
        VisionEncoderClient,
    )

    calls = {"count": 0}
    expected = torch.randn(12, 64, dtype=torch.bfloat16)

    class _FakeRemoteFn:
        async def remote(self, pv, grid):
            calls["count"] += 1
            await asyncio.sleep(0.02)
            return expected, 0.02

    class _FakeWorker:
        encode_images = _FakeRemoteFn()

    client = VisionEncoderClient([_FakeWorker()])
    store = InMemoryEmbeddingStore()

    async def _run_concurrent():
        pv = torch.randn(48, 8)
        grid = torch.tensor([[1, 4, 12]], dtype=torch.long)
        return await asyncio.gather(
            *[
                client.encode_images_singleflight("k0", pv, grid, store=store, store_key="k0")
                for _ in range(8)
            ]
        )

    results = asyncio.run(_run_concurrent())
    assert calls["count"] == 1
    assert client.singleflight_coalesced == 7
    assert len(store) == 1
    assert all(torch.equal(r[0], expected) for r in results)

    cache = LocalEmbeddingCache(max_bytes=1024 * 1024)
    mb = {"multi_modal_inputs": [{"mm_embed_key": "k0"} for _ in range(4)]}
    pf1 = SharedEmbeddingPrefetcher([mb], store=store, local_cache=cache, device="cpu", prefetch_depth=2)
    out1 = list(pf1)
    assert out1[0][2].shape == (48, 64)
    assert pf1.stats.total_refs == 4
    assert pf1.stats.unique_microbatch_keys == 1
    assert pf1.stats.store_fetches == 1
    assert pf1.stats.cache_misses == 1

    pf2 = SharedEmbeddingPrefetcher([mb], store=store, local_cache=cache, device="cpu", prefetch_depth=2)
    out2 = list(pf2)
    assert torch.equal(out1[0][2], out2[0][2])
    assert pf2.stats.store_fetches == 0
    assert pf2.stats.cache_hits == 1

    store.clear(["k0"])
    cache.clear()
    pf3 = SharedEmbeddingPrefetcher(
        [mb],
        store=store,
        local_cache=cache,
        device="cpu",
        prefetch_depth=2,
        miss_fallback_fn=lambda missing: {k: expected for k in missing},
    )
    out3 = list(pf3)
    assert torch.equal(out3[0][2], out1[0][2])
    assert pf3.stats.fallback_recomputes == 1
    assert len(store) == 1


def test_checkpoint_reattach_frozen_vision_weights(tmp_path):
    """Verify stripped frozen visual.* weights are re-attached cleanly from base checkpoint."""
    from safetensors.torch import save_file
    from verl.experimental.shared_vision_encoder import iter_reattached_frozen_vision_weights

    base_sd = {
        "model.visual.blocks.0.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.visual.merger.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "model.language_model.embed_tokens.weight": torch.randn(16, 8, dtype=torch.bfloat16),
    }
    save_file(base_sd, str(tmp_path / "model.safetensors"))

    reattached = dict(
        iter_reattached_frozen_vision_weights(
            str(tmp_path),
            "qwen3_vl_moe",
            already_written_keys={"model.language_model.embed_tokens.weight"},
        )
    )
    assert set(reattached.keys()) == {"model.visual.blocks.0.weight", "model.visual.merger.weight"}
    for k, v in reattached.items():
        assert torch.equal(v, base_sd[k])


@pytest.mark.skipif(
    not os.path.isdir(os.environ.get("VERL_TEST_QWEN3_VL_MOE_PATH", "")),
    reason="Real Qwen3-VL-30B-A3B-Instruct weights not present",
)
def test_real_qwen3_vl_30b_a3b_standalone_vision_tower_load_and_encode():
    """Verify single-shard standalone loading & packed DeepStack encoding on Qwen3-VL-30B-A3B."""
    from PIL import Image

    model_path = os.environ["VERL_TEST_QWEN3_VL_MOE_PATH"]
    hf_config = AutoConfig.from_pretrained(model_path)
    enc = LocalVisionEncoder(model_path=model_path, dtype="bfloat16", device="cpu")
    assert enc.model_type == "qwen3_vl_moe"

    img = Image.new("RGB", (320, 256), color=(64, 128, 220))
    processor = AutoProcessor.from_pretrained(model_path)
    inputs = processor(text=["<|vision_start|><|image_pad|><|vision_end|>hi"], images=[img], return_tensors="pt")
    packed, elapsed = enc.encode_images(inputs["pixel_values"], inputs["image_grid_thw"])
    expected_tokens = int(inputs["image_grid_thw"].prod(-1).sum().item()) // (
        hf_config.vision_config.spatial_merge_size**2
    )
    num_ds = len(hf_config.vision_config.deepstack_visual_indexes)
    expected_dim = hf_config.vision_config.out_hidden_size * (1 + num_ds)
    assert packed.shape == (expected_tokens, expected_dim)
    assert packed.dtype == torch.bfloat16
    assert torch.isfinite(packed).all()

    adapter = get_vision_encoder_adapter("qwen3_vl_moe")
    mm_enc = adapter.build_hf_mm_encoder_outputs(packed, hf_config=hf_config)
    assert mm_enc["image"].pooler_output[0].shape == (expected_tokens, hf_config.vision_config.out_hidden_size)
    assert len(mm_enc["image"].deepstack_features) == num_ds
    assert all(
        feat[0].shape == (expected_tokens, hf_config.vision_config.out_hidden_size)
        for feat in mm_enc["image"].deepstack_features
    )
    print(f"Real Qwen3-VL-30B-A3B standalone ViT CPU encode OK: packed={tuple(packed.shape)}, time={elapsed:.2f}s")


def test_path_b3_shm_ec_cache_publish_load_and_cleanup(tmp_path):
    """Path B-3: verify atomic publish, multi-image splitting, dedup, and step-end cleanup."""
    import safetensors.torch
    from verl.experimental.shared_vision_encoder import (
        PrecomputedMMResult,
        ec_item_filepath,
        publish_prompt_embeds_to_ec_cache,
        remove_prompt_embeds_from_ec_cache,
    )

    storage = str(tmp_path / "ec_shm")

    # 1. Single-image DeepStack packed tensor [80, 8192]
    key1 = "sve:qwen3_vl_moe:deadbeef01"
    emb1 = torch.randn(80, 128, dtype=torch.bfloat16)
    grid1 = torch.tensor([[1, 16, 20]], dtype=torch.long)  # 320 patches / 4 = 80 tokens
    uuids1 = publish_prompt_embeds_to_ec_cache(storage, key1, emb1, grid1)
    assert uuids1 == [key1]
    loaded1 = safetensors.torch.load_file(ec_item_filepath(storage, key1), device="cpu")["ec_cache"]
    assert torch.equal(loaded1, emb1)

    # PrecomputedMMResult metadata-only rollout payload omits image_embeds (~24 bytes instead of 32 MB)
    res = PrecomputedMMResult(
        prompt_ids=[1, 2, 3],
        image_embeds=emb1,
        image_grid_thw=grid1,
        mm_embed_key=key1,
        ec_image_uuids=uuids1,
    )
    meta_payload = res.to_vllm_image_data(metadata_only=True)
    assert set(meta_payload.keys()) == {"image_grid_thw"}
    assert "image_embeds" not in meta_payload
    assert res.to_vllm_multi_modal_uuids() == {"image": [key1]}
    assert "mm_embed_key" in res.to_training_multi_modal_inputs()

    # Inline training storage + EC transfer rollout keeps inline image_embeds for training
    res_inline_ec = PrecomputedMMResult(
        prompt_ids=[1, 2, 3],
        image_embeds=emb1,
        image_grid_thw=grid1,
        mm_embed_key=None,
        ec_cache_key=key1,
        ec_image_uuids=uuids1,
    )
    assert set(res_inline_ec.to_vllm_image_data(metadata_only=True).keys()) == {"image_grid_thw"}
    assert res_inline_ec.to_vllm_multi_modal_uuids() == {"image": [key1]}
    train_inline_mmi = res_inline_ec.to_training_multi_modal_inputs()
    assert "image_embeds" in train_inline_mmi and "mm_embed_key" not in train_inline_mmi

    # 2. Multi-image prompt (K=2): splits [10, 128] into [4, 128] and [6, 128]
    key2 = "sve:qwen3_vl_moe:deadbeef02"
    emb2 = torch.randn(10, 128, dtype=torch.bfloat16)
    grid2 = torch.tensor([[1, 4, 4], [1, 6, 4]], dtype=torch.long)  # 16/4=4, 24/4=6
    uuids2 = publish_prompt_embeds_to_ec_cache(storage, key2, emb2, grid2)
    assert uuids2 == [f"{key2}__img0", f"{key2}__img1"]
    l0 = safetensors.torch.load_file(ec_item_filepath(storage, uuids2[0]), device="cpu")["ec_cache"]
    l1 = safetensors.torch.load_file(ec_item_filepath(storage, uuids2[1]), device="cpu")["ec_cache"]
    assert torch.equal(l0, emb2[:4])
    assert torch.equal(l1, emb2[4:])

    # 3. Step-end cleanup removes both single-image and multi-image files
    removed = remove_prompt_embeds_from_ec_cache(storage, [key1, key2])
    assert removed == 3
    assert not os.path.exists(ec_item_filepath(storage, key1))
    assert not os.path.exists(ec_item_filepath(storage, uuids2[0]))
    assert not os.path.exists(ec_item_filepath(storage, uuids2[1]))


def test_path_b3_vllm_ec_connector_lifecycle_and_cli(tmp_path, monkeypatch):
    """Path B-3: verify stock vLLM CLI parses VerlSharedECConnector and runs scheduler+worker load."""
    pytest.importorskip("vllm.config.ec_transfer")
    from vllm.platforms import current_platform

    if not getattr(current_platform, "device_type", ""):
        monkeypatch.setattr(current_platform, "device_type", "cpu")
    import json
    from types import SimpleNamespace

    from vllm.config.ec_transfer import ECTransferConfig
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
    from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    from verl.experimental.shared_vision_encoder import publish_prompt_embeds_to_ec_cache
    from verl.experimental.shared_vision_encoder.vllm_ec_connector import VerlSharedECConnector

    storage = str(tmp_path / "ec_vllm")
    ec_cfg_dict = {
        "ec_connector": "VerlSharedECConnector",
        "ec_role": "ec_consumer",
        "ec_connector_module_path": "verl.experimental.shared_vision_encoder.vllm_ec_connector",
        "ec_connector_extra_config": {"shared_storage_path": storage},
    }

    # 1. Stock vLLM CLI parser accepts --ec-transfer-config
    parser = FlexibleArgumentParser()
    subparsers = parser.add_subparsers(dest="subparser")
    ServeSubcommand().subparser_init(subparsers)
    parsed = parser.parse_args(
        ["serve", "dummy-model", "--enable-mm-embeds", "--ec-transfer-config", json.dumps(ec_cfg_dict)]
    )
    assert parsed.enable_mm_embeds is True
    assert parsed.ec_transfer_config is not None
    assert parsed.ec_transfer_config.ec_connector == "VerlSharedECConnector"
    assert parsed.ec_transfer_config.is_ec_consumer is True

    # 2. ECConnectorFactory dynamically resolves VerlSharedECConnector without modifying vLLM
    ec_config = ECTransferConfig(**ec_cfg_dict)
    cls = ECConnectorFactory.get_connector_class(ec_config)
    assert cls is VerlSharedECConnector

    # 3. Publish embedding and run full Scheduler -> Worker load + repeat cache-hit skip
    key = "sve:qwen3_vl_moe:cafebabe99"
    expected = torch.randn(64, 128, dtype=torch.bfloat16)
    grid = torch.tensor([[1, 16, 16]], dtype=torch.long)
    publish_prompt_embeds_to_ec_cache(storage, key, expected, grid)

    fake_vllm_config = SimpleNamespace(ec_transfer_config=ec_config)
    sched_conn = VerlSharedECConnector(fake_vllm_config, ECConnectorRole.SCHEDULER)
    worker_conn = VerlSharedECConnector(fake_vllm_config, ECConnectorRole.WORKER)
    worker_conn._resolve_worker_device = staticmethod(lambda: "cpu")  # CPU-only unit test

    assert sched_conn.has_cache_item(key) is True
    assert sched_conn.has_cache_item("nonexistent_key") is False

    fake_req = SimpleNamespace(
        mm_features=[SimpleNamespace(identifier=key)],
        get_num_encoder_embeds=lambda idx: 64,
    )
    sched_conn.update_state_after_alloc(fake_req, 0)
    meta = sched_conn.build_connector_meta(scheduler_output=None)
    assert len(meta.mm_datas) == 1 and meta.mm_datas[0].mm_hash == key

    encoder_cache: dict[str, torch.Tensor] = {}
    worker_conn.bind_connector_metadata(meta)
    worker_conn.start_load_caches(encoder_cache)
    worker_conn.clear_connector_metadata()
    assert key in encoder_cache
    assert torch.equal(encoder_cache[key], expected)
    assert worker_conn._loaded_items == 1 and worker_conn._cache_hits == 0

    # Second load with same key already in encoder_cache hits in-memory cache without re-reading
    worker_conn.bind_connector_metadata(meta)
    worker_conn.start_load_caches(encoder_cache)
    worker_conn.clear_connector_metadata()
    assert worker_conn._loaded_items == 1 and worker_conn._cache_hits == 1


def test_path_b3_vllm_qwen3_vl_metadata_only_parsing():
    """Path B-3: verify vLLM Qwen3VLMultiModalDataParser accepts grid-only input without image_embeds."""
    pytest.importorskip("vllm.model_executor.models.qwen3_vl")
    from vllm.model_executor.models.qwen3_vl import Qwen3VLMultiModalDataParser

    parser = Qwen3VLMultiModalDataParser(
        spatial_merge_size=2,
        expected_hidden_size=8192,
        allow_missing_mm_embeddings=True,
    )
    grid = torch.tensor([[1, 20, 20]], dtype=torch.long)
    parsed = parser.parse_mm_data({"image": {"image_grid_thw": grid}})
    assert "image" in parsed
    assert len(parsed["image"]) == 1
    assert parsed["image"].get_passthrough_data()["image_grid_thw"].tolist() == [[1, 20, 20]]


def test_validate_config_shared_vision_encoder_guardrails():
    """Verify fail-closed validate_config checks for rollout backend, FSDP strategy, and multi-node /dev/shm."""
    from hydra import compose, initialize_config_dir
    import pytest

    from verl.trainer.utils.config import validate_config

    cfg_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../verl/trainer/config"))
    base_overrides = [
        "actor_rollout_ref.model.path=dummy-model",
        "actor_rollout_ref.model.shared_vision_encoder.enable=True",
        "actor_rollout_ref.actor.strategy=fsdp2",
        "actor_rollout_ref.rollout.name=vllm",
        "data.train_batch_size=8",
        "actor_rollout_ref.actor.ppo_mini_batch_size=8",
        "trainer.n_gpus_per_node=8",
        "trainer.nnodes=1",
    ]

    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        # 1. Valid single-node Path B-3 passes
        cfg_ok = compose(
            config_name="ppo_trainer",
            overrides=[
                *base_overrides,
                "actor_rollout_ref.model.shared_vision_encoder.vllm_ec_transfer=True",
            ],
        )
        validate_config(cfg_ok, use_reference_policy=False, use_critic=False)

        # 2. Multi-node + local /dev/shm EC transfer fails closed
        cfg_multinode = compose(
            config_name="ppo_trainer",
            overrides=[
                *base_overrides,
                "trainer.nnodes=2",
                "actor_rollout_ref.model.shared_vision_encoder.vllm_ec_transfer=True",
                "actor_rollout_ref.model.shared_vision_encoder.ec_shared_storage_path=/dev/shm/verl_sve_ec",
            ],
        )
        with pytest.raises(ValueError, match="only supports single-node"):
            validate_config(cfg_multinode, use_reference_policy=False, use_critic=False)

        # 3. Non-vLLM rollout backend fails closed
        cfg_sglang = compose(
            config_name="ppo_trainer",
            overrides=[
                *[o for o in base_overrides if not o.startswith("actor_rollout_ref.rollout.name=")],
                "actor_rollout_ref.rollout.name=sglang",
            ],
        )
        with pytest.raises(NotImplementedError, match="rollout.name='vllm'"):
            validate_config(cfg_sglang, use_reference_policy=False, use_critic=False)

        # 4. Invalid storage_mode fails closed
        cfg_bad_mode = compose(
            config_name="ppo_trainer",
            overrides=[
                *base_overrides,
                "actor_rollout_ref.model.shared_vision_encoder.storage_mode=unknown",
            ],
        )
        with pytest.raises(ValueError, match="storage_mode"):
            validate_config(cfg_bad_mode, use_reference_policy=False, use_critic=False)


def test_review_fixes_default_path_mm_token_type_ids_and_singleflight_cancel():
    """Verify non-M-RoPE mm_token_type_ids preservation, singleflight cancellation, and RewardLoop IPC stripping."""
    import asyncio
    from types import SimpleNamespace

    from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
    from verl.experimental.shared_vision_encoder import (
        MM_TOKEN_TYPE_IDS_SENTINEL_KEY,
        PrecomputedMMResult,
        VisionEncoderClient,
    )

    # 1. Default path (non-M-RoPE model without get_rope_index, e.g. Gemma4): real mm_token_type_ids MUST be preserved
    fake_worker = SimpleNamespace(processor=None)
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    attn_mask = torch.ones_like(input_ids)
    real_tti = torch.tensor([[0, 1, 1, 0]], dtype=torch.long)
    mmi_gemma = {"mm_token_type_ids": real_tti}
    pos_ids = AgentLoopWorker._compute_position_ids(fake_worker, input_ids, attn_mask, mmi_gemma)
    assert pos_ids.shape == (1, 4)
    assert "mm_token_type_ids" in mmi_gemma and torch.equal(mmi_gemma["mm_token_type_ids"], real_tti)

    # Private SVE sentinel is popped cleanly without touching mm_token_type_ids
    mmi_sve = {MM_TOKEN_TYPE_IDS_SENTINEL_KEY: True}
    AgentLoopWorker._compute_position_ids(fake_worker, input_ids, attn_mask, mmi_sve)
    assert MM_TOKEN_TYPE_IDS_SENTINEL_KEY not in mmi_sve

    # 2. Singleflight cancellation must unblock coalesced followers cleanly (no hang)
    async def _run_cancel_test():
        started = asyncio.Event()
        gate = asyncio.Event()

        class _SlowHandle:
            class encode_images:
                @staticmethod
                async def remote(pv, grid):
                    started.set()
                    await gate.wait()
                    return torch.zeros(2, 4), 0.01

        client = VisionEncoderClient([_SlowHandle()])
        pv = torch.zeros(4, 4)
        grid = torch.tensor([[1, 2, 2]], dtype=torch.long)

        leader = asyncio.create_task(client.encode_images_singleflight("k_cancel", pv, grid))
        await started.wait()
        follower = asyncio.create_task(client.encode_images_singleflight("k_cancel", pv, grid))
        await asyncio.sleep(0)
        assert client.singleflight_coalesced == 1

        leader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leader
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(follower, timeout=2.0)
        assert "k_cancel" not in client._inflight

    asyncio.run(_run_cancel_test())

    # 3. _compute_score must NOT pack __precomputed_mm__ into non_tensor_batch sent to RewardLoopWorker
    async def _run_reward_ipc_test():
        captured = {}

        class _FakeRewardHandle:
            class compute_score:
                @staticmethod
                async def remote(data):
                    captured["keys"] = set(data.non_tensor_batch.keys())
                    return {"reward_score": 1.0, "reward_extra_info": {}}

        fake_out = SimpleNamespace(
            reward_score=None,
            prompt_ids=[1, 2],
            response_ids=[3, 4],
            num_turns=1,
            extra_fields={},
            mm_processor_kwargs={},
            multi_modal_data=None,
            metrics=SimpleNamespace(compute_score=0.0),
        )
        fake_w = SimpleNamespace(
            reward_loop_worker_handles=[_FakeRewardHandle()],
            _compute_multi_modal_inputs=lambda out, ids: {},
            _compute_position_ids=lambda ids, mask, mmi, kw=None: torch.arange(ids.shape[1]).unsqueeze(0),
        )
        dummy_pre = PrecomputedMMResult(
            prompt_ids=[1, 2],
            image_embeds=torch.zeros(4, 8),
            image_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
        )
        await AgentLoopWorker._compute_score(
            fake_w,
            [fake_out],
            kwargs={"uid": "u1", "__precomputed_mm__": dummy_pre},
        )
        assert "__precomputed_mm__" not in captured["keys"]
        assert "uid" in captured["keys"]

    asyncio.run(_run_reward_ipc_test())


def test_review_fixes_hash_isolation_record_stream_and_ec_validation(tmp_path):
    """Verify dtype/checkpoint key isolation, prefetcher record_stream, and ECConnector shape/dtype checks."""
    from types import SimpleNamespace

    from verl.experimental.shared_vision_encoder import (
        InMemoryEmbeddingStore,
        LocalEmbeddingCache,
        SharedEmbeddingPrefetcher,
        compute_checkpoint_fingerprint,
        compute_mm_hash,
        publish_prompt_embeds_to_ec_cache,
    )

    # 1. compute_mm_hash distinguishes dtype; compute_checkpoint_fingerprint distinguishes path & dtype
    grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
    pv_bf16 = torch.zeros(4, 4, dtype=torch.bfloat16)
    pv_fp16 = torch.zeros(4, 4, dtype=torch.float16)
    assert compute_mm_hash(pv_bf16, grid) != compute_mm_hash(pv_fp16, grid)

    d1 = tmp_path / "ckpt_a"
    d2 = tmp_path / "ckpt_b"
    d1.mkdir()
    d2.mkdir()
    assert compute_checkpoint_fingerprint(str(d1), "bfloat16") != compute_checkpoint_fingerprint(str(d2), "bfloat16")
    assert compute_checkpoint_fingerprint(str(d1), "bfloat16") != compute_checkpoint_fingerprint(str(d1), "float16")

    # 2. SharedEmbeddingPrefetcher invokes record_stream_on_current on staged tensors
    store = InMemoryEmbeddingStore()
    store.put_if_absent("k1", torch.randn(3, 8))
    mbs = [{"multi_modal_inputs": [{"mm_embed_key": "k1"}]}]
    pref = SharedEmbeddingPrefetcher(mbs, store=store, local_cache=LocalEmbeddingCache(), device="cpu", prefetch_depth=1)
    recorded = []
    pref._stream.record_stream_on_current = lambda t: recorded.append(tuple(t.shape))
    yielded = list(pref)
    assert len(yielded) == 1
    assert recorded == [(3, 8)]

    # 3. VerlSharedECConnector validates shape[0] == num_token and model_config.dtype
    pytest.importorskip("vllm.config.ec_transfer")
    from vllm.config.ec_transfer import ECTransferConfig
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole

    from verl.experimental.shared_vision_encoder.vllm_ec_connector import (
        VerlECConnectorMetadata,
        VerlSharedECConnector,
    )

    storage = str(tmp_path / "ec_val")
    emb = torch.randn(16, 32, dtype=torch.bfloat16)
    publish_prompt_embeds_to_ec_cache(storage, "k_check", emb, torch.tensor([[1, 8, 8]], dtype=torch.long))
    ec_cfg = ECTransferConfig(
        ec_connector="VerlSharedECConnector",
        ec_role="ec_consumer",
        ec_connector_module_path="verl.experimental.shared_vision_encoder.vllm_ec_connector",
        ec_connector_extra_config={"shared_storage_path": storage},
    )
    fake_vllm_cfg = SimpleNamespace(ec_transfer_config=ec_cfg, model_config=SimpleNamespace(dtype=torch.bfloat16))
    conn = VerlSharedECConnector(fake_vllm_cfg, ECConnectorRole.WORKER)
    conn._resolve_worker_device = staticmethod(lambda: "cpu")

    bad_meta = VerlECConnectorMetadata()
    bad_meta.add_mm_data("k_check", num_token=99)
    conn.bind_connector_metadata(bad_meta)
    with pytest.raises(ValueError, match="shape mismatch"):
        conn.start_load_caches({})
    conn.clear_connector_metadata()

    fake_vllm_fp16 = SimpleNamespace(ec_transfer_config=ec_cfg, model_config=SimpleNamespace(dtype=torch.float16))
    conn_fp16 = VerlSharedECConnector(fake_vllm_fp16, ECConnectorRole.WORKER)
    conn_fp16._resolve_worker_device = staticmethod(lambda: "cpu")
    ok_meta = VerlECConnectorMetadata()
    ok_meta.add_mm_data("k_check", num_token=16)
    conn_fp16.bind_connector_metadata(ok_meta)
    with pytest.raises(ValueError, match="dtype mismatch"):
        conn_fp16.start_load_caches({})
    conn_fp16.clear_connector_metadata()


def test_review_fixes_offline_merger_meta_vlm_skip_dummy_and_extended_guardrails(tmp_path):
    """Verify stripped_vision_tower_meta round-trip, VLM dummy-skip flag, batch.tags cleanup, and extended guardrails."""
    from types import SimpleNamespace
    import safetensors.torch
    from hydra import compose, initialize_config_dir

    from verl.experimental.shared_vision_encoder import (
        iter_reattached_frozen_vision_weights,
        load_stripped_vision_meta,
        save_stripped_vision_meta,
    )
    from verl.trainer.utils.config import validate_config
    from verl.workers.engine.fsdp.models.vlm import patch_vlm_mixed_batch_forward

    # 1. Offline FSDPModelMerger metadata + selective safe_open re-attachment
    base_dir = tmp_path / "base_hf"
    ckpt_dir = tmp_path / "fsdp_ckpt"
    base_dir.mkdir()
    ckpt_dir.mkdir()
    safetensors.torch.save_file(
        {
            "model.visual.patch_embed.weight": torch.ones(4, 4),
            "model.language_model.embed_tokens.weight": torch.zeros(4, 4),
        },
        str(base_dir / "model.safetensors"),
    )
    save_stripped_vision_meta(str(ckpt_dir), str(base_dir), "qwen3_vl_moe")
    loaded_meta = load_stripped_vision_meta(str(ckpt_dir))
    assert loaded_meta == (str(base_dir), "qwen3_vl_moe")

    merged = {"model.language_model.embed_tokens.weight": torch.full((4, 4), 2.0)}
    for k, v in iter_reattached_frozen_vision_weights(loaded_meta[0], loaded_meta[1], already_written_keys=set(merged)):
        merged[k] = v
    assert "model.visual.patch_embed.weight" in merged
    assert torch.equal(merged["model.visual.patch_embed.weight"], torch.ones(4, 4))
    assert torch.equal(merged["model.language_model.embed_tokens.weight"], torch.full((4, 4), 2.0))

    # 2. _verl_skip_dummy_visual_forward skips dummy_visual_fn even when self.visual exists
    dummy_called = []

    class _DummyVLM:
        def __init__(self):
            self.visual = object()
            self._verl_skip_dummy_visual_forward = True

        def get_input_embeddings(self):
            return lambda ids: torch.zeros(ids.shape[0], ids.shape[1], 4)

        def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
            return input_ids

    patch_vlm_mixed_batch_forward(_DummyVLM, lambda self, x: (dummy_called.append(True), x)[1])
    vlm = _DummyVLM()
    out = vlm.forward(input_ids=torch.tensor([[1, 2]]))
    assert dummy_called == []
    assert out is not None

    # 3. Extended validate_config guardrails (critic, distillation, visual LoRA, non-single_turn_agent, non-sync v1)
    cfg_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../verl/trainer/config"))
    base_overrides = [
        "actor_rollout_ref.model.path=dummy-model",
        "actor_rollout_ref.model.shared_vision_encoder.enable=True",
        "actor_rollout_ref.actor.strategy=fsdp2",
        "actor_rollout_ref.rollout.name=vllm",
        "data.train_batch_size=8",
        "actor_rollout_ref.actor.ppo_mini_batch_size=8",
        "trainer.n_gpus_per_node=8",
        "trainer.nnodes=1",
    ]
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        cfg_ok = compose(config_name="ppo_trainer", overrides=base_overrides)
        with pytest.raises(NotImplementedError, match="use_critic=True"):
            validate_config(cfg_ok, use_reference_policy=False, use_critic=True)

        cfg_lora = compose(
            config_name="ppo_trainer",
            overrides=[*base_overrides, "actor_rollout_ref.model.lora.rank=8"],
        )
        with pytest.raises(ValueError, match="enable_tower_connector_lora=False"):
            validate_config(cfg_lora, use_reference_policy=False, use_critic=False)

        cfg_agent = compose(
            config_name="ppo_trainer",
            overrides=[*base_overrides, "actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent"],
        )
        with pytest.raises(NotImplementedError, match="single_turn_agent"):
            validate_config(cfg_agent, use_reference_policy=False, use_critic=False)


def test_review_fixes_batch_tags_cleanup_and_pd_dispatch_uuids(tmp_path, monkeypatch):
    """Verify batch.tags cleanup (no kv_describe), StreamingDataloader group eviction cleanup, and _pd_dispatch UUIDs."""
    import asyncio
    from types import SimpleNamespace
    import transfer_queue as tq
    from omegaconf import OmegaConf

    from verl.experimental.shared_vision_encoder import (
        ec_item_filepath,
        publish_prompt_embeds_to_ec_cache,
    )
    from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloader
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    ec_dir = str(tmp_path / "ec_cleanup")
    emb = torch.randn(4, 8, dtype=torch.bfloat16)
    grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
    publish_prompt_embeds_to_ec_cache(ec_dir, "k_done", emb, grid)
    publish_prompt_embeds_to_ec_cache(ec_dir, "k_keep", emb, grid)

    cleared_calls = []

    def _forbid_describe(*args, **kwargs):
        raise AssertionError("kv_describe must not be called to read trajectory tags")

    monkeypatch.setattr(tq, "kv_describe", _forbid_describe)
    monkeypatch.setattr(
        tq,
        "kv_list",
        lambda partition_id=None: {
            "train": {
                "t1": {"mm_embed_key": "k_done", "ec_cache_key": "k_done"},
                "t2": {"mm_embed_key": "k_keep", "ec_cache_key": "k_keep"},
                "t3": {"mm_embed_key": "k_keep", "ec_cache_key": "k_keep"},
            }
        },
    )
    monkeypatch.setattr(tq, "kv_clear", lambda keys=None, partition_id=None: cleared_calls.append((partition_id, list(keys))))

    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {
                    "shared_vision_encoder": {
                        "enable": True,
                        "storage_mode": "transfer_queue",
                        "store_partition": "shared_vision_embeds",
                        "vllm_ec_transfer": True,
                        "ec_shared_storage_path": ec_dir,
                    }
                }
            }
        }
    )
    fake_trainer = SimpleNamespace(config=cfg)
    fake_batch = SimpleNamespace(
        partition_id="train",
        keys=["t1", "t2"],
        tags=[
            {"mm_embed_key": "k_done", "ec_cache_key": "k_done"},
            {"mm_embed_key": "k_keep", "ec_cache_key": "k_keep"},
        ],
    )
    PPOTrainer._maybe_clear_shared_vision_embeds(fake_trainer, fake_batch)
    assert cleared_calls == [("shared_vision_embeds", ["k_done"])]
    assert not os.path.exists(ec_item_filepath(ec_dir, "k_done"))
    assert os.path.exists(ec_item_filepath(ec_dir, "k_keep"))

    # StreamingDataloader._maybe_clear_group_shared_vision_embeds (DAPO/stale/failed group eviction)
    cleared_calls.clear()
    fake_dl = SimpleNamespace(
        config=cfg,
        partitions={
            "train": {
                "g1_s0_0": {"mm_embed_key": "k_keep", "ec_cache_key": "k_keep"},
                "g2_s0_0": {"mm_embed_key": "k_other", "ec_cache_key": "k_other"},
            }
        },
    )
    StreamingDataloader._maybe_clear_group_shared_vision_embeds(fake_dl, "train", {"g1_s0_0"})
    assert cleared_calls == [("shared_vision_embeds", ["k_keep"])]
    assert not os.path.exists(ec_item_filepath(ec_dir, "k_keep"))

    # vLLMHttpServer._pd_dispatch forwards multi_modal_uuids to both prefill and decode
    pytest.importorskip("vllm.config.ec_transfer")
    from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer

    prefill_seen, decode_seen = {}, {}

    class _FakeDecodePeer:
        class generate:
            @staticmethod
            async def remote(*args, **kwargs):
                decode_seen.update(kwargs)
                return SimpleNamespace(stop_reason="stop")

    async def _fake_prefill(*args, **kwargs):
        prefill_seen.update(kwargs)
        return SimpleNamespace(stop_reason="stop")

    fake_srv = SimpleNamespace(
        _select_decode_peer=lambda: _FakeDecodePeer(),
        _disaggregation_kv_transfer_config={"kv_connector": "FakeKV"},
        generate=_fake_prefill,
        _build_pd_decode_kv_params=lambda *args, **kwargs: {"do_remote_prefill": True},
    )
    asyncio.run(
        vLLMHttpServer._pd_dispatch(
            fake_srv,
            [1, 2, 3],
            {"max_tokens": 8},
            "req1",
            image_data={"image_grid_thw": grid},
            multi_modal_uuids={"image": ["uuid_1"]},
        )
    )
    assert prefill_seen.get("multi_modal_uuids") == {"image": ["uuid_1"]}
    assert decode_seen.get("multi_modal_uuids") == {"image": ["uuid_1"]}
