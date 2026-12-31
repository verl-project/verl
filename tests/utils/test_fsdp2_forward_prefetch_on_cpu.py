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
"""CPU unit tests for FSDP2 forward_prefetch module ordering on VLMs and LLMs."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch.nn as nn

from verl.workers.engine.fsdp.utils import fsdp_utils
from verl.workers.engine.fsdp.utils.fsdp_utils import (
    _order_fsdp2_forward_prefetch_modules,
    _select_fsdp2_wrap_targets,
    apply_fsdp2,
)


class MockVisionBlock(nn.Module):
    """Simulates a vision encoder block (e.g., Qwen3_5VisionBlock)."""

    def __init__(self, dim=32):
        super().__init__()
        self.proj = nn.Linear(dim, dim)


class MockAudioLayer(nn.Module):
    """Simulates an audio encoder block (e.g., Qwen2.5-Omni audio layer)."""

    def __init__(self, dim=32):
        super().__init__()
        self.proj = nn.Linear(dim, dim)


class MockDecoderLayer(nn.Module):
    """Simulates a text decoder layer."""

    def __init__(self, dim=32):
        super().__init__()
        self.proj = nn.Linear(dim, dim)


class MockModulesToSaveWrapper(nn.Module):
    """Simulates PEFT's ModulesToSaveWrapper around nn.Embedding."""

    def __init__(self, original_module):
        super().__init__()
        self.original_module = original_module
        self.weight = original_module.weight


class MockVLM(nn.Module):
    """Simulates an HF v5 VLM registering vision before language_model."""

    _no_split_modules = ["MockVisionBlock", "MockDecoderLayer"]

    def __init__(
        self,
        model_type="qwen3_5",
        vision_attr="visual",
        with_pos_embed=True,
        with_audio_tower=False,
        tie_word_embeddings=False,
        num_vision_blocks=2,
        num_decoder_layers=2,
    ):
        super().__init__()
        self.config = SimpleNamespace(model_type=model_type, tie_word_embeddings=tie_word_embeddings)
        self.model = nn.Module()
        if with_audio_tower:
            audio = nn.Module()
            audio.layers = nn.ModuleList([MockAudioLayer() for _ in range(1)])
            self.model.audio_tower = audio
        vision = nn.Module()
        if with_pos_embed:
            vision.pos_embed = nn.Embedding(16, 32)
        vision.blocks = nn.ModuleList([MockVisionBlock() for _ in range(num_vision_blocks)])
        setattr(self.model, vision_attr, vision)

        lm = nn.Module()
        lm.embed_tokens = nn.Embedding(64, 32)
        lm.layers = nn.ModuleList([MockDecoderLayer() for _ in range(num_decoder_layers)])
        self.model.language_model = lm

        self.lm_head = nn.Linear(32, 64, bias=False)
        if tie_word_embeddings:
            self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens


class MockCausalLM(nn.Module):
    """Simulates a pure-text CausalLM."""

    _no_split_modules = ["MockDecoderLayer"]

    def __init__(self, tie_word_embeddings=False):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3_5_text", tie_word_embeddings=tie_word_embeddings)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(64, 32)
        self.model.layers = nn.ModuleList([MockDecoderLayer() for _ in range(2)])
        self.lm_head = nn.Linear(32, 64, bias=False)
        if tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def get_input_embeddings(self):
        return self.model.embed_tokens


class MockSeq2SeqEncoderDecoder(nn.Module):
    """Simulates an encoder-decoder model (e.g., Whisper/BART) where encoder runs before decoder."""

    _no_split_modules = ["MockDecoderLayer"]

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="whisper", tie_word_embeddings=False)
        self.model = nn.Module()
        encoder = nn.Module()
        encoder.embed_positions = nn.Embedding(16, 32)
        encoder.layers = nn.ModuleList([MockDecoderLayer() for _ in range(2)])
        self.model.encoder = encoder
        decoder = nn.Module()
        decoder.embed_tokens = nn.Embedding(64, 32)
        decoder.layers = nn.ModuleList([MockDecoderLayer() for _ in range(2)])
        self.model.decoder = decoder
        self.lm_head = nn.Linear(32, 64, bias=False)

    def get_input_embeddings(self):
        return self.model.decoder.embed_tokens


class _FakeFSDPModule:
    """Marker mixin used to test apply_fsdp2 prefetch wiring on CPU without dist init."""


class TestFSDP2ForwardPrefetchOrder(unittest.TestCase):
    """Verify execution-order prefetch ordering across VLM, PEFT, LLM, and seq2seq layouts."""

    def _ordered_names(self, model, cls_names):
        selected = _select_fsdp2_wrap_targets(model, cls_names)
        ordered = _order_fsdp2_forward_prefetch_modules(model, selected)
        id_to_name = {id(m): n for n, m in model.named_modules()}
        return [id_to_name[id(m)] for m in ordered]

    def test_qwen3_5_vlm_moves_embed_tokens_before_visual_and_preserves_pos_embed(self):
        model = MockVLM(model_type="qwen3_5", vision_attr="visual", with_pos_embed=True)
        names = self._ordered_names(model, ["MockVisionBlock", "MockDecoderLayer"])
        self.assertEqual(
            names,
            [
                "model.language_model.embed_tokens",
                "model.visual.pos_embed",
                "model.visual.blocks.0",
                "model.visual.blocks.1",
                "model.language_model.layers.0",
                "model.language_model.layers.1",
                "lm_head",
            ],
        )

    def test_qwen2_5_vl_without_pos_embed(self):
        model = MockVLM(model_type="qwen2_5_vl", vision_attr="visual", with_pos_embed=False)
        names = self._ordered_names(model, ["MockVisionBlock", "MockDecoderLayer"])
        self.assertEqual(
            names,
            [
                "model.language_model.embed_tokens",
                "model.visual.blocks.0",
                "model.visual.blocks.1",
                "model.language_model.layers.0",
                "model.language_model.layers.1",
                "lm_head",
            ],
        )

    def test_vision_tower_vlm_reorders_embed_tokens_first(self):
        model = MockVLM(model_type="llava", vision_attr="vision_tower", with_pos_embed=False)
        names = self._ordered_names(model, ["MockVisionBlock", "MockDecoderLayer"])
        self.assertEqual(
            names,
            [
                "model.language_model.embed_tokens",
                "model.vision_tower.blocks.0",
                "model.vision_tower.blocks.1",
                "model.language_model.layers.0",
                "model.language_model.layers.1",
                "lm_head",
            ],
        )

    def test_omni_vlm_places_embed_tokens_before_audio_and_visual(self):
        model = MockVLM(model_type="qwen2_5_omni", vision_attr="visual", with_pos_embed=False, with_audio_tower=True)
        names = self._ordered_names(model, ["MockAudioLayer", "MockVisionBlock", "MockDecoderLayer"])
        self.assertEqual(
            names,
            [
                "model.language_model.embed_tokens",
                "model.audio_tower.layers.0",
                "model.visual.blocks.0",
                "model.visual.blocks.1",
                "model.language_model.layers.0",
                "model.language_model.layers.1",
                "lm_head",
            ],
        )

    def test_peft_wrapped_vlm_with_modules_to_save_embed_tokens(self):
        base_vlm = MockVLM(model_type="qwen3_5", vision_attr="visual", with_pos_embed=True)
        base_vlm.model.language_model.embed_tokens = MockModulesToSaveWrapper(
            base_vlm.model.language_model.embed_tokens
        )
        peft_wrapper = nn.Module()
        peft_wrapper.config = base_vlm.config
        peft_wrapper.base_model = nn.Module()
        peft_wrapper.base_model.model = base_vlm

        names = self._ordered_names(peft_wrapper, ["MockVisionBlock", "MockDecoderLayer"])
        self.assertEqual(names[0], "base_model.model.model.language_model.embed_tokens")
        self.assertEqual(names[1], "base_model.model.model.language_model.embed_tokens.original_module")
        self.assertEqual(names[2], "base_model.model.model.visual.pos_embed")
        self.assertEqual(names[3], "base_model.model.model.visual.blocks.0")
        self.assertEqual(names[4], "base_model.model.model.visual.blocks.1")
        self.assertEqual(names[5], "base_model.model.model.language_model.layers.0")
        self.assertEqual(names[-1], "base_model.model.lm_head")

    def test_vision_first_cross_attention_vlm_keeps_original_order(self):
        for model_type in ("mllama", "blip_2", "instructblip", "instructblipvideo", "glm_image"):
            with self.subTest(model_type=model_type):
                model = MockVLM(model_type=model_type, vision_attr="vision_model", with_pos_embed=False)
                names = self._ordered_names(model, ["MockVisionBlock", "MockDecoderLayer"])
                self.assertEqual(
                    names,
                    [
                        "model.vision_model.blocks.0",
                        "model.vision_model.blocks.1",
                        "model.language_model.embed_tokens",
                        "model.language_model.layers.0",
                        "model.language_model.layers.1",
                        "lm_head",
                    ],
                )

    def test_seq2seq_encoder_decoder_keeps_encoder_before_decoder_embed(self):
        model = MockSeq2SeqEncoderDecoder()
        names = self._ordered_names(model, ["MockDecoderLayer"])
        self.assertEqual(
            names,
            [
                "model.encoder.embed_positions",
                "model.encoder.layers.0",
                "model.encoder.layers.1",
                "model.decoder.embed_tokens",
                "model.decoder.layers.0",
                "model.decoder.layers.1",
                "lm_head",
            ],
        )

    def test_tied_embeddings_vlm_keeps_visual_to_layers_order(self):
        model = MockVLM(model_type="qwen3_5", vision_attr="visual", with_pos_embed=True, tie_word_embeddings=True)
        names = self._ordered_names(model, ["MockVisionBlock", "MockDecoderLayer"])
        self.assertEqual(
            names,
            [
                "model.visual.blocks.0",
                "model.visual.blocks.1",
                "model.language_model.layers.0",
                "model.language_model.layers.1",
            ],
        )

    def test_pure_text_causal_lm_order_unchanged(self):
        model = MockCausalLM(tie_word_embeddings=False)
        names = self._ordered_names(model, ["MockDecoderLayer"])
        self.assertEqual(
            names,
            [
                "model.embed_tokens",
                "model.layers.0",
                "model.layers.1",
                "lm_head",
            ],
        )

    def test_get_input_embeddings_not_implemented_falls_back_to_name(self):
        model = MockVLM(model_type="qwen3_5", vision_attr="visual", with_pos_embed=True)

        def _raise_not_impl():
            raise NotImplementedError

        model.get_input_embeddings = _raise_not_impl
        names = self._ordered_names(model, ["MockVisionBlock", "MockDecoderLayer"])
        self.assertEqual(names[0], "model.language_model.embed_tokens")
        self.assertEqual(names[1], "model.visual.pos_embed")

    def test_apply_fsdp2_wires_ordered_forward_prefetch_edges(self):
        model = MockVLM(model_type="qwen3_5", vision_attr="visual", with_pos_embed=True)
        id_to_name = {id(m): n for n, m in model.named_modules()}
        recorded_edges: list[tuple[str, list[str]]] = []

        def fake_fully_shard(mod, **kwargs):
            cls = type(f"FakeFSDP{mod.__class__.__name__}", (mod.__class__, _FakeFSDPModule), {})
            mod.__class__ = cls

            def set_prefetch(targets, _src=mod):
                recorded_edges.append((id_to_name[id(_src)], [id_to_name[id(t)] for t in targets]))

            mod.set_modules_to_forward_prefetch = set_prefetch
            return mod

        with (
            patch.object(fsdp_utils, "CPUOffloadPolicy", object()),
            patch.object(fsdp_utils, "FSDPModule", _FakeFSDPModule),
            patch.object(fsdp_utils, "fully_shard", side_effect=fake_fully_shard),
            patch.object(fsdp_utils, "maybe_patch_fsdp_module", side_effect=lambda _m: fsdp_utils.nullcontext()),
        ):
            apply_fsdp2(model, {}, {"forward_prefetch": True})

        self.assertEqual(
            recorded_edges,
            [
                ("model.language_model.embed_tokens", ["model.visual.pos_embed"]),
                ("model.visual.pos_embed", ["model.visual.blocks.0"]),
                ("model.visual.blocks.0", ["model.visual.blocks.1"]),
                ("model.visual.blocks.1", ["model.language_model.layers.0"]),
                ("model.language_model.layers.0", ["model.language_model.layers.1"]),
                ("model.language_model.layers.1", ["lm_head"]),
            ],
        )


if __name__ == "__main__":
    unittest.main()
