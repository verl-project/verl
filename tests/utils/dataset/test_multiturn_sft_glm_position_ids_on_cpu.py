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
"""GLM-4V position ids in MultiTurnSFTDataset.

The smallest public GLM-4V checkpoint is 9B, so this builds a random-config processor
instead of downloading one. Every class involved is the real transformers one.
"""

import pandas as pd
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    Glm4vConfig,
    Glm4vImageProcessor,
    Glm4vProcessor,
    Glm4vVideoProcessor,
    PreTrainedTokenizerFast,
)

from verl.utils import hf_processor, hf_tokenizer
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset

CHAT_TEMPLATE = (
    "{% for message in messages %}{{'<|' + message['role'] + '|>'}}"
    "{% if message['content'] is string %}{{ message['content'] }}"
    "{% else %}{% for item in message['content'] %}"
    "{% if item['type'] == 'image' %}{{'<|begin_of_image|><|image|><|end_of_image|>'}}"
    "{% elif item['type'] == 'video' %}{{'<|begin_of_video|><|video|><|end_of_video|>'}}"
    "{% else %}{{ item['text'] }}{% endif %}{% endfor %}{% endif %}{{'\\n'}}{% endfor %}"
    "{% if add_generation_prompt %}{{'<|assistant|>\\n'}}{% endif %}"
)


@pytest.fixture(scope="module")
def glm4v_model_dir(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("glm4v_tiny")
    specials = [
        "<|endoftext|>",
        "<|user|>",
        "<|assistant|>",
        "<|system|>",
        "<|observation|>",
        "<|begin_of_image|>",
        "<|image|>",
        "<|end_of_image|>",
        "<|begin_of_video|>",
        "<|video|>",
        "<|end_of_video|>",
    ]
    vocab = {token: i for i, token in enumerate(specials)}
    for char in "abcdefghijklmnopqrstuvwxyz0123456789 .,?!":
        vocab.setdefault(char, len(vocab))
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        additional_special_tokens=specials,
    )
    config = Glm4vConfig(
        text_config=dict(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=len(vocab),
            head_dim=32,
            max_position_embeddings=512,
        ),
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            depth=1,
            out_hidden_size=64,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            in_chans=3,
        ),
        image_token_id=vocab["<|image|>"],
        video_token_id=vocab["<|video|>"],
    )
    config.save_pretrained(model_dir)
    processor = Glm4vProcessor(
        image_processor=Glm4vImageProcessor(
            patch_size=2,
            temporal_patch_size=2,
            merge_size=2,
            size={"shortest_edge": 32, "longest_edge": 1024},
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
        ),
        tokenizer=tokenizer,
        video_processor=Glm4vVideoProcessor(),
        chat_template=CHAT_TEMPLATE,
    )
    processor.save_pretrained(model_dir)
    (model_dir / "chat_template.jinja").write_text(CHAT_TEMPLATE, encoding="utf-8")
    return model_dir


def test_glm4v_sft_uses_model_mrope(glm4v_model_dir, tmp_path):
    processor = hf_processor(str(glm4v_model_dir))
    assert processor is not None
    assert hasattr(processor, "get_rope_index")

    image_path = tmp_path / "frame.png"
    Image.new("RGB", (64, 64), color="red").save(image_path)
    parquet = tmp_path / "data.parquet"
    pd.DataFrame(
        {
            "messages": [
                [{"role": "user", "content": "<image>what is this"}, {"role": "assistant", "content": "a red square"}]
            ],
            "images": [[{"bytes": image_path.read_bytes()}]],
        }
    ).to_parquet(parquet)

    dataset = MultiTurnSFTDataset(
        parquet_files=str(parquet),
        tokenizer=hf_tokenizer(str(glm4v_model_dir)),
        processor=processor,
        config={"max_length": 512, "pad_mode": "no_padding", "truncation": "error", "messages_key": "messages"},
    )
    item = dataset[0]
    input_ids, position_ids = item["input_ids"], item["position_ids"]
    grids = {k: v for k, v in item["multi_modal_inputs"].items() if k in ("image_grid_thw", "video_grid_thw")}
    # A grid larger than one merged token, otherwise M-RoPE and 1D positions coincide.
    assert grids["image_grid_thw"][0, 1:].tolist() == [10, 10]

    assert position_ids.shape == (4, input_ids.shape[0])
    expected, _ = processor.get_rope_index(
        input_ids=input_ids.unsqueeze(0),
        mm_token_type_ids=torch.tensor(processor.create_mm_token_type_ids([input_ids.tolist()])),
        attention_mask=torch.ones_like(input_ids).unsqueeze(0),
        **grids,
    )
    torch.testing.assert_close(position_ids[1:], expected[:, 0], atol=0, rtol=0)
    text_positions = torch.arange(input_ids.shape[0], dtype=torch.long)
    assert not torch.equal(position_ids[1:], text_positions.expand(3, -1))


def _write_parquet(tmp_path, content, images):
    image_paths = []
    for i, color in enumerate(images):
        path = tmp_path / f"frame{i}.png"
        Image.new("RGB", (64, 64), color=color).save(path)
        image_paths.append(path)
    parquet = tmp_path / "data.parquet"
    pd.DataFrame(
        {
            "messages": [[{"role": "user", "content": content}, {"role": "assistant", "content": "a red square"}]],
            "images": [[{"bytes": p.read_bytes()} for p in image_paths]],
        }
    ).to_parquet(parquet)
    return parquet


def _make_dataset(model_dir, parquet, pad_mode, max_length=512, **extra_config):
    return MultiTurnSFTDataset(
        parquet_files=str(parquet),
        tokenizer=hf_tokenizer(str(model_dir)),
        processor=hf_processor(str(model_dir)),
        config={
            "max_length": max_length,
            "pad_mode": pad_mode,
            "truncation": "error",
            "messages_key": "messages",
            **extra_config,
        },
    )


def test_glm4v_sft_multiple_images(glm4v_model_dir, tmp_path):
    processor = hf_processor(str(glm4v_model_dir))
    parquet = _write_parquet(tmp_path, "<image>and<image>", ["red", "blue"])
    item = _make_dataset(glm4v_model_dir, parquet, "no_padding")[0]
    input_ids, position_ids = item["input_ids"], item["position_ids"]
    grids = {k: v for k, v in item["multi_modal_inputs"].items() if k in ("image_grid_thw", "video_grid_thw")}
    assert grids["image_grid_thw"].shape[0] == 2

    assert position_ids.shape == (4, input_ids.shape[0])
    expected, _ = processor.get_rope_index(
        input_ids=input_ids.unsqueeze(0),
        mm_token_type_ids=torch.tensor(processor.create_mm_token_type_ids([input_ids.tolist()])),
        attention_mask=torch.ones_like(input_ids).unsqueeze(0),
        **grids,
    )
    torch.testing.assert_close(position_ids[1:], expected[:, 0], atol=0, rtol=0)
    # The second image continues from the first instead of restarting at zero.
    image_spans = (input_ids == processor.image_token_id).nonzero().flatten()
    first, second = image_spans[0].item(), image_spans[-1].item()
    assert position_ids[1, second] > position_ids[1, first]


def test_glm4v_sft_right_padding_keeps_mrope(glm4v_model_dir, tmp_path):
    parquet = _write_parquet(tmp_path, "<image>what is this", ["red"])
    unpadded = _make_dataset(glm4v_model_dir, parquet, "no_padding")[0]
    padded = _make_dataset(glm4v_model_dir, parquet, "right", max_length=128)[0]

    seq_len = unpadded["input_ids"].shape[0]
    assert padded["position_ids"].shape == (4, 128)
    torch.testing.assert_close(padded["position_ids"][:, :seq_len], unpadded["position_ids"], atol=0, rtol=0)
    assert (padded["position_ids"][:, seq_len:] == 0).all()
    assert (padded["attention_mask"][seq_len:] == 0).all()


def test_glm4v_sft_video_only_sample(glm4v_model_dir, tmp_path):
    processor = hf_processor(str(glm4v_model_dir))
    frames = []
    for i, color in enumerate(["red", "green", "blue", "yellow"]):
        path = tmp_path / f"vframe{i}.png"
        Image.new("RGB", (64, 64), color=color).save(path)
        frames.append(str(path))
    parquet = tmp_path / "video.parquet"
    pd.DataFrame(
        {
            "messages": [
                [{"role": "user", "content": "<video>what happens"}, {"role": "assistant", "content": "colors change"}]
            ],
            "videos": [[{"video": frames}]],
        }
    ).to_parquet(parquet)

    item = _make_dataset(
        glm4v_model_dir,
        parquet,
        "no_padding",
        apply_chat_template_kwargs={"do_sample_frames": False},
    )[0]
    input_ids, position_ids = item["input_ids"], item["position_ids"]
    grids = {k: v for k, v in item["multi_modal_inputs"].items() if k in ("image_grid_thw", "video_grid_thw")}
    assert "image_grid_thw" not in grids
    merged = int(grids["video_grid_thw"].prod() // processor.video_processor.merge_size**2)
    assert (input_ids == processor.image_token_id).sum() == merged

    types = torch.tensor(processor.create_mm_token_type_ids([input_ids.tolist()]))[0]
    # GLM writes video frames with the image token, so only the enclosing video segment tells them apart.
    assert (types[input_ids == processor.image_token_id] == 2).all()

    assert position_ids.shape == (4, input_ids.shape[0])
    expected, _ = processor.get_rope_index(
        input_ids=input_ids.unsqueeze(0),
        mm_token_type_ids=types.unsqueeze(0),
        attention_mask=torch.ones_like(input_ids).unsqueeze(0),
        **grids,
    )
    torch.testing.assert_close(position_ids[1:], expected[:, 0], atol=0, rtol=0)
