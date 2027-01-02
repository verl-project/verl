# Copyright 2026 Individual Contributor: Zupeng Wang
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

from itertools import groupby
from unittest.mock import patch

import pytest
from PIL import Image

from verl.utils.tokenizer import deepseek_v41 as v41

_URL = "https://example.invalid/never.png"


class _Tokenizer:
    """Encode each character as one token, keeping image and EOS markers atomic."""

    special_tokens = {v41.EOS_TOKEN: 1, v41.IMAGE_PLACEHOLDER: v41.DEFAULT_IMAGE_TOKEN_ID}

    def convert_tokens_to_ids(self, token):
        return self.special_tokens.get(token)

    def encode(self, text, add_special_tokens=False):
        for marker, token_id in self.special_tokens.items():
            text = text.replace(marker, chr(token_id))
        return list(map(ord, text))

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text)}


def _image_spans(token_ids):
    return [len(list(group)) for token, group in groupby(token_ids) if token == v41.DEFAULT_IMAGE_TOKEN_ID]


@pytest.mark.parametrize(
    "blocks, sizes, expected",
    [
        # The default image processor produces 13x13 and 10x20 LLM grids, respectively.
        ([{"type": "image_url"}], [(224, 224)], [184]),
        ([{"type": "image"}, {"type": "image_url"}], [(224, 224), (840, 420)], [184, 212]),
        ([{"type": "image_url", "image_url": {"url": _URL}}], [(224, 224)], [184]),
    ],
    ids=["bare", "mixed", "openai"],
)
def test_merge_expands_bound_images_in_order(blocks, sizes, expected):
    tokenizer = _Tokenizer()
    processor = v41.DeepseekV41Processor(v41.DeepseekV41ImageProcessor(), tokenizer, image_token=v41.IMAGE_PLACEHOLDER)
    builder = v41.DeepSeekV41VLContinuousTokenBuilder(tokenizer, processor)
    previous = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]
    runtime_ids = builder.build_initial_tokens(previous)
    updated = [*previous, {"role": "user", "content": blocks}]
    images = [Image.new("RGB", size) for size in sizes]

    with patch.object(v41, "urlopen", side_effect=AssertionError("Unexpected image URL fetch")):
        initial = builder.build_initial_tokens(updated, images=images)
        merged = builder.merge_context_tokens(previous, updated, runtime_token_ids=runtime_ids, images=images)

    assert _image_spans(merged.token_ids) == expected
    assert merged.token_ids == initial


@pytest.mark.parametrize("image_url", [{"url": _URL}, _URL])
def test_unbound_image_url_preserves_url(image_url):
    block = {"type": "image_url", "image_url": image_url}
    expected = {"type": "image", "url": _URL}
    assert v41._extract_image_payload(block) == expected
    assert v41._extract_image_payload({**block, "image": None}) == expected


@pytest.mark.parametrize(
    "block", [{"type": "image"}, {"type": "image_url", "image_url": {"url": _URL}}], ids=["image", "image_url"]
)
def test_extract_returns_bound_image_without_loading(block):
    image = Image.new("RGB", (224, 224))
    with patch.object(v41, "load_pil_image") as load:
        assert v41._extract_image_payload({**block, "image": image}) is image
        load.assert_not_called()
