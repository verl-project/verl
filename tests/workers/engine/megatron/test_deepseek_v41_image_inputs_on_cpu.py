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

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

pytest.importorskip("megatron.core")

from verl.workers.engine.megatron.models import util  # noqa: E402

IMAGE_ID = 99
# 6x6 and 3x9 patch grids downsampled by 3: START + rows of (IMAGE * width + NEW_LINE) + END.
SPANS = [[0, 1, 1, 2, 1, 1, 2, 3], [0, 1, 1, 1, 2, 3]]
GRIDS = torch.tensor([[6, 6], [3, 9]])
PROCESSOR = SimpleNamespace(image_token_id=IMAGE_ID, image_processor=SimpleNamespace(downsample_ratio=3))


def _nested(rows):
    return torch.nested.as_nested_tensor([torch.tensor(row) for row in rows], layout=torch.jagged)


def test_sft_rows_recover_the_roles_and_patches_of_expanded_images(monkeypatch):
    core = ModuleType("megatron.core.models.deepseek_v41.image_processing")
    core.IMAGE, core.TEXT = 1, -1
    core.ImageInput = lambda start, patches, height, width, types: (start, patches, height, width, types.tolist())
    monkeypatch.setitem(
        sys.modules, "megatron.core.models.deepseek_v41", ModuleType("megatron.core.models.deepseek_v41")
    )
    monkeypatch.setitem(sys.modules, core.__name__, core)
    first, second = (len(span) for span in SPANS)
    input_ids = _nested([[1, *[IMAGE_ID] * first, 2], [3, 4], [*[IMAGE_ID] * second, 5]])

    types = util.deepseek_v41_vision_token_types(input_ids, GRIDS, PROCESSOR)

    assert types.tolist() == [[-1, *SPANS[0], -1], [-1] * 10, [*SPANS[1], -1, -1, -1, -1]]
    pixel_values = torch.arange(36 + 27)
    images = util.build_deepseek_v41_image_inputs(
        {"image_grid_hw": GRIDS, "vision_token_types": types, "pixel_values": pixel_values}, input_ids
    )
    assert [[(image[0], image[2:]) for image in row] for row in images] == [
        [(1, (6, 6, SPANS[0]))],
        [],
        [(0, (3, 9, SPANS[1]))],
    ]
    assert torch.equal(torch.cat([images[0][0][1], images[2][0][1]]), pixel_values)


def test_a_truncated_image_span_is_rejected():
    input_ids = _nested([[1, *[IMAGE_ID] * (len(SPANS[0]) - 1)]])

    with pytest.raises(ValueError, match="truncated or dropped"):
        util.deepseek_v41_vision_token_types(input_ids, GRIDS[:1], PROCESSOR)
