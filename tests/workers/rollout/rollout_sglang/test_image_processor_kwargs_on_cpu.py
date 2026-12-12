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

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from verl.workers.rollout.sglang.utils.sglang_utils import build_sglang_image_payload


@pytest.fixture
def processor():
    return Mock(
        image_token="<image>",
        image_token_id=42,
        image_processor=SimpleNamespace(model_input_names=["pixel_values", "image_grid_thw"]),
        return_value={
            "input_ids": np.array([[1, 42, 42, 0, 42, 42, 42, 2]]),
            "pixel_values": np.zeros((20, 4)),
            "image_grid_thw": np.array([[1, 2, 4], [1, 2, 6]]),
            "attention_mask": np.ones((1, 8)),
        },
    )


def test_custom_image_sizes_use_expanded_trajectory_and_only_image_features(processor):
    images = [object(), object()]
    trajectory = [10, 42, 42, 12, 12, 42, 42, 42, 91, 91]
    kwargs = {"images_kwargs": {"max_pixels": 2048}}
    payload = build_sglang_image_payload(processor, images, trajectory, kwargs)

    processor.assert_called_once_with(
        text=["<image> <image>"], images=images, videos=None, return_tensors="pt", **kwargs
    )
    assert len(payload) == 1
    assert set(payload[0]) == {"format", "pixel_values", "image_grid_thw"}
    assert payload[0]["format"] == "processor_output"
    assert payload[0]["pixel_values"] is processor.return_value["pixel_values"]
    assert payload[0]["image_grid_thw"] is processor.return_value["image_grid_thw"]


def test_custom_image_sizes_reject_shifted_spans_even_when_total_length_matches(processor):
    trajectory = [10, 42, 42, 42, 12, 42, 42, 91]
    with pytest.raises(ValueError, match=r"feature spans \[2, 3\] do not match trajectory spans \[3, 2\]"):
        build_sglang_image_payload(processor, [object(), object()], trajectory, {"max_pixels": 2048})
