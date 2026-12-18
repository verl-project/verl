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

import torch

from verl.utils.dataset.dataset_utils import DatasetPadMode, SFTTensorCollator


def test_no_padding_collator_handles_missing_optional_keys():
    collator = SFTTensorCollator(DatasetPadMode.NO_PADDING)
    multimodal = {"pixel_values": torch.tensor([[1.0, 2.0]])}
    text_only = {"input_ids": torch.tensor([4]), "loss_mask": torch.tensor([0])}
    with_multimodal = {
        "input_ids": torch.tensor([1, 2]),
        "loss_mask": torch.tensor([1, 1]),
        "multi_modal_inputs": multimodal,
    }

    for batch in ([with_multimodal, text_only], [text_only, with_multimodal]):
        result = collator(batch)

        assert result["input_ids"].is_nested
        assert result["loss_mask"].is_nested
        mm_values = result["multi_modal_inputs"]
        data = [getattr(value, "data", value) for value in mm_values]
        present_idx = 0 if batch[0] is with_multimodal else 1
        assert data[present_idx]["pixel_values"].equal(multimodal["pixel_values"])
        assert data[1 - present_idx] is None
