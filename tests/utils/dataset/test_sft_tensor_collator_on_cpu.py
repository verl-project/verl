# Copyright 2025 Bytedance Ltd. and/or its affiliates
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


def test_collate_variable_batch_with_optional_sample_keys():
    collate = SFTTensorCollator(DatasetPadMode.NO_PADDING)
    batch = [
        {
            "input_ids": torch.arange(3),
            "position_ids": torch.arange(3),
            "loss_mask": torch.zeros(3, dtype=torch.long),
        },
        {
            "input_ids": torch.arange(4),
            "position_ids": torch.arange(4),
            "loss_mask": torch.zeros(4, dtype=torch.long),
            "multi_modal_inputs": {"pixel_values": torch.zeros(1)},
        },
    ]

    out = collate(batch)

    assert set(out) == {"input_ids", "position_ids", "loss_mask", "multi_modal_inputs"}
    for key in ("input_ids", "position_ids", "loss_mask"):
        assert out[key].is_nested
        assert out[key].size(0) == 2

    multi_modal_inputs = out["multi_modal_inputs"]
    assert multi_modal_inputs.shape == (2,)
    assert multi_modal_inputs[0].data is None
    assert torch.equal(multi_modal_inputs[1].data["pixel_values"], torch.zeros(1))
