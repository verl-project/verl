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

import datasets
import pytest
from omegaconf import OmegaConf

from verl.utils.dataset.rl_dataset import RLHFDataset


class _CountingRLHFDataset(RLHFDataset):
    """Subclass that tracks disk reads and carries custom metadata."""

    init_calls = 0

    def __init__(self, *args, custom_tag: str = "default", **kwargs):
        type(self).init_calls += 1
        super().__init__(*args, **kwargs)
        self.custom_tag = custom_tag


def _make_memory_dataset(subclass=_CountingRLHFDataset):
    ds = subclass.__new__(subclass)
    ds.data_files = ["/nonexistent/reload-should-not-happen.parquet"]
    ds.original_data_files = ds.data_files
    ds.tokenizer = None
    ds.processor = None
    ds.config = OmegaConf.create({"prompt_key": "prompt", "max_prompt_length": 128})
    ds.max_samples = -1
    ds.serialize_dataset = False
    ds.custom_tag = "preserved"
    ds.dataframe = datasets.Dataset.from_dict({"prompt": [f"p{i}" for i in range(5)]})
    return ds


def test_split_rejects_fewer_samples_than_num_splits():
    """Splitting fewer samples than num_splits must fail instead of returning empty splits."""
    ds = _make_memory_dataset()

    with pytest.raises(ValueError, match="non-empty|fewer|Cannot split"):
        ds.split(num_splits=6)


def test_split_preserves_subclass_and_avoids_reloading_from_disk():
    """split() must not re-run __init__/disk loading and must preserve subclass type and attributes."""
    _CountingRLHFDataset.init_calls = 0
    ds = _make_memory_dataset()

    splits = ds.split(num_splits=2)

    assert _CountingRLHFDataset.init_calls == 0
    assert len(splits) == 2
    assert [len(s) for s in splits] == [2, 2]
    for split in splits:
        assert isinstance(split, _CountingRLHFDataset)
        assert split.custom_tag == "preserved"
        assert split.data_files == ds.data_files
        assert split.data_files is not ds.data_files
        assert split.original_data_files is not ds.original_data_files

    assert splits[0].dataframe["prompt"] == ["p0", "p1"]
    assert splits[1].dataframe["prompt"] == ["p2", "p3"]


def test_split_handles_non_divisible_size():
    """Non-divisible split sizes drop the remainder cleanly while keeping every split non-empty."""
    ds = _make_memory_dataset()

    splits = ds.split(num_splits=3)

    assert [len(s) for s in splits] == [1, 1, 1]
    assert [s.dataframe["prompt"][0] for s in splits] == ["p0", "p1", "p2"]


def test_split_rejects_bool_num_splits():
    """Boolean values must not be accepted as integer split counts."""
    ds = _make_memory_dataset()

    with pytest.raises(ValueError, match="positive integer"):
        ds.split(num_splits=True)

    with pytest.raises(ValueError, match="positive integer"):
        ds.split(num_splits=False)
