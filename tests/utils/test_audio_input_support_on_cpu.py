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

import types

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from verl.utils.tensor.model import extract_multi_modal_inputs
from verl.utils.tokenizer import build_multimodal_processor_inputs


def test_build_messages_replaces_audio_placeholder() -> None:
    pytest.importorskip("datasets")
    from verl.utils.dataset.rl_dataset import RLHFDataset

    dataset = RLHFDataset.__new__(RLHFDataset)
    dataset.prompt_key = "prompt"
    dataset.image_key = "images"
    dataset.video_key = "videos"
    dataset.audio_key = "audios"
    dataset.processor = object()

    example = {
        "prompt": [
            {"role": "user", "content": "Listen to this: <audio> and answer."},
        ],
        "audios": ["/tmp/example.wav"],
    }

    messages = dataset._build_messages(example, key=dataset.prompt_key)
    content = messages[0]["content"]
    assert content == [
        {"type": "text", "text": "Listen to this: "},
        {"type": "audio", "audio": "/tmp/example.wav"},
        {"type": "text", "text": " and answer."},
    ]


def test_build_multimodal_processor_inputs_includes_audio_sampling_rate() -> None:
    captured = {}

    class AudioProcessor:
        def __init__(self):
            self.feature_extractor = types.SimpleNamespace(sampling_rate=16000)

        def __call__(self, **kwargs):
            captured.update(kwargs)
            return {"input_ids": torch.tensor([[1, 2, 3]])}

    processor = AudioProcessor()
    output = build_multimodal_processor_inputs(
        processor,
        text=["hello"],
        images=None,
        videos=None,
        audio=["waveform"],
        mm_processor_kwargs={"use_audio_in_video": True},
    )

    assert torch.equal(output["input_ids"], torch.tensor([[1, 2, 3]]))
    assert captured["audio"] == ["waveform"]
    assert captured["sampling_rate"] == 16000
    assert captured["use_audio_in_video"] is True


def test_build_multimodal_processor_inputs_skips_video_kwargs_when_no_videos() -> None:
    captured = {}

    class TextOnlyProcessor:
        def __call__(self, **kwargs):
            captured.update(kwargs)
            return {"input_ids": torch.tensor([[1, 2, 3]])}

    build_multimodal_processor_inputs(
        TextOnlyProcessor(),
        text=["hello"],
        images=None,
        videos=None,
        audio=None,
    )
    assert "do_sample_frames" not in captured
    assert "video_metadata" not in captured


def test_build_multimodal_processor_inputs_normalizes_omegaconf_kwargs() -> None:
    captured = {}

    class StrictSizeProcessor:
        def __call__(self, **kwargs):
            size = kwargs.get("size")
            if size is not None and type(size) is not dict:
                raise TypeError(f"size must be a plain dict, got {type(size)}")
            captured.clear()
            captured.update(kwargs)
            return {"input_ids": torch.tensor([[1, 2, 3]])}

    processor = StrictSizeProcessor()

    # Shallow-copied DictConfig leaves nested size/list entries as OmegaConf containers.
    shallow_kwargs = dict(
        OmegaConf.create(
            {
                "size": {"shortest_edge": 65536, "longest_edge": 4194304},
                "nested": [1, {"k": [2, 3]}],
            }
        )
    )
    assert isinstance(shallow_kwargs["size"], DictConfig)

    build_multimodal_processor_inputs(
        processor,
        text=["hello"],
        mm_processor_kwargs=shallow_kwargs,
    )
    assert type(captured["size"]) is dict
    assert captured["size"] == {"shortest_edge": 65536, "longest_edge": 4194304}
    assert type(captured["nested"]) is list
    assert type(captured["nested"][1]) is dict
    assert type(captured["nested"][1]["k"]) is list
    assert captured["nested"] == [1, {"k": [2, 3]}]
    # Caller input must not be mutated.
    assert isinstance(shallow_kwargs["size"], DictConfig)
    assert "return_tensors" not in shallow_kwargs

    # Direct DictConfig with OmegaConf interpolation resolves to plain Python containers.
    root_cfg = OmegaConf.create(
        {
            "min_edge": 65536,
            "mm_processor_kwargs": {
                "size": {"shortest_edge": "${min_edge}", "longest_edge": 4194304},
            },
        }
    )
    build_multimodal_processor_inputs(
        processor,
        text=["hello"],
        mm_processor_kwargs=root_cfg.mm_processor_kwargs,
    )
    assert type(captured["size"]) is dict
    assert captured["size"] == {"shortest_edge": 65536, "longest_edge": 4194304}

    # Empty and null DictConfigs are handled gracefully.
    for empty_cfg in (OmegaConf.create({}), DictConfig(None)):
        build_multimodal_processor_inputs(
            processor,
            text=["hello"],
            mm_processor_kwargs=empty_cfg,
        )
        assert captured["return_tensors"] == "pt"


def test_build_multimodal_processor_inputs_preserves_plain_kwargs_and_objects() -> None:
    captured = {}

    class RecordingProcessor:
        def __call__(self, **kwargs):
            captured.update(kwargs)
            return {"input_ids": torch.tensor([[1, 2, 3]])}

    sentinel = object()
    plain_kwargs = {
        "size": {"shortest_edge": 65536, "longest_edge": 4194304},
        "tuple_val": (OmegaConf.create({"a": 1}), sentinel),
        "custom_obj": sentinel,
        "flag": True,
        "count": 4,
        "label": "qwen",
    }

    build_multimodal_processor_inputs(
        RecordingProcessor(),
        text=["hello"],
        mm_processor_kwargs=plain_kwargs,
    )

    assert type(captured["size"]) is dict
    assert captured["size"] == {"shortest_edge": 65536, "longest_edge": 4194304}
    assert captured["size"] is not plain_kwargs["size"]
    assert type(captured["tuple_val"]) is tuple
    assert type(captured["tuple_val"][0]) is dict
    assert captured["tuple_val"][0] == {"a": 1}
    assert captured["tuple_val"][1] is sentinel
    assert captured["custom_obj"] is sentinel
    assert captured["flag"] is True
    assert captured["count"] == 4
    assert captured["label"] == "qwen"
    assert "return_tensors" not in plain_kwargs


def test_extract_multi_modal_inputs_merges_variable_audio_fields() -> None:
    first_features = torch.arange(6, dtype=torch.float32).view(1, 2, 3)
    second_features = torch.arange(10, dtype=torch.float32).view(1, 2, 5)

    merged = extract_multi_modal_inputs(
        [
            {
                "input_features": first_features,
                "feature_attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
                "video_second_per_grid": torch.tensor([0.5]),
            },
            {
                "input_features": second_features,
                "feature_attention_mask": torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.long),
                "video_second_per_grid": torch.tensor([1.0]),
            },
        ]
    )

    assert merged["input_features"].shape == (2, 2, 5)
    assert torch.equal(merged["input_features"][0, :, :3], first_features.squeeze(0))
    assert torch.equal(merged["input_features"][0, :, 3:], torch.zeros(2, 2))
    assert torch.equal(merged["input_features"][1], second_features.squeeze(0))
    assert torch.equal(merged["feature_attention_mask"], torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]]))
    assert torch.equal(merged["video_second_per_grid"], torch.tensor([0.5, 1.0]))


def test_extract_multi_modal_inputs_rejects_unknown_ragged_fields() -> None:
    with pytest.raises(RuntimeError, match="extra_audio_field"):
        extract_multi_modal_inputs(
            [
                {"extra_audio_field": torch.ones(1, 2, 3)},
                {"extra_audio_field": torch.ones(1, 2, 5)},
            ]
        )
