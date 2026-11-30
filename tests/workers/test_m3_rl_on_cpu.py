# Copyright 2026 Individual Contributor
# Copyright 2026 verl contributors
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

"""CPU regressions for M3 processor loading and image placeholder handling."""

from types import SimpleNamespace as NS

import pytest

from verl.workers.rollout.utils import dedup_image_tokens


@pytest.fixture(params=["MiniMaxVLProcessor", "MiniMaxM3VLProcessor"])
def processor(request):
    cls = type(request.param, (NS,), {})
    config = NS(model_type="minimax_m3_vl") if request.param == "MiniMaxVLProcessor" else None
    return cls(image_token_id=25, vision_start_token_id=21, vision_end_token_id=22, config=config)


def test_image_boundaries_and_adjacent_images(processor):
    assert dedup_image_tokens([1, 21, 25, 25, 22, 21, 25, 22, 2], processor, image_count=2) == [1, 25, 25, 2]
    assert dedup_image_tokens([1, 2], processor, image_count=0) == [1, 2]
    assert dedup_image_tokens([25, 25], processor, image_count=2) == [25, 25]


def test_m3_dedup_is_scoped_to_vllm_image_requests(processor):
    tokens = [25, 25, 21, 25, 25, 22]
    assert dedup_image_tokens(tokens, processor) == tokens
    assert dedup_image_tokens(tokens, processor, image_count=3) == [25, 25, 25]


@pytest.mark.parametrize("processor_name", ["MiniMaxVLProcessor", "MiniMaxM3VLProcessor"])
def test_m3_processor_from_checkpoint(monkeypatch, processor_name):
    import transformers

    from verl.utils.tokenizer import hf_processor

    config = NS(model_type="minimax_m3_vl")
    checkpoint_processor = type(processor_name, (), {})()
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **kw: config)
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: checkpoint_processor)
    processor = hf_processor("unused", trust_remote_code=True)
    assert processor is checkpoint_processor
    assert processor.config is config
    assert not hasattr(processor, "get_rope_index")


@pytest.mark.parametrize("tokens,count", [([21, 25], 1), ([22], 0), ([21, 22], 1), ([21, 26, 22], 0), ([25], 2)])
def test_malformed_images_fail(processor, tokens, count):
    with pytest.raises(ValueError):
        dedup_image_tokens(tokens, processor, image_count=count)
