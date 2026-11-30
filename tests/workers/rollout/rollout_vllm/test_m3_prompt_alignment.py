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

"""Compare HF training prompt IDs against the expanded IDs in real vLLM generation results."""

import os

import pytest


@pytest.fixture(scope="module")
def m3_rollout():
    checkpoint = os.environ.get("VERL_M3_MODEL_PATH")
    if not checkpoint:
        pytest.skip("Set VERL_M3_MODEL_PATH to an M3 checkpoint to run this integration test")

    from vllm import LLM

    from verl.utils.tokenizer import hf_processor
    from verl.utils.tokenizer.continuous_token import VLContinuousTokenBuilder

    processor = hf_processor(checkpoint, trust_remote_code=True)
    assert processor is not None and processor.config.model_type == "minimax_m3_vl"
    builder = VLContinuousTokenBuilder(processor.tokenizer, processor)
    llm = LLM(
        model=checkpoint,
        trust_remote_code=True,
        tensor_parallel_size=int(os.environ.get("VERL_M3_TP_SIZE", "1")),
        max_model_len=3072,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 2, "video": 0},
    )
    return builder, llm


@pytest.mark.parametrize("image_count", [1, 2], ids=["single-image", "adjacent-images"])
def test_m3_prompt_alignment(m3_rollout, image_count):
    from PIL import Image
    from vllm import SamplingParams

    from verl.workers.rollout.utils import dedup_image_tokens

    builder, llm = m3_rollout
    images = [
        Image.new("RGB", size, color) for size, color in [((224, 224), "red"), ((336, 224), "blue")][:image_count]
    ]
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": "Describe the images."}]
    training_ids = builder.build_initial_tokens([{"role": "user", "content": content}], images=images)
    rollout_ids = dedup_image_tokens(training_ids, builder.processor, image_count=image_count)

    image_id = builder.processor.image_token_id
    assert training_ids.count(image_id) > image_count
    assert rollout_ids.count(image_id) == image_count
    if image_count == 2:
        first = rollout_ids.index(image_id)
        assert rollout_ids[first + 1] == image_id

    (result,) = llm.generate(
        [{"prompt_token_ids": rollout_ids, "multi_modal_data": {"image": images}}],
        sampling_params=SamplingParams(max_tokens=1, temperature=0),
        use_tqdm=False,
    )
    assert result.prompt_token_ids == training_ids
