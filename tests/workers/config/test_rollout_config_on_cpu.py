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

import warnings

import pytest

from verl.workers.config.rollout import MultiTurnConfig, RolloutConfig


def test_max_num_batched_tokens_raised_when_chunked_prefill_disabled():
    # vLLMHttpServer._validate_configs raises max_num_batched_tokens to max_model_len
    # when chunked prefill is off; that write must not hit the frozen-field guard.
    config = RolloutConfig(name="vllm", enable_chunked_prefill=False, max_num_batched_tokens=8192)
    config.max_model_len = 32768
    config.max_num_batched_tokens = config.max_model_len
    assert config.max_num_batched_tokens == 32768


def test_prompt_length_must_be_positive():
    with pytest.raises(ValueError, match="prompt_length must be positive"):
        RolloutConfig(prompt_length=0)
    with pytest.raises(ValueError, match="prompt_length must be positive"):
        RolloutConfig(prompt_length=-1)
    # default and a sane value remain valid
    assert RolloutConfig().prompt_length == 512
    assert RolloutConfig(prompt_length=1).prompt_length == 1


def test_use_inference_chat_template_is_deprecated():
    with pytest.warns(FutureWarning, match="use_inference_chat_template"):
        MultiTurnConfig(use_inference_chat_template=True)


def test_use_inference_chat_template_warning_is_visible_with_default_filters():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        MultiTurnConfig(use_inference_chat_template=True)

    assert any(
        warning.category is FutureWarning and "use_inference_chat_template" in str(warning.message)
        for warning in caught
    )


def test_use_inference_chat_template_false_does_not_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        MultiTurnConfig()

    assert not caught
