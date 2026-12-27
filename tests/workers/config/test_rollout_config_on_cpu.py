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

import pytest
import torch
from transformers import Qwen2Config

from verl.workers.config.model import HFModelConfig
from verl.workers.config.rollout import RolloutConfig, validate_vllm_head_dtype


def test_vllm_head_dtype_uses_checkpoint_and_model_overrides(tmp_path):
    Qwen2Config(architectures=["Qwen2ForCausalLM"], head_dtype="float32").save_pretrained(tmp_path)
    rollout = SimpleNamespace(dtype=torch.bfloat16, head_dtype=torch.bfloat16)
    actor = HFModelConfig(path=str(tmp_path), load_tokenizer=False)
    with pytest.raises(RuntimeError, match="head_dtype"):
        validate_vllm_head_dtype(actor.hf_config, rollout)

    for override in ({"head_dtype": "model"}, {"model_config": {"head_dtype": "bfloat16"}}):
        actor = HFModelConfig(path=str(tmp_path), load_tokenizer=False, override_config=override)
        validate_vllm_head_dtype(actor.hf_config, rollout)

    # Other training backends may configure projection precision outside the HF config.
    validate_vllm_head_dtype(SimpleNamespace(), SimpleNamespace(dtype=torch.bfloat16, head_dtype=torch.float32))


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
