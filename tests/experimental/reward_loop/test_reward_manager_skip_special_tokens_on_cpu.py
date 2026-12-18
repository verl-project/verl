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

import asyncio
from dataclasses import fields

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.experimental.reward_loop.reward_manager.limited import RateLimitedRewardManager
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager
from verl.workers.config.reward import RewardConfig


class _DummyTokenizer:
    def __init__(self):
        self.skip_special_tokens_calls = []

    def decode(self, token_ids, skip_special_tokens=True):
        del token_ids
        self.skip_special_tokens_calls.append(skip_special_tokens)
        return "keep-special" if not skip_special_tokens else "drop-special"


class _CapturingRewardFunction:
    def __init__(self):
        self.solution_str = None

    def __call__(self, data_source, solution_str, ground_truth, extra_info=None, **kwargs):
        del data_source, ground_truth, extra_info, kwargs
        self.solution_str = solution_str
        return 1.0


def _make_data():
    responses = torch.tensor([[1, 2, 3]], dtype=torch.long)
    data = DataProto.from_dict(
        {
            "responses": responses,
            "attention_mask": torch.ones_like(responses),
        }
    )
    data.non_tensor_batch = {
        "data_source": np.array(["test"], dtype=object),
        "reward_model": np.array([{"ground_truth": "answer"}], dtype=object),
    }
    return data


@pytest.mark.parametrize(
    ("reward_config", "expected_skip_special_tokens", "expected_solution_str"),
    [
        ({}, True, "drop-special"),
        ({"skip_special_tokens": True}, True, "drop-special"),
        ({"skip_special_tokens": False}, False, "keep-special"),
    ],
)
def test_naive_reward_manager_skip_special_tokens(reward_config, expected_skip_special_tokens, expected_solution_str):
    config = OmegaConf.create({"reward": reward_config})
    tokenizer = _DummyTokenizer()
    reward_fn = _CapturingRewardFunction()

    async def run():
        manager = NaiveRewardManager(config=config, tokenizer=tokenizer, compute_score=reward_fn)
        return await manager.run_single(_make_data())

    result = asyncio.run(run())
    assert tokenizer.skip_special_tokens_calls == [expected_skip_special_tokens]
    assert reward_fn.solution_str == expected_solution_str
    assert result["reward_score"] == 1.0


def test_reward_manager_base_allows_empty_config():
    manager = NaiveRewardManager(
        config=OmegaConf.create({}),
        tokenizer=_DummyTokenizer(),
        compute_score=_CapturingRewardFunction(),
    )

    assert manager.skip_special_tokens is True


def test_reward_config_preserves_positional_custom_reward_function():
    field_names = [field.name for field in fields(RewardConfig)]

    assert field_names[-1] == "skip_special_tokens"
    assert field_names.index("custom_reward_function") == field_names.index("preset") + 1


@pytest.mark.parametrize(
    ("skip_special_tokens", "expected_response", "expected_preview", "expected_calls"),
    [
        (True, "drop-special", "drop-special", [True]),
        (False, "keep-special", "drop-special", [False, True]),
    ],
)
def test_rate_limited_reward_manager_decode_response_and_preview(
    skip_special_tokens, expected_response, expected_preview, expected_calls
):
    tokenizer = _DummyTokenizer()
    manager = object.__new__(RateLimitedRewardManager)
    manager.tokenizer = tokenizer
    manager.skip_special_tokens = skip_special_tokens

    response, preview = manager._decode_response_and_preview([1, 2, 3])

    assert response == expected_response
    assert preview == expected_preview
    assert tokenizer.skip_special_tokens_calls == expected_calls
