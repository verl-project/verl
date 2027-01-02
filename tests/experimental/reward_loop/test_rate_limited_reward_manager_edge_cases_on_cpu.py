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

import numpy as np
import pytest
import torch
from omegaconf import DictConfig

from verl import DataProto
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
from verl.experimental.reward_loop.reward_manager.limited import RateLimitedRewardManager


class _DummyTokenizer:
    """Minimal offline tokenizer for CPU unit tests."""

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(str(int(t)) for t in token_ids)


def _make_batch_data(attention_mask: torch.Tensor, responses: torch.Tensor | None = None) -> DataProto:
    if responses is None:
        responses = torch.arange(attention_mask.numel(), dtype=torch.long).reshape(attention_mask.shape)
    bsz = attention_mask.shape[0]
    return DataProto.from_dict(
        tensors={"responses": responses, "attention_mask": attention_mask},
        non_tensors={
            "data_source": np.array(["test"] * bsz, dtype=object),
            "reward_model": np.array([{"ground_truth": "ok"} for _ in range(bsz)], dtype=object),
            "extra_info": np.array([{} for _ in range(bsz)], dtype=object),
        },
    )


@pytest.fixture(autouse=True)
def reset_rate_limited_state():
    def _clear():
        for cls in (RateLimitedRewardManager, RewardManagerBase):
            cls._class_initialized = False
        RateLimitedRewardManager._semaphore = None
        RateLimitedRewardManager._max_concurrent = None
        RateLimitedRewardManager._rpm_limiter = None
        RateLimitedRewardManager._max_rpm = None
        RateLimitedRewardManager._tpm_limiter = None
        RateLimitedRewardManager._max_tpm = None
        RateLimitedRewardManager._estimated_tokens_per_request = None

    _clear()
    yield
    _clear()


@pytest.mark.parametrize(
    "reward_cfg",
    [
        {"max_concurrent": 0},
        {"max_concurrent": -2},
        {"max_concurrent": None},
        {"max_concurrent": True},
        {"max_rpm": 0},
        {"max_rpm": -10},
        {"max_rpm": True},
        {"max_tpm": 0},
        {"max_tpm": -100},
        {"max_tpm": True},
        {"max_tpm": 1000, "estimated_tokens_per_request": 0},
        {"max_tpm": 1000, "estimated_tokens_per_request": -5},
        {"max_tpm": 1000, "estimated_tokens_per_request": None},
        {"max_rpm": float("nan")},
        {"max_rpm": float("inf")},
        {"max_tpm": float("nan")},
        {"max_tpm": float("inf")},
        {"max_tpm": 1000, "estimated_tokens_per_request": float("inf")},
    ],
)
def test_init_class_rejects_invalid_rate_limit_config_without_poisoning_state(reward_cfg):
    """Invalid rate-limit settings must raise ValueError and leave class state clean for retry."""
    config = DictConfig({"reward": reward_cfg})

    with pytest.raises(ValueError):
        RateLimitedRewardManager.init_class(config, _DummyTokenizer())

    assert RateLimitedRewardManager._class_initialized is False
    assert RewardManagerBase._class_initialized is False
    assert RateLimitedRewardManager._semaphore is None

    # A subsequent valid initialization must still succeed.
    RateLimitedRewardManager.init_class(DictConfig({"reward": {"max_concurrent": 2}}), _DummyTokenizer())
    assert RateLimitedRewardManager._class_initialized is True
    assert RateLimitedRewardManager._max_concurrent == 2


@pytest.mark.parametrize("bad_timeout", [0, -1.0, False, float("nan"), float("inf")])
def test_init_rejects_non_positive_timeout(bad_timeout):
    """Non-positive timeout must fail fast instead of timing out every reward request."""
    config = DictConfig({"reward": {"max_concurrent": 2, "timeout": bad_timeout}})

    with pytest.raises(ValueError, match="timeout"):
        RateLimitedRewardManager(
            config=config,
            tokenizer=_DummyTokenizer(),
            compute_score=lambda **kwargs: 1.0,
        )

    assert RateLimitedRewardManager._class_initialized is False


def test_call_does_not_write_reward_into_padding_when_response_is_empty():
    """When valid_response_length == 0, reward must not wrap around to index -1 (last padding token)."""
    config = DictConfig({"reward": {"max_concurrent": 2, "timeout": 10.0}})
    manager = RateLimitedRewardManager(
        config=config,
        tokenizer=_DummyTokenizer(),
        compute_score=lambda **kwargs: 1.5,
    )

    # Sample 0: aborted/empty response (all-zero attention mask); Sample 1: 2 valid tokens.
    attention_mask = torch.tensor([[0, 0, 0, 0], [1, 1, 0, 0]], dtype=torch.long)
    data = _make_batch_data(attention_mask)

    reward_tensor = manager(data, return_dict=False)

    assert torch.equal(reward_tensor[0], torch.zeros(4, dtype=torch.float32))
    assert torch.equal(reward_tensor[1], torch.tensor([0.0, 1.5, 0.0, 0.0], dtype=torch.float32))


def test_call_precomputed_rm_scores_with_valid_batch():
    """Pre-computed rm_scores in data.batch are returned directly."""
    config = DictConfig({"reward": {"max_concurrent": 2, "timeout": 10.0}})
    manager = RateLimitedRewardManager(
        config=config,
        tokenizer=_DummyTokenizer(),
        compute_score=lambda **kwargs: 0.0,
    )
    rm_scores = torch.tensor([[0.0, 2.0, 0.0]], dtype=torch.float32)
    data = _make_batch_data(torch.tensor([[1, 1, 0]], dtype=torch.long))
    data.batch["rm_scores"] = rm_scores

    out = manager(data, return_dict=True)
    assert torch.equal(out["reward_tensor"], rm_scores)
    assert out["reward_extra_info"] == {}


def test_init_accepts_optional_disabled_tpm_and_empty_config_and_zero_width_responses():
    config = DictConfig(
        {"reward": {"max_concurrent": 2, "max_tpm": None, "estimated_tokens_per_request": None, "timeout": None}}
    )
    manager = RateLimitedRewardManager(
        config=config,
        tokenizer=_DummyTokenizer(),
        compute_score=lambda **kwargs: 1.0,
    )
    assert manager.timeout is None

    # Empty DictConfig({}) without reward section should also initialize with defaults.
    manager_default = RateLimitedRewardManager(
        config=DictConfig({}),
        tokenizer=_DummyTokenizer(),
        compute_score=lambda **kwargs: 1.0,
    )
    assert manager_default.timeout == 300.0

    # Zero-width responses tensor must not index out of bounds or slice prompt tokens.
    data = _make_batch_data(
        attention_mask=torch.tensor([[1, 1, 1]], dtype=torch.long),
        responses=torch.empty((1, 0), dtype=torch.long),
    )
    reward_tensor = manager(data, return_dict=False)
    assert reward_tensor.shape == (1, 0)
