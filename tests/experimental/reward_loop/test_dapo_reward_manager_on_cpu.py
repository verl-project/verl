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
import json
import math
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from verl.experimental.reward_loop.reward_manager.dapo import DAPORewardManager


class _DummyTokenizer:
    eos_token = "</s>"

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(str(int(token_id)) for token_id in token_ids)


class _FakeDataProto:
    def __init__(self, item):
        self._item = item

    def __getitem__(self, key):
        return self if isinstance(key, slice) else self._item


def _constant_compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return 0.5


def test_reward_loop_construct_with_overlong_buffer_disabled():
    """The experimental reward loop manager accepts a disabled overlong buffer without max_resp_len."""
    config = OmegaConf.create(
        {
            "reward": {
                "reward_kwargs": {
                    "overlong_buffer_cfg": {"enable": False, "len": 128, "penalty_factor": 1.0, "log": False},
                    "max_resp_len": None,
                }
            }
        }
    )
    reward_manager = DAPORewardManager(
        config=config, tokenizer=_DummyTokenizer(), compute_score=_constant_compute_score
    )
    assert reward_manager.max_resp_len is None


def test_overlong_buffer_returns_native_python_scalars():
    """Overlong shaping must emit JSON-serializable Python scalars regardless of response length."""
    config = OmegaConf.create(
        {
            "reward": {
                "reward_kwargs": {
                    "overlong_buffer_cfg": {"enable": True, "len": 64, "penalty_factor": 1.0, "log": True},
                    "max_resp_len": 128,
                }
            }
        }
    )

    def _make_data(valid_len: int, seq_len: int = 128):
        attention_mask = torch.cat(
            [
                torch.ones(valid_len, dtype=torch.long),
                torch.zeros(seq_len - valid_len, dtype=torch.long),
            ]
        )
        item = SimpleNamespace(
            batch={"responses": torch.ones(seq_len, dtype=torch.long), "attention_mask": attention_mask},
            non_tensor_batch={"data_source": "math", "reward_model": {"ground_truth": "1"}},
        )
        return _FakeDataProto(item)

    async def _run():
        # Construct inside the active event loop so RewardManagerBase.loop matches run_single's loop.
        reward_manager = DAPORewardManager(
            config=config, tokenizer=_DummyTokenizer(), compute_score=_constant_compute_score
        )

        # Overlong sample (exceed_len = 32 -> penalty = -0.5)
        overlong_res = await reward_manager.run_single(_make_data(96))
        assert type(overlong_res["reward_score"]) is float
        assert overlong_res["reward_score"] == 0.0
        assert type(overlong_res["reward_extra_info"]["overlong_reward"]) is float
        assert overlong_res["reward_extra_info"]["overlong_reward"] == -0.5
        assert type(overlong_res["reward_extra_info"]["overlong"]) is bool
        assert overlong_res["reward_extra_info"]["overlong"] is True
        json.dumps(overlong_res)

        # Boundary (exceed_len = 0) and short samples
        for vlen in (64, 32):
            res = await reward_manager.run_single(_make_data(vlen))
            assert type(res["reward_score"]) is float
            assert res["reward_score"] == 0.5
            assert type(res["reward_extra_info"]["overlong_reward"]) is float
            assert res["reward_extra_info"]["overlong_reward"] == 0.0
            assert math.copysign(1.0, res["reward_extra_info"]["overlong_reward"]) > 0
            assert type(res["reward_extra_info"]["overlong"]) is bool
            assert res["reward_extra_info"]["overlong"] is False
            json.dumps(res)

    asyncio.run(_run())
