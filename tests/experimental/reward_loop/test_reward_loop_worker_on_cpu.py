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

from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from verl.experimental.reward_loop import reward_loop


@pytest.mark.parametrize("tokenizer_path", [None, "custom-tokenizer"])
@pytest.mark.parametrize("trust_remote_code", [None, False, True])
def test_reward_input_tokenizer_respects_actor_trust(monkeypatch, tokenizer_path, trust_remote_code):
    model = {"path": "actor", "tokenizer_path": tokenizer_path}
    if trust_remote_code is not None:
        model["trust_remote_code"] = trust_remote_code
    config = OmegaConf.create({"actor_rollout_ref": {"model": model}, "reward": {"reward_model": {"enable": False}}})
    tokenizer = Mock()
    monkeypatch.setattr(reward_loop, "copy_to_local", lambda path: f"/local/{path}")
    monkeypatch.setattr(reward_loop, "hf_tokenizer", tokenizer)
    monkeypatch.setattr(reward_loop, "load_reward_manager", Mock())
    monkeypatch.setattr(reward_loop, "get_event_loop", Mock())

    reward_loop.RewardLoopWorker(config)

    tokenizer.assert_called_once_with(
        f"/local/{tokenizer_path or 'actor'}", trust_remote_code=trust_remote_code is True
    )
