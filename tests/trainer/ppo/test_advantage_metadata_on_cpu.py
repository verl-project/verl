# Copyright 2026 Individual Contributor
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

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.trainer_utils import _accepts_metadata_keyword, compute_advantage


@pytest.mark.parametrize("signature", ["explicit", "kwargs", "fixed"])
def test_custom_estimator_metadata_is_forwarded_only_when_accepted(monkeypatch, signature):
    """Rich estimators receive the existing batch objects without breaking fixed signatures."""
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": torch.tensor([[0.0, 1.0], [0.0, 2.0]]),
            "response_mask": torch.ones(2, 2),
        },
        non_tensors={"uid": np.array(["p", "p"]), "component": np.array([3.0, 5.0])},
    )
    expected = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])

    def explicit(token_level_rewards, response_mask, config, index, *, batch, non_tensor_batch):
        assert batch is data.batch
        assert non_tensor_batch is data.non_tensor_batch
        scores = torch.tensor(non_tensor_batch["component"])
        advantages = (scores - scores.mean()).unsqueeze(-1) * response_mask
        return advantages, advantages

    def kwargs(token_level_rewards, response_mask, config, index, **metadata):
        assert set(metadata) == {"batch", "non_tensor_batch"}
        return explicit(token_level_rewards, response_mask, config, index, **metadata)

    def fixed(token_level_rewards, response_mask, config, index):
        return expected, expected

    estimator = {"explicit": explicit, "kwargs": kwargs, "fixed": fixed}[signature]
    monkeypatch.setitem(core_algos.ADV_ESTIMATOR_REGISTRY, "test_metadata", estimator)
    result = compute_advantage(data, adv_estimator="test_metadata", config={})
    torch.testing.assert_close(result.batch["advantages"], expected.to(result.batch["advantages"].dtype))
    torch.testing.assert_close(result.batch["returns"], result.batch["advantages"])


def test_positional_only_metadata_parameter_is_not_passed_as_keyword():
    """A same-named positional-only argument is not an opt-in to a keyword."""

    def estimator(batch=None, /):
        pass

    assert not _accepts_metadata_keyword(estimator, "batch")


def test_uninspectable_estimator_does_not_receive_metadata(monkeypatch):
    """Callables without an inspectable signature keep their existing argument contract."""

    def unavailable(fn):
        raise ValueError("signature unavailable")

    monkeypatch.setattr("verl.trainer.ppo.trainer_utils.inspect.signature", unavailable)
    assert not _accepts_metadata_keyword(object(), "batch")
