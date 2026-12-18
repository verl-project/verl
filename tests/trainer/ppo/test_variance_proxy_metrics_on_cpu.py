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

import math
from types import SimpleNamespace

import torch

from verl.trainer.ppo.metric_utils import compute_variance_proxy_metrics


def test_variance_proxy_uses_unweighted_w_for_small_is_weights():
    pi_t = 0.25
    sum_pi_squared = 0.1
    advantage = 2.0
    is_weight = 1e-6
    batch = SimpleNamespace(
        batch={
            "old_log_probs": torch.tensor([[math.log(pi_t)]]),
            "sum_pi_squared": torch.tensor([[sum_pi_squared]]),
            "response_mask": torch.tensor([[1.0]]),
            "advantages": torch.tensor([[advantage]]),
            "rollout_is_weights": torch.tensor([[is_weight]]),
        }
    )

    metrics = compute_variance_proxy_metrics(batch)

    w_base = 1 - 2 * pi_t + sum_pi_squared
    expected = (is_weight**2) * (advantage**2) * w_base
    assert math.isclose(metrics["variance_proxy/proxy2_total_power"], expected, rel_tol=1e-6)
