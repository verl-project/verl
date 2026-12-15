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
"""The trainer's acceptance-metric gate follows rollout, not training MTP."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.trainer.ppo.v1 import trainer_base


class _Trainer(trainer_base.PPOTrainer):
    def on_step_end(self):
        pass

    def on_sample_end(self):
        pass


class _MetricData(dict):
    def to_padded_tensor(self):
        return TensorDict({"rm_scores": torch.ones(1, 1)}, batch_size=[1])


@pytest.mark.parametrize(
    "model_enabled,rollout_enabled,enable_rollout,expected",
    [(False, True, True, True), (True, False, True, False), (True, True, False, False), (True, True, True, True)],
)
def test_metric_collection_follows_rollout_mtp(monkeypatch, model_enabled, rollout_enabled, enable_rollout, expected):
    trainer = _Trainer.__new__(_Trainer)
    trainer.config = OmegaConf.create(
        {
            "algorithm": {"use_kl_in_reward": False},
            "actor_rollout_ref": {
                "model": {"mtp": {"enable": model_enabled, "enable_rollout": model_enabled}},
                "rollout": {"mtp": {"enable": rollout_enabled, "enable_rollout": enable_rollout}},
            },
        }
    )
    trainer.global_steps = 1
    trainer.use_critic = False
    trainer._rollout_moe_lb_metrics_accumulator = None
    trainer._get_n_gpus_for_throughput = lambda: 1
    data = _MetricData(
        num_turns=torch.tensor([1]),
        prompts=SimpleNamespace(offsets=lambda: torch.tensor([0, 2])),
        responses=SimpleNamespace(offsets=lambda: torch.tensor([0, 3])),
    )
    monkeypatch.setattr(trainer_base, "get_metric_data_with_optional_routed_experts", lambda **kwargs: data)
    for name in (
        "compute_moe_lb_metrics",
        "compute_data_metrics",
        "compute_timing_metrics",
        "compute_throughout_metrics",
        "compute_variance_proxy_metrics",
    ):
        monkeypatch.setattr(trainer_base, name, lambda **kwargs: {})
    counters = {"spec_num_draft_tokens": 12, "spec_num_accepted_tokens": 5, "spec_num_verify_steps": 4}
    get_stats = Mock(return_value={"extra_fields": np.array([counters], dtype=object)})
    monkeypatch.setattr(trainer_base.tq, "kv_batch_get", get_stats)
    batch = SimpleNamespace(
        keys=["sample"], partition_id="train", tags=[{"min_global_steps": 0, "max_global_steps": 0}]
    )
    metrics = {}

    metric_data = trainer._fetch_metric_data(batch)
    trainer._compute_metrics(batch, metric_data, metrics, {}, global_steps=1, epoch=0)

    if expected:
        get_stats.assert_called_once_with(keys=["sample"], partition_id="train", select_fields=["extra_fields"])
        assert metrics["rollout/spec_accept_rate"] == 5 / 12
        assert metrics["rollout/spec_accept_length"] == 2.25
    else:
        get_stats.assert_not_called()
        assert "rollout/spec_accept_rate" not in metrics
        assert "rollout/spec_accept_length" not in metrics
