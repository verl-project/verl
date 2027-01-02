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

import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.metric_utils import (
    _compute_response_info,
    compute_throughout_metrics,
    compute_timing_metrics,
)


def test_compute_response_info_handles_zero_length_responses():
    """When responses has width 0, all attention_mask tokens belong to the prompt, not the response."""
    batch = DataProto.from_dict(
        {
            "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.long),
            "responses": torch.empty((2, 0), dtype=torch.long),
        }
    )

    info = _compute_response_info(batch)

    assert torch.equal(info["prompt_length"], torch.tensor([3.0, 4.0]))
    assert torch.equal(info["response_length"], torch.tensor([0.0, 0.0]))


def test_compute_timing_metrics_zero_length_responses_does_not_divide_gen_by_prompt_tokens():
    """With zero response tokens, timing_per_token_ms/gen must be 0.0 while prompt-only stages use prompt tokens."""
    batch = DataProto.from_dict(
        {
            "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.long),
            "responses": torch.empty((2, 0), dtype=torch.long),
        }
    )
    timing_raw = {"gen": 0.5, "ref": 0.6}

    metrics = compute_timing_metrics(batch, timing_raw)

    assert metrics["timing_s/gen"] == 0.5
    assert metrics["timing_s/ref"] == 0.6
    assert metrics["timing_per_token_ms/gen"] == 0.0
    assert metrics["timing_per_token_ms/ref"] == pytest.approx(0.6 * 1000 / 6)


def test_compute_throughout_metrics_zero_step_time_returns_zero_throughput():
    """Zero step duration must return 0.0 throughput instead of crashing with ZeroDivisionError."""
    batch = DataProto(meta_info={"global_token_num": [100, 200]})

    metrics = compute_throughout_metrics(batch, {"step": 0.0}, n_gpus=4)

    assert metrics["perf/total_num_tokens"] == 300
    assert metrics["perf/time_per_step"] == 0.0
    assert metrics["perf/throughput"] == 0.0


@pytest.mark.parametrize("bad_n_gpus", [0, -1, -8, True, False])
def test_compute_throughout_metrics_rejects_non_positive_n_gpus(bad_n_gpus):
    """Non-positive n_gpus must raise ValueError instead of ZeroDivisionError or negative throughput."""
    batch = DataProto(meta_info={"global_token_num": [100]})

    with pytest.raises(ValueError, match="n_gpus"):
        compute_throughout_metrics(batch, {"step": 1.0}, n_gpus=bad_n_gpus)


@pytest.mark.parametrize("bad_step", [-0.5, float("nan"), float("inf"), float("-inf"), False])
def test_compute_throughout_metrics_rejects_invalid_step_time(bad_step):
    """Negative, non-finite, or boolean step durations must raise ValueError."""
    batch = DataProto(meta_info={"global_token_num": [100]})

    with pytest.raises(ValueError, match="step"):
        compute_throughout_metrics(batch, {"step": bad_step}, n_gpus=2)
