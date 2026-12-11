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

import logging
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl.trainer.distillation.losses import DistillationLossSettings, distillation_loss, register_distillation_loss
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config import ActorConfig, CriticConfig, DistillationLossConfig
from verl.workers.utils import losses
from verl.workers.utils.losses import ppo_loss, value_loss

_DRGRPO = "seq-mean-token-sum-norm"
_RESPONSE_LENGTHS = (2, 8)
_PROMPT_LENGTH = 3


def _response_rows(lengths, value, dtype):
    return torch.nested.as_nested_tensor(
        [torch.full((length,), value, dtype=dtype) for length in lengths], layout=torch.jagged
    )


@pytest.fixture(params=[(ActorConfig, ppo_loss), (CriticConfig, value_loss)], ids=["actor", "critic"])
def loss_entry_point(request):
    return request.param


def _run_loss(loss_entry_point, split, *, mode=_DRGRPO, scale=None, rollout_response_length=None):
    config_cls, loss_fn = loss_entry_point
    config = config_cls(strategy="fsdp", rollout_n=1, loss_agg_mode=mode, loss_scale_factor=scale)
    total_loss = 0.0
    gradients = []
    for lengths in split:
        data = TensorDict(
            {
                "prompts": _response_rows([_PROMPT_LENGTH] * len(lengths), 0, torch.long),
                "responses": _response_rows(lengths, 0, torch.long),
                "response_mask": _response_rows(lengths, True, torch.bool),
                "old_log_probs": _response_rows(lengths, -1.0, torch.float32),
                "advantages": _response_rows(lengths, 1.0, torch.float32),
                "values": _response_rows(lengths, -1.0, torch.float32),
                "returns": _response_rows(lengths, 0.0, torch.float32),
            },
            batch_size=[len(lengths)],
        )
        tu.assign_non_tensor(
            data, dp_size=1, batch_num_tokens=sum(_RESPONSE_LENGTHS), global_batch_size=len(_RESPONSE_LENGTHS)
        )
        if rollout_response_length is not None:
            tu.assign_non_tensor(data, rollout_response_length=rollout_response_length)

        leaves = [torch.full((_PROMPT_LENGTH + length,), -1.0, requires_grad=True) for length in lengths]
        model_output = torch.nested.as_nested_tensor(leaves, layout=torch.jagged)
        loss, _ = loss_fn(config, {"log_probs": model_output, "values": model_output}, data)
        loss.backward()
        total_loss += loss.item()
        gradients.extend(leaf.grad.tolist() for leaf in leaves)
    return total_loss, gradients


def test_default_drgrpo_scale_is_microbatch_invariant(loss_entry_point):
    horizon = max(_RESPONSE_LENGTHS)
    whole = _run_loss(loss_entry_point, [_RESPONSE_LENGTHS], rollout_response_length=horizon)
    split = _run_loss(loss_entry_point, [(2,), (8,)], rollout_response_length=horizon)
    assert split == whole


def test_default_drgrpo_scale_uses_horizon_even_if_all_responses_are_shorter(loss_entry_point):
    horizon = 16
    whole = [_RESPONSE_LENGTHS]
    assert _run_loss(loss_entry_point, whole, rollout_response_length=horizon) == _run_loss(
        loss_entry_point, whole, scale=horizon
    )


@pytest.mark.parametrize(
    ("mode", "scale"),
    [
        ("token-mean", None),
        ("token-sum", None),
        ("seq-mean-token-sum", None),
        ("seq-mean-token-mean", None),
        (_DRGRPO, 4),
    ],
)
def test_other_modes_and_explicit_drgrpo_scale_ignore_rollout_horizon(loss_entry_point, mode, scale):
    split = [(2,), (8,)]
    assert _run_loss(loss_entry_point, split, mode=mode, scale=scale, rollout_response_length=16) == _run_loss(
        loss_entry_point, split, mode=mode, scale=scale
    )


def test_default_drgrpo_scale_without_horizon_uses_padded_width(loss_entry_point):
    whole = [_RESPONSE_LENGTHS]
    assert _run_loss(loss_entry_point, whole) == _run_loss(loss_entry_point, whole, scale=max(_RESPONSE_LENGTHS))


def _missing_horizon_warnings(caplog):
    return [r for r in caplog.records if "rollout_response_length" in r.getMessage()]


def test_missing_horizon_warns_only_once(loss_entry_point, monkeypatch, caplog):
    monkeypatch.setattr(losses, "_warned_missing_rollout_response_length", False)
    with caplog.at_level(logging.WARNING, logger=losses.logger.name):
        _run_loss(loss_entry_point, [(2,), (8,)])
        _run_loss(loss_entry_point, [_RESPONSE_LENGTHS])
    assert len(_missing_horizon_warnings(caplog)) == 1


@pytest.mark.parametrize(
    ("mode", "scale", "horizon"), [(_DRGRPO, None, 16), (_DRGRPO, 4, None), ("token-mean", None, None)]
)
def test_no_missing_horizon_warning_when_not_needed(loss_entry_point, monkeypatch, caplog, mode, scale, horizon):
    monkeypatch.setattr(losses, "_warned_missing_rollout_response_length", False)
    with caplog.at_level(logging.WARNING, logger=losses.logger.name):
        _run_loss(loss_entry_point, [(2,), (8,)], mode=mode, scale=scale, rollout_response_length=horizon)
    assert _missing_horizon_warnings(caplog) == []


@register_distillation_loss(DistillationLossSettings(names=["_test_drgrpo_unit"], use_estimator=True))
def _unit_distillation_loss(config, distillation_config, model_output, data):
    mask = data["response_mask"].to_padded_tensor(False)
    return torch.ones(mask.shape), {}


def _run_distillation_loss(split, *, rollout_response_length):
    config = ActorConfig(strategy="fsdp", rollout_n=1, loss_agg_mode=_DRGRPO)
    distillation_config = SimpleNamespace(
        distillation_loss=DistillationLossConfig(
            loss_mode="_test_drgrpo_unit", loss_max_clamp=None, use_policy_gradient=False
        )
    )
    total_loss = 0.0
    for lengths in split:
        data = TensorDict({"response_mask": _response_rows(lengths, True, torch.bool)}, batch_size=[len(lengths)])
        tu.assign_non_tensor(
            data,
            dp_size=1,
            batch_num_tokens=sum(_RESPONSE_LENGTHS),
            global_batch_size=len(_RESPONSE_LENGTHS),
            rollout_response_length=rollout_response_length,
        )
        loss, _ = distillation_loss(config, distillation_config, {}, data)
        total_loss += loss.item()
    return total_loss


def test_default_drgrpo_scale_applies_to_distillation_loss():
    horizon = 16
    whole = _run_distillation_loss([_RESPONSE_LENGTHS], rollout_response_length=horizon)
    split = _run_distillation_loss([(2,), (8,)], rollout_response_length=horizon)
    # Each sample's token sum (2 and 8) averaged over the global batch of 2, divided by the rollout horizon.
    assert whole == split == pytest.approx(sum(_RESPONSE_LENGTHS) / len(_RESPONSE_LENGTHS) / horizon)
