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
"""Driver-side sample logging for V1 PPO rollouts."""

import inspect
from collections.abc import Callable

from hydra.utils import get_method
from tensordict import TensorDict

from verl.protocol import DataProto
from verl.utils.tensor import tensordict_utils as tu

# Private queue field, separate from user-provided advantage inputs.
ROLLOUT_LOG_REWARD_FIELD = "__verl_rollout_log_reward_info__"


def load_rollout_log_function(path: str | None) -> Callable | None:
    """Resolve the optional hook before launching workers, without executing user code on samples."""
    if path is None:
        return None
    try:
        hook = get_method(path)
        if inspect.iscoroutinefunction(hook) or inspect.iscoroutinefunction(hook.__call__):
            raise TypeError("expected a synchronous function")
        inspect.signature(hook).bind(
            step=None,
            inputs=None,
            outputs=None,
            scores=None,
            ground_truths=None,
            reward_extra_infos=None,
            batch=None,
            timing=None,
            config=None,
        )
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid trainer.custom_rollout_log_function {path!r}: {exc}") from exc
    return hook


def log_rollout_samples(hook, *, step, config, timing, validate, keys, data: TensorDict, inputs, outputs, scores, gts):
    """Pass only the logging columns to the hook, in the same order as the decoded samples."""
    if not keys:
        return False
    # A scorer can omit a field on any row, including the first one.
    rows = tu.get(data, ROLLOUT_LOG_REWARD_FIELD)
    if rows is None:
        rows = [
            fields.get("reward_extra_info", {}) if isinstance(fields, dict) else {}
            for fields in tu.get(data, "extra_fields", [])
        ]
    reward_extra_infos = {}
    for i, row in enumerate(rows):
        for name, value in (row or {}).items():
            if name not in reward_extra_infos:
                reward_extra_infos[name] = [None] * len(keys)
            reward_extra_infos[name][i] = value
    batch = DataProto.from_tensordict(data, meta_info={"validate": validate, "keys": list(keys)})
    handled = hook(
        step=step,
        inputs=inputs,
        outputs=outputs,
        scores=scores,
        ground_truths=gts,
        reward_extra_infos=reward_extra_infos,
        batch=batch,
        timing=dict(timing),
        config=config,
    )
    if not isinstance(handled, bool):
        raise TypeError("trainer.custom_rollout_log_function must return True or False")
    return handled
