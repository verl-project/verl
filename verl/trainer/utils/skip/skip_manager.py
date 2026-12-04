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

import functools
import inspect
from typing import Callable

from verl.trainer.utils.skip.base_skip import SKIP_REGISTRY
from verl.trainer.utils.skip.config import SkipManagerConfig
from verl.utils.misc.config import omega_conf_to_dataclass


def _config_replay_kwargs(skip, prompts):
    if getattr(skip, "load_mode", None) == "config" and "__rollout_n__" in prompts:
        return {"requested_n": prompts["__rollout_n__"]}
    return {}


class SkipManager:
    """SkipManager is a manager for skip.

    Class attributes default here so code paths (e.g. tests or modules that only import
    ``@SkipManager.annotate_tq``) work **before** ``SkipManager.init(config)`` runs — decorators
    then no-op until the trainer initializes skip state.
    """

    config: SkipManagerConfig | None = None
    step: int = -1
    # This step is shared across all skip_instances
    # Different enabled skip_instances (no online step acquisition) shall use the same step definition.
    skip_instances: dict = {}  # noqa: RUF012 — intentionally mutable class defaults, reset in ``init``

    @classmethod
    def init(cls, config):
        cls.config = omega_conf_to_dataclass(config.skip, dataclass_type=SkipManagerConfig)
        cls.step = -1
        cls.skip_instances = {}
        for name, skip_cls in SKIP_REGISTRY.items():
            local_cfg = getattr(cls.config, name, None)
            if local_cfg is None:
                continue
            instance = skip_cls(local_cfg, config)
            cls.skip_instances[name] = instance

    @classmethod
    def set_step(cls, step: int):
        cls.step = step

    @classmethod
    def annotate_tq(cls, role: str, phase: str):
        """V1 TransferQueue-based skip decorator.

        The synchronous ``phase="submit"`` branch supports inject-then-sample
        callers. Streaming dataloader actors use the asynchronous ``phase="sample"``
        branch:

        - Cache misses run the original ``sample`` and persist its ``KVBatchMeta``.
        - Cache hits advance the actor-owned dataloader, inject one cached inner
          batch under fresh uids, and return that exact batch without normal sampling.
        """

        def decorator(func: Callable) -> Callable:
            if inspect.iscoroutinefunction(func):

                @functools.wraps(func)
                async def async_wrapper(self, *args, **kwargs):
                    if phase != "sample":
                        return await func(self, *args, **kwargs)
                    skip_instance = cls.skip_instances.get(role)
                    if skip_instance is None or not skip_instance.is_enabled():
                        return await func(self, *args, **kwargs)

                    call = inspect.signature(func).bind(self, *args, **kwargs)
                    call.apply_defaults()
                    step = call.arguments["global_steps"]
                    partition_id = call.arguments["partition_id"]
                    prompts = call.arguments["prompts"]
                    if partition_id != "train" or prompts is not None or step not in skip_instance.steps:
                        return await func(self, *args, **kwargs)

                    if not skip_instance.should_load_v1_sample(step, self.trainer_mode):
                        result = await func(self, *args, **kwargs)
                        batch = result[0]
                        if skip_instance.should_save(step, batch.partition_id):
                            skip_instance.prepare_data(step=step, batch=batch, global_steps=step)
                        return result

                    cls.set_step(step)
                    self.global_steps = step
                    if hasattr(self, "_validation_active"):
                        self._validation_active = False
                    fresh_batch = self._next_train_batch(call.arguments["batch_size"])
                    batch = skip_instance.load_v1_sample(
                        step=step,
                        new_prompt_uids=list(fresh_batch["uid"]),
                        global_steps=step,
                        partition_id=partition_id,
                        **_config_replay_kwargs(skip_instance, fresh_batch),
                    )
                    if batch is None:
                        # Pass the batch already consumed by the actor through its normal live dispatch.
                        call.arguments["prompts"] = fresh_batch
                        return await func(*call.args, **call.kwargs)
                    return batch, {}, len(batch)

                return async_wrapper

            @functools.wraps(func)
            def wrapper(self, *args, **kwargs):
                skip_instance = cls.skip_instances.get(role)
                if skip_instance is None or not skip_instance.is_enabled():
                    return func(self, *args, **kwargs)
                step = cls.step
                if step not in skip_instance.steps:
                    return func(self, *args, **kwargs)

                if phase == "submit":
                    # Always prepare batch (keeps dataloader aligned on cache-hit steps)
                    batch = self._next_train_batch()
                    if skip_instance.maybe_load_and_inject(
                        step,
                        list(batch["uid"]),
                        **_config_replay_kwargs(skip_instance, batch),
                    ):
                        return
                    self._submit_batch_to_rollout(batch)
                    return

                # phase == "sample": post-save after original sample runs
                result = func(self, *args, **kwargs)
                # Sampling returns (batch, off_policy_metrics)
                batch = result[0] if isinstance(result, tuple) else result
                if skip_instance.should_save(step, batch.partition_id):
                    skip_instance.prepare_data(step=step, batch=batch, global_steps=step)
                return result

            return wrapper

        return decorator
