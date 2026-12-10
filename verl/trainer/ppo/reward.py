# Copyright 2025 Individual Contributor: Thibaut Barroyer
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
from __future__ import annotations

import inspect
import multiprocessing
import os
from functools import partial
from typing import TYPE_CHECKING, Any, Optional, cast

from verl.experimental.reward_loop.reward_score import get_default_compute_score, validate_reward_preset

if TYPE_CHECKING:
    from omegaconf import DictConfig

    from verl.experimental.reward_loop.reward_manager.base import RawRewardFn, RewardManagerBase
    from verl.trainer.config.config import ModuleConfig
    from verl.workers.config.reward import RewardManagerConfig


def _call_with_kwargs(raw_fn, extra_kwargs, *args, **kwargs):
    """Calls `raw_fn` by merging `extra_kwargs` into call-time `kwargs`, with `extra_kwargs` taking precedence.

    This function is used to merge additional keyword arguments with the original function's arguments.
    """
    merged_kwargs = {**kwargs, **extra_kwargs}
    return raw_fn(*args, **merged_kwargs)


async def _call_with_kwargs_async(raw_fn, extra_kwargs, *args, **kwargs):
    """Calls `raw_fn` by merging `extra_kwargs` into call-time `kwargs`, with `extra_kwargs` taking precedence.

    This function is used to merge additional keyword arguments with the original function's arguments.
    """
    merged_kwargs = {**kwargs, **extra_kwargs}
    return await raw_fn(*args, **merged_kwargs)


_CUSTOM_REWARD_MODULE_CACHE: dict[tuple[str, int | None], tuple[Any, dict[str, type[RewardManagerBase]]]] = {}


def _load_custom_reward_module_with_registrations(
    module_path: str,
) -> tuple[Any, dict[str, type[RewardManagerBase]]]:
    """Load and cache a custom reward module so top-level ``@register(...)`` decorators run once per process."""
    from verl.experimental.reward_loop.reward_manager.registry import REWARD_MANAGER
    from verl.utils.misc.import_utils import FILE_PATH_PREFIX, PKG_PATH_PREFIX, load_module

    cache_key: tuple[str, int | None] | None = None
    if module_path.startswith(PKG_PATH_PREFIX):
        cache_key = (module_path, None)
    else:
        file_path = module_path[len(FILE_PATH_PREFIX) :] if module_path.startswith(FILE_PATH_PREFIX) else module_path
        if os.path.exists(file_path):
            cache_key = (os.path.abspath(file_path), os.stat(file_path).st_mtime_ns)

    if cache_key is not None:
        cached = _CUSTOM_REWARD_MODULE_CACHE.get(cache_key)
        if cached is not None:
            module, registered = cached
            if all(REWARD_MANAGER.get(name) is cls for name, cls in registered.items()):
                return module, registered

    before = dict(REWARD_MANAGER)
    module = load_module(module_path)
    registered = {name: cls for name, cls in REWARD_MANAGER.items() if before.get(name) is not cls}
    if cache_key is not None:
        _CUSTOM_REWARD_MODULE_CACHE[cache_key] = (module, registered)
    return module, registered


def _load_custom_reward_module(module_path: str) -> Any:
    """Load and cache a custom reward module so top-level ``@register(...)`` decorators run once per process."""
    module, _ = _load_custom_reward_module_with_registrations(module_path)
    return module


def _get_custom_reward_fn_config(config: DictConfig) -> Any:
    reward_cfg = config.get("reward") if config is not None else None
    if reward_cfg is not None:
        return reward_cfg.get("custom_reward_function") or {}
    if config is not None:
        return config.get("custom_reward_function") or {}
    return {}


def _import_custom_reward_module_if_configured(config: DictConfig) -> None:
    """Import ``custom_reward_function.path`` solely to trigger top-level ``@register(...)`` side effects."""
    module_path = _get_custom_reward_fn_config(config).get("path")
    if module_path:
        _load_custom_reward_module_with_registrations(module_path)


def get_custom_reward_fn(config: DictConfig) -> Optional[RawRewardFn]:
    """Load and return a custom reward function from external file.

    Dynamically imports a reward function from a specified file path and wraps
    it with additional keyword arguments from the configuration.

    Args:
        config (dict): Configuration dictionary containing custom_reward_function
                      settings with 'path', 'name', and 'reward_kwargs' fields.

    Returns:
        callable or None: Wrapped reward function with merged kwargs, or None
                         if no custom reward function is configured.

    Raises:
        FileNotFoundError: If the specified reward function file doesn't exist.
        RuntimeError: If there's an error loading the module from file.
        ValueError: If 'path' is configured without 'name' (unless 'path' registers the active custom reward manager).
        AttributeError: If the specified function name isn't found in the module.
    """

    reward_fn_config = _get_custom_reward_fn_config(config)
    module_path = reward_fn_config.get("path")
    if not module_path:
        return None

    module, registered = _load_custom_reward_module_with_registrations(module_path)
    fn_name = reward_fn_config.get("name")
    if not fn_name:
        from verl.experimental.reward_loop.reward_manager.registry import REWARD_MANAGER

        reward_cfg = config.get("reward") if config is not None else None
        reward_manager_cfg = (reward_cfg.get("reward_manager") if reward_cfg is not None else None) or {}
        manager_source = reward_manager_cfg.get("source")
        manager_name = reward_manager_cfg.get("name")
        registered_cls = REWARD_MANAGER.get(manager_name) if manager_source == "register" and manager_name else None
        module_name = getattr(module, "__name__", None)
        is_custom_manager_from_module = bool(
            manager_source == "register"
            and manager_name
            and (
                manager_name in registered
                or (
                    registered_cls is not None
                    and module_name is not None
                    and getattr(registered_cls, "__module__", None) == module_name
                )
            )
        )
        if is_custom_manager_from_module:
            return None
        raise ValueError(
            "custom_reward_function.name must not be null when "
            f"custom_reward_function.path={module_path!r} is configured."
        )
    if not hasattr(module, fn_name):
        raise AttributeError(f"Object not found in module: object_name={fn_name!r}, {module_path=}.")
    raw_fn = getattr(module, fn_name)

    reward_kwargs = dict(reward_fn_config.get("reward_kwargs", {}))
    if not inspect.iscoroutinefunction(raw_fn):
        return partial(_call_with_kwargs, raw_fn, reward_kwargs)
    else:
        return partial(_call_with_kwargs_async, raw_fn, reward_kwargs)


def resolve_reward_manager_cls(config: DictConfig) -> type[RewardManagerBase]:
    """Resolve the reward manager class from ``config`` without instantiating it."""
    reward_manager_cfg: RewardManagerConfig = config.reward.reward_manager
    if reward_manager_cfg.source == "register":
        from verl.experimental.reward_loop.reward_manager import get_reward_manager_cls
        from verl.experimental.reward_loop.reward_manager.registry import REWARD_MANAGER

        if reward_manager_cfg.name not in REWARD_MANAGER:
            # Custom @register(...) reward managers may live inside custom_reward_function.path
            # (matching load_reward_manager) and not yet be imported in this process.
            _import_custom_reward_module_if_configured(config)

        return get_reward_manager_cls(reward_manager_cfg.name)
    elif reward_manager_cfg.source == "importlib":
        from verl.utils.misc.import_utils import load_extern_object

        module_cfg: ModuleConfig | None = reward_manager_cfg.module
        assert module_cfg is not None and module_cfg.path is not None, (
            f"Module path is required when {reward_manager_cfg.source=}, but got {module_cfg=}"
        )
        return cast(
            "type[RewardManagerBase]",
            load_extern_object(module_path=module_cfg.path, object_name=reward_manager_cfg.name),
        )
    else:
        raise ValueError(f"Unknown reward manager source: {reward_manager_cfg.source}")


def load_reward_manager(config: DictConfig, tokenizer: Any, **reward_kwargs: Any) -> RewardManagerBase:
    """
    Load and initialize a reward manager based on the configuration.

    Args:
        config: PPO trainer configuration object containing reward_model fields.
        tokenizer: Tokenizer object used for processing text.
        **reward_kwargs: Additional keyword arguments for the reward manager.

    Returns:
        An instance of the specified reward manager class.
    """

    # Try to get a custom reward function based on the configuration
    # user defined reward manager can be registered in custom_reward_fn
    compute_score = get_custom_reward_fn(config)
    final_compute_score = compute_score

    reward_manager_cfg: RewardManagerConfig = config.reward.reward_manager
    reward_manager_cls = resolve_reward_manager_cls(config)

    default_compute_score_ = get_default_compute_score(reward_manager_cfg.name)

    if compute_score is None:
        preset = config.reward.get("preset")
        if preset is not None:
            validate_reward_preset(preset)

        default_kwargs: dict[str, Any] = {}
        if preset is not None:
            default_kwargs["preset"] = preset

        sandbox_config = config.reward.get("sandbox_fusion")
        sandbox_url = sandbox_config.get("url") if sandbox_config else None
        memory_limit_mb = sandbox_config.get("memory_limit_mb", 1024) if sandbox_config else 1024
        if sandbox_url:
            sandbox_manager = multiprocessing.Manager()
            # Create a semaphore to control concurrent access to the sandbox
            _concurrent_semaphore = sandbox_manager.Semaphore(sandbox_config.get("max_concurrent", 64))
            default_kwargs.update(
                sandbox_fusion_url=sandbox_url,
                concurrent_semaphore=_concurrent_semaphore,
                memory_limit_mb=memory_limit_mb,
            )
        final_compute_score = (
            partial(default_compute_score_, **default_kwargs) if default_kwargs else default_compute_score_
        )

    # Instantiate and return the reward manager with the specified parameters
    return reward_manager_cls(
        config=config,
        tokenizer=tokenizer,
        compute_score=final_compute_score,
        **reward_kwargs,
    )
