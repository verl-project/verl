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

"""Compatibility for PPO reward options that predate the reward config group."""

import re
import warnings
from pathlib import Path

from hydra.core.hydra_config import HydraConfig
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import DictConfig, OmegaConf, open_dict

LEGACY_REWARD_SECTIONS = ("reward_model", "custom_reward_function", "sandbox_fusion")


def remove_legacy_reward_sections(config: DictConfig) -> None:
    """Detach references to legacy sections before removing them from the original config."""
    if not any(name in config for name in LEGACY_REWARD_SECTIONS):
        return

    # Only resolve paths rooted in a section being removed. Other options can still
    # contain mandatory values or depend on overrides applied after migration.
    reference = re.compile(
        r"""\$\{\s*(?:oc\.(?:select|dict\.keys|dict\.values)\s*:\s*['"]?)?(\.*)\[?(\$\{[\w.-]+\}|[\w-]+)"""
    )
    updates = []

    def uses_legacy_section(node, value, depth):
        for dots, name in reference.findall(value):
            # A relative path needs one dot per level to address the root.
            if dots and len(dots) != depth:
                continue
            if name.startswith("${"):
                # The first path component can itself be an interpolation.
                path = name[2:-1]
                origin = node if path.startswith(".") else config
                target = OmegaConf.select(origin, path, throw_on_resolution_failure=False)
                if not isinstance(target, str):
                    continue
                name = target.partition(".")[0].partition("[")[0]
            if name in LEGACY_REWARD_SECTIONS:
                return True
        return False

    def collect(node, raw, depth):
        items = raw.items() if isinstance(raw, dict) else enumerate(raw)
        for key, value in items:
            if depth == 1 and key in (*LEGACY_REWARD_SECTIONS, "hydra"):
                continue
            if isinstance(value, dict | list):
                collect(node[key], value, depth + 1)
            elif (
                isinstance(value, str)
                and OmegaConf.is_interpolation(node, key)
                and uses_legacy_section(node, value, depth)
            ):
                resolved = node[key]
                if OmegaConf.is_config(resolved):
                    resolved = OmegaConf.to_container(resolved, resolve=True)
                updates.append((node, key, resolved))

    collect(config, OmegaConf.to_container(config, resolve=False), 1)
    for node, key, value in updates:
        node[key] = value
    with open_dict(config):
        for name in LEGACY_REWARD_SECTIONS:
            config.pop(name, None)


def _explicit_reward_keys(config: DictConfig) -> set[str]:
    # An explicit choice can equal the built-in default, e.g. name=naive.
    if HydraConfig.initialized():
        overrides = HydraConfig.get().overrides.task
    else:
        overrides = OmegaConf.select(config, "hydra.overrides.task", default=[])
    keys = set()

    def collect(path, value):
        if isinstance(value, dict):
            for key, child in value.items():
                collect(f"{path}.{key}", child)
        else:
            keys.add(path)

    for override in OverridesParser.create().parse_overrides(
        [item for item in overrides if item.lstrip("+").startswith(("reward.", "reward="))]
    ):
        collect(override.key_or_group, override.value())
    return keys


def normalize_reward_config(config: DictConfig) -> None:
    """Apply legacy PPO options before validation, preserving new settings and their defaults."""
    aliases = {
        "reward_model.num_workers": "reward.num_workers",
        "reward_model.reward_manager": "reward.reward_manager.name",
        "reward_model.reward_loop_source": "reward.reward_manager.source",
        "reward_model.reward_loop_module_path": "reward.reward_manager.module.path",
        "reward_model.reward_loop_class_name": "reward.reward_manager.name",
        "reward_model.model.path": "reward.reward_model.model_path",
        "reward_model.reward_kwargs": "reward.reward_kwargs",
        "reward_model.sandbox_fusion": "reward.sandbox_fusion",
    }
    pending = {}
    ignored = []
    conflicts = []

    def collect(source, dest, value):
        if value is None and not any(k in source[:-1] for k in ("reward_kwargs", "engine_kwargs")):
            return
        name = ".".join(map(str, source))
        if name in aliases:
            dest = tuple(aliases[name].split("."))
        if isinstance(value, DictConfig):
            for key, child in value.items():
                collect((*source, key), (*dest, key), child)
        elif dest in pending and pending[dest][1] != value:
            conflicts.append(f"{name} and {pending[dest][0]}")
        else:
            pending[dest] = (name, value)

    for name in LEGACY_REWARD_SECTIONS:
        collect((name,), ("reward", name), config.get(name))
    if not pending:
        return

    # Compare against the shipped group, not a second list of hard-coded defaults.
    defaults = OmegaConf.load(Path(__file__).parents[1] / "config/reward/reward.yaml")
    # A standalone mapping without the PPO reward group has no inherited values.
    has_group = OmegaConf.select(config, "reward._target_") == defaults._target_
    explicit = _explicit_reward_keys(config)
    unset = object()
    updates = {}
    for path, (source, value) in pending.items():
        dest = ".".join(map(str, path))
        # User-defined keys are valid in these dictionaries only. Check the schema
        # by key, since mandatory options such as rollout.name have no default.
        default = unset
        if "reward_kwargs" not in path and "engine_kwargs" not in path:
            group = defaults
            for key in path[1:-1]:
                if not isinstance(group, DictConfig):
                    break
                group = group.get(key)
            if not isinstance(group, DictConfig) or path[-1] not in group.keys():
                ignored.append(source)
                continue
            default = group.get(path[-1], unset)
        current = config
        for key in path:
            if not isinstance(current, DictConfig):
                # Never overwrite a scalar parent with a dictionary.
                conflicts.append(f"{source} and {dest}")
                break
            current = current.get(key, unset)
            if current is unset:
                updates[path] = value
                break
        else:
            if current == value and isinstance(current, bool) == isinstance(value, bool):
                continue
            if not has_group or dest in explicit or current != default:
                conflicts.append(f"{source} and {dest}")
            else:
                updates[path] = value
    if conflicts:
        raise ValueError("Conflicting reward settings: " + ", ".join(conflicts))

    mapping = ", ".join(
        f"{key} -> {'.'.join(map(str, path))}" for path, (key, _) in pending.items() if key not in ignored
    )
    if mapping:
        warnings.warn(f"Deprecated PPO reward options: {mapping}", FutureWarning, stacklevel=2)
    if ignored:
        warnings.warn("No PPO equivalent for: " + ", ".join(ignored), UserWarning, stacklevel=2)
    # Keep literal keys in user-supplied kwargs (including keys containing dots).
    for path, value in updates.items():
        parent = config
        for key in path[:-1]:
            if key not in parent:
                with open_dict(parent):
                    parent[key] = {}
            parent = parent[key]
        with open_dict(parent):
            parent[path[-1]] = value
