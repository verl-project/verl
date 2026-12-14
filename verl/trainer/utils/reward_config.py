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
from hydra.core.override_parser.types import Quote, QuotedString
from omegaconf import DictConfig, OmegaConf, open_dict
from omegaconf._utils import split_key
from omegaconf.errors import InterpolationResolutionError, InterpolationToMissingValueError, ReadonlyConfigError
from omegaconf.grammar_parser import OmegaConfGrammarParser, parse
from omegaconf.omegaconf import _select_one

LEGACY_REWARD_SECTIONS = ("reward_model", "custom_reward_function", "sandbox_fusion")
_REWARD_ALIASES = {
    "reward_model.num_workers": "reward.num_workers",
    "reward_model.reward_manager": "reward.reward_manager.name",
    "reward_model.reward_loop_source": "reward.reward_manager.source",
    "reward_model.reward_loop_module_path": "reward.reward_manager.module.path",
    "reward_model.reward_loop_class_name": "reward.reward_manager.name",
    "reward_model.model.path": "reward.reward_model.model_path",
    "reward_model.reward_kwargs": "reward.reward_kwargs",
    "reward_model.sandbox_fusion": "reward.sandbox_fusion",
}


def _reference_path(expr) -> str | None:
    """Extract paths from node references and built-in resolvers that take a key."""
    resolver = expr.interpolationResolver()
    if resolver is None:
        return expr.getText()[2:-1].strip()
    if resolver.sequence() and resolver.resolverName().getText() in ("oc.select", "oc.dict.keys", "oc.dict.values"):
        return resolver.sequence().element(0).getText().strip("'\"")
    return None


def _relocate(value, parent, depth):
    """Keep references inside a moved subtree local, and bind escaping paths to their original parent."""
    if isinstance(value, DictConfig):
        return {k: _relocate(v, value, depth + 1) for k, v in value.items_ex(resolve=False)}
    if OmegaConf.is_list(value):
        return [_relocate(v, value, depth + 1) for v in value._iter_ex(resolve=False)]
    if not isinstance(value, str) or "${" not in value or "." not in value:
        return value

    def render(part):
        if not part.getChildCount() or "${" not in part.getText():
            return part.getText()
        text = "".join(render(child) for child in part.getChildren())
        if isinstance(part, OmegaConfGrammarParser.InterpolationContext):
            path = _reference_path(part)
            if path and path.startswith("." * (depth + 1)):
                origin, key = parent._resolve_key_and_root(path)
                # _get_full_key expects one key, including when the parent is a list.
                first, *rest = split_key(key)
                absolute = ".".join([*split_key(origin._get_full_key(first)), *rest])
                text = text.replace(path, absolute, 1)
        return text

    return render(parse(value).text())


def _reference_key(path, node):
    if "${" in path:
        try:
            path = str(node.resolve_parse_tree(parse(path), node=node))
        except InterpolationResolutionError:
            # A selector can depend on a value supplied after migration.
            return None
    return ".".join(split_key(path)).lstrip(".")


def _reward_reference(path, node) -> str | None:
    if not path or path.startswith("."):
        return None
    # Never invoke unrelated resolvers just to inspect a static, non-legacy root.
    root = path.lstrip("[").partition(".")[0].partition("[")[0].rstrip("]")
    if "${" in path and "${" not in root and root not in LEGACY_REWARD_SECTIONS:
        return None
    key = _reference_key(path, node)
    return key if key and key.partition(".")[0] in LEGACY_REWARD_SECTIONS else None


def _literal(value):
    """Keep resolved strings literal when OmegaConf parses the assigned value again."""
    if isinstance(value, str) and "${" in value:
        return re.sub(r"(\\*)\${", r"\1\1\\${", value)
    return value


def _canonical_key(path: str) -> str:
    for legacy, canonical in _REWARD_ALIASES.items():
        if path == legacy or path.startswith(legacy + "."):
            return canonical + path[len(legacy) :]
    return f"reward.{path}"


def _quote(text):
    return QuotedString(_literal(text), Quote.single).with_quotes()


def _resolver_argument(value, path: str, raw_config: dict) -> str | None:
    """Keep one typed argument without redirecting a selector to itself."""

    # Use OmegaConf's own representation to preserve typed keys and nested templates.
    if isinstance(value, dict | list):
        return "${oc.create:" + _quote(OmegaConf.to_yaml(value)) + "}"
    if isinstance(value, str):
        argument = _quote(value)
    elif value is None or type(value) in (bool, int, float):
        argument = "null" if value is None else str(value)
    else:
        # Some scalar types (e.g. bytes) have no grammar literal. Only reuse
        # a canonical leaf if it stores the value itself, never an alias.
        target = _canonical_key(path)
        raw = raw_config
        for key in target.split("."):
            if not isinstance(raw, dict) or key not in raw:
                return None
            raw = raw[key]
        return "${" + target + "}" if type(raw) is type(value) and raw == value else None
    return "${oc.decode:" + _quote(argument) + "}"


def remove_legacy_reward_sections(config: DictConfig) -> None:
    """Detach references to legacy sections before removing them from the original config."""
    if not any(name in config for name in LEGACY_REWARD_SECTIONS):
        return

    updates = []
    missing = object()
    raw_config = OmegaConf.to_container(config, resolve=False)

    def snapshot(value):
        if OmegaConf.is_config(value):
            return collect(value, _relocate(value, None, 0), copy=True)
        return value

    def preserve(part, node, *, nested=False):
        """Return the lazy expression, or None to capture its current value."""
        if isinstance(part, OmegaConfGrammarParser.InterpolationContext):
            path = _reference_path(part)
            if path and path.startswith("."):
                origin, key = node._resolve_key_and_root(path)
                if origin is config:
                    path = key
            path = _reward_reference(path, node)
            if path:
                source = OmegaConf.select(config, path, default=missing)
                if source is not missing:
                    if not nested:
                        return None
                    # A reference to the new key could point back to this resolver.
                    # Capture the old argument, not the result of the outer expression.
                    if part.interpolationResolver() is not None:
                        source = node.resolve_parse_tree(part, node=node)
                    return _resolver_argument(snapshot(source), path, raw_config)
        if not part.getChildCount() or "${" not in part.getText():
            return part.getText()
        children = [preserve(child, node, nested=True) for child in part.getChildren()]
        return None if None in children else "".join(children)

    def detach(node, key, value):
        # Escaped opening delimiters are text tokens, never substitutions.
        expressions = parse(value).text().interpolation()
        if not expressions:
            return value
        live = []
        for expr in expressions:
            retained = preserve(expr, node)
            if retained is not None:
                live.append((expr, retained))
        if not live:
            # A standalone reference may point back to its own destination.
            return _literal(snapshot(node[key]))

        # Resolve only the spans between independent expressions. In particular a
        # mandatory field in a live expression may not be populated yet.
        parts = []
        start = 0
        for expr, retained in live:
            span = value[start : expr.start.start]
            if "${" in span:
                # Keep the original escapes on the following interpolation.
                text = span.rstrip("\\")
                literal = str(node.resolve_parse_tree(parse(text), node=node, key=key))
                span = re.sub(r"\\+\Z", lambda m: m[0] * 2, _literal(literal)) + span[len(text) :]
            parts.append(span + retained)
            start = expr.stop.stop + 1
        tail = value[start:]
        if "${" in tail:
            tail = _literal(str(node.resolve_parse_tree(parse(tail), node=node, key=key)))
        return "".join(parts) + tail

    def collect(node, raw, *, copy=False):
        # Detached subtrees can be edited in the snapshot. Stage all changes to
        # the original config so later references still see the original values.
        items = raw.items() if isinstance(raw, dict) else enumerate(raw)
        for key, value in items:
            if node is config and key in (*LEGACY_REWARD_SECTIONS, "hydra"):
                continue
            if isinstance(value, dict | list):
                collect(node[key], value, copy=copy)
            elif (
                isinstance(value, str)
                and "${" in value
                and (any(name in value for name in LEGACY_REWARD_SECTIONS) or value.count("${") > 1)
            ):
                replacement = detach(node, key, value)
                if copy:
                    raw[key] = replacement
                elif replacement != value:
                    updates.append((node, key, replacement))
        return raw

    collect(config, raw_config)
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


def _same_setting(left, right) -> bool:
    """Keep boolean flags distinct from integers, including inside lists of options."""
    if isinstance(left, DictConfig) and isinstance(right, DictConfig):
        return left.keys() == right.keys() and all(_same_setting(left[k], right[k]) for k in left)
    if OmegaConf.is_list(left) and OmegaConf.is_list(right):
        return len(left) == len(right) and all(_same_setting(a, b) for a, b in zip(left, right, strict=True))
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def _check_reward_dependencies(config, updates):
    """Check only references reachable from legacy writes, before changing the config."""
    if not any(isinstance(v, list | dict) or (isinstance(v, str) and "${" in v) for v in updates.values()):
        return

    # Keep a detached copy of just the pending values. Lists are written as a unit,
    # but a reference can target any element, including through a dictionary.
    values = OmegaConf.create(list(updates.values()), flags={"allow_objects": True})
    staged = {path: values._get_node(index) for index, path in enumerate(updates)}
    active = {}
    checked = set()

    def lookup(path):
        # Resolve aliases in the parent, never the leaf. Reading the leaf would
        # resolve oc.select too early and hide its dependency on a pending write.
        prefix = path
        while prefix and prefix not in staged:
            prefix = prefix[:-1]
        pending = bool(prefix)
        if pending:
            node = staged[prefix]
        else:
            prefix = path[:-1]
            node = OmegaConf.select(config, ".".join(map(str, prefix)), throw_on_resolution_failure=False)
            if not OmegaConf.is_config(node):
                return path, None
        for key in path[len(prefix) :]:
            if not OmegaConf.is_config(node):
                break
            node, key = _select_one(node, str(key), throw_on_missing=False, throw_on_type_error=False)
            if node is None:
                return path, None
            prefix = (*prefix, key)
            if pending:
                staged[prefix] = node
        return prefix, node

    def references(value, path):
        if isinstance(value, dict | list):
            keys = value.keys() if isinstance(value, dict) else range(len(value))
            for key in keys:
                yield (*path, key), None
        elif isinstance(value, str) and "${" in value:
            stack = list(parse(value).text().interpolation())
            while stack:
                part = stack.pop()
                if part.getChildCount():
                    stack.extend(part.getChildren())
                if not isinstance(part, OmegaConfGrammarParser.InterpolationContext):
                    continue
                ref = _reference_path(part)
                if not ref:
                    continue
                dots = len(ref) - len(ref.lstrip("."))
                base = path[:-dots] if dots else ()
                key = _reference_key(ref[dots:], config)
                if key:
                    yield (*base, *key.split(".")), part

    def visit(path):
        path, node = lookup(path)
        if node is None or path in checked:
            return
        if path in active:
            chain = list(active)
            check_cycle(chain[chain.index(path) :])
            return
        value = node._value()
        for target, expr in references(value, path):
            active[path] = expr if expr and value == expr.getText() else None
            visit(target)
            del active[path]
        checked.add(path)

    def check_cycle(cycle):
        # A fallback followed only by plain aliases has an unambiguous default.
        # Multiple writes or a transformed value would require choosing a fixed point.
        writes = [p for p in cycle if p in staged]
        if not writes:
            return
        key = writes[0]
        selector = cycle[cycle.index(key) - 1]
        expr = active[selector]
        resolver = expr.interpolationResolver() if expr is not None else None
        if (
            len(writes) != 1
            or resolver is None
            or resolver.resolverName().getText() != "oc.select"
            or any(active[k] is None or active[k].interpolationResolver() is not None for k in cycle if k != selector)
        ):
            names = [".".join(map(str, k)) for k in cycle]
            raise ValueError("Conflicting reward settings: circular reference through " + ", ".join(names))
        fallback = resolver.sequence().element(1)
        text = fallback.getText() if fallback else "null"
        if selector != key:
            _, source = lookup(selector)
            text = _relocate(text, source._get_parent(), 0)
        staged[key]._set_value("${oc.decode:" + _quote(text) + "}")

    for path in updates:
        visit(path)
    updates.update(zip(updates, OmegaConf.to_container(values, resolve=False), strict=True))


def normalize_reward_config(config: DictConfig) -> None:
    """Apply legacy PPO options before validation, preserving new settings and their defaults."""
    pending = {}
    ignored = []
    conflicts = []

    def collect(source, dest, value, raw, depth=0):
        if value is None and not any(k in source[:-1] for k in ("reward_kwargs", "engine_kwargs")):
            return
        name = ".".join(map(str, source))
        if name in _REWARD_ALIASES:
            dest = tuple(_REWARD_ALIASES[name].split("."))
        if isinstance(value, DictConfig):
            # Free-form kwargs move together. A relative reference to a sibling
            # within them must continue to track that sibling after the move.
            if depth or source[-1] in ("reward_kwargs", "engine_kwargs"):
                depth += 1
            for key, child in value.items_ex(resolve=False):
                if child is None and not depth:
                    continue
                stored = child if isinstance(child, DictConfig) else _relocate(child, value, depth)
                try:
                    effective = value[key]
                except InterpolationToMissingValueError:
                    # A custom argument may depend on a mandatory field filled after migration.
                    if not depth:
                        raise
                    effective = child
                collect((*source, key), (*dest, key), effective, stored, depth)
        elif dest in pending and not _same_setting(pending[dest][1], value):
            conflicts.append(f"{name} and {pending[dest][0]}")
        else:
            # Compare effective values but store the template, including escapes.
            pending[dest] = (name, value, raw)

    for name in LEGACY_REWARD_SECTIONS:
        section = config.get(name)
        collect((name,), ("reward", name), section, section)
    if not pending:
        return

    # Compare against the shipped group, not a second list of hard-coded defaults.
    defaults = OmegaConf.load(Path(__file__).parents[1] / "config/reward/reward.yaml")
    # A standalone mapping without the PPO reward group has no inherited values.
    has_group = OmegaConf.select(config, "reward._target_") == defaults._target_
    explicit = _explicit_reward_keys(config)
    unset = object()
    updates = {}
    for path, (source, value, stored) in pending.items():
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
        write_parent = None
        for key in path:
            if not isinstance(current, DictConfig):
                # Never overwrite a scalar parent with a dictionary.
                conflicts.append(f"{source} and {dest}")
                break
            parent = current
            current = parent.get(key, unset)
            if current is unset:
                updates[path] = stored
                break
            # The first alias must be replaced on its owner before writing below it.
            if write_parent is None and OmegaConf.is_interpolation(parent, key):
                write_parent = parent
        else:
            if _same_setting(current, value):
                continue
            if not has_group or dest in explicit or not _same_setting(current, default):
                conflicts.append(f"{source} and {dest}")
            else:
                updates[path] = stored
        if path in updates and OmegaConf.is_readonly(parent if write_parent is None else write_parent):
            raise ReadonlyConfigError(f"Cannot update read-only reward setting: {dest}")
    if conflicts:
        raise ValueError("Conflicting reward settings: " + ", ".join(conflicts))

    _check_reward_dependencies(config, updates)
    mapping = ", ".join(
        f"{key} -> {'.'.join(map(str, path))}" for path, (key, _, _) in pending.items() if key not in ignored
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
            elif OmegaConf.is_interpolation(parent, key):
                # Never mutate a shared alias or write into a resolver's temporary result.
                parent[key] = _relocate(parent[key], None, 0)
            parent = parent[key]
        with open_dict(parent):
            parent[path[-1]] = value
