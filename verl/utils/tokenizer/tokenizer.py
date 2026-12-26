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
"""Utils for tokenization."""

import ast
import inspect
import sys
import textwrap
import types
import warnings
from functools import lru_cache

import numpy as np

_VISION_PAD_PROCESSORS = frozenset({"Qwen2VLProcessor", "Qwen2_5_VLProcessor", "Qwen3VLProcessor"})

__all__ = [
    "hf_tokenizer",
    "hf_processor",
    "normalize_token_ids",
    "build_multimodal_processor_inputs",
    "get_processor_token_id",
    "collapse_vision_tokens",
    "uses_vision_token_expansion",
]


def normalize_token_ids(tokenized_output) -> list[int]:
    """Normalize tokenizer outputs into a flat ``list[int]``.

    This handles Transformers 4/5 differences where ``apply_chat_template(tokenize=True)``
    may return either ``list[int]`` or a ``BatchEncoding``/mapping with ``input_ids``.
    """

    token_ids = tokenized_output
    if isinstance(tokenized_output, dict):
        if "input_ids" in tokenized_output:
            token_ids = tokenized_output["input_ids"]
    elif hasattr(tokenized_output, "input_ids"):
        token_ids = tokenized_output.input_ids

    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()

    if isinstance(token_ids, tuple):
        token_ids = list(token_ids)

    if isinstance(token_ids, list) and len(token_ids) == 1 and isinstance(token_ids[0], list | tuple):
        token_ids = list(token_ids[0])

    if not isinstance(token_ids, list):
        raise TypeError(f"token_ids must be list-like token ids, got {type(token_ids).__name__}: {token_ids!r}")

    normalized_ids = []
    for idx, token_id in enumerate(token_ids):
        if hasattr(token_id, "item"):
            token_id = token_id.item()
        try:
            normalized_ids.append(int(token_id))
        except (TypeError, ValueError) as e:
            raise TypeError(f"token_id must be int-convertible, got {type(token_id).__name__}: {token_id!r}") from e
    return normalized_ids


@lru_cache
def _accepts_input_ids(processor_type: type) -> bool:
    """Only pass trajectory IDs to processors with an explicit keyword for them."""
    try:
        params = inspect.signature(processor_type.__call__).parameters
    except (TypeError, ValueError):
        return False
    ids = params.get("input_ids")
    text = params.get("text")
    return (
        ids is not None
        and ids.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and (text is None or text.default is not inspect.Parameter.empty)
    )


def uses_vision_token_expansion(processor) -> bool:
    """Recognize processors whose repeated image/video pads expand from one placeholder."""
    if any(cls.__name__ in _VISION_PAD_PROCESSORS for cls in type(processor).__mro__):
        return True
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and any(
        "Qwen2VLImageProcessor" in cls.__name__ for cls in type(image_processor).__mro__
    ):
        return True
    # A checkpoint may supply a custom processor for a known HF processor family.
    model_type = getattr(getattr(processor, "config", None), "model_type", None)
    if model_type is None:
        return False
    from transformers.models.auto.processing_auto import PROCESSOR_MAPPING_NAMES

    return PROCESSOR_MAPPING_NAMES.get(model_type) in _VISION_PAD_PROCESSORS


def get_processor_token_id(processor, token_name: str) -> int | None:
    """Resolve a multimodal special token id from a processor.

    Newer processors may expose ``image_token``/``video_token`` strings instead
    of ``image_token_id``/``video_token_id`` integers. Fall back to tokenizer
    conversion so rollout code can stay processor-agnostic.
    """

    if processor is None:
        return None

    token_id_attr = f"{token_name}_token_id"
    token_id = getattr(processor, token_id_attr, None)
    if token_id is not None:
        return int(token_id)

    token_attr = f"{token_name}_token"
    token = getattr(processor, token_attr, None)
    tokenizer = getattr(processor, "tokenizer", None)
    if token is not None and tokenizer is not None:
        converted = tokenizer.convert_tokens_to_ids(token)
        if converted is not None:
            return int(converted)

    return None


def collapse_vision_tokens(token_ids: list[int], processor) -> list[int]:
    """Collapse runs of the same visual placeholder, preserving media boundaries."""
    image_id = get_processor_token_id(processor, "image")
    video_id = get_processor_token_id(processor, "video")
    if image_id is None and video_id is None:
        return token_ids
    ids = np.asarray(token_ids)
    visual = (ids == image_id) | (ids == video_id)
    keep = np.ones(len(ids), dtype=bool)
    keep[1:] = ~(visual[1:] & (ids[1:] == ids[:-1]))
    return ids[keep].tolist()


def _split_videos_and_metadata(videos):
    if videos is None:
        return None, None
    videos = list(videos)
    if len(videos) > 0 and isinstance(videos[0], tuple):
        video_values, video_metadata = zip(*videos, strict=False)
        return list(video_values), list(video_metadata)
    return videos, None


def build_multimodal_processor_inputs(
    processor,
    *,
    text=None,
    input_ids=None,
    tokenizer=None,
    images=None,
    videos=None,
    audio=None,
    mm_processor_kwargs=None,
    return_tensors: str = "pt",
):
    """Process text or trajectory IDs together with the associated media.

    Preserve special tokens when decoding IDs for text-only processor interfaces.
    """
    processor_kwargs = dict(mm_processor_kwargs or {})
    if audio is not None and "sampling_rate" not in processor_kwargs:
        sampling_rate = getattr(getattr(processor, "feature_extractor", None), "sampling_rate", None)
        if sampling_rate is not None:
            processor_kwargs["sampling_rate"] = int(sampling_rate)

    videos, video_metadata = _split_videos_and_metadata(videos)
    processor_kwargs.setdefault("return_tensors", return_tensors)

    if video_metadata is not None:
        processor_kwargs.setdefault("video_metadata", video_metadata)
        processor_kwargs.setdefault("do_sample_frames", False)

    if input_ids is not None and not _accepts_input_ids(type(processor)):
        decoder = tokenizer if tokenizer is not None else processor.tokenizer
        text = [decoder.decode(input_ids, skip_special_tokens=False)]
        input_ids = None
    sequence_input = {"text": text} if input_ids is None else {"input_ids": input_ids}
    processor_inputs = {**sequence_input, "images": images, "videos": videos, **processor_kwargs}
    if audio is not None:
        processor_inputs["audio"] = audio

    return processor(**processor_inputs)


def set_pad_token_id(tokenizer):
    """Set pad_token_id to eos_token_id if it is None.

    Args:
        tokenizer (transformers.PreTrainedTokenizer): The tokenizer to be set.

    """
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        warnings.warn(f"tokenizer.pad_token_id is None. Now set to {tokenizer.eos_token_id}", stacklevel=1)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        warnings.warn(f"tokenizer.pad_token is None. Now set to {tokenizer.eos_token}", stacklevel=1)


def hf_tokenizer(name_or_path, correct_pad_token=True, correct_gemma2=True, **kwargs):
    """Create a huggingface pretrained tokenizer which correctness handles eos and pad tokens.

    Args:

        name (str): The name of the tokenizer.
        correct_pad_token (bool): Whether to correct the pad token id.
        correct_gemma2 (bool): Whether to correct the gemma2 tokenizer.

    Returns:

        transformers.PreTrainedTokenizer: The pretrained tokenizer.

    """
    from transformers import AutoTokenizer

    if correct_gemma2 and isinstance(name_or_path, str) and "gemma-2-2b-it" in name_or_path:
        # the EOS token in gemma2 is ambiguious, which may worsen RL performance.
        # https://huggingface.co/google/gemma-2-2b-it/commit/17a01657f5c87135bcdd0ec7abb4b2dece04408a
        warnings.warn(
            "Found gemma-2-2b-it tokenizer. Set eos_token and eos_token_id to <end_of_turn> and 107.", stacklevel=1
        )
        kwargs["eos_token"] = "<end_of_turn>"
        kwargs["eos_token_id"] = 107
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, **kwargs)
    if correct_pad_token:
        set_pad_token_id(tokenizer)
    return tokenizer


def _parse_method_def(fn) -> ast.FunctionDef | None:
    """Parse ``fn`` source into its top-level ``ast.FunctionDef``, or ``None`` if unavailable."""
    if fn is None:
        return None
    try:
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError):
        return None
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    return fn_nodes[0] if fn_nodes else None


def _strip_docstring_stmts(fn_def: ast.FunctionDef) -> list[ast.stmt]:
    stmts = list(fn_def.body)
    if stmts and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant):
        stmts = stmts[1:]
    return stmts


def _is_transparent_call_forwarding(fn_def: ast.FunctionDef, call_node: ast.Call, target_fn=None) -> bool:
    """Verify ``call_node`` forwards ``fn_def`` parameters unchanged (positionally or by same-name keyword)."""
    all_pos = fn_def.args.posonlyargs + fn_def.args.args
    if not all_pos:
        return False
    posonly_count = max(0, len(fn_def.args.posonlyargs) - 1)
    formal_pos = [a.arg for a in all_pos[1:]]
    vararg = fn_def.args.vararg.arg if fn_def.args.vararg is not None else None
    formal_kwonly = [a.arg for a in fn_def.args.kwonlyargs]
    kwarg = fn_def.args.kwarg.arg if fn_def.args.kwarg is not None else None

    if vararg is not None:
        if len(call_node.args) != len(formal_pos) + 1:
            return False
        pos_forwarded_count = len(formal_pos)
        tail = call_node.args[-1]
        if not (isinstance(tail, ast.Starred) and isinstance(tail.value, ast.Name) and tail.value.id == vararg):
            return False
    else:
        if not (posonly_count <= len(call_node.args) <= len(formal_pos)):
            return False
        if any(isinstance(a, ast.Starred) for a in call_node.args):
            return False
        pos_forwarded_count = len(call_node.args)

    for actual, expected_name in zip(
        call_node.args[:pos_forwarded_count], formal_pos[:pos_forwarded_count], strict=True
    ):
        if not (isinstance(actual, ast.Name) and actual.id == expected_name):
            return False

    kw_forwarded_pos = set(formal_pos[pos_forwarded_count:])
    expected_kw_names = kw_forwarded_pos | set(formal_kwonly)
    seen_kw: set[str] = set()
    saw_kwarg = False
    for kw in call_node.keywords:
        if kw.arg is None:
            if kwarg is None or saw_kwarg or not (isinstance(kw.value, ast.Name) and kw.value.id == kwarg):
                return False
            saw_kwarg = True
        else:
            if (
                kw.arg not in expected_kw_names
                or kw.arg in seen_kw
                or not (isinstance(kw.value, ast.Name) and kw.value.id == kw.arg)
            ):
                return False
            seen_kw.add(kw.arg)
    if seen_kw != expected_kw_names or (kwarg is not None and not saw_kwarg):
        return False

    target_params = None
    if target_fn is not None:
        try:
            target_params = inspect.signature(target_fn).parameters
        except (TypeError, ValueError):
            return False
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in target_params.values())
        for kw_name in expected_kw_names:
            t_param = target_params.get(kw_name)
            if t_param is None:
                if not has_var_kw:
                    return False
            elif t_param.kind == inspect.Parameter.POSITIONAL_ONLY:
                return False

    # If formal parameters declare defaults, verify they match target_fn when target_fn is known.
    if target_params is not None and (fn_def.args.defaults or any(d is not None for d in fn_def.args.kw_defaults)):
        pos_defaults = [None] * (len(formal_pos) - len(fn_def.args.defaults)) + list(fn_def.args.defaults)
        for name, d_node in zip(formal_pos, pos_defaults, strict=True):
            t_param = target_params.get(name)
            if t_param is None:
                return False
            if d_node is None:
                if t_param.default is not inspect.Parameter.empty:
                    return False
            else:
                try:
                    d_val = ast.literal_eval(d_node)
                except (ValueError, SyntaxError):
                    return False
                if t_param.default != d_val:
                    return False
        for name, d_node in zip(formal_kwonly, fn_def.args.kw_defaults, strict=True):
            t_param = target_params.get(name)
            if t_param is None:
                return False
            if d_node is None:
                if t_param.default is not inspect.Parameter.empty:
                    return False
            else:
                try:
                    d_val = ast.literal_eval(d_node)
                except (ValueError, SyntaxError):
                    return False
                if t_param.default != d_val:
                    return False
    return True


def _rope_delegation_info(cls) -> tuple[str, str | None, ast.FunctionDef | None, ast.Call | None]:
    """Classify ``cls.get_rope_index`` delegation to ``self.<attr>.get_rope_index(...)``."""
    rope_fn = getattr(cls, "get_rope_index", None)
    fn_def = _parse_method_def(rope_fn)
    if fn_def is None or not (fn_def.args.posonlyargs + fn_def.args.args):
        return "self", None, None, None
    self_name = (fn_def.args.posonlyargs + fn_def.args.args)[0].arg

    delegated_calls = [
        node
        for node in ast.walk(fn_def)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get_rope_index"
            and isinstance(node.func.value, ast.Attribute)
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id == self_name
        )
    ]
    if not delegated_calls:
        return "self", None, fn_def, None

    stmts = _strip_docstring_stmts(fn_def)
    if (
        len(delegated_calls) == 1
        and len(stmts) == 1
        and isinstance(stmts[0], ast.Return)
        and stmts[0].value is delegated_calls[0]
        and _is_transparent_call_forwarding(fn_def, delegated_calls[0])
    ):
        assert isinstance(delegated_calls[0].func, ast.Attribute)
        assert isinstance(delegated_calls[0].func.value, ast.Attribute)
        return "delegate", delegated_calls[0].func.value.attr, fn_def, delegated_calls[0]
    return "incompatible", None, fn_def, None


def _lookup_class_expr_in_module(expr: ast.AST, mod_ns: dict) -> type | None:
    """Resolve ``ClassName`` or ``pkg.ClassName`` / ``ClassName.from_config`` against ``mod_ns``."""
    if isinstance(expr, ast.Name):
        cand = mod_ns.get(expr.id)
        return cand if isinstance(cand, type) else None
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        root = mod_ns.get(expr.value.id)
        if isinstance(root, type):
            return root
        if isinstance(root, types.ModuleType) or hasattr(root, expr.attr):
            cand = getattr(root, expr.attr, None)
            return cand if isinstance(cand, type) else None
    return None


def _rope_super_status(cls, next_cls=None) -> str:
    """Inspect ``cls.get_rope_index`` for ``super()`` calls: ``'none'``, ``'passthrough'``, or ``'incompatible'``."""
    fn_def = _parse_method_def(getattr(cls, "get_rope_index", None))
    if fn_def is None:
        return "none"
    has_super = any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "super"
        for node in ast.walk(fn_def)
    )
    if not has_super:
        return "none"

    stmts = _strip_docstring_stmts(fn_def)
    next_fn = getattr(next_cls, "get_rope_index", None) if next_cls is not None else None
    if (
        len(stmts) == 1
        and isinstance(stmts[0], ast.Return)
        and isinstance(stmts[0].value, ast.Call)
        and isinstance(stmts[0].value.func, ast.Attribute)
        and stmts[0].value.func.attr == "get_rope_index"
        and isinstance(stmts[0].value.func.value, ast.Call)
        and isinstance(stmts[0].value.func.value.func, ast.Name)
        and stmts[0].value.func.value.func.id == "super"
        and not stmts[0].value.func.value.args
        and not stmts[0].value.func.value.keywords
        and _is_transparent_call_forwarding(fn_def, stmts[0].value, target_fn=next_fn)
    ):
        return "passthrough"
    return "incompatible"


def _is_processor_compatible_rope_owner(owner, processor) -> bool:
    """Verify ``owner.get_rope_index`` can execute with ``processor`` bound as ``self``."""
    allowed_attrs = {"config", "get_rope_index", "get_vision_position_ids"}
    for method_name in ("get_rope_index", "get_vision_position_ids"):
        fn = getattr(owner, method_name, None)
        if fn is None:
            continue
        fn_def = _parse_method_def(fn)
        if fn_def is None:
            continue
        all_pos = fn_def.args.posonlyargs + fn_def.args.args
        if not all_pos:
            return False
        self_name = all_pos[0].arg
        for node in ast.walk(fn_def):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "super":
                return False
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == self_name:
                if node.attr not in allowed_attrs and (processor is not None and not hasattr(processor, node.attr)):
                    return False
    return True


def _config_uses_mrope(config) -> bool:
    """Return ``True`` if ``config`` (or ``config.text_config``) declares M-RoPE scaling parameters."""
    for cfg in (config, getattr(config, "text_config", None)):
        if cfg is None:
            continue
        for attr in ("rope_scaling", "rope_parameters"):
            rope_cfg = getattr(cfg, attr, None)
            if isinstance(rope_cfg, dict) and (
                "mrope_section" in rope_cfg
                or "mrope_interleaved" in rope_cfg
                or rope_cfg.get("rope_type") == "mrope"
                or rope_cfg.get("type") == "mrope"
            ):
                return True
    return False


def _inspect_init_attr_writes(cls, attr_name: str) -> tuple[type | None, bool, type | None]:
    """Scan ``cls.__mro__`` ``__init__`` methods for ``self.<attr_name>`` writes; stop on unresolved child writes."""
    from transformers import PreTrainedModel

    for base in cls.__mro__:
        if base in (PreTrainedModel, object):
            break
        base_mod = sys.modules.get(base.__module__)
        mod_ns = vars(base_mod) if base_mod is not None else {}
        fn_def = _parse_method_def(base.__dict__.get("__init__"))
        if fn_def is None or not (fn_def.args.posonlyargs + fn_def.args.args):
            continue
        self_name = (fn_def.args.posonlyargs + fn_def.args.args)[0].arg
        assigned: list[type] = []
        saw_unresolved_write = False
        for stmt in ast.walk(fn_def):
            targets: list[ast.AST] = []
            val_node: ast.AST | None = None
            if isinstance(stmt, ast.Assign):
                targets = stmt.targets
                val_node = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                targets = [stmt.target]
                val_node = stmt.value
            if val_node is None:
                continue
            for tgt in targets:
                if (
                    isinstance(tgt, ast.Attribute)
                    and tgt.attr == attr_name
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == self_name
                ):
                    cand = (
                        _lookup_class_expr_in_module(val_node.func, mod_ns) if isinstance(val_node, ast.Call) else None
                    )
                    if cand is not None and issubclass(cand, PreTrainedModel) and cand not in (PreTrainedModel, cls):
                        if cand not in assigned:
                            assigned.append(cand)
                    elif not (isinstance(val_node, ast.Constant) and val_node.value is None):
                        saw_unresolved_write = True
        if saw_unresolved_write:
            return None, True, base
        if len(assigned) == 1:
            return assigned[0], False, None
        if len(assigned) > 1:
            return None, True, base
    return None, False, None


def _resolve_delegated_backbone_class(cls, attr_name: str):
    """Resolve the concrete backbone class assigned to ``self.<attr_name>`` on ``cls``."""
    from transformers import PreTrainedModel

    mro_bases = [b for b in cls.__mro__ if b not in (PreTrainedModel, object)]

    # 1. Pass 1 across full MRO: exact assignment ``self.<attr_name> = BackboneCls(...)`` inside ``__init__``
    init_cand, has_unresolved_write, unresolved_owner = _inspect_init_attr_writes(cls, attr_name)
    if init_cand is not None:
        return init_cand

    # 2. Pass 2: explicit class annotation fallback (bounded to <= unresolved_owner when __init__ has an opaque write)
    ann_bases = mro_bases
    if has_unresolved_write and unresolved_owner in mro_bases:
        ann_bases = mro_bases[: mro_bases.index(unresolved_owner) + 1]
    for base in ann_bases:
        base_mod = sys.modules.get(base.__module__)
        mod_ns = vars(base_mod) if base_mod is not None else {}
        ann = getattr(base, "__annotations__", {}).get(attr_name)
        if isinstance(ann, type) and issubclass(ann, PreTrainedModel) and ann not in (PreTrainedModel, cls):
            return ann
        if isinstance(ann, str):
            cand = mod_ns.get(ann)
            if isinstance(cand, type) and issubclass(cand, PreTrainedModel) and cand not in (PreTrainedModel, cls):
                return cand

    if has_unresolved_write:
        return None

    # 3. Strict same-module unique match (excludes imported external classes) when __init__ is inherited/synthetic
    mod = sys.modules.get(cls.__module__)
    if mod is None:
        return None
    cls_cfg = getattr(cls, "config_class", None)
    same_mod_candidates = []
    for cand in vars(mod).values():
        if (
            isinstance(cand, type)
            and cand is not cls
            and cand.__module__ == cls.__module__
            and issubclass(cand, PreTrainedModel)
            and "get_rope_index" in cand.__dict__
            and _rope_delegation_info(cand)[0] == "self"
            and _rope_super_status(cand) == "none"
            and (cls_cfg is None or getattr(cand, "config_class", None) in (None, cls_cfg))
        ):
            same_mod_candidates.append(cand)
    if len(same_mod_candidates) == 1:
        return same_mod_candidates[0]
    return None


def _next_mro_rope_class(root_cls, curr_cls):
    """Find the next class defining ``get_rope_index`` after ``curr_cls``'s defining class in ``root_cls.__mro__``."""
    curr_fn = getattr(curr_cls, "get_rope_index", None)
    if curr_fn is None:
        return None
    defining_cls = next((b for b in curr_cls.__mro__ if b.__dict__.get("get_rope_index") is curr_fn), curr_cls)
    try:
        start_idx = root_cls.__mro__.index(defining_cls) + 1
    except ValueError:
        return None
    for base in root_cls.__mro__[start_idx:]:
        if "get_rope_index" in base.__dict__:
            return base
    return None


def _classify_dynamic_model_rope(cls, config, processor=None):
    """Classify a dynamic ``auto_map`` class as ``('owner', cls)``, ``('verified_1d', None)``, or ``('error', exc)``."""
    model_type = getattr(config, "model_type", None)
    root_cls = cls
    curr = cls
    visited: set[tuple[type, type]] = set()
    for _ in range(6):
        if curr is None or (root_cls, curr) in visited:
            return "error", ValueError(
                f"Unable to unwrap delegating get_rope_index owner from auto_map for model_type={model_type!r}"
            )
        visited.add((root_cls, curr))
        rope_fn = getattr(curr, "get_rope_index", None)
        if rope_fn is None:
            prefix_attr = getattr(curr, "base_model_prefix", None) or ""
            target_attr = prefix_attr or "model"
            _, has_unresolved_backbone_write, _ = _inspect_init_attr_writes(curr, target_attr)
            is_task_wrapper = bool(prefix_attr) or "For" in curr.__name__ or has_unresolved_backbone_write
            backbone = _resolve_delegated_backbone_class(curr, target_attr)
            if backbone is not None:
                root_cls = backbone
                curr = backbone
                continue
            if is_task_wrapper or _config_uses_mrope(config) or getattr(config, "vision_config", None) is not None:
                return "error", ValueError(
                    f"Unable to verify RoPE positioning backbone from auto_map for model_type={model_type!r}"
                )
            return "verified_1d", None

        deleg_kind, delegated_attr, deleg_fn_def, deleg_call = _rope_delegation_info(curr)
        if deleg_kind == "incompatible":
            return "error", ValueError(
                f"Non-transparent get_rope_index delegation on {curr.__name__} cannot bind to processor"
            )
        if deleg_kind == "delegate" and delegated_attr is not None:
            backbone = _resolve_delegated_backbone_class(curr, delegated_attr)
            if backbone is None:
                return "error", ValueError(
                    f"Unable to unwrap delegating get_rope_index owner from auto_map for model_type={model_type!r}"
                )
            target_rope = getattr(backbone, "get_rope_index", None)
            if (
                deleg_fn_def is not None
                and deleg_call is not None
                and target_rope is not None
                and not _is_transparent_call_forwarding(deleg_fn_def, deleg_call, target_fn=target_rope)
            ):
                return "error", ValueError(
                    f"Default-changing get_rope_index delegation on {curr.__name__} cannot bind to processor"
                )
            root_cls = backbone
            curr = backbone
            continue

        next_base = _next_mro_rope_class(root_cls, curr)
        super_status = _rope_super_status(curr, next_cls=next_base)
        if super_status == "passthrough":
            if next_base is None:
                return "error", ValueError(
                    f"Unable to resolve super().get_rope_index target on {curr.__name__} in {root_cls.__name__} MRO"
                )
            curr = next_base
            continue
        if super_status == "incompatible":
            return "error", ValueError(
                f"super()-based get_rope_index override on {curr.__name__} cannot execute on a processor receiver"
            )
        if not _is_processor_compatible_rope_owner(curr, processor):
            return "error", ValueError(
                f"Model get_rope_index on {curr.__name__} accesses model-only attributes absent on processor"
            )
        return "owner", curr

    return "error", ValueError(f"Exceeded get_rope_index delegation depth for model_type={model_type!r}")


def _unwrap_rope_owner_model_class(cls, config=None, processor=None):
    """Return a processor-bindable ``*Model`` class owning ``get_rope_index``, or ``None``."""
    kind, payload = _classify_dynamic_model_rope(cls, config, processor=processor)
    return payload if kind == "owner" else None


def _select_auto_map_refs(auto_map: dict, config) -> list[str]:
    """Select ``auto_map`` model references scoped to ``config.architectures`` when present."""
    configured_archs = {a for a in (getattr(config, "architectures", None) or ()) if isinstance(a, str) and a}
    if configured_archs:
        arch_refs = [
            v
            for k, v in auto_map.items()
            if k.startswith("AutoModel") and isinstance(v, str) and v.rsplit(".", 1)[-1] in configured_archs
        ]
        if arch_refs:
            return arch_refs

    preferred_keys = (
        "AutoModel",
        "AutoModelForImageTextToText",
        "AutoModelForVision2Seq",
        "AutoModelForMultimodalLM",
        "AutoModelForCausalLM",
    )
    refs = [auto_map[k] for k in preferred_keys if isinstance(auto_map.get(k), str)]
    refs.extend(
        v for k, v in auto_map.items() if k not in preferred_keys and k.startswith("AutoModel") and isinstance(v, str)
    )
    return refs


def _probe_dynamic_auto_map_rope(name_or_path, config, processor=None, **kwargs):
    """Probe ``config.auto_map`` for a processor-compatible RoPE owner or verified 1D-RoPE model."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    model_type = getattr(config, "model_type", None)
    auto_map = getattr(config, "auto_map", None) or {}
    if model_type in CONFIG_MAPPING or not auto_map or not kwargs.get("trust_remote_code", False):
        return None, False, None

    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    candidate_refs = _select_auto_map_refs(auto_map, config)
    seen_refs: set[str] = set()
    saw_verified_1d = False
    first_classification_error: Exception | None = None
    last_import_error: Exception | None = None
    for class_ref in candidate_refs:
        if class_ref in seen_refs:
            continue
        seen_refs.add(class_ref)
        try:
            cls = get_class_from_dynamic_module(class_ref, name_or_path, **kwargs)
        except Exception as exc:
            last_import_error = exc
            continue
        kind, payload = _classify_dynamic_model_rope(cls, config, processor=processor)
        if kind == "owner":
            return payload, False, None
        if kind == "verified_1d":
            saw_verified_1d = True
        elif first_classification_error is None and isinstance(payload, Exception):
            first_classification_error = payload

    if first_classification_error is not None:
        return None, False, first_classification_error
    if saw_verified_1d and last_import_error is None:
        return None, True, None
    return None, False, last_import_error


def _resolve_builtin_rope_model_class(config):
    """Resolve built-in ``MODEL_MAPPING[CONFIG_MAPPING[config.model_type]]``."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from transformers.models.auto.modeling_auto import MODEL_MAPPING

    return MODEL_MAPPING[CONFIG_MAPPING[config.model_type]]


def hf_processor(name_or_path, **kwargs):
    """Create a huggingface processor to process multimodal data.

    Args:
        name_or_path (str): The name of the processor.

    Returns:
        Optional[transformers.ProcessorMixin]: The pretrained multimodal processor.
        Returns ``None`` for text-only models (including AutoProcessor fallbacks to
        tokenizer backends such as ``TokenizersBackend``).
    """
    from transformers import AutoConfig, AutoProcessor, PreTrainedTokenizerBase

    # Check for models whose multimodal processor is implemented natively in verl
    # (e.g. deepseek_v41, whose model_type is not yet in upstream transformers).
    try:
        import json
        import os

        cfg_file = os.path.join(os.fspath(name_or_path), "config.json")
        if os.path.isfile(cfg_file):
            with open(cfg_file, encoding="utf-8") as f:
                raw_cfg = json.load(f)
            if raw_cfg.get("model_type") == "deepseek_v41":
                from .deepseek_v41 import DeepseekV41Processor

                return DeepseekV41Processor.from_pretrained(name_or_path, **kwargs)
    except Exception as e:
        warnings.warn(f"Failed to create verl native processor: {e}", stacklevel=1)

    try:
        processor = AutoProcessor.from_pretrained(name_or_path, **kwargs)
        # In newer transformers, AutoProcessor may legitimately fall back to a
        # tokenizer backend (e.g. TokenizersBackend) for text-only models.
        # Treat it as "no multimodal processor" and let callers use hf_tokenizer.
        if isinstance(processor, PreTrainedTokenizerBase):
            return None

        config = AutoConfig.from_pretrained(name_or_path, **kwargs)

        # Bind vlm model's get_rope_index method to processor.
        processor.config = config
        model_class = None
        match processor.__class__.__name__:
            case "Qwen2VLProcessor":
                from transformers.models.qwen2_vl import Qwen2VLModel

                model_class = Qwen2VLModel
            case "Qwen2_5_VLProcessor":
                from transformers.models.qwen2_5_vl import Qwen2_5_VLModel

                model_class = Qwen2_5_VLModel
            case "Qwen3VLProcessor":
                from transformers.models.qwen3_vl import Qwen3VLModel

                model_class = Qwen3VLModel
            case "Glm4vProcessor":
                from transformers.models.glm4v import Glm4vModel

                model_class = Glm4vModel
            case "Glm46VProcessor":
                from transformers.models.glm46v import Glm46VModel

                model_class = Glm46VModel
            case "MllamaProcessor":
                pass  # MllamaProcessor and MllamaModel doesn't have get_rope_index property
            case "MiniMaxVLProcessor" | "MiniMaxM3VLProcessor" if config.model_type == "minimax_m3_vl":
                pass  # Text positions are 1D; vision RoPE is applied inside the vision tower.
            case "Gemma4Processor":
                # Gemma4 uses standard 1D RoPE -> no get_rope_index to bind. Disable its strict
                # per-image-token check (which Qwen's processor lacks).
                processor.validate_inputs = lambda *args, **kwargs: None
            case _:
                dynamic_owner, is_dynamic_1d_rope, dynamic_err = _probe_dynamic_auto_map_rope(
                    name_or_path, config, processor=processor, **kwargs
                )
                if dynamic_owner is not None:
                    model_class = dynamic_owner
                elif is_dynamic_1d_rope:
                    pass
                elif uses_vision_token_expansion(processor):
                    if dynamic_err is not None:
                        raise dynamic_err
                    model_class = _resolve_builtin_rope_model_class(config)
                else:
                    if dynamic_err is not None:
                        raise dynamic_err
                    raise ValueError(f"Unsupported processor type: {processor.__class__.__name__}")

        if model_class is not None:
            processor.get_rope_index = types.MethodType(model_class.get_rope_index, processor)
            if hasattr(model_class, "get_vision_position_ids"):
                processor.get_vision_position_ids = types.MethodType(model_class.get_vision_position_ids, processor)
    except Exception as e:
        processor = None
        # TODO(haibin.lin): try-catch should be removed after adding transformer version req to setup.py to avoid
        # silent failure
        warnings.warn(f"Failed to create processor: {e}. This may affect multimodal processing", stacklevel=1)
    return processor
