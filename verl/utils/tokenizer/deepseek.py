# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Prompt encoding and Continuous Token support for the DeepSeek-V4 series.

DeepSeek-V4 does not use a role/content markup like ChatML. Turns are delimited by dedicated
special tokens, a run of consecutive tool/user messages folds into a single user turn, and tool
calls are written in DSML markup. :func:`encode_messages` is a port of the encoder shipped with the
model, which vLLM reimplements in ``vllm/tokenizers/deepseek_v4_encoding.py``. The matching decoder
lives in :class:`verl.experimental.agent_loop.tool_parser.DeepSeekV4ToolParser`.

The checkpoint ships no usable jinja template, so :class:`DeepSeekV4ContinuousTokenBuilder` renders
through :func:`encode_messages` rather than ``apply_chat_template``. Its root ``model_type`` selects
this builder automatically, removing the need to configure a chat template for rollout and keeping
the prompt byte-exact with the reference encoder -- ``tests/utils/test_deepseek_on_cpu.py`` replays
its golden fixtures.

Length filtering (``data.filter_overlong_prompts=True``) is the one rollout-side path that still
calls ``tokenizer.apply_chat_template`` directly, so leave it off for DeepSeek-V4.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from .continuous_token import ContinuousTokenBuilder, MergeResult, require_token_id
from .tokenizer import normalize_token_ids

BOS_TOKEN = "<｜begin▁of▁sentence｜>"
EOS_TOKEN = "<｜end▁of▁sentence｜>"
SYSTEM_TOKEN = "<｜System｜>"
USER_TOKEN = "<｜User｜>"
ASSISTANT_TOKEN = "<｜Assistant｜>"
LATEST_REMINDER_TOKEN = "<｜latest_reminder｜>"
THINK_START_TOKEN = "<think>"
THINK_END_TOKEN = "</think>"
DSML_TOKEN = "｜DSML｜"

TOOL_CALLS_START_TOKEN = f"<{DSML_TOKEN}tool_calls>"
TOOL_CALLS_END_TOKEN = f"</{DSML_TOKEN}tool_calls>"

V41_TOOL_CALLS_START_TOKEN = f"<{DSML_TOKEN} calls>"
V41_TOOL_CALLS_END_TOKEN = f"</{DSML_TOKEN} calls>"
V41_TOOL_CALL_TAG = f"{DSML_TOKEN} invoke"
V41_TOOL_PARAM_TAG = f"{DSML_TOKEN} parameter"

# Quick instruction tokens, selected per message through the optional ``task`` field.
TASK_TOKENS = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}

# Roles that collapse into a single user turn when they appear back to back.
_USER_RUN_ROLES = ("user", "tool")

REASONING_EFFORT_PROMPTS: dict[str, str] = {
    "low": "",
    "high": (
        "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
        "You MUST be very thorough in your thinking and comprehensively decompose the problem to "
        "resolve the root cause, rigorously stress-testing your logic against all potential paths, "
        "edge cases, and adversarial scenarios.\n"
        "Explicitly write out your entire deliberation process, documenting every intermediate step, "
        "considered alternative, and rejected hypothesis to ensure absolutely no assumption is left "
        "unchecked.\n\n"
    ),
    "max": (
        "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n"
        "You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: "
        "exhaustively decompose the problem into its most fundamental components, trace every causal "
        "chain to its root, and resolve the underlying cause rather than any surface symptom.\n"
        "Do not stop reasoning until you have independently verified the solution from multiple angles "
        "and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n"
    ),
}
DEFAULT_REASONING_EFFORT = "low"

# Compatibility aliases preserve the effective prompt used by older DeepSeek-V4
# serving contracts while canonicalizing onto the current low/high/max levels.
_REASONING_EFFORT_ALIASES = {
    "minimal": "low",
    "medium": "low",
    "xhigh": "high",
    "ultra": "max",
}

TOOLS_TEMPLATE = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by \
writing a "<{dsml}tool_calls>" block like the following:

<{dsml}tool_calls>
<{dsml}invoke name="$TOOL_NAME">
<{dsml}parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml}parameter>
...
</{dsml}invoke>
<{dsml}invoke name="$TOOL_NAME2">
...
</{dsml}invoke>
</{dsml}tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, \
booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {think_start}), you MUST output your complete reasoning \
inside {think_start}...{think_end} BEFORE any tool calls or final response.

Otherwise, output directly after {think_end} with tool calls or final response.

### Available Tool Schemas

{schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""

RESPONSE_FORMAT_TEMPLATE = "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}"


def _to_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return json.dumps(value, ensure_ascii=True)


def _text_of(content: Any) -> str:
    """Flatten a message content into text, accepting both plain strings and typed part lists."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if part.get("type") == "text")
    return str(content)


def _resolve_reasoning_effort(reasoning_effort: Optional[str]) -> Optional[str]:
    """Resolve canonical and compatibility effort names.

    ``None`` keeps checkpoint-level behavior (low). ``none`` is the serving
    compatibility spelling for disabling thinking.
    """
    if reasoning_effort is None:
        return DEFAULT_REASONING_EFFORT
    if reasoning_effort == "none":
        return None
    resolved = _REASONING_EFFORT_ALIASES.get(reasoning_effort, reasoning_effort)
    if resolved not in REASONING_EFFORT_PROMPTS:
        raise ValueError(
            f"Invalid reasoning effort: {reasoning_effort!r}; expected one of "
            f"{[*REASONING_EFFORT_PROMPTS, 'none', *_REASONING_EFFORT_ALIASES]}"
        )
    return resolved


def render_tools(tools: list[dict[str, Any]]) -> str:
    """Render OpenAI-format tool schemas into the DSML tool prompt."""
    schemas = [_to_json(tool.get("function", tool)) for tool in tools]
    return TOOLS_TEMPLATE.format(
        dsml=DSML_TOKEN,
        think_start=THINK_START_TOKEN,
        think_end=THINK_END_TOKEN,
        schemas="\n".join(schemas),
    )


def _render_tool_call(tool_call: dict[str, Any]) -> str:
    function = tool_call.get("function", tool_call)
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except Exception:
            # Mirrors the reference encoder: unparseable arguments are passed through verbatim.
            arguments = {"arguments": arguments}
    if not isinstance(arguments, dict):
        arguments = {"arguments": arguments}

    params = [
        f'<{DSML_TOKEN}parameter name="{name}" string="{"true" if isinstance(value, str) else "false"}">'
        f"{value if isinstance(value, str) else _to_json(value)}</{DSML_TOKEN}parameter>"
        for name, value in arguments.items()
    ]
    return f'<{DSML_TOKEN}invoke name="{function.get("name")}">\n' + "\n".join(params) + f"\n</{DSML_TOKEN}invoke>"


def encode_messages(
    messages: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]] = None,
    *,
    add_generation_prompt: bool = True,
    add_bos_token: bool = True,
    enable_thinking: bool = False,
    drop_thinking: bool = True,
    reasoning_effort: Optional[str] = None,
    previous_role: Optional[str] = None,
) -> str:
    """Encode a conversation into a DeepSeek-V4 prompt.

    Args:
        messages: Conversation in OpenAI format. Supported roles are ``system``, ``developer``,
            ``user``, ``tool``, ``assistant`` and ``latest_reminder``.
        tools: OpenAI-format tool schemas, rendered as a leading system message.
        add_generation_prompt: Whether to open an assistant turn at the end.
        add_bos_token: Whether to emit the BOS token. Set to False when rendering a turn that is
            appended to an ongoing sequence.
        enable_thinking: False (chat mode) closes the thinking block right after the assistant
            token so the model answers directly.
        drop_thinking: Drop reasoning from assistant turns before the last user turn. Automatically
            disabled when tools are present, because tool calling needs the full reasoning trace.
        reasoning_effort: Canonical ``"low"``/``"high"``/``"max"`` effort.
            Compatibility aliases are normalized, and ``"none"`` disables thinking.
        previous_role: Role immediately preceding ``messages`` when rendering
            an incremental continuation. Consecutive user/tool messages share
            one DeepSeek-V4 user turn across request boundaries.

    Returns:
        The encoded prompt.
    """
    resolved_reasoning_effort = _resolve_reasoning_effort(reasoning_effort)
    think = enable_thinking and resolved_reasoning_effort is not None
    has_tools = bool(tools) or any(message.get("tools") for message in messages)
    drop = drop_thinking and not has_tools
    last_user = max(
        (i for i, m in enumerate(messages) if m["role"] in (*_USER_RUN_ROLES, "developer")),
        default=-1,
    )

    out: list[str] = []
    if add_bos_token:
        out.append(BOS_TOKEN)
    # Reasoning effort is a conversation-level prefix. Incremental Continuous
    # Token appends set ``add_bos_token=False`` and must not inject it between
    # assistant and tool turns.
    if add_bos_token and think and resolved_reasoning_effort is not None:
        out.append(REASONING_EFFORT_PROMPTS[resolved_reasoning_effort])

    # The reference DeepSeek-V4 encoder appends tool schemas to the leading
    # system/developer message. If there is no such message, keep the schemas
    # before the first user turn.
    top_level_tools_target = next(
        (index for index, message in enumerate(messages) if message["role"] in ("system", "developer")),
        None,
    )
    if tools and top_level_tools_target is None:
        out.append("\n\n" + render_tools(tools))

    for index, message in enumerate(messages):
        role = message["role"]

        if role in ("system", "developer"):
            # A developer message is a system prompt carried inside a user turn.
            if role == "developer":
                out.append(USER_TOKEN)
            out.append(_text_of(message.get("content")))
            if tools and index == top_level_tools_target:
                out.append("\n\n" + render_tools(tools))
            if message.get("tools"):
                out.append("\n\n" + render_tools(message["tools"]))
            if message.get("response_format"):
                out.append("\n\n" + RESPONSE_FORMAT_TEMPLATE.format(schema=_to_json(message["response_format"])))

        elif role == "latest_reminder":
            out.append(LATEST_REMINDER_TOKEN + _text_of(message.get("content")))

        elif role in _USER_RUN_ROLES:
            # A run of consecutive user/tool messages is encoded as one user turn.
            preceding_role = messages[index - 1]["role"] if index else previous_role
            if preceding_role not in _USER_RUN_ROLES:
                out.append(USER_TOKEN)
            else:
                out.append("\n\n")
            if role == "tool":
                out.append(f"<tool_result>{_text_of(message.get('content'))}</tool_result>")
            else:
                out.append(_text_of(message.get("content")))

        elif role == "assistant":
            # A quick instruction task already opened the assistant turn and forbids reasoning.
            if index == 0 or not messages[index - 1].get("task"):
                out.append(ASSISTANT_TOKEN)
                if think and (not drop or index > last_user):
                    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
                    out.append(THINK_START_TOKEN + reasoning)
                out.append(THINK_END_TOKEN)
            out.append(_text_of(message.get("content")))
            if message.get("tool_calls"):
                calls = "\n".join(_render_tool_call(tool_call) for tool_call in message["tool_calls"])
                out.append(f"\n\n{TOOL_CALLS_START_TOKEN}\n{calls}\n{TOOL_CALLS_END_TOKEN}")
            out.append(EOS_TOKEN)

        else:
            raise ValueError(f"DeepSeek-V4 encoding got an unsupported role: {role}")

        task = message.get("task")
        if task and (index + 1 == len(messages) or messages[index + 1]["role"] in ("assistant", "latest_reminder")):
            if task not in TASK_TOKENS:
                raise ValueError(f"DeepSeek-V4 encoding got an unsupported task: {task}")
            if task == "action":
                out.append(ASSISTANT_TOKEN + (THINK_START_TOKEN if think else THINK_END_TOKEN))
            out.append(TASK_TOKENS[task])

    if add_generation_prompt and not (messages and messages[-1].get("task")):
        out.append(ASSISTANT_TOKEN + (THINK_START_TOKEN if think else THINK_END_TOKEN))

    return "".join(out)


class DeepSeekV4ContinuousTokenBuilder(ContinuousTokenBuilder):
    """DeepSeek-V4 turn boundary handling, rendered by :func:`encode_messages`.

    Unlike the other builders this one does not diff two ``apply_chat_template`` renders. The turn
    markup is emitted directly, so an appended run of tool/user messages is encoded exactly as the
    reference encoder would encode it, and no chat template needs to be configured.

    Assistant turns end with ``<｜end▁of▁sentence｜>``, so that token is inserted when generation
    stopped before emitting it.
    """

    def __init__(self, tokenizer: Any, **kwargs: Any):
        super().__init__(tokenizer, **kwargs)
        self._eos_id = require_token_id(tokenizer, EOS_TOKEN)
        template_kwargs = self.chat_template_kwargs
        self._enable_thinking = bool(template_kwargs.get("enable_thinking") or template_kwargs.get("thinking"))
        self._drop_thinking = bool(template_kwargs.get("drop_thinking", True))
        self._reasoning_effort = template_kwargs.get("reasoning_effort")

    def build_initial_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        audios: list[Any] | None = None,
        mm_inputs_out: dict[str, Any] | None = None,
    ) -> list[int]:
        del images, videos, audios, mm_inputs_out
        return self._encode(messages, tools=tools, add_bos_token=True)

    def tokenize_context_incremental_messages(
        self,
        previous_messages: list[dict[str, Any]],
        updated_messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        self._assert_append_only(previous_messages, updated_messages)
        appended_messages = updated_messages[len(previous_messages) :]
        if not appended_messages:
            return []
        if appended_messages[-1].get("role") == "assistant":
            raise ValueError("Continuous Token context incremental messages cannot end with assistant")
        self._assert_prefix_is_stable(previous_messages, tools=tools)
        # ``tools`` is omitted: the tool preamble already sits in the prompt prefix.
        return self._encode(
            appended_messages,
            tools=None,
            add_bos_token=False,
            drop_thinking=False,
            previous_role=previous_messages[-1].get("role") if previous_messages else None,
        )

    def _encode(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        add_bos_token: bool,
        drop_thinking: bool | None = None,
        previous_role: str | None = None,
    ) -> list[int]:
        text = encode_messages(
            messages,
            tools=tools,
            add_generation_prompt=True,
            add_bos_token=add_bos_token,
            enable_thinking=self._enable_thinking,
            drop_thinking=self._drop_thinking if drop_thinking is None else drop_thinking,
            reasoning_effort=self._reasoning_effort,
            previous_role=previous_role,
        )
        return normalize_token_ids(self.tokenizer.encode(text, add_special_tokens=False))

    def _assert_prefix_is_stable(
        self,
        previous_messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
    ) -> None:
        """Reject appends whose prefix a full re-render would not reproduce.

        ``drop_thinking`` keeps reasoning only for assistant turns after the last user turn, so
        appending a user turn retroactively strips reasoning from turns already committed to the
        runtime sequence. The encoder disables dropping whenever tools are present, which is the
        case for tool-calling rollouts; thinking mode otherwise requires ``drop_thinking=False``.
        """
        if not (self._enable_thinking and self._drop_thinking):
            return
        if tools or any(message.get("tools") for message in previous_messages):
            return
        if any(message.get("role") == "assistant" for message in previous_messages):
            raise ValueError(
                "DeepSeek-V4 Continuous Token cannot append after an assistant turn when thinking is "
                "enabled and drop_thinking is on, because dropping reasoning would rewrite the "
                "committed prefix. Pass tools, or set drop_thinking=False in chat_template_kwargs."
            )

    def _merge_context_token_ids(
        self,
        runtime_token_ids: list[int],
        appended_token_ids: list[int],
        *,
        previous_messages: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> MergeResult:
        prefix = list(runtime_token_ids)
        inserted_token_ids: list[int] = []
        previous_role = previous_messages[-1].get("role") if previous_messages else None
        # EOS closes an assistant turn; user/tool runs flow directly into the next assistant turn.
        if appended_token_ids and previous_role == "assistant" and prefix[-1:] != [self._eos_id]:
            prefix.append(self._eos_id)
            inserted_token_ids.append(self._eos_id)
        return MergeResult(
            token_ids=prefix + list(appended_token_ids),
            appended_token_count=len(appended_token_ids),
            kind="context",
            inserted_token_ids=inserted_token_ids,
        )


V41_REASONING_EFFORT_TEMPLATE = (
    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)

V41_REASONING_EFFORT_MAPPINGS: dict[str, int] = {
    "low": 50,
    "high": 75,
    "max": 100,
}
V41_DEFAULT_REASONING_EFFORT = "high"

_V41_REASONING_EFFORT_ALIASES: dict[str, int] = {
    "minimal": 50,
    "medium": 75,
    "xhigh": 75,
    "ultra": 100,
}

V41_TOOLS_TEMPLATE = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by \
writing a "<{dsml} calls>" block like the following:

<{dsml} calls>
<{dsml} invoke name="$TOOL_NAME">
<{dsml} parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml} parameter>
...
</{dsml} invoke>
<{dsml} invoke name="$TOOL_NAME2">
...
</{dsml} invoke>
</{dsml} calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, \
booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {think_start}), you MUST output your complete reasoning \
inside {think_start}...{think_end} BEFORE any tool calls or final response.

Otherwise, output directly after {think_end} with tool calls or final response.

### Available Tool Schemas

{schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""


def _resolve_v41_reasoning_effort(reasoning_effort: int | str | None) -> int | None:
    """Resolve DeepSeek-V4.1 numeric reasoning effort (1-100) or named level.

    ``None`` defaults to ``"high"`` (75), matching the checkpoint reference encoder.
    ``"none"`` disables thinking.
    """
    if reasoning_effort is None:
        return V41_REASONING_EFFORT_MAPPINGS[V41_DEFAULT_REASONING_EFFORT]
    if reasoning_effort == "none":
        return None
    if type(reasoning_effort) is int:
        if 1 <= reasoning_effort <= 100:
            return reasoning_effort
        raise ValueError(f"Invalid reasoning effort for deepseek_v41: {reasoning_effort!r}; expected int in [1, 100]")
    if isinstance(reasoning_effort, str):
        if reasoning_effort in V41_REASONING_EFFORT_MAPPINGS:
            return V41_REASONING_EFFORT_MAPPINGS[reasoning_effort]
        if reasoning_effort in _V41_REASONING_EFFORT_ALIASES:
            return _V41_REASONING_EFFORT_ALIASES[reasoning_effort]
    raise ValueError(
        f"Invalid reasoning effort for deepseek_v41: {reasoning_effort!r}; expected int in [1, 100] or one of "
        f"{[*V41_REASONING_EFFORT_MAPPINGS, 'none', *_V41_REASONING_EFFORT_ALIASES]}"
    )


def _v41_qualified_tool_name(name: str, namespace: Any = None) -> str:
    if isinstance(namespace, dict):
        namespace = namespace.get("name")
    prefix, separator, bare_name = name.partition("::")
    if separator:
        if namespace not in (None, prefix):
            raise ValueError(f"Conflicting tool namespaces: {namespace!r} != {prefix!r}")
        namespace, name = prefix, bare_name
    if "::" in name:
        raise ValueError(f"Tool name must not contain '::': {name!r}")
    if namespace is not None and "::" in namespace:
        raise ValueError(f"Tool namespace must not contain '::': {namespace!r}")
    return name if namespace is None else f"{namespace}::{name}"


def render_tools_v41(tools: list[dict[str, Any]]) -> str:
    """Render OpenAI-format tool schemas into the DeepSeek-V4.1 spaced DSML tool prompt."""
    schemas: list[str] = []
    for tool in tools:
        fn = dict(tool.get("function", tool))
        namespace = tool.get("namespace") if tool.get("namespace") is not None else fn.get("namespace")
        fn.pop("namespace", None)
        fn["name"] = _v41_qualified_tool_name(fn["name"], namespace)
        if isinstance(namespace, dict) and namespace.get("description"):
            fn["description"] = namespace["description"] + "\n" + (fn.get("description") or "")
        schemas.append(_to_json(fn))
    return V41_TOOLS_TEMPLATE.format(
        dsml=DSML_TOKEN,
        think_start=THINK_START_TOKEN,
        think_end=THINK_END_TOKEN,
        schemas="\n".join(schemas),
    )


def _render_tool_call_v41(tool_call: dict[str, Any]) -> str:
    function = tool_call.get("function", tool_call)
    raw_arguments = function.get("arguments")
    arguments = raw_arguments
    if not isinstance(arguments, dict):
        for _ in range(2):
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    break
            else:
                break
        if not isinstance(arguments, dict):
            arguments = {"arguments": raw_arguments}

    name = _v41_qualified_tool_name(
        function.get("name", ""),
        tool_call.get("namespace") or function.get("namespace"),
    )
    params = [
        f'<{V41_TOOL_PARAM_TAG} name="{key}" string="{"true" if isinstance(value, str) else "false"}">'
        f"{value if isinstance(value, str) else _to_json(value)}</{V41_TOOL_PARAM_TAG}>"
        for key, value in arguments.items()
    ]
    return f'<{V41_TOOL_CALL_TAG} name="{name}">\n' + "\n".join(params) + f"\n</{V41_TOOL_CALL_TAG}>"


def _v41_text_of(content: Any) -> str:
    """Flatten DeepSeek-V4.1 message content into text, joining typed text parts with blank lines."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text") or "")
        return "\n\n".join(parts)
    return str(content)


def _v41_sort_tool_results(
    messages: list[dict[str, Any]],
    preceding_tool_calls: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Reorder consecutive tool messages to match the preceding assistant's tool_calls order."""
    call_order: dict[str, int] = {}
    if preceding_tool_calls:
        for idx, tc in enumerate(preceding_tool_calls):
            tc_id = tc.get("id") or tc.get("function", {}).get("id", "")
            if tc_id:
                call_order[tc_id] = idx

    reordered = list(messages)
    i = 0
    while i < len(reordered):
        role = reordered[i].get("role")
        if role == "assistant" and reordered[i].get("tool_calls"):
            call_order = {}
            for idx, tc in enumerate(reordered[i]["tool_calls"]):
                tc_id = tc.get("id") or tc.get("function", {}).get("id", "")
                if tc_id:
                    call_order[tc_id] = idx
            i += 1
        elif role in _USER_RUN_ROLES:
            j = i
            while j < len(reordered) and reordered[j].get("role") in _USER_RUN_ROLES:
                j += 1
            tool_positions = [k for k in range(i, j) if reordered[k].get("role") == "tool"]
            if len(tool_positions) > 1 and call_order:
                sorted_tools = sorted(
                    (reordered[k] for k in tool_positions),
                    key=lambda m: call_order.get(m.get("tool_call_id", ""), 0),
                )
                for pos, msg in zip(tool_positions, sorted_tools, strict=True):
                    reordered[pos] = msg
            i = j
        else:
            i += 1
    return reordered


def encode_messages_v41(
    messages: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]] = None,
    *,
    add_generation_prompt: bool = True,
    add_bos_token: bool = True,
    enable_thinking: bool = False,
    drop_thinking: bool = True,
    reasoning_effort: int | str | None = None,
    previous_role: Optional[str] = None,
    preceding_tool_calls: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Encode a conversation into a DeepSeek-V4.1 prompt.

    Matches the reference ``encoding/encoding.py`` shipped with DeepSeek-V4.1 checkpoints:
    spaced DSML tags (``<｜DSML｜ calls>`` / ``<｜DSML｜ invoke>`` / ``<｜DSML｜ parameter>``),
    numeric reasoning effort budget, leading/mid-conversation ``<｜System｜>`` token, and
    tool-result ordering aligned to the preceding assistant's ``tool_calls``.
    """
    resolved_budget = _resolve_v41_reasoning_effort(reasoning_effort)
    think = enable_thinking and resolved_budget is not None

    work_messages = _v41_sort_tool_results(messages, preceding_tool_calls=preceding_tool_calls)
    if tools and add_bos_token:
        if work_messages and work_messages[0].get("role") == "system":
            if not work_messages[0].get("tools"):
                work_messages = [{**work_messages[0], "tools": tools}, *work_messages[1:]]
        else:
            work_messages = [{"role": "system", "content": "", "tools": tools}, *work_messages]

    has_tools = bool(tools) or any(message.get("tools") for message in work_messages)
    drop = drop_thinking and not has_tools

    # Mid-conversation system messages count as user turns; tool-only user runs do not.
    last_user = -1
    i = 0
    while i < len(work_messages):
        role = work_messages[i].get("role")
        if role == "system" and (i > 0 or not add_bos_token):
            last_user = i
            i += 1
        elif role in _USER_RUN_ROLES:
            j = i
            has_user_msg = False
            while j < len(work_messages) and work_messages[j].get("role") in _USER_RUN_ROLES:
                if work_messages[j].get("role") == "user":
                    has_user_msg = True
                j += 1
            if has_user_msg:
                last_user = j - 1
            i = j
        else:
            i += 1

    out: list[str] = []
    if add_bos_token:
        out.append(BOS_TOKEN)
        first_is_system = bool(work_messages) and work_messages[0].get("role") in ("system", "developer")
        if think or first_is_system:
            out.append(SYSTEM_TOKEN)
        if think and resolved_budget is not None:
            out.append(V41_REASONING_EFFORT_TEMPLATE.format(budget=resolved_budget))

    for index, message in enumerate(work_messages):
        role = message["role"]
        is_leading_system = add_bos_token and index == 0

        if role in ("system", "developer"):
            if not is_leading_system:
                out.append(SYSTEM_TOKEN)
            out.append(_v41_text_of(message.get("content")))
            if message.get("tools"):
                out.append("\n\n" + render_tools_v41(message["tools"]))
            if message.get("response_format"):
                out.append("\n\n" + RESPONSE_FORMAT_TEMPLATE.format(schema=_to_json(message["response_format"])))

        elif role == "latest_reminder":
            out.append(LATEST_REMINDER_TOKEN + _v41_text_of(message.get("content")))

        elif role in _USER_RUN_ROLES:
            preceding_role = work_messages[index - 1]["role"] if index else previous_role
            if preceding_role not in _USER_RUN_ROLES:
                out.append(USER_TOKEN)
            else:
                out.append("\n\n")
            if role == "tool":
                out.append(f"<tool_result>{_v41_text_of(message.get('content'))}</tool_result>")
            else:
                out.append(_v41_text_of(message.get("content")))

        elif role == "assistant":
            if index == 0 or not work_messages[index - 1].get("task"):
                if think and (not drop or index > last_user):
                    reasoning = (
                        message.get("reasoning_content") or message.get("thinking") or message.get("reasoning") or ""
                    )
                    out.append(reasoning + THINK_END_TOKEN)
            out.append(_v41_text_of(message.get("content")))
            if message.get("tool_calls"):
                calls = "\n".join(_render_tool_call_v41(tc) for tc in message["tool_calls"])
                out.append(f"\n\n{V41_TOOL_CALLS_START_TOKEN}\n{calls}\n{V41_TOOL_CALLS_END_TOKEN}")
            if not message.get("wo_eos", False):
                out.append(EOS_TOKEN)

        else:
            raise ValueError(f"DeepSeek-V4.1 encoding got an unsupported role: {role}")

        next_is_assistant_or_end = index + 1 == len(work_messages) or work_messages[index + 1]["role"] in (
            "assistant",
            "latest_reminder",
        )
        if not next_is_assistant_or_end:
            continue

        task = message.get("task")
        if task:
            if task not in TASK_TOKENS:
                raise ValueError(f"DeepSeek-V4.1 encoding got an unsupported task: {task}")
            if task == "action":
                out.append(ASSISTANT_TOKEN + (THINK_START_TOKEN if think else THINK_END_TOKEN))
            out.append(TASK_TOKENS[task])
        elif role in _USER_RUN_ROLES or (role in ("system", "developer") and not is_leading_system):
            if index + 1 < len(work_messages) or add_generation_prompt:
                open_think = think and (not drop or index >= last_user)
                out.append(ASSISTANT_TOKEN + (THINK_START_TOKEN if open_think else THINK_END_TOKEN))

    return "".join(out)


class DeepSeekV41ContinuousTokenBuilder(DeepSeekV4ContinuousTokenBuilder):
    """DeepSeek-V4.1 turn boundary handling, rendered by :func:`encode_messages_v41`."""

    def tokenize_context_incremental_messages(
        self,
        previous_messages: list[dict[str, Any]],
        updated_messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        self._assert_append_only(previous_messages, updated_messages)
        appended_messages = updated_messages[len(previous_messages) :]
        if not appended_messages:
            return []
        if appended_messages[-1].get("role") == "assistant":
            raise ValueError("Continuous Token context incremental messages cannot end with assistant")
        self._assert_prefix_is_stable(previous_messages, tools=tools)
        preceding_tool_calls = None
        if previous_messages and previous_messages[-1].get("role") == "assistant":
            preceding_tool_calls = previous_messages[-1].get("tool_calls")
        return self._encode(
            appended_messages,
            tools=None,
            add_bos_token=False,
            drop_thinking=False,
            previous_role=previous_messages[-1].get("role") if previous_messages else None,
            preceding_tool_calls=preceding_tool_calls,
        )

    def _encode(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        add_bos_token: bool,
        drop_thinking: bool | None = None,
        previous_role: str | None = None,
        preceding_tool_calls: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        text = encode_messages_v41(
            messages,
            tools=tools,
            add_generation_prompt=True,
            add_bos_token=add_bos_token,
            enable_thinking=self._enable_thinking,
            drop_thinking=self._drop_thinking if drop_thinking is None else drop_thinking,
            reasoning_effort=self._reasoning_effort,
            previous_role=previous_role,
            preceding_tool_calls=preceding_tool_calls,
        )
        return normalize_token_ids(self.tokenizer.encode(text, add_special_tokens=False))
