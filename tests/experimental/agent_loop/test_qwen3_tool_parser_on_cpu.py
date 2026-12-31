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
"""CPU tests for ``Qwen3XMLToolParser`` parameter-value conversion.

These exercise ``_parse_xml_function_call`` directly (no tokenizer / network
needed) and in particular guard against arbitrary code execution when a
non-primitive parameter (e.g. an ``array``) is parsed from untrusted model
output.
"""

import json

import pytest

from verl.experimental.agent_loop.tool_parser import Qwen3XMLToolParser
from verl.experimental.agent_loop.tools.schemas import (
    OpenAIFunctionParametersSchema,
    OpenAIFunctionPropertySchema,
    OpenAIFunctionSchema,
    OpenAIFunctionToolSchema,
)


def _make_tool(param_name: str, param_type: str | list[str]) -> OpenAIFunctionToolSchema:
    return OpenAIFunctionToolSchema(
        type="function",
        function=OpenAIFunctionSchema(
            name="list_tool",
            description="a tool used for testing",
            parameters=OpenAIFunctionParametersSchema(
                type="object",
                properties={param_name: OpenAIFunctionPropertySchema(type=param_type)},
                required=[],
            ),
        ),
    )


def _parse_single_param(param_type: str | list[str], raw_value: str):
    parser = Qwen3XMLToolParser(tokenizer=None)
    tool = _make_tool("items", param_type)
    # The string fed to _parse_xml_function_call is exactly what _get_function_calls
    # extracts from "<function=NAME>...<parameter=KEY>VALUE</parameter>...</function>".
    function_call_str = f"list_tool><parameter=items>{raw_value}</parameter>"
    result = parser._parse_xml_function_call(function_call_str, [tool])
    return result


def test_array_literal_is_parsed():
    """A legitimate array literal is still parsed into its Python value."""
    result = _parse_single_param("array", "[1, 2, 3]")
    # arguments is a JSON string; the list literal round-trips to a JSON array.
    assert result.arguments == '{"items": [1, 2, 3]}'


def test_array_param_does_not_execute_arbitrary_code(tmp_path):
    """An ``array`` parameter must never execute code from model output.

    Regression test: the value used to be passed to ``eval()``, allowing
    arbitrary code execution. It must now be handled by ``ast.literal_eval``,
    which rejects non-literals and degenerates to the raw string.
    """
    marker = tmp_path / "pwned.txt"
    assert not marker.exists()

    payload = f'__import__("os").system("echo pwned > {marker}")'
    result = _parse_single_param("array", payload)

    # No code executed: the marker file was never created ...
    assert not marker.exists(), "ast.literal_eval must not execute arbitrary code"
    # ... and the unparseable value degenerates to the original string unchanged.
    assert json.loads(result.arguments)["items"] == payload


def test_malformed_parameter_is_skipped_but_valid_parameter_is_preserved():
    """A truncated parameter must not discard preceding valid parameters."""
    parser = Qwen3XMLToolParser(tokenizer=None)
    tool = _make_tool("items", "string")
    function_call_str = "list_tool><parameter=items>valid</parameter><parameter=truncated"

    result = parser._parse_xml_function_call(function_call_str, [tool])

    assert result is not None
    assert json.loads(result.arguments) == {"items": "valid"}


def test_malformed_function_header_returns_none():
    """A truncated function header must be ignored without raising."""
    parser = Qwen3XMLToolParser(tokenizer=None)

    assert parser._parse_xml_function_call("list_tool", []) is None


def test_missing_tools_defaults_to_empty_list():
    """Tool-call parsing must tolerate the public API's default tools value."""
    parser = Qwen3XMLToolParser(tokenizer=None)

    result = parser._parse_xml_function_call("list_tool><parameter=items>value</parameter>", None)

    assert result is not None
    assert json.loads(result.arguments) == {"items": "value"}


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("[true, false, null]", [True, False, None]),
        ('[{"enabled": true, "deleted": false, "note": null}]', [{"enabled": True, "deleted": False, "note": None}]),
        ("['single', 'quoted']", ["single", "quoted"]),
    ],
)
def test_array_json_and_python_literals_are_parsed(raw_value, expected):
    """JSON arrays containing true/false/null and Python list literals must both parse."""
    result = _parse_single_param("array", raw_value)

    assert result is not None
    assert json.loads(result.arguments)["items"] == expected


@pytest.mark.parametrize("raw_value", ["true", "false"])
def test_array_param_does_not_coerce_bare_json_booleans(raw_value):
    """Non-array JSON scalars like bare ``true``/``false`` must keep raw string fallback."""
    result = _parse_single_param("array", raw_value)

    assert result is not None
    assert json.loads(result.arguments)["items"] == raw_value


@pytest.mark.parametrize(
    ("param_type", "raw_value", "expected"),
    [
        (["boolean", "null"], "true", True),
        (["boolean", "null"], "false", False),
        (["boolean", "null"], "null", None),
        (["string", "null"], "123", "123"),
        (["string", "null"], "[1, 2]", "[1, 2]"),
        (["integer", "null"], "42", 42),
        (["integer", "null"], "05", 5),
        (["number", "null"], "3.5", 3.5),
        (["number", "null"], "3.0", 3),
        (["object", "null"], '{"ok": true, "note": null}', {"ok": True, "note": None}),
        (["array", "null"], "[true, null]", [True, None]),
        (["number", "null"], "9007199254740993", 9007199254740993),
    ],
)
def test_nullable_union_param_types(param_type, raw_value, expected):
    """Nullable JSON Schema union types (e.g. from Optional[T]) must dispatch properly."""
    result = _parse_single_param(param_type, raw_value)

    assert result is not None
    actual = json.loads(result.arguments)["items"]
    assert actual == expected
    assert type(actual) is type(expected)


@pytest.mark.parametrize(
    ("param_type", "raw_value", "expected"),
    [
        (["integer", "number"], "42", 42),
        (["integer", "number"], "3.14", 3.14),
        (["integer", "number"], "3.0", 3),
        (["number", "integer"], "9007199254740993", 9007199254740993),
        (["number", "string"], "9007199254740993", 9007199254740993),
        (["integer", "string"], "42", 42),
        (["integer", "string"], "abc", "abc"),
        (["string", "integer"], "42", 42),
        (["string", "integer"], "abc", "abc"),
        (["boolean", "string"], "true", True),
        (["boolean", "string"], "false", False),
        (["boolean", "string"], "auto", "auto"),
        (["array", "string"], "[true, 1]", [True, 1]),
        (["array", "string"], "123", "123"),
        (["array", "string"], "plain", "plain"),
        (["object", "array"], '{"k": true}', {"k": True}),
        (["object", "array"], "[true, null]", [True, None]),
    ],
)
def test_multi_type_union_param_types(param_type, raw_value, expected):
    """Multi-type JSON Schema unions (e.g. int | float, int | str) must select the matching type."""
    result = _parse_single_param(param_type, raw_value)

    assert result is not None
    actual = json.loads(result.arguments)["items"]
    assert actual == expected
    assert type(actual) is type(expected)


def test_union_param_degenerates_to_string_when_no_branch_matches():
    """Unparseable values for a non-string union must degenerate cleanly to raw string."""
    result = _parse_single_param(["integer", "boolean"], "not_a_num_or_bool")

    assert result is not None
    assert json.loads(result.arguments) == {"items": "not_a_num_or_bool"}


def test_function_tool_inferred_union_and_array_schema():
    """Schemas inferred via ``_build_schema_from_fn`` (``int | float``, ``list[dict]``) round-trip cleanly."""
    from typing import Any

    from verl.experimental.agent_loop.tools.function_tool import _build_schema_from_fn

    def filter_items(score: int | float, items: list[dict[str, Any]]) -> str:
        """Filter items by score.

        Args:
            score: Threshold score.
            items: Items to filter.
        """
        return ""

    tool_schema = _build_schema_from_fn(filter_items, "filter_items")
    parser = Qwen3XMLToolParser(tokenizer=None)
    function_call_str = (
        'filter_items><parameter=score>3.0</parameter><parameter=items>[{"ok": true, "note": null}]</parameter>'
    )

    result = parser._parse_xml_function_call(function_call_str, [tool_schema])

    assert result is not None
    parsed = json.loads(result.arguments)
    assert parsed == {"score": 3, "items": [{"ok": True, "note": None}]}
    assert type(parsed["score"]) is int
