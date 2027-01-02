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
import asyncio
import json
from typing import Optional

import pytest

from verl.experimental.agent_loop.tool_parser import GLMToolParser, MiniMaxToolParser, SeedToolParser
from verl.experimental.agent_loop.tools.function_tool import _build_schema_from_fn
from verl.experimental.agent_loop.tools.schemas import OpenAIFunctionToolSchema


class _TokenizerStub:
    def __init__(self, text: str):
        self.text = text

    def decode(self, response_ids: list[int], *, skip_special_tokens: bool) -> str:
        assert response_ids == [1, 2, 3]
        assert skip_special_tokens is False
        return self.text


def _make_tool(properties: dict | None = None, *, name: str = "lookup") -> OpenAIFunctionToolSchema:
    function = {"name": name, "description": "Look up a location."}
    if properties is not None:
        function["parameters"] = {"type": "object", "properties": properties}
    return OpenAIFunctionToolSchema.model_validate({"type": "function", "function": function})


@pytest.fixture(
    params=[
        (
            GLMToolParser,
            "<tool_call>{name}\n{parameters}</tool_call>",
            "<arg_key>{key}</arg_key>\n<arg_value>{value}</arg_value>\n",
        ),
        (
            SeedToolParser,
            "<seed:tool_call>\n<function={name}>\n{parameters}</function>\n</seed:tool_call>",
            "<parameter={key}>{value}</parameter>\n",
        ),
        (
            MiniMaxToolParser,
            '<minimax:tool_call>\n<invoke name="{name}">{parameters}</invoke>\n</minimax:tool_call>',
            '<parameter name="{key}">{value}</parameter>',
        ),
    ],
    ids=["glm", "seed", "minimax"],
)
def parse_arguments(request):
    parser_class, call_format, parameter_format = request.param

    def parse(arguments: list[tuple[str, str]], tools: list[OpenAIFunctionToolSchema] | None) -> dict:
        parameters = "".join(parameter_format.format(key=key, value=value) for key, value in arguments)
        text = "Let me check.\n" + call_format.format(name="lookup", parameters=parameters)
        parser = parser_class(_TokenizerStub(text))
        content, calls = asyncio.run(parser.extract_tool_calls([1, 2, 3], tools=tools))
        assert content == "Let me check.\n"
        assert len(calls) == 1
        assert calls[0].name == "lookup"
        return json.loads(calls[0].arguments)

    return parse


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("10001", "10001"),
        ("02139", "02139"),
        ("true", "true"),
        ("null", None),
        ("[1, 2]", "[1, 2]"),
        ("  padded ", "padded"),
        ("\n10001\n", "10001"),
    ],
    ids=["zip", "leading-zero", "true", "null", "array", "padded", "newlines"],
)
def test_string_argument_is_not_json_decoded(parse_arguments, value, expected):
    tools = [_make_tool({"zip": {"type": "integer"}}, name="other"), _make_tool({"zip": {"type": "string"}})]

    parsed = parse_arguments([("zip", value)], tools)

    assert parsed == {"zip": expected}


def test_non_string_and_unknown_arguments_keep_legacy_conversion(parse_arguments):
    tools = [
        _make_tool(
            {
                "count": {"type": "integer"},
                "distance": {"type": "number"},
                "active": {"type": "boolean"},
                "options": {"type": "object"},
                "items": {"type": "array"},
                "malformed": {"type": "integer"},
            }
        )
    ]
    arguments = [
        ("count", " 2 "),
        ("distance", "2.5"),
        ("active", "true"),
        ("options", '{"city": "Boston"}'),
        ("items", "[1, 2]"),
        ("malformed", "  not an integer "),
        ("unlisted", "null"),
    ]

    parsed = parse_arguments(arguments, tools)

    assert type(parsed["count"]) is int
    assert parsed["active"] is True
    assert parsed == {
        "count": 2,
        "distance": 2.5,
        "active": True,
        "options": {"city": "Boston"},
        "items": [1, 2],
        "malformed": "not an integer",
        "unlisted": None,
    }


@pytest.mark.parametrize(
    "tools",
    [
        pytest.param(None, id="no-tools"),
        pytest.param([], id="empty-tools"),
        pytest.param([_make_tool({"zip": {"type": "string"}}, name="other")], id="unknown-tool"),
        pytest.param([_make_tool()], id="omitted-parameters"),
    ],
)
def test_missing_schema_keeps_legacy_conversion(parse_arguments, tools):
    parsed = parse_arguments([("zip", "10001"), ("label", "  padded ")], tools)

    assert parsed == {"zip": 10001, "label": "padded"}


def test_union_types_keep_legacy_conversion(parse_arguments):
    tools = [
        _make_tool(
            {
                "label": {"type": ["string", "null"]},
                "code": {"type": ["string", "integer"]},
            }
        )
    ]

    parsed = parse_arguments([("label", "null"), ("code", "10001")], tools)

    assert parsed == {"label": None, "code": 10001}


def test_duplicate_argument_uses_last_value(parse_arguments):
    tools = [_make_tool({"zip": {"type": "string"}})]

    parsed = parse_arguments([("zip", "10001"), ("zip", "02139")], tools)

    assert parsed == {"zip": "02139"}


def test_schema_built_from_function_signature(parse_arguments):
    def lookup(zip: str, site: Optional[str] = None, limit: int = 5) -> str:
        """Look up a location.

        Args:
            zip: Postal code.
            site: Site to restrict the search to.
            limit: Number of results.
        """
        return zip

    tools = [_build_schema_from_fn(lookup, "lookup")]

    parsed = parse_arguments([("zip", "10001"), ("site", "null"), ("limit", "3")], tools)

    assert parsed == {"zip": "10001", "site": None, "limit": 3}
