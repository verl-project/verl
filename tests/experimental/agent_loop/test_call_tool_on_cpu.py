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

"""Unit tests for ToolAgentLoop._call_tool error handling (no GPU required).

Tests that malformed tool calls return specific, actionable error messages
instead of generic exception strings.
"""

import unittest
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

from verl.experimental.agent_loop.tools.schemas import ToolResponse


@dataclass
class FakeFunctionCall:
    """Minimal FunctionCall for testing."""

    name: str
    arguments: str


@dataclass
class FakeAgentData:
    """Minimal AgentData for testing."""

    tools_kwargs: dict = field(default_factory=dict)


class FakeTool:
    """A fake tool that succeeds."""

    def __init__(self, name: str):
        self.name = name

    async def create(self, create_kwargs=None):
        return "instance_1", ToolResponse()

    async def execute(self, instance_id, parameters, **kwargs):
        return ToolResponse(text=f"OK: {parameters}"), 1.0, {}

    async def release(self, instance_id):
        pass


class FakeFailingTool(FakeTool):
    """A fake tool that raises during execute."""

    async def execute(self, instance_id, parameters, **kwargs):
        raise RuntimeError("database connection failed")


class FakeLongResponseTool(FakeTool):
    """A fake tool that returns a long response."""

    def __init__(self, name: str, text: str):
        super().__init__(name)
        self.text = text

    async def execute(self, instance_id, parameters, **kwargs):
        return ToolResponse(text=self.text), 1.0, {}


def _make_tool_agent_loop(
    tools: dict[str, Any],
    max_tool_response_length: int = 10000,
    tool_response_truncate_side: str = "left",
):
    """Create a minimal ToolAgentLoop instance with only the fields _call_tool needs."""
    from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop

    mock = MagicMock(spec=ToolAgentLoop)
    mock.tools = tools
    mock.max_tool_response_length = max_tool_response_length
    mock.tool_response_truncate_side = tool_response_truncate_side
    # Bind the real _call_tool method to our mock
    mock._call_tool = ToolAgentLoop._call_tool.__get__(mock, ToolAgentLoop)
    return mock


class TestCallToolErrorHandling(unittest.IsolatedAsyncioTestCase):
    """Test ToolAgentLoop._call_tool error handling for malformed tool calls."""

    def setUp(self):
        self.tools = {
            "calculator": FakeTool("calculator"),
            "search": FakeTool("search"),
        }
        self.loop = _make_tool_agent_loop(self.tools)
        self.agent_data = FakeAgentData()

    async def test_valid_tool_call(self):
        """Valid tool call should succeed."""
        tool_call = FakeFunctionCall(name="calculator", arguments='{"a": 3, "b": 5}')
        response, reward, _ = await self.loop._call_tool(tool_call, {}, self.agent_data)
        assert reward == 1.0
        assert "OK" in response.text

    async def test_unknown_function_name(self):
        """Unknown function name should list available tools."""
        tool_call = FakeFunctionCall(name="calculater", arguments='{"a": 3}')
        response, reward, _ = await self.loop._call_tool(tool_call, {}, self.agent_data)
        assert reward == 0.0
        assert "Unknown function" in response.text
        assert "calculater" in response.text
        assert "calculator" in response.text
        assert "search" in response.text

    async def test_invalid_json_arguments(self):
        """Invalid JSON arguments should report parse error."""
        tool_call = FakeFunctionCall(name="calculator", arguments="{a: 3}")
        response, reward, _ = await self.loop._call_tool(tool_call, {}, self.agent_data)
        assert reward == 0.0
        assert "Invalid JSON" in response.text
        assert "calculator" in response.text

    async def test_empty_arguments(self):
        """Empty string arguments should report parse error."""
        tool_call = FakeFunctionCall(name="calculator", arguments="")
        response, reward, _ = await self.loop._call_tool(tool_call, {}, self.agent_data)
        assert reward == 0.0
        assert "Invalid JSON" in response.text

    async def test_none_arguments(self):
        """None arguments should report error."""
        tool_call = FakeFunctionCall(name="calculator", arguments=None)
        response, reward, _ = await self.loop._call_tool(tool_call, {}, self.agent_data)
        assert reward == 0.0
        assert "Invalid JSON" in response.text

    async def test_tool_execution_error(self):
        """Tool execution failure should include tool name in error."""
        tools = {"failing_tool": FakeFailingTool("failing_tool")}
        loop = _make_tool_agent_loop(tools)
        tool_call = FakeFunctionCall(name="failing_tool", arguments='{"query": "test"}')
        response, reward, _ = await loop._call_tool(tool_call, {}, self.agent_data)
        assert reward == 0.0
        assert "failing_tool" in response.text
        assert "database connection failed" in response.text

    async def test_left_truncation_keeps_response_tail(self):
        """Left truncation should drop the left side and preserve the response tail."""
        tool_response = (
            "Search results for capital of France:\n"
            "1. Lyon is a major city with a long Roman history.\n"
            "2. Marseille is a large port city in southern France.\n"
            "3. The final retrieved snippet says the capital is Paris.\n"
            "Final answer: Paris"
        )
        tools = {"search": FakeLongResponseTool("search", tool_response)}
        loop = _make_tool_agent_loop(tools, max_tool_response_length=19, tool_response_truncate_side="left")
        tool_call = FakeFunctionCall(name="search", arguments="{}")
        response, reward, _ = await loop._call_tool(tool_call, {}, self.agent_data)
        assert reward == 1.0
        assert response.text.startswith("(truncated)...")
        assert response.text.endswith("Final answer: Paris")

    async def test_right_truncation_keeps_response_head(self):
        """Right truncation should drop the right side and preserve the response head."""
        tool_response = (
            "Search results for capital of France:\n"
            "1. Lyon is a major city with a long Roman history.\n"
            "2. Marseille is a large port city in southern France.\n"
            "3. The final retrieved snippet says the capital is Paris.\n"
            "Final answer: Paris"
        )
        tools = {"search": FakeLongResponseTool("search", tool_response)}
        loop = _make_tool_agent_loop(tools, max_tool_response_length=19, tool_response_truncate_side="right")
        tool_call = FakeFunctionCall(name="search", arguments="{}")
        response, reward, _ = await loop._call_tool(tool_call, {}, self.agent_data)
        assert reward == 1.0
        assert response.text.startswith("Search results")
        assert response.text.endswith("...(truncated)")
        assert "Final answer: Paris" not in response.text


class _SequencedBaseTool(FakeTool):
    """Stateful tool stub recording create/execute/release lifecycle order."""

    def __init__(self, name: str, outcomes: list[Any], release_errors: dict[str, Exception] | None = None):
        super().__init__(name)
        self.outcomes = list(outcomes)
        self.release_errors = release_errors or {}
        self.events: list[str] = []
        self.create_kwargs_seen: list[dict[str, Any]] = []
        self._counter = 0

    async def create(self, create_kwargs=None):
        self._counter += 1
        instance_id = f"inst_{self._counter}"
        self.create_kwargs_seen.append(dict(create_kwargs or {}))
        self.events.append(f"create:{instance_id}")
        return instance_id, ToolResponse()

    async def execute(self, instance_id, parameters, **kwargs):
        self.events.append(f"execute:{instance_id}")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return ToolResponse(text=str(outcome)), 1.0, {}

    async def release(self, instance_id):
        self.events.append(f"release:{instance_id}")
        if instance_id in self.release_errors:
            raise self.release_errors[instance_id]


class TestCallToolRetryPolicy(unittest.IsolatedAsyncioTestCase):
    """Test opt-in bounded retry policy for recoverable BaseTool failures."""

    async def test_retry_disabled_by_default(self):
        from verl.experimental.agent_loop.tools.base_tool import ToolTimeoutError
        from verl.workers.config.rollout import ToolRetryConfig

        tool = _SequencedBaseTool("sandbox", [ToolTimeoutError("sandbox timeout"), "recovered"])
        loop = _make_tool_agent_loop({"sandbox": tool})
        loop.tool_retry = ToolRetryConfig()
        agent_data = FakeAgentData()
        agent_data.extra_fields = {}

        response, reward, _ = await loop._call_tool(FakeFunctionCall("sandbox", "{}"), {}, agent_data)
        assert reward == 0.0
        assert "sandbox timeout" in response.text
        assert tool.events == ["create:inst_1", "execute:inst_1", "release:inst_1"]
        assert "tool_retry_metrics" not in agent_data.extra_fields

    async def test_recoverable_errors_recreate_instance_and_succeed(self):
        from verl.experimental.agent_loop.tools.base_tool import (
            ToolConnectionError,
            ToolSandboxCrashError,
            ToolTimeoutError,
        )
        from verl.workers.config.rollout import ToolRetryConfig

        recoverable_cases = [
            ToolTimeoutError("rpc timed out"),
            ToolConnectionError("endpoint reset"),
            ToolSandboxCrashError("container exited"),
            TimeoutError("socket timeout"),
            ConnectionResetError("connection reset by peer"),
        ]
        for err in recoverable_cases:
            with self.subTest(error_type=type(err).__name__):
                tool = _SequencedBaseTool("sandbox", [err, "ok"])
                loop = _make_tool_agent_loop({"sandbox": tool})
                loop.tool_retry = ToolRetryConfig(enable=True, max_retries=1, retry_delay=0.0)
                agent_data = FakeAgentData()
                agent_data.extra_fields = {}
                tools_kwargs = {"sandbox": {"create_kwargs": {"image": "py312"}}}

                response, reward, _ = await loop._call_tool(FakeFunctionCall("sandbox", "{}"), tools_kwargs, agent_data)
                assert reward == 1.0
                assert response.text == "ok"
                assert tool.events == [
                    "create:inst_1",
                    "execute:inst_1",
                    "release:inst_1",
                    "create:inst_2",
                    "execute:inst_2",
                    "release:inst_2",
                ]
                assert tool.create_kwargs_seen == [{"image": "py312"}, {"image": "py312"}]
                assert agent_data.extra_fields["tool_retry_metrics"] == {
                    "total_calls": 1,
                    "retried_calls": 1,
                    "retry_attempts": 1,
                    "recovered_calls": 1,
                    "exhausted_calls": 0,
                    "non_recoverable_failures": 0,
                    "release_failures": 0,
                }

    async def test_retry_exhaustion_releases_all_instances_and_returns_error(self):
        from verl.experimental.agent_loop.tools.base_tool import ToolSandboxCrashError
        from verl.workers.config.rollout import ToolRetryConfig

        tool = _SequencedBaseTool(
            "sandbox",
            [
                ToolSandboxCrashError("crash 1"),
                ToolSandboxCrashError("crash 2"),
                ToolSandboxCrashError("crash 3"),
            ],
        )
        loop = _make_tool_agent_loop({"sandbox": tool})
        loop.tool_retry = ToolRetryConfig(enable=True, max_retries=2, retry_delay=0.0)
        agent_data = FakeAgentData()
        agent_data.extra_fields = {}

        response, reward, _ = await loop._call_tool(FakeFunctionCall("sandbox", "{}"), {}, agent_data)
        assert reward == 0.0
        assert "Error executing tool 'sandbox': crash 3" in response.text
        assert tool.events == [
            "create:inst_1",
            "execute:inst_1",
            "release:inst_1",
            "create:inst_2",
            "execute:inst_2",
            "release:inst_2",
            "create:inst_3",
            "execute:inst_3",
            "release:inst_3",
        ]
        assert agent_data.extra_fields["tool_retry_metrics"] == {
            "total_calls": 1,
            "retried_calls": 1,
            "retry_attempts": 2,
            "recovered_calls": 0,
            "exhausted_calls": 1,
            "non_recoverable_failures": 0,
            "release_failures": 0,
        }

    async def test_non_recoverable_basetool_error_not_retried(self):
        from verl.workers.config.rollout import ToolRetryConfig

        tool = _SequencedBaseTool("sandbox", [ValueError("invalid expression"), "unreachable"])
        loop = _make_tool_agent_loop({"sandbox": tool})
        loop.tool_retry = ToolRetryConfig(enable=True, max_retries=3, retry_delay=0.0)
        agent_data = FakeAgentData()
        agent_data.extra_fields = {}

        response, reward, _ = await loop._call_tool(FakeFunctionCall("sandbox", "{}"), {}, agent_data)
        assert reward == 0.0
        assert "invalid expression" in response.text
        assert tool.events == ["create:inst_1", "execute:inst_1", "release:inst_1"]
        assert agent_data.extra_fields["tool_retry_metrics"]["non_recoverable_failures"] == 1
        assert agent_data.extra_fields["tool_retry_metrics"]["retry_attempts"] == 0

    async def test_function_tool_not_retried(self):
        from verl.experimental.agent_loop.tools.function_tool import FunctionTool
        from verl.experimental.agent_loop.tools.schemas import OpenAIFunctionSchema, OpenAIFunctionToolSchema
        from verl.workers.config.rollout import ToolRetryConfig

        calls = 0

        async def flaky_fn(query: str) -> str:
            nonlocal calls
            calls += 1
            raise TimeoutError("stateless timeout")

        schema = OpenAIFunctionToolSchema(
            type="function",
            function=OpenAIFunctionSchema(
                name="flaky_fn",
                description="Stateless function tool",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            ),
        )
        fn_tool = FunctionTool(name="flaky_fn", fn=flaky_fn, tool_schema=schema, is_async=True)
        loop = _make_tool_agent_loop({"flaky_fn": fn_tool})
        loop.tool_retry = ToolRetryConfig(enable=True, max_retries=3, retry_delay=0.0)
        agent_data = FakeAgentData()
        agent_data.extra_fields = {}

        response, reward, _ = await loop._call_tool(FakeFunctionCall("flaky_fn", '{"query": "hi"}'), {}, agent_data)
        assert reward == 0.0
        assert calls == 1
        assert "stateless timeout" in response.text
        assert "tool_retry_metrics" not in agent_data.extra_fields

    async def test_release_failure_does_not_abort_retry(self):
        from verl.experimental.agent_loop.tools.base_tool import ToolSandboxCrashError
        from verl.workers.config.rollout import ToolRetryConfig

        tool = _SequencedBaseTool(
            "sandbox",
            [ToolSandboxCrashError("worker died"), "recovered"],
            release_errors={"inst_1": ConnectionResetError("sandbox already gone")},
        )
        loop = _make_tool_agent_loop({"sandbox": tool})
        loop.tool_retry = ToolRetryConfig(enable=True, max_retries=1, retry_delay=0.0)
        agent_data = FakeAgentData()
        agent_data.extra_fields = {}

        response, reward, _ = await loop._call_tool(FakeFunctionCall("sandbox", "{}"), {}, agent_data)
        assert reward == 1.0
        assert response.text == "recovered"
        assert agent_data.extra_fields["tool_retry_metrics"]["release_failures"] == 1
        assert agent_data.extra_fields["tool_retry_metrics"]["recovered_calls"] == 1

    def test_tool_retry_config_validation_and_coercion(self):
        from omegaconf import OmegaConf

        from verl.workers.config.rollout import MultiTurnConfig, ToolRetryConfig

        cfg = MultiTurnConfig(tool_retry={"enable": True, "max_retries": 2, "retry_delay": 0.5})
        assert isinstance(cfg.tool_retry, ToolRetryConfig)
        assert cfg.tool_retry.enable is True
        assert cfg.tool_retry.max_retries == 2
        assert cfg.tool_retry.retry_delay == 0.5

        zero_cfg = ToolRetryConfig(enable=False, max_retries=0, retry_delay=0)
        assert zero_cfg.enable is False
        assert zero_cfg.max_retries == 0
        assert zero_cfg.retry_delay == 0

        for bad_enable in ("false", "true", 0, 1, None):
            with self.assertRaises(ValueError):
                ToolRetryConfig(enable=bad_enable)
        with self.assertRaises(ValueError):
            MultiTurnConfig(tool_retry=OmegaConf.create({"enable": "false", "max_retries": 1, "retry_delay": 0.0}))

        for bad_max_retries in (-1, 1.5, 1.0, True, False, "1", None):
            with self.assertRaises(ValueError):
                ToolRetryConfig(enable=True, max_retries=bad_max_retries)

        for bad_delay in (-0.5, float("nan"), float("inf"), True, "0.5", None):
            with self.assertRaises(ValueError):
                ToolRetryConfig(enable=True, retry_delay=bad_delay)

    async def test_retry_delay_waits_after_release_before_recreate(self):
        from unittest.mock import patch

        from verl.experimental.agent_loop.tools.base_tool import ToolTimeoutError
        from verl.workers.config.rollout import ToolRetryConfig

        tool = _SequencedBaseTool("sandbox", [ToolTimeoutError("timeout"), "ok"])
        loop = _make_tool_agent_loop({"sandbox": tool})
        loop.tool_retry = ToolRetryConfig(enable=True, max_retries=1, retry_delay=0.25)
        agent_data = FakeAgentData()
        agent_data.extra_fields = {}

        async def _record_sleep(delay: float):
            tool.events.append(f"sleep:{delay}")

        with patch("verl.experimental.agent_loop.tool_agent_loop.asyncio.sleep", side_effect=_record_sleep):
            response, reward, _ = await loop._call_tool(FakeFunctionCall("sandbox", "{}"), {}, agent_data)

        assert reward == 1.0
        assert response.text == "ok"
        assert tool.events == [
            "create:inst_1",
            "execute:inst_1",
            "release:inst_1",
            "sleep:0.25",
            "create:inst_2",
            "execute:inst_2",
            "release:inst_2",
        ]

    async def test_null_per_tool_kwargs_entry_returns_error_response(self):
        from verl.workers.config.rollout import ToolRetryConfig

        tool = _SequencedBaseTool("sandbox", ["unreachable"])
        loop = _make_tool_agent_loop({"sandbox": tool})
        loop.tool_retry = ToolRetryConfig(enable=True, max_retries=2, retry_delay=0.0)
        agent_data = FakeAgentData()
        agent_data.extra_fields = {}

        response, reward, _ = await loop._call_tool(
            FakeFunctionCall("sandbox", "{}"),
            {"sandbox": None},
            agent_data,
        )
        assert reward == 0.0
        assert "Error executing tool 'sandbox':" in response.text
        assert tool.events == []
        assert agent_data.extra_fields["tool_retry_metrics"] == {
            "total_calls": 1,
            "retried_calls": 0,
            "retry_attempts": 0,
            "recovered_calls": 0,
            "exhausted_calls": 0,
            "non_recoverable_failures": 1,
            "release_failures": 0,
        }

    async def test_tool_agent_loop_run_seeds_uniform_retry_metrics_key(self):
        from omegaconf import OmegaConf

        from verl.experimental.agent_loop.agent_loop import DictConfigWrap, ToolListWrap
        from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
        from verl.experimental.agent_loop.tools.base_tool import ToolTimeoutError
        from verl.experimental.agent_loop.tools.schemas import OpenAIFunctionSchema, OpenAIFunctionToolSchema
        from verl.workers.rollout.replica import TokenOutput

        class _StubServer:
            def __init__(self, outputs: list[TokenOutput]):
                self._outputs = list(outputs)

            async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
                return self._outputs.pop(0)

        class _StubTokenizer:
            padding_side = "right"

            def __init__(self, decoded_turns: list[str]):
                self._decoded_turns = list(decoded_turns)

            def apply_chat_template(self, messages, *, tokenize=True, **kwargs):
                if not tokenize:
                    return "prompt"
                return [100 + idx for idx in range(len(messages) * 2)]

            def decode(self, ids, skip_special_tokens=False):
                return self._decoded_turns.pop(0) if self._decoded_turns else "final answer"

            def encode(self, text, add_special_tokens=False):
                return [11, 12]

        cfg = OmegaConf.create(
            {
                "actor_rollout_ref": {
                    "rollout": {
                        "prompt_length": 32,
                        "response_length": 32,
                        "full_determinism": True,
                        "multi_turn": {
                            "enable": True,
                            "max_user_turns": 3,
                            "max_assistant_turns": 3,
                            "max_parallel_calls": 1,
                            "max_tool_response_length": 256,
                            "tool_response_truncate_side": "middle",
                            "format": "hermes",
                            "tool_retry": {"enable": True, "max_retries": 1, "retry_delay": 0.0},
                        },
                    },
                    "model": {"path": "dummy", "tokenizer_path": "dummy"},
                },
                "data": {"apply_chat_template_kwargs": {}},
            }
        )

        # Case 1: Zero-tool-call trajectory still emits uniform tool_retry_metrics schema.
        loop_no_tools = ToolAgentLoop(
            trainer_config=DictConfigWrap(cfg),
            server_manager=_StubServer([TokenOutput(token_ids=[11, 12], log_probs=[0.0, 0.0])]),
            tokenizer=_StubTokenizer(["final answer without tool call"]),
            processor=None,
            dataset_cls=object,
            data_config=DictConfigWrap(cfg.data),
        )
        out_no_tools = await loop_no_tools.run(sampling_params={}, raw_prompt=[{"role": "user", "content": "hi"}])
        assert out_no_tools.extra_fields["tool_retry_metrics"]["total_calls"] == 0

        # Case 2: Multi-round trajectory preserves backend extra_fields and accumulates spec-decode counters.
        tool = _SequencedBaseTool("sandbox", [ToolTimeoutError("transient"), "42"])
        tool.tool_schema = OpenAIFunctionToolSchema(
            type="function",
            function=OpenAIFunctionSchema(
                name="sandbox",
                description="Sandbox tool",
                parameters={"type": "object", "properties": {}},
            ),
        )
        server_outputs = [
            TokenOutput(
                token_ids=[21, 22],
                log_probs=[0.0, 0.0],
                extra_fields={
                    "backend_tag": "sglang",
                    "max_global_steps": 10,
                    "spec_num_draft_tokens": 4,
                    "spec_num_accepted_tokens": 3,
                    "spec_num_verify_steps": 1,
                },
            ),
            TokenOutput(
                token_ids=[31, 32],
                log_probs=[0.0, 0.0],
                extra_fields={
                    "max_global_steps": 12,
                    "spec_num_draft_tokens": 6,
                    "spec_num_accepted_tokens": 5,
                    "spec_num_verify_steps": 2,
                },
            ),
        ]
        loop_multi_turn = ToolAgentLoop(
            trainer_config=DictConfigWrap(cfg),
            server_manager=_StubServer(server_outputs),
            tokenizer=_StubTokenizer(
                [
                    '<tool_call>{"name": "sandbox", "arguments": {}}</tool_call>',
                    "The answer is 42.",
                ]
            ),
            processor=None,
            dataset_cls=object,
            data_config=DictConfigWrap(cfg.data),
            tools=ToolListWrap(tools=[tool]),
        )
        out_multi = await loop_multi_turn.run(sampling_params={}, raw_prompt=[{"role": "user", "content": "solve"}])
        assert out_multi.extra_fields["backend_tag"] == "sglang"
        assert out_multi.extra_fields["max_global_steps"] == 12
        assert out_multi.extra_fields["spec_num_draft_tokens"] == 10
        assert out_multi.extra_fields["spec_num_accepted_tokens"] == 8
        assert out_multi.extra_fields["spec_num_verify_steps"] == 3
        assert out_multi.extra_fields["tool_retry_metrics"] == {
            "total_calls": 1,
            "retried_calls": 1,
            "retry_attempts": 1,
            "recovered_calls": 1,
            "exhausted_calls": 0,
            "non_recoverable_failures": 0,
            "release_failures": 0,
        }


if __name__ == "__main__":
    unittest.main()
