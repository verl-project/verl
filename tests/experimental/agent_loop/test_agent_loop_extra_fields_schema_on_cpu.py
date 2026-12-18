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

from __future__ import annotations

import warnings
from contextlib import nullcontext
from typing import Any, Optional

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import verl.experimental.agent_loop.agent_loop as agent_loop_module
from verl.experimental.agent_loop.agent_loop import (
    AgentLoopMetrics,
    AgentLoopOutput,
    AgentLoopWorker,
    DictConfigWrap,
    _InternalAgentLoopOutput,
)
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.workers.rollout.replica import TokenOutput


class _FakeServerManager:
    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput:
        del request_id, sampling_params, image_data, video_data, audio_data, mm_processor_kwargs, kwargs
        # Return a short, deterministic "generation" for testing.
        return TokenOutput(token_ids=prompt_ids[-1:] + [11, 12, 13], log_probs=[0.0, 0.0, 0.0, 0.0])

    async def generate_for_partial(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[list[int], list[float], bool]:
        del request_id, sampling_params, image_data, video_data, audio_data, mm_processor_kwargs
        # Return a short partial generation and "not cancelled".
        response_ids = prompt_ids[-1:] + [21, 22]
        response_logprobs = [0.0] * len(response_ids)
        return response_ids, response_logprobs, False


class _FakeTokenizer:
    padding_side = "right"

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict]] = None,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        **kwargs,
    ) -> list[int]:
        del messages, tools, add_generation_prompt, tokenize, kwargs
        # Minimal tokenization: return a small prompt.
        return [101, 102]

    def pad(
        self,
        encoded_inputs: dict[str, list[int]],
        *,
        padding: str,
        max_length: int,
        return_tensors: str,
        return_attention_mask: bool,
    ) -> dict[str, torch.Tensor]:
        del padding, return_tensors
        input_ids = encoded_inputs["input_ids"]
        if len(input_ids) > max_length:
            if self.padding_side == "left":
                input_ids = input_ids[-max_length:]
            else:
                input_ids = input_ids[:max_length]

        pad_len = max_length - len(input_ids)
        if self.padding_side == "left":
            padded_ids = [0] * pad_len + input_ids
            attention_mask = [0] * pad_len + [1] * len(input_ids)
        else:
            padded_ids = input_ids + [0] * pad_len
            attention_mask = [1] * len(input_ids) + [0] * pad_len

        output = {"input_ids": torch.tensor([padded_ids], dtype=torch.long)}
        if return_attention_mask:
            output["attention_mask"] = torch.tensor([attention_mask], dtype=torch.long)
        return output

    def decode(self, ids: list[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        del ids, skip_special_tokens
        return "<decoded>"


def _make_agent_loop_output() -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=[101, 102],
        response_ids=[11, 12],
        response_mask=[1, 1],
        metrics=AgentLoopMetrics(),
    )


def test_agent_loop_output_as_dict_handles_default_extra_fields():
    fields = _make_agent_loop_output().as_dict()

    assert fields["extra_fields"] == {}


def test_agent_loop_output_as_dict_preserves_mutated_default_extra_fields():
    output = _make_agent_loop_output()
    output.extra_fields["raw_prompt"] = [{"role": "user", "content": "hello"}]

    fields = output.as_dict()

    assert fields["extra_fields"] == {"raw_prompt": [{"role": "user", "content": "hello"}]}


def test_agent_loop_output_as_dict_promotes_teacher_fields_without_mutating_model():
    output = _make_agent_loop_output()
    output.extra_fields.update(
        {
            "raw_prompt": [{"role": "user", "content": "hello"}],
            "teacher_ids": [201, 202],
            "teacher_logprobs": [-0.1, -0.2],
        }
    )

    fields = output.as_dict()

    assert fields["teacher_ids"] == [201, 202]
    assert fields["teacher_logprobs"] == [-0.1, -0.2]
    assert fields["extra_fields"] == {"raw_prompt": [{"role": "user", "content": "hello"}]}
    assert output.extra_fields["teacher_ids"] == [201, 202]
    assert output.extra_fields["teacher_logprobs"] == [-0.1, -0.2]


def test_agent_loop_output_as_dict_promotes_rollout_topk_fields():
    output = AgentLoopOutput(
        prompt_ids=[1, 2, 3],
        response_ids=[4, 5],
        response_mask=[1, 1],
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields={
            "response_topk_ids": [[4, 9], [5, 8]],
            "response_topk_log_probs": [[-0.1, -2.0], [-0.2, -1.5]],
        },
    )

    fields = output.as_dict()

    # Unpadded full-sequence layout: row P-1+r holds response token r's head, other rows the dummy head.
    assert fields["rollout_topk_ids"].shape == (5, 2) and fields["rollout_topk_ids"].dtype == torch.int32
    assert fields["rollout_topk_log_probs"].shape == (5, 2) and fields["rollout_topk_log_probs"].dtype == torch.float32
    assert fields["rollout_topk_ids"][2].tolist() == [4, 9] and fields["rollout_topk_ids"][3].tolist() == [5, 8]
    assert fields["rollout_topk_ids"][0].tolist() == [0, 1]
    assert fields["rollout_support_complete"].tolist() == [True, True, False, False, True]
    assert fields["extra_fields"] == {}
    assert output.extra_fields["response_topk_ids"] == [[4, 9], [5, 8]]


@pytest.mark.parametrize(
    "response_complete",
    [[True, False], np.array([True, False], dtype=np.bool_), torch.tensor([True, False])],
    ids=["bool-list", "numpy-bool", "torch-bool"],
)
def test_agent_loop_output_aligns_provider_support_evidence_with_prediction_rows(response_complete):
    output = AgentLoopOutput(
        prompt_ids=[1, 2, 3],
        response_ids=[4, 5],
        response_mask=[1, 1],
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields={
            "response_topk_ids": [[4, 9], [5, 8]],
            "response_topk_log_probs": [[0.0, float("-inf")], [-0.2, -1.5]],
            "response_support_complete": response_complete,
        },
    )
    fields = output.as_dict()
    assert fields["rollout_support_complete"].dtype == torch.bool
    assert fields["rollout_support_complete"].tolist() == [True, True, True, False, True]
    assert fields["extra_fields"] == {}


@pytest.mark.parametrize(
    "response_complete",
    [[1, 0], np.array([0.25, 0.0], dtype=np.float32), [float("nan"), 0.0], [True, 1], [True, 0.25]],
    ids=["integers", "floating-array", "nan", "mixed-bool-int", "mixed-bool-float"],
)
def test_agent_loop_output_rejects_nonboolean_provider_support_evidence(response_complete):
    output = _make_agent_loop_output()
    output.extra_fields.update(
        {
            "response_topk_ids": [[11, 13], [12, 14]],
            "response_topk_log_probs": [[0.0, float("-inf")], [-0.2, -1.5]],
            "response_support_complete": response_complete,
        }
    )

    with pytest.raises(ValueError, match="one bool per response token"):
        output.as_dict()


def test_agent_loop_output_rejects_incomplete_provider_evidence_records():
    output = AgentLoopOutput(
        prompt_ids=[1, 2],
        response_ids=[3, 4],
        response_mask=[1, 1],
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields={
            "response_topk_ids": [[3, 9], [4, 8]],
            "response_topk_log_probs": [[-0.1, -2.0], [-0.2, -1.5]],
            "response_support_complete": [True],
        },
    )
    with pytest.raises(ValueError, match="one bool per response token"):
        output.as_dict()


def test_agent_loop_output_as_dict_rejects_multi_turn_rollout_topk():
    output = AgentLoopOutput(
        prompt_ids=[1],
        response_ids=[2, 3],
        response_mask=[1, 1],
        num_turns=4,
        metrics=AgentLoopMetrics(),
        extra_fields={"response_topk_ids": [[2, 9], [3, 8]], "response_topk_log_probs": [[-0.1, -2.0], [-0.2, -1.5]]},
    )

    with pytest.raises(ValueError, match="single-turn"):
        output.as_dict()


def test_agent_loop_output_as_dict_rejects_misaligned_rollout_topk():
    output = AgentLoopOutput(
        prompt_ids=[1, 2],
        response_ids=[3, 4],
        response_mask=[1, 1],
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields={
            "response_topk_ids": np.array([[3, 9], [4, 8], [5, 7]], dtype=np.int32),
            "response_topk_log_probs": np.full((3, 2), -0.5, dtype=np.float32),
        },
    )

    with pytest.raises(ValueError, match="cover 3 tokens"):
        output.as_dict()


@pytest.mark.asyncio
async def test_agent_loop_worker_passes_only_hf_model_type_through_hydra(monkeypatch):
    captured_kwargs: dict[str, Any] = {}
    expected_output = object()

    class _FakeAgentLoop:
        async def run(self, sampling_params: dict[str, Any], **kwargs):
            del sampling_params, kwargs
            return expected_output

    def fake_instantiate(*, config, **kwargs):
        del config
        captured_kwargs.update(kwargs)
        return _FakeAgentLoop()

    monkeypatch.setattr(agent_loop_module.hydra.utils, "instantiate", fake_instantiate)
    monkeypatch.setattr(agent_loop_module, "rollout_trace_attr", lambda **kwargs: nullcontext())
    monkeypatch.setitem(agent_loop_module._agent_loop_registry, "scalar_model_type_test", {"_target_": "unused"})

    worker = object.__new__(AgentLoopWorker)
    worker.config = OmegaConf.create({"data": {}})
    worker.llm_client = object()
    worker.tokenizer = _FakeTokenizer()
    worker.processor = None
    worker.hf_model_type = "qwen2_5_vl"
    worker.dataset_cls = RLHFDataset
    worker.tools = []

    async def passthrough_postprocess(output, validate, **kwargs):
        del validate, kwargs
        return output

    worker._agent_loop_postprocess = passthrough_postprocess
    result = await worker._run_agent_loop(
        {},
        {"step": 0, "sample_index": 0, "rollout_n": 0, "validate": False},
        agent_name="scalar_model_type_test",
    )

    assert result is expected_output
    assert captured_kwargs["hf_model_type"] == "qwen2_5_vl"
    assert isinstance(captured_kwargs["hf_model_type"], str)
    assert "hf_config" not in captured_kwargs


def _pad_1d(ids: list[int], *, length: int, pad_id: int = 0) -> list[int]:
    if len(ids) > length:
        return ids[:length]
    return ids + [pad_id] * (length - len(ids))


def _to_internal(
    *,
    output_prompt_ids: list[int],
    output_response_ids: list[int],
    output_response_mask: list[int],
    metrics: AgentLoopMetrics,
    extra_fields: dict[str, Any],
    num_turns: int,
    prompt_len: int,
    response_len: int,
) -> _InternalAgentLoopOutput:
    prompt_ids = _pad_1d(output_prompt_ids, length=prompt_len, pad_id=0)
    response_ids = _pad_1d(output_response_ids, length=response_len, pad_id=0)
    response_mask = _pad_1d(output_response_mask, length=response_len, pad_id=0)

    seq_len = prompt_len + response_len
    attention_mask = _pad_1d([1] * len(output_prompt_ids), length=prompt_len, pad_id=0) + _pad_1d(
        [1] * len(output_response_ids),
        length=response_len,
        pad_id=0,
    )
    input_ids = prompt_ids + response_ids
    position_ids = list(range(seq_len))

    def t(x: list[int]) -> torch.Tensor:
        return torch.tensor([x], dtype=torch.long)

    return _InternalAgentLoopOutput(
        prompt_ids=t(prompt_ids),
        response_ids=t(response_ids),
        response_mask=t(response_mask),
        attention_mask=t(attention_mask),
        input_ids=t(input_ids),
        position_ids=t(position_ids),
        response_logprobs=None,
        routed_experts=None,
        multi_modal_inputs=None,
        multi_modal_data=None,
        reward_score=None,
        num_turns=num_turns,
        metrics=metrics,
        extra_fields=extra_fields,
    )


@pytest.mark.asyncio
async def test_agent_loop_extra_fields_schema_stable_for_training_concat_on_cpu():
    # Minimal config surface used by the agent loops.
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {"prompt_length": 16, "response_length": 16, "multi_turn": {"tool_config_path": None}},
                # AgentLoopBase unconditionally builds the Continuous Token builder; without an
                # HF model type or multimodal processor it falls back to the default builder.
                "model": {"path": "dummy-model", "tokenizer_path": "dummy-model"},
            },
            "data": {
                "tool_config_path": None,
                "apply_chat_template_kwargs": {},
            },
        }
    )

    server_manager = _FakeServerManager()
    tokenizer = _FakeTokenizer()
    processor = None

    trainer_config = DictConfigWrap(config)
    data_config = DictConfigWrap(config.data)

    single_turn = SingleTurnAgentLoop(
        trainer_config=trainer_config,
        server_manager=server_manager,
        tokenizer=tokenizer,
        processor=processor,
        dataset_cls=RLHFDataset,
        data_config=data_config,
    )

    raw_prompt = [{"role": "user", "content": "hi"}]
    sampling_params: dict[str, Any] = {}

    out = await single_turn.run(sampling_params=sampling_params, raw_prompt=raw_prompt)

    # Agent loop outputs should always contain these fields with consistent types.
    assert out.extra_fields["turn_scores"] == []
    assert out.extra_fields["tool_rewards"] == []

    internal_a = _to_internal(
        output_prompt_ids=out.prompt_ids,
        output_response_ids=out.response_ids,
        output_response_mask=out.response_mask,
        metrics=out.metrics,
        extra_fields=out.extra_fields,
        num_turns=out.num_turns,
        prompt_len=len(out.prompt_ids),
        response_len=len(out.response_ids),
    )

    # Mimic two "worker chunks" and concatenate as in training.
    dummy_worker = type(
        "_DummyWorker",
        (),
        {"reward_loop_worker_handles": None, "distillation_enabled": False},
    )()
    merged = AgentLoopWorker._postprocess(
        dummy_worker,
        inputs=[internal_a],
        input_non_tensor_batch={
            "index": np.array([0], dtype=object),
            "agent_name": np.array(["single_turn_agent"], dtype=object),
        },
    )

    # Stable schema: present regardless of which loop produced a sample.
    stable_keys = (
        "turn_scores",
        "tool_rewards",
        "min_global_steps",
        "max_global_steps",
        "extras",
    )
    for key in stable_keys:
        assert key in merged.non_tensor_batch, f"missing key in merged batch: {key}"
        assert merged.non_tensor_batch[key].shape == (1,), (
            f"invalid shape for {key}: {merged.non_tensor_batch[key].shape}"
        )

    # And the list-typed fields are actually lists (not missing / scalar).
    assert merged.non_tensor_batch["turn_scores"][0] == []
    assert merged.non_tensor_batch["tool_rewards"][0] == []


@pytest.mark.asyncio
async def test_agent_loop_postprocess_accepts_read_only_routed_experts_on_cpu():
    class _DummyWorker:
        _compute_multi_modal_inputs = AgentLoopWorker._compute_multi_modal_inputs
        _compute_position_ids = AgentLoopWorker._compute_position_ids
        _get_mm_processor_kwargs = AgentLoopWorker._get_mm_processor_kwargs
        _compute_score = AgentLoopWorker._compute_score
        _compute_teacher_logprobs = AgentLoopWorker._compute_teacher_logprobs
        _pad_token_ids = AgentLoopWorker._pad_token_ids
        distillation_enabled = False

        def __init__(self):
            self.tokenizer = _FakeTokenizer()
            self.rollout_config = OmegaConf.create({"prompt_length": 4, "response_length": 4})
            self.processor = None
            self.mm_processor_kwargs = {}
            self.reward_loop_worker_handles = None

    routed_experts = np.arange(8, dtype=np.int64).reshape(4, 2, 1)
    routed_experts.setflags(write=False)
    assert not routed_experts.flags.writeable

    output = AgentLoopOutput(
        prompt_ids=[101, 102],
        response_ids=[11, 12],
        response_mask=[1, 1],
        routed_experts=routed_experts,
        metrics=AgentLoopMetrics(),
        extra_fields={},
    )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            message="The given NumPy array is not writable.*",
            category=UserWarning,
        )
        internal = await AgentLoopWorker._agent_loop_postprocess(
            _DummyWorker(),
            output,
            validate=False,
            raw_prompt=[{"role": "user", "content": "hi"}],
        )

    # Rollout is where routed_experts gets its int16 storage dtype, whatever dtype
    # the backend handed over.
    expected = torch.tensor(routed_experts.copy()).to(torch.int16).unsqueeze(0)
    assert internal.routed_experts is not None
    assert internal.routed_experts.dtype == torch.int16
    assert internal.routed_experts.shape == (1, 8, 2, 1)
    torch.testing.assert_close(internal.routed_experts[:, 2:6], expected)
    assert torch.count_nonzero(internal.routed_experts[:, :2]) == 0
    assert torch.count_nonzero(internal.routed_experts[:, 6:]) == 0


class _FakeTokenizerCustomPad:
    """A minimal tokenizer with a non-zero pad_token_id for testing."""

    pad_token_id = 42
    padding_side = "right"

    def pad(
        self,
        encoded_inputs: dict[str, list[int]],
        *,
        padding: str,
        max_length: int,
        return_tensors: str,
        return_attention_mask: bool,
    ) -> dict[str, torch.Tensor]:
        del padding, return_tensors
        input_ids = encoded_inputs["input_ids"]
        pad_len = max_length - len(input_ids)
        padded_ids = input_ids + [0] * pad_len
        attention_mask = [1] * len(input_ids) + [0] * pad_len
        output = {"input_ids": torch.tensor([padded_ids], dtype=torch.long)}
        if return_attention_mask:
            output["attention_mask"] = torch.tensor([attention_mask], dtype=torch.long)
        return output


@pytest.mark.asyncio
async def test_agent_loop_pad_token_ids_empty_with_non_zero_pad_id():
    """Regression test: empty token list uses tokenizer's pad_token_id (not hardcoded 0)."""
    worker = type(
        "_DummyWorker",
        (),
        {
            "_pad_token_ids": AgentLoopWorker._pad_token_ids,
            "tokenizer": _FakeTokenizerCustomPad(),
            "processor": None,
            "mm_processor_kwargs": {},
        },
    )()

    result = worker._pad_token_ids(
        tokens=[],
        max_length=8,
        padding_side="right",
        return_attention_mask=True,
    )

    # input_ids should use the tokenizer's pad_token_id (42), not 0
    expected_input_ids = torch.full((1, 8), 42, dtype=torch.long)
    torch.testing.assert_close(result["input_ids"], expected_input_ids)

    # attention_mask should be all zeros
    expected_attention_mask = torch.zeros((1, 8), dtype=torch.long)
    torch.testing.assert_close(result["attention_mask"], expected_attention_mask)


@pytest.mark.asyncio
async def test_agent_loop_compute_score_merges_extra_info_and_strips_training_tensors():
    """Verify _compute_score merges lightweight extra_fields into extra_info and strips large tensor payloads."""
    from types import SimpleNamespace

    from verl import DataProto
    from verl.experimental.reward_loop.reward_manager.dapo import DAPORewardManager as RewardLoopDAPORewardManager
    from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager as RewardLoopNaiveRewardManager

    captured_rpc: dict[str, DataProto] = {}

    class _FakeRemoteCall:
        async def remote(self, data: DataProto):
            captured_rpc["data"] = data
            return {"reward_score": 1.0, "reward_extra_info": {"acc": True}}

    class _Worker:
        _compute_multi_modal_inputs = AgentLoopWorker._compute_multi_modal_inputs
        _compute_position_ids = AgentLoopWorker._compute_position_ids
        processor = None
        reward_loop_worker_handles = [SimpleNamespace(compute_score=_FakeRemoteCall())]

        def _get_mm_processor_kwargs(self, audios):
            return {}

    output = AgentLoopOutput(
        prompt_ids=[101, 102],
        response_ids=[11, 12],
        response_mask=[1, 1],
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields={
            "session_tag": "ok",
            "global_steps": 7,
            "prompt_ids": [[102, 202], [0, 0]],
            "prompt_logprobs": [[-0.3, -1.7], [0.0, 0.0]],
            "response_topk_ids": np.array([[11, 13], [12, 14]], dtype=np.int32),
            "response_topk_log_probs": np.array([[-0.1, -2.0], [-0.2, -1.5]], dtype=np.float32),
            "response_support_complete": np.array([True, False], dtype=np.bool_),
            "kv_transfer_params": {"block_ids": [1, 2]},
        },
    )
    prompt_extra_info = {"index": 42, "split": "train"}
    await AgentLoopWorker._compute_score(
        _Worker(),
        [output],
        kwargs={"data_source": "math_dapo", "reward_model": {"ground_truth": "4"}, "extra_info": prompt_extra_info},
    )

    sent = captured_rpc["data"]
    assert "tool_extra_fields" not in sent.non_tensor_batch
    assert sent.batch["prompts"][0].tolist() == [101, 102]
    assert sent.non_tensor_batch["extra_info"][0] == {
        "index": 42,
        "split": "train",
        "session_tag": "ok",
        "global_steps": 7,
    }
    assert prompt_extra_info == {"index": 42, "split": "train"}
    assert output.as_dict()["rollout_topk_ids"].shape == (4, 2)

    # All reward-loop managers read dynamic extra_fields directly from extra_info without tool_extra_fields glue.
    cfg = OmegaConf.create({"reward": {"reward_kwargs": {}}})
    tok = SimpleNamespace(eos_token="</s>", decode=lambda ids, skip_special_tokens=True: "4")

    def score_fn(data_source, solution_str, ground_truth, extra_info=None, **kw):
        return 1.0 if extra_info.get("session_tag") == "ok" and extra_info.get("index") == 42 else 0.0

    for manager_cls in (RewardLoopNaiveRewardManager, RewardLoopDAPORewardManager):
        manager = manager_cls(config=cfg, tokenizer=tok, compute_score=score_fn)
        res = await manager.run_single(sent)
        assert res["reward_score"] == 1.0


@pytest.mark.asyncio
async def test_reward_manager_extra_input_fields_opts_in_heavy_trajectory_data():
    """Verify RewardManagerBase.extra_input_fields forwards requested heavy fields and rejects system keys."""
    from types import SimpleNamespace

    from verl import DataProto
    from verl.experimental.reward_loop.reward_manager.base import resolve_extra_input_fields
    from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager as RewardLoopNaiveRewardManager

    class _LogprobTopkRewardManager(RewardLoopNaiveRewardManager):
        extra_input_fields = (
            "prompt_ids",
            "prompt_logprobs",
            "response_logprobs",
            "response_topk_ids",
            "response_topk_log_probs",
        )

    class _InvalidSystemFieldRewardManager(RewardLoopNaiveRewardManager):
        extra_input_fields = ("kv_transfer_params",)

    class _InvalidTeacherFieldRewardManager(RewardLoopNaiveRewardManager):
        extra_input_fields = ("teacher_logprobs",)

    cfg = OmegaConf.create({"reward": {"reward_kwargs": {}}})
    with pytest.raises(ValueError, match="unsupported extra_input_fields"):
        _InvalidSystemFieldRewardManager.get_extra_input_fields(cfg)
    with pytest.raises(ValueError, match="unsupported extra_input_fields"):
        _InvalidTeacherFieldRewardManager.get_extra_input_fields(cfg)

    requested = resolve_extra_input_fields(_LogprobTopkRewardManager, cfg)
    assert requested == frozenset(
        {"prompt_ids", "prompt_logprobs", "response_logprobs", "response_topk_ids", "response_topk_log_probs"}
    )

    captured_rpc: dict[str, DataProto] = {}

    class _FakeRemoteCall:
        async def remote(self, data: DataProto):
            captured_rpc["data"] = data
            return {"reward_score": 0.5, "reward_extra_info": {}}

    class _Worker:
        _compute_multi_modal_inputs = AgentLoopWorker._compute_multi_modal_inputs
        _compute_position_ids = AgentLoopWorker._compute_position_ids
        processor = None
        reward_loop_worker_handles = [SimpleNamespace(compute_score=_FakeRemoteCall())]
        reward_extra_input_fields = requested

        def _get_mm_processor_kwargs(self, audios):
            return {}

    prompt_topk_ids = [[102, 202], [0, 0]]
    prompt_topk_lps = [[-0.3, -1.7], [0.0, 0.0]]
    topk_ids = np.array([[11, 13], [12, 14]], dtype=np.int32)
    topk_lps = np.array([[-0.1, -2.0], [-0.2, -1.5]], dtype=np.float32)
    output_with_prompt_logprobs = AgentLoopOutput(
        prompt_ids=[101, 102],
        response_ids=[11, 12],
        response_mask=[1, 1],
        response_logprobs=[-0.1, -0.2],
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields={
            "session_tag": "ok",
            "prompt_ids": prompt_topk_ids,
            "prompt_logprobs": prompt_topk_lps,
            "response_topk_ids": topk_ids,
            "response_topk_log_probs": topk_lps,
            "response_support_complete": np.array([True, False], dtype=np.bool_),
            "kv_transfer_params": {"block_ids": [1, 2]},
        },
    )
    await AgentLoopWorker._compute_score(
        _Worker(),
        [output_with_prompt_logprobs],
        kwargs={"data_source": "math_dapo", "reward_model": {"ground_truth": "4"}, "extra_info": {"index": 7}},
    )

    sent_extra = captured_rpc["data"].non_tensor_batch["extra_info"][0]
    assert sent_extra["session_tag"] == "ok"
    assert sent_extra["prompt_ids"] == prompt_topk_ids
    assert sent_extra["prompt_logprobs"] == prompt_topk_lps
    assert sent_extra["response_logprobs"] == [-0.1, -0.2]
    assert np.array_equal(sent_extra["response_topk_ids"], topk_ids)
    assert np.array_equal(sent_extra["response_topk_log_probs"], topk_lps)
    # Unrequested heavy fields and system transport handles remain excluded.
    assert "response_support_complete" not in sent_extra
    assert "kv_transfer_params" not in sent_extra
    assert output_with_prompt_logprobs.as_dict()["rollout_topk_ids"].shape == (4, 2)

    # When extract_prompt_logprobs was not enabled, 1-D AgentLoopOutput.prompt_ids must NOT be
    # synthesized into extra_info["prompt_ids"]; 1-D prompt IDs remain in data.batch["prompts"].
    output_without_prompt_logprobs = AgentLoopOutput(
        prompt_ids=[101, 102],
        response_ids=[11, 12],
        response_mask=[1, 1],
        response_logprobs=[-0.1, -0.2],
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields={"session_tag": "no_prompt_lps"},
    )
    await AgentLoopWorker._compute_score(
        _Worker(),
        [output_without_prompt_logprobs],
        kwargs={"data_source": "math_dapo", "reward_model": {"ground_truth": "4"}, "extra_info": {"index": 8}},
    )
    sent_without_prompt_lps = captured_rpc["data"]
    assert sent_without_prompt_lps.batch["prompts"][0].tolist() == [101, 102]
    assert "prompt_ids" not in sent_without_prompt_lps.non_tensor_batch["extra_info"][0]
    assert "prompt_logprobs" not in sent_without_prompt_lps.non_tensor_batch["extra_info"][0]


def test_resolve_extra_input_fields_validates_overrides_and_rejects_bare_strings():
    """Verify resolve_extra_input_fields rejects bare str/bytes and validates custom overrides without super()."""
    from verl.experimental.reward_loop.reward_manager.base import resolve_extra_input_fields
    from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager as RewardLoopNaiveRewardManager

    cfg = OmegaConf.create({})

    class _BareStrAttrManager(RewardLoopNaiveRewardManager):
        extra_input_fields = "response_logprobs"  # type: ignore[assignment]

    class _BareBytesAttrManager(RewardLoopNaiveRewardManager):
        extra_input_fields = b"response_logprobs"  # type: ignore[assignment]

    class _BareStrOverrideManager(RewardLoopNaiveRewardManager):
        @classmethod
        def get_extra_input_fields(cls, config):
            del config
            return "response_logprobs"  # type: ignore[return-value]

    class _UnsupportedOverrideManager(RewardLoopNaiveRewardManager):
        @classmethod
        def get_extra_input_fields(cls, config):
            del config
            return frozenset({"kv_transfer_params"})

    class _CustomSequenceOverrideManager(RewardLoopNaiveRewardManager):
        @classmethod
        def get_extra_input_fields(cls, config):
            del config
            return ["prompt_ids", "prompt_logprobs"]  # type: ignore[return-value]

    for bad_cls in (_BareStrAttrManager, _BareBytesAttrManager):
        with pytest.raises(TypeError, match="collection of field-name strings"):
            bad_cls.get_extra_input_fields(cfg)
        with pytest.raises(TypeError, match="collection of field-name strings"):
            resolve_extra_input_fields(bad_cls, cfg)

    with pytest.raises(TypeError, match="collection of field-name strings"):
        resolve_extra_input_fields(_BareStrOverrideManager, cfg)

    with pytest.raises(ValueError, match="unsupported extra_input_fields"):
        resolve_extra_input_fields(_UnsupportedOverrideManager, cfg)

    assert resolve_extra_input_fields(_CustomSequenceOverrideManager, cfg) == frozenset(
        {"prompt_ids", "prompt_logprobs"}
    )


def test_custom_registered_reward_manager_resolved_from_custom_reward_fn_path(tmp_path, monkeypatch):
    """Verify @register custom RewardManagerBase in custom_reward_function.path resolves across actors."""
    from types import SimpleNamespace

    import verl.trainer.ppo.reward as reward_module
    from verl.experimental.reward_loop.reward_manager.registry import REWARD_MANAGER
    from verl.trainer.ppo.reward import load_reward_manager, resolve_reward_manager_cls

    custom_name = "tmp_custom_extra_input_rm"
    custom_file = tmp_path / "custom_rm_module.py"
    custom_file.write_text(
        "from verl.experimental.reward_loop.reward_manager import register\n"
        "from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager\n\n"
        f"@register({custom_name!r})\n"
        "class TmpCustomRewardManager(NaiveRewardManager):\n"
        "    extra_input_fields = ('prompt_ids', 'prompt_logprobs', 'response_logprobs')\n\n"
        "def compute_score(data_source, solution_str, ground_truth, extra_info=None):\n"
        "    return 1.0\n",
        encoding="utf-8",
    )

    rollout_ns = SimpleNamespace(
        multi_turn=SimpleNamespace(
            tool_config_path=None,
            function_tool_path=None,
            tokenization_sanity_check_mode="disable",
            enable=False,
        ),
        agent=SimpleNamespace(agent_loop_config_path=None, default_agent_loop="single_turn_agent"),
        trace=OmegaConf.create({"project_name": "p", "experiment_name": "e", "backend": None, "token2text": False}),
    )
    model_ns = SimpleNamespace(
        tokenizer=_FakeTokenizer(),
        processor=None,
        hf_config=SimpleNamespace(model_type="qwen2"),
        generation_config=None,
        get=lambda key, default=None: default,
    )
    config = OmegaConf.create(
        {
            "reward": {
                "reward_kwargs": {},
                "reward_manager": {"source": "register", "name": custom_name, "module": {"path": None, "name": None}},
                "custom_reward_function": {"path": str(custom_file), "name": "compute_score"},
            },
            "actor_rollout_ref": {"rollout": {}, "model": {}},
            "data": {},
            "distillation": None,
        }
    )

    saved_registry = dict(REWARD_MANAGER)
    saved_cache = dict(reward_module._CUSTOM_REWARD_MODULE_CACHE)
    try:
        REWARD_MANAGER.pop(custom_name, None)
        assert custom_name not in REWARD_MANAGER

        resolved_cls = resolve_reward_manager_cls(config)
        assert resolved_cls.__name__ == "TmpCustomRewardManager"
        assert custom_name in REWARD_MANAGER

        # Simulate a fresh AgentLoopWorker Ray actor process where custom_file has not been imported yet.
        REWARD_MANAGER.pop(custom_name, None)
        reward_module._CUSTOM_REWARD_MODULE_CACHE.clear()
        monkeypatch.setattr(
            agent_loop_module,
            "omega_conf_to_dataclass",
            lambda cfg: rollout_ns if cfg is config.actor_rollout_ref.rollout else model_ns,
        )
        worker = AgentLoopWorker(
            config=config,
            llm_client=SimpleNamespace(),
            reward_loop_worker_handles=[SimpleNamespace()],
        )
        assert worker.reward_extra_input_fields == frozenset({"prompt_ids", "prompt_logprobs", "response_logprobs"})

        # Subsequent load_reward_manager in the same process must not fail with duplicate @register.
        manager = load_reward_manager(
            config,
            tokenizer=SimpleNamespace(eos_token="</s>", decode=lambda ids, skip_special_tokens=True: ""),
        )
        assert isinstance(manager, REWARD_MANAGER[custom_name])
    finally:
        REWARD_MANAGER.clear()
        REWARD_MANAGER.update(saved_registry)
        reward_module._CUSTOM_REWARD_MODULE_CACHE.clear()
        reward_module._CUSTOM_REWARD_MODULE_CACHE.update(saved_cache)


def test_reward_loop_manager_warns_when_extra_input_fields_used_in_colocated_rm_mode(monkeypatch, caplog):
    """Verify RewardLoopManager warns when extra_input_fields is non-empty in colocated RM mode."""
    import logging
    from types import SimpleNamespace

    import verl.experimental.reward_loop.reward_loop as reward_loop_module
    from verl.experimental.reward_loop.reward_loop import RewardLoopManager
    from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager as RewardLoopNaiveRewardManager
    from verl.experimental.reward_loop.reward_manager.registry import REWARD_MANAGER

    class _ExtraFieldsRM(RewardLoopNaiveRewardManager):
        extra_input_fields = ("response_logprobs",)

    class _FakeRewardModelManager:
        def __init__(self, rm_cfg, rm_resource_pool):
            del rm_cfg, rm_resource_pool

        def get_router_address(self):
            return "127.0.0.1:8000"

    monkeypatch.setattr(reward_loop_module, "RewardModelManager", _FakeRewardModelManager)
    monkeypatch.setattr(reward_loop_module.ray, "remote", lambda cls: SimpleNamespace())
    monkeypatch.setattr(
        RewardLoopManager, "_init_reward_loop_workers", lambda self: setattr(self, "reward_loop_workers", [])
    )

    reg_name = "_tmp_colocated_warn_rm"
    saved_registry = dict(REWARD_MANAGER)
    try:
        REWARD_MANAGER[reg_name] = _ExtraFieldsRM
        colocated_cfg = OmegaConf.create(
            {
                "reward": {
                    "reward_manager": {"source": "register", "name": reg_name},
                    "custom_reward_function": {"path": None, "name": "compute_score"},
                    "reward_model": {
                        "enable": True,
                        "enable_resource_pool": False,
                        "rollout": {"full_determinism": False, "max_num_seqs": 16},
                    },
                }
            }
        )
        with caplog.at_level(logging.WARNING, logger=reward_loop_module.logger.name):
            colocated_mgr = RewardLoopManager(colocated_cfg)
        assert colocated_mgr.extra_input_fields == frozenset({"response_logprobs"})
        assert colocated_mgr.reward_loop_worker_handles is None
        assert any("colocated reward-model mode" in rec.message for rec in caplog.records)

        caplog.clear()
        standalone_cfg = OmegaConf.merge(
            colocated_cfg,
            {"reward": {"reward_model": {"enable_resource_pool": True}}},
        )
        with caplog.at_level(logging.WARNING, logger=reward_loop_module.logger.name):
            standalone_mgr = RewardLoopManager(standalone_cfg)
        assert standalone_mgr.extra_input_fields == frozenset({"response_logprobs"})
        assert standalone_mgr.reward_loop_worker_handles == []
        assert not any("colocated reward-model mode" in rec.message for rec in caplog.records)
    finally:
        REWARD_MANAGER.clear()
        REWARD_MANAGER.update(saved_registry)


@pytest.mark.asyncio
async def test_agent_loop_postprocess_does_not_duplicate_raw_prompt_into_reward_extra_info():
    """Verify _agent_loop_postprocess attaches extra_fields['raw_prompt'] after _compute_score."""
    from types import SimpleNamespace

    from verl import DataProto

    captured_rpc: dict[str, DataProto] = {}

    class _FakeRemoteCall:
        async def remote(self, data: DataProto):
            captured_rpc["data"] = data
            return {"reward_score": 1.0, "reward_extra_info": {}}

    class _DummyWorker:
        _compute_multi_modal_inputs = AgentLoopWorker._compute_multi_modal_inputs
        _compute_position_ids = AgentLoopWorker._compute_position_ids
        _get_mm_processor_kwargs = AgentLoopWorker._get_mm_processor_kwargs
        _compute_score = AgentLoopWorker._compute_score
        _compute_teacher_logprobs = AgentLoopWorker._compute_teacher_logprobs
        _pad_token_ids = AgentLoopWorker._pad_token_ids
        distillation_enabled = False

        def __init__(self):
            self.tokenizer = _FakeTokenizer()
            self.rollout_config = OmegaConf.create({"prompt_length": 4, "response_length": 4})
            self.processor = None
            self.mm_processor_kwargs = {}
            self.reward_loop_worker_handles = [SimpleNamespace(compute_score=_FakeRemoteCall())]
            self.reward_extra_input_fields = frozenset()

    raw_prompt = [
        {
            "role": "user",
            "content": [{"type": "image", "image": "<embedded-pil-image>"}, {"type": "text", "text": "describe"}],
        }
    ]
    output = AgentLoopOutput(
        prompt_ids=[101, 102],
        response_ids=[11, 12],
        response_mask=[1, 1],
        metrics=AgentLoopMetrics(),
        extra_fields={"session_tag": "vlm"},
    )
    internal = await AgentLoopWorker._agent_loop_postprocess(
        _DummyWorker(),
        output,
        validate=False,
        raw_prompt=raw_prompt,
        extra_info={"index": 9},
    )

    sent = captured_rpc["data"]
    assert "raw_prompt" not in sent.non_tensor_batch["extra_info"][0]
    assert sent.non_tensor_batch["extra_info"][0] == {"index": 9, "session_tag": "vlm"}
    assert "raw_prompt" in sent.non_tensor_batch
    assert internal.extra_fields["raw_prompt"] == raw_prompt


def test_custom_reward_fn_rejects_null_name_and_legacy_migration_preserves_default(tmp_path):
    """Verify path-only custom_reward_function fails fast on null name while legacy migration keeps compute_score."""
    from types import SimpleNamespace

    import verl.trainer.ppo.reward as reward_module
    from verl.experimental.reward_loop.reward_loop import migrate_legacy_reward_impl
    from verl.experimental.reward_loop.reward_manager.registry import REWARD_MANAGER
    from verl.trainer.ppo.reward import get_custom_reward_fn, load_reward_manager, resolve_reward_manager_cls

    scorer_file = tmp_path / "custom_scorer.py"
    scorer_file.write_text(
        "def compute_score(data_source, solution_str, ground_truth, extra_info=None):\n    return 42.0\n",
        encoding="utf-8",
    )
    tok = SimpleNamespace(eos_token="</s>", decode=lambda ids, skip_special_tokens=True: "#### 0")

    # 1. Explicit null name with a built-in manager must raise ValueError instead of falling back to built-in scorer.
    null_name_cfg = OmegaConf.create(
        {
            "reward": {
                "reward_kwargs": {},
                "reward_manager": {"source": "register", "name": "naive"},
                "custom_reward_function": {"path": str(scorer_file), "name": None},
            }
        }
    )
    with pytest.raises(ValueError, match="custom_reward_function.name must not be null"):
        get_custom_reward_fn(null_name_cfg)
    with pytest.raises(ValueError, match="custom_reward_function.name must not be null"):
        load_reward_manager(null_name_cfg, tokenizer=tok)

    # 2. Legacy config migration with path-only override (legacy_reward_impl.yaml defaults name=None)
    # must preserve reward.yaml's default name="compute_score".
    legacy_cfg = OmegaConf.create(
        {
            "custom_reward_function": {"path": str(scorer_file), "name": None},
            "reward_model": {
                "num_workers": None,
                "reward_manager": None,
                "reward_loop_source": None,
                "reward_loop_module_path": None,
                "reward_loop_class_name": None,
                "enable": None,
                "enable_resource_pool": None,
                "n_gpus_per_node": None,
                "nnodes": None,
                "model": {"path": None},
                "rollout": {},
            },
            "sandbox_fusion": {"url": None, "max_concurrent": None, "memory_limit_mb": None},
            "reward": {
                "num_workers": 8,
                "reward_kwargs": {},
                "reward_manager": {"source": "register", "name": "naive", "module": {"path": None, "name": None}},
                "custom_reward_function": {"path": None, "name": "compute_score"},
                "reward_model": {"enable": False, "rollout": {}},
                "sandbox_fusion": {"url": None, "max_concurrent": 64, "memory_limit_mb": 1024},
            },
        }
    )
    migrated = migrate_legacy_reward_impl(legacy_cfg)
    assert migrated.reward.custom_reward_function.path == str(scorer_file)
    assert migrated.reward.custom_reward_function.name == "compute_score"
    migrated_fn = get_custom_reward_fn(migrated)
    assert migrated_fn is not None
    assert migrated_fn("openai/gsm8k", "#### 0", "999") == 42.0

    # 3. A custom @register manager module without a standalone compute_score function may explicitly set name=None.
    custom_mgr_name = "tmp_manager_only_custom_rm"
    mgr_only_file = tmp_path / "custom_mgr_only.py"
    mgr_only_file.write_text(
        "from verl.experimental.reward_loop.reward_manager import register\n"
        "from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase\n\n"
        f"@register({custom_mgr_name!r})\n"
        "class TmpManagerOnlyRM(RewardManagerBase):\n"
        "    async def run_single(self, data):\n"
        "        return {'reward_score': 7.0, 'reward_extra_info': {}}\n",
        encoding="utf-8",
    )
    mgr_only_cfg = OmegaConf.create(
        {
            "reward": {
                "reward_kwargs": {},
                "reward_manager": {"source": "register", "name": custom_mgr_name},
                "custom_reward_function": {"path": str(mgr_only_file), "name": None},
            }
        }
    )
    saved_registry = dict(REWARD_MANAGER)
    saved_cache = dict(reward_module._CUSTOM_REWARD_MODULE_CACHE)
    try:
        REWARD_MANAGER.pop(custom_mgr_name, None)
        resolved_cls = resolve_reward_manager_cls(mgr_only_cfg)
        assert resolved_cls.__name__ == "TmpManagerOnlyRM"
        assert get_custom_reward_fn(mgr_only_cfg) is None
        loaded_mgr = load_reward_manager(mgr_only_cfg, tokenizer=tok)
        assert isinstance(loaded_mgr, resolved_cls)
    finally:
        REWARD_MANAGER.clear()
        REWARD_MANAGER.update(saved_registry)
        reward_module._CUSTOM_REWARD_MODULE_CACHE.clear()
        reward_module._CUSTOM_REWARD_MODULE_CACHE.update(saved_cache)


@pytest.mark.asyncio
async def test_streaming_reward_managers_reattach_raw_prompt_and_ignore_stale_tool_extra_fields(monkeypatch):
    """Verify naive/remote/rate_limited callbacks receive extra_info['raw_prompt'] and drop stale tool_extra_fields."""
    from types import SimpleNamespace

    import verl.experimental.reward_loop.reward_manager.remote as remote_rm_module
    from verl import DataProto
    from verl.experimental.reward_loop.reward_manager.limited import RateLimitedRewardManager
    from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager as RewardLoopNaiveRewardManager
    from verl.experimental.reward_loop.reward_manager.remote import RemoteRewardManager

    captured_rpc: dict[str, DataProto] = {}

    class _FakeRemoteCall:
        async def remote(self, data: DataProto):
            captured_rpc["data"] = data
            return {"reward_score": 1.0, "reward_extra_info": {}}

    class _DummyWorker:
        _compute_multi_modal_inputs = AgentLoopWorker._compute_multi_modal_inputs
        _compute_position_ids = AgentLoopWorker._compute_position_ids
        _get_mm_processor_kwargs = AgentLoopWorker._get_mm_processor_kwargs
        _compute_score = AgentLoopWorker._compute_score
        _compute_teacher_logprobs = AgentLoopWorker._compute_teacher_logprobs
        _pad_token_ids = AgentLoopWorker._pad_token_ids
        distillation_enabled = False

        def __init__(self):
            self.tokenizer = _FakeTokenizer()
            self.rollout_config = OmegaConf.create({"prompt_length": 4, "response_length": 4})
            self.processor = None
            self.mm_processor_kwargs = {}
            self.reward_loop_worker_handles = [SimpleNamespace(compute_score=_FakeRemoteCall())]
            self.reward_extra_input_fields = frozenset()

    raw_prompt = [
        {"role": "system", "content": "be concise"},
        {"role": "user", "content": "2 + 2?"},
    ]
    output = AgentLoopOutput(
        prompt_ids=[101, 102],
        response_ids=[11, 12],
        response_mask=[1, 1],
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields={
            "session_tag": "fresh",
            "kv_transfer_params": {"block_ids": [1, 2]},
        },
    )
    await AgentLoopWorker._agent_loop_postprocess(
        _DummyWorker(),
        output,
        validate=False,
        data_source="math_dapo",
        reward_model={"ground_truth": "4"},
        raw_prompt=raw_prompt,
        extra_info={"index": 12},
        tool_extra_fields={"session_tag": "stale", "kv_transfer_params": {"leaked": True}},
    )

    sent = captured_rpc["data"]
    assert "tool_extra_fields" not in sent.non_tensor_batch
    assert "raw_prompt" not in sent.non_tensor_batch["extra_info"][0]
    assert "raw_prompt" in sent.non_tensor_batch

    seen_callbacks: list[dict] = []

    def score_fn(data_source, solution_str, ground_truth, extra_info=None, **kw):
        del data_source, solution_str, ground_truth, kw
        assert extra_info is not None
        seen_callbacks.append(dict(extra_info))
        return 1.0

    tok = SimpleNamespace(eos_token="</s>", decode=lambda ids, skip_special_tokens=True: "4")
    cfg = OmegaConf.create({"reward": {"num_workers": 1, "reward_kwargs": {}}})

    naive_mgr = RewardLoopNaiveRewardManager(config=cfg, tokenizer=tok, compute_score=score_fn)
    assert (await naive_mgr.run_single(sent))["reward_score"] == 1.0

    limited_mgr = RateLimitedRewardManager(config=cfg, tokenizer=tok, compute_score=score_fn)
    assert (await limited_mgr.run_single(sent))["reward_score"] == 1.0

    class _FakeRemoteComputeScore:
        def __init__(self, fn):
            self._fn = fn

        async def remote(self, **kwargs):
            return self._fn(**kwargs)

    class _FakeRewardComputeWorker:
        @staticmethod
        def options(**_kwargs):
            return SimpleNamespace(remote=lambda fn: SimpleNamespace(compute_score=_FakeRemoteComputeScore(fn)))

    monkeypatch.setattr(remote_rm_module, "RewardComputeWorker", _FakeRewardComputeWorker)
    monkeypatch.setattr(
        remote_rm_module.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_node_id=lambda: "1" * 56),
    )
    remote_mgr = RemoteRewardManager(config=cfg, tokenizer=tok, compute_score=score_fn)
    assert (await remote_mgr.run_single(sent))["reward_score"] == 1.0

    assert len(seen_callbacks) == 3
    for cb_extra in seen_callbacks:
        assert isinstance(cb_extra["raw_prompt"], list)
        assert cb_extra["raw_prompt"] == raw_prompt
        assert cb_extra["session_tag"] == "fresh"
        assert "kv_transfer_params" not in cb_extra
    # In-place non_tensor_batch["extra_info"] remains unmutated.
    assert "raw_prompt" not in sent.non_tensor_batch["extra_info"][0]


@pytest.mark.asyncio
async def test_controller_propagates_reward_extra_input_fields_without_worker_reward_import(monkeypatch):
    """Verify AgentLoopManager / AgentLoopWorker skip reward module import when reward_extra_input_fields is passed."""
    from types import SimpleNamespace

    import verl.trainer.ppo.reward as reward_module
    from verl.experimental.agent_loop.agent_loop import AgentLoopManager

    def _forbid_resolve(_cfg):
        raise AssertionError("Rollout worker/manager should not import reward module when fields are pre-resolved")

    monkeypatch.setattr(reward_module, "resolve_reward_manager_cls", _forbid_resolve)

    rollout_ns = SimpleNamespace(
        multi_turn=SimpleNamespace(
            tool_config_path=None,
            function_tool_path=None,
            tokenization_sanity_check_mode="disable",
            enable=False,
        ),
        agent=SimpleNamespace(agent_loop_config_path=None, default_agent_loop="single_turn_agent", num_workers=2),
        trace=OmegaConf.create({"project_name": "p", "experiment_name": "e", "backend": None, "token2text": False}),
    )
    model_ns = SimpleNamespace(
        tokenizer=_FakeTokenizer(),
        processor=None,
        hf_config=SimpleNamespace(model_type="qwen2"),
        generation_config=None,
        get=lambda key, default=None: default,
    )
    config = OmegaConf.create(
        {
            "reward": {
                "reward_manager": {
                    "source": "importlib",
                    "name": "TrainerOnlyRewardManager",
                    "module": {"path": "/nonexistent/trainer_only_rm.py", "name": None},
                }
            },
            "actor_rollout_ref": {"rollout": {"agent": {"num_workers": 2}}, "model": {}},
            "data": {},
            "distillation": None,
        }
    )
    monkeypatch.setattr(
        agent_loop_module,
        "omega_conf_to_dataclass",
        lambda cfg: rollout_ns if cfg is config.actor_rollout_ref.rollout else model_ns,
    )

    spawned_workers: list[tuple[tuple, dict]] = []

    class _FakeRemoteWorkerCls:
        @staticmethod
        def options(**_opts):
            def _remote(*args, **kwargs):
                spawned_workers.append((args, kwargs))
                return AgentLoopWorker(*args, **kwargs)

            return SimpleNamespace(remote=_remote)

    monkeypatch.setattr(
        agent_loop_module.ray,
        "nodes",
        lambda: [{"NodeID": "1" * 56, "Alive": True, "Resources": {"CPU": 4}}],
    )
    monkeypatch.setattr(agent_loop_module.ray, "remote", lambda _cls: _FakeRemoteWorkerCls)

    for fields in (frozenset(), frozenset({"response_logprobs", "prompt_logprobs"})):
        spawned_workers.clear()
        mgr = AgentLoopManager(
            config=config,
            llm_client=SimpleNamespace(),
            reward_loop_worker_handles=[SimpleNamespace()],
            reward_extra_input_fields=fields,
        )
        await mgr._init_agent_loop_workers()
        assert mgr.reward_extra_input_fields == fields
        assert len(spawned_workers) == 2
        for (_, kwargs), worker in zip(spawned_workers, mgr.agent_loop_workers, strict=True):
            assert kwargs["reward_extra_input_fields"] == fields
            assert worker.reward_extra_input_fields == fields


@pytest.mark.asyncio
async def test_fully_async_llm_server_client_preserves_initial_prompt_logprobs_across_resume(monkeypatch):
    """Verify FullyAsyncLLMServerClient keeps initial prefill prompt_ids/prompt_logprobs and strips resume param."""
    import asyncio
    from types import SimpleNamespace

    from verl.workers.rollout import llm_server
    from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient
    from verl.workers.rollout.replica import TokenOutput

    real_sleep = asyncio.sleep

    async def _no_wait(_delay, *args, **kwargs):
        return await real_sleep(0, *args, **kwargs)

    monkeypatch.setattr(llm_server.asyncio, "sleep", _no_wait)

    initial_prompt_topk_ids = [[2, 20], [3, 30], [0, 0]]
    initial_prompt_topk_lps = [[-0.1, -2.0], [-0.2, -1.5], [0.0, 0.0]]

    # Case 1: Aborted mid-decode on attempt 1, then resumed on attempt 2.
    seen_calls: list[tuple[list[int], dict]] = []
    segments = iter(
        [
            TokenOutput(
                token_ids=[101, 102],
                log_probs=[-0.5, -0.6],
                stop_reason="aborted",
                extra_fields={
                    "global_steps": 3,
                    "prompt_ids": initial_prompt_topk_ids,
                    "prompt_logprobs": initial_prompt_topk_lps,
                },
            ),
            TokenOutput(
                token_ids=[103],
                log_probs=[-0.7],
                stop_reason="completed",
                extra_fields={
                    "global_steps": 4,
                    # Even if a server returned prompt fields on resume, they must not overwrite the initial prefill.
                    "prompt_ids": [[999, 999]],
                    "prompt_logprobs": [[-9.9, -9.9]],
                },
            ),
        ]
    )

    async def _fake_generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        del self, request_id, kwargs
        seen_calls.append((list(prompt_ids), dict(sampling_params)))
        # Simulate SGLang popping prompt_logprobs in-place from its copy of sampling_params.
        sampling_params.pop("prompt_logprobs", None)
        return next(segments)

    monkeypatch.setattr(llm_server.LLMServerClient, "generate", _fake_generate)

    client = FullyAsyncLLMServerClient(config=SimpleNamespace(), load_balancer_handle=None)
    caller_params = {"temperature": 1.0, "prompt_logprobs": 2}
    resumed_out = await client.generate(
        request_id="req-resume",
        prompt_ids=[1, 2, 3],
        sampling_params=caller_params,
    )

    assert caller_params == {"temperature": 1.0, "prompt_logprobs": 2}
    assert seen_calls == [
        ([1, 2, 3], {"temperature": 1.0, "prompt_logprobs": 2}),
        ([1, 2, 3, 101, 102], {"temperature": 1.0}),
    ]
    assert resumed_out.token_ids == [101, 102, 103]
    assert resumed_out.extra_fields["prompt_ids"] == initial_prompt_topk_ids
    assert resumed_out.extra_fields["prompt_logprobs"] == initial_prompt_topk_lps

    agent_output = AgentLoopOutput(
        prompt_ids=[1, 2, 3],
        response_ids=resumed_out.token_ids,
        response_mask=[1, 1, 1],
        response_logprobs=resumed_out.log_probs,
        metrics=AgentLoopMetrics(),
        extra_fields=dict(resumed_out.extra_fields),
    )
    extracted = agent_loop_module._extract_reward_extra_fields(
        agent_output,
        extra_input_fields=("prompt_ids", "prompt_logprobs"),
    )
    assert extracted["prompt_ids"] == initial_prompt_topk_ids
    assert extracted["prompt_logprobs"] == initial_prompt_topk_lps

    # Case 2: Aborted before prefill finishes (token_ids=[] and no prompt_logprobs yet), then retried.
    seen_calls.clear()
    segments = iter(
        [
            TokenOutput(
                token_ids=[],
                log_probs=None,
                stop_reason="aborted",
                extra_fields={"global_steps": 5},
            ),
            TokenOutput(
                token_ids=[201],
                log_probs=[-0.3],
                stop_reason="completed",
                extra_fields={
                    "global_steps": 6,
                    "prompt_ids": initial_prompt_topk_ids,
                    "prompt_logprobs": initial_prompt_topk_lps,
                },
            ),
        ]
    )
    retried_out = await client.generate(
        request_id="req-pre-prefill-abort",
        prompt_ids=[1, 2, 3],
        sampling_params=caller_params,
    )
    assert seen_calls == [
        ([1, 2, 3], {"temperature": 1.0, "prompt_logprobs": 2}),
        ([1, 2, 3], {"temperature": 1.0, "prompt_logprobs": 2}),
    ]
    assert retried_out.token_ids == [201]
    assert retried_out.extra_fields["prompt_ids"] == initial_prompt_topk_ids
    assert retried_out.extra_fields["prompt_logprobs"] == initial_prompt_topk_lps
