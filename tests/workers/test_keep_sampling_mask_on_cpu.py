# Copyright 2026 Individual Contributor: Xiaoyuan Wang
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
"""rollout.keep_sampling_mask: config checks, rollout plumbing and the FSDP engine's support-normalized log-probs."""

import asyncio
import types
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_rejection_mask
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.workers.config.disaggregation import DisaggregationConfig
from verl.workers.config.engine import FSDPEngineConfig
from verl.workers.config.rollout import RolloutConfig, SamplingConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.rollout.replica import TokenOutput

# Field names are spelled out so that this file runs, and fails, on a verl without the feature.
SUPPORT_IDS, SUPPORT_SIZES = "sampling_support_ids", "sampling_support_sizes"
ROLLOUT_IDS, ROLLOUT_SIZES = "rollout_support_ids", "rollout_support_sizes"


# --- configuration ---


def _rollout(**kwargs):
    config = dict(name="vllm", keep_sampling_mask=True, top_k=20, val_kwargs=SamplingConfig(temperature=0, top_k=-1))
    return RolloutConfig(**{**config, **kwargs})


@pytest.mark.parametrize(
    "kwargs",
    [{}, dict(top_p=0.8, top_k=1024), dict(val_kwargs=SamplingConfig(temperature=0.6, top_k=20))],
)
def test_rollout_config_accepts_vllm_with_a_top_k_cap(kwargs):
    assert _rollout(**kwargs).keep_sampling_mask


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(name="sglang"), "vLLM rollout only"),
        (dict(logprobs_mode="raw_logprobs"), "processed_logprobs"),
        (dict(temperature=0), "temperature > 0"),
        (dict(top_p=0.8, top_k=-1), "rollout.top_k > 0"),
        (dict(val_kwargs=SamplingConfig(temperature=0.6, top_k=-1)), "val_kwargs.top_k > 0"),
        (dict(disaggregation=DisaggregationConfig(enabled=True)), "PD disaggregation"),
    ],
)
def test_rollout_config_rejects_what_vllm_cannot_record(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _rollout(**kwargs)


def test_rollout_config_without_the_flag_keeps_top_p_only_sampling():
    assert not RolloutConfig(name="sglang", top_p=0.8, top_k=-1).keep_sampling_mask


def _trainer_config(**overrides):
    config = OmegaConf.create(
        {
            "algorithm": {"rollout_correction": {"score_centering": False}},
            "actor_rollout_ref": {
                "actor": {"strategy": "fsdp"},
                "model": {"use_fused_kernels": False},
                "rollout": {"name": "vllm", "keep_sampling_mask": True, "topk_log_probs": 0},
            },
            "distillation": {"enabled": False},
        }
    )
    for key, value in overrides.items():
        OmegaConf.update(config, key, value)
    return config


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
def test_trainer_config_accepts_fsdp(strategy):
    from verl.utils.config import _validate_keep_sampling_mask_config

    _validate_keep_sampling_mask_config(_trainer_config(**{"actor_rollout_ref.actor.strategy": strategy}))


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"actor_rollout_ref.actor.strategy": "megatron"}, "strategy"),
        ({"actor_rollout_ref.actor.strategy": "veomni"}, "strategy"),
        ({"actor_rollout_ref.model.use_fused_kernels": True}, "use_fused_kernels"),
        ({"algorithm.rollout_correction.score_centering": True}, "score centering"),
        ({"actor_rollout_ref.rollout.topk_log_probs": 128}, "score centering"),
        ({"distillation.enabled": True}, "distillation"),
    ],
)
def test_trainer_config_rejects_unsupported_combinations(overrides, match):
    from verl.utils.config import _validate_keep_sampling_mask_config

    with pytest.raises(ValueError, match=match):
        _validate_keep_sampling_mask_config(_trainer_config(**overrides))


@pytest.mark.parametrize(
    "strategy, error", [("fsdp2", None), ("megatron", "keep_sampling_mask requires actor_rollout_ref.actor.strategy")]
)
def test_validate_config_runs_the_keep_sampling_mask_checks(monkeypatch, strategy, error):
    from verl.utils import config as config_utils

    # the actor dataclass checks are not under test here
    monkeypatch.setattr(
        config_utils, "omega_conf_to_dataclass", lambda cfg: types.SimpleNamespace(validate=lambda *a: None)
    )
    config = _trainer_config(**{"actor_rollout_ref.actor.strategy": strategy})
    OmegaConf.update(config, "trainer", {"n_gpus_per_node": 1, "nnodes": 1}, force_add=True)
    OmegaConf.update(config, "data", {"train_batch_size": 4}, force_add=True)
    config.actor_rollout_ref.actor.update(use_dynamic_bsz=True, use_kl_loss=False, policy_loss={})
    config.actor_rollout_ref.rollout.update(val_kwargs={"do_sample": False})
    if error is None:
        config_utils.validate_config(config, use_reference_policy=False, use_critic=False)
    else:
        with pytest.raises(ValueError, match=error):
            config_utils.validate_config(config, use_reference_policy=False, use_critic=False)


def test_trainer_config_checks_nothing_when_off():
    from verl.utils.config import _validate_keep_sampling_mask_config

    _validate_keep_sampling_mask_config(
        _trainer_config(
            **{"actor_rollout_ref.rollout.keep_sampling_mask": False, "actor_rollout_ref.actor.strategy": "megatron"}
        )
    )


# --- FSDP engine: log-probs over the recorded support ---


def _packed_batch(prompt_lengths, response_lengths, vocab, max_support, seed):
    """Random packed sequences with a recorded support (containing the token) per response token."""
    generator = torch.Generator().manual_seed(seed)
    input_ids, ids_per_sample, sizes_per_sample, supports = [], [], [], []
    for prompt_length, response_length in zip(prompt_lengths, response_lengths, strict=True):
        sequence = torch.randint(0, vocab, (prompt_length + response_length,), generator=generator)
        sizes = torch.zeros(prompt_length + response_length, dtype=torch.int32)
        ids, rows = [], [[] for _ in range(prompt_length + response_length)]
        for r in range(response_length):
            row, token = prompt_length - 1 + r, int(sequence[prompt_length + r])
            num_others = int(torch.randint(0, max_support, (1,), generator=generator))
            others = torch.randperm(vocab, generator=generator)[:num_others].tolist()
            support = [token] + [t for t in others if t != token]
            ids += support
            sizes[row] = len(support)
            rows[row] = support
        input_ids.append(sequence)
        ids_per_sample.append(torch.tensor(ids, dtype=torch.int32))
        sizes_per_sample.append(sizes)
        supports += rows
    nested = lambda tensors: torch.nested.as_nested_tensor(tensors, layout=torch.jagged)  # noqa: E731
    micro_batch = TensorDict(
        {"input_ids": nested(input_ids), ROLLOUT_IDS: nested(ids_per_sample), ROLLOUT_SIZES: nested(sizes_per_sample)},
        batch_size=[],
    )
    return micro_batch, supports


def _engine(batch_invariant=False):
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    engine.engine_config = FSDPEngineConfig(batch_invariant=batch_invariant)
    return engine


def _expected(logits, labels, supports, temperature):
    """Full-vocabulary log-softmax, replaced by the support-restricted one on rows with a support."""
    z = logits.float() / temperature
    out = torch.log_softmax(z, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    for row, support in enumerate(supports):
        if support:
            out[row] = z[row, labels[row]] - torch.logsumexp(z[row, support], dim=-1)
    return out


def _run(
    micro_batch,
    logits_rmpad,
    temperature,
    use_remove_padding,
    pad_size=0,
    use_fused_kernels=False,
    batch_invariant=False,
):
    input_ids = micro_batch["input_ids"]
    seq_lengths = input_ids.offsets().diff()
    labels = torch.roll(input_ids.values(), shifts=-1, dims=0)
    total_nnz, vocab = logits_rmpad.shape
    output_args = {"temperature_is_one": temperature == 1.0}
    if use_remove_padding:
        padded_logits = torch.cat([logits_rmpad, torch.randn(pad_size, vocab).to(logits_rmpad.dtype)])
        output = types.SimpleNamespace(logits=padded_logits.unsqueeze(0))
        output_args.update(
            input_ids_rmpad_rolled=torch.cat([labels, torch.zeros(pad_size, dtype=labels.dtype)]),
            temperature_rmpad=torch.full((total_nnz + pad_size,), temperature),
            pad_size=pad_size,
        )
    else:
        logits = torch.zeros(len(seq_lengths), int(seq_lengths.max()), vocab, dtype=logits_rmpad.dtype)
        output = types.SimpleNamespace(logits=logits)
        for i, (start, length) in enumerate(zip(input_ids.offsets()[:-1], seq_lengths, strict=True)):
            output.logits[i, :length] = logits_rmpad[start : start + length]
        output_args.update(input_ids_rmpad_rolled=labels, temperature=torch.full((len(seq_lengths),), temperature))
    tu.assign_non_tensor(
        micro_batch,
        use_remove_padding=use_remove_padding,
        pad_mode=DatasetPadMode.NO_PADDING,
        use_fused_kernels=use_fused_kernels,
    )
    engine = _engine(batch_invariant)
    model_output = FSDPEngineWithLMHead.prepare_model_outputs(engine, output, output_args, micro_batch, None)
    return model_output["log_probs"].values(), labels


@pytest.mark.parametrize("use_remove_padding, pad_size", [(True, 0), (True, 3), (False, 0)])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_fsdp_log_probs_are_normalized_over_the_recorded_support(
    monkeypatch, use_remove_padding, pad_size, temperature
):
    monkeypatch.setenv("VERL_DISABLE_FLASH_ATTN_CE", "1")
    micro_batch, supports = _packed_batch([4, 2, 3], [5, 3, 1], vocab=40, max_support=6, seed=0)
    total_nnz = micro_batch["input_ids"].values().numel()
    logits_rmpad = torch.randn(total_nnz, 40, generator=torch.Generator().manual_seed(1)) * 3

    log_probs, labels = _run(micro_batch, logits_rmpad, temperature, use_remove_padding, pad_size)

    expected = _expected(logits_rmpad, labels, supports, temperature)
    torch.testing.assert_close(log_probs, expected, atol=1e-5, rtol=1e-5)
    # rows that predict response tokens differ from the full-vocabulary log-prob verl computed before
    has_support = torch.tensor([bool(s) for s in supports])
    full = torch.log_softmax(logits_rmpad / temperature, -1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    assert (log_probs[has_support] > full[has_support]).all()
    torch.testing.assert_close(log_probs[~has_support], full[~has_support], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("use_remove_padding, pad_size", [(True, 0), (True, 3), (False, 0)])
def test_fsdp_batch_invariant_log_probs_divide_fp32_logits_over_the_recorded_support(use_remove_padding, pad_size):
    # batch_invariant scores like vLLM's sampler: unscaled logits in fp32, divided by the fp32 temperature
    micro_batch, supports = _packed_batch([4, 2, 3], [5, 3, 1], vocab=40, max_support=6, seed=5)
    total_nnz = micro_batch["input_ids"].values().numel()
    logits_rmpad = (torch.randn(total_nnz, 40, generator=torch.Generator().manual_seed(6)) * 3).to(torch.bfloat16)

    log_probs, labels = _run(micro_batch, logits_rmpad, 0.7, use_remove_padding, pad_size, batch_invariant=True)

    assert log_probs.dtype == torch.float32
    torch.testing.assert_close(log_probs, _expected(logits_rmpad, labels, supports, 0.7), atol=1e-5, rtol=1e-5)


def test_fsdp_sampling_support_rows_follow_the_ulysses_slice():
    micro_batch, supports = _packed_batch([3, 2], [2, 2], vocab=16, max_support=3, seed=2)
    engine = _engine()
    full_rows = FSDPEngineWithLMHead._sampling_support_rows(engine, micro_batch, pad_size=1, slice_for_sp=False)
    assert full_rows.shape[0] == len(supports) + 1 and (full_rows[-1] == -1).all()
    for row, support in enumerate(supports):
        assert sorted(t for t in full_rows[row].tolist() if t >= 0) == sorted(support)

    def second_rank(tensor, dim, padding):
        assert dim == 1 and not padding
        return tensor[:, tensor.shape[1] // 2 :]

    engine.use_ulysses_sp = True
    with patch("verl.workers.engine.fsdp.transformer_impl.slice_input_tensor", side_effect=second_rank):
        local_rows = FSDPEngineWithLMHead._sampling_support_rows(engine, micro_batch, pad_size=1, slice_for_sp=True)
    assert torch.equal(local_rows, full_rows[full_rows.shape[0] // 2 :])


def test_fsdp_fused_kernels_refuse_the_sampling_support():
    micro_batch, _ = _packed_batch([2], [2], vocab=8, max_support=2, seed=3)
    with pytest.raises(NotImplementedError, match="use_fused_kernels"):
        _run(micro_batch, torch.randn(4, 8), 1.0, use_remove_padding=True, use_fused_kernels=True)


def _vllm_processed(logits, top_k, top_p, generator):
    """vLLM's top-k/top-p filter (apply_top_k_top_p_pytorch), a sampled token, its processed log-prob and mask."""
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)
    kth = logits_sort.gather(1, torch.full((logits.shape[0], 1), logits.shape[1] - top_k))
    logits_sort = logits_sort.masked_fill(logits_sort < kth, float("-inf"))
    top_p_mask = logits_sort.softmax(dim=-1).cumsum(dim=-1) <= 1 - top_p
    top_p_mask[:, -1] = False
    processed = torch.empty_like(logits).scatter_(-1, logits_idx, logits_sort.masked_fill(top_p_mask, float("-inf")))
    sampled = torch.multinomial(torch.softmax(processed, -1), 1, generator=generator).squeeze(-1)
    log_probs = torch.log_softmax(processed, -1).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
    return sampled, log_probs, torch.isfinite(processed)


@pytest.mark.parametrize("preset", ["decoupled_geo_rs", "decoupled_seq_is_rs"])
def test_rejection_presets_keep_every_sequence_without_a_policy_change(monkeypatch, preset):
    # #8020: with top_p < 1 and no update between rollout and scoring, the trainer's full-vocabulary
    # log-probs made these presets reject every sequence; over the recorded support the ratio is 1.
    monkeypatch.setenv("VERL_DISABLE_FLASH_ATTN_CE", "1")
    generator = torch.Generator().manual_seed(4)
    num_seqs, prompt_length, response_length, vocab = 4, 3, 48, 256
    input_ids, rollout_log_probs, ids_per_sample, sizes_per_sample, logits = [], [], [], [], []
    for _ in range(num_seqs):
        prompt = torch.randint(0, vocab, (prompt_length,), generator=generator)
        rows = torch.randn(prompt_length + response_length, vocab, generator=generator) * 4
        sampled, sampled_log_probs, mask = _vllm_processed(rows[prompt_length - 1 : -1], 64, 0.8, generator)
        input_ids.append(torch.cat([prompt, sampled]))
        rollout_log_probs.append(sampled_log_probs)
        sizes = torch.zeros(prompt_length + response_length, dtype=torch.int32)
        sizes[prompt_length - 1 : -1] = mask.sum(-1).to(torch.int32)
        sizes_per_sample.append(sizes)
        ids_per_sample.append(mask.nonzero()[:, 1].to(torch.int32))
        logits.append(rows)
    nested = lambda tensors: torch.nested.as_nested_tensor(tensors, layout=torch.jagged)  # noqa: E731
    micro_batch = TensorDict(
        {"input_ids": nested(input_ids), ROLLOUT_IDS: nested(ids_per_sample), ROLLOUT_SIZES: nested(sizes_per_sample)},
        batch_size=[],
    )

    log_probs, _ = _run(micro_batch, torch.cat(logits), 1.0, use_remove_padding=True)

    seq_length = prompt_length + response_length
    old_log_probs = log_probs.view(num_seqs, seq_length)[:, prompt_length - 1 : -1]
    rollout_log_probs = torch.stack(rollout_log_probs)
    cfg = getattr(RolloutCorrectionConfig, preset)()
    _, mask, _ = compute_rollout_correction_and_rejection_mask(
        old_log_prob=old_log_probs,
        rollout_log_prob=rollout_log_probs,
        response_mask=torch.ones_like(rollout_log_probs),
        rollout_is=cfg.rollout_is,
        rollout_is_threshold=cfg.rollout_is_threshold,
        rollout_is_batch_normalize=cfg.rollout_is_batch_normalize,
        rollout_rs=cfg.rollout_rs,
        rollout_rs_threshold=cfg.rollout_rs_threshold,
    )
    torch.testing.assert_close(old_log_probs, rollout_log_probs, atol=1e-5, rtol=1e-5)
    assert mask.sum(-1).gt(0).all(), "a sequence was rejected although nothing changed between rollout and scoring"


# --- rollout plumbing ---


def _agent_output(response_ids, response_mask, supports, prompt_ids=(1, 2, 3)):
    from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput

    sizes = np.array([len(s) for s in supports], dtype=np.int32)
    ids = np.array([t for s in supports for t in s], dtype=np.int32)
    return AgentLoopOutput(
        prompt_ids=list(prompt_ids),
        response_ids=response_ids,
        response_mask=response_mask,
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields={SUPPORT_IDS: ids, SUPPORT_SIZES: sizes},
    )


def test_agent_loop_output_lays_supports_over_the_prediction_rows():
    fields = _agent_output([4, 5], [1, 1], [[4, 9], [5]]).as_dict()
    assert fields[ROLLOUT_IDS].tolist() == [4, 9, 5]
    assert fields[ROLLOUT_SIZES].tolist() == [0, 0, 2, 1, 0]
    assert SUPPORT_IDS not in fields["extra_fields"] and SUPPORT_SIZES not in fields["extra_fields"]


def test_agent_loop_output_rejects_supports_that_miss_response_tokens():
    with pytest.raises(ValueError, match="cover 1 tokens"):
        _agent_output([4, 5], [1, 1], [[4, 9]]).as_dict()


def test_agent_loop_output_with_an_empty_response_keeps_empty_supports():
    # a request aborted before its first token: no response tokens, an empty support, no row selected
    fields = _agent_output([], [], []).as_dict()
    assert fields[ROLLOUT_IDS].dtype == torch.int32 and fields[ROLLOUT_IDS].numel() == 0
    assert fields[ROLLOUT_SIZES].tolist() == [0, 0, 0]


@pytest.mark.parametrize("source_ids, source_sizes", [([4, 9], [0, 0, 2, 0, 0, 0]), ([], [0, 0, 0])])
def test_padding_template_gives_its_response_token_a_support(source_ids, source_sizes):
    from verl.trainer.ppo.padding_utils import SYNTHETIC_PADDING_SEQ_LEN, construct_minimal_padding_template

    source = {
        "input_ids": torch.arange(len(source_sizes)),
        ROLLOUT_IDS: torch.tensor(source_ids, dtype=torch.int32),
        ROLLOUT_SIZES: torch.tensor(source_sizes, dtype=torch.int32),
    }
    template, _ = construct_minimal_padding_template(source, {}, eos_token_id=7)
    sizes = template[ROLLOUT_SIZES]
    assert sizes.shape == (SYNTHETIC_PADDING_SEQ_LEN,) and sizes.dtype == torch.int32
    assert sizes.sum() == 1 and sizes[SYNTHETIC_PADDING_SEQ_LEN - 2] == 1
    assert template[ROLLOUT_IDS].tolist() == template["responses"].tolist() == [7]


@pytest.mark.asyncio
async def test_fully_async_client_concatenates_supports_across_resumes(monkeypatch):
    from verl.workers.rollout import llm_server
    from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient

    def segment(token_ids, supports, reason):
        sizes = np.array([len(s) for s in supports], dtype=np.int32)
        ids = np.array([t for s in supports for t in s], dtype=np.int32)
        return TokenOutput(
            token_ids=token_ids, stop_reason=reason, extra_fields={SUPPORT_IDS: ids, SUPPORT_SIZES: sizes}
        )

    pending = iter([segment([101, 102], [[101, 5], [102]], "aborted"), segment([103], [[103, 6, 7]], "completed")])

    async def fake_generate(self, request_id, *, prompt_ids, **kwargs):
        return next(pending)

    async def no_wait(_delay, *args, **kwargs):
        return None

    monkeypatch.setattr(llm_server.LLMServerClient, "generate", fake_generate)
    monkeypatch.setattr(llm_server.asyncio, "sleep", no_wait)
    client = FullyAsyncLLMServerClient(config=types.SimpleNamespace(), load_balancer_handle=None)
    output = await client.generate(request_id="r0", prompt_ids=[1], sampling_params={})

    assert output.token_ids == [101, 102, 103]
    assert output.extra_fields[SUPPORT_IDS].tolist() == [101, 5, 102, 103, 6, 7]
    assert output.extra_fields[SUPPORT_SIZES].tolist() == [2, 1, 3]


@pytest.mark.asyncio
@pytest.mark.parametrize("first_leg_fields", ["empty_support", "none"])
async def test_fully_async_client_resumes_after_a_leg_aborted_without_tokens(monkeypatch, first_leg_fields):
    from verl.workers.rollout import llm_server
    from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient

    empty = {SUPPORT_IDS: np.zeros(0, np.int32), SUPPORT_SIZES: np.zeros(0, np.int32)}
    pending = iter(
        [
            TokenOutput(token_ids=[], stop_reason="aborted", extra_fields=empty if first_leg_fields != "none" else {}),
            TokenOutput(
                token_ids=[101, 102],
                stop_reason="completed",
                extra_fields={
                    SUPPORT_IDS: np.array([101, 5, 102], np.int32),
                    SUPPORT_SIZES: np.array([2, 1], np.int32),
                },
            ),
        ]
    )

    async def fake_generate(self, request_id, *, prompt_ids, **kwargs):
        return next(pending)

    async def no_wait(_delay, *args, **kwargs):
        return None

    monkeypatch.setattr(llm_server.LLMServerClient, "generate", fake_generate)
    monkeypatch.setattr(llm_server.asyncio, "sleep", no_wait)
    client = FullyAsyncLLMServerClient(config=types.SimpleNamespace(), load_balancer_handle=None)
    output = await client.generate(request_id="r0", prompt_ids=[1], sampling_params={})

    assert output.token_ids == [101, 102]
    assert output.extra_fields[SUPPORT_IDS].tolist() == [101, 5, 102]
    assert output.extra_fields[SUPPORT_SIZES].tolist() == [2, 1]


class _FakeTokenizer:
    padding_side = "right"

    def apply_chat_template(self, messages, *, tools=None, add_generation_prompt=True, tokenize=True, **kwargs):
        return [101, 102]

    def decode(self, ids, skip_special_tokens=True):
        return "<decoded>"


@pytest.mark.asyncio
@pytest.mark.parametrize("response_length", [16, 2])
async def test_single_turn_agent_loop_keeps_one_support_per_response_token(response_length):
    from verl.experimental.agent_loop.agent_loop import DictConfigWrap
    from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
    from verl.utils.dataset.rl_dataset import RLHFDataset

    class _Server:
        async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
            extra = {SUPPORT_IDS: np.array([11, 5, 12, 13, 7], np.int32), SUPPORT_SIZES: np.array([2, 1, 2], np.int32)}
            return TokenOutput(token_ids=[11, 12, 13], log_probs=[-0.1, 0.0, -0.2], extra_fields=extra)

    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 16,
                    "response_length": response_length,
                    "multi_turn": {"tool_config_path": None},
                    "keep_sampling_mask": True,
                },
                "model": {"path": "dummy-model", "tokenizer_path": "dummy-model"},
            },
            "data": {"tool_config_path": None, "apply_chat_template_kwargs": {}},
        }
    )
    loop = SingleTurnAgentLoop(
        trainer_config=DictConfigWrap(config),
        server_manager=_Server(),
        tokenizer=_FakeTokenizer(),
        processor=None,
        dataset_cls=RLHFDataset,
        data_config=DictConfigWrap(config.data),
    )

    out = await loop.run(sampling_params={}, raw_prompt=[{"role": "user", "content": "hi"}])
    fields = out.as_dict()

    num_tokens, prompt_length = min(3, response_length), len(out.prompt_ids)
    assert fields["responses"].tolist() == [11, 12, 13][:num_tokens]
    # row P-1+r predicts response token r
    assert fields[ROLLOUT_SIZES].tolist() == [0] * (prompt_length - 1) + [2, 1, 2][:num_tokens] + [0]
    assert fields[ROLLOUT_IDS].tolist() == [11, 5, 12, 13, 7][: sum([2, 1, 2][:num_tokens])]


@pytest.mark.asyncio
async def test_tool_agent_loop_aligns_supports_across_assistant_turns():
    from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
    from verl.utils.tokenizer.continuous_token import ContinuousTokenBuilder

    turns = iter(
        [
            TokenOutput(
                token_ids=[11, 12],
                extra_fields={SUPPORT_IDS: np.array([11, 3, 12], np.int32), SUPPORT_SIZES: np.array([2, 1], np.int32)},
            ),
            TokenOutput(
                token_ids=[13],
                extra_fields={SUPPORT_IDS: np.array([13, 4, 5], np.int32), SUPPORT_SIZES: np.array([3], np.int32)},
            ),
        ]
    )
    loop = MagicMock(spec=ToolAgentLoop)
    loop.tool_parser = types.SimpleNamespace(stop_token_ids=[])
    loop.server_manager = types.SimpleNamespace(generate=AsyncMock(side_effect=lambda **kwargs: next(turns)))
    loop.continuous_token_builder = object.__new__(ContinuousTokenBuilder)
    loop.loop = asyncio.get_running_loop()
    loop.response_length, loop.max_assistant_turns, loop.max_user_turns = 16, 1, None
    loop.keep_sampling_mask = True
    loop.ct_merge_assistant_token = ToolAgentLoop.ct_merge_assistant_token.__get__(loop, ToolAgentLoop)
    handle = ToolAgentLoop._handle_generating_state.__get__(loop, ToolAgentLoop)
    agent_data = AgentData(
        messages=[],
        image_data=None,
        video_data=None,
        audio_data=None,
        mm_processor_kwargs=None,
        metrics={},
        request_id="r0",
        tools_kwargs={},
    )
    agent_data.prompt_ids = [101, 102]
    sampling_params: dict[str, Any] = {}

    assert await handle(agent_data, sampling_params) == AgentState.TERMINATED
    assert await handle(agent_data, sampling_params) == AgentState.TERMINATED

    assert agent_data.response_mask == [1, 1, 1]
    ids, sizes = agent_data.response_support
    assert ids.tolist() == [11, 3, 12, 13, 4, 5] and sizes.tolist() == [2, 1, 3]


@pytest.mark.asyncio
async def test_tool_agent_loop_run_truncates_supports_with_the_response():
    from verl.experimental.agent_loop.agent_loop import DictConfigWrap
    from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
    from verl.utils.dataset.rl_dataset import RLHFDataset

    class _Server:
        async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
            extra = {SUPPORT_IDS: np.array([11, 5, 12, 13, 7], np.int32), SUPPORT_SIZES: np.array([2, 1, 2], np.int32)}
            return TokenOutput(token_ids=[11, 12, 13], log_probs=[-0.1, 0.0, -0.2], extra_fields=extra)

    multi_turn = {
        "tool_config_path": None,
        "max_user_turns": 1,
        "max_assistant_turns": 1,
        "max_parallel_calls": 1,
        "max_tool_response_length": 64,
        "tool_response_truncate_side": "left",
        "format": "hermes",
    }
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 16,
                    "response_length": 2,
                    "multi_turn": multi_turn,
                    "keep_sampling_mask": True,
                    "full_determinism": False,
                },
                "model": {"path": "dummy-model", "tokenizer_path": "dummy-model"},
            },
            "data": {"tool_config_path": None, "apply_chat_template_kwargs": {}},
        }
    )
    loop = ToolAgentLoop(
        trainer_config=DictConfigWrap(config),
        server_manager=_Server(),
        tokenizer=_FakeTokenizer(),
        processor=None,
        dataset_cls=RLHFDataset,
        data_config=DictConfigWrap(config.data),
    )

    out = await loop.run(sampling_params={}, raw_prompt=[{"role": "user", "content": "hi"}])
    fields = out.as_dict()

    # the response and its supports are cut to response_length=2 together in the finalize step
    assert fields["responses"].tolist() == [11, 12]
    assert fields[ROLLOUT_SIZES].tolist() == [0] * (len(out.prompt_ids) - 1) + [2, 1, 0]
    assert fields[ROLLOUT_IDS].tolist() == [11, 5, 12]


@pytest.mark.asyncio
async def test_tool_agent_loop_gives_tool_response_tokens_no_support():
    from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
    from verl.tools.schemas import ToolResponse
    from verl.utils.tokenizer.continuous_token import MergeResult

    async def call_tool(tool_call, tools_kwargs, agent_data):
        return ToolResponse(text="42"), 0.0, {}

    async def ct_merge_context_msg(previous, updated, runtime_token_ids, response_mask, response_logprobs=None, **kw):
        # the builder trims one stale token, inserts one boundary token and appends two tool-response tokens
        merge = MergeResult(
            token_ids=list(runtime_token_ids)[:-1] + [99, 41, 42],
            appended_token_count=2,
            kind="context",
            inserted_token_ids=[99],
            removed_prefix_token_count=1,
        )
        return merge, list(response_mask)[:-1] + [0, 0, 0], None

    loop = types.SimpleNamespace(
        max_parallel_calls=1,
        processor=None,
        tool_parser_name="hermes",
        response_length=16,
        keep_sampling_mask=True,
        tool_schemas=[],
        _assert_mm_supported=lambda has_multi_modal: None,
        ct_merge_context_msg=ct_merge_context_msg,
        _call_tool=call_tool,
    )
    from verl.experimental.agent_loop.tool_parser import FunctionCall

    agent_data = types.SimpleNamespace(
        messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": ""}],
        tool_calls=[FunctionCall(name="calc", arguments="{}")],
        tools_kwargs={},
        metrics={},
        tool_rewards=[],
        prompt_ids=[1, 2, 11, 12],
        response_mask=[1, 1],
        response_logprobs=[],
        response_support=(np.array([11, 3, 12], np.int32), np.array([2, 1], np.int32)),
        image_data=None,
        user_turns=0,
    )

    assert await ToolAgentLoop._handle_processing_tools_state(loop, agent_data) == AgentState.GENERATING

    ids, sizes = agent_data.response_support
    assert agent_data.response_mask == [1, 0, 0, 0]
    assert ids.tolist() == [11, 3] and sizes.tolist() == [2, 0, 0, 0]
