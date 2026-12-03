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

"""CPU coverage for score centering's FSDP engine wiring."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tensordict import TensorDict

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.engine.megatron.transformer_impl import MegatronEngineWithLMHead


@pytest.mark.parametrize("use_remove_padding", [True, False])
@pytest.mark.parametrize("score_centering", [True, False])
def test_prepare_model_outputs_keeps_logits_intact_for_score_centering(use_remove_padding, score_centering):
    """The score centering hook saves the logits and re-reads them in its backward, so the engine
    must not run the flash-attn cross-entropy backward that writes the gradient into the logits."""
    seq_lengths = torch.tensor([3, 2])
    total_nnz, vocab_size = int(seq_lengths.sum()), 8
    cu_seqlens = torch.cat([torch.tensor([0]), seq_lengths.cumsum(0)])
    input_ids = torch.nested.nested_tensor_from_jagged(torch.randint(0, vocab_size, (total_nnz,)), offsets=cu_seqlens)
    output = type("Output", (), {})()
    output_args = {"input_ids_rmpad_rolled": torch.randint(0, vocab_size, (total_nnz,))}
    if use_remove_padding:
        output.logits = torch.randn(1, total_nnz, vocab_size)
        output_args.update(temperature_rmpad=torch.ones(total_nnz), pad_size=0)
    else:
        output.logits = torch.randn(2, 3, vocab_size)
        output_args["temperature"] = torch.ones(2)

    micro_batch = TensorDict({"input_ids": input_ids}, batch_size=[])
    tu.assign_non_tensor(
        micro_batch,
        use_remove_padding=use_remove_padding,
        pad_mode=DatasetPadMode.NO_PADDING,
        score_centering=score_centering,
    )
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    engine.pad_to_length = False
    engine.engine_config = SimpleNamespace(batch_invariant=False)

    def logits_processor(student_logits, data, **kwargs):
        return {"sc_correction": torch.zeros(student_logits.shape[:2])}

    with patch(
        "verl.workers.engine.fsdp.transformer_impl.logprobs_from_logits", return_value=torch.zeros(total_nnz)
    ) as mock_logprobs:
        FSDPEngineWithLMHead.prepare_model_outputs(engine, output, output_args, micro_batch, logits_processor)

    assert mock_logprobs.call_args.kwargs.get("inplace_backward", True) is not score_centering


@pytest.mark.parametrize("use_remove_padding", [True, False])
def test_score_centering_hook_scores_the_sampled_token(use_remove_padding):
    """The hook gets the sampled tokens and scores them in the head's normalization; the engine must use
    those log-probs instead of a second normalization that can put a token on the other side of a bound."""
    seq_lengths = torch.tensor([3, 2])
    total_nnz, vocab_size = int(seq_lengths.sum()), 8
    cu_seqlens = torch.cat([torch.tensor([0]), seq_lengths.cumsum(0)])
    input_ids = torch.nested.nested_tensor_from_jagged(torch.randint(0, vocab_size, (total_nnz,)), offsets=cu_seqlens)
    output = type("Output", (), {})()
    output_args = {"input_ids_rmpad_rolled": torch.randint(0, vocab_size, (total_nnz,))}
    if use_remove_padding:
        output.logits = torch.randn(1, total_nnz, vocab_size)
        output_args.update(temperature_rmpad=torch.ones(total_nnz), pad_size=0)
    else:
        output.logits = torch.randn(2, 3, vocab_size)
        output_args["temperature"] = torch.ones(2)

    micro_batch = TensorDict({"input_ids": input_ids}, batch_size=[])
    tu.assign_non_tensor(
        micro_batch, use_remove_padding=use_remove_padding, pad_mode=DatasetPadMode.NO_PADDING, score_centering=True
    )
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    engine.pad_to_length = False
    engine.engine_config = SimpleNamespace(batch_invariant=False)
    hook_log_probs = -torch.rand(1, total_nnz)
    seen = {}

    def logits_processor(student_logits, data, labels):
        seen["labels"] = labels
        return {"sc_correction": torch.zeros(student_logits.shape[:2]), "log_probs": hook_log_probs}

    with patch("verl.workers.engine.fsdp.transformer_impl.logprobs_from_logits") as mock_logprobs:
        model_output = FSDPEngineWithLMHead.prepare_model_outputs(
            engine, output, output_args, micro_batch, logits_processor
        )

    mock_logprobs.assert_not_called()
    assert torch.equal(seen["labels"], output_args["input_ids_rmpad_rolled"].unsqueeze(0))
    assert torch.equal(model_output["log_probs"].values(), hook_log_probs.squeeze(0))


@pytest.mark.parametrize("use_remove_padding", [True, False])
def test_batch_invariant_score_centering_receives_unscaled_logits_and_temperature(use_remove_padding):
    """The sampled token is scored from the unscaled logits and the temperature in fp32; the score
    centering hook must get the same inputs so its head sees the same ratio as the loss."""
    seq_lengths = torch.tensor([3, 2])
    total_nnz, vocab_size = int(seq_lengths.sum()), 8
    cu_seqlens = torch.cat([torch.tensor([0]), seq_lengths.cumsum(0)])
    input_ids = torch.nested.nested_tensor_from_jagged(torch.randint(0, vocab_size, (total_nnz,)), offsets=cu_seqlens)
    output = type("Output", (), {})()
    output_args = {"input_ids_rmpad_rolled": torch.randint(0, vocab_size, (total_nnz,))}
    if use_remove_padding:
        output.logits = torch.randn(1, total_nnz, vocab_size, dtype=torch.bfloat16)
        output_args.update(temperature_rmpad=torch.full((total_nnz,), 0.7), pad_size=0)
        unscaled = output.logits.squeeze(0)
    else:
        output.logits = torch.randn(2, 3, vocab_size, dtype=torch.bfloat16)
        output_args["temperature"] = torch.full((2,), 0.7)
        unscaled = torch.cat([output.logits[0, :3], output.logits[1, :2]])

    micro_batch = TensorDict({"input_ids": input_ids}, batch_size=[])
    tu.assign_non_tensor(
        micro_batch, use_remove_padding=use_remove_padding, pad_mode=DatasetPadMode.NO_PADDING, score_centering=True
    )
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    engine.pad_to_length = False
    engine.engine_config = SimpleNamespace(batch_invariant=True)
    seen = {}

    def logits_processor(student_logits, data, **kwargs):
        seen.update(student_logits=student_logits, **kwargs)
        return {"sc_correction": torch.zeros(student_logits.shape[:2])}

    FSDPEngineWithLMHead.prepare_model_outputs(engine, output, output_args, micro_batch, logits_processor)

    assert torch.equal(seen["student_logits"].squeeze(0), unscaled)
    assert seen["batch_invariant"] is True
    assert torch.equal(seen["temperature"], torch.full((total_nnz,), 0.7))


def test_fused_score_centering_receives_static_padding_bucket():
    total_nnz, padded_nnz, vocab_size, topk = 5, 8, 16, 4
    offsets = torch.tensor([0, 3, 5])
    input_ids = torch.nested.nested_tensor_from_jagged(torch.randint(0, vocab_size, (total_nnz,)), offsets=offsets)
    output = SimpleNamespace(
        log_probs=torch.zeros(1, padded_nnz),
        topk_log_probs=torch.randn(1, padded_nnz, topk),
    )
    output_args = {
        "input_ids_rmpad_rolled": torch.randint(0, vocab_size, (padded_nnz,)),
        "temperature_rmpad": torch.ones(padded_nnz),
        "pad_size": padded_nnz - total_nnz,
    }
    micro_batch = TensorDict({"input_ids": input_ids}, batch_size=[])
    tu.assign_non_tensor(
        micro_batch,
        use_remove_padding=True,
        pad_mode=DatasetPadMode.NO_PADDING,
        use_fused_kernels=True,
        score_centering=True,
    )
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    engine.pad_to_length = True
    engine.pad_to_length_bucket = padded_nnz
    engine.engine_config = SimpleNamespace(batch_invariant=False)
    seen = {}

    def logits_processor(*, student_topk_log_probs, data, pad_to_length_bucket):
        seen.update(
            shape=student_topk_log_probs.shape,
            data=data,
            pad_to_length_bucket=pad_to_length_bucket,
        )
        return {"sc_correction": torch.zeros(student_topk_log_probs.shape[:2])}

    model_output = engine.prepare_model_outputs(output, output_args, micro_batch, logits_processor)

    assert seen["shape"] == (1, padded_nnz, topk)
    assert seen["data"] is micro_batch
    assert seen["pad_to_length_bucket"] == padded_nnz
    assert model_output["sc_correction"].values().shape == (total_nnz,)


@pytest.mark.parametrize("score_centering", [True, False])
def test_megatron_logits_processor_runs_score_centering_hook_and_log_probs(score_centering):
    total_nnz, vocab_size = 5, 8
    engine = object.__new__(MegatronEngineWithLMHead)
    engine.engine_config = SimpleNamespace(entropy_from_logits_with_chunking=False, entropy_from_logits_chunk_size=1024)
    engine.tf_config = SimpleNamespace(fp8=None)
    calls = []

    def logits_processor(student_logits, data, data_format, labels=None, **packing):
        calls.append((data_format, packing))
        return {"sc_correction": torch.zeros(student_logits.shape[:2])}

    with patch(
        "verl.workers.engine.megatron.transformer_impl.vocab_parallel_log_probs_from_logits",
        return_value=torch.zeros(1, total_nnz),
    ) as mock_log_probs:
        ret = engine._lm_head_logits_processor(
            torch.randn(1, total_nnz, vocab_size),
            torch.randint(0, vocab_size, (1, total_nnz)),
            torch.ones(1, total_nnz),
            calculate_sum_pi_squared=False,
            calculate_entropy=False,
            distillation_use_topk=False,
            distillation_only=False,
            score_centering=score_centering,
            logits_processor_func=logits_processor,
            batch=TensorDict({}, batch_size=[]),
            data_format="thd",
            pad_to_length_bucket=512,
        )

    mock_log_probs.assert_called_once()
    assert "log_probs" in ret
    expected_packing = {
        "quant_align_size": None,
        "pad_to_length_bucket": 512,
        "cp_layout": "zigzag",
        "local_cp_size": None,
    }
    assert calls == ([("thd", expected_packing)] if score_centering else [])
    assert ("sc_correction" in ret) is score_centering


def test_megatron_score_centering_hook_scores_the_sampled_token():
    """The hook gets the sampled tokens and its log-probs replace the vocab-parallel cross entropy, so the
    sampled token and the head share one normalization."""
    total_nnz, vocab_size = 5, 8
    engine = object.__new__(MegatronEngineWithLMHead)
    engine.engine_config = SimpleNamespace(entropy_from_logits_with_chunking=False, entropy_from_logits_chunk_size=1024)
    engine.tf_config = SimpleNamespace(fp8=None)
    label = torch.randint(0, vocab_size, (1, total_nnz))
    hook_log_probs = -torch.rand(1, total_nnz)
    seen = {}

    def logits_processor(student_logits, data, data_format, labels, **packing):
        seen["labels"] = labels
        return {"sc_correction": torch.zeros(student_logits.shape[:2]), "log_probs": hook_log_probs}

    with patch("verl.workers.engine.megatron.transformer_impl.vocab_parallel_log_probs_from_logits") as mock_log_probs:
        ret = engine._lm_head_logits_processor(
            torch.randn(1, total_nnz, vocab_size),
            label,
            torch.ones(1, total_nnz),
            calculate_sum_pi_squared=False,
            calculate_entropy=False,
            distillation_use_topk=False,
            distillation_only=False,
            score_centering=True,
            logits_processor_func=logits_processor,
            batch=TensorDict({}, batch_size=[]),
            data_format="thd",
        )

    mock_log_probs.assert_not_called()
    assert seen["labels"] is label
    assert ret["log_probs"] is hook_log_probs


@pytest.mark.parametrize("use_fused_kernels", [False, True])
def test_megatron_forward_step_supports_pad_to_length_with_score_centering(use_fused_kernels):
    eng = object.__new__(MegatronEngineWithLMHead)
    eng.engine_config = SimpleNamespace(
        use_fused_kernels=use_fused_kernels,
        pad_to_length=True,
        pad_to_length_bucket=512,
        use_remove_padding=True,
        dynamic_context_parallel=False,
    )
    eng.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(),
        tokenizer=SimpleNamespace(pad_token_id=0),
        mtp=SimpleNamespace(enable=False, enable_train=False),
    )
    eng.tf_config = SimpleNamespace(fp8=None)
    eng.enable_routing_replay = True

    input_ids = torch.nested.as_nested_tensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])], layout=torch.jagged)
    loss_mask = torch.nested.as_nested_tensor([torch.ones(3), torch.ones(2)], layout=torch.jagged)
    rollout_topk_ids = torch.nested.as_nested_tensor(
        [torch.tensor([[1, 2], [2, 3], [3, 4]]), torch.tensor([[4, 5], [5, 6]])],
        layout=torch.jagged,
    )
    batch = TensorDict(
        {
            "input_ids": input_ids,
            "loss_mask": loss_mask,
            "temperature": torch.ones(2),
            "rollout_topk_ids": rollout_topk_ids,
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(batch, score_centering=True)
    model = SimpleNamespace(config=SimpleNamespace(experimental_attention_variant=None))
    captured = {}

    def forward_fn(*args, **kwargs):
        captured.update(kwargs)
        return {}

    with (
        patch("verl.workers.engine.megatron.transformer_impl.get_device_id", return_value="cpu"),
        patch("verl.workers.engine.megatron.models.get_mcore_engine_forward_fn", return_value=forward_fn),
        patch("verl.workers.engine.megatron.models.get_mcore_forward_fused_model_engine_fn", return_value=forward_fn),
        patch(
            "verl.workers.engine.megatron.transformer_impl.RouterReplayHelper.is_replay_backward_action",
            return_value=False,
        ),
        patch(
            "verl.workers.engine.megatron.transformer_impl.RouterReplayHelper.is_replay_forward_action",
            return_value=False,
        ),
    ):
        eng.forward_step(iter([batch]), model, lambda **_kwargs: {}, lambda *args, **kwargs: None)

    assert captured["pad_to_length_bucket"] == 512
    processor_key = "auxiliary_logits_processor" if use_fused_kernels else "logits_processor"
    assert captured[processor_key].keywords["pad_to_length_bucket"] == 512


def test_megatron_log_probs_do_not_touch_the_logits_score_centering_saved():
    """Megatron's vocab-parallel cross entropy shifts fp32 logits in place; the score centering hook
    re-reads the logits it was given in its backward, so the engine must hand the cross entropy a copy."""
    total_nnz, vocab_size = 5, 8
    engine = object.__new__(MegatronEngineWithLMHead)
    engine.engine_config = SimpleNamespace(entropy_from_logits_with_chunking=False, entropy_from_logits_chunk_size=1024)
    engine.tf_config = SimpleNamespace(fp8=None)
    seen = {}

    def logits_processor(student_logits, data, data_format, **packing):
        seen["logits"] = student_logits
        seen["snapshot"] = student_logits.clone()
        return {"sc_correction": torch.zeros(student_logits.shape[:2])}

    def shifting_log_probs(logits, label):
        logits.sub_(logits.max(dim=-1, keepdim=True).values)
        return torch.zeros(logits.shape[:2])

    with patch(
        "verl.workers.engine.megatron.transformer_impl.vocab_parallel_log_probs_from_logits",
        side_effect=shifting_log_probs,
    ):
        engine._lm_head_logits_processor(
            torch.randn(1, total_nnz, vocab_size, dtype=torch.float32),
            torch.randint(0, vocab_size, (1, total_nnz)),
            torch.ones(1, total_nnz),
            calculate_sum_pi_squared=False,
            calculate_entropy=False,
            distillation_use_topk=False,
            distillation_only=False,
            score_centering=True,
            logits_processor_func=logits_processor,
            batch=TensorDict({}, batch_size=[]),
            data_format="thd",
        )

    torch.testing.assert_close(seen["logits"], seen["snapshot"])
