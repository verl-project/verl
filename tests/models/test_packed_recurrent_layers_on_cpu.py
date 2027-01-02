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
"""Hybrid models must give every packed sequence the log-probs and gradients it has on its own."""

import logging
import socket
from itertools import pairwise

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from tensordict import TensorDict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import AutoConfig, AutoModelForCausalLM

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config.engine import FSDPEngineConfig
from verl.workers.engine.fsdp.models import ulysses
from verl.workers.engine.fsdp.models.monkey_patch import apply_monkey_patch, supports_packed_cu_seqlens
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.engine.fsdp.utils.fsdp_utils import apply_fsdp2, get_fsdp_wrap_policy
from verl.workers.engine.fsdp.utils.ulysses import set_ulysses_sequence_parallel_group

_COMMON = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    head_dim=8,
    pad_token_id=0,
)
_MOE = dict(
    num_experts=4,
    num_local_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=16,
    shared_expert_intermediate_size=16,
)
_MAMBA2 = dict(mamba_n_heads=4, mamba_d_state=8, mamba_expand=2, mamba_d_head=16)
_GATED_DELTA_NET = dict(
    linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4, linear_num_value_heads=4
)
_LINEAR = dict(layer_types=["linear_attention", "full_attention"])
_LATENT_ATTENTION = dict(kv_lora_rank=8, qk_rope_head_dim=4, qk_nope_head_dim=4, v_head_dim=8)
_CONV = dict(layer_types=["conv", "full_attention"])
_TINY_CONFIGS = {
    "bailing_hybrid": _MOE | _LINEAR | _LATENT_ATTENTION | dict(n_group=2, topk_group=1),
    "bamba": _MAMBA2 | dict(attn_layer_indices=[1]),
    "dory": dict(n_input_layers=0, n_output_layers=1, layer_types=["full_attention", "sliding_attention"]),
    "falcon_h1": _MAMBA2 | dict(mamba_d_ssm=64),
    "gpt_bigcode": dict(attn_pdrop=0.0, embd_pdrop=0.0, resid_pdrop=0.0),
    "granitemoehybrid": _MAMBA2 | _LINEAR | dict(num_local_experts=0, shared_intermediate_size=64),
    "jamba": dict(attn_layer_period=2, attn_layer_offset=1, num_experts=1, mamba_d_state=8, mamba_dt_rank=4),
    "kimi_linear": _MOE | _LINEAR | _LATENT_ATTENTION | dict(linear_head_dim=8, linear_num_heads=4),
    "lara_mini": _MOE | _GATED_DELTA_NET | _LINEAR,
    "lfm2": _CONV,
    "lfm2_moe": _MOE | _CONV | dict(num_dense_layers=1),
    "lfm3": _CONV,
    "minimax": _MOE | _LINEAR,
    "nemotron_h": _LINEAR | dict(mamba_num_heads=4, mamba_head_dim=16, ssm_state_size=8, n_groups=1),
    "olmo_hybrid": _GATED_DELTA_NET | _LINEAR,
    "qwen3_next": _MOE | _GATED_DELTA_NET | _LINEAR,
    "zamba": dict(layer_types=["hybrid", "hybrid"], mamba_d_state=8, mamba_dt_rank=4),
    "zaya": _MOE | dict(num_experts_per_tok=1),
}


def _tiny_model(model_type, attn_implementation="sdpa"):
    torch.manual_seed(0)
    config = AutoConfig.for_model(model_type, **(_COMMON | _TINY_CONFIGS[model_type]))
    return AutoModelForCausalLM.from_config(config, attn_implementation=attn_implementation, dtype=torch.float32)


def _flash_attention_on_cpu(query, key, value, attention_mask, *args, position_ids=None, softmax_scale=None, **kwargs):
    """Stand-in for the CUDA kernel: a sequence starts where position_ids is 0, without them the row is one sequence."""
    assert attention_mask is None
    length = query.shape[1]
    starts = [0] if position_ids is None else (position_ids[0] == 0).nonzero().flatten().tolist()
    outputs = []
    for start, stop in pairwise(starts + [length]):
        states = [tensor[:, start:stop].transpose(1, 2) for tensor in (query, key, value)]
        outputs.append(F.scaled_dot_product_attention(*states, is_causal=True, scale=softmax_scale).transpose(1, 2))
    return torch.cat(outputs, dim=1)


def _sequences():
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(1, 64, (length,), generator=generator) for length in (11, 6, 1, 23, 8)]


def _packed_log_probs(model, sequences, sp_size=1):
    """Log-probs of one packed micro-batch, through the input and output code of the engine."""
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.module = model
    engine.engine_config = FSDPEngineConfig()
    engine.pad_to_length = False
    engine.use_ulysses_sp = sp_size > 1
    engine.ulysses_sequence_parallel_size = sp_size
    engine.pass_packed_cu_seqlens = supports_packed_cu_seqlens(model)
    offsets = torch.tensor([0] + [len(sequence) for sequence in sequences]).cumsum(0)
    fields = {
        "input_ids": torch.cat(sequences),
        "position_ids": torch.cat([torch.arange(len(sequence)) for sequence in sequences]),
    }
    micro_batch = TensorDict(
        {key: torch.nested.nested_tensor_from_jagged(value, offsets=offsets) for key, value in fields.items()},
        batch_size=[],
    )
    tu.assign_non_tensor(
        micro_batch, use_remove_padding=True, pad_mode=DatasetPadMode.NO_PADDING, temperature=1.0, sp_size=sp_size
    )
    inputs, output_args = engine.prepare_model_inputs(micro_batch)
    output = engine.prepare_model_outputs(model(**inputs, use_cache=False), output_args, micro_batch, None)
    # The last position of a sequence has no next token.
    return [log_probs[:-1] for log_probs in output["log_probs"].unbind()]


def _backward(model, log_probs):
    model.zero_grad()
    torch.cat(log_probs).sum().backward()
    return {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}


def _assert_same(actual, expected, atol=2e-5):
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(
            actual[name], expected[name], rtol=1e-3, atol=atol, msg=lambda m, n=name: f"{n}: {m}"
        )


@pytest.mark.parametrize("attn_implementation", ["flash_attention_2", "sdpa", "eager"])
@pytest.mark.parametrize("model_type", _TINY_CONFIGS)
def test_packed_sequences_match_single_sequences(model_type, attn_implementation, monkeypatch):
    model = _tiny_model(model_type, "sdpa" if attn_implementation == "flash_attention_2" else attn_implementation)
    sequences = _sequences()
    expected = [
        model(input_ids=sequence[None], use_cache=False).logits[0, :-1].log_softmax(-1).gather(-1, sequence[1:, None])
        for sequence in sequences
    ]
    expected_grads = _backward(model, [log_probs.squeeze(-1) for log_probs in expected])

    if attn_implementation == "flash_attention_2":
        monkeypatch.setattr(ulysses, "_flash_attention_forward", _flash_attention_on_cpu)
        model.config._attn_implementation = attn_implementation
    apply_monkey_patch(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    actual = _packed_log_probs(model.train(), sequences)

    torch.testing.assert_close(torch.cat(actual), torch.cat(expected).squeeze(-1), rtol=0, atol=5e-6)
    _assert_same(_backward(model, actual), expected_grads)


@pytest.mark.parametrize("model_type", ["dory", "qwen3_next"])
def test_boundaries_of_the_packed_row_are_not_used_for_single_rows(model_type, monkeypatch):
    """Newer transformers versions pass the position_ids on to Dory's attention; Qwen3-Next reads cu_seq_lens_q."""
    model = _tiny_model(model_type)
    sequences = _sequences()
    monkeypatch.setattr(ulysses, "_flash_attention_forward", _flash_attention_on_cpu)
    model.config._attn_implementation = "flash_attention_2"
    apply_monkey_patch(model)
    expected = _packed_log_probs(model, sequences)

    boundaries = {
        "position_ids": torch.cat([torch.arange(len(sequence)) for sequence in sequences])[None],
        "cu_seq_lens_q": torch.tensor([0] + [len(sequence) for sequence in sequences]).cumsum(0),
    }
    for module in model.modules():
        if type(module).__name__ in ("DoryAttention", "Qwen3NextGatedDeltaNet"):
            module.register_forward_pre_hook(lambda _, args, kwargs: (args, kwargs | boundaries), with_kwargs=True)
    torch.testing.assert_close(torch.cat(_packed_log_probs(model, sequences)), torch.cat(expected))


def _compare_ulysses_with_one_rank(rank, sp_size, port, model_type):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=sp_size)
    try:
        model = _tiny_model(model_type)
        model.config._attn_implementation = "flash_attention_2"
        ulysses._flash_attention_forward = _flash_attention_on_cpu  # this process runs nothing else
        apply_monkey_patch(model, ulysses_sp_size=sp_size)
        sequences = _sequences()
        expected = _packed_log_probs(model, sequences)
        expected_grads = _backward(model, expected)

        set_ulysses_sequence_parallel_group(dist.group.WORLD)
        actual = _packed_log_probs(model, sequences, sp_size=sp_size)
        grads = _backward(model, actual)
        for grad in grads.values():
            dist.all_reduce(grad)
            grad /= sp_size  # FSDP averages over all ranks

        torch.testing.assert_close(torch.cat(actual), torch.cat(expected), rtol=0, atol=5e-6)
        _assert_same(grads, expected_grads)
    finally:
        dist.destroy_process_group()


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.parametrize("model_type", ["granitemoehybrid", "lfm2", "qwen3_next"])
def test_ulysses_matches_one_rank(model_type):
    mp.spawn(_compare_ulysses_with_one_rank, args=(4, _free_port(), model_type), nprocs=4)


def _train_with_other_sequences_on_each_rank(rank, port, strategy):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        model = _tiny_model("lfm2" if strategy == "fsdp" else "qwen3_next")
        apply_monkey_patch(model)
        if strategy == "fsdp":
            model.enable_input_require_grads()
            model = get_peft_model(model, LoraConfig(target_modules="all-linear", init_lora_weights=False))
        batches = [_sequences(), _sequences()[:1]]  # several calls of a recurrent layer on one rank, one on the other
        expected = [torch.cat(_packed_log_probs(model, sequences)) for sequences in batches]
        # FSDP averages over the ranks.
        expected_norm = torch.cat([grad.flatten() / 2 for grad in _backward(model, expected).values()]).norm()
        model.zero_grad()

        if strategy == "fsdp":
            policy = get_fsdp_wrap_policy(model, is_lora=True)
            model = FSDP(model, auto_wrap_policy=policy, device_id=torch.device("cpu"), use_orig_params=False)
        else:
            config = {"wrap_policy": {"transformer_layer_cls_to_wrap": ["Linear"]}}
            apply_fsdp2(model, {"mesh": init_device_mesh("cpu", (2,)), "reshard_after_forward": True}, config)
        actual = torch.cat(_packed_log_probs(model, batches[rank]))
        torch.testing.assert_close(actual, expected[rank], rtol=0, atol=5e-6)
        actual.sum().backward()
        if strategy == "fsdp":
            norm = model.clip_grad_norm_(float("inf"))
        else:
            norm = torch.cat([param.grad.full_tensor().flatten() for param in model.parameters()]).norm()
        torch.testing.assert_close(norm, expected_norm)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
def test_fsdp_units_inside_the_layers_with_other_sequences_on_each_rank(strategy):
    """The ranks have to call these units equally often: LoRA adapters under FSDP1, a custom wrap policy under FSDP2."""
    mp.spawn(_train_with_other_sequences_on_each_rank, args=(_free_port(), strategy), nprocs=2)


def test_unknown_recurrent_layers_warn(monkeypatch, caplog):
    from verl.workers.engine.fsdp.models import recurrent

    monkeypatch.setattr(recurrent, "_LAYERS_WITHOUT_SEQUENCE_BOUNDARIES", frozenset())
    with caplog.at_level(logging.WARNING, logger=recurrent.logger.name):
        assert not recurrent.patch_layers_without_sequence_boundaries(_tiny_model("lfm2"))
    assert "Lfm2ForCausalLM" in caplog.text
