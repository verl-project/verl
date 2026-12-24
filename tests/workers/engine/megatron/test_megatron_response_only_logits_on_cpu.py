# Copyright 2026 Individual Contributor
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
"""CPU unit tests for Megatron sparse response-only LM-head logits (response_only_logits)."""

from __future__ import annotations

import importlib
import importlib.machinery
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from tensordict import TensorDict

from verl.utils.tensor.padding import no_padding_2_padding, response_from_nested


def _has_real_megatron_core() -> bool:
    try:
        import megatron.core.parallel_state as _mpu  # noqa: F401

        return hasattr(_mpu, "get_tensor_model_parallel_world_size")
    except Exception:
        return False


@dataclass
class _StubPackedSeqParams:
    qkv_format: str = "thd"
    cu_seqlens_q: torch.Tensor | None = None
    max_seqlen_q: int = 0
    cu_seqlens_kv: torch.Tensor | None = None
    max_seqlen_kv: int = 0
    cu_seqlens_q_padded: torch.Tensor | None = None
    cu_seqlens_kv_padded: torch.Tensor | None = None
    cp_partition_mode: str = "zigzag"


@pytest.fixture
def mcore_models(monkeypatch):
    """Import ``model_forward`` and ``response_only_logits``, stubbing ``megatron.core`` only if absent."""
    saved_modules: dict[str, object] = {}
    _missing = object()

    def _ensure_stub(name: str, attrs: dict | None = None):
        existing = sys.modules.get(name, _missing)
        if existing is not _missing and existing is not None:
            return existing
        saved_modules.setdefault(name, existing)
        mod = types.ModuleType(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        if attrs:
            for k, v in attrs.items():
                setattr(mod, k, v)
        sys.modules[name] = mod
        return mod

    if not _has_real_megatron_core():
        mpu = _ensure_stub(
            "megatron.core.parallel_state",
            {
                "get_tensor_model_parallel_world_size": lambda: 1,
                "get_tensor_model_parallel_rank": lambda: 0,
                "get_tensor_model_parallel_group": lambda: None,
                "get_context_parallel_world_size": lambda: 1,
                "get_context_parallel_rank": lambda: 0,
                "get_context_parallel_group": lambda: None,
                "get_global_memory_buffer": lambda: SimpleNamespace(buffer={}),
            },
        )
        tp_mappings = _ensure_stub(
            "megatron.core.tensor_parallel.mappings",
            {
                "gather_from_sequence_parallel_region": lambda x, tensor_parallel_output_grad=True, group=None: x,
                "scatter_to_sequence_parallel_region": lambda x, group=None: x,
                "copy_to_tensor_model_parallel_region": lambda x, group=None: x,
            },
        )
        tp_mod = _ensure_stub(
            "megatron.core.tensor_parallel",
            {
                "mappings": tp_mappings,
                "gather_from_sequence_parallel_region": tp_mappings.gather_from_sequence_parallel_region,
                "scatter_to_sequence_parallel_region": tp_mappings.scatter_to_sequence_parallel_region,
                "copy_to_tensor_model_parallel_region": tp_mappings.copy_to_tensor_model_parallel_region,
            },
        )
        psc = _ensure_stub("megatron.core.packed_seq_params", {"PackedSeqParams": _StubPackedSeqParams})
        ddp_cls = type("DistributedDataParallel", (), {})
        dist_mod = _ensure_stub(
            "megatron.core.distributed",
            {
                "DistributedDataParallel": ddp_cls,
                "DistributedDataParallelConfig": type("DistributedDataParallelConfig", (), {}),
            },
        )
        opt_mod = _ensure_stub("megatron.core.optimizer", {"ChainedOptimizer": type("ChainedOptimizer", (), {})})
        tf_module = _ensure_stub("megatron.core.transformer.module", {"Float16Module": type("Float16Module", (), {})})
        tf_mtp = _ensure_stub("megatron.core.transformer.multi_token_prediction", {"MTPLossLoggingHelper": object})
        tf_mod = _ensure_stub(
            "megatron.core.transformer",
            {
                "module": tf_module,
                "multi_token_prediction": tf_mtp,
                "TransformerConfig": object,
                "MLATransformerConfig": object,
            },
        )
        mcore_utils = _ensure_stub(
            "megatron.core.utils",
            {
                "unwrap_model": lambda m: m,
                "get_attr_wrapped_model": lambda m, attr, **kw: getattr(m, attr, None),
            },
        )
        mcore = _ensure_stub(
            "megatron.core",
            {
                "parallel_state": mpu,
                "mpu": mpu,
                "tensor_parallel": tp_mod,
                "packed_seq_params": psc,
                "distributed": dist_mod,
                "optimizer": opt_mod,
                "transformer": tf_mod,
                "utils": mcore_utils,
                "get_global_memory_buffer": mpu.get_global_memory_buffer,
            },
        )
        _ensure_stub("megatron", {"core": mcore})

    rol = importlib.import_module("verl.workers.engine.megatron.models.response_only_logits")
    mf = importlib.import_module("verl.workers.engine.megatron.models.model_forward")
    util_mod = importlib.import_module("verl.workers.engine.megatron.models.util")

    monkeypatch.setattr(rol.mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(rol.mpu, "get_context_parallel_rank", lambda: 0, raising=False)
    monkeypatch.setattr(util_mod.mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(util_mod.mpu, "get_context_parallel_rank", lambda: 0, raising=False)
    monkeypatch.setattr(util_mod.mpu, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)

    yield rol, mf, util_mod

    if saved_modules:
        for k in list(sys.modules):
            if k.startswith("verl.workers.engine.megatron"):
                sys.modules.pop(k, None)
        for k, prev in reversed(list(saved_modules.items())):
            if prev is _missing:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


class _ToyOutputLayer(torch.nn.Module):
    """Minimal Megatron-compatible ColumnParallelLinear double tracking projected row counts."""

    def __init__(self, hidden_size: int, vocab_size: int, sequence_parallel: bool = False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(vocab_size, hidden_size, dtype=torch.float64) * 0.1)
        self.bias = torch.nn.Parameter(torch.randn(vocab_size, dtype=torch.float64) * 0.05)
        self.skip_bias_add = False
        self.sequence_parallel = sequence_parallel
        self.tp_group = None
        self.last_input_rows: int | None = None

    def forward(self, input_: torch.Tensor, weight: torch.Tensor | None = None, runtime_gather_output=None):
        self.last_input_rows = int(input_.shape[0])
        w = self.weight if weight is None else weight
        logits = F.linear(input_, w, None if self.skip_bias_add else self.bias)
        return logits, (self.bias if self.skip_bias_add else None)


class _ToyTHDGPTModel(torch.nn.Module):
    """Minimal packed-THD GPTModel double with embedding + contextual mixing + output_layer."""

    def __init__(self, vocab_size: int = 29, hidden_size: int = 12):
        super().__init__()
        self.pre_process = True
        self.post_process = True
        self.config = SimpleNamespace(fp8=None, fp4=None)
        self.embed = torch.nn.Embedding(vocab_size, hidden_size, dtype=torch.float64)
        self.proj = torch.nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.float64)
        self.output_layer = _ToyOutputLayer(hidden_size=hidden_size, vocab_size=vocab_size)

    def forward(self, input_ids, attention_mask=None, position_ids=None, packed_seq_params=None, **kwargs):
        # input_ids: [1, T_padded] -> Megatron internal [T_padded, 1, H]
        h = self.proj(torch.tanh(self.embed(input_ids)))
        h_sbh = h.transpose(0, 1).contiguous()
        logits_sbh, _ = self.output_layer(h_sbh)
        return logits_sbh.transpose(0, 1).contiguous()


def _local_logits_processor(
    logits: torch.Tensor, label: torch.Tensor, temperature: torch.Tensor
) -> dict[str, torch.Tensor]:
    assert logits.shape[:2] == label.shape[:2]
    safe_temp = temperature.clamp(min=1e-8)
    scaled = logits / safe_temp.unsqueeze(-1).to(logits.dtype)
    log_probs_all = F.log_softmax(scaled, dim=-1)
    token_log_probs = log_probs_all.gather(dim=-1, index=label.unsqueeze(-1)).squeeze(-1)
    probs = log_probs_all.exp()
    entropy = -(probs * log_probs_all).sum(dim=-1)
    sum_pi_sq = (probs * probs).sum(dim=-1)
    return {
        "log_probs": token_log_probs,
        "entropy": entropy,
        "sum_pi_squared": sum_pi_sq,
    }


def _expand_temperature_as_nested(temps: list[float], input_ids: torch.Tensor) -> torch.Tensor:
    seq_lens = input_ids.offsets().diff().tolist()
    pieces = [torch.full((int(slen),), float(t), dtype=torch.float64) for t, slen in zip(temps, seq_lens, strict=True)]
    return torch.nested.nested_tensor(pieces, layout=torch.jagged)


def test_rl_multiturn_nested_and_padded_loss_mask_exact_equivalence(mcore_models):
    """Multi-turn RL trajectories with internal zero tool-output spans match dense forward & backward bit-for-bit."""
    _, mf, util_mod = mcore_models
    # Align packed THD segments to 4 tokens + bucket 32 to exercise non-trivial inter-sample and tail padding.
    util_mod.mpu.get_tensor_model_parallel_world_size = lambda: 4

    torch.manual_seed(7)
    vocab_size = 31
    prompts = [
        torch.tensor([2, 5, 8, 11, 14], dtype=torch.long),
        torch.tensor([3, 6, 9], dtype=torch.long),
        torch.tensor([1, 4, 7, 10, 13, 16, 19], dtype=torch.long),
    ]
    responses = [
        torch.tensor([20, 21, 22, 23, 24, 25], dtype=torch.long),
        torch.tensor([12, 15, 17, 18], dtype=torch.long),
        torch.tensor([26, 27, 28, 29, 30], dtype=torch.long),
    ]
    # Multi-turn response masks with internal 0s (tool observations) and trailing 0s
    resp_masks = [
        torch.tensor([1, 1, 0, 0, 1, 1], dtype=torch.bool),
        torch.tensor([1, 0, 1, 0], dtype=torch.bool),
        torch.tensor([0, 1, 1, 0, 1], dtype=torch.bool),
    ]
    expected_active = sum(int(m.sum().item()) for m in resp_masks)

    full_seqs = [torch.cat([p, r], dim=0) for p, r in zip(prompts, responses, strict=True)]
    input_ids = torch.nested.nested_tensor(full_seqs, layout=torch.jagged)
    prompts_nt = torch.nested.nested_tensor(prompts, layout=torch.jagged)
    responses_nt = torch.nested.nested_tensor(responses, layout=torch.jagged)
    loss_mask_nt = torch.nested.nested_tensor(resp_masks, layout=torch.jagged)

    # Also build 2D padded loss_mask + response_attention_mask variant
    max_r = max(r.numel() for r in responses)
    padded_loss_mask = torch.zeros((len(responses), max_r), dtype=torch.bool)
    response_attn_mask = torch.zeros((len(responses), max_r), dtype=torch.long)
    for i, m in enumerate(resp_masks):
        padded_loss_mask[i, : m.numel()] = m
        response_attn_mask[i, : m.numel()] = 1

    temps = [0.7, 1.2, 0.9]
    weights = torch.tensor([1.3, -0.8, 0.5, 1.1, -0.4, 0.9], dtype=torch.float64)

    base_model = _ToyTHDGPTModel(vocab_size=vocab_size, hidden_size=12)

    def _run_case(sparse: bool, use_padded_mask: bool):
        model = _ToyTHDGPTModel(vocab_size=vocab_size, hidden_size=12)
        model.load_state_dict(base_model.state_dict())
        lp_args = {
            "label": input_ids.clone(),
            "temperature": _expand_temperature_as_nested(temps, input_ids),
            "loss_mask": padded_loss_mask.clone() if use_padded_mask else loss_mask_nt,
            "response_attention_mask": response_attn_mask.clone() if use_padded_mask else None,
        }
        out = mf.gptmodel_forward_model_engine(
            model=model,
            input_ids=input_ids,
            multi_modal_inputs={},
            logits_processor=_local_logits_processor,
            logits_processor_args=lp_args,
            pad_to_length_bucket=32,
            response_only_logits=sparse,
        )
        td = TensorDict(
            {
                "prompts": prompts_nt,
                "responses": responses_nt,
                "response_mask": loss_mask_nt,
            },
            batch_size=[len(prompts)],
        )
        lp_padded = no_padding_2_padding(out["log_probs"], td)
        ent_padded = no_padding_2_padding(out["entropy"], td)
        sp2_nested = response_from_nested(out["sum_pi_squared"], loss_mask_nt)

        mask_padded = padded_loss_mask.to(torch.float64)
        loss = (
            (lp_padded * mask_padded * weights[:max_r]).sum()
            + 0.1 * (ent_padded * mask_padded).sum()
            + 0.05 * (sp2_nested.values() * loss_mask_nt.values().to(torch.float64)).sum()
        )
        loss.backward()
        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
        return (
            out,
            lp_padded * mask_padded,
            ent_padded * mask_padded,
            loss.detach(),
            grads,
            model.output_layer.last_input_rows,
        )

    _, dense_lp, dense_ent, dense_loss, dense_grads, dense_rows = _run_case(sparse=False, use_padded_mask=False)
    _, sparse_lp, sparse_ent, sparse_loss, sparse_grads, sparse_rows = _run_case(sparse=True, use_padded_mask=False)
    _, padded_lp, padded_ent, padded_loss, padded_grads, padded_rows = _run_case(sparse=True, use_padded_mask=True)

    assert dense_rows >= 32
    assert sparse_rows == expected_active
    assert padded_rows == expected_active

    torch.testing.assert_close(sparse_lp, dense_lp, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(sparse_ent, dense_ent, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(sparse_loss, dense_loss, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(padded_lp, dense_lp, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(padded_ent, dense_ent, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(padded_loss, dense_loss, rtol=1e-12, atol=1e-12)

    for name in dense_grads:
        torch.testing.assert_close(sparse_grads[name], dense_grads[name], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(padded_grads[name], dense_grads[name], rtol=1e-12, atol=1e-12)


def test_sft_full_sequence_loss_mask_equivalence(mcore_models):
    """SFT full-sequence loss_mask (R_b == L_b with left-shifted flattened loss_mask) matches dense SFT loss."""
    _, mf, _ = mcore_models
    torch.manual_seed(19)
    vocab_size = 23

    seqs = [
        torch.tensor([1, 5, 9, 13, 17, 21], dtype=torch.long),
        torch.tensor([2, 6, 10, 14], dtype=torch.long),
    ]
    # Full-length SFT masks (prompt 0s, supervised response 1s)
    sft_masks = [
        torch.tensor([0, 0, 1, 1, 0, 1], dtype=torch.bool),
        torch.tensor([0, 1, 1, 1], dtype=torch.bool),
    ]
    input_ids = torch.nested.nested_tensor(seqs, layout=torch.jagged)
    loss_mask = torch.nested.nested_tensor(sft_masks, layout=torch.jagged)
    base_model = _ToyTHDGPTModel(vocab_size=vocab_size, hidden_size=10)

    def _run_sft(sparse: bool):
        model = _ToyTHDGPTModel(vocab_size=vocab_size, hidden_size=10)
        model.load_state_dict(base_model.state_dict())
        out = mf.gptmodel_forward_model_engine(
            model=model,
            input_ids=input_ids,
            multi_modal_inputs={},
            logits_processor=_local_logits_processor,
            logits_processor_args={
                "label": input_ids.clone(),
                "temperature": _expand_temperature_as_nested([1.0, 1.0], input_ids),
                "loss_mask": loss_mask,
                "response_attention_mask": None,
            },
            response_only_logits=sparse,
        )
        # Match verl.workers.utils.losses.sft_loss exact formula
        shifted_mask = torch.roll(loss_mask.values(), shifts=-1, dims=0).to(torch.float64)
        loss = -(out["log_probs"].values() * shifted_mask).sum()
        loss.backward()
        return (
            loss.detach(),
            {k: p.grad.detach().clone() for k, p in model.named_parameters()},
            model.output_layer.last_input_rows,
        )

    dense_loss, dense_grads, dense_rows = _run_sft(sparse=False)
    sparse_loss, sparse_grads, sparse_rows = _run_sft(sparse=True)

    assert dense_rows == 10
    assert sparse_rows == 6
    torch.testing.assert_close(sparse_loss, dense_loss, rtol=1e-12, atol=1e-12)
    for k in dense_grads:
        torch.testing.assert_close(sparse_grads[k], dense_grads[k], rtol=1e-12, atol=1e-12)


def test_all_zero_loss_mask_microbatch_preserves_zero_grad_autograd(mcore_models):
    """An all-zero loss_mask micro-batch runs 1 placeholder row, returns exact zeros, and backpropagates zero grads."""
    _, mf, _ = mcore_models
    torch.manual_seed(31)

    input_ids = torch.nested.nested_tensor(
        [torch.tensor([1, 2, 3, 4, 5]), torch.tensor([6, 7, 8, 9])],
        layout=torch.jagged,
    )
    zero_mask = torch.nested.nested_tensor(
        [torch.tensor([0, 0, 0], dtype=torch.bool), torch.tensor([0, 0], dtype=torch.bool)],
        layout=torch.jagged,
    )
    model = _ToyTHDGPTModel(vocab_size=17, hidden_size=8)
    out = mf.gptmodel_forward_model_engine(
        model=model,
        input_ids=input_ids,
        multi_modal_inputs={},
        logits_processor=_local_logits_processor,
        logits_processor_args={
            "label": input_ids.clone(),
            "temperature": _expand_temperature_as_nested([1.0, 1.0], input_ids),
            "loss_mask": zero_mask,
            "response_attention_mask": None,
        },
        response_only_logits=True,
    )

    assert model.output_layer.last_input_rows == 1
    assert out["log_probs"].values().requires_grad
    assert torch.count_nonzero(out["log_probs"].values()).item() == 0
    assert torch.count_nonzero(out["entropy"].values()).item() == 0

    loss = out["log_probs"].values().sum() + out["entropy"].values().sum()
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None
        assert torch.count_nonzero(p.grad).item() == 0


def test_tp2_sequence_parallel_output_layer_forward_backward_equivalence(mcore_models, monkeypatch):
    """Simulated TP=2 + sequence_parallel=True ColumnParallelLinear produces exact log-probs, dHidden, and dWeight."""
    rol, _, _ = mcore_models
    torch.manual_seed(42)

    t_padded = 12
    tp_size = 2
    chunk = t_padded // tp_size
    hidden_size = 8
    vocab_size = 20
    half_v = vocab_size // tp_size
    s_idx = torch.tensor([1, 4, 7, 10], dtype=torch.long)

    full_hidden = torch.randn(t_padded, 1, hidden_size, dtype=torch.float64)
    full_weight = torch.randn(vocab_size, hidden_size, dtype=torch.float64) * 0.1
    full_labels = torch.randint(0, vocab_size, (t_padded,), dtype=torch.long)

    # Ground-truth dense TP=1 reference summed only on s_idx
    ref_h = full_hidden.clone().requires_grad_(True)
    ref_w = full_weight.clone().requires_grad_(True)
    ref_logits = F.linear(ref_h[:, 0, :], ref_w)  # [T, V]
    ref_lp = F.log_softmax(ref_logits, dim=-1).gather(-1, full_labels.unsqueeze(-1)).squeeze(-1)
    ref_loss = (ref_lp[s_idx] * torch.tensor([0.5, -1.2, 0.8, 1.5], dtype=torch.float64)).sum()
    ref_loss.backward()

    # Simulate 2 TP ranks synchronously inside one CPU graph using custom autograd collectives:
    # _GatherSPPairall-gathers [chunk, 1, H] x 2 -> [T, 1, H] in forward; splits in backward when
    # tensor_parallel_output_grad=False. _CopyToTPPair is identity in forward and sums grads across the 2 shards
    # in backward (exact Megatron ColumnParallelLinear + copy_to_tensor_model_parallel_region semantics).
    peer_state: dict = {}

    class _GatherSPFromRank(torch.autograd.Function):
        @staticmethod
        def forward(ctx, local_in: torch.Tensor, rank: int, tp_out_grad: bool):
            ctx.rank = rank
            ctx.tp_out_grad = tp_out_grad
            other = peer_state["in_1" if rank == 0 else "in_0"].detach()
            parts = [local_in, other] if rank == 0 else [other, local_in]
            return torch.cat(parts, dim=0)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            assert ctx.tp_out_grad is False
            start = ctx.rank * chunk
            return grad_out[start : start + chunk], None, None

    class _SimulatedTPColumnParallelOutputLayer(torch.nn.Module):
        def __init__(self, rank: int, w_shard: torch.Tensor):
            super().__init__()
            self.rank = rank
            self.weight = torch.nn.Parameter(w_shard.clone())
            self.sequence_parallel = True
            self.tp_group = "sim_tp2"
            self.projected_rows: int | None = None

        def forward(self, input_: torch.Tensor, weight: torch.Tensor | None = None, runtime_gather_output=None):
            assert not self.sequence_parallel, "sparse wrapper must disable sequence_parallel during inner GEMM"
            self.projected_rows = int(input_.shape[0])
            w = self.weight if weight is None else weight
            return F.linear(input_, w), None

    h0 = full_hidden[:chunk].clone().requires_grad_(True)
    h1 = full_hidden[chunk:].clone().requires_grad_(True)
    peer_state["in_0"] = h0
    peer_state["in_1"] = h1

    m0 = SimpleNamespace(post_process=True, output_layer=_SimulatedTPColumnParallelOutputLayer(0, full_weight[:half_v]))
    m1 = SimpleNamespace(post_process=True, output_layer=_SimulatedTPColumnParallelOutputLayer(1, full_weight[half_v:]))

    active_rank = {"r": 0}
    monkeypatch.setattr(
        rol,
        "gather_from_sequence_parallel_region",
        lambda x, tensor_parallel_output_grad=True, **kw: _GatherSPFromRank.apply(
            x, active_rank["r"], tensor_parallel_output_grad
        ),
    )

    active_rank["r"] = 0
    with rol.sparse_thd_output_layer_context(m0, s_idx) as st0:
        out0, _ = m0.output_layer(h0)
    assert st0["invoked"] is True
    assert m0.output_layer.sequence_parallel is True
    assert m0.output_layer.projected_rows == s_idx.numel()

    active_rank["r"] = 1
    with rol.sparse_thd_output_layer_context(m1, s_idx) as st1:
        out1, _ = m1.output_layer(h1)
    assert st1["invoked"] is True
    assert m1.output_layer.sequence_parallel is True
    assert m1.output_layer.projected_rows == s_idx.numel()

    # Combine vocab-parallel logits across TP=2 (equivalent to vocab_parallel_cross_entropy all-reduces)
    # and sum dInput across both TP shards (equivalent to copy_to_tensor_model_parallel_region backward all-reduce).
    sparse_logits_full_vocab = torch.cat([out0[:, 0, :], out1[:, 0, :]], dim=-1)  # [K, V]
    sparse_lp = F.log_softmax(sparse_logits_full_vocab, dim=-1).gather(-1, full_labels[s_idx].unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(sparse_lp, ref_lp[s_idx], rtol=1e-12, atol=1e-12)

    sparse_loss = (sparse_lp * torch.tensor([0.5, -1.2, 0.8, 1.5], dtype=torch.float64)).sum()
    sparse_loss.backward()

    # Weight shard gradients on each TP rank match dense reference weight shard gradients directly;
    # hidden shard gradients sum contributions from both TP ranks (all-reduce on [K, 1, H] then split).
    torch.testing.assert_close(m0.output_layer.weight.grad, ref_w.grad[:half_v], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(m1.output_layer.weight.grad, ref_w.grad[half_v:], rtol=1e-12, atol=1e-12)

    # Because _GatherSPFromRank detached the peer shard in forward, each rank's h_r.grad holds its local split
    # of its own shard's contribution; summing across TP ranks mirrors copy_to_tensor_model_parallel_region all_reduce.
    # Re-run with shared input graph to verify the combined TP all-reduce gradient on h0 and h1:
    h0_shared = full_hidden[:chunk].clone().requires_grad_(True)
    h1_shared = full_hidden[chunk:].clone().requires_grad_(True)
    m0.output_layer.zero_grad()
    m1.output_layer.zero_grad()

    monkeypatch.setattr(
        rol,
        "gather_from_sequence_parallel_region",
        lambda x, tensor_parallel_output_grad=True, **kw: torch.cat([h0_shared, h1_shared], dim=0),
    )
    with rol.sparse_thd_output_layer_context(m0, s_idx):
        o0, _ = m0.output_layer(h0_shared)
    with rol.sparse_thd_output_layer_context(m1, s_idx):
        o1, _ = m1.output_layer(h1_shared)
    lp2 = (
        F.log_softmax(torch.cat([o0[:, 0, :], o1[:, 0, :]], dim=-1), dim=-1)
        .gather(-1, full_labels[s_idx].unsqueeze(-1))
        .squeeze(-1)
    )
    ((lp2 * torch.tensor([0.5, -1.2, 0.8, 1.5], dtype=torch.float64)).sum()).backward()

    torch.testing.assert_close(h0_shared.grad, ref_h.grad[:chunk], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(h1_shared.grad, ref_h.grad[chunk:], rtol=1e-12, atol=1e-12)
