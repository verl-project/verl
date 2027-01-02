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
"""CPU parity tests for TorchTitan's packed score centering and context parallel autograd."""

import importlib
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Barrier
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tensordict import TensorDict
from torch.distributed.tensor.experimental._context_parallel._load_balancer import _HeadTailLoadBalancer

from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.score_centering import (
    _slice_torchtitan_cp_tensor,
    score_centering_ppo_loss,
    topk_log_probs_from_logits,
)
from verl.utils.logger.metric import Metric
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import no_padding_2_padding
from verl.workers.config import ActorConfig, PolicyLossConfig
from verl.workers.engine import EngineRegistry

SC_KEYS = {
    "sc_correction",
    "sc_log_support_mass",
    "sc_sampler_head_mass",
    "sc_train_head_mass",
    "sc_support_aligned",
    "sc_sampler_tail_mass",
    "sc_support_unknown",
}


def _loss(rule="reinforce", strategy="torchtitan", centered=True, kl=False):
    correction = RolloutCorrectionConfig(
        bypass_mode=True,
        loss_type="ppo_clip" if rule == "ppo_clip" else "reinforce",
        rollout_is="token" if rule in ("tis", "icepop") else None,
        rollout_is_threshold="0.5_5.0" if rule == "icepop" else 2.0,
        score_centering=centered,
    )
    config = ActorConfig(
        strategy=strategy,
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        policy_loss=PolicyLossConfig(loss_mode="bypass_mode", rollout_correction=correction),
        use_kl_loss=kl,
        kl_loss_type="k3",
        kl_loss_coef=0.3,
        entropy_coeff=0.02,
    )
    return partial(score_centering_ppo_loss, config)


def _batch(receipt="mixed", prompts=(2, 4, 1), responses=(3, 2, 3), seed=13, on_policy=False):
    """Sampled tokens are always in the recorded head, including on truncated rows."""
    rng = torch.Generator().manual_seed(seed)
    lengths = [p + r for p, r in zip(prompts, responses, strict=True)]
    n, vocab, k = sum(lengths), 17, 5
    tokens = torch.randint(vocab, (n,), generator=rng)
    labels = tokens.roll(-1)
    sampler = torch.randn(n, vocab, generator=rng)
    sampler[torch.arange(n), labels] = sampler.amax(-1) + 0.1
    ids = sampler.topk(k, dim=-1).indices.int()
    head = topk_log_probs_from_logits(sampler, ids)
    complete = torch.arange(n) % 2 == 0 if receipt == "mixed" else torch.full((n,), bool(receipt))
    head[complete, -1] = -torch.inf
    head[complete] = head[complete].log_softmax(-1)
    if receipt == "mixed":
        # Unit mass without a receipt must still count toward sc_support_unknown.
        head[1::4] = head[1::4].log_softmax(-1)

    def nested(rows):
        return torch.nested.as_nested_tensor(list(rows), layout=torch.jagged)

    rows = tokens.split(lengths)
    data = TensorDict(
        {
            "input_ids": nested(rows),
            "position_ids": nested(torch.arange(length) for length in lengths),
            "prompts": nested(row[:p] for row, p in zip(rows, prompts, strict=True)),
            "responses": nested(row[p:] for row, p in zip(rows, prompts, strict=True)),
            "response_mask": nested(torch.ones(r, dtype=torch.bool) for r in responses),
            "advantages": nested((torch.arange(sum(responses)) % 3 - 1).float().split(responses)),
            "rollout_topk_ids": nested(ids.split(lengths)),
            "rollout_topk_log_probs": nested(head.split(lengths)),
        },
        batch_size=[len(lengths)],
    )
    if receipt is not None:
        data["rollout_support_complete"] = nested(complete.split(lengths))
    data["old_log_probs"] = no_padding_2_padding(head[:, 0], data)
    data["ref_log_prob"] = data["old_log_probs"] - 0.25
    tu.assign_non_tensor(
        data,
        dp_size=1,
        batch_num_tokens=sum(responses),
        global_batch_size=len(lengths),
        score_centering=True,
        temperature=1.0,
    )
    return data, sampler if on_policy else torch.randn(n, vocab, generator=rng)


def _indices(length, size, layout):
    if layout == "headtail" and size > 1:
        return _HeadTailLoadBalancer(length, size, "cpu")._generate_indices(restore=False)[0].long()
    return torch.arange(length)


def _run_hook(data, initial, loss, *, size=1, layout="contiguous", bucket=None, pad=None, fused=False, poison=False):
    n = len(initial)
    alignment = math.lcm(bucket or 1, size * (2 if size > 1 and layout == "headtail" else 1))
    extra = (-n) % alignment if pad is None else pad
    logits = torch.nn.functional.pad(initial, (0, 0, 0, extra))
    if poison:
        logits[n:, :5] = torch.tensor([torch.nan, torch.inf, -torch.inf, 1e30, -1e30])
    logits.requires_grad_()
    order = _indices(len(logits), size, layout)
    if fused:
        ids = torch.nn.functional.pad(data["rollout_topk_ids"].values(), (0, 0, 0, extra))
        inputs = topk_log_probs_from_logits(logits, ids)
    else:
        inputs = logits
    shards = []
    for rank, index in enumerate(order.chunk(size)):
        local = inputs[index].unsqueeze(0)
        shards.append(
            loss(
                data=data,
                student_logits=None if fused else local,
                student_topk_log_probs=local if fused else None,
                local_cp_size=size,
                cp_rank=rank,
                cp_layout=layout,
                pad_to_length_bucket=bucket,
                pad_size=pad,
            )
        )
    assert all(shard.keys() == SC_KEYS for shard in shards)
    restore = order.argsort()[:n]
    full = {key: torch.cat([shard[key][0] for shard in shards])[restore] for key in SC_KEYS}
    (full["sc_correction"] + 0.37 * full["sc_log_support_mass"]).sum().backward()
    return full, logits.grad[:n]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("receipt", [None, True, False, "mixed"])
@pytest.mark.parametrize("rule", ["reinforce", "tis", "icepop", "ppo_clip"])
@pytest.mark.parametrize("pad,bucket", [(0, 32), (6, 32), (None, 8)])
@pytest.mark.parametrize("fused", [False, True])
def test_processor_matches_fsdp(dtype, receipt, rule, pad, bucket, fused):
    data, initial = _batch(receipt)
    initial = initial.to(dtype)
    expected = _run_hook(data, initial, _loss(rule, "fsdp"))
    actual = _run_hook(data, initial, _loss(rule), pad=pad, bucket=bucket, fused=fused)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("layout", ["headtail", "contiguous"])
def test_shard_matches_pytorch(size, layout):
    packed = torch.arange(48).reshape(1, 24, 2)
    expected = packed[:, _indices(24, size, layout)]
    actual = torch.cat([_slice_torchtitan_cp_tensor(packed, size, rank, layout) for rank in range(size)], dim=1)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("layout", ["headtail", "contiguous"])
@pytest.mark.parametrize("fused", [False, True])
def test_poisoned_padding_isolated(layout, fused):
    data, initial = _batch()
    expected = _run_hook(data, initial, _loss("ppo_clip", "fsdp"))
    actual = _run_hook(data, initial, _loss("ppo_clip"), size=4, layout=layout, bucket=13, fused=fused, poison=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.isfinite(actual[1]).all()
    assert all(torch.isfinite(x).all() for x in actual[0].values())


@pytest.mark.parametrize("seed", range(20))
def test_random_ragged_parity(seed):
    rng = random.Random(seed)
    batch = rng.randint(1, 5)
    data, initial = _batch(
        prompts=[rng.randint(1, 8) for _ in range(batch)],
        responses=[rng.randint(1, 6) for _ in range(batch)],
        seed=seed,
    )
    rule = rng.choice(["reinforce", "ppo_clip"])
    expected = _run_hook(data, initial, _loss(rule, "fsdp"))
    actual = _run_hook(
        data,
        initial,
        _loss(rule),
        size=rng.choice([1, 2, 4]),
        layout=rng.choice(["headtail", "contiguous"]),
        bucket=rng.randint(2, 13),
        fused=bool(seed % 2),
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        (dict(local_cp_size=0), "cp_size"),
        (dict(local_cp_size=True), "cp_size"),
        (dict(local_cp_size=1.0), "cp_size"),
        (dict(local_cp_size="2"), "cp_size"),
        (dict(cp_rank=1), "cp_rank"),
        (dict(cp_rank=False), "cp_rank"),
        (dict(local_cp_size=2, cp_rank=0.5), "cp_rank"),
        (dict(local_cp_size=2), "cp_rank"),
        (dict(local_cp_size=2, cp_rank=-1), "cp_rank"),
        (dict(local_cp_size=2, cp_rank=2), "cp_rank"),
        (dict(pad_size=-1), "pad_size"),
        (dict(pad_size=False), "pad_size"),
        (dict(pad_size=1.5), "pad_size"),
        (dict(pad_to_length_bucket=True), "pad_to_length_bucket"),
        (dict(pad_to_length_bucket=0), "pad_to_length_bucket"),
        (dict(pad_to_length_bucket=-2), "pad_to_length_bucket"),
        (dict(local_cp_size=2, cp_rank=0, cp_layout="headtail", pad_size=3), "divisible"),
        (dict(local_cp_size=2, cp_rank=0, cp_layout="contiguous", pad_size=0), "divisible"),
        (dict(pad_size=1), "student_logits"),
    ],
)
def test_invalid_packing(kwargs, message):
    data, initial = _batch()
    with pytest.raises(ValueError, match=message):
        _loss()(data=data, student_logits=initial[None], **kwargs)


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2", "veomni", "megatron", "torchtitan"])
def test_rejects_non_thd_before_backend_dispatch(strategy):
    data, initial = _batch()
    with pytest.raises(NotImplementedError, match="thd"):
        _loss(strategy=strategy)(data=data, student_logits=initial[None], data_format="bshd")


def test_rejects_megatron_layout_and_misaligned_precomputed_head():
    data, initial = _batch()
    with pytest.raises(NotImplementedError, match="cp_layout='zigzag'"):
        _loss()(data=data, student_logits=initial[None], local_cp_size=2, cp_rank=0, cp_layout="zigzag")
    with pytest.raises(ValueError, match="student_topk_log_probs"):
        _loss()(data=data, student_topk_log_probs=initial[None])


@pytest.fixture(scope="module")
def titan():
    """Keep the real engine and gather autograd function. Only stub optional imports."""
    name = "verl.workers.engine.torchtitan"
    try:
        has_torchtitan = importlib.util.find_spec("torchtitan.trainer") is not None
    except ModuleNotFoundError:
        has_torchtitan = False
    if has_torchtitan:
        yield importlib.import_module(f"{name}.transformer_impl")
        return

    with pytest.MonkeyPatch.context() as patch:

        def stub(path, symbols):
            module = ModuleType(f"torchtitan.{path}")
            for symbol in symbols.split():
                setattr(module, symbol, object)
            patch.setitem(sys.modules, module.__name__, module)
            return module

        stub("components.dataloader", "BaseDataLoader").BaseDataLoader = type("BaseDataLoader", (), {"Config": object})
        stub("components.checkpoint", "CheckpointManager")
        stub("components.loss", "CrossEntropyLoss")
        stub("components.optimizer", "LRSchedulersContainer OptimizersContainer ParamGroupConfig")
        stub("config", "CompileConfig ParallelismConfig TrainingConfig")
        stub("distributed", "utils")
        stub("distributed.activation_checkpoint", "FullAC SelectiveAC")
        stub("distributed.context_parallel", "prepare_context_parallel_input")
        stub("distributed.parallel_dims", "ParallelDims")
        stub("trainer", "Trainer")
        stub("models.common.attention", "AttentionMasksType VarlenMetadata create_attention_mask get_causal_mask_mod")

        # Do not leave a stub-backed engine registered for other test modules.
        patch.setattr(EngineRegistry, "register", lambda **kwargs: lambda cls: cls)
        parent = importlib.import_module("verl.workers.engine")
        patch.setattr(parent, "torchtitan", None, raising=False)
        try:
            yield importlib.import_module(f"{name}.transformer_impl")
        finally:
            for suffix in (".transformer_impl", ".utils", ""):
                sys.modules.pop(name + suffix, None)


@pytest.fixture
def engine_factory(titan, monkeypatch):
    monkeypatch.setattr(titan, "get_attention_masks", lambda **kwargs: None)
    monkeypatch.setattr(titan, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(titan, "get_device_id", lambda: "cpu")

    def shard(inputs, labels, kwargs, mesh, device, balancer):
        index = _indices(inputs.size(1), mesh.size, balancer).chunk(mesh.size)[mesh.get_local_rank()]
        kwargs["positions"] = kwargs["positions"][:, index]
        return inputs[:, index], labels[:, index], kwargs

    monkeypatch.setattr(titan, "prepare_context_parallel_input", shard)

    def make(size=1, rank=0, layout="contiguous", bucket=None):
        engine = object.__new__(titan.TorchTitanEngineWithLMHead)
        mesh = SimpleNamespace(size=size, get_local_rank=lambda: rank, get_group=lambda: rank)
        engine.parallel_dims = SimpleNamespace(
            cp=size,
            cp_enabled=size > 1,
            get_mesh=lambda dim: mesh,
            get_optional_mesh=lambda dim: mesh if size > 1 else None,
        )
        engine.engine_config = SimpleNamespace(
            pad_to_length=bucket is not None,
            pad_to_length_bucket=bucket,
            attn_type="flex",
            entropy_checkpointing=False,
            entropy_from_logits_with_chunking=False,
        )
        parallelism = SimpleNamespace(context_parallel_load_balancer=None if layout == "contiguous" else layout)
        engine.trainer = SimpleNamespace(device="cpu", config=SimpleNamespace(parallelism=parallelism))
        engine.get_data_parallel_group = lambda: None
        engine.compute_entropy_from_logits = titan.verl_F.entropy_from_logits
        assert engine.get_context_parallel_rank() == rank
        return engine

    return make


def _engine_step(engine, data, logits, loss_fn, direct=False):
    _, _, _, args = engine.prepare_model_inputs(data)
    temperature = data["temperature"]
    if isinstance(temperature, torch.Tensor) and temperature.ndim:
        assert args["temperature_rmpad"].shape == (len(logits),)
    else:
        assert "temperature_rmpad" not in args
    if direct:
        args.pop("temperature_rmpad", None)

    def process(**kwargs):
        assert kwargs["student_logits"].requires_grad
        local = loss_fn(**kwargs)
        assert local["sc_correction"].requires_grad
        assert torch.isfinite(local["sc_correction"]).all()
        return local

    output = engine.prepare_model_outputs(logits[None], args, data, process)
    loss, metrics = loss_fn(model_output=output, data=data)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    values = {k: v.values().detach() for k, v in output.items()}
    scores = {k: v.aggregate() if isinstance(v, Metric) else v for k, v in metrics.items()}
    return values, loss.detach(), scores, logits.grad


@pytest.mark.parametrize("bucket", [None, 11])
@pytest.mark.parametrize("temperature", [0.8, torch.tensor(0.8), torch.tensor([0.6, 1.1, 1.5])])
@pytest.mark.parametrize("direct", [True, False])
def test_engine_temperature_entropy_and_padding(engine_factory, bucket, temperature, direct):
    data, initial = _batch()
    tu.assign_non_tensor(data, calculate_entropy=True)
    if isinstance(temperature, torch.Tensor) and temperature.ndim:
        data["temperature"] = temperature
        scale = temperature.repeat_interleave(data["input_ids"].offsets().diff())[:, None]
    else:
        tu.assign_non_tensor(data, temperature=temperature)
        scale = temperature
    engine = engine_factory(bucket=bucket)
    pad = (-len(initial)) % (bucket or 1)
    raw = torch.nn.functional.pad(initial, (0, 0, 0, pad), value=torch.nan).requires_grad_()
    actual, loss, _, grad = _engine_step(engine, data, raw, _loss("ppo_clip", kl=True), direct)
    ref = initial.clone().requires_grad_()
    scaled = ref / scale
    log_probs = scaled.log_softmax(-1)
    labels = data["input_ids"].values().roll(-1)
    fsdp = _loss("ppo_clip", "fsdp", kl=True)
    expected = {k: v[0] for k, v in fsdp(data=data, student_logits=scaled[None]).items()}
    expected["log_probs"] = log_probs.gather(-1, labels[:, None]).squeeze(-1)
    expected["entropy"] = -(log_probs.exp() * log_probs).sum(-1)
    nested = {k: torch.nested.nested_tensor_from_jagged(v, data["input_ids"].offsets()) for k, v in expected.items()}
    ref_loss, _ = fsdp(data=data, model_output=nested)
    ref_loss.backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(loss, ref_loss)
    torch.testing.assert_close(grad[: len(initial)], ref.grad)
    assert grad[len(initial) :].count_nonzero() == 0


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("layout", ["headtail", "contiguous"])
@pytest.mark.parametrize("rule", ["reinforce", "ppo_clip"])
@pytest.mark.parametrize("direct", [False, True])
def test_cp_loss_metrics_and_local_backward(titan, engine_factory, monkeypatch, size, layout, rule, direct):
    data, initial = _batch()
    data["temperature"] = torch.tensor([0.75, 1.25, 1.5])
    _check_cp_parity(titan, engine_factory, monkeypatch, data, initial, size, layout, rule=rule, direct=direct)


@pytest.mark.parametrize("layout", ["headtail", "contiguous"])
def test_all_padding_cp_rank(titan, engine_factory, monkeypatch, layout):
    data, initial = _batch(prompts=(1,), responses=(2,))
    size, bucket = 4, 32
    local_length = bucket // size
    assert any(
        engine_factory(size, rank, layout, bucket)._local_pad_size(bucket - len(initial), local_length) == local_length
        for rank in range(size)
    )
    _check_cp_parity(titan, engine_factory, monkeypatch, data, initial, size, layout, bucket=bucket, padding=torch.nan)


def _check_cp_parity(
    titan,
    engine_factory,
    monkeypatch,
    data,
    initial,
    size,
    layout,
    *,
    rule="reinforce",
    direct=False,
    bucket=9,
    padding=torch.inf,
):
    tu.assign_non_tensor(data, calculate_entropy=True)
    reference = _engine_step(engine_factory(), data, initial.clone().requires_grad_(), _loss(rule, kl=True))

    # Synchronize only the collective. The engine restores head-tail order and
    # ContextParallelGather.backward must keep exactly one rank's slice.
    barrier = Barrier(size, timeout=15)
    buffers = [None] * size

    def gather(output, tensor, group):
        buffers[group] = tensor
        barrier.wait()
        output.copy_(torch.cat(buffers))
        barrier.wait()

    dist = SimpleNamespace(
        get_rank=lambda group: group, get_world_size=lambda group: size, all_gather_into_tensor=gather
    )
    utils = sys.modules[titan.ContextParallelGather.__module__]
    monkeypatch.setattr(utils, "torch", SimpleNamespace(distributed=dist))
    alignment = math.lcm(bucket, 2 * size if layout == "headtail" else size)
    padded = torch.nn.functional.pad(initial, (0, 0, 0, (-len(initial)) % alignment), value=padding)
    order = _indices(len(padded), size, layout)

    def run_rank(rank):
        engine = engine_factory(size, rank, layout, bucket)
        index = order.chunk(size)[rank]
        local = padded[index].requires_grad_()
        assert engine._local_pad_size(len(padded) - len(initial), len(local)) == (index >= len(initial)).sum()
        return _engine_step(engine, data, local, _loss(rule, kl=True), direct)

    with ThreadPoolExecutor(max_workers=size) as pool:
        results = list(pool.map(run_rank, range(size)))
    for result in results:
        torch.testing.assert_close(result[:3], reference[:3], atol=1e-6, rtol=0)
    grad = torch.cat([result[3] for result in results])[order.argsort()]
    torch.testing.assert_close(grad[: len(initial)], reference[3], atol=1e-6, rtol=0)
    assert grad[len(initial) :].count_nonzero() == 0


def test_unit_temperature_preserves_leaf_logits(engine_factory):
    data, initial = _batch()
    engine = engine_factory(bucket=16)
    _, _, _, args = engine.prepare_model_inputs(data)
    assert data["temperature"] == 1.0 and args["pad_size"] > 0
    logits = torch.nn.functional.pad(initial[None], (0, 0, 0, args["pad_size"]), value=torch.nan).requires_grad_()
    assert logits.is_leaf
    before = logits.detach().clone()
    output = engine.prepare_model_outputs(logits, args, data, _loss())
    output["sc_correction"].values().sum().backward()
    torch.testing.assert_close(logits, before, equal_nan=True)
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[:, : len(initial)].count_nonzero() > 0
    assert logits.grad[:, len(initial) :].count_nonzero() == 0


def test_single_sample_temperature_with_padding(engine_factory):
    data, _ = _batch(prompts=(1,), responses=(2,))
    data["temperature"] = torch.tensor([0.75])
    _, _, _, args = engine_factory(bucket=4).prepare_model_inputs(data)
    torch.testing.assert_close(args["temperature_rmpad"], torch.tensor([0.75, 0.75, 0.75, 1.0]))


@pytest.mark.parametrize("shape", [(1,), (2,), (3, 1)])
def test_temperature_requires_one_value_per_sample(engine_factory, shape):
    data, _ = _batch()
    with pytest.raises(ValueError, match="one temperature per sample"):
        engine_factory()._pack_temperature(torch.ones(shape), data["input_ids"], pad_size=1)


@pytest.mark.parametrize("layout", ["headtail", "contiguous"])
def test_disabled_preserves_cp_alignment(engine_factory, layout):
    data, _ = _batch(prompts=(1,), responses=(2,))
    tu.assign_non_tensor(data, score_centering=False)
    data["temperature"] = torch.tensor([0.75])
    engine = engine_factory(size=4, layout=layout)
    _, _, _, args = engine.prepare_model_inputs(data)
    assert args["padded_seq_len"] == 8
    assert "temperature_rmpad" not in args


@pytest.mark.parametrize("entropy", [False, True])
def test_disabled_keeps_padded_logits_unmasked(titan, engine_factory, monkeypatch, entropy):
    data, initial = _batch()
    tu.assign_non_tensor(data, score_centering=False, calculate_entropy=entropy, temperature=0.75)
    engine = engine_factory(bucket=16)
    _, _, _, args = engine.prepare_model_inputs(data)
    assert args["pad_size"] > 0
    logits = torch.nn.functional.pad(initial[None], (0, 0, 0, args["pad_size"]), value=3.0).requires_grad_()
    spy = Mock(wraps=titan.logprobs_from_logits)
    monkeypatch.setattr(titan, "logprobs_from_logits", spy)
    processor = Mock()
    output = engine.prepare_model_outputs(logits, args, data, processor)
    processor.assert_not_called()
    torch.testing.assert_close(spy.call_args.kwargs["logits"], logits[0] / 0.75)
    assert spy.call_args.kwargs["inplace_backward"] is (not entropy)
    log_probs = (initial / 0.75).log_softmax(-1)
    labels = data["input_ids"].values().roll(-1)
    expected = {"log_probs": log_probs.gather(-1, labels[:, None]).squeeze(-1)}
    if entropy:
        expected["entropy"] = -(log_probs.exp() * log_probs).sum(-1)
    torch.testing.assert_close({k: v.values() for k, v in output.items()}, expected)


def test_dtensor_full_vocab_before_temperature_scaling(titan, engine_factory):
    data, initial = _batch()
    tu.assign_non_tensor(data, temperature=0.75)
    engine = engine_factory()
    _, _, _, args = engine.prepare_model_inputs(data)
    local = Mock(spec=titan.DTensor)
    local.full_tensor.return_value = initial
    logits = Mock()
    logits.squeeze.return_value = local
    processor = Mock(wraps=_loss())
    engine.prepare_model_outputs(logits, args, data, processor)
    local.full_tensor.assert_called_once_with()
    torch.testing.assert_close(processor.call_args.kwargs["student_logits"], initial[None] / 0.75)


@pytest.mark.parametrize("centered,entropy", [(False, False), (True, False), (False, True), (True, True)])
def test_backward_preserves_shared_logits(titan, engine_factory, monkeypatch, centered, entropy):
    data, initial = _batch()
    tu.assign_non_tensor(data, score_centering=centered, calculate_entropy=entropy)
    engine = engine_factory()
    _, _, _, args = engine.prepare_model_inputs(data)
    loss_fn = _loss(centered=centered)
    original = titan.logprobs_from_logits

    def mutating_logprobs(logits, labels, inplace_backward):
        result = original(logits.clone(), labels, inplace_backward=False)
        if inplace_backward:
            result.register_hook(lambda grad: overwrite(logits, grad))
        return result

    def overwrite(logits, grad):
        with torch.no_grad():
            logits.fill_(torch.nan)
        return grad

    spy = Mock(side_effect=mutating_logprobs)
    monkeypatch.setattr(titan, "logprobs_from_logits", spy)
    raw = initial.clone().requires_grad_()
    outputs = engine.prepare_model_outputs(raw[None], args, data, loss_fn)
    loss, _ = loss_fn(data=data, model_output=outputs)
    loss.backward()
    assert spy.call_args.kwargs["inplace_backward"] is (not (centered or entropy))
    assert torch.isfinite(raw.grad).all()
    assert torch.isfinite(spy.call_args.kwargs["logits"]).all().item() == (centered or entropy)


@pytest.mark.parametrize("on_policy", [True, False])
def test_forward_step_detaches_but_backpropagates(engine_factory, on_policy):
    data, initial = _batch(receipt=None, on_policy=on_policy)
    engine = engine_factory()

    def step(centered):
        raw = initial.clone().requires_grad_()
        engine.model_forward_step = lambda **kwargs: raw[None]
        tu.assign_non_tensor(data, score_centering=centered)
        loss_fn = Mock(wraps=_loss(centered=centered))
        loss, output = engine.forward_step(data, loss_fn, forward_only=False)
        assert loss_fn.call_count == 1 + int(centered)
        if centered:
            assert "student_logits" in loss_fn.call_args_list[0].kwargs
            assert SC_KEYS <= output["model_output"].keys()
        assert all(not value.requires_grad for value in output["model_output"].values())
        assert output["loss"] == loss.item()
        loss.backward()
        return loss.detach(), raw.grad

    pg, pg_grad = step(False)
    sc, sc_grad = step(True)
    if on_policy:
        assert torch.equal(pg, sc)
        assert torch.equal(pg_grad, sc_grad)
    else:
        assert torch.isfinite(sc_grad).all()
        assert (pg_grad - sc_grad).abs().max() > 1e-5


def test_engine_errors(engine_factory):
    data, initial = _batch()
    engine = engine_factory()
    _, _, _, args = engine.prepare_model_inputs(data)
    with pytest.raises(RuntimeError, match="logits_processor_func was not provided"):
        engine.prepare_model_outputs(initial[None], args, data)
    with pytest.raises(ValueError, match="sc_correction"):
        engine.prepare_model_outputs(initial[None], args, data, lambda **kwargs: {"sc_correction": initial[None]})
    with pytest.raises(NotImplementedError, match="context_parallel_load_balancer"):
        engine_factory(size=2, layout="zigzag").prepare_model_inputs(data)
    tu.assign_non_tensor(data, use_remove_padding=False)
    with pytest.raises(ValueError, match="use_remove_padding=True"):
        engine.prepare_model_inputs(data)
    with pytest.raises(ValueError, match="use_remove_padding=True"):
        engine.prepare_model_outputs(initial[None], args, data)
