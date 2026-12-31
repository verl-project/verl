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

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torch.utils._python_dispatch import TorchDispatchMode

import verl.workers.engine.fsdp.transformer_impl as fsdp_impl
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
from verl.workers.engine.fsdp.utils.fsdp_utils import (
    _FSDP2GatherBatchSpec,
    _InFlightBatch,
    _InFlightUnit,
    iter_fsdp2_batched_params,
)


class _ToyDecoderBlock(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, with_buffer: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)
        if with_buffer:
            self.register_buffer("scale", torch.linspace(0.5, 1.5, hidden_size))
            self.register_buffer("non_persistent_buf", torch.arange(hidden_size, dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fc2(torch.relu(self.fc1(self.norm(x))))
        if hasattr(self, "scale"):
            out = out * self.scale.to(out.dtype)
        return out


class _ToyTransformerLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16, tie_weights: bool = True):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                _ToyDecoderBlock(hidden_size, hidden_size * 2, with_buffer=False),
                _ToyDecoderBlock(hidden_size, hidden_size * 2, with_buffer=False),
                # Odd intermediate_size exercises uneven Shard(0) / Shard(1) splits across 2 ranks.
                _ToyDecoderBlock(hidden_size, 11, with_buffer=True),
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(self.final_norm(h))


class _AllGatherCounter(TorchDispatchMode):
    """Count both functional (DTensor.full_tensor) and c10d (dist.all_gather_into_tensor) calls."""

    def __init__(self):
        super().__init__()
        self.functional_calls = 0
        self.dist_calls = 0
        self._orig_dist_all_gather = None

    @property
    def total_calls(self) -> int:
        return self.functional_calls + self.dist_calls

    def __enter__(self):
        super().__enter__()
        self._orig_dist_all_gather = dist.all_gather_into_tensor

        def _counted_all_gather(*args, **kwargs):
            self.dist_calls += 1
            return self._orig_dist_all_gather(*args, **kwargs)

        dist.all_gather_into_tensor = _counted_all_gather
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        dist.all_gather_into_tensor = self._orig_dist_all_gather
        return super().__exit__(exc_type, exc_val, exc_tb)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if "all_gather_into_tensor" in str(func):
            self.functional_calls += 1
        return func(*args, **(kwargs or {}))


def _make_stub_fsdp_engine(module: nn.Module, lora_merge: bool = False) -> FSDPEngine:
    engine = FSDPEngine.__new__(FSDPEngine)
    engine.module = module
    engine._is_offload_param = False
    engine._uses_fsdp2_cpu_offload_policy = True
    engine._rollout_weight_quantizer = None
    engine._is_lora = hasattr(module, "peft_config")
    engine.model_config = SimpleNamespace(
        lora={"merge": lora_merge},
        hf_config=SimpleNamespace(model_type="llama"),
    )
    return engine


def _reference_per_tensor_export(module: nn.Module, device: torch.device) -> dict[str, torch.Tensor]:
    out = {}
    for name, param in module.state_dict().items():
        if isinstance(param, DTensor):
            out[name] = param.to(device, non_blocking=True).full_tensor()
        else:
            out[name] = param
    return out


def _bit_exact_and_collective_count_worker(rank: int, world_size: int, rendezvous_file: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(1234)
        mesh = init_device_mesh("cpu", (world_size,))
        model = _ToyTransformerLM(vocab_size=32, hidden_size=16, tie_weights=True)
        # Keep root, layer 0, and layer 2 in FP32 while layer 1 is BF16,
        # under MixedPrecisionPolicy(param_dtype=torch.bfloat16) + CPUOffloadPolicy.
        model.layers[1].to(torch.bfloat16)

        mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        offload_policy = CPUOffloadPolicy(pin_memory=False)
        for layer in model.layers:
            fully_shard(layer, mesh=mesh, mp_policy=mp_policy, offload_policy=offload_policy)
        fully_shard(model, mesh=mesh, mp_policy=mp_policy, offload_policy=offload_policy)

        fsdp_unit_count = sum(1 for m in model.modules() if isinstance(m, FSDPModule))
        assert fsdp_unit_count == 4  # root + 3 layers

        # 1. Baseline per-parameter DTensor.full_tensor() export & collective count
        ref_counter = _AllGatherCounter()
        with ref_counter:
            ref_weights = _reference_per_tensor_export(model, torch.device("cpu"))
        num_dtensor_entries = sum(1 for v in model.state_dict().values() if isinstance(v, DTensor))
        assert ref_counter.total_calls == num_dtensor_entries

        # 2. Batched FSDP2 export via FSDPEngine._get_per_tensor_param
        engine = _make_stub_fsdp_engine(model)
        batched_counter = _AllGatherCounter()
        with (
            patch.object(fsdp_impl, "get_device_id", return_value=torch.device("cpu")),
            patch.object(fsdp_impl, "log_gpu_memory_usage", lambda *a, **kw: None),
            batched_counter,
        ):
            gen, peft_cfg = engine._get_per_tensor_param()
            assert peft_cfg is None
            # Retain all yielded tensors across iterations to verify no storage invalidation.
            batched_items = list(gen)

        batched_keys = [k for k, _ in batched_items]
        assert batched_keys == list(ref_weights.keys()), "exported key order must match state_dict() exactly"
        batched_weights = dict(batched_items)

        # Contiguous run-length grouping yields 5 runs: root(embed), layers.0, layers.1, layers.2, root(norm+lm_head).
        expected_contiguous_runs = fsdp_unit_count + 1
        assert batched_counter.total_calls == expected_contiguous_runs
        assert batched_counter.total_calls < ref_counter.total_calls

        # Bit-exact check on shape, dtype, device, ownership, and values.
        for name, expected in ref_weights.items():
            actual = batched_weights[name]
            assert actual.shape == expected.shape, name
            assert actual.dtype == expected.dtype, f"{name}: {actual.dtype} != {expected.dtype}"
            assert actual.device == expected.device, name
            assert not actual.requires_grad, name
            assert actual.is_contiguous(), name
            assert actual._base is None, f"{name} unexpectedly aliases a larger buffer"
            assert torch.equal(actual, expected), f"{name} values differ"

        # Explicitly verify MixedPrecisionPolicy(param_dtype=bf16) did NOT truncate FP32 weights.
        assert batched_weights["embed.weight"].dtype == torch.float32
        assert batched_weights["lm_head.weight"].dtype == torch.float32
        assert batched_weights["layers.0.fc1.weight"].dtype == torch.float32
        assert batched_weights["layers.1.fc1.weight"].dtype == torch.bfloat16
        assert batched_weights["layers.2.fc1.weight"].dtype == torch.float32
        assert batched_weights["layers.2.scale"].dtype == torch.float32
        # Tied keys must be bit-identical yet distinct tensors (mutating one does not corrupt the other).
        assert torch.equal(batched_weights["embed.weight"], batched_weights["lm_head.weight"])
        assert batched_weights["embed.weight"].data_ptr() != batched_weights["lm_head.weight"].data_ptr()
    finally:
        dist.destroy_process_group()


def test_fsdp2_batched_export_bit_exact_and_collective_count(tmp_path):
    world_size = 2
    mp.spawn(
        _bit_exact_and_collective_count_worker,
        args=(world_size, str(tmp_path / "rdzv_bit_exact")),
        nprocs=world_size,
        join=True,
    )


def _shard_dim1_and_untied_order_worker(rank: int, world_size: int, rendezvous_file: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(7)
        mesh = init_device_mesh("cpu", (world_size,))
        model = _ToyTransformerLM(vocab_size=22, hidden_size=12, tie_weights=False)

        def shard_placement_fn(param: nn.Parameter):
            # Force Shard(1) whenever dim 1 is divisible by world_size so a single FSDPModule
            # exercises mixed Shard(1) and Shard(0) (including uneven dim-0) in one batched gather.
            if param.ndim >= 2 and param.shape[1] % world_size == 0:
                return Shard(1)
            return Shard(0)

        fully_shard(model.embed, mesh=mesh, shard_placement_fn=shard_placement_fn)
        for layer in model.layers:
            fully_shard(layer, mesh=mesh, shard_placement_fn=shard_placement_fn)
        fully_shard(model.lm_head, mesh=mesh, shard_placement_fn=shard_placement_fn)
        fully_shard(model, mesh=mesh, shard_placement_fn=shard_placement_fn)

        fsdp_unit_count = sum(1 for m in model.modules() if isinstance(m, FSDPModule))
        assert fsdp_unit_count == 6  # embed + 3 layers + lm_head + root(final_norm)

        ref_weights = _reference_per_tensor_export(model, torch.device("cpu"))
        counter = _AllGatherCounter()
        with counter:
            batched_items = list(iter_fsdp2_batched_params(model, model.state_dict(keep_vars=True), device="cpu"))

        assert counter.total_calls == fsdp_unit_count
        # When embed and lm_head are separate FSDPModules, unit order matches state_dict() order exactly.
        assert [k for k, _ in batched_items] == list(ref_weights.keys())
        for name, actual in batched_items:
            expected = ref_weights[name]
            assert actual.dtype == expected.dtype, name
            assert actual.shape == expected.shape, name
            assert torch.equal(actual, expected), name
    finally:
        dist.destroy_process_group()


def test_fsdp2_batched_export_shard_dim1_and_untied_order(tmp_path):
    world_size = 2
    mp.spawn(
        _shard_dim1_and_untied_order_worker,
        args=(world_size, str(tmp_path / "rdzv_dim1")),
        nprocs=world_size,
        join=True,
    )


def _mixed_dtypes_within_single_unit_worker(rank: int, world_size: int, rendezvous_file: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(99)
        mesh = init_device_mesh("cpu", (world_size,))
        block = _ToyDecoderBlock(hidden_size=14, intermediate_size=9, with_buffer=True)
        # Mix FP32 (norm) and BF16 (fc1, fc2) inside the SAME FSDPModule unit.
        block.fc1.to(torch.bfloat16)
        block.fc2.to(torch.bfloat16)
        fully_shard(block, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))

        ref_weights = _reference_per_tensor_export(block, torch.device("cpu"))
        counter = _AllGatherCounter()
        with counter:
            batched_items = list(iter_fsdp2_batched_params(block, block.state_dict(keep_vars=True), device="cpu"))

        assert counter.total_calls == 1
        assert [k for k, _ in batched_items] == list(ref_weights.keys())
        batched = dict(batched_items)
        for name, expected in ref_weights.items():
            assert batched[name].dtype == expected.dtype, name
            assert torch.equal(batched[name], expected), name
    finally:
        dist.destroy_process_group()


def test_fsdp2_batched_export_mixed_dtypes_within_same_unit(tmp_path):
    world_size = 2
    mp.spawn(
        _mixed_dtypes_within_single_unit_worker,
        args=(world_size, str(tmp_path / "rdzv_mixed")),
        nprocs=world_size,
        join=True,
    )


def _early_break_and_training_recovery_worker(rank: int, world_size: int, rendezvous_file: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(2026)
        mesh = init_device_mesh("cpu", (world_size,))
        model = _ToyTransformerLM(vocab_size=24, hidden_size=16, tie_weights=True)
        mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        offload_policy = CPUOffloadPolicy(pin_memory=False)
        for layer in model.layers:
            fully_shard(layer, mesh=mesh, mp_policy=mp_policy, offload_policy=offload_policy)
        fully_shard(model, mesh=mesh, mp_policy=mp_policy, offload_policy=offload_policy)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        engine = _make_stub_fsdp_engine(model)

        # Break early after the first parameter (while unit 1 prefetch is in flight) and close generator.
        with (
            patch.object(fsdp_impl, "get_device_id", return_value=torch.device("cpu")),
            patch.object(fsdp_impl, "log_gpu_memory_usage", lambda *a, **kw: None),
        ):
            gen, _ = engine._get_per_tensor_param()
            first_name, first_tensor = next(gen)
            assert first_name and first_tensor.numel() > 0
            assert torch.is_grad_enabled(), "generator must not leak no_grad() into consumer"
            gen.close()

        # Verify model FSDP2 state is completely healthy: run forward + backward + optimizer.step().
        input_ids = torch.randint(0, 24, (2, 4))
        logits = model(input_ids)
        loss = logits.float().pow(2).mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Verify a full export after the training step matches state_dict() + full_tensor() bit-for-bit.
        ref_after = _reference_per_tensor_export(model, torch.device("cpu"))
        with (
            patch.object(fsdp_impl, "get_device_id", return_value=torch.device("cpu")),
            patch.object(fsdp_impl, "log_gpu_memory_usage", lambda *a, **kw: None),
        ):
            gen_after, _ = engine._get_per_tensor_param()
            batched_after_items = list(gen_after)

        assert [k for k, _ in batched_after_items] == list(ref_after.keys())
        batched_after = dict(batched_after_items)
        for name, expected in ref_after.items():
            assert batched_after[name].dtype == expected.dtype, name
            assert torch.equal(batched_after[name], expected), name
    finally:
        dist.destroy_process_group()


def test_fsdp2_batched_export_early_break_and_close_training_recovery(tmp_path):
    world_size = 2
    mp.spawn(
        _early_break_and_training_recovery_worker,
        args=(world_size, str(tmp_path / "rdzv_recovery")),
        nprocs=world_size,
        join=True,
    )


def _lora_base_and_adapter_worker(rank: int, world_size: int, rendezvous_file: str):
    peft = pytest.importorskip("peft")
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(55)
        mesh = init_device_mesh("cpu", (world_size,))
        base = _ToyTransformerLM(vocab_size=24, hidden_size=16, tie_weights=False)
        model = peft.get_peft_model(base, peft.LoraConfig(r=2, target_modules=["fc1", "fc2"]))

        for layer in model.base_model.model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)

        fsdp_unit_count = sum(1 for m in model.modules() if isinstance(m, FSDPModule))
        assert fsdp_unit_count == 4  # root + 3 layers

        engine = _make_stub_fsdp_engine(model, lora_merge=False)
        counter = _AllGatherCounter()
        with (
            patch.object(fsdp_impl, "get_device_id", return_value=torch.device("cpu")),
            patch.object(fsdp_impl, "log_gpu_memory_usage", lambda *a, **kw: None),
            counter,
        ):
            gen_base, peft_cfg = engine._get_per_tensor_param(layered_summon=False, base_sync_done=False)
            base_weights = dict(gen_base)

        assert peft_cfg is not None
        # Contiguous runs: root(embed), layers.0, layers.1, layers.2, root(final_norm + lm_head).
        assert counter.total_calls == fsdp_unit_count + 1
        # All LoRA adapter weights are excluded from base export; base weights are full tensors.
        assert all("lora_" not in k for k in base_weights)
        assert any(k.endswith(".fc1.base_layer.weight") for k in base_weights)
        for name, tensor in base_weights.items():
            assert not isinstance(tensor, DTensor), name
    finally:
        dist.destroy_process_group()


def test_fsdp2_batched_export_lora_base_compat(tmp_path):
    pytest.importorskip("peft")
    world_size = 2
    mp.spawn(
        _lora_base_and_adapter_worker,
        args=(world_size, str(tmp_path / "rdzv_lora")),
        nprocs=world_size,
        join=True,
    )


def _single_rank_fsdp2_worker(rank: int, world_size: int, rendezvous_file: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(321)
        mesh = init_device_mesh("cpu", (world_size,))
        model = _ToyTransformerLM(vocab_size=24, hidden_size=16, tie_weights=True)
        mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        offload_policy = CPUOffloadPolicy(pin_memory=False)
        for layer in model.layers:
            fully_shard(layer, mesh=mesh, mp_policy=mp_policy, offload_policy=offload_policy)
        fully_shard(model, mesh=mesh, mp_policy=mp_policy, offload_policy=offload_policy)

        ref_weights = _reference_per_tensor_export(model, torch.device("cpu"))
        counter = _AllGatherCounter()
        with counter:
            batched_items = list(iter_fsdp2_batched_params(model, model.state_dict(keep_vars=True), device="cpu"))

        assert counter.total_calls == 0
        assert [k for k, _ in batched_items] == list(ref_weights.keys())
        batched = dict(batched_items)
        for name, expected in ref_weights.items():
            assert batched[name].dtype == expected.dtype, name
            assert torch.equal(batched[name], expected), name
    finally:
        dist.destroy_process_group()


def test_fsdp2_batched_export_single_rank_zero_collectives(tmp_path):
    mp.spawn(
        _single_rank_fsdp2_worker,
        args=(1, str(tmp_path / "rdzv_ws1")),
        nprocs=1,
        join=True,
    )


class _TrackedWork:
    def __init__(self, real_work, waited_counter: list[int], fail_on_wait: bool = False):
        self._real_work = real_work
        self._waited_counter = waited_counter
        self._fail_on_wait = fail_on_wait

    def wait(self):
        self._waited_counter[0] += 1
        if self._real_work is not None:
            self._real_work.wait()
        if self._fail_on_wait:
            raise RuntimeError("injected wait failure")


def _partial_launch_failure_worker(rank: int, world_size: int, rendezvous_file: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        mesh_a = init_device_mesh("cpu", (world_size,))
        # Create a second independent process group so a single FSDPModule unit builds 2 sub-batches.
        pg_b = dist.new_group(list(range(world_size)))
        mesh_b = DeviceMesh.from_group(pg_b, "cpu")

        mod = nn.Linear(8, 8, bias=False)
        fully_shard(mod, mesh=mesh_a)
        p1 = distribute_tensor(torch.arange(16, dtype=torch.float32).reshape(4, 4), mesh_a, [Shard(0)])
        p2 = distribute_tensor(torch.arange(16, dtype=torch.float32).reshape(4, 4), mesh_b, [Shard(0)])
        params = {"p1": p1, "p2": p2}

        launched = [0]
        waited = [0]
        orig_ag = dist.all_gather_into_tensor

        def _failing_second_subbatch(*args, **kwargs):
            if launched[0] == 1:
                raise RuntimeError("injected 2nd sub-batch launch failure")
            launched[0] += 1
            work = orig_ag(*args, **kwargs)
            return _TrackedWork(work, waited)

        with patch.object(dist, "all_gather_into_tensor", side_effect=_failing_second_subbatch):
            gen = iter_fsdp2_batched_params(mod, params, device="cpu")
            with pytest.raises(RuntimeError, match="injected 2nd sub-batch launch failure"):
                next(gen)

        assert launched[0] == 1
        assert waited[0] == 1, "first launched sub-batch handle must be waited when second sub-batch launch fails"
    finally:
        dist.destroy_process_group()


def test_fsdp2_batched_export_partial_unit_launch_failure_cleans_up_inflight_work(tmp_path):
    mp.spawn(
        _partial_launch_failure_worker,
        args=(2, str(tmp_path / "rdzv_partial_fail")),
        nprocs=2,
        join=True,
    )


def test_inflight_unit_wait_and_release_continue_after_error():
    waited_a = [0]
    waited_b = [0]
    dummy_spec = _FSDP2GatherBatchSpec(pg=None, world_size=2, slots=[], total_rank_bytes=0)

    unit = _InFlightUnit(
        batches=[
            _InFlightBatch(
                spec=dummy_spec, all_gather_out=None, send_buf=None, work=_TrackedWork(None, waited_a, True)
            ),
            _InFlightBatch(spec=dummy_spec, all_gather_out=None, send_buf=None, work=_TrackedWork(None, waited_b)),
        ]
    )
    with pytest.raises(RuntimeError, match="injected wait failure"):
        unit.release()
    assert waited_a[0] == 1
    assert waited_b[0] == 1, "subsequent in-flight handles must still be waited if an earlier handle fails"


def _outer_close_cascade_worker(rank: int, world_size: int, rendezvous_file: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(77)
        mesh = init_device_mesh("cpu", (world_size,))
        model = _ToyTransformerLM(vocab_size=24, hidden_size=16, tie_weights=True)
        for layer in model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)

        engine = _make_stub_fsdp_engine(model)

        def _tag_quantizer(weights):
            for name, tensor in weights:
                yield f"q.{name}", tensor

        engine.set_rollout_weight_quantizer(_tag_quantizer)

        launched = [0]
        waited = [0]
        orig_ag = dist.all_gather_into_tensor

        def _tracked_ag(*args, **kwargs):
            launched[0] += 1
            return _TrackedWork(orig_ag(*args, **kwargs), waited)

        with (
            patch.object(dist, "all_gather_into_tensor", side_effect=_tracked_ag),
            patch.object(fsdp_impl, "get_device_id", return_value=torch.device("cpu")),
            patch.object(fsdp_impl, "log_gpu_memory_usage", lambda *a, **kw: None),
        ):
            gen, _ = engine.get_per_tensor_param()
            first_name, _ = next(gen)
            assert first_name == "q.embed.weight"
            # Unit 0 waited, unit 1 prefetch is currently in flight.
            assert launched[0] == 2
            assert waited[0] == 1
            # Closing the outer quantized generator must synchronously cascade through
            # unfuse_moe_params -> iter_fsdp2_batched_params without waiting for GC.
            gen.close()
            assert waited[0] == launched[0] == 2
    finally:
        dist.destroy_process_group()


def test_fsdp2_batched_export_outer_generator_close_cascades_immediately(tmp_path):
    mp.spawn(
        _outer_close_cascade_worker,
        args=(2, str(tmp_path / "rdzv_cascade_close")),
        nprocs=2,
        join=True,
    )


def _byte_budget_worker(rank: int, world_size: int, rendezvous_file: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(123)
        mesh = init_device_mesh("cpu", (world_size,))
        model = _ToyTransformerLM(vocab_size=24, hidden_size=16, tie_weights=False)
        for layer in model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)

        # Each layer has ~2.5 KiB of FP32 params; embed/lm_head are 24*16*4 = 1536 B.
        # With max_batch_bytes=2048:
        # - Every batched all_gather receive buffer must be <= 2048 B (splitting multi-param units).
        # - Any single tensor > 2048 B falls back to per-tensor full_tensor() without a huge batch buffer.
        # - Adjacent sub-units whose sum > 2048 B must skip prefetch so peak live buffers stay bounded.
        oversized = distribute_tensor(torch.arange(1024, dtype=torch.float32).reshape(32, 32), mesh, [Shard(0)])
        sd = model.state_dict(keep_vars=True)
        sd_with_oversized = dict(sd)
        sd_with_oversized["oversized.weight"] = oversized

        expected_keys = list(sd_with_oversized.keys())
        expected = {
            k: (v.full_tensor().cpu() if isinstance(v, DTensor) else v.detach().cpu())
            for k, v in sd_with_oversized.items()
        }

        max_batch_bytes = 2048
        batched_recv_sizes: list[int] = []
        live_buffer_bytes = [0]
        peak_live_buffer_bytes = [0]
        live_buffers = [0]
        peak_live_buffers = [0]
        orig_ag = dist.all_gather_into_tensor
        orig_batch_release = _InFlightBatch.release

        def _budget_ag(output_tensor, input_tensor, *args, **kwargs):
            # Track actual receive-buffer lifetime from allocation/launch until _InFlightBatch.release().
            if kwargs.get("async_op") and output_tensor.dtype == torch.uint8:
                nbytes = output_tensor.numel()
                batched_recv_sizes.append(nbytes)
                live_buffer_bytes[0] += nbytes
                live_buffers[0] += 1
                peak_live_buffer_bytes[0] = max(peak_live_buffer_bytes[0], live_buffer_bytes[0])
                peak_live_buffers[0] = max(peak_live_buffers[0], live_buffers[0])
            return orig_ag(output_tensor, input_tensor, *args, **kwargs)

        def _tracked_batch_release(self):
            buf = self.all_gather_out
            try:
                return orig_batch_release(self)
            finally:
                if buf is not None and buf.dtype == torch.uint8:
                    live_buffer_bytes[0] -= buf.numel()
                    live_buffers[0] -= 1

        with (
            patch.object(dist, "all_gather_into_tensor", side_effect=_budget_ag),
            patch.object(_InFlightBatch, "release", _tracked_batch_release),
        ):
            got = list(
                iter_fsdp2_batched_params(model, sd_with_oversized, device="cpu", max_batch_bytes=max_batch_bytes)
            )

        assert [k for k, _ in got] == expected_keys
        for k, t in got:
            assert torch.equal(t.cpu(), expected[k]), f"mismatch on {k}"
        assert batched_recv_sizes, "expected batched gathers for parameters within budget"
        assert max(batched_recv_sizes) <= max_batch_bytes
        assert peak_live_buffer_bytes[0] <= max_batch_bytes
        assert live_buffer_bytes[0] == 0 and live_buffers[0] == 0

        # Also verify that an unclassified fallback + batched pair exceeding max_batch_bytes splits
        # into separate sub-units (whether fallback comes before or after batched), while a pair
        # that fits stays together.
        fb_param = distribute_tensor(torch.arange(384, dtype=torch.float32).reshape(24, 16), mesh, [Shard(0)])  # 1536 B
        b_param = distribute_tensor(torch.arange(384, dtype=torch.float32).reshape(24, 16), mesh, [Shard(0)])  # 1536 B
        orig_classify = fsdp_impl.iter_fsdp2_batched_params.__globals__["_classify_dtensor_for_batch"]
        build_units = fsdp_impl.iter_fsdp2_batched_params.__globals__["_build_fsdp2_export_units"]

        def _mark_fb(param):
            return None if param is fb_param else orig_classify(param)

        with patch("verl.workers.engine.fsdp.utils.fsdp_utils._classify_dtensor_for_batch", side_effect=_mark_fb):
            split_fb_first = build_units(model, {"fb": fb_param, "b": b_param}, max_batch_bytes=2048)
            split_b_first = build_units(model, {"b": b_param, "fb": fb_param}, max_batch_bytes=2048)
            merged_fits = build_units(model, {"fb": fb_param, "b": b_param}, max_batch_bytes=4096)
        assert len(split_fb_first) == 2 and all(u.memory_bytes <= 2048 for u in split_fb_first)
        assert len(split_b_first) == 2 and all(u.memory_bytes <= 2048 for u in split_b_first)
        assert len(merged_fits) == 1 and merged_fits[0].memory_bytes <= 4096

        # Finally verify that within a generous budget, depth-1 prefetch DOES overlap two live buffers.
        batched_recv_sizes.clear()
        live_buffer_bytes[0] = 0
        peak_live_buffer_bytes[0] = 0
        live_buffers[0] = 0
        peak_live_buffers[0] = 0
        with (
            patch.object(dist, "all_gather_into_tensor", side_effect=_budget_ag),
            patch.object(_InFlightBatch, "release", _tracked_batch_release),
        ):
            _ = list(iter_fsdp2_batched_params(model, sd, device="cpu", max_batch_bytes=64 * 1024))
        assert peak_live_buffers[0] >= 2, "within-budget adjacent units should overlap via depth-1 prefetch"
        assert live_buffer_bytes[0] == 0 and live_buffers[0] == 0
    finally:
        dist.destroy_process_group()


def test_fsdp2_batched_export_byte_budget_splits_and_bounds_prefetch(tmp_path):
    mp.spawn(
        _byte_budget_worker,
        args=(2, str(tmp_path / "rdzv_byte_budget")),
        nprocs=2,
        join=True,
    )


def _cross_pg_ordering_worker(rank: int, world_size: int, rendezvous_file: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        mesh_a = init_device_mesh("cpu", (world_size,))
        pg_a = mesh_a.get_group(0)
        pg_b = dist.new_group(list(range(world_size)))
        mesh_b = DeviceMesh.from_group(pg_b, "cpu")
        assert pg_a is not pg_b

        # Case 1: Single unit with two different process groups must wait pg_a before issuing on pg_b.
        mod = nn.Linear(8, 8, bias=False)
        fully_shard(mod, mesh=mesh_a)
        p_a = distribute_tensor(torch.arange(16, dtype=torch.float32).reshape(4, 4), mesh_a, [Shard(0)])
        p_b = distribute_tensor(torch.arange(16, dtype=torch.float32).reshape(4, 4) + 100, mesh_b, [Shard(0)])

        events: list[tuple[str, str]] = []
        orig_ag = dist.all_gather_into_tensor

        def _pg_label(group) -> str:
            if group is pg_a:
                return "pg_a"
            if group is pg_b:
                return "pg_b"
            return "other"

        class _EventWork:
            def __init__(self, inner, label: str):
                self._inner = inner
                self._label = label
                self._waited = False

            def wait(self):
                if not self._waited:
                    self._waited = True
                    events.append(("wait", self._label))
                if self._inner is not None:
                    return self._inner.wait()
                return None

        def _recording_ag(*args, **kwargs):
            label = _pg_label(kwargs.get("group"))
            events.append(("launch", label))
            work = orig_ag(*args, **kwargs)
            if kwargs.get("async_op"):
                return _EventWork(work, label)
            return work

        with patch.object(dist, "all_gather_into_tensor", side_effect=_recording_ag):
            out1 = list(iter_fsdp2_batched_params(mod, {"p_a": p_a, "p_b": p_b}, device="cpu"))
        assert [k for k, _ in out1] == ["p_a", "p_b"]
        assert torch.equal(out1[0][1], p_a.full_tensor())
        assert torch.equal(out1[1][1], p_b.full_tensor())
        assert events.index(("wait", "pg_a")) < events.index(("launch", "pg_b"))

        # Case 2: Unit 0 has a fallback DTensor on pg_b while Unit 1 prefetches on pg_a ->
        # Unit 1's pg_a work must be waited before the fallback full_tensor() on pg_b runs.
        events.clear()
        wrapper = nn.Module()
        wrapper.u0 = nn.Linear(4, 4, bias=False)
        wrapper.u1 = nn.Linear(4, 4, bias=False)
        fully_shard(wrapper.u0, mesh=mesh_a)
        fully_shard(wrapper.u1, mesh=mesh_a)

        # Make u0's tensor an oversized/fallback DTensor on pg_b via a 2D mesh or tiny budget,
        # while u1 uses pg_a (batched). Use max_batch_bytes=None with a fallback subclass on pg_b.
        u0_base = distribute_tensor(torch.arange(16, dtype=torch.float32).reshape(4, 4), mesh_a, [Shard(0)])
        u0_fallback_b = distribute_tensor(torch.arange(16, dtype=torch.float32).reshape(4, 4) + 50, mesh_b, [Shard(0)])
        u1_a = distribute_tensor(torch.arange(16, dtype=torch.float32).reshape(4, 4) + 200, mesh_a, [Shard(0)])

        orig_classify = fsdp_impl.iter_fsdp2_batched_params.__globals__["_classify_dtensor_for_batch"]
        orig_full_tensor = DTensor.full_tensor

        def _force_fallback_b(param):
            if param is u0_fallback_b:
                return None
            return orig_classify(param)

        def _recording_full_tensor(self, *args, **kwargs):
            events.append(("fallback_full_tensor", "called"))
            return orig_full_tensor(self, *args, **kwargs)

        with (
            patch.object(dist, "all_gather_into_tensor", side_effect=_recording_ag),
            patch.object(DTensor, "full_tensor", _recording_full_tensor),
            patch(
                "verl.workers.engine.fsdp.utils.fsdp_utils._classify_dtensor_for_batch", side_effect=_force_fallback_b
            ),
        ):
            out2 = list(
                iter_fsdp2_batched_params(
                    wrapper,
                    {"u0.weight": u0_base, "u0.fallback_b": u0_fallback_b, "u1.weight": u1_a},
                    device="cpu",
                )
            )
        assert [k for k, _ in out2] == ["u0.weight", "u0.fallback_b", "u1.weight"]
        assert torch.equal(out2[1][1], u0_fallback_b.full_tensor())
        assert torch.equal(out2[2][1], u1_a.full_tensor())
        # Cross-PG fallback: u0 (pg_a) -> wait u0 -> prefetch u1 (pg_a) ->
        # wait u1 (pg_a) BEFORE u0.fallback_b runs full_tensor().
        second_pg_a_launch = [i for i, ev in enumerate(events) if ev == ("launch", "pg_a")][1]
        second_pg_a_wait = [i for i, ev in enumerate(events) if ev == ("wait", "pg_a")][1]
        fallback_idx = events.index(("fallback_full_tensor", "called"))
        assert second_pg_a_launch < second_pg_a_wait < fallback_idx, f"events={events}"

        # Case 3: Same-PG fallback on pg_a must NOT add an early wait on pg_a prefetch u1.
        events.clear()
        u0_fallback_a = distribute_tensor(torch.arange(16, dtype=torch.float32).reshape(4, 4) + 60, mesh_a, [Shard(0)])

        def _force_fallback_a(param):
            if param is u0_fallback_a:
                return None
            return orig_classify(param)

        with (
            patch.object(dist, "all_gather_into_tensor", side_effect=_recording_ag),
            patch.object(DTensor, "full_tensor", _recording_full_tensor),
            patch(
                "verl.workers.engine.fsdp.utils.fsdp_utils._classify_dtensor_for_batch", side_effect=_force_fallback_a
            ),
        ):
            out3 = list(
                iter_fsdp2_batched_params(
                    wrapper,
                    {"u0.weight": u0_base, "u0.fallback_a": u0_fallback_a, "u1.weight": u1_a},
                    device="cpu",
                )
            )
        assert [k for k, _ in out3] == ["u0.weight", "u0.fallback_a", "u1.weight"]
        assert torch.equal(out3[1][1], u0_fallback_a.full_tensor())
        second_pg_a_launch_3 = [i for i, ev in enumerate(events) if ev == ("launch", "pg_a")][1]
        second_pg_a_wait_3 = [i for i, ev in enumerate(events) if ev == ("wait", "pg_a")][1]
        fallback_idx_3 = events.index(("fallback_full_tensor", "called"))
        assert second_pg_a_launch_3 < fallback_idx_3 < second_pg_a_wait_3, f"events={events}"
    finally:
        dist.destroy_process_group()


def test_fsdp2_batched_export_waits_before_cross_pg_collectives(tmp_path):
    mp.spawn(
        _cross_pg_ordering_worker,
        args=(2, str(tmp_path / "rdzv_cross_pg")),
        nprocs=2,
        join=True,
    )


def _close_cleanup_error_worker(rank: int, world_size: int, rendezvous_file: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        model = _ToyTransformerLM(vocab_size=24, hidden_size=16, tie_weights=True)
        for layer in model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
        sd = model.state_dict(keep_vars=True)

        orig_ag = dist.all_gather_into_tensor

        # Case 1: Explicit gen.close() must surface cleanup error instead of returning None.
        launch_idx = [0]
        waited = [0]

        def _failing_prefetch_wait(*args, **kwargs):
            launch_idx[0] += 1
            work = orig_ag(*args, **kwargs)
            return _TrackedWork(work, waited, launch_idx[0] == 2)

        with patch.object(dist, "all_gather_into_tensor", side_effect=_failing_prefetch_wait):
            gen = iter_fsdp2_batched_params(model, sd, device="cpu")
            _ = next(gen)
            with pytest.raises(RuntimeError, match="injected wait failure"):
                gen.close()
            assert waited[0] == 2

        # Case 2: Iteration exception via gen.throw() must preserve the iteration exception.
        launch_idx[0] = 0
        waited[0] = 0
        with patch.object(dist, "all_gather_into_tensor", side_effect=_failing_prefetch_wait):
            gen2 = iter_fsdp2_batched_params(model, sd, device="cpu")
            _ = next(gen2)
            with pytest.raises(ValueError, match="consumer iteration boom"):
                gen2.throw(ValueError("consumer iteration boom"))
            assert waited[0] == 2
    finally:
        dist.destroy_process_group()


def test_fsdp2_batched_export_explicit_close_surfaces_cleanup_error(tmp_path):
    mp.spawn(
        _close_cleanup_error_worker,
        args=(2, str(tmp_path / "rdzv_close_err")),
        nprocs=2,
        join=True,
    )
