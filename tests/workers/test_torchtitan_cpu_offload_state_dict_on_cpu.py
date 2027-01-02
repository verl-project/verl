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
"""CPU regression tests for TorchTitanEngine under FSDP2 CPUOffloadPolicy (verl#9052 V35).

Covers:
* ``TorchTitanEngine.__init__`` records ``_uses_fsdp2_cpu_offload_policy`` and disables
  manual param/optimizer offload when ``offload_policy=True`` or ``forward_only=True``,
  matching ``FSDPEngine`` / ``FSDPTurboEngine``.
* ``TorchTitanEngine.get_per_tensor_param`` skips manual ``load_fsdp_model_to_gpu`` and
  ``offload_fsdp_model_to_cpu`` calls under FSDP2 ``CPUOffloadPolicy`` so ``state_dict()``
  does not hit a half-moved device mismatch (#5995), while still yielding BF16 tensors on
  the target device and preserving the manual-offload path when ``CPUOffloadPolicy`` is off.
"""

import importlib.machinery
import importlib.util
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor


def _stub_module(name: str) -> MagicMock:
    mod = MagicMock()
    mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    return mod


if importlib.util.find_spec("torchtitan") is None:
    _dataloader_mod = types.ModuleType("torchtitan.components.dataloader")
    _dataloader_mod.__spec__ = importlib.machinery.ModuleSpec("torchtitan.components.dataloader", loader=None)

    class _FakeBaseDataLoader:
        class Config:
            pass

    _dataloader_mod.BaseDataLoader = _FakeBaseDataLoader  # type: ignore[attr-defined]
    sys.modules.setdefault("torchtitan.components.dataloader", _dataloader_mod)

    for _mod in (
        "torchtitan",
        "torchtitan.components",
        "torchtitan.components.checkpoint",
        "torchtitan.components.loss",
        "torchtitan.components.optimizer",
        "torchtitan.config",
        "torchtitan.distributed",
        "torchtitan.distributed.activation_checkpoint",
        "torchtitan.distributed.context_parallel",
        "torchtitan.distributed.parallel_dims",
        "torchtitan.models",
        "torchtitan.models.common",
        "torchtitan.models.common.attention",
        "torchtitan.trainer",
    ):
        sys.modules.setdefault(_mod, _stub_module(_mod))

for _pkg, _submods in (
    ("datasets", ()),
    ("PIL", ()),
    ("pandas", ()),
    ("orjson", ()),
    ("peft", ("peft.utils", "peft.utils.save_and_load")),
):
    if importlib.util.find_spec(_pkg) is None:
        sys.modules.setdefault(_pkg, _stub_module(_pkg))
        for _sub in _submods:
            sys.modules.setdefault(_sub, _stub_module(_sub))

from verl.workers.engine.torchtitan import transformer_impl  # noqa: E402
from verl.workers.engine.torchtitan.transformer_impl import TorchTitanEngine  # noqa: E402


def _init_engine(
    *,
    offload_policy: bool,
    forward_only: bool,
    param_offload: bool,
    optimizer_offload: bool,
):
    model_cfg = SimpleNamespace(
        use_remove_padding=True,
        hf_config=SimpleNamespace(model_type="qwen3"),
        path="/tmp/dummy-model",
    )
    engine_cfg = SimpleNamespace(
        use_remove_padding=True,
        attn_type="flex",
        data_parallel_replicate_size=1,
        data_parallel_shard_size=1,
        reshard_after_forward="default",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        expert_parallel_size=1,
        spmd_backend="partial_dtensor",
        use_torch_compile=False,
        max_seq_len=None,
        offload_policy=offload_policy,
        forward_only=forward_only,
        pad_to_length=False,
        pad_to_length_bucket=1024,
        activation_checkpoint="none",
        full_determinism=False,
        seed=42,
        param_offload=param_offload,
        optimizer_offload=optimizer_offload,
        entropy_from_logits_with_chunking=False,
    )
    optim_cfg = SimpleNamespace(
        name="AdamW",
        lr=1e-5,
        eps=1e-8,
        betas=(0.9, 0.999),
        weight_decay=0.01,
        total_training_steps=10,
        lr_warmup_steps=1,
        lr_warmup_steps_ratio=0.0,
        decay_type="linear",
        min_lr_factor=0.0,
    )
    ckpt_cfg = SimpleNamespace()

    training_config_cls = MagicMock(side_effect=lambda **kwargs: SimpleNamespace(seq_len=2048, **kwargs))
    parallel_dims = MagicMock()
    parallel_dims.build_mesh.return_value = MagicMock()

    with (
        patch.object(transformer_impl, "derive_torchtitan_name_and_flavor", return_value=("qwen3", "0.6B")),
        patch.object(transformer_impl.importlib, "import_module", return_value=MagicMock()),
        patch.object(transformer_impl, "TrainingConfig", training_config_cls),
        patch.object(transformer_impl, "ParallelismConfig", MagicMock()),
        patch.object(transformer_impl, "CheckpointManager", MagicMock()),
        patch.object(transformer_impl, "CompileConfig", MagicMock()),
        patch.object(transformer_impl, "OptimizersContainer", MagicMock()),
        patch.object(transformer_impl, "LRSchedulersContainer", MagicMock()),
        patch.object(transformer_impl, "CrossEntropyLoss", MagicMock()),
        patch.object(transformer_impl, "Trainer", MagicMock()),
        patch.object(transformer_impl, "ParallelDims", return_value=parallel_dims),
        patch.object(torch.distributed, "get_world_size", return_value=1),
        patch.object(torch.autograd, "set_multithreading_enabled"),
    ):
        engine = TorchTitanEngine(model_cfg, engine_cfg, optim_cfg, ckpt_cfg)

    return engine, training_config_cls


@pytest.mark.parametrize(
    ("offload_policy", "forward_only", "expected_cpu_offload"),
    [
        (True, False, True),
        (False, True, True),
        (True, True, True),
        (False, False, False),
    ],
)
def test_init_offload_policy_disables_manual_offload(offload_policy, forward_only, expected_cpu_offload):
    engine, training_config_cls = _init_engine(
        offload_policy=offload_policy,
        forward_only=forward_only,
        param_offload=True,
        optimizer_offload=True,
    )

    assert training_config_cls.call_args.kwargs.get("enable_cpu_offload", False) is expected_cpu_offload
    assert engine._uses_fsdp2_cpu_offload_policy is expected_cpu_offload
    assert engine.is_param_offload_enabled is (not expected_cpu_offload)
    assert engine.is_optimizer_offload_enabled is (not expected_cpu_offload)


def _make_bare_engine(module, *, uses_cpu_offload_policy: bool, is_offload_param: bool):
    engine = TorchTitanEngine.__new__(TorchTitanEngine)
    engine.module = [module]
    engine.checkpointer = SimpleNamespace(sd_adapter=None)
    engine._uses_fsdp2_cpu_offload_policy = uses_cpu_offload_policy
    engine._is_offload_param = is_offload_param
    return engine


class _SpyModule:
    """Fails state_dict() if load_fsdp_model_to_gpu ran beforehand, modeling verl#5995."""

    def __init__(self, state_dict: dict[str, torch.Tensor], *, fail_if_loaded: bool):
        self._state_dict = state_dict
        self._fail_if_loaded = fail_if_loaded
        self.loaded = False

    def state_dict(self):
        if self._fail_if_loaded and self.loaded:
            raise RuntimeError(
                "Attempted to set the storage of a tensor on device 'cpu' to a storage on different device 'cuda:0'."
            )
        return dict(self._state_dict)


@pytest.mark.parametrize("is_offload_param", [False, True])
def test_get_per_tensor_param_skips_manual_moves_under_cpu_offload_policy(tmp_path, is_offload_param):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        raw_weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        dtensor_weight = distribute_tensor(raw_weight, mesh, [Replicate()])

        plain_to_calls: list[tuple[tuple, dict]] = []

        class _RecordingTensor(torch.Tensor):
            def to(self, *args, **kwargs):
                plain_to_calls.append((args, kwargs))
                return super().to(*args, **kwargs)

        plain_weight = torch.tensor([1.0, 2.0], dtype=torch.float32).as_subclass(_RecordingTensor)
        module = _SpyModule(
            {
                "model.embed_tokens.weight": dtensor_weight,
                "model.norm.weight": plain_weight,
            },
            fail_if_loaded=True,
        )
        engine = _make_bare_engine(module, uses_cpu_offload_policy=True, is_offload_param=is_offload_param)

        def _fake_load(mod):
            mod.loaded = True

        with (
            patch.object(transformer_impl, "load_fsdp_model_to_gpu", side_effect=_fake_load) as load_mock,
            patch.object(transformer_impl, "offload_fsdp_model_to_cpu") as offload_mock,
            patch.object(transformer_impl, "get_device_id", return_value="cpu"),
        ):
            gen, peft_cfg = engine.get_per_tensor_param()
            exported = dict(gen)

        assert peft_cfg is None
        load_mock.assert_not_called()
        offload_mock.assert_not_called()
        assert set(exported.keys()) == {"model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"}
        assert exported["model.embed_tokens.weight"].dtype == torch.bfloat16
        assert torch.equal(exported["model.embed_tokens.weight"], raw_weight.to(torch.bfloat16))
        assert plain_to_calls == [(("cpu",), {"non_blocking": True})]
        assert exported["model.norm.weight"].dtype == torch.float32
        assert torch.equal(exported["model.norm.weight"], torch.tensor([1.0, 2.0], dtype=torch.float32))
        assert isinstance(dtensor_weight, DTensor)
        assert dtensor_weight.device.type == "cpu"
        assert dtensor_weight.dtype == torch.float32
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("is_offload_param", [False, True])
def test_get_per_tensor_param_preserves_manual_offload_without_cpu_offload_policy(is_offload_param):
    events: list[str] = []

    class _OrderedModule:
        def state_dict(self):
            events.append("state_dict")
            return {"linear.weight": torch.ones(2, 2, dtype=torch.bfloat16)}

    engine = _make_bare_engine(_OrderedModule(), uses_cpu_offload_policy=False, is_offload_param=is_offload_param)

    with (
        patch.object(transformer_impl, "load_fsdp_model_to_gpu", side_effect=lambda _: events.append("load")),
        patch.object(transformer_impl, "offload_fsdp_model_to_cpu", side_effect=lambda _: events.append("offload")),
        patch.object(transformer_impl, "get_device_id", return_value="cpu"),
    ):
        gen, _ = engine.get_per_tensor_param()
        exported = dict(gen)

    assert "linear.weight" in exported
    expected = ["load", "state_dict", "offload"] if is_offload_param else ["load", "state_dict"]
    assert events == expected
