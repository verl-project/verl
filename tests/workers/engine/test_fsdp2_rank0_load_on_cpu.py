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

"""CPU-only regression tests for FSDP2 rank-0-only weight loading (verl#9458).

FSDP2 restores the full state dict by broadcasting from the *global* rank 0
(``fsdp2_load_full_state_dict`` -> ``broadcast_from_rank0=True``).  When
``fsdp_size < world_size`` the device mesh is 2-D, and every shard-group leader
(coordinate[-1] == 0, e.g. rank 2 of a 2x2 mesh) used to materialise a full CPU
copy of the model during ``_build_module`` only to discard it before the
broadcast.  These tests pin the init-context choice to the global rank and keep
the FSDP1 path on the per-group mesh.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from accelerate import init_empty_weights

from verl.workers.engine.fsdp import transformer_impl


class _FakeMesh:
    """Minimal stand-in for DeviceMesh; only ``get_coordinate`` is consumed."""

    def __init__(self, coordinate):
        self._coordinate = coordinate

    def get_coordinate(self):
        return self._coordinate


class _TinyModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 2))

    def gradient_checkpointing_enable(self, **kwargs):
        pass


class _FakeAutoModel:
    @staticmethod
    def from_pretrained(*args, **kwargs):
        return _TinyModule()


def _make_engine(strategy):
    engine = object.__new__(transformer_impl.FSDPEngine)
    engine.engine_config = SimpleNamespace(
        strategy=strategy,
        model_dtype=torch.float32,
        forward_only=False,
        offload_policy=False,
        reshard_after_forward=True,
        mixed_precision=None,
        wrap_policy=None,
        use_orig_params=True,
        forward_prefetch=False,
        ulysses_sequence_parallel_size=1,
    )
    engine.model_config = SimpleNamespace(
        model_type="language_model",
        hf_config=SimpleNamespace(tie_word_embeddings=False),
        local_path="dummy",
        trust_remote_code=False,
        use_liger=False,
        fused_kernel_options={},
        use_fused_kernels=False,
        enable_gradient_checkpointing=False,
        enable_activation_offload=False,
        lora_rank=0,
    )
    # rank 2 in a 2x2 mesh: a shard-group leader, but not the global rank 0.
    engine.device_mesh = _FakeMesh((1, 0))
    engine.use_remove_padding = False
    engine.ulysses_sequence_parallel_size = 1
    return engine


def _patch_build_deps(monkeypatch):
    from verl.utils.tensor import model as model_utils

    monkeypatch.setattr(dist, "get_rank", lambda: 2)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(model_utils, "get_hf_auto_model_class", lambda **kwargs: _FakeAutoModel)
    monkeypatch.setattr(transformer_impl, "apply_monkey_patch", lambda **kwargs: None)
    monkeypatch.setattr(transformer_impl, "get_fsdp_wrap_policy", lambda **kwargs: None)
    monkeypatch.setattr(transformer_impl, "get_sharding_strategy", lambda *args, **kwargs: None)
    monkeypatch.setattr(transformer_impl, "apply_fsdp2", lambda *args, **kwargs: None)
    monkeypatch.setattr(transformer_impl, "fsdp_version", lambda module: 2)


def test_fsdp2_build_module_uses_global_rank0_for_init_context(monkeypatch):
    """Rank 2 (a shard-group leader) must stay on meta until the global broadcast."""
    engine = _make_engine("fsdp2")
    captured = {}
    real_get_context = transformer_impl.get_init_weight_context_manager

    def capture(use_meta_tensor=True, mesh=None):
        captured["mesh"] = mesh
        return real_get_context(use_meta_tensor=use_meta_tensor, mesh=mesh)

    _patch_build_deps(monkeypatch)
    monkeypatch.setattr(transformer_impl, "get_init_weight_context_manager", capture)

    engine._build_module()

    # FSDP2 broadcasts from global rank 0, so the shard-group mesh must be ignored:
    # rank 2 of a 2x2 mesh has coordinate (1, 0) and would otherwise load CPU weights.
    assert captured["mesh"] is None, "FSDP2 init context must not be keyed on the shard-group leader"
    assert real_get_context(use_meta_tensor=True, mesh=captured["mesh"]) is init_empty_weights


def test_fsdp1_build_module_keeps_shard_group_mesh(monkeypatch):
    """FSDP1 still needs per-group ``sync_module_states``, so keep the 2-D mesh."""
    engine = _make_engine("fsdp")
    captured = {}
    real_get_context = transformer_impl.get_init_weight_context_manager

    def capture(use_meta_tensor=True, mesh=None):
        captured["mesh"] = mesh
        return real_get_context(use_meta_tensor=use_meta_tensor, mesh=mesh)

    _patch_build_deps(monkeypatch)
    monkeypatch.setattr(transformer_impl, "get_init_weight_context_manager", capture)

    engine._build_module()

    assert captured["mesh"] is engine.device_mesh
    assert real_get_context(use_meta_tensor=True, mesh=captured["mesh"]) is not init_empty_weights


def test_fsdp2_non_rank0_skips_full_state_dict(monkeypatch):
    """Non-global-rank-0 ranks must not build a local full state dict."""
    engine = _make_engine("fsdp2")
    engine._autocast_dtype = torch.float32
    seen = {}

    def capture_state(module, full_state, *args, **kwargs):
        seen["full_state"] = full_state

    _patch_build_deps(monkeypatch)
    monkeypatch.setattr(transformer_impl, "fsdp2_load_full_state_dict", capture_state)

    engine._build_fsdp_module(_TinyModule())

    assert seen["full_state"] == {}, "non-rank-0 FSDP2 path must rely on the broadcast"


def test_fsdp2_rank0_builds_full_state_dict(monkeypatch):
    """Global rank 0 still builds the full state dict that feeds the broadcast."""
    engine = _make_engine("fsdp2")
    engine._autocast_dtype = torch.float32
    seen = {}

    def capture_state(module, full_state, *args, **kwargs):
        seen["full_state"] = full_state

    _patch_build_deps(monkeypatch)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(transformer_impl, "fsdp2_load_full_state_dict", capture_state)

    engine._build_fsdp_module(_TinyModule())

    assert "weight" in seen["full_state"]
    assert seen["full_state"]["weight"].device.type == "cpu"
