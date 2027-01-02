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
import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed


def _install_peft_stub(monkeypatch):
    if importlib.util.find_spec("peft") is not None:
        return
    peft_mod = types.ModuleType("peft")
    peft_mod.LoraConfig = object
    peft_mod.TaskType = SimpleNamespace(CAUSAL_LM="CAUSAL_LM")
    peft_mod.get_peft_model = lambda *args, **kwargs: None
    peft_utils = types.ModuleType("peft.utils")
    peft_save = types.ModuleType("peft.utils.save_and_load")
    peft_save.get_peft_model_state_dict = lambda *args, **kwargs: {}
    monkeypatch.setitem(sys.modules, "peft", peft_mod)
    monkeypatch.setitem(sys.modules, "peft.utils", peft_utils)
    monkeypatch.setitem(sys.modules, "peft.utils.save_and_load", peft_save)


@pytest.fixture(autouse=True)
def _patch_env(monkeypatch):
    _install_peft_stub(monkeypatch)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)


def _make_fake_model():
    config = SimpleNamespace(name_or_path="", save_pretrained=lambda path: None)
    return SimpleNamespace(config=config, can_generate=lambda: False)


def _make_manager(scaler=None, checkpoint_config=None):
    from verl.workers.engine.fsdp.utils.checkpoint_manager import FSDPCheckpointManager

    return FSDPCheckpointManager(
        model=_make_fake_model(),
        optimizer=None,
        lr_scheduler=None,
        processing_class=None,
        checkpoint_config=checkpoint_config or {"save_contents": ["extra"], "load_contents": ["extra"]},
        scaler=scaler,
    )


def test_fsdp_checkpoint_manager_round_trips_grad_scaler_state(tmp_path):
    saved_scaler = torch.amp.GradScaler("cpu", init_scale=32768.0, growth_interval=400)
    saved_scaler.load_state_dict(
        {
            "scale": 4096.0,
            "growth_factor": 2.0,
            "backoff_factor": 0.5,
            "growth_interval": 400,
            "_growth_tracker": 17,
        }
    )
    save_mgr = _make_manager(scaler=saved_scaler)
    save_dir = tmp_path / "ckpt"
    save_mgr.save_checkpoint(local_path=str(save_dir), global_step=1)

    extra_state = torch.load(save_dir / "extra_state_world_size_1_rank_0.pt", weights_only=False)
    assert extra_state["scaler"] == saved_scaler.state_dict()

    restored_scaler = torch.amp.GradScaler("cpu", init_scale=65536.0, growth_interval=2000)
    load_mgr = _make_manager(scaler=restored_scaler)
    load_mgr.load_checkpoint(local_path=str(save_dir))

    assert restored_scaler.state_dict() == saved_scaler.state_dict()


def test_fsdp_checkpoint_manager_handles_missing_scaler_state_on_load(tmp_path):
    save_dir = tmp_path / "legacy_ckpt"
    save_dir.mkdir()
    torch.save(
        {"lr_scheduler": None, "rng": _make_manager().get_rng_state()},
        save_dir / "extra_state_world_size_1_rank_0.pt",
    )

    scaler = torch.amp.GradScaler("cpu", init_scale=8192.0, growth_interval=400)
    before = scaler.state_dict()
    load_mgr = _make_manager(scaler=scaler)
    load_mgr.load_checkpoint(local_path=str(save_dir))

    assert scaler.state_dict() == before


def test_fsdp_checkpoint_manager_saves_none_scaler_and_skips_empty_dict_on_load(tmp_path):
    save_mgr = _make_manager(scaler=None)
    save_dir = tmp_path / "ckpt_no_scaler"
    save_mgr.save_checkpoint(local_path=str(save_dir), global_step=1)

    extra_state = torch.load(save_dir / "extra_state_world_size_1_rank_0.pt", weights_only=False)
    assert extra_state["scaler"] is None

    # Loading a checkpoint with empty scaler state (e.g. saved when scaler was disabled)
    # must leave an enabled scaler intact.
    torch.save(
        {"lr_scheduler": None, "rng": save_mgr.get_rng_state(), "scaler": {}},
        save_dir / "extra_state_world_size_1_rank_0.pt",
    )
    scaler = torch.amp.GradScaler("cpu", init_scale=8192.0, growth_interval=400)
    before = scaler.state_dict()
    _make_manager(scaler=scaler).load_checkpoint(local_path=str(save_dir))
    assert scaler.state_dict() == before


def test_fsdp_engine_initialize_passes_scaler_to_checkpoint_manager():
    if importlib.util.find_spec("datasets") is not None:
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

        engine = object.__new__(FSDPEngine)
        engine.module = _make_fake_model()
        engine.optimizer = SimpleNamespace()
        engine.lr_scheduler = SimpleNamespace()
        engine.model_config = SimpleNamespace(get_processor=lambda: None, trust_remote_code=False)
        engine.checkpoint_config = {"save_contents": ["extra"], "load_contents": ["extra"]}
        engine._get_hf_export_per_tensor_param = lambda: (iter(()), None)
        engine._autocast_dtype = torch.float16
        engine.scaler = torch.amp.GradScaler("cpu", init_scale=32768.0, growth_interval=400)
        engine._is_offload_param = False
        engine._is_offload_optimizer = False

        captured_kwargs = {}

        class _FakeCheckpointManager:
            def __init__(self, **kwargs):
                captured_kwargs.update(kwargs)

        engine._build_model_optimizer = lambda: None
        engine.to = lambda **kwargs: None

        with patch("verl.workers.engine.fsdp.transformer_impl.FSDPCheckpointManager", _FakeCheckpointManager):
            engine.initialize()

        assert captured_kwargs["scaler"] is engine.scaler
        return

    src = Path("verl/workers/engine/fsdp/transformer_impl.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fsdp_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FSDPEngine")
    init_fn = next(node for node in fsdp_cls.body if isinstance(node, ast.FunctionDef) and node.name == "initialize")
    ckpt_calls = [
        node
        for node in ast.walk(init_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "FSDPCheckpointManager"
    ]
    assert len(ckpt_calls) == 1
    scaler_kw = {kw.arg: kw.value for kw in ckpt_calls[0].keywords}.get("scaler")
    assert isinstance(scaler_kw, ast.Attribute)
    assert isinstance(scaler_kw.value, ast.Name) and scaler_kw.value.id == "self"
    assert scaler_kw.attr == "scaler"
