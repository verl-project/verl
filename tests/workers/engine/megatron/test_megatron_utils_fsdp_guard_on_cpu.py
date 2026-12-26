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

import importlib
import sys
import types

import torch


def _fake_mcore_fsdp_factory(*args, **kwargs):
    return None


def test_megatron_utils_guards_non_type_fsdp(monkeypatch):
    """Megatron-Core >= 0.19.2 exposes FullyShardedDataParallel as a factory function rather than a type."""
    fake_adapter = types.ModuleType("megatron.core.distributed.fsdp.mcore_fsdp_adapter")
    fake_adapter.FullyShardedDataParallel = _fake_mcore_fsdp_factory
    monkeypatch.setitem(sys.modules, fake_adapter.__name__, fake_adapter)

    fake_fsdp_mod = types.ModuleType("megatron.core.distributed.fsdp.src.megatron_fsdp.megatron_fsdp")

    class _FakeMegatronFSDP(torch.nn.Module):
        pass

    fake_fsdp_mod.MegatronFSDP = _FakeMegatronFSDP
    monkeypatch.setitem(sys.modules, fake_fsdp_mod.__name__, fake_fsdp_mod)

    import verl.workers.engine.megatron.utils.megatron_utils as megatron_utils

    try:
        megatron_utils = importlib.reload(megatron_utils)
        assert all(isinstance(cls, type) for cls in megatron_utils.ALL_MODULE_WRAPPER_CLASSNAMES)

        inner = torch.nn.Linear(2, 2)
        unwrapped = megatron_utils.unwrap_model(inner)
        assert unwrapped is inner

        class _DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ddp_config = types.SimpleNamespace(overlap_grad_reduce=True, align_param_gather=False)
                self.module = inner

            def no_sync(self):
                return None

            def start_grad_sync(self):
                return None

        scale_loss = lambda loss: loss  # noqa: E731
        finalizer = lambda *_a, **_kw: None  # noqa: E731
        opt = types.SimpleNamespace(
            scale_loss=scale_loss,
            config=types.SimpleNamespace(overlap_param_gather=False),
        )
        monkeypatch.setattr(megatron_utils, "_get_megatron_grad_finalizer", lambda _m: finalizer)

        dummy = _DummyModel()
        cfg = types.SimpleNamespace(no_sync_func=None, finalize_model_grads_func=None, grad_sync_func=None)
        monkeypatch.setattr("megatron.core.utils.get_model_config", lambda _m: cfg)
        megatron_utils.register_megatron_training_hooks([dummy], opt)
        assert cfg.grad_scale_func is scale_loss
        assert cfg.finalize_model_grads_func is finalizer
        assert cfg.no_sync_func is None
        assert cfg.grad_sync_func is None

        class _DummyDDP(megatron_utils.DDP):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.ddp_config = types.SimpleNamespace(overlap_grad_reduce=True, align_param_gather=False)
                self.module = inner

            def no_sync(self):
                return None

            def start_grad_sync(self):
                return None

        ddp_dummy = _DummyDDP()
        ddp_cfg = types.SimpleNamespace(no_sync_func=None, finalize_model_grads_func=None, grad_sync_func=None)
        monkeypatch.setattr("megatron.core.utils.get_model_config", lambda _m: ddp_cfg)
        megatron_utils.register_megatron_training_hooks([ddp_dummy], opt)
        assert ddp_cfg.grad_scale_func is scale_loss
        assert ddp_cfg.finalize_model_grads_func is finalizer
        assert ddp_cfg.no_sync_func == ddp_dummy.no_sync
        assert ddp_cfg.grad_sync_func == ddp_dummy.start_grad_sync
    finally:
        monkeypatch.undo()
        importlib.reload(megatron_utils)
