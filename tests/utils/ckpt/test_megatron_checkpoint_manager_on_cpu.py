# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""Unit tests for MegatronCheckpointManager.

These tests verify the __init__ flag resolution, builder composition,
save_checkpoint / load_checkpoint dispatch, and edge cases.

Uses real megatron.core with gloo backend on a single CPU process.
"""

import os
import shutil
import tempfile
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu

from verl.trainer.config import CheckpointConfig
from verl.workers.engine.megatron.utils.checkpoint_manager import MegatronCheckpointManager

# ---------------------------------------------------------------------------
# Session-scoped: initialize torch.distributed + megatron parallel state once
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _init_distributed():
    """Initialize gloo process group and megatron parallel state for the
    entire test session (single process, world_size=1, CPU only)."""
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29599")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")

    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=0, world_size=1)

    if not mpu.model_parallel_is_initialized():
        mpu.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
        )

    yield

    mpu.destroy_model_parallel()
    if dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _MegatronSub:
    dist_ckpt_optim_fully_reshardable = False
    distrib_optim_fully_reshardable_mem_efficient = False


class _RoleCfg:
    megatron = _MegatronSub()


class _MinimalModel:
    path = "/tmp/fake_model"


class _MinimalConfig:
    """Minimal stand-in for the trainer config object."""

    model = _MinimalModel()
    actor = _RoleCfg()


def _make_mock_model():
    """A mock model list (VPP length 1) with a working sharded_state_dict.

    ``_build_model_sharded_state_dict`` does ``if hasattr(model, "module"): model = model.module``
    (mirroring Megatron DDP unwrapping).  A bare ``MagicMock()`` auto-creates
    ``model.module`` on access, so we explicitly delete it to prevent the
    unwrap from redirecting to a different mock.
    """
    model = MagicMock()
    del model.module
    model.sharded_state_dict.return_value = {"layer.weight": MagicMock()}
    return [model]


def _make_manager(
    save_contents=None,
    load_contents=None,
    use_dist_checkpointing=False,
    bridge="auto",
    peft_cls=None,
    use_distributed_optimizer=False,
    model=None,
    optimizer=None,
):
    if save_contents is None:
        save_contents = ["model", "optimizer", "extra"]
    if load_contents is None:
        load_contents = ["model", "optimizer", "extra"]

    ckpt_config = CheckpointConfig(
        save_contents=list(save_contents),
        load_contents=list(load_contents),
        async_save=False,
    )

    if model is None:
        model = _make_mock_model()
    if optimizer is None:
        optimizer = MagicMock()
        optimizer.sharded_state_dict.return_value = {"step": 1, "param_state": MagicMock()}
    lr_scheduler = MagicMock()
    lr_scheduler.state_dict.return_value = {"last_epoch": 10}

    if bridge == "auto":
        save_c = list(save_contents)
        would_save_hf = "hf_model" in save_c or ("model" in save_c and not use_dist_checkpointing)
        bridge = MagicMock() if would_save_hf else (None if use_dist_checkpointing else MagicMock())

    return MegatronCheckpointManager(
        config=_MinimalConfig(),
        checkpoint_config=ckpt_config,
        model_config=MagicMock(),
        transformer_config=MagicMock(spec=[]),
        role="actor",
        model=model,
        arch="GPTForCausalLM",
        hf_config=MagicMock(),
        param_dtype=torch.float16,
        share_embeddings_and_output_weights=False,
        processing_class=MagicMock(),
        optimizer=optimizer,
        optimizer_scheduler=lr_scheduler,
        use_distributed_optimizer=use_distributed_optimizer,
        use_dist_checkpointing=use_dist_checkpointing,
        bridge=bridge,
        peft_cls=peft_cls,
    )


class _TrackingModel:
    """Model stand-in whose weights are real tensors, so perturbation is observable."""

    def __init__(self, weight: torch.Tensor):
        self.weight = weight

    def sharded_state_dict(self, metadata=None, **kwargs):
        return {"weight": self.weight}

    def load_state_dict(self, state_dict, strict=True):
        with torch.no_grad():
            self.weight.copy_(state_dict["weight"])


class _FakeHybridDeviceOptimizer:
    """Mimics the parts of Megatron's ``HybridDeviceOptimizer`` that matter here.

    Two Megatron behaviours are modelled so the tests can prove that both refresh
    calls in the fix are necessary:

    * with ``param_update_in_fp32`` the optimizer works on a **separate** fp32
      master copy and a step post-hook copies it back into the model parameter;
    * with parameter offloading the optimizer works on a separate CPU copy and a
      step post-hook copies it back into the model parameter.

    In both cases the copy-back runs on every ``step()``, including a zero
    learning rate, so a copy that is not refreshed from the loaded parameter first
    would overwrite it.
    """

    def __init__(
        self,
        param: torch.Tensor,
        lr: float = 1e-3,
        offloaded_cpu_copy: torch.Tensor | None = None,
        fp32_master: torch.Tensor | None = None,
    ):
        self.param = param
        self.state = {}
        self.param_groups = [{"params": [param], "lr": lr}]
        self.param_to_fp32_param = {}
        if fp32_master is not None:
            self.param_to_fp32_param[param] = fp32_master
        # Megatron keeps a separate CPU copy for offloaded parameters and registers
        # a step post-hook that copies it back into the GPU parameter.
        self.gpu_params_map_cpu_copy = {}
        if offloaded_cpu_copy is not None:
            self.gpu_params_map_cpu_copy[param] = offloaded_cpu_copy

    def update_fp32_param_by_new_param(self):
        for model_param, fp32_master in self.param_to_fp32_param.items():
            fp32_master.data.copy_(model_param.data)

    def step(self):
        lr = self.param_groups[0]["lr"]
        if self.param_to_fp32_param and not self.gpu_params_map_cpu_copy:
            # GPU sub-optimizer updates the separate fp32 master, then the
            # param_update_in_fp32 copy-back hook writes it into the parameter.
            fp32_master = self.param_to_fp32_param[self.param]
            if lr != 0.0:
                with torch.no_grad():
                    fp32_master.add_(1.0)
            self.param.data.copy_(fp32_master.data)
        elif self.gpu_params_map_cpu_copy:
            # CPU sub-optimizer updates the CPU copy, then the offloaded-parameter
            # copy-back hook writes it into the GPU parameter.
            cpu_copy = self.gpu_params_map_cpu_copy[self.param]
            if lr != 0.0:
                with torch.no_grad():
                    cpu_copy.add_(1.0)
            self.param.data.copy_(cpu_copy.data)
        elif lr != 0.0:
            with torch.no_grad():
                self.param.add_(1.0)
        self.state[self.param] = {"step": 1, "exp_avg": torch.zeros_like(self.param)}

    def zero_grad(self, set_to_none=False):
        self.param.grad = None

    def dummy_step(self):
        self.param.grad = torch.randn_like(self.param)
        try:
            self.step()
        finally:
            self.zero_grad()


class _FakeDistributedOptimizer:
    """Mimics ``megatron.core.optimizer.DistributedOptimizer`` for this code path.

    ``sharded_state_dict(is_loading=True)`` allocates state via
    ``load_state_dict(state_dict())``, and ``load_state_dict`` calls
    ``dummy_step()`` when the inner optimizer state is empty (Megatron 0.19.x).
    """

    def __init__(self, inner: _FakeHybridDeviceOptimizer):
        self.optimizer = inner

    def state_dict(self):
        return {"optimizer": {"param_groups": [{"lr": self.optimizer.param_groups[0]["lr"]}], "state": {}}}

    def load_state_dict(self, state_dict):
        if len(self.optimizer.state) == 0:
            self.optimizer.dummy_step()

    def sharded_state_dict(self, model_sharded_state_dict, is_loading=False, **kwargs):
        if is_loading:
            self.load_state_dict(self.state_dict())
        return {"optimizer": self.state_dict()}


# ===========================================================================
# Tests: __init__ flag resolution
# ===========================================================================


class TestInitFlagResolution:
    def test_hf_path_default(self):
        mgr = _make_manager(save_contents=["model", "optimizer", "extra"])
        assert mgr.use_dist_checkpointing is False
        assert mgr.should_save_hf_model is True
        assert mgr.should_save_dist_ckpt_model is False

    def test_dist_ckpt_path(self):
        mgr = _make_manager(
            save_contents=["model", "optimizer", "extra"],
            use_dist_checkpointing=True,
        )
        assert mgr.use_dist_checkpointing is True
        assert mgr.should_save_hf_model is False
        assert mgr.should_save_dist_ckpt_model is True

    def test_hf_model_only_in_save_contents(self):
        mgr = _make_manager(save_contents=["hf_model"])
        assert mgr.should_save_hf_model is True
        assert mgr.should_save_dist_ckpt_model is False

    def test_no_model_in_save_contents(self):
        mgr = _make_manager(save_contents=["optimizer", "extra"])
        assert mgr.should_save_hf_model is False
        assert mgr.should_save_dist_ckpt_model is False

    def test_load_flags_hf_path(self):
        mgr = _make_manager(load_contents=["model", "optimizer", "extra"])
        assert mgr.should_load_hf_model is True
        assert mgr.should_load_dist_ckpt_model is False

    def test_load_dist_ckpt_path(self):
        mgr = _make_manager(
            load_contents=["model", "optimizer", "extra"],
            use_dist_checkpointing=True,
        )
        assert mgr.should_load_hf_model is False
        assert mgr.should_load_dist_ckpt_model is True

    def test_hf_path_requires_bridge_instance(self):
        with pytest.raises(ValueError, match="HF-format model weights require"):
            _make_manager(use_dist_checkpointing=False, bridge=None)

    def test_hf_model_requires_bridge(self):
        with pytest.raises(ValueError, match="'hf_model'"):
            _make_manager(save_contents=["hf_model"], bridge=None)

    def test_hf_model_with_dist_ckpt_when_bridge(self):
        mgr = _make_manager(
            save_contents=["model", "hf_model", "optimizer", "extra"],
            use_dist_checkpointing=True,
        )
        assert mgr.should_save_hf_model is True
        assert mgr.should_save_dist_ckpt_model is True


# ===========================================================================
# Tests: builder composition
# ===========================================================================


class TestBuilders:
    def test_build_model_sharded_state_dict(self):
        mgr = _make_manager()
        result = mgr._build_model_sharded_state_dict(metadata={})
        assert "model" in result
        mgr.model[0].sharded_state_dict.assert_called_once()

    def test_build_model_sharded_state_dict_vpp(self):
        mgr = _make_manager()
        second_model = MagicMock()
        second_model.sharded_state_dict.return_value = {"layer2.weight": MagicMock()}
        mgr.model.append(second_model)

        result = mgr._build_model_sharded_state_dict(metadata={})
        assert "model0" in result
        assert "model1" in result

    def test_build_optimizer_state_dict(self):
        mgr = _make_manager()
        model_sd = mgr._build_model_sharded_state_dict(metadata={})
        result = mgr._build_optimizer_state_dict(model_sd, metadata={})
        assert "optimizer" in result
        mgr.optimizer.sharded_state_dict.assert_called_once()

    def test_build_optimizer_includes_lr_scheduler(self):
        mgr = _make_manager()
        model_sd = mgr._build_model_sharded_state_dict(metadata={})
        result = mgr._build_optimizer_state_dict(model_sd, metadata={})
        assert "lr_scheduler" in result
        assert result["lr_scheduler"]["last_epoch"] == 10

    def test_build_optimizer_no_lr_scheduler(self):
        mgr = _make_manager()
        mgr.lr_scheduler = None
        model_sd = mgr._build_model_sharded_state_dict(metadata={})
        result = mgr._build_optimizer_state_dict(model_sd, metadata={})
        assert "optimizer" in result
        assert "lr_scheduler" not in result

    def test_build_extra_state_dict(self):
        mgr = _make_manager()
        result = mgr._build_extra_state_dict()
        assert "rng_state" in result


# ===========================================================================
# Tests: save_checkpoint dispatch
# ===========================================================================


def _collect_save_calls(mock_save_dc):
    """Return {relative_subdir: sharded_state_dict} for each save_dist_checkpointing call."""
    out = {}
    for call in mock_save_dc.call_args_list:
        kwargs = call.kwargs
        # Path format:   <root>/global_step_N/{model|optimizer|extra}/dist_ckpt
        ckpt_path = kwargs["ckpt_path"]
        normalized = os.path.normpath(ckpt_path)
        subdir = os.path.basename(os.path.dirname(normalized))
        out[subdir] = kwargs["sharded_state_dict"]
    return out


class TestSaveCheckpointDispatch:
    @pytest.fixture(autouse=True)
    def _tmpdir(self):
        self.test_dir = tempfile.mkdtemp()
        yield
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _save_path(self, step=0):
        return os.path.join(self.test_dir, f"global_step_{step}")

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_bridge_split_optimizer_extra(self, mock_save_dc):
        """With bridge, optimizer and extra go to SEPARATE dist_ckpt directories; model via bridge."""
        mgr = _make_manager(save_contents=["model", "optimizer", "extra"])
        with patch.object(mgr, "_save_transformer_config"):
            mgr.save_checkpoint(self._save_path(), global_step=1)

        calls = _collect_save_calls(mock_save_dc)
        assert set(calls) == {"optimizer", "extra"}
        assert "optimizer" in calls["optimizer"]
        assert "rng_state" in calls["extra"]
        # model must NOT be in any dist_ckpt tree (it lives under model/huggingface/)
        assert all("model" not in sd for sd in calls.values())
        mgr.bridge.save_hf_weights.assert_called_once()

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_bridge_model_only_no_dist_ckpt(self, mock_save_dc):
        """With bridge and save_contents=['model'], dist_checkpointing is not called."""
        mgr = _make_manager(save_contents=["model"])
        mgr.save_checkpoint(self._save_path(), global_step=1)

        mock_save_dc.assert_not_called()
        mgr.bridge.save_hf_weights.assert_called_once()

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_optimizer_only_writes_only_optimizer_subdir(self, mock_save_dc):
        """save_contents=['optimizer'] writes ONLY the optimizer/ subtree."""
        mgr = _make_manager(save_contents=["optimizer"])
        mgr.save_checkpoint(self._save_path(), global_step=1)

        calls = _collect_save_calls(mock_save_dc)
        assert set(calls) == {"optimizer"}
        assert "optimizer" in calls["optimizer"]
        assert "model" not in calls["optimizer"]
        mgr.bridge.save_hf_weights.assert_not_called()

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_extra_only(self, mock_save_dc):
        """save_contents=['extra'] writes ONLY the extra/ subtree; model sharded SD not built."""
        mgr = _make_manager(save_contents=["extra"])
        with patch.object(mgr, "_save_transformer_config"):
            mgr.save_checkpoint(self._save_path(), global_step=1)

        calls = _collect_save_calls(mock_save_dc)
        assert set(calls) == {"extra"}
        assert "rng_state" in calls["extra"]
        assert "optimizer" not in calls["extra"]
        mgr.model[0].sharded_state_dict.assert_not_called()

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_dist_ckpt_backend_splits_into_three(self, mock_save_dc):
        """With dist_ckpt backend, model/optimizer/extra go to three separate directories."""
        mgr = _make_manager(
            save_contents=["model", "optimizer", "extra"],
            use_dist_checkpointing=True,
        )
        with patch.object(mgr, "_save_transformer_config"):
            mgr.save_checkpoint(self._save_path(), global_step=1)

        calls = _collect_save_calls(mock_save_dc)
        assert set(calls) == {"model", "optimizer", "extra"}
        assert "model" in calls["model"]
        assert "optimizer" in calls["optimizer"]
        assert "rng_state" in calls["extra"]

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_hf_model_with_bridge_deduplicates(self, mock_save_dc):
        """save_contents=['model', 'hf_model'] with bridge saves model once via bridge."""
        mgr = _make_manager(save_contents=["model", "hf_model"])
        mgr.save_checkpoint(self._save_path(), global_step=1)

        mgr.bridge.save_hf_weights.assert_called_once()
        mock_save_dc.assert_not_called()

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_hf_model_and_dist_ckpt_saves_both(self, mock_save_dc):
        """With bridge + dist_checkpointing, ``model`` and ``hf_model`` write shards and HF tree."""
        mgr = _make_manager(
            save_contents=["model", "hf_model", "optimizer", "extra"],
            use_dist_checkpointing=True,
        )
        with patch.object(mgr, "_save_transformer_config"):
            mgr.save_checkpoint(self._save_path(), global_step=1)

        mgr.bridge.save_hf_weights.assert_called_once()
        mock_save_dc.assert_called()
        calls = _collect_save_calls(mock_save_dc)
        assert "model" in calls and "optimizer" in calls and "extra" in calls

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_peft_adapters_under_model_subdir(self, mock_save_dc):
        """PEFT adapter shards live under model/dist_ckpt/ even with bridge; optimizer stays separate."""
        mgr = _make_manager(save_contents=["model", "optimizer"], peft_cls=MagicMock())

        with patch.object(mgr, "_maybe_filter_peft_state_dict", side_effect=lambda sd: sd):
            mgr.save_checkpoint(self._save_path(), global_step=1)

        calls = _collect_save_calls(mock_save_dc)
        assert "model" in calls
        assert "optimizer" in calls
        assert "optimizer" in calls["optimizer"]

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_empty_save_contents(self, mock_save_dc):
        """Empty save_contents should not trigger any saving."""
        mgr = _make_manager(save_contents=[])
        mgr.save_checkpoint(self._save_path(), global_step=1)

        mock_save_dc.assert_not_called()
        mgr.bridge.save_hf_weights.assert_not_called()


# ===========================================================================
# Tests: load_checkpoint dispatch
# ===========================================================================

_PATCH_LOAD_META = "megatron.core.dist_checkpointing.load_content_metadata"


def _make_v2_layout(ckpt_path: str, *subdirs: str) -> None:
    """Create the v2 split layout with the given subdirs non-empty.

    ``subdirs`` is a subset of ``{"model", "optimizer", "extra"}``.  For each,
    we create ``<ckpt_path>/<sub>/dist_ckpt`` and put a sentinel file in it so
    ``_has_checkpoint_files`` returns True.
    """
    for sub in subdirs:
        dpath = os.path.join(ckpt_path, sub, "dist_ckpt")
        os.makedirs(dpath, exist_ok=True)
        # dist_checkpointing writes arbitrary per-shard files; a dummy
        # sentinel is enough for our in-repo _has_checkpoint_files gate.
        sentinel = os.path.join(dpath, "common.pt")
        with open(sentinel, "w") as f:
            f.write("")


def _load_calls_by_subdir(mock_load_dc):
    """Return {subdir: sharded_state_dict} from load_dist_checkpointing invocations."""
    out = {}
    for call in mock_load_dc.call_args_list:
        kwargs = call.kwargs
        subdir = os.path.basename(os.path.dirname(os.path.normpath(kwargs["ckpt_dir"])))
        out[subdir] = kwargs["sharded_state_dict"]
    return out


class TestOptimizerLoadKeepsModelWeights:
    """Regression tests for issue #8765.

    Resuming with optimizer state must not change the loaded model weights:
    Megatron's state-dict pre-allocation used to run ``dummy_step()``, a real
    optimizer step, after the model weights had already been loaded.
    """

    @pytest.fixture(autouse=True)
    def _tmpdir(self):
        self.test_dir = tempfile.mkdtemp()
        self.ckpt_path = os.path.join(self.test_dir, "global_step_1")
        os.makedirs(self.ckpt_path, exist_ok=True)
        yield
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_optimizer_state_allocation_leaves_model_params_untouched(self):
        weight = torch.zeros(3)
        model = _TrackingModel(weight)
        inner_optimizer = _FakeHybridDeviceOptimizer(weight)
        mgr = _make_manager(
            load_contents=["optimizer"],
            model=[model],
            optimizer=_FakeDistributedOptimizer(inner_optimizer),
        )
        before = weight.clone()

        mgr._build_optimizer_state_dict({"weight": weight}, metadata={}, is_loading=True)

        torch.testing.assert_close(weight, before, rtol=0, atol=0)
        # State was allocated, so Megatron's own dummy_step is skipped.
        assert len(inner_optimizer.state) == 1

    def test_optimizer_state_allocation_refreshes_fp32_master(self):
        """The fp32 master is a separate copy: it must be refreshed from the loaded
        parameter, otherwise the zero-LR dummy step copies the stale master back."""
        weight = torch.full((3,), 5.0)
        stale_master = torch.zeros(3)  # fp32 master created before the checkpoint load
        inner_optimizer = _FakeHybridDeviceOptimizer(weight, fp32_master=stale_master)
        mgr = _make_manager(
            load_contents=["optimizer"],
            model=[_TrackingModel(weight)],
            optimizer=_FakeDistributedOptimizer(inner_optimizer),
        )

        mgr._build_optimizer_state_dict({"weight": weight}, metadata={}, is_loading=True)

        torch.testing.assert_close(weight, torch.full((3,), 5.0), rtol=0, atol=0)
        torch.testing.assert_close(stale_master, torch.full((3,), 5.0), rtol=0, atol=0)

    def test_optimizer_state_allocation_refreshes_offloaded_cpu_copies(self):
        """Offloaded parameters keep a CPU copy; the step copy-back hook must not
        overwrite the loaded weight with a copy taken before the checkpoint load."""
        weight = torch.full((3,), 5.0)
        stale_cpu_copy = torch.zeros(3)  # snapshot taken when the optimizer was built
        inner_optimizer = _FakeHybridDeviceOptimizer(weight, offloaded_cpu_copy=stale_cpu_copy)
        mgr = _make_manager(
            load_contents=["optimizer"],
            model=[_TrackingModel(weight)],
            optimizer=_FakeDistributedOptimizer(inner_optimizer),
        )

        mgr._build_optimizer_state_dict({"weight": weight}, metadata={}, is_loading=True)

        torch.testing.assert_close(weight, torch.full((3,), 5.0), rtol=0, atol=0)
        torch.testing.assert_close(stale_cpu_copy, torch.full((3,), 5.0), rtol=0, atol=0)

    @patch(_PATCH_LOAD_META, return_value=None)
    @patch("verl.utils.checkpoint.megatron_checkpoint_manager.load_dist_checkpointing")
    def test_load_checkpoint_with_optimizer_keeps_loaded_weights(self, mock_load_dc, _mock_meta):
        """End-to-end resume: model weights are loaded, then optimizer state is
        allocated. Before the fix the allocation step perturbed the weights."""
        _make_v2_layout(self.ckpt_path, "model", "optimizer")

        checkpoint_weight = torch.full((3,), 5.0)

        def fake_load(sharded_state_dict, ckpt_dir):
            if "model" in sharded_state_dict:
                return {"model": {"weight": checkpoint_weight.clone()}}
            if "optimizer" in sharded_state_dict:
                return {"optimizer": {"param_groups": [{"lr": 1e-3}], "state": {}}}
            return {}

        mock_load_dc.side_effect = fake_load

        weight = torch.zeros(3)
        model = _TrackingModel(weight)
        inner_optimizer = _FakeHybridDeviceOptimizer(weight)
        mgr = _make_manager(
            load_contents=["model", "optimizer"],
            use_dist_checkpointing=True,
            model=[model],
            optimizer=_FakeDistributedOptimizer(inner_optimizer),
        )

        mgr.load_checkpoint(self.ckpt_path)

        torch.testing.assert_close(weight, checkpoint_weight, rtol=0, atol=0)

    @patch(_PATCH_LOAD_META, return_value=None)
    @patch("verl.utils.checkpoint.megatron_checkpoint_manager.load_dist_checkpointing")
    def test_load_checkpoint_hf_bridge_with_optimizer_keeps_loaded_weights(self, mock_load_dc, _mock_meta):
        """Same guarantee when the model weights come from the HF bridge path."""
        _make_v2_layout(self.ckpt_path, "optimizer")

        checkpoint_weight = torch.full((3,), 7.0)

        def fake_load(sharded_state_dict, ckpt_dir):
            if "optimizer" in sharded_state_dict:
                return {"optimizer": {"param_groups": [{"lr": 1e-3}], "state": {}}}
            return {}

        mock_load_dc.side_effect = fake_load

        weight = torch.zeros(3)
        model = _TrackingModel(weight)
        inner_optimizer = _FakeHybridDeviceOptimizer(weight)
        mgr = _make_manager(
            load_contents=["model", "optimizer"],
            bridge=MagicMock(),
            model=[model],
            optimizer=_FakeDistributedOptimizer(inner_optimizer),
        )

        def fake_bridge_load(hf_model_path):
            with torch.no_grad():
                weight.copy_(checkpoint_weight)

        with patch.object(mgr, "_load_model_as_hf_via_bridge", side_effect=fake_bridge_load):
            mgr.load_checkpoint(self.ckpt_path)

        torch.testing.assert_close(weight, checkpoint_weight, rtol=0, atol=0)


class TestLoadCheckpointDispatch:
    @pytest.fixture(autouse=True)
    def _tmpdir(self):
        self.test_dir = tempfile.mkdtemp()
        self.ckpt_path = os.path.join(self.test_dir, "global_step_1")
        os.makedirs(self.ckpt_path, exist_ok=True)
        yield
        shutil.rmtree(self.test_dir, ignore_errors=True)

    @patch(_PATCH_LOAD_META, return_value=None)
    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.load_dist_checkpointing")
    def test_hf_weight_load_model_via_bridge(self, mock_load_dc, _mock_meta):
        """On the HF path: model loads via bridge; optimizer/extra come from separate dist_ckpt dirs."""
        _make_v2_layout(self.ckpt_path, "optimizer", "extra")

        def fake_load(sharded_state_dict, ckpt_dir):
            if "optimizer" in sharded_state_dict:
                return {"optimizer": {"step": 1}, "lr_scheduler": {"last_epoch": 5}}
            if "rng_state" in sharded_state_dict:
                return {"rng_state": [{"random_rng_state": None}]}
            return {}

        mock_load_dc.side_effect = fake_load
        mgr = _make_manager(load_contents=["model", "optimizer", "extra"])

        with (
            patch.object(mgr, "_load_model_as_hf_via_bridge") as mock_bridge_load,
            patch.object(mgr, "load_rng_states"),
        ):
            mgr.load_checkpoint(self.ckpt_path)
            mock_bridge_load.assert_called_once()

        calls = _load_calls_by_subdir(mock_load_dc)
        assert set(calls) == {"optimizer", "extra"}
        assert "optimizer" in calls["optimizer"]
        assert "rng_state" in calls["extra"]
        assert "model" not in calls["optimizer"]

    @patch(_PATCH_LOAD_META, return_value=None)
    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.load_dist_checkpointing")
    def test_dist_ckpt_load_model_from_each_subdir(self, mock_load_dc, _mock_meta):
        """With dist_ckpt backend, all three subtrees are loaded independently."""
        _make_v2_layout(self.ckpt_path, "model", "optimizer", "extra")

        def fake_load(sharded_state_dict, ckpt_dir):
            if "model" in sharded_state_dict:
                return {"model": {"layer.weight": torch.zeros(1)}}
            if "optimizer" in sharded_state_dict:
                return {"optimizer": {"step": 1}}
            if "rng_state" in sharded_state_dict:
                return {"rng_state": [{"random_rng_state": None}]}
            return {}

        mock_load_dc.side_effect = fake_load
        mgr = _make_manager(
            load_contents=["model", "optimizer", "extra"],
            use_dist_checkpointing=True,
        )

        with patch.object(mgr, "load_rng_states"):
            mgr.load_checkpoint(self.ckpt_path)

        calls = _load_calls_by_subdir(mock_load_dc)
        assert set(calls) == {"model", "optimizer", "extra"}
        assert "model" in calls["model"]
        assert "optimizer" in calls["optimizer"]
        assert "rng_state" in calls["extra"]
        mgr.model[0].load_state_dict.assert_called_once()

    @patch(_PATCH_LOAD_META, return_value=None)
    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.load_dist_checkpointing")
    def test_load_optimizer_only(self, mock_load_dc, _mock_meta):
        """load_contents=['optimizer'] touches only the optimizer subtree."""
        _make_v2_layout(self.ckpt_path, "optimizer")
        mock_load_dc.return_value = {"optimizer": {"step": 1}}
        mgr = _make_manager(load_contents=["optimizer"])
        mgr.load_checkpoint(self.ckpt_path)

        calls = _load_calls_by_subdir(mock_load_dc)
        assert set(calls) == {"optimizer"}
        assert "optimizer" in calls["optimizer"]
        assert "rng_state" not in calls["optimizer"]
        mgr.optimizer.load_state_dict.assert_called_once()

    @patch(_PATCH_LOAD_META, return_value=None)
    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.load_dist_checkpointing")
    def test_load_extra_only(self, mock_load_dc, _mock_meta):
        """load_contents=['extra'] loads only RNG states from the extra subtree."""
        _make_v2_layout(self.ckpt_path, "extra")
        mock_load_dc.return_value = {"rng_state": [{"random_rng_state": None}]}
        mgr = _make_manager(load_contents=["extra"])

        with patch.object(mgr, "load_rng_states"):
            mgr.load_checkpoint(self.ckpt_path)

        calls = _load_calls_by_subdir(mock_load_dc)
        assert set(calls) == {"extra"}
        assert "rng_state" in calls["extra"]
        mgr.model[0].sharded_state_dict.assert_not_called()

    @patch(_PATCH_LOAD_META, return_value=None)
    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.load_dist_checkpointing")
    def test_load_rejects_legacy_layout(self, mock_load_dc, _mock_meta):
        """Loading a pre-v2 checkpoint (bare dist_ckpt/ or huggingface/ at root) must fail fast."""
        # Legacy layout: dist_ckpt/ directly at the root, NO model/optimizer/extra.
        legacy_dir = os.path.join(self.ckpt_path, "dist_ckpt")
        os.makedirs(legacy_dir, exist_ok=True)
        with open(os.path.join(legacy_dir, "common.pt"), "w") as f:
            f.write("")

        mgr = _make_manager(load_contents=["optimizer"])
        with pytest.raises(RuntimeError, match="deprecated Megatron checkpoint layout"):
            mgr.load_checkpoint(self.ckpt_path)
        mock_load_dc.assert_not_called()


# ===========================================================================
# Tests: save_checkpoint side effects (HF config, transformer config)
# ===========================================================================


class TestSaveCheckpointSideEffects:
    @pytest.fixture(autouse=True)
    def _tmpdir(self):
        self.test_dir = tempfile.mkdtemp()
        yield
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _save_path(self, step=0):
        return os.path.join(self.test_dir, f"global_step_{step}")

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_hf_config_saved_with_bridge(self, mock_save_dc):
        mgr = _make_manager(save_contents=["model"])
        mgr.save_checkpoint(self._save_path(), global_step=1)

        mgr.hf_config.save_pretrained.assert_called_once()
        mgr.processing_class.save_pretrained.assert_called_once()

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_hf_config_not_saved_without_model(self, mock_save_dc):
        mgr = _make_manager(save_contents=["optimizer"])
        mgr.save_checkpoint(self._save_path(), global_step=1)

        mgr.hf_config.save_pretrained.assert_not_called()

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_transformer_config_saved_with_extra(self, mock_save_dc):
        mgr = _make_manager(save_contents=["extra"])
        with patch.object(mgr, "_save_transformer_config") as mock_tc:
            mgr.save_checkpoint(self._save_path(), global_step=1)
            mock_tc.assert_called_once()

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_transformer_config_not_saved_without_extra(self, mock_save_dc):
        mgr = _make_manager(save_contents=["model"])
        with patch.object(mgr, "_save_transformer_config") as mock_tc:
            mgr.save_checkpoint(self._save_path(), global_step=1)
            mock_tc.assert_not_called()


# ===========================================================================
# Tests: model sharded state dict is NOT built when unnecessary
# ===========================================================================


class TestModelShardedStateDictNotBuiltUnnecessarily:
    @pytest.fixture(autouse=True)
    def _tmpdir(self):
        self.test_dir = tempfile.mkdtemp()
        yield
        shutil.rmtree(self.test_dir, ignore_errors=True)

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_extra_only_does_not_build_model_sd(self, mock_save_dc):
        mgr = _make_manager(save_contents=["extra"])
        with patch.object(mgr, "_save_transformer_config"):
            mgr.save_checkpoint(os.path.join(self.test_dir, "step_1"), global_step=1)
        mgr.model[0].sharded_state_dict.assert_not_called()

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_model_only_bridge_does_not_build_model_sd(self, mock_save_dc):
        """bridge model save uses bridge.save_hf_weights, not model.sharded_state_dict."""
        mgr = _make_manager(save_contents=["model"])
        mgr.save_checkpoint(os.path.join(self.test_dir, "step_1"), global_step=1)
        mgr.model[0].sharded_state_dict.assert_not_called()

    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.save_dist_checkpointing", return_value=None)
    def test_optimizer_does_build_model_sd(self, mock_save_dc):
        """Optimizer save needs model sharded SD as metadata input."""
        mgr = _make_manager(save_contents=["optimizer"])
        mgr.save_checkpoint(os.path.join(self.test_dir, "step_1"), global_step=1)
        mgr.model[0].sharded_state_dict.assert_called_once()

    @patch(_PATCH_LOAD_META, return_value=None)
    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.load_dist_checkpointing")
    def test_load_extra_only_does_not_build_model_sd(self, mock_load_dc, _mock_meta):
        mock_load_dc.return_value = {"rng_state": [{"random_rng_state": None}]}
        mgr = _make_manager(load_contents=["extra"])
        ckpt_path = os.path.join(self.test_dir, "step_1")
        _make_v2_layout(ckpt_path, "extra")

        with patch.object(mgr, "load_rng_states"):
            mgr.load_checkpoint(ckpt_path)
        mgr.model[0].sharded_state_dict.assert_not_called()

    @patch(_PATCH_LOAD_META, return_value=None)
    @patch("verl.workers.engine.megatron.utils.checkpoint_manager.load_dist_checkpointing")
    def test_load_optimizer_builds_model_sd(self, mock_load_dc, _mock_meta):
        """Loading optimizer needs model sharded SD as metadata input."""
        mock_load_dc.return_value = {"optimizer": {"step": 1}}
        mgr = _make_manager(load_contents=["optimizer"])
        ckpt_path = os.path.join(self.test_dir, "step_1")
        _make_v2_layout(ckpt_path, "optimizer")

        mgr.load_checkpoint(ckpt_path)
        mgr.model[0].sharded_state_dict.assert_called_once()
