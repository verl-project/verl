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

import errno
import os
import shutil
import tempfile
from dataclasses import replace
from queue import Empty, Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu
from megatron.core.dist_checkpointing.strategies.async_utils import AsyncRequest
from torch.distributed.checkpoint import CheckpointException

from verl.trainer.config import CheckpointConfig
from verl.workers.engine.checkpoint_lifecycle import (
    AsyncCheckpointError,
    CheckpointCoordinator,
    ParticipantPlan,
    SaveStage,
    WorkerSaveReceipt,
)
from verl.workers.engine.megatron.utils import dist_checkpointing as checkpoint_io
from verl.workers.engine.megatron.utils.checkpoint_manager import MegatronCheckpointManager
from verl.workers.engine.megatron.utils.dist_checkpointing import (
    TorchDistSaveShardedStrategy,
    _IsolatedSaveStrategy,
)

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
    async_save=False,
):
    if save_contents is None:
        save_contents = ["model", "optimizer", "extra"]
    if load_contents is None:
        load_contents = ["model", "optimizer", "extra"]

    ckpt_config = CheckpointConfig(
        save_contents=list(save_contents),
        load_contents=list(load_contents),
        async_save=async_save,
    )

    model = _make_mock_model()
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


@pytest.mark.parametrize("rank,fail_manifest", [(0, False), (0, True), (1, False)])
def test_coordinated_finalize_only_manifest_owner_scans(tmp_path, rank, fail_manifest):
    manager = _make_manager()
    manager.rank = rank
    manager.world_size = 2
    directory = tmp_path / "actor"
    directory.mkdir()
    manifest = directory / "ckpt_contents.json"

    def scan(path):
        assert rank == 0 and manifest.is_file()
        assert not (directory / "ckpt_contents.json.tmp").exists()

    with (
        patch("verl.workers.engine.checkpoint_lifecycle.fsync_tree", side_effect=scan) as sync,
        patch("os.replace", side_effect=OSError("manifest failure") if fail_manifest else os.replace),
        patch("torch.distributed.barrier", side_effect=AssertionError("unexpected barrier")),
    ):
        manager._finalize_save(
            local_path=str(directory),
            hdfs_path=None,
            global_step=1,
            max_ckpt_to_keep=None,
            saved_any_dist_ckpt=True,
            coordinated=True,
            run_id="run",
            attempt_id="attempt",
        )
        (receipt,) = manager.poll_async_saves(["attempt"])
        assert receipt.stage == (SaveStage.FAILED if fail_manifest else SaveStage.PERSISTED)
        if fail_manifest:
            assert "manifest failure" in receipt.error_message
        assert sync.call_count == int(rank == 0 and not fail_manifest)
        assert bool(receipt.files) == (rank == 0 and not fail_manifest)


class _NativeQueue:
    """Reproduce MCore's pop-before-finalize behavior without starting CUDA writers."""

    def __init__(self):
        self.calls = {}
        self.next_idx = 7
        self.ready = False

    def schedule_async_request(self, request):
        idx = self.next_idx
        self.next_idx += 1
        self.calls[idx] = request
        return idx

    def maybe_finalize_async_calls(self, blocking):
        assert not blocking
        completed = []
        while self.calls and self.ready:
            idx = next(iter(self.calls))
            for finalize in self.calls.pop(idx).finalize_fns:
                finalize()
            completed.append(idx)
        return completed

    def get_num_unfinalized_calls(self):
        return len(self.calls)


def _schedule(manager, aid, *, run_id="run", count=1, error=None):
    frozen = WorkerSaveReceipt(
        run_id=run_id,
        attempt_id=aid,
        global_step=1,
        role="actor",
        rank=0,
        world_size=1,
        storage_domain="local",
        stage=SaveStage.SOURCE_FROZEN,
    )
    manager._coord_receipts[aid] = frozen

    def persist():
        manager._coord_receipts[aid] = replace(frozen, stage=SaveStage.PERSISTED)

    requests = [AsyncRequest(async_fn=None, async_fn_args=(), finalize_fns=[]) for _ in range(count)]
    if error is not None:
        requests[-1].add_finalize_fn(MagicMock(side_effect=error))
    manager._dispatch_finalize(requests, persist, attempt_id=aid)


@pytest.mark.parametrize("wait, count", [(False, 1), (True, 2)])
@pytest.mark.parametrize("policy", ["log_and_keep_last", "fail_fast"])
def test_native_failure_preserves_fifo_and_reaches_error_policy(tmp_path, wait, count, policy):
    manager = _make_manager(async_save=True)
    manager._coord_queue = _NativeQueue()
    manager._coord_queue.ready = True
    error = CheckpointException("write failed", {}) if wait else OSError(errno.ENOSPC, "disk full")
    with CheckpointCoordinator(str(tmp_path), async_error_policy=policy) as coord:
        actor = ParticipantPlan(role="actor", rank=0, world_size=1, backend="megatron_dist", saved_contents=("model",))
        plan, _ = coord.create_attempt(1, (actor,))
        aid = plan.attempt_id
        _schedule(manager, "earlier")
        _schedule(manager, aid, run_id=plan.run_id, count=count, error=error)
        _schedule(manager, "later")
        if wait:
            (failure,) = manager.wait_async_saves([aid], timeout_s=1)
        else:
            (failure,) = manager.poll_async_saves([aid])
        assert failure.stage == SaveStage.FAILED
        assert failure.error_type == type(error).__name__
        assert failure.error_message == str(error)
        assert failure.failed_stage == "megatron_native_finalize"
        assert manager._coord_receipts["earlier"].stage == SaveStage.PERSISTED
        assert manager._coord_receipts["later"].stage == SaveStage.SOURCE_FROZEN
        assert manager._coord_calls == {9: ("later", ())}
        assert coord.record_receipt(failure) == SaveStage.FAILED
        if policy == "fail_fast":
            with pytest.raises(AsyncCheckpointError, match="megatron_native_finalize"):
                coord.check_errors()
        else:
            assert coord.check_errors()[0].attempt_id == aid
        assert manager.poll_async_saves(["later"])[0].stage == SaveStage.PERSISTED
        assert not manager._coord_calls


@pytest.mark.parametrize("timeout", [0, 0.025])
def test_native_timeout_leaves_writer_eligible_for_later_completion(timeout):
    manager = _make_manager(async_save=True)
    manager._coord_queue = _NativeQueue()
    _schedule(manager, "live")
    with patch("verl.workers.engine.megatron.utils.checkpoint_manager.time") as clock:
        clock.monotonic.side_effect = [0, 0, 0.01, 0.02, 0.025]
        (receipt,) = manager.wait_async_saves(["live"], timeout_s=timeout)
        assert sum(call.args[0] for call in clock.sleep.call_args_list) == pytest.approx(timeout)
    assert receipt.stage == SaveStage.SOURCE_FROZEN
    assert manager._coord_calls == {7: ("live", ())}
    manager._coord_queue.ready = True
    assert manager.wait_async_saves(["live"], timeout_s=1)[0].stage == SaveStage.PERSISTED
    assert not manager._coord_calls


def test_native_queue_error_before_release_keeps_live_writer():
    manager = _make_manager(async_save=True)
    manager._coord_queue = _NativeQueue()
    _schedule(manager, "live")
    with patch.object(manager._coord_queue, "maybe_finalize_async_calls", side_effect=RuntimeError("collective")):
        with pytest.raises(RuntimeError, match="collective"):
            manager.poll_async_saves(["live"])
    assert manager._coord_calls == {7: ("live", ())}
    assert manager.poll_async_saves(["live"])[0].stage == SaveStage.SOURCE_FROZEN


def _submit_contents(manager, shared, aid, payloads, observed, fail_at=None):
    """Simulate MCore capturing its IPC queue in both the writer and the finalizer."""
    queues = []
    strategy = _IsolatedSaveStrategy(queues)
    requests = []
    frozen = WorkerSaveReceipt(
        run_id="run",
        attempt_id=aid,
        global_step=1,
        role="actor",
        rank=0,
        world_size=1,
        storage_domain="local",
        stage=SaveStage.SOURCE_FROZEN,
    )
    manager._coord_receipts[aid] = frozen

    def capture(writer, index):
        def finalize():
            observed.append(writer.results_queue.get_nowait())
            if index == fail_at:
                raise CheckpointException("write failed", {})

        return AsyncRequest(async_fn=None, async_fn_args=(writer.results_queue,), finalize_fns=[finalize])

    with patch.object(TorchDistSaveShardedStrategy, "_get_save_and_finalize_callbacks", side_effect=capture):
        for index, payload in enumerate(payloads):
            writer = SimpleNamespace(results_queue=shared)
            req = strategy._get_save_and_finalize_callbacks(writer, index)
            req.async_fn_args[0].put(payload)
            requests.append(req)

    def persist():
        manager._coord_receipts[aid] = replace(frozen, stage=SaveStage.PERSISTED)

    manager._dispatch_finalize(requests, persist, attempt_id=aid, result_queues=queues)
    return queues


def test_colocated_managers_finalize_out_of_order_without_swapping_results():
    actor = _make_manager(async_save=True)
    critic = _make_manager(async_save=True)
    actor._coord_queue = _NativeQueue()
    critic._coord_queue = _NativeQueue()
    shared = Queue()
    shared._manager = SimpleNamespace(Queue=Queue)
    observed = []
    # Actor has sent results but has not exited when Critic is ready.
    _submit_contents(actor, shared, "one", ["actor-model", "actor-optim"], observed)
    _submit_contents(critic, shared, "one", ["critic-model"], observed)
    assert actor.poll_async_saves(["one"])[0].stage == SaveStage.SOURCE_FROZEN
    critic._coord_queue.ready = True
    assert critic.poll_async_saves(["one"])[0].stage == SaveStage.PERSISTED
    assert observed == ["critic-model"]
    actor._coord_queue.ready = True
    assert actor.poll_async_saves(["one"])[0].stage == SaveStage.PERSISTED
    assert observed == ["critic-model", "actor-model", "actor-optim"]
    assert shared.empty()


@pytest.mark.parametrize("fail_at", [0, 1])
def test_failed_content_drains_only_its_attempt_before_retry(fail_at):
    manager = _make_manager(async_save=True)
    manager._coord_queue = _NativeQueue()
    manager._coord_queue.ready = True
    shared = Queue()
    shared._manager = SimpleNamespace(Queue=Queue)
    observed = []
    old = ["old-model", "old-optim", "old-extra"]
    queues = _submit_contents(manager, shared, "old", old, observed, fail_at=fail_at)
    _submit_contents(manager, shared, "in-flight", ["other-model"], observed)
    (failure,) = manager.poll_async_saves(["old"])
    assert failure.stage == SaveStage.FAILED
    assert failure.error_type == "CheckpointException"
    assert observed == old[: fail_at + 1]
    for results in queues:
        with pytest.raises(Empty):
            results.get_nowait()
    _submit_contents(manager, shared, "retry", ["new-model", "new-optim"], observed)
    receipts = manager.wait_async_saves(["old", "in-flight", "retry"], timeout_s=1)
    assert [r.stage for r in receipts] == [SaveStage.FAILED, SaveStage.PERSISTED, SaveStage.PERSISTED]
    assert observed == old[: fail_at + 1] + ["other-model", "new-model", "new-optim"]
    assert not manager._coord_calls
    assert shared.empty()


def test_empty_rank_keeps_native_no_write_path():
    queues = []
    strategy = _IsolatedSaveStrategy(queues)
    writer = SimpleNamespace(results_queue=None)
    with patch.object(TorchDistSaveShardedStrategy, "_get_save_and_finalize_callbacks") as prepare:
        strategy._get_save_and_finalize_callbacks(writer, (), "mcore")
        prepare.assert_called_once_with(writer, (), "mcore")
    assert not queues and writer.results_queue is None


@pytest.mark.parametrize("coordinated", [True, False])
def test_coordinated_save_selects_native_mcore_writer_when_available(monkeypatch, coordinated):
    def save(state, path, *, async_strategy="nvrx", **kwargs):
        return async_strategy, kwargs["sharded_strategy"].base_strategy

    monkeypatch.setattr(checkpoint_io.dist_checkpointing, "save", save)
    strategy, writer = checkpoint_io.save_dist_checkpointing(
        {}, "unused", async_save=True, result_queues=[] if coordinated else None
    )
    assert strategy == ("mcore" if coordinated else "nvrx")
    assert isinstance(writer, _IsolatedSaveStrategy) == coordinated
