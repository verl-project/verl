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
"""verl settings that must reach torchtitan: LR horizon, clip_grad, save_freq, max_ckpt_to_keep, offload.

torchtitan's ``Trainer`` is patched, so only verl's mapping is under test. ``torchtitan.*`` is
stubbed when it is not installed, as ``test_veomni_optimizer_build_on_cpu.py`` does for VeOmni.
"""

import importlib.util
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

_stubs = {}
if importlib.util.find_spec("torchtitan") is None:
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
        "torchtitan.models.qwen3",
        "torchtitan.trainer",
    ):
        _stubs[_mod] = MagicMock()
    # A real class: NoOpDataLoader and its Config subclass these.
    _base_dataloader = type("BaseDataLoader", (), {"Config": type("Config", (), {})})
    _stubs["torchtitan.components.dataloader"] = SimpleNamespace(BaseDataLoader=_base_dataloader)
sys.modules.update(_stubs)

from verl.workers.config import TorchtitanEngineConfig, TorchtitanOptimizerConfig  # noqa: E402
from verl.workers.engine.torchtitan import transformer_impl  # noqa: E402
from verl.workers.engine.torchtitan.transformer_impl import TorchTitanEngine  # noqa: E402

# Only the import above needs them; other tests in this process should see torchtitan as missing.
for _mod in _stubs:
    del sys.modules[_mod]


def _engine(**optim_kwargs):
    engine = TorchTitanEngine.__new__(TorchTitanEngine)
    engine.model_config = SimpleNamespace(hf_config=None, path="/models/qwen3")
    engine.engine_config = TorchtitanEngineConfig()
    engine.optimizer_config = TorchtitanOptimizerConfig(**optim_kwargs)
    engine._saved_checkpoints = []
    engine._is_offload_param = False
    engine._is_offload_optimizer = False
    return engine


@contextmanager
def _patched_torchtitan():
    names = ("OptimizersContainer", "ParamGroupConfig", "LRSchedulersContainer", "CheckpointManager", "Trainer")
    with (
        patch.object(transformer_impl, "derive_torchtitan_name_and_flavor", return_value=("qwen3", "0.6B")),
        patch.object(transformer_impl, "importlib"),
        patch.object(transformer_impl, "log_gpu_memory_usage"),  # needs a GPU
        patch.multiple(transformer_impl, TrainingConfig=MagicMock(return_value=SimpleNamespace(seq_len=2048))),
        patch.multiple(transformer_impl, **{name: MagicMock() for name in names}),
    ):
        yield transformer_impl


def _build_trainer(engine):
    """Run ``_build_trainer`` and return the kwargs each torchtitan config was built with."""
    with _patched_torchtitan() as titan:
        engine._build_trainer()
        return SimpleNamespace(
            lr=titan.LRSchedulersContainer.Config.call_args.kwargs,
            checkpoint=titan.CheckpointManager.Config.call_args.kwargs,
        )


def test_lr_schedule_spans_verl_training_steps():
    built = _build_trainer(_engine(lr=1e-5, total_training_steps=200, lr_warmup_steps_ratio=0.1))
    assert built.lr["total_steps"] == 200
    assert built.lr["warmup_steps"] == 20


def test_lr_schedule_reads_total_steps_set_after_construction():
    # SFTTrainer fills in total_training_steps between constructing the engine and initialize().
    model_config = SimpleNamespace(hf_config=None, path="/models/qwen3", use_remove_padding=True)
    optimizer_config = TorchtitanOptimizerConfig(lr=1e-5)
    with patch.object(TorchTitanEngine, "_init_device_mesh"), _patched_torchtitan() as titan:
        engine = TorchTitanEngine(model_config, TorchtitanEngineConfig(), optimizer_config, checkpoint_config=None)
        titan.Trainer.assert_not_called()
        optimizer_config.total_training_steps = 200
        engine.initialize()
        titan.Trainer.assert_called_once()
        assert titan.LRSchedulersContainer.Config.call_args.kwargs["total_steps"] == 200


def test_lr_is_constant_by_default():
    assert _build_trainer(_engine(lr=1e-5, total_training_steps=200)).lr["min_lr_factor"] == 1.0


def test_unknown_total_steps_falls_back_to_torchtitan():
    assert _build_trainer(_engine(lr=1e-5)).lr["total_steps"] is None


def test_every_save_call_is_on_the_checkpoint_interval():
    checkpoint = _build_trainer(_engine(lr=1e-5)).checkpoint
    assert checkpoint["interval"] == 1
    # verl rotates the checkpoints itself.
    assert checkpoint["keep_latest_k"] == 0


def test_optimizer_step_clips_to_clip_grad():
    engine = _engine(lr=1e-5, clip_grad=0.25)
    engine.module = [torch.nn.Linear(2, 2)]
    engine.optimizer = MagicMock()
    engine.parallel_dims = MagicMock()
    engine.config = MagicMock()
    with patch.object(transformer_impl, "dist_utils") as dist_utils:
        dist_utils.clip_grad_norm_.return_value = torch.tensor(1.0)
        engine.optimizer_step()
    assert dist_utils.clip_grad_norm_.call_args.args[1] == 0.25


def test_offload_reaches_the_wrapped_optimizers_and_drops_the_cached_state_dict():
    engine = _engine(lr=1e-5)
    engine.module = [torch.nn.Linear(2, 2)]
    engine.optimizer = [MagicMock(), MagicMock()]  # torchtitan's container iterates over its optimizers
    wrapper = SimpleNamespace(cached_state_dict=dict(engine.module[0].state_dict()))
    engine.checkpointer = SimpleNamespace(states={transformer_impl.MODEL: wrapper})
    cached_at_offload = []
    with (
        patch.object(transformer_impl, "offload_fsdp_optimizer") as offload_optimizer,
        patch.object(
            transformer_impl,
            "offload_fsdp_model_to_cpu",
            side_effect=lambda module: cached_at_offload.append(len(wrapper.cached_state_dict)),
        ) as offload_model,
        patch.object(transformer_impl, "load_fsdp_optimizer") as load_optimizer,
        patch.object(transformer_impl, "load_fsdp_model_to_gpu") as load_model,
    ):
        engine.to("cpu")
        engine.to(transformer_impl.get_device_name())
    assert [call.args[0] for call in offload_optimizer.call_args_list] == engine.optimizer
    assert [call.args[0] for call in load_optimizer.call_args_list] == engine.optimizer
    offload_model.assert_called_once_with(engine.module[0])
    load_model.assert_called_once_with(engine.module[0])
    # Emptied before the model moves, so that offload_fsdp_model_to_cpu's empty_cache() releases the memory.
    assert cached_at_offload == [0]


class _Checkpointer:
    """Writes ``<folder>/step-N`` like torchtitan's manager, unless told the step is off the interval."""

    def __init__(self, writes=True):
        self.writes = writes
        self.folder = None

    def save(self, curr_step):
        if self.writes:
            path = f"{self.folder}/step-{curr_step}"
            transformer_impl.os.makedirs(path, exist_ok=True)
            open(f"{path}/.metadata", "w").close()
        return self.writes


@pytest.fixture
def single_rank():
    with (
        patch.object(transformer_impl.torch.distributed, "barrier"),
        patch.object(transformer_impl.torch.distributed, "get_rank", return_value=0),
    ):
        yield


def _saved_steps(root):
    return sorted(int(path.parent.name.removeprefix("step-")) for path in root.rglob(".metadata"))


# The PPO trainer saves to global_step_N/actor, the SFT trainers to global_step_N.
@pytest.mark.parametrize("subdir", ["/actor", ""])
@pytest.mark.parametrize("keep, expected", [(None, [2, 4, 6]), (2, [4, 6]), (1, [6])])
def test_max_ckpt_to_keep(tmp_path, single_rank, subdir, keep, expected):
    engine = _engine(lr=1e-5)
    engine.checkpointer = _Checkpointer()
    for step in (2, 4, 6):
        local_path = tmp_path / f"global_step_{step}{subdir}"
        engine.save_checkpoint(str(local_path), global_step=step, max_ckpt_to_keep=keep)
        local_path.mkdir(parents=True)  # the trainer adds its own files here after the engine saved
    assert _saved_steps(tmp_path) == expected
    assert [step for step in (2, 4, 6) if (tmp_path / f"global_step_{step}{subdir}").exists()] == expected


def test_saving_a_step_twice_does_not_delete_it(tmp_path, single_rank):
    engine = _engine(lr=1e-5)
    engine.checkpointer = _Checkpointer()
    for _ in range(2):
        engine.save_checkpoint(f"{tmp_path}/global_step_2/actor", global_step=2, max_ckpt_to_keep=1)
    assert _saved_steps(tmp_path) == [2]


def test_skipped_save_raises(tmp_path, single_rank):
    engine = _engine(lr=1e-5)
    engine.checkpointer = _Checkpointer(writes=False)
    with pytest.raises(RuntimeError, match="did not write a checkpoint for step 2"):
        engine.save_checkpoint(f"{tmp_path}/global_step_2/actor", global_step=2)
