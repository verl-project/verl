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

"""CPU tests for PPOTrainer v1 coordinated checkpointing, sole authority, GC, and drain semantics."""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from omegaconf import OmegaConf

from verl.trainer.ppo.checkpoint_callback import CheckpointCallback
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils.misc.checkpoint_discovery import TRACKER_FILENAME
from verl.utils.misc.fs import find_latest_ckpt_path
from verl.workers.engine.checkpoint_lifecycle import (
    SaveStage,
    TrainerCheckpointCoordinator,
    WorkerSaveReceipt,
    compute_file_artifact,
    fsync_file,
    read_commit_manifest,
    worker_probe_storage_visibility,
)


class _StubTrainer(PPOTrainer):
    def on_step_end(self):
        pass

    def on_sample_end(self):
        pass


class _RealFileWorkerGroup:
    """In-process worker group performing real torch.save + fsync writes (supports sync & async)."""

    def __init__(self, role: str, world_size: int = 1):
        self.role = role
        self.world_size = world_size
        self.executor = ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()
        self._receipts: dict[str, WorkerSaveReceipt] = {}
        self._futures = {}
        self.legacy_save_calls = 0

    def probe_storage_visibility(self, root_path, relpath, token, use_async=False):
        return [worker_probe_storage_visibility(root_path, relpath, token, f"{self.role}_rank_0")]

    def save_checkpoint(self, *args, **kwargs):
        self.legacy_save_calls += 1

    def _write_artifacts(self, local_path: str, staging_root: str, step: int) -> tuple:
        os.makedirs(local_path, exist_ok=True)
        arts = []
        for fname in (
            f"model_world_size_{self.world_size}_rank_0.pt",
            f"optim_world_size_{self.world_size}_rank_0.pt",
            f"extra_state_world_size_{self.world_size}_rank_0.pt",
        ):
            fpath = os.path.join(local_path, fname)
            torch.save({"role": self.role, "step": step, "file": fname}, fpath)
            fsync_file(fpath)
            arts.append(compute_file_artifact(fpath, staging_root))
        cfg_path = os.path.join(local_path, "fsdp_config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write('{"FSDP_version": 2, "world_size": 1}')
            f.flush()
            os.fsync(f.fileno())
        arts.append(compute_file_artifact(cfg_path, staging_root))
        return tuple(arts)

    def save_checkpoint_coordinated(
        self, local_path, staging_root, run_id, attempt_id, global_step, role, storage_domain
    ):
        arts = self._write_artifacts(local_path, staging_root, global_step)
        rec = WorkerSaveReceipt(
            run_id=run_id,
            attempt_id=attempt_id,
            global_step=global_step,
            role=role,
            rank=0,
            world_size=self.world_size,
            storage_domain=storage_domain,
            stage=SaveStage.PERSISTED,
            files=arts,
            persisted_ts_ns=time.monotonic_ns(),
        )
        return [rec]

    def save_checkpoint_async(
        self, local_path, staging_root, run_id, attempt_id, global_step, role, storage_domain, max_in_flight_epochs=1
    ):
        frozen = WorkerSaveReceipt(
            run_id=run_id,
            attempt_id=attempt_id,
            global_step=global_step,
            role=role,
            rank=0,
            world_size=self.world_size,
            storage_domain=storage_domain,
            stage=SaveStage.SOURCE_FROZEN,
        )
        with self._lock:
            self._receipts[attempt_id] = frozen

        def _bg():
            arts = self._write_artifacts(local_path, staging_root, global_step)
            rec = WorkerSaveReceipt(
                run_id=run_id,
                attempt_id=attempt_id,
                global_step=global_step,
                role=role,
                rank=0,
                world_size=self.world_size,
                storage_domain=storage_domain,
                stage=SaveStage.PERSISTED,
                files=arts,
                persisted_ts_ns=time.monotonic_ns(),
            )
            with self._lock:
                self._receipts[attempt_id] = rec

        self._futures[attempt_id] = self.executor.submit(_bg)
        return [frozen]

    def poll_async_saves(self, attempt_ids):
        with self._lock:
            return [[self._receipts[aid] for aid in attempt_ids if aid in self._receipts]]

    def wait_async_saves(self, attempt_ids, timeout_s=120.0):
        for aid in attempt_ids:
            fut = self._futures.get(aid)
            if fut is not None:
                fut.result(timeout=timeout_s)
        return self.poll_async_saves(attempt_ids)

    def close(self):
        self.executor.shutdown(wait=True)


class _DummyDataLoader:
    def __init__(self, step=0):
        self._step = step

    def state_dict(self):
        return {"cursor": self._step}


def _make_trainer_shell(
    root_dir: str,
    *,
    async_save: bool,
    coordinated_commit: bool,
    strategy: str = "fsdp2",
    use_critic: bool = True,
    max_actor: int = 1,
    max_critic: int = 1,
    default_hdfs_dir=None,
):
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.use_critic = use_critic
    trainer.global_steps = 1
    trainer.streaming_dataloader = None
    trainer.train_dataloader = _DummyDataLoader(step=1)
    trainer._ckpt_coordinator = None
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "default_local_dir": root_dir,
                "default_hdfs_dir": default_hdfs_dir,
                "max_actor_ckpt_to_keep": max_actor,
                "max_critic_ckpt_to_keep": max_critic,
                "remove_previous_ckpt_in_save": False,
            },
            "actor_rollout_ref": {
                "actor": {
                    "strategy": strategy,
                    "checkpoint": {
                        "save_contents": ["model", "optimizer", "extra"],
                        "load_contents": ["model", "optimizer", "extra"],
                        "async_save": async_save,
                        "coordinated_commit": coordinated_commit,
                        "async_error_policy": "fail_fast",
                        "max_in_flight_epochs": 1,
                        "drain_timeout_s": 30.0,
                    },
                }
            },
            "critic": {
                "strategy": strategy,
                "checkpoint": {
                    "save_contents": ["model", "optimizer", "extra"],
                    "load_contents": ["model", "optimizer", "extra"],
                    "async_save": async_save,
                    "coordinated_commit": coordinated_commit,
                    "async_error_policy": "fail_fast",
                    "max_in_flight_epochs": 1,
                    "drain_timeout_s": 30.0,
                },
            },
        }
    )
    trainer.checkpoint_callback = CheckpointCallback(config=trainer.config)
    actor_wg = _RealFileWorkerGroup("actor")
    trainer.actor_rollout_wg = actor_wg
    critic_wg = _RealFileWorkerGroup("critic") if use_critic else None
    if critic_wg is not None:
        trainer.critic_wg = critic_wg
    return trainer, actor_wg, critic_wg


def test_asymmetric_retention_rejected_in_coordinated_mode(tmp_path):
    trainer, actor_wg, critic_wg = _make_trainer_shell(
        str(tmp_path), async_save=True, coordinated_commit=True, use_critic=True, max_actor=2, max_critic=1
    )
    try:
        with pytest.raises(ValueError, match="symmetric"):
            trainer._get_checkpoint_coordinator().ensure()
    finally:
        actor_wg.close()
        if critic_wg:
            critic_wg.close()


def test_hdfs_rejected_in_coordinated_mode(tmp_path):
    trainer, actor_wg, critic_wg = _make_trainer_shell(
        str(tmp_path),
        async_save=False,
        coordinated_commit=True,
        use_critic=False,
        default_hdfs_dir="hdfs://dummy/path",
    )
    try:
        with pytest.raises(NotImplementedError, match="remote"):
            trainer._get_checkpoint_coordinator().ensure()
    finally:
        actor_wg.close()


def test_coordinated_async_sole_authority_and_gc(tmp_path):
    root = str(tmp_path)
    trainer, actor_wg, critic_wg = _make_trainer_shell(
        root, async_save=True, coordinated_commit=True, use_critic=True, max_actor=1, max_critic=1
    )
    try:
        trainer.global_steps = 1
        trainer.train_dataloader._step = 1
        trainer._save_checkpoint()
        trainer._drain_checkpoint_coordinator(on_exception=False)

        assert find_latest_ckpt_path(root) == os.path.join(root, "global_step_1")
        manifest1 = read_commit_manifest(os.path.join(root, "global_step_1"))
        assert manifest1 is not None and manifest1["global_step"] == 1
        assert actor_wg.legacy_save_calls == 0
        assert critic_wg.legacy_save_calls == 0

        trainer.global_steps = 2
        trainer.train_dataloader._step = 2
        trainer._save_checkpoint()
        trainer._drain_checkpoint_coordinator(on_exception=False)

        assert find_latest_ckpt_path(root) == os.path.join(root, "global_step_2")
        assert not os.path.exists(os.path.join(root, "global_step_1"))
        assert os.path.isfile(os.path.join(root, "global_step_2", "data.pt"))
        assert os.path.isfile(os.path.join(root, "global_step_2", "actor", "model_world_size_1_rank_0.pt"))
        assert os.path.isfile(os.path.join(root, "global_step_2", "critic", "model_world_size_1_rank_0.pt"))
    finally:
        actor_wg.close()
        critic_wg.close()


def test_exception_drain_never_masks_training_exception(tmp_path):
    root = str(tmp_path)
    trainer, actor_wg, _ = _make_trainer_shell(
        root, async_save=True, coordinated_commit=True, use_critic=False, max_actor=1, max_critic=1
    )
    try:
        coord = trainer._get_checkpoint_coordinator().ensure()
        trainer.actor_rollout_wg.wait_async_saves = lambda ids, timeout_s=10.0: (_ for _ in ()).throw(
            RuntimeError("drain_secondary_failure")
        )
        coord.create_attempt(1, participants=())
        with pytest.raises(ValueError, match="original_training_bug"):
            try:
                raise ValueError("original_training_bug")
            except BaseException:
                trainer._drain_checkpoint_coordinator(on_exception=True)
                raise
    finally:
        actor_wg.close()


def test_megatron_legacy_async_unaffected_when_coordinated_false(tmp_path):
    trainer, actor_wg, _ = _make_trainer_shell(
        str(tmp_path), async_save=True, coordinated_commit=False, strategy="megatron", use_critic=False
    )
    try:
        assert TrainerCheckpointCoordinator.is_enabled(trainer) is False
    finally:
        actor_wg.close()


def test_fit_closes_readers_when_drain_raises():
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer._fit = Mock()
    trainer._drain_checkpoint_coordinator = Mock(side_effect=TimeoutError("drain failure"))
    trainer.close_dataloaders = Mock()
    with pytest.raises(TimeoutError, match="drain failure"):
        trainer.fit(None)
    trainer._drain_checkpoint_coordinator.assert_called_once_with(on_exception=False)
    trainer.close_dataloaders.assert_called_once_with()


@pytest.mark.parametrize(
    "strategy,async_save,coordinated,enabled",
    [
        ("megatron", True, False, False),
        ("megatron", True, True, True),
        ("megatron", False, True, True),
        ("fsdp", True, False, True),
        ("fsdp2", True, False, True),
        ("fsdp2", False, False, False),
    ],
)
def test_backend_activation(strategy, async_save, coordinated, enabled):
    trainer = SimpleNamespace(
        config={
            "actor_rollout_ref": {
                "actor": {
                    "strategy": strategy,
                    "checkpoint": {"async_save": async_save, "coordinated_commit": coordinated},
                }
            }
        }
    )
    assert TrainerCheckpointCoordinator.is_enabled(trainer) is enabled


@pytest.mark.parametrize("async_save", [False, True])
@pytest.mark.parametrize("role", ["actor", "critic"])
def test_missing_engine_adapter_rejected_before_staging(tmp_path, async_save, role):
    from verl.workers.engine_workers import TrainingWorker

    trainer, actor, critic = _make_trainer_shell(
        str(tmp_path), async_save=async_save, coordinated_commit=not async_save
    )
    worker = SimpleNamespace(engine=object())
    group = actor if role == "actor" else critic
    group.probe_storage_visibility = lambda *args, **kwargs: TrainingWorker.probe_storage_visibility(
        worker, *args, **kwargs
    )
    try:
        method = "save_checkpoint_async" if async_save else "save_checkpoint_coordinated"
        with pytest.raises(NotImplementedError, match=method):
            trainer._save_checkpoint()
        assert not any(path.is_dir() for path in (tmp_path / ".staging").iterdir())
        assert trainer._get_checkpoint_coordinator().coordinator is None
    finally:
        actor.close()
        critic.close()


def test_critic_only_settings_control_failure_backpressure_and_drain(tmp_path):
    trainer, actor, critic = _make_trainer_shell(str(tmp_path), async_save=False, coordinated_commit=False)
    cfg = trainer.config.critic.checkpoint
    cfg.async_save = True
    cfg.async_error_policy = "log_and_keep_last"
    cfg.max_in_flight_epochs = 2
    cfg.drain_timeout_s = 7.0
    coordinator = trainer._get_checkpoint_coordinator()
    critic.save_checkpoint_async = Mock(wraps=critic.save_checkpoint_async)
    critic.wait_async_saves = Mock(wraps=critic.wait_async_saves)
    try:
        plan = coordinator.save_checkpoint()
        assert coordinator.coordinator.async_error_policy == "log_and_keep_last"
        assert critic.save_checkpoint_async.call_args.args[-1] == 2
        assert not actor._futures
        coordinator.drain()
        critic.wait_async_saves.assert_called_once()
        assert critic.wait_async_saves.call_args.args == ([plan.attempt_id],)
        assert 0 < critic.wait_async_saves.call_args.kwargs["timeout_s"] <= 7.0

        trainer.global_steps = 2

        def fail(local_path, staging_root, run_id, attempt_id, global_step, role, storage_domain, limit):
            return [
                WorkerSaveReceipt(
                    run_id=run_id,
                    attempt_id=attempt_id,
                    global_step=global_step,
                    role=role,
                    rank=0,
                    world_size=1,
                    storage_domain=storage_domain,
                    stage=SaveStage.FAILED,
                    error_message="disk full",
                )
            ]

        critic.save_checkpoint_async = fail
        coordinator.save_checkpoint()
        assert coordinator.coordinator.committed_frontier_step == 1
        assert not list((tmp_path / ".staging").iterdir())
    finally:
        coordinator.drain(on_exception=True)
        actor.close()
        critic.close()


def test_inconsistent_policies_rejected_before_staging(tmp_path):
    trainer, actor, critic = _make_trainer_shell(str(tmp_path), async_save=True, coordinated_commit=True)
    trainer.config.critic.checkpoint.async_error_policy = "log_and_keep_last"
    try:
        with pytest.raises(ValueError, match="async_error_policy"):
            trainer._save_checkpoint()
        assert not (tmp_path / ".staging").exists()
    finally:
        actor.close()
        critic.close()


@pytest.mark.parametrize(
    "actor_contents,critic_contents,kind",
    [
        (["model", "optimizer", "extra"], ["model"], "partial_state"),
        (["hf_model"], ["model"], "partial_state"),
        (["hf_model"], ["hf_model"], "export_only"),
        (["model", "optimizer", "extra"], ["model", "optimizer", "extra"], "resumable_train"),
    ],
)
def test_manifest_classifies_all_model_roles(tmp_path, actor_contents, critic_contents, kind):
    trainer, actor, critic = _make_trainer_shell(str(tmp_path), async_save=False, coordinated_commit=True)
    trainer.config.actor_rollout_ref.actor.checkpoint.save_contents = actor_contents
    trainer.config.critic.checkpoint.save_contents = critic_contents
    try:
        trainer._save_checkpoint()
        assert read_commit_manifest(str(tmp_path / "global_step_1"))["artifact_kind"] == kind
        selected = find_latest_ckpt_path(str(tmp_path), required_artifact_kinds=("resumable_train",))
        assert (selected is not None) == (kind == "resumable_train")
    finally:
        trainer._drain_checkpoint_coordinator(on_exception=True)
        actor.close()
        critic.close()


def test_drain_collects_outstanding_worker_after_driver_failure(tmp_path):
    trainer, actor, _ = _make_trainer_shell(str(tmp_path), async_save=True, coordinated_commit=True, use_critic=False)
    coordinator = trainer._get_checkpoint_coordinator()
    trainer.train_dataloader.state_dict = Mock(side_effect=OSError("reader state unavailable"))
    try:
        with pytest.raises(OSError, match="reader state unavailable"):
            trainer._save_checkpoint()
        assert len(coordinator.coordinator.in_flight_attempt_ids()) == 1
        coordinator.drain(on_exception=True)
        assert not list((tmp_path / ".staging").iterdir())
        assert not (tmp_path / "global_step_1").exists()
    finally:
        coordinator.drain(on_exception=True)
        actor.close()


def test_joint_epoch_obeys_tighter_limits(tmp_path):
    trainer, actor, critic = _make_trainer_shell(str(tmp_path), async_save=True, coordinated_commit=True)
    trainer.config.actor_rollout_ref.actor.checkpoint.max_in_flight_epochs = 5
    trainer.config.critic.checkpoint.max_in_flight_epochs = 2
    trainer.config.actor_rollout_ref.actor.checkpoint.drain_timeout_s = 8
    coordinator = trainer._get_checkpoint_coordinator()
    try:
        assert coordinator._resolve_epoch_settings() == ("fail_fast", 2, 8)
        trainer.config.critic.checkpoint.drain_timeout_s = 0
        with pytest.raises(ValueError, match="drain_timeout_s"):
            coordinator.ensure()
    finally:
        actor.close()
        critic.close()


@pytest.mark.parametrize("async_save,failed", [(False, True), (False, False), (True, False)])
def test_on_save_only_for_eligible_attempts(tmp_path, async_save, failed):
    trainer, actor, _ = _make_trainer_shell(
        str(tmp_path), async_save=async_save, coordinated_commit=True, use_critic=False
    )
    trainer.config.actor_rollout_ref.actor.checkpoint.async_error_policy = "log_and_keep_last"
    trainer.checkpoint_callback = Mock()
    if failed:
        save = actor.save_checkpoint_coordinated

        def fail(*args, **kwargs):
            (receipt,) = save(*args, **kwargs)
            return [replace(receipt, stage=SaveStage.FAILED, error_message="disk full")]

        actor.save_checkpoint_coordinated = fail
    try:
        trainer._save_checkpoint()
        path = tmp_path / "global_step_1"
        if failed:
            trainer.checkpoint_callback.on_save.assert_not_called()
            assert not path.exists()
        else:
            trainer.checkpoint_callback.on_save.assert_called_once_with(
                trainer=trainer, global_step=1, checkpoint_dir=str(path), async_save=async_save
            )
            assert path.is_dir() == (not async_save)
    finally:
        trainer._drain_checkpoint_coordinator()
        actor.close()


def test_auto_resume_selects_each_active_roles_load_contents(tmp_path):
    trainer, actor, critic = _make_trainer_shell(
        str(tmp_path), async_save=False, coordinated_commit=True, max_actor=4, max_critic=4
    )
    trainer.config.trainer.resume_mode = "auto"
    trainer.config.trainer.del_local_ckpt_after_load = False
    trainer.config.data = {}
    actor.load_checkpoint = Mock()
    critic.load_checkpoint = Mock()
    actor_cfg = trainer.config.actor_rollout_ref.actor.checkpoint
    critic_cfg = trainer.config.critic.checkpoint
    tracker = tmp_path / TRACKER_FILENAME

    def resume(step):
        trainer._load_checkpoint()
        assert trainer.global_steps == step
        path = tmp_path / f"global_step_{step}"
        actor.load_checkpoint.assert_called_once_with(local_path=str(path / "actor"), del_local_after_load=False)
        actor.load_checkpoint.reset_mock()
        if trainer.use_critic:
            critic.load_checkpoint.assert_called_once_with(local_path=str(path / "critic"), del_local_after_load=False)
            critic.load_checkpoint.reset_mock()
        else:
            critic.load_checkpoint.assert_not_called()

    try:
        trainer._save_checkpoint()
        trainer.global_steps = 2
        actor_cfg.save_contents = ["hf_model"]
        critic_cfg.save_contents = ["hf_model"]
        trainer._save_checkpoint()
        tracker.write_text("1")
        resume(1)
        trainer.global_steps = 3
        actor_cfg.save_contents = ["model"]
        critic_cfg.save_contents = ["model", "optimizer", "extra"]
        trainer._save_checkpoint()
        resume(1)
        assert tracker.read_text() == "3"
        actor_cfg.load_contents = ["model"]
        resume(3)
        trainer.global_steps = 4
        trainer.use_critic = False
        trainer._save_checkpoint()
        resume(4)
        trainer.use_critic = True
        resume(3)
        assert tracker.read_text() == "4"
        # Legacy saves have no manifest and rely on the completion tracker.
        (tmp_path / "global_step_5").mkdir()
        tracker.write_text("5")
        resume(5)
    finally:
        trainer._drain_checkpoint_coordinator()
        actor.close()
        critic.close()


def test_worker_waits_share_one_deadline():
    actor = Mock()
    critic = Mock()
    actor.wait_async_saves.return_value = []
    critic.wait_async_saves.return_value = []
    trainer = SimpleNamespace(actor_rollout_wg=actor, critic_wg=critic, use_critic=True)
    coordinator = TrainerCheckpointCoordinator(trainer)
    with patch("verl.workers.engine.checkpoint_lifecycle.time") as clock:
        clock.monotonic.side_effect = [10, 18]
        coordinator._wait_for_workers(Mock(), ["attempt"], deadline=17)
    actor.wait_async_saves.assert_called_once_with(["attempt"], timeout_s=7)
    critic.wait_async_saves.assert_called_once_with(["attempt"], timeout_s=0)


@pytest.mark.parametrize("role", ["actor", "critic"])
@pytest.mark.parametrize("saved, requested", [("hf_model", "model"), ("model", "hf_model")])
def test_auto_resume_megatron_hf_alias_is_role_specific(tmp_path, role, saved, requested):
    trainer, actor, critic = _make_trainer_shell(
        str(tmp_path), async_save=False, coordinated_commit=True, strategy="megatron"
    )
    trainer.config.trainer.resume_mode = "auto"
    trainer.config.trainer.del_local_ckpt_after_load = False
    trainer.config.data = {}
    actor.load_checkpoint = Mock()
    critic.load_checkpoint = Mock()
    actor_cfg = trainer.config.actor_rollout_ref
    actor_cfg.model = {}
    trainer.config.critic.model = {}
    cfg = actor_cfg.actor if role == "actor" else trainer.config.critic
    model = actor_cfg.model if role == "actor" else cfg.model
    cfg.megatron = {"use_dist_checkpointing": False}
    cfg.checkpoint.save_contents = [saved]
    cfg.checkpoint.load_contents = [requested]

    def check(step):
        actor.load_checkpoint.reset_mock()
        critic.load_checkpoint.reset_mock()
        trainer._load_checkpoint()
        assert trainer.global_steps == step
        assert actor.load_checkpoint.called == critic.load_checkpoint.called == bool(step)

    try:
        trainer._save_checkpoint()
        # The file worker normally writes FSDP fixtures. Model the two
        # Megatron-Bridge weight trees in the published manifest.
        path = tmp_path / "global_step_1/COMMIT.json"
        manifest = json.loads(path.read_text())
        for name in ("actor", "critic"):
            weights = path.parent / name / "model/huggingface/pytorch_model.bin"
            weights.parent.mkdir(parents=True)
            torch.save({"weight": torch.ones(1)}, weights)
            manifest["artifacts"].append(compute_file_artifact(str(weights), str(path.parent)).to_dict())
        path.write_text(json.dumps(manifest))
        check(1)
        for missing in ["optimizer", "extra"]:
            cfg.checkpoint.load_contents = [requested, missing]
            check(0)
        cfg.checkpoint.load_contents = [requested]
        cfg.megatron.use_dist_checkpointing = True
        check(0)
        cfg.megatron.use_dist_checkpointing = False
        model.lora = {"rank": 4}
        check(0)
        model.lora.rank = 0
        cfg.strategy = "fsdp2"
        check(0)
        cfg.strategy = "megatron"
        check(1)
        if saved == "hf_model":
            # A manifest alone cannot restore weights lost after publication.
            (path.parent / role / "model/huggingface/pytorch_model.bin").unlink()
            check(0)
        else:
            manifest["artifacts"] = [
                entry
                for entry in manifest["artifacts"]
                if not entry["relpath"].startswith(f"{role}/model/huggingface/")
            ]
            manifest["artifacts"].append({"relpath": f"{role}/model/dist_ckpt/.metadata"})
            path.write_text(json.dumps(manifest))
            check(0)
    finally:
        trainer._drain_checkpoint_coordinator()
        actor.close()
        critic.close()
