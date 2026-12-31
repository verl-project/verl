# Copyright 2026 Individual Contributor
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

"""Exercise the bridge and actual trainer method bodies without Ray/GPU imports."""

import asyncio
import contextlib
import importlib.util
import logging
import sys
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from omegaconf import OmegaConf, open_dict
from omegaconf.errors import ReadonlyConfigError

from verl.utils.dataset import dataloader as bridge

ROOT = Path(__file__).resolve().parents[3]


class FixtureLoader:
    instances = []

    def __init__(self, *, arg1, arg2, _data_config, _split, _batch_size, _tokenizer, _processor, _collate_fn):
        self.arg1, self.arg2 = arg1, arg2
        self.context, self.split, self.batch_size = _data_config, _split, _batch_size
        self.runtime = (_tokenizer, _processor, _collate_fn)
        self.cursor = 0
        self.closed = 0
        self.instances.append(self)
        if arg2.get("fail_val") and _split == "val":
            raise RuntimeError("source unavailable")

    def __iter__(self):
        if self.split == "val":
            self.cursor = 0
        while self.cursor < self.arg2.get("batches", 6):
            position = self.cursor
            self.cursor += 1
            yield {
                "raw_prompt": [[{"role": "user", "content": str(position)}] for _ in range(self.batch_size)],
                "extra_info": [{"position": position} for _ in range(self.batch_size)],
            }

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        self.cursor = state["cursor"]

    def close(self):
        self.closed += 1


class SizedLoader(FixtureLoader):
    def __len__(self):
        return self.arg2.get("batches", 6)

    def __iter__(self):
        if self.cursor == len(self):
            self.cursor = 0
        yield from super().__iter__()


class IterableOnly(FixtureLoader):
    state_dict = None
    load_state_dict = None


class RepeatingLoader(IterableOnly):
    def __iter__(self):
        while True:
            self.cursor = 0
            yield from super().__iter__()


class SaveOnly(FixtureLoader):
    load_state_dict = None


def loader_factory(**kwargs):
    return FixtureLoader(**kwargs)


def stateless_factory(**kwargs):
    return IterableOnly(**kwargs)


def config(loader=FixtureLoader):
    return OmegaConf.create(
        {
            "data": {
                "custom_dataloader": {
                    "_target_": f"{__name__}.{loader.__name__}",
                    "arg1": "${data.prompt_key}",
                    "arg2": {"arg2_1": "value2"},
                },
                "custom_cls": {"path": None, "name": None},
                "prompt_key": "prompt",
                "train_batch_size": 4,
                "gen_batch_size": 2,
                "val_batch_size": None,
            },
            "algorithm": {"filter_groups": {"enable": False}},
            "trainer": {
                "use_v1": True,
                "v1": {"trainer_mode": "sync", "sampler": {"sync_refill_failed_groups": False}},
                "total_training_steps": 3,
                "total_epochs": 1,
                "val_before_train": False,
                "val_only": False,
                "test_freq": -1,
                "save_freq": -1,
                "project_name": "test",
                "experiment_name": "test",
                "logger": [],
            },
            "actor_rollout_ref": {"actor": {"optim": {"lr": 1e-4}}},
            "global_profiler": {"steps": None},
        }
    )


def make_loader(cfg, split="train", batch_size=2):
    return bridge.create_custom_dataloader(
        cfg.data, split=split, batch_size=batch_size, tokenizer=None, processor=None, collate_fn=None
    )


def test_constructor_kwargs_context_and_nested_targets():
    cfg = config()
    cfg.data.custom_dataloader.arg2["_target_"] = "not.imported.NestedClass"
    train, val = make_loader(cfg), make_loader(cfg, split="val")
    assert train is not val
    assert train.arg1 == "prompt"
    assert train.arg2.arg2_1 == "value2"
    assert train.arg2._target_ == "not.imported.NestedClass"
    assert train.split == "train" and val.split == "val"
    assert train.context.custom_dataloader._target_ == cfg.data.custom_dataloader._target_
    assert OmegaConf.is_readonly(train.context)
    with pytest.raises(ReadonlyConfigError):
        train.context.train_batch_size = 100
    assert cfg.data.train_batch_size == 4
    assert not OmegaConf.is_readonly(cfg.data)


def test_runtime_inputs_are_not_reinterpreted_as_hydra_configs():
    @dataclass
    class RuntimeProcessor:
        name: str

    tokenizer, processor = object(), RuntimeProcessor("live")
    collate = lambda batch: batch
    loader = bridge.create_custom_dataloader(
        config().data, split="train", batch_size=2, tokenizer=tokenizer, processor=processor, collate_fn=collate
    )
    assert loader.runtime[0] is tokenizer
    assert loader.runtime[1] is processor
    assert loader.runtime[2] is collate


@pytest.mark.parametrize("name", sorted(bridge.RUNTIME_ARGUMENTS | {"_args_", "_partial_", "_convert_", "_recursive_"}))
def test_reserved_arguments_are_rejected(name):
    cfg = config()
    cfg.data.custom_dataloader[name] = None
    with pytest.raises(ValueError, match="reserved"):
        make_loader(cfg)


def test_custom_dataset_conflict_and_class_requirement_outside_sync():
    cfg = config()
    cfg.data.custom_cls.path = "custom_dataset"
    with pytest.raises(ValueError, match="cannot be combined"):
        make_loader(cfg)
    cfg.data.custom_cls.path = None
    cfg.data.custom_dataloader._target_ = f"{__name__}.loader_factory"
    with pytest.raises(ValueError, match="custom train dataloader"):
        make_loader(cfg)


@pytest.mark.parametrize(
    "target", [None, "", " ", "Loader", "bad..target", "missing.module.Loader", f"{__name__}.ROOT"]
)
def test_invalid_sync_target(target):
    cfg = config()
    if target is None:
        del cfg.data.custom_dataloader["_target_"]
    else:
        cfg.data.custom_dataloader._target_ = target
    with pytest.raises(ValueError, match="_target_"):
        bridge.create_custom_dataloaders(cfg, trainer_mode="sync", tokenizer=None, processor=None, collate_fn=None)


@pytest.mark.parametrize("mode", ["colocate_async", "separate_async"])
def test_async_still_requires_a_class(mode):
    with pytest.raises(ValueError, match="custom train dataloader"):
        bridge.create_custom_dataloaders(
            config(loader_factory), trainer_mode=mode, tokenizer=None, processor=None, collate_fn=None
        )


def test_unknown_user_argument_is_not_silently_discarded():
    cfg = config()
    cfg.data.custom_dataloader.typo = True
    with pytest.raises(ValueError, match="typo"):
        make_loader(cfg)


@pytest.mark.parametrize("mode", ["sync", "colocate_async", "separate_async"])
def test_config_validation_accepts_all_v1_modes_with_compatibility_flag(mode, monkeypatch):
    module_spec = importlib.util.spec_from_file_location("config_validation", ROOT / "verl/trainer/utils/config.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    monkeypatch.setattr(module, "omega_conf_to_dataclass", lambda cfg: SimpleNamespace(validate=lambda *args: None))
    cfg = config()
    cfg.trainer.update(n_gpus_per_node=1, nnodes=1)
    cfg.trainer.v1.trainer_mode = mode
    cfg.actor_rollout_ref.actor.update(use_dynamic_bsz=True, policy_loss={})
    cfg.actor_rollout_ref.update(model={}, rollout={"val_kwargs": {"do_sample": False}})
    module.validate_config(cfg, use_reference_policy=False, use_critic=False)

    cfg.trainer.use_v1 = False
    module.validate_config(cfg, use_reference_policy=False, use_critic=False)


def test_training_and_validation_accept_iteration_without_checkpoint_methods():
    cfg = config(IterableOnly)
    train, val = make_loader(cfg), make_loader(cfg, split="val")
    assert next(iter(train)) == next(iter(val))
    assert train.closed == val.closed == 0


def test_partial_checkpoint_interface_is_rejected_and_closed():
    cfg = config(SaveOnly)
    with pytest.raises(TypeError, match="state_dict"):
        make_loader(cfg)
    assert FixtureLoader.instances[-1].closed == 1


def test_resume_preserves_next_batch_and_validation_restarts():
    cfg = config()
    train = make_loader(cfg)
    iterator = iter(train)
    next(iterator)
    state = train.state_dict()
    expected = next(iterator)
    restored = make_loader(cfg)
    restored.load_state_dict(state)
    assert next(iter(restored)) == expected
    val = make_loader(cfg, split="val")
    assert list(val) == list(val)


@pytest.mark.parametrize(
    "batch",
    [
        None,
        {},
        {"raw_prompt": []},
        {"raw_prompt": [[], []], "extra_info": [{}]},
        {"raw_prompt": [[], []], "scalar": 1},
        {"raw_prompt": [[], []], "text": "ab"},
    ],
)
def test_invalid_batches_fail_without_an_extra_read(batch):
    with pytest.raises((TypeError, ValueError)):
        bridge.validate_custom_batch(batch, split="train", batch_size=2)


def test_validation_allows_a_short_tail_but_training_does_not():
    batch = {"raw_prompt": [[{"role": "user", "content": "hello"}]]}
    bridge.validate_custom_batch(batch, split="val", batch_size=2)
    with pytest.raises(ValueError, match="expected batch size"):
        bridge.validate_custom_batch(batch, split="train", batch_size=2)


def test_cleanup_attempts_both_loaders_and_surfaces_errors():
    first = SimpleNamespace(close=Mock(side_effect=RuntimeError("close failed")))
    second = SimpleNamespace(close=Mock())
    with pytest.raises(RuntimeError, match="close failed"):
        bridge.close_dataloaders(first, second, first)
    first.close.assert_called_once()
    second.close.assert_called_once()


def test_cleanup_failure_does_not_replace_the_training_error(caplog):
    loader = SimpleNamespace(close=Mock(side_effect=RuntimeError("close failed")))
    with pytest.raises(ValueError, match="training failed"):
        try:
            raise ValueError("training failed")
        finally:
            bridge.close_dataloaders(loader)
    assert "Custom dataloader cleanup failed" in caplog.text


class Batch(dict):
    def __len__(self):
        return len(self["raw_prompt"])

    def select(self, *keys):
        return Batch({key: self[key] for key in keys})


class MemoryQueue:
    """Only the TransferQueue I/O boundary is faked; replay decisions use production code."""

    def __init__(self):
        self.tags = defaultdict(dict)
        self.fields = defaultdict(dict)
        self.checkpoints = {}

    def init(self, *args, **kwargs):
        pass

    def kv_list(self, partition_id=None):
        return deepcopy(self.tags if partition_id is None else {partition_id: self.tags[partition_id]})

    def kv_batch_put(self, *, keys, partition_id, tags, fields=None):
        for index, (key, tag) in enumerate(zip(keys, tags, strict=True)):
            self.tags[partition_id][key] = tag
            if fields is not None:
                self.fields[partition_id][key] = {name: values[index] for name, values in fields.items()}

    def kv_clear(self, *, keys, partition_id):
        for key in keys:
            self.tags[partition_id].pop(key, None)
            self.fields[partition_id].pop(key, None)

    def kv_batch_get(self, *, keys, partition_id, select_fields=None):
        rows = [self.fields[partition_id][key] for key in keys]
        return Batch({name: [row[name] for row in rows] for name in (select_fields or rows[0])})

    def save_checkpoint(self, path, **kwargs):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.checkpoints[path] = deepcopy((self.tags, self.fields))

    def load_checkpoint(self, path):
        self.tags, self.fields = deepcopy(self.checkpoints[path])


class _RemoteMethod:
    def __init__(self, loop, fn):
        self._loop = loop
        self._fn = fn

    def remote(self, *args, **kwargs):
        async def _call():
            result = self._fn(*args, **kwargs)
            if asyncio.iscoroutine(result):
                return await result
            return result

        return self._loop.run_until_complete(_call())


class _LocalActorProxy:
    """Drive a real StreamingDataloader instance in-process through the `.method.remote()` contract."""

    def __init__(self, target):
        self._target = target
        self._loop = asyncio.new_event_loop()

    def __getattr__(self, name):
        attr = getattr(self._target, name)
        if callable(attr):
            return _RemoteMethod(self._loop, attr)
        return attr

    def close_loop(self):
        task = getattr(self._target, "_coordinator_task", None)
        if task is not None and not task.done():
            task.cancel()
        pending = [t for t in asyncio.all_tasks(self._loop) if not t.done()]
        for pending_task in pending:
            pending_task.cancel()
        if pending:
            with contextlib.suppress(BaseException):
                self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        self._loop.close()


def _make_streaming_dataloader(cfg, *, queue, manager, mode=None):
    import verl.trainer.ppo.v1.streaming_dataloader as sd_mod

    trainer_mode = mode or cfg.trainer.v1.trainer_mode
    cls = sd_mod.StreamingDataloader if trainer_mode == "sync" else sd_mod.StreamingDataloaderAsync
    loader = cls.__new__(cls)
    loader.config = cfg
    loader.trainer_mode = trainer_mode
    loader.global_steps = 0
    if cfg.data.get("custom_dataloader") is not None:
        loader.gen_batch_size = bridge.resolve_gen_batch_size(cfg, trainer_mode)
        loader.train_dataloader = bridge.create_custom_dataloader(
            cfg.data,
            split="train",
            batch_size=loader.gen_batch_size,
            trainer_mode=trainer_mode,
            tokenizer=None,
            processor=None,
            collate_fn=lambda batch: batch,
        )
    else:
        loader.gen_batch_size = sd_mod.resolve_gen_batch_size(cfg)
        loader.train_dataloader = []
    loader.train_dataloader_it = None
    loader.agent_loop_manager = manager
    sampler_cfg = cfg.trainer.v1.sampler
    loader._init_replay_state(
        max_off_policy_threshold=sampler_cfg.get("max_off_policy_threshold", None),
        max_off_policy_strategy=sampler_cfg.get("max_off_policy_strategy", "drop"),
        sampler_kwargs=sampler_cfg.get("sampler_kwargs", {}),
        filter_groups_metric=None,
        poll_interval=0.001,
    )
    if trainer_mode != "sync":
        loader._train_state_ready = False
        loader._validation_active = False
        loader._pending_metrics = {}
    loader._init_refill_policy()
    return loader


@pytest.fixture
def env(monkeypatch):
    import verl.trainer.ppo.v1.streaming_dataloader as sd_mod
    import verl.trainer.ppo.v1.trainer_base as tb_mod
    import verl.trainer.ppo.v1.trainer_colocate_async as ca_mod
    import verl.trainer.ppo.v1.trainer_separate_async as sa_mod

    queue = MemoryQueue()
    monkeypatch.setattr(sd_mod, "tq", queue)
    monkeypatch.setattr(tb_mod, "tq", queue)
    monkeypatch.setattr(tb_mod.ray, "get", lambda value: value)
    monkeypatch.setattr(sa_mod.ray, "get", lambda value: value)
    monkeypatch.setattr(
        sd_mod,
        "tu",
        SimpleNamespace(
            get_tensordict=Batch,
            concat_tensordict=lambda chunks: Batch(
                {key: [item for chunk in chunks for item in chunk[key]] for key in chunks[0]}
            ),
            assign_non_tensor_data=lambda *args: None,
            assign_non_tensor_stack=lambda batch, key, vals: batch.__setitem__(key, list(vals)),
        ),
    )
    skip_mock = SimpleNamespace(
        init=Mock(),
        set_step=Mock(),
        skip_instances={},
    )
    monkeypatch.setattr(sd_mod, "SkipManager", skip_mock)
    monkeypatch.setattr(tb_mod, "SkipManager", skip_mock)
    monkeypatch.setattr(sa_mod, "SkipManager", skip_mock)
    monkeypatch.setattr(tb_mod, "Tracking", Mock())
    monkeypatch.setattr(tb_mod, "ValidationGenerationsLogger", Mock())
    monkeypatch.setattr(tb_mod, "DapoFilteredRewardTableLogger", Mock())
    monkeypatch.setattr(tb_mod, "tqdm", Mock())
    create_rl_dataset = Mock(side_effect=[list(range(16)), list(range(3))])
    monkeypatch.setattr(tb_mod, "create_rl_dataset", create_rl_dataset)
    stateful_dl = Mock()
    monkeypatch.setattr(tb_mod, "StatefulDataLoader", stateful_dl)
    find_latest = Mock(return_value=None)
    monkeypatch.setattr(tb_mod, "find_latest_ckpt_path", find_latest)

    proxies = []

    def track(proxy):
        proxies.append(proxy)
        return proxy

    yield SimpleNamespace(
        queue=queue,
        sd_mod=sd_mod,
        tb_mod=tb_mod,
        ca_mod=ca_mod,
        sa_mod=sa_mod,
        skip_mock=skip_mock,
        create_rl_dataset=create_rl_dataset,
        stateful_dl=stateful_dl,
        find_latest=find_latest,
        track=track,
    )
    for proxy in proxies:
        proxy.close_loop()


def _base_config(loader=FixtureLoader, *, mode="sync"):
    cfg = config(loader)
    with open_dict(cfg):
        cfg.trainer.v1.trainer_mode = mode
        cfg.trainer.v1.sampler.max_off_policy_threshold = None
        cfg.trainer.v1.sampler.max_off_policy_strategy = "drop"
        cfg.trainer.v1.sampler.sampler_kwargs = {}
        cfg.trainer.v1.sampler.poll_interval = 0.001
        cfg.trainer.v1.colocate_async = {"watermark_batches": 1}
        cfg.trainer.v1.separate_async = {"watermark_batches": 1, "max_outstanding_batches": 4, "parameter_sync_step": 1}
        cfg.actor_rollout_ref.rollout = {"n": 1, "val_kwargs": {"n": 1}}
        cfg.skip = {"rollout_tq": {"enable": False}}
    return cfg


def _trainer_instance(env, cfg=None, *, cls=None):
    cfg = cfg if cfg is not None else _base_config()
    trainer_cls = cls or env.tb_mod.get_trainer_cls(cfg.trainer.v1.trainer_mode)
    trainer = trainer_cls.__new__(trainer_cls)
    trainer.config = cfg
    trainer.trainer_mode = cfg.trainer.v1.trainer_mode
    trainer.parameter_sync_step = 2
    trainer.tokenizer = trainer.processor = None
    trainer.streaming_dataloader = None
    trainer._resume_checkpoint_dir = None
    trainer.global_steps = 0
    return trainer


def test_custom_path_needs_no_files_or_dataset_and_sets_optimizer_horizon(env):
    trainer = _trainer_instance(env)
    trainer.config.trainer.val_before_train = True
    trainer._init_dataloader()
    env.create_rl_dataset.assert_not_called()
    env.stateful_dl.assert_not_called()
    assert trainer.steps_per_epoch is None
    assert trainer.total_training_steps == 3
    assert trainer.config.actor_rollout_ref.actor.optim.total_training_steps == 6
    val = trainer.val_dataloader
    assert val.batch_size == 4
    trainer.close_dataloaders()
    trainer.close_dataloaders()
    assert val.closed == 1

    actor = _make_streaming_dataloader(trainer.config, queue=env.queue, manager=Mock())
    assert actor.train_dataloader.batch_size == 2
    actor.shutdown()
    assert FixtureLoader.instances[-1].closed == 1


@pytest.mark.parametrize("target", [FixtureLoader, loader_factory])
def test_sync_loader_context_and_independent_splits(env, target):
    cfg = _base_config(target)
    cfg.trainer.val_before_train = True
    cfg.data.val_batch_size = 3
    cfg.data.seed = 17
    cfg.data.custom_dataloader.arg2.shards = [{"name": "a", "_target_": "not.imported.Nested"}]
    trainer = _trainer_instance(env, cfg)
    trainer.tokenizer = object()
    trainer._init_dataloader()
    actor = env.sd_mod.StreamingDataloader(config=cfg, tokenizer=trainer.tokenizer, processor=None)
    try:
        train, val = actor.train_dataloader, trainer.val_dataloader
        assert train is not val
        assert trainer.total_training_steps == 3 and actor.steps_per_epoch is None
        for loader, split, size in [(train, "train", 2), (val, "val", 3)]:
            assert (loader.split, loader.batch_size) == (split, size)
            assert loader.runtime[0] is trainer.tokenizer
            assert loader.context.seed == 17
            assert loader.arg2.shards == [{"name": "a", "_target_": "not.imported.Nested"}]
        assert len(actor._fetch_one_gen_batch()) == 2
        assert val.cursor == 0
    finally:
        actor.shutdown()
        trainer.close_dataloaders()


@pytest.mark.parametrize("with_tensors", [False, True])
def test_sync_dataproto_prompt_batches(env, with_tensors):
    import torch

    from verl import DataProto

    cfg = _base_config(loader_factory)
    batch = DataProto.from_dict(
        tensors={"index": torch.arange(2)} if with_tensors else {},
        non_tensors={"raw_prompt": np.array(["first", "second"], dtype=object)},
        meta_info={"source": "table"},
    )
    actor = _make_streaming_dataloader(cfg, queue=env.queue, manager=Mock())
    actor.train_dataloader_it = iter([batch])
    train = actor._fetch_one_gen_batch()
    assert train["raw_prompt"].tolist() == ["first", "second"]
    assert "source" not in train
    if with_tensors:
        assert train["index"].tolist() == [0, 1]
    actor.shutdown()

    trainer = _trainer_instance(env, cfg)
    trainer.val_dataloader = [batch]
    trainer._custom_val_batch_size = 4
    trainer._sample_replay = Mock(side_effect=RuntimeError("stop after dispatch"))
    with pytest.raises(RuntimeError, match="stop after dispatch"):
        trainer._validate()
    prompts = trainer._sample_replay.call_args.kwargs["prompts"]
    assert len(prompts) == 2 and "source" not in prompts
    assert "uid" not in batch.non_tensor_batch
    with pytest.raises(TypeError, match="batch dictionaries"):
        bridge.validate_custom_batch(batch, split="train", batch_size=2, trainer_mode="colocate_async")


def test_sync_dataproto_rejects_ambiguous_fields():
    import torch

    from verl import DataProto

    batch = DataProto.from_dict(
        tensors={"index": torch.arange(2)},
        non_tensors={"raw_prompt": ["first", "second"], "index": ["a", "b"]},
    )
    with pytest.raises(ValueError, match="duplicate.*index"):
        bridge.validate_custom_batch(batch, split="train", batch_size=2, trainer_mode="sync")


@pytest.mark.parametrize("steps", [0, -1, True, 1.5])
def test_sync_loader_requires_positive_step_budget(env, steps):
    cfg = _base_config(loader_factory)
    cfg.trainer.total_training_steps = steps
    with pytest.raises(ValueError, match="trainer.total_training_steps must be a positive integer"):
        _trainer_instance(env, cfg)._init_dataloader()


@pytest.mark.parametrize("target", [FixtureLoader, loader_factory])
def test_unsized_loader_requires_step_limit(env, target):
    cfg = _base_config(target)
    cfg.trainer.total_training_steps = None
    with pytest.raises(ValueError, match="Unsized"):
        env.sd_mod.StreamingDataloader(config=cfg, tokenizer=None, processor=None)
    assert FixtureLoader.instances[-1].closed == 1


def test_sized_loader_epoch_budget_uses_fetch_size_not_fetch_count(env):
    cfg = _base_config(SizedLoader)
    cfg.trainer.total_training_steps = None
    cfg.trainer.total_epochs = 4
    actor = env.sd_mod.StreamingDataloader(config=cfg, tokenizer=None, processor=None)
    proxy = _LocalActorProxy(actor)
    try:
        trainer = _trainer_instance(env, cfg)
        trainer.streaming_dataloader = proxy
        trainer._init_dataloader()
        trainer._sync_train_dataloader_info()
        assert trainer.steps_per_epoch == 3
        assert trainer.total_training_steps == 12
    finally:
        actor.shutdown()
        proxy.close_loop()


@pytest.mark.parametrize("total_steps", [None, 10])
def test_sized_source_never_rewinds_in_either_scheduling_mode(env, total_steps):
    cfg = _base_config(SizedLoader)
    cfg.trainer.total_training_steps = total_steps
    actor = _make_streaming_dataloader(cfg, queue=env.queue, manager=Mock())
    for _ in range(6):
        actor._fetch_one_gen_batch()
    with pytest.raises(bridge.DataLoaderExhausted):
        actor._fetch_one_gen_batch()
    with pytest.raises(bridge.DataLoaderExhausted):
        actor._fetch_one_gen_batch()
    assert actor.train_dataloader.cursor == 6


def test_custom_loader_can_repeat_internally(env):
    actor = _make_streaming_dataloader(_base_config(RepeatingLoader), queue=env.queue, manager=Mock())
    positions = [actor._fetch_one_gen_batch()["extra_info"][0]["position"] for _ in range(14)]
    assert positions == list(range(6)) * 2 + [0, 1]
    assert not actor.input_exhausted


def test_builtin_loader_still_restarts_at_eof(env):
    cfg = _base_config()
    cfg.data.custom_dataloader = None
    cfg.data.gen_batch_size = 4
    actor = _make_streaming_dataloader(cfg, queue=env.queue, manager=Mock())
    actor.train_dataloader = [{"raw_prompt": [["hello"]]}]
    actor.train_dataloader_it = None
    for _ in range(3):
        assert actor._fetch_one_gen_batch()["raw_prompt"] == [["hello"]]
    assert not actor.input_exhausted


def test_forced_fetch_size_reaches_custom_constructor(env):
    cfg = _base_config()
    cfg.algorithm.filter_groups.enable = True
    actor = _make_streaming_dataloader(cfg, queue=env.queue, manager=Mock())
    assert actor.train_dataloader.batch_size == 1
    assert actor.train_dataloader.context.gen_batch_size == 1


def test_default_loader_path_is_unchanged(env, monkeypatch):
    trainer = _trainer_instance(env)
    trainer.config.data.custom_dataloader = None
    trainer.config.data.gen_batch_size = 4
    with open_dict(trainer.config.data):
        trainer.config.data.update({"train_files": ["train"], "val_files": ["val"], "dataloader_num_workers": 0})
    trainer.config.trainer.total_training_steps = None

    monkeypatch.setattr(env.sd_mod, "create_rl_dataset", env.create_rl_dataset)
    monkeypatch.setattr(env.sd_mod, "create_rl_sampler", lambda *_a, **_k: None)
    monkeypatch.setattr(env.sd_mod, "StatefulDataLoader", env.stateful_dl)

    actor = env.sd_mod.StreamingDataloader(config=trainer.config, tokenizer=None, processor=None)
    proxy = _LocalActorProxy(actor)
    try:
        trainer.streaming_dataloader = proxy
        trainer._init_dataloader()
        trainer._sync_train_dataloader_info()
        # Built-in train dataset is constructed once (in StreamingDataloader) and val dataset once (in trainer).
        assert env.create_rl_dataset.call_count == 2
        assert [c.kwargs["is_train"] for c in env.create_rl_dataset.call_args_list] == [True, False]
        calls = env.stateful_dl.call_args_list
        assert len(calls) == 2
        assert calls[0].kwargs["batch_size"] == 4
        assert calls[0].kwargs["drop_last"] is True
        assert calls[1].kwargs["batch_size"] == 3
        assert calls[1].kwargs["drop_last"] is False
        assert trainer.config.data.gen_batch_size == 4
        assert trainer.steps_per_epoch == 4
        assert trainer.total_training_steps == 4
    finally:
        actor.shutdown()
        proxy.close_loop()


def test_partial_initialization_closes_the_training_loader_before_returning(env):
    trainer = _trainer_instance(env)
    trainer.config.trainer.val_before_train = True
    trainer.config.data.custom_dataloader.arg2.fail_val = True
    with pytest.raises(RuntimeError, match="source unavailable"):
        trainer._init_dataloader()
    trainer.close_dataloaders()


def test_loader_construction_error_survives_cleanup_failure(monkeypatch):
    cfg = config()
    cfg.trainer.val_before_train = True
    cfg.data.custom_dataloader.arg2.fail_val = True

    def fail_close(loader):
        loader.closed += 1
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(FixtureLoader, "close", fail_close)
    with pytest.raises(RuntimeError, match="source unavailable"):
        bridge.create_custom_dataloaders(
            cfg, trainer_mode="sync", tokenizer=None, processor=None, collate_fn=lambda batch: batch
        )
    assert FixtureLoader.instances[-2].closed == 1


def test_init_failure_closes_the_successfully_constructed_loader(env):
    trainer = _trainer_instance(env)
    trainer.config.trainer.val_before_train = True

    def setup():
        trainer._init_dataloader()
        raise RuntimeError("post-loader setup failure")

    trainer._setup = setup
    with pytest.raises(RuntimeError, match="post-loader setup failure"):
        trainer.init()
    assert trainer.val_dataloader is None
    assert FixtureLoader.instances[-1].closed == 1


@pytest.mark.parametrize("mode", ["colocate_async", "separate_async"])
def test_async_modes_use_the_effective_fetch_size(env, mode):
    actor = _make_streaming_dataloader(_base_config(mode=mode), queue=env.queue, manager=Mock())
    assert actor.train_dataloader.batch_size == 1
    assert actor.train_dataloader.context.gen_batch_size == 1


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_fetch_size_does_not_silently_fall_back(env, size):
    trainer = _trainer_instance(env)
    trainer.config.data.gen_batch_size = size
    with pytest.raises(ValueError, match="positive integer"):
        trainer._init_dataloader()


def test_default_loaders_are_not_closed_by_custom_lifecycle(env):
    trainer = _trainer_instance(env)
    trainer.config.data.custom_dataloader = None
    loader = SimpleNamespace(close=Mock())
    trainer.val_dataloader = loader
    trainer._fit = Mock()
    trainer.fit(None)
    assert trainer.val_dataloader is loader
    loader.close.assert_not_called()


def streaming_fit_trainer(
    env,
    *,
    batches,
    initial_step=0,
    save_freq=-1,
    test_freq=-1,
    val_before_train=False,
    loader_class=FixtureLoader,
    mode="sync",
    cls=None,
):
    cfg = _base_config(loader_class, mode=mode)
    cfg.trainer.total_epochs = 0
    cfg.trainer.total_training_steps = initial_step + 3
    cfg.trainer.save_freq = save_freq
    cfg.trainer.test_freq = test_freq
    cfg.trainer.val_before_train = val_before_train
    cfg.data.custom_dataloader.arg2.batches = batches
    trainer = _trainer_instance(env, cfg, cls=cls)
    trainer._init_dataloader()
    actor = _make_streaming_dataloader(cfg, queue=env.queue, manager=Mock(), mode=mode)
    proxy = env.track(_LocalActorProxy(actor))
    trainer.streaming_dataloader = proxy
    trainer.global_steps = initial_step
    events = []
    for name in (
        "on_train_begin",
        "on_train_end",
        "on_step_begin",
        "on_step_end",
        "_start_profiling",
        "_stop_profiling",
        "_fetch_metric_data",
        "_compute_metrics",
        "_shutdown_dump_executor",
        "on_validate_begin",
        "on_validate_end",
    ):
        setattr(trainer, name, Mock())
    trainer._stop_profiling.side_effect = lambda: events.append(("profile-stop", trainer.global_steps))
    trainer._consume_sync_metrics = Mock(return_value={})
    trainer._save_checkpoint = Mock(side_effect=lambda: events.append(("save", trainer.global_steps)))

    def validate():
        events.append(("validate", trainer.global_steps))
        return {"validation/score": 1.0}

    trainer._validate = Mock(side_effect=validate)

    def step(*args):
        for _ in range(trainer.config.data.train_batch_size // actor.gen_batch_size):
            actor._fetch_one_gen_batch()
        return SimpleNamespace(keys=[], partition_id="train")

    trainer.step = step
    return trainer, actor, proxy, events


@pytest.mark.parametrize("batches,expected_steps", [(6, 3), (2, 1)])
def test_step_mode_ignores_epochs_and_stops_cleanly_without_rewinding(env, batches, expected_steps):
    trainer, actor, proxy, _ = streaming_fit_trainer(env, batches=batches)
    trainer.fit(proxy)
    actor.shutdown()
    assert trainer._compute_metrics.call_count == expected_steps
    assert all(call.kwargs["epoch"] is None for call in trainer._compute_metrics.call_args_list)
    assert FixtureLoader.instances[-1].cursor == batches
    assert FixtureLoader.instances[-1].closed == 1


@pytest.mark.parametrize(
    "save_freq,test_freq,initial_step,saved,validated",
    [
        (10, 10, 0, [2], [2]),
        (2, 2, 0, [2], [2]),
        (1, 1, 0, [1, 2], [1, 2]),
        (1, 10, 0, [1, 2], [2]),
        (10, 1, 0, [2], [1, 2]),
        (-1, -1, 0, [], []),
        (0, 0, 0, [], []),
        (10, 10, 5, [7], [7]),
        (3, 3, 5, [6, 7], [6, 7]),
    ],
)
def test_early_exhaustion_finalizes_only_unhandled_completed_steps(
    env, save_freq, test_freq, initial_step, saved, validated
):
    trainer, actor, proxy, events = streaming_fit_trainer(
        env, batches=4, initial_step=initial_step, save_freq=save_freq, test_freq=test_freq
    )
    loader = actor.train_dataloader
    trainer.fit(proxy)
    actor.shutdown()
    assert [step for event, step in events if event == "save"] == saved
    assert [step for event, step in events if event == "validate"] == validated
    assert trainer.global_steps == initial_step + 3
    assert loader.cursor == 4 and loader.closed == 1
    assert trainer._compute_metrics.call_count == 2
    trainer.on_train_end.assert_called_once()
    if save_freq == 10:
        assert events.index(("profile-stop", initial_step + 3)) < events.index(("save", initial_step + 2))
    if test_freq == 10:
        assert events.index(("profile-stop", initial_step + 3)) < events.index(("validate", initial_step + 2))
        assert trainer.logger.log.call_args.kwargs == {
            "data": {"validation/score": 1.0},
            "step": initial_step + 2,
        }


@pytest.mark.parametrize("initial_step", [0, 5])
@pytest.mark.parametrize("val_before_train", [False, True])
def test_empty_source_does_not_finalize_an_unperformed_update(env, initial_step, val_before_train):
    trainer, actor, proxy, events = streaming_fit_trainer(
        env,
        batches=0,
        initial_step=initial_step,
        save_freq=10,
        test_freq=10,
        val_before_train=val_before_train,
    )
    loader = actor.train_dataloader
    trainer.fit(proxy)
    actor.shutdown()
    trainer._save_checkpoint.assert_not_called()
    assert [step for event, step in events if event == "validate"] == ([initial_step] if val_before_train else [])
    trainer._compute_metrics.assert_not_called()
    assert loader.closed == 1


@pytest.mark.parametrize("operation", ["save", "validate"])
def test_early_finalization_failure_restores_step_and_closes_loaders(env, operation):
    trainer, actor, proxy, _ = streaming_fit_trainer(env, batches=2, save_freq=10, test_freq=10)
    val_loader = trainer.val_dataloader

    def fail():
        assert trainer.global_steps == 1
        raise RuntimeError(f"{operation} failed")

    getattr(trainer, "_save_checkpoint" if operation == "save" else "_validate").side_effect = fail
    with pytest.raises(RuntimeError, match=f"{operation} failed"):
        trainer.fit(proxy)
    assert trainer.global_steps == 2
    assert env.skip_mock.set_step.call_args.args == (2,)
    assert val_loader.closed == 1
    trainer.on_train_end.assert_not_called()


@pytest.mark.parametrize("completed_steps", [0, 1])
def test_first_local_trigger_exhaustion_finalizes_only_completed_steps(env, completed_steps):
    trainer, actor, proxy, events = streaming_fit_trainer(env, batches=6, save_freq=10, test_freq=10)
    trainer.step = env.tb_mod.PPOTrainer.step.__get__(trainer)
    trainer.prepare_step = Mock(return_value={})
    trainer._step_once = Mock(
        side_effect=[
            *[
                SimpleNamespace(keys=[f"k_{i}"], tags=[{}], partition_id="train")
                for i in range(completed_steps * trainer.parameter_sync_step)
            ],
            bridge.DataLoaderExhausted(),
        ]
    )

    trainer.fit(proxy)

    expected = [completed_steps] if completed_steps else []
    assert [step for event, step in events if event == "save"] == expected
    assert [step for event, step in events if event == "validate"] == expected
    assert trainer._compute_metrics.call_count == completed_steps
    assert trainer.global_steps == completed_steps + 1
    trainer.on_train_end.assert_called_once()


def test_partial_ppo_update_failure_does_not_trigger_final_checkpoint(env):
    trainer, _, proxy, _ = streaming_fit_trainer(env, batches=2, save_freq=10, test_freq=10)
    trainer.step = env.tb_mod.PPOTrainer.step.__get__(trainer)
    trainer.prepare_step = Mock(return_value={})
    trainer._step_once = Mock(
        side_effect=[
            SimpleNamespace(keys=["first"], tags=[{}], partition_id="train"),
            bridge.DataLoaderExhausted(),
        ]
    )
    with pytest.raises(RuntimeError, match="during PPO update/refill"):
        trainer.fit(proxy)
    trainer._save_checkpoint.assert_not_called()
    trainer._validate.assert_not_called()


def test_step_budget_finalization_does_not_probe_or_repeat(env):
    trainer, actor, proxy, events = streaming_fit_trainer(env, batches=8, save_freq=10, test_freq=10)
    loader = actor.train_dataloader
    trainer.fit(proxy)
    actor.shutdown()
    assert [step for event, step in events if event == "save"] == [3]
    assert [step for event, step in events if event == "validate"] == [3]
    assert loader.cursor == 6 and loader.closed == 1


@pytest.mark.parametrize("loader_class", [FixtureLoader, IterableOnly])
def test_early_exhaustion_writes_the_completed_checkpoint_directory(env, tmp_path, monkeypatch, loader_class):
    trainer, _, proxy, _ = streaming_fit_trainer(env, batches=2, save_freq=10, loader_class=loader_class)
    with open_dict(trainer.config.trainer):
        trainer.config.trainer.update(default_local_dir=str(tmp_path), default_hdfs_dir=None)
    trainer.use_critic = False
    trainer.actor_rollout_wg = Mock()
    trainer.checkpoint_callback = Mock()
    monkeypatch.setitem(
        sys.modules,
        "verl.utils.misc.fs",
        SimpleNamespace(local_mkdir_safe=lambda path: Path(path).mkdir(parents=True, exist_ok=True)),
    )
    trainer._save_checkpoint = env.tb_mod.PPOTrainer._save_checkpoint.__get__(trainer)
    trainer.fit(proxy)
    assert (tmp_path / "global_step_1").is_dir()
    assert (tmp_path / "global_step_1" / "data.pt").is_file() == (loader_class is FixtureLoader)
    assert not (tmp_path / "global_step_2").exists()
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "1"
    assert trainer.actor_rollout_wg.save_checkpoint.call_args.args[2] == 1


def test_documentation_links_to_the_existing_configuration_guide():
    config_doc = (ROOT / "docs/examples/config.rst").read_text()
    assert ".. _custom-ppo-dataloader:" in config_doc
    assert "_target_: my_project.StreamingLoader" in config_doc
    assert (
        ":ref:`custom dataloader <custom-ppo-dataloader>`" in (ROOT / "docs/preparation/prepare_data.rst").read_text()
    )
    assert "advance/custom_dataloader" not in (ROOT / "docs/index.rst").read_text()


def test_fit_failure_closes_custom_loaders(env):
    trainer = _trainer_instance(env)
    trainer.config.trainer.val_before_train = True
    trainer._init_dataloader()
    val_loader = trainer.val_dataloader
    trainer._fit = Mock(side_effect=RuntimeError("training failed"))
    with pytest.raises(RuntimeError, match="training failed"):
        trainer.fit(None)
    assert val_loader.closed == 1


def test_exhaustion_during_a_partial_update_is_not_success(env):
    trainer = _trainer_instance(env)
    trainer.prepare_step = Mock(return_value={})
    trainer._step_once = Mock(
        side_effect=[
            SimpleNamespace(keys=["first"], tags=[{}], partition_id="train"),
            bridge.DataLoaderExhausted(),
        ]
    )
    with pytest.raises(RuntimeError, match="during PPO update/refill"):
        trainer.step({}, {})


def finish_prompt(queue, uid, *, status="finished"):
    tag = queue.tags["train"][uid]
    tag["status"] = status
    if status == "finished":
        queue.tags["train"][f"{uid}_0"] = {"is_session": True, "status": "finished", "session_id": 0}
        queue.tags["train"][f"{uid}_0_0"] = {"is_prompt": False, "global_steps": tag["global_steps"]}
    elif status == "failure":
        queue.tags["train"][f"{uid}_0"] = {"is_session": True, "status": "failure", "session_id": 0}


def async_fit_trainer(env, *, mode, batches, watermark=2, sync_steps=2):
    subclass = env.ca_mod.PPOTrainerColocateAsync if mode == "colocate_async" else env.sa_mod.PPOTrainerSeparateAsync
    trainer, actor, proxy, events = streaming_fit_trainer(
        env, batches=batches, save_freq=10, test_freq=10, mode=mode, cls=subclass
    )
    trainer.parameter_sync_step = sync_steps
    with open_dict(trainer.config):
        trainer.config.trainer.v1[mode]["watermark_batches"] = watermark
        if mode == "separate_async":
            trainer.config.trainer.v1[mode]["max_outstanding_batches"] = max(4, watermark)
    actor._init_refill_policy()
    trainer.timing_raw = {}
    trainer.step = env.tb_mod.PPOTrainer.step.__get__(trainer)
    trainer.current_mode = env.sa_mod.HybridEngineMode.ROLLOUT
    trainer._step_threshold = 2
    trainer._timed_switch_to_trainer = lambda: setattr(trainer, "current_mode", env.sa_mod.HybridEngineMode.TRAINER)
    queue = env.queue
    submitted = []
    trained = []

    def generate(batch):
        submitted.extend(batch["uid"])
        for uid in batch["uid"]:
            finish_prompt(queue, uid)

    def update(metrics, timing, batch_size):
        batch, replay_metrics, _ = trainer._sample_replay(
            global_steps=trainer.global_steps, partition_id="train", batch_size=batch_size
        )
        metrics.update(replay_metrics)
        trained.extend(key.split("_")[0] for key in batch.keys)
        return batch

    actor.agent_loop_manager = SimpleNamespace(generate_sequences=generate)
    trainer._step_once = update
    return trainer, actor, proxy, submitted, trained, events


@pytest.mark.parametrize("mode", ["colocate_async", "separate_async"])
@pytest.mark.parametrize("watermark", [1, 2])
@pytest.mark.parametrize("sync_steps", [1, 4])
@pytest.mark.parametrize("batches", [0, 3, 4, 5, 9, 20])
def test_async_drains_full_cycles_without_partial_updates(env, mode, watermark, sync_steps, batches, caplog):
    trainer, actor, proxy, submitted, trained, events = async_fit_trainer(
        env, mode=mode, batches=batches, watermark=watermark, sync_steps=sync_steps
    )
    loader = actor.train_dataloader
    with caplog.at_level(logging.INFO):
        trainer.fit(proxy)
    actor.shutdown()

    expected_steps = min(3, batches // 4)
    assert trainer._compute_metrics.call_count == expected_steps
    assert len(trained) == len(set(trained)) == expected_steps * 4
    assert set(trained) <= set(submitted)
    assert len(submitted) == loader.cursor
    assert loader.closed == 1
    assert [step for event, step in events if event == "save"] == ([expected_steps] if expected_steps else [])
    assert [step for event, step in events if event == "validate"] == ([expected_steps] if expected_steps else [])
    if batches < 12:
        assert not env.queue.tags["train"]
        assert f"discarding {batches % 4} remaining prompt groups" in caplog.text


@pytest.mark.parametrize("status", ["finished", "failure"])
@pytest.mark.parametrize("strategy", ["drop", "wait"])
def test_async_eof_waits_for_inflight_groups_before_deciding_to_stop(env, status, strategy):
    trainer, actor, proxy, _, trained, _ = async_fit_trainer(env, mode="colocate_async", batches=4, watermark=2)
    actor._train_state_ready = True
    actor.global_steps = 1
    actor._refill_to_watermark()
    assert actor.input_exhausted
    queue = env.queue
    uid = next(key for key, tag in queue.tags["train"].items() if tag.get("is_prompt"))
    queue.kv_clear(keys=[f"{uid}_0_0", f"{uid}_0"], partition_id="train")
    queue.tags["train"][uid]["status"] = "running"
    actor.max_off_policy_threshold = 2
    actor.max_off_policy_strategy = strategy

    polls = 0
    orig_poll = actor.poll_once

    def poll_once(global_steps, partition_id, target_count):
        nonlocal polls
        polls += 1
        if polls == 2:
            finish_prompt(queue, uid, status=status)
        return orig_poll(global_steps, partition_id, target_count)

    actor.poll_once = poll_once
    trainer.global_steps = 1
    if status == "finished":
        trainer.step({}, {})
        assert len(trained) == 4
    else:
        with pytest.raises(bridge.DataLoaderExhausted):
            trainer.step({}, {})
        assert trained == []
        assert queue.tags["train"] == {}
    assert polls >= 2


@pytest.mark.parametrize("reason", ["stale", "failure", "filtered"])
def test_async_eof_evictions_do_not_refetch_or_wait_forever(env, reason):
    trainer, actor, proxy, _, trained, _ = async_fit_trainer(env, mode="separate_async", batches=5, watermark=2)
    loader = actor.train_dataloader
    actor._train_state_ready = True
    actor.global_steps = 1
    actor._refill_to_watermark()
    assert actor.input_exhausted
    queue = env.queue
    uids = [key for key, tag in queue.tags["train"].items() if tag.get("is_prompt")]
    for uid in uids[:2]:
        if reason == "stale":
            queue.tags["train"][uid]["global_steps"] = 0
            actor.max_off_policy_threshold = 1
        elif reason == "failure":
            queue.tags["train"][uid]["status"] = "failure"
    if reason == "filtered":
        actor.filter_groups_metric = "reward"
        for index, uid in enumerate(uids):
            for session, reward in enumerate([1.0, 1.0 if index < 2 else 0.0]):
                key = f"{uid}_{session}_0"
                queue.tags["train"][key] = {"is_prompt": False}
                queue.fields["train"][key] = {"rm_scores": np.array([reward])}

    trainer.global_steps = 1
    with pytest.raises(bridge.DataLoaderExhausted):
        trainer.step({}, {})
    assert trained == []
    assert loader.cursor == 5
    assert queue.tags["train"] == {}


def test_async_partial_refill_submits_the_tail_and_trains_a_full_cycle(env):
    trainer, actor, proxy, submitted, trained, _ = async_fit_trainer(env, mode="separate_async", batches=6, watermark=2)
    loader = actor.train_dataloader
    actor._train_state_ready = True
    actor.global_steps = 1
    actor._refill_exact(5)
    queue = env.queue
    for uid in submitted[:2]:
        queue.tags["train"][uid]["status"] = "failure"
    metrics = proxy.wait_sampleable.remote(1, 4)
    assert metrics["training/rollout_failure/evicted_samples"] == 2
    assert actor.input_exhausted
    assert loader.cursor == 6
    assert len(submitted) == 6

    trainer.global_steps = 1
    trainer.step({}, {})
    assert len(trained) == 4
    assert submitted[-1] in trained
    assert not set(submitted[:2]) & set(trained)


def test_training_eof_does_not_end_validation_sampling(env):
    cfg = _base_config(mode="colocate_async")
    actor = _make_streaming_dataloader(cfg, queue=env.queue, manager=Mock())
    actor.input_exhausted = True
    proxy = env.track(_LocalActorProxy(actor))
    queue = env.queue
    queue.tags["val"]["first"] = {"is_prompt": True, "status": "finished", "global_steps": 1}
    queue.tags["val"]["first_0_0"] = {"is_prompt": False, "global_steps": 1}
    polls = 0
    orig_poll = actor.poll_once

    def poll_once(global_steps, partition_id, target_count):
        nonlocal polls
        polls += 1
        if polls == 2:
            queue.tags["val"]["second"] = {"is_prompt": True, "status": "finished", "global_steps": 1}
            queue.tags["val"]["second_0_0"] = {"is_prompt": False, "global_steps": 1}
        return orig_poll(global_steps, partition_id, target_count)

    actor.poll_once = poll_once
    batch, _, count = proxy.sample.remote(1, 2, "val")
    assert count == 2
    assert set(batch.keys) == {"first_0_0", "second_0_0"}


def test_async_loader_errors_propagate_and_close(env):
    trainer, actor, proxy, _, _, _ = async_fit_trainer(env, mode="separate_async", batches=10, watermark=1)
    loader = actor.train_dataloader

    def failing_source():
        yield next(iter(loader))
        raise ValueError("source disconnected")

    actor.train_dataloader_it = failing_source()
    with pytest.raises(ValueError, match="source disconnected"):
        actor._refill_to_watermark()
    assert not actor.input_exhausted
    actor.shutdown()
    assert loader.closed == 1


def checkpoint_trainer(env, tmp_path, monkeypatch, loader_class, mode="sync"):
    cfg = _base_config(loader_class, mode=mode)
    with open_dict(cfg.trainer):
        cfg.trainer.update(
            default_local_dir=str(tmp_path),
            default_hdfs_dir=None,
            resume_mode="auto",
            resume_from_path=None,
            del_local_ckpt_after_load=False,
        )
    trainer = _trainer_instance(env, cfg)
    trainer._init_dataloader()
    actor = _make_streaming_dataloader(cfg, queue=env.queue, manager=Mock(), mode=mode)
    proxy = env.track(_LocalActorProxy(actor))
    trainer.streaming_dataloader = proxy
    trainer.global_steps = 1
    trainer.use_critic = True
    trainer.actor_rollout_wg = Mock()
    trainer.critic_wg = Mock()
    trainer.checkpoint_callback = Mock()
    monkeypatch.setitem(
        sys.modules,
        "verl.utils.misc.fs",
        SimpleNamespace(local_mkdir_safe=lambda path: Path(path).mkdir(parents=True, exist_ok=True)),
    )
    return trainer, actor, proxy


@pytest.mark.parametrize("mode", ["sync", "colocate_async", "separate_async"])
def test_nonresumable_loader_saves_model_and_removes_stale_data_state(env, tmp_path, monkeypatch, mode):
    trainer, _, _ = checkpoint_trainer(env, tmp_path, monkeypatch, IterableOnly, mode)
    checkpoint = tmp_path / "global_step_1"
    checkpoint.mkdir()
    (checkpoint / "data.pt").write_text("stale state from an earlier run")
    trainer._save_checkpoint()
    trainer.actor_rollout_wg.save_checkpoint.assert_called_once()
    trainer.critic_wg.save_checkpoint.assert_called_once()
    trainer.checkpoint_callback.on_save.assert_called_once()
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "1"
    assert not (checkpoint / "data.pt").exists()


@pytest.mark.parametrize("resume_mode", ["auto", "resume_path"])
@pytest.mark.parametrize("mode", ["sync", "colocate_async", "separate_async"])
def test_nonresumable_loader_rejects_restore_before_loading_weights(env, tmp_path, monkeypatch, resume_mode, mode):
    trainer, _, _ = checkpoint_trainer(env, tmp_path, monkeypatch, IterableOnly, mode)
    checkpoint = str(tmp_path / "global_step_1")
    trainer.config.trainer.resume_mode = resume_mode
    trainer.config.trainer.resume_from_path = checkpoint
    env.find_latest.return_value = checkpoint
    with pytest.raises(ValueError, match="does not support checkpoint restoration"):
        trainer._load_checkpoint()
    trainer.actor_rollout_wg.load_checkpoint.assert_not_called()
    trainer.critic_wg.load_checkpoint.assert_not_called()


@pytest.mark.parametrize("resume_mode", ["auto", "disable"])
def test_nonresumable_loader_allows_fresh_training(env, tmp_path, monkeypatch, resume_mode):
    trainer, _, _ = checkpoint_trainer(env, tmp_path, monkeypatch, IterableOnly)
    trainer.config.trainer.resume_mode = resume_mode
    trainer._load_checkpoint()
    assert trainer.global_steps == 0
    trainer.actor_rollout_wg.load_checkpoint.assert_not_called()


def test_stateless_factory_skips_data_and_fails_resume_before_loading_weights(env, tmp_path, monkeypatch, caplog):
    trainer, _, _ = checkpoint_trainer(env, tmp_path, monkeypatch, stateless_factory)
    with caplog.at_level(logging.INFO):
        trainer._save_checkpoint()
    trainer.actor_rollout_wg.save_checkpoint.assert_called_once()
    assert "without dataloader state" in caplog.text
    checkpoint = tmp_path / "global_step_1"
    assert not (checkpoint / "data.pt").exists()
    (checkpoint / "data.pt").write_bytes(b"stale cursor")
    env.find_latest.return_value = str(checkpoint)
    with pytest.raises(ValueError, match="does not support checkpoint restoration"):
        trainer._load_checkpoint()
    trainer.actor_rollout_wg.load_checkpoint.assert_not_called()
    trainer.critic_wg.load_checkpoint.assert_not_called()


@pytest.mark.parametrize("target", [FixtureLoader, loader_factory])
def test_stateful_loader_still_saves_and_restores_data_state(env, tmp_path, monkeypatch, target):
    trainer, actor, proxy = checkpoint_trainer(env, tmp_path, monkeypatch, target)
    iterator = iter(actor.train_dataloader)
    next(iterator)
    trainer._save_checkpoint()
    expected = next(iterator)
    env.find_latest.return_value = str(tmp_path / "global_step_1")
    trainer._load_checkpoint()
    proxy.load_checkpoint.remote(trainer._resume_checkpoint_dir, trainer.global_steps)
    assert next(iter(actor.train_dataloader)) == expected
    assert trainer.global_steps == 1
    trainer.actor_rollout_wg.load_checkpoint.assert_called_once()
    trainer.critic_wg.load_checkpoint.assert_called_once()


def test_stateful_loader_still_rejects_missing_state(env, tmp_path, monkeypatch):
    trainer, _, proxy = checkpoint_trainer(env, tmp_path, monkeypatch, FixtureLoader)
    env.find_latest.return_value = str(tmp_path / "global_step_1")
    trainer._load_checkpoint()
    with pytest.raises(FileNotFoundError, match="missing"):
        proxy.load_checkpoint.remote(trainer._resume_checkpoint_dir, trainer.global_steps)


@pytest.mark.parametrize("mode", ["colocate_async", "separate_async"])
def test_async_resume_restores_cursor_and_inflight_prompts_without_duplicate_warmup(env, tmp_path, monkeypatch, mode):
    trainer, actor, _ = checkpoint_trainer(env, tmp_path, monkeypatch, FixtureLoader, mode)
    actor._refill_exact(3)
    queue = env.queue
    uids = set(queue.tags["train"])
    finish_prompt(queue, next(iter(uids)))
    trainer._save_checkpoint()
    checkpoint = str(tmp_path / "global_step_1")

    restored_actor = _make_streaming_dataloader(trainer.config, queue=queue, manager=Mock(), mode=mode)
    restored_actor._ensure_coordinator = Mock()
    restored_actor._wakeup = Mock()
    result = restored_actor.load_checkpoint(checkpoint, global_steps=2)
    assert result["streaming_dataloader/reissued_groups"] == 2.0
    assert restored_actor.train_dataloader.cursor == 3
    calls = restored_actor.agent_loop_manager.generate_sequences.call_args_list
    assert len(calls) == 1
    assert set(calls[0].args[0]["uid"]) < uids
    assert restored_actor._fetch_one_gen_batch()["extra_info"][0]["position"] == 3
