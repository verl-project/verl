# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from contextlib import closing, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf
from tensordict import TensorDict
from torch.utils.data import DataLoader
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.padding_utils import construct_minimal_padding_template
from verl.trainer.ppo.utils import validate_minibatching_config
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.trainer.utils.config import validate_config
from verl.utils.logger.metric import Metric
from verl.utils.misc import transferqueue_utils as tqu
from verl.utils.profiler.flops_counter import ESTIMATE_FUNC
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.seqlen_balancing import build_mini_batch_windows, calculate_workload, get_window_balanced_layout
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker


class _StubTrainer(PPOTrainer):
    def on_step_end(self):
        pass

    def on_sample_end(self):
        pass


def _fake_append_padding_samples(batch, pad_size, eos_token_id):
    del eos_token_id
    pad_keys = [f"pad{i}_0_0" for i in range(pad_size)]
    return KVBatchMeta(
        partition_id=batch.partition_id,
        keys=batch.keys + pad_keys,
        tags=batch.tags + [{"seq_len": 128, "is_padding": True} for _ in pad_keys],
        extra_info=batch.extra_info,
    )


@pytest.fixture
def stub_padding(monkeypatch):
    monkeypatch.setattr(
        "verl.trainer.ppo.v1.trainer_base.append_padding_samples",
        _fake_append_padding_samples,
    )
    clear = MagicMock()
    monkeypatch.setattr("verl.trainer.ppo.v1.trainer_base.tq.kv_clear", clear)
    return clear


def _minibatching_config(*, mode="fixed_sample", dynamic=True, shuffle=False, epochs=1):
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {
                    "calculate_entropy": False,
                    "entropy_coeff": 0.0,
                    "policy_loss": {},
                    "ppo_mini_batch_size": 4,
                    "ppo_micro_batch_size_per_gpu": None if dynamic else 2,
                    "use_dynamic_bsz": dynamic,
                    "shuffle": shuffle,
                    "ppo_epochs": epochs,
                    "data_loader_seed": 42,
                },
                "rollout": {
                    "n": 2,
                    "log_prob_use_dynamic_bsz": dynamic,
                    "log_prob_micro_batch_size_per_gpu": None if dynamic else 3,
                },
                "ref": {
                    "log_prob_use_dynamic_bsz": dynamic,
                    "log_prob_micro_batch_size_per_gpu": None if dynamic else 4,
                },
            },
            "critic": {
                "ppo_mini_batch_size": 2,
                "data_loader_seed": 17,
                "ppo_micro_batch_size_per_gpu": None if dynamic else 5,
                "ppo_infer_micro_batch_size_per_gpu": None,
                "forward_micro_batch_size_per_gpu": None if dynamic else 6,
                "use_dynamic_bsz": dynamic,
                "shuffle": False,
                "ppo_epochs": 1,
            },
            "trainer": {"critic_warmup": 0, "v1": {"mini_batch_mode": mode}},
        }
    )


def _dispatch_infos(dp_size):
    return [SimpleNamespace(dp_rank=rank) for rank in range(dp_size)]


def _trainer(config, *, use_critic=True):
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = config
    trainer.use_critic = use_critic
    trainer.use_reference_policy = False
    trainer.global_steps = 1
    trainer.local_trigger_step = 0
    trainer.tokenizer = SimpleNamespace(eos_token_id=0)
    trainer.actor_rollout_wg = SimpleNamespace(_dispatch_info={"actor": _dispatch_infos(2)})
    trainer.ref_policy_wg = SimpleNamespace(_dispatch_info={"ref": _dispatch_infos(4)})
    trainer.critic_wg = SimpleNamespace(_dispatch_info={"train": _dispatch_infos(2)})
    return trainer


def _batch(keys):
    return KVBatchMeta(
        partition_id="test",
        keys=keys,
        tags=[{"seq_len": index + 1} for index in range(len(keys))],
        extra_info={},
    )


def _global_minibatches(batch, global_sizes, dp_size=2):
    local_batch_size = len(batch) // dp_size
    shards = [batch.keys[rank * local_batch_size : (rank + 1) * local_batch_size] for rank in range(dp_size)]
    offsets = [0]
    for size in global_sizes:
        offsets.append(offsets[-1] + size // dp_size)
    return [
        [key for shard in shards for key in shard[start:end]]
        for start, end in zip(offsets[:-1], offsets[1:], strict=True)
    ]


def _batches(trainer, batch, mesh="actor", *, update=True):
    group = {"actor": trainer.actor_rollout_wg, "train": trainer.critic_wg, "ref": trainer.ref_policy_wg}[mesh]
    model = trainer.config.critic if mesh == "train" else trainer.config.actor_rollout_ref.actor
    return trainer._balanced_batches(
        batch,
        worker_group=group,
        mesh_name=mesh,
        model_config=model if update else None,
        extra_info={},
    )


@contextmanager
def _dispatch(*args, **kwargs):
    with closing(_batches(*args, **kwargs)) as batches:
        yield next(batches)


@pytest.mark.parametrize("mesh", ["actor", "ref", "train"])
@pytest.mark.parametrize("update", [False, True])
def test_driver_uses_the_executing_role_model_for_dp_balancing(mesh, update, monkeypatch):
    trainer = _trainer(_minibatching_config(mode="fixed_trajectory"))
    actor = SimpleNamespace(model_type="actor_workload")
    critic = SimpleNamespace(model_type="critic_workload")
    trainer._workload_hf_configs = {"actor": actor, "ref": actor, "train": critic}
    estimator = MagicMock(side_effect=lambda config, tokens, lengths, time: float(tokens + tokens**2))
    monkeypatch.setitem(ESTIMATE_FUNC, "actor_workload", estimator)
    monkeypatch.setitem(ESTIMATE_FUNC, "critic_workload", estimator)
    with _dispatch(trainer, _batch([f"p{i}_0_0" for i in range(8)]), mesh, update=update) as view:
        assert "hf_config" not in view.extra_info
    expected = critic if mesh == "train" else actor
    assert estimator.call_count > 0
    assert all(call.args[0] is expected for call in estimator.call_args_list)


def test_tokenizer_initialization_caches_actor_model_without_replacing_critic():
    trainer = _trainer(_minibatching_config())
    trainer.config.actor_rollout_ref.model = {}
    actor = SimpleNamespace(model_type="actor")
    critic = SimpleNamespace(model_type="critic")
    trainer._workload_hf_configs = {"train": critic}
    model_config = SimpleNamespace(hf_config=actor, tokenizer=trainer.tokenizer, processor=None)
    with patch("verl.trainer.ppo.v1.trainer_base.omega_conf_to_dataclass", return_value=model_config):
        trainer._init_tokenizer()
    assert trainer._workload_hf_configs == {"actor": actor, "ref": actor, "train": critic}


@pytest.mark.parametrize(("mesh", "expected"), [("actor", 6), ("ref", 16), ("train", 12)])
def test_inference_uses_only_its_own_static_size_and_mesh(mesh, expected, stub_padding):
    trainer = _trainer(_minibatching_config(dynamic=False))
    batch = _batch([f"p{i}_0_0" for i in range(5)])
    with _dispatch(trainer, batch, mesh, update=False) as view:
        assert len(view) == expected
        assert "global_mini_batch_sizes" not in view.extra_info
        stub_padding.assert_not_called()
    assert len(batch) == 5 and batch.extra_info == {}
    stub_padding.assert_called_once_with(keys=[f"pad{i}_0_0" for i in range(expected - 5)], partition_id="test")


def test_critic_inference_uses_initialized_default(stub_padding):
    trainer = _trainer(_minibatching_config(dynamic=False))
    del trainer.config.critic.forward_micro_batch_size_per_gpu
    trainer._critic_config = OmegaConf.merge(trainer.config.critic, {"forward_micro_batch_size_per_gpu": 1})
    with _dispatch(trainer, _batch(["row"]), "train", update=False) as view:
        assert len(view) == 2


@pytest.mark.parametrize("mode", ["fixed_sample", "fixed_trajectory"])
def test_multi_epoch_shuffle_configuration_is_allowed(mode):
    validate_minibatching_config(_minibatching_config(mode=mode, shuffle=True, epochs=3))


def test_missing_mode_defaults_to_fixed_trajectory():
    config = _minibatching_config()
    del config.trainer.v1.mini_batch_mode
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = config

    assert trainer._get_mini_batch_mode() == "fixed_trajectory"


def test_invalid_mini_batch_mode_is_rejected():
    config = _minibatching_config(mode="unknown")

    with pytest.raises(ValueError, match="trainer.v1.mini_batch_mode"):
        validate_minibatching_config(config)


@pytest.mark.parametrize(("n", "actor_size", "critic_size", "critic_dp"), [(14, 4, 6, 3), (6, 2, 4, 2)])
def test_fixed_trajectory_pads_only_the_role_tail(n, actor_size, critic_size, critic_dp, stub_padding):
    config = _minibatching_config(mode="fixed_trajectory")
    config.actor_rollout_ref.rollout.n = 1
    config.actor_rollout_ref.actor.ppo_mini_batch_size = actor_size
    config.critic.ppo_mini_batch_size = critic_size
    trainer = _trainer(config)
    trainer.critic_wg._dispatch_info["train"] = _dispatch_infos(critic_dp)
    keys = [f"row{i}" for i in range(n)]
    batch = _batch(keys.copy())
    for mesh, size in (("train", critic_size), ("actor", actor_size)):
        with _dispatch(trainer, batch, mesh) as view:
            count = (n + size - 1) // size
            assert view.extra_info["global_mini_batch_sizes"] == [size] * count
            assert view.extra_info["global_mini_batch_padding_counts"] == [0] * (count - 1) + [(-n) % size]
            assert sorted(k for k in view.keys if not k.startswith("pad")) == sorted(keys)
            assert len(view) == count * size
    assert batch.keys == keys and batch.extra_info == {}
    assert stub_padding.call_count == int(n % actor_size != 0) + int(n % critic_size != 0)


@pytest.mark.parametrize("n", [13, 16])
def test_fixed_trajectory_shuffle_keeps_seeded_optimizer_membership(n, stub_padding):
    trainer = _trainer(_minibatching_config(mode="fixed_trajectory", shuffle=True, epochs=3))
    batch = _batch([f"row{i}" for i in range(n)])
    # Establish the old worker's starting equal shards and independently run its samplers.
    padded = _fake_append_padding_samples(batch, (-n) % 8, None)
    costs = calculate_workload(torch.tensor([tag["seq_len"] for tag in padded.tags], dtype=torch.int64))
    [shards] = get_window_balanced_layout(costs, [list(range(len(padded)))], 2)
    loaders = [
        DataLoader(
            torch.arange(len(shard)), batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(42 + rank)
        )
        for rank, shard in enumerate(shards)
    ]

    all_windows = []
    for view in _batches(trainer, batch):
        expected = [
            {padded.keys[shard[i]] for shard, indices in zip(shards, minis, strict=True) for i in indices.tolist()}
            for minis in zip(*loaders, strict=True)
        ]
        sizes = view.extra_info["global_mini_batch_sizes"]
        assert sizes == [8, 8]
        windows = _global_minibatches(view, sizes)
        assert list(map(set, windows)) == expected
        assert view.extra_info["global_mini_batch_padding_counts"] == [
            sum(key.startswith("pad") for key in window) for window in windows
        ]
        assert view.extra_info["epochs"] == 1
        all_windows.append(expected)
    assert len(all_windows) == 3
    assert all_windows[0] != all_windows[1]


def test_critic_shuffle_never_changes_actor_membership():
    config = _minibatching_config(mode="fixed_trajectory")
    trainer = _trainer(config)
    batch = _batch([f"row{i}" for i in range(16)])
    for shuffle in (False, True):
        config.critic.shuffle = shuffle
        with _dispatch(trainer, batch) as view:
            windows = _global_minibatches(view, [8, 8])
            assert set(windows[0]) == set(batch.keys[:8])
            assert set(windows[1]) == set(batch.keys[8:])


def test_fixed_sample_preserves_multi_output_uid_minibatches(stub_padding):
    config = _minibatching_config(dynamic=True)
    trainer = _trainer(config)
    output_counts = {"p0": 2, "p1": 1, "p2": 3, "p3": 2, "p4": 1}
    keys = [f"{uid}_0_{output_index}" for uid, count in output_counts.items() for output_index in range(count)]
    batch = _batch(keys)
    for mesh, sizes, pads, expected in (
        ("actor", [8, 2], [0, 1], [{"p0", "p1", "p2", "p3"}, {"p4"}]),
        ("train", [4, 6, 2], [1, 1, 1], [{"p0", "p1"}, {"p2", "p3"}, {"p4"}]),
    ):
        with _dispatch(trainer, batch, mesh) as view:
            assert view.extra_info["global_mini_batch_sizes"] == sizes
            assert view.extra_info["global_mini_batch_padding_counts"] == pads
            assert [
                {key.rsplit("_", 2)[0] for key in window if not key.startswith("pad")}
                for window in _global_minibatches(view, sizes)
            ] == expected


def test_fixed_sample_shuffle_covers_each_uid_once_per_epoch(stub_padding):
    trainer = _trainer(_minibatching_config(shuffle=True, epochs=3))
    batch = _batch([f"p{uid}_0_{row}" for uid in range(11) for row in range(uid % 3 + 1)])
    visits = []
    for view in _batches(trainer, batch):
        sizes = view.extra_info["global_mini_batch_sizes"]
        windows = _global_minibatches(view, sizes)
        uid_steps = {}
        real_keys = []
        for step, (window, pads) in enumerate(
            zip(windows, view.extra_info["global_mini_batch_padding_counts"], strict=True)
        ):
            keys = [key for key in window if not key.startswith("pad")]
            assert len(keys) == sizes[step] - pads
            for key in keys:
                uid = key.split("_")[0]
                assert uid_steps.setdefault(uid, step) == step
            real_keys.extend(keys)
        assert sorted(real_keys) == sorted(batch.keys)
        visits.append(uid_steps)
    assert len(visits) == 3 and visits[0] != visits[1]
    assert stub_padding.call_count > 0


def test_multiple_unshuffled_epochs_use_one_dispatch(stub_padding):
    trainer = _trainer(_minibatching_config(epochs=3))
    batch = _batch(["one_0_0", "one_0_1", "two_0_0"])
    [view] = _batches(trainer, batch)
    assert view.extra_info["epochs"] == 3
    assert view.extra_info["global_mini_batch_sizes"] == [4]
    assert view.extra_info["global_mini_batch_padding_counts"] == [1]


@pytest.mark.parametrize("mode", ["fixed_sample", "fixed_trajectory"])
@pytest.mark.parametrize(("shuffle", "epochs"), [(True, 3), (False, 3), (True, 1)])
def test_lr_scheduler_advances_once_after_all_ppo_epochs(mode, shuffle, epochs):
    config = _minibatching_config(mode=mode, shuffle=shuffle, epochs=epochs)
    trainer = _trainer(config)
    batch = _batch([f"p{i // 2}_0_{i % 2}" for i in range(16)])
    scheduler_flags = []
    worker = TrainingWorker.__new__(TrainingWorker)
    worker.engine = SimpleNamespace(
        get_data_parallel_size=lambda: 2,
        is_mp_src_rank_with_outputs=lambda: False,
        train_mode=lambda **kwargs: nullcontext(),
    )
    worker.profiler = MagicMock()
    worker.train_batch = lambda mini: scheduler_flags.append(tu.get(mini, "update_lr_scheduler"))

    for view in _batches(trainer, batch):
        local_batch = TensorDict({}, batch_size=[len(view) // 2])
        for key, value in view.extra_info.items():
            tu.assign_non_tensor_data(local_batch, key, value)
        worker.train_mini_batch(local_batch)

    assert scheduler_flags == [False] * (2 * epochs - 1) + [True]


def test_metrics_are_reduced_over_updates_not_epoch_means(stub_padding):
    config = _minibatching_config(shuffle=True, epochs=2)
    config.actor_rollout_ref.rollout.temperature = 1.0
    trainer = _trainer(config)
    batch = _batch([f"p{i}_0_0" for i in range(5)])
    calls = iter([([1.0, 3.0], [3, 7]), ([5.0, 7.0], [2, 8])])

    def update(view):
        mfu, peak = next(calls)
        loss_sum = Metric("sum")
        loss_sum.extend(mfu)
        return {"metrics": {"mfu": mfu, "max_grad": peak, "loss_sum": loss_sum}}

    trainer.actor_rollout_wg.update_actor = update
    metrics = {}
    assert trainer._update_actor(batch, metrics) is batch
    assert metrics["perf/mfu/actor"] == 4.0
    assert metrics["actor/max_grad"] == 8
    assert metrics["actor/loss_sum"] == 16.0


def test_static_update_uses_only_its_own_multiple(stub_padding):
    trainer = _trainer(_minibatching_config(dynamic=False))
    batch = _batch([f"p{i}_0_0" for i in range(5)])
    with _dispatch(trainer, batch) as actor:
        assert actor.extra_info["global_mini_batch_sizes"] == [4, 4]
        assert actor.extra_info["global_mini_batch_padding_counts"] == [0, 3]
    with _dispatch(trainer, batch, "train") as critic:
        assert critic.extra_info["global_mini_batch_sizes"] == [10, 10, 10]
        assert critic.extra_info["global_mini_batch_padding_counts"] == [8, 8, 9]


def test_static_fixed_sample_preflight_and_partial_window(stub_padding):
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        config = compose(
            config_name="ppo_trainer",
            overrides=[
                "model_engine=megatron",
                "trainer.n_gpus_per_node=4",
                "trainer.nnodes=1",
                "trainer.v1.mini_batch_mode=fixed_sample",
                "data.train_batch_size=10",
                "actor_rollout_ref.rollout.n=1",
                "actor_rollout_ref.rollout.name=vllm",
                "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2",
                "actor_rollout_ref.actor.use_dynamic_bsz=false",
                "actor_rollout_ref.actor.megatron.tensor_model_parallel_size=2",
                "actor_rollout_ref.actor.ppo_mini_batch_size=4",
                "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2",
            ],
        )
    validate_config(config, use_reference_policy=False, use_critic=False)
    trainer = _trainer(config, use_critic=False)
    with _dispatch(trainer, _batch([f"p{i}_0_0" for i in range(10)])) as view:
        assert len(view) == 12
        assert view.extra_info["global_mini_batch_sizes"] == [4, 4, 4]
        assert view.extra_info["global_mini_batch_padding_counts"] == [0, 0, 2]

    # Prompt windows may be padded; invalid GPU meshes may not.
    config.trainer.n_gpus_per_node = 3
    with pytest.raises(AssertionError, match="model_parallel_size"):
        validate_config(config, use_reference_policy=False, use_critic=False)
    config.trainer.n_gpus_per_node = 4
    config.trainer.v1.mini_batch_mode = "fixed_trajectory"
    with pytest.raises(AssertionError, match="real_train_batch_size"):
        validate_config(config, use_reference_policy=False, use_critic=False)


@pytest.mark.parametrize(("dynamic", "override", "expected"), [(False, None, 16), (False, 3, 12), (True, 2, 12)])
@pytest.mark.parametrize("update", [False, True])
def test_vpp_padding_uses_public_role_config(dynamic, override, expected, update, stub_padding):
    config = _minibatching_config(dynamic=dynamic)
    config.actor_rollout_ref.actor.megatron = {
        "pipeline_model_parallel_size": 2,
        "virtual_pipeline_model_parallel_size": 2,
        "override_transformer_config": {"microbatch_group_size_per_vp_stage": override},
    }
    if not dynamic:
        config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu = 2
    trainer = _trainer(config)
    batch = _batch([f"p{i // 4}_0_{i}" for i in range(10)])
    with _dispatch(trainer, batch, update=update) as view:
        assert len(view) == expected
        if update:
            assert view.extra_info["global_mini_batch_padding_counts"] == [expected - 10]


def test_dynamic_trajectory_vpp_preserves_fixed_window_size(stub_padding):
    config = _minibatching_config(mode="fixed_trajectory")
    config.actor_rollout_ref.actor.ppo_mini_batch_size = 3
    config.actor_rollout_ref.actor.megatron = {
        "pipeline_model_parallel_size": 2,
        "virtual_pipeline_model_parallel_size": 2,
    }
    trainer = _trainer(config)
    with _dispatch(trainer, _batch([f"row{i}" for i in range(6)])) as view:
        assert view.extra_info["global_mini_batch_sizes"] == [6]
    config.actor_rollout_ref.actor.ppo_mini_batch_size = 1
    with pytest.raises(ValueError, match="at least 4"), _dispatch(trainer, _batch(["row"])):
        pytest.fail("an undersized window cannot be dispatched")


def test_atomic_row_groups_are_not_split(stub_padding):
    trainer = _trainer(_minibatching_config(mode="fixed_trajectory"))
    batch = _batch([f"row{i}" for i in range(12)])
    batch.extra_info["force_group_size"] = 2
    with _dispatch(trainer, batch) as view:
        pairs = list(zip(view.keys[::2], view.keys[1::2], strict=True))
        for start in range(0, 12, 2):
            assert (f"row{start}", f"row{start + 1}") in pairs
    trainer.config.actor_rollout_ref.actor.shuffle = True
    with pytest.raises(ValueError, match="split force_group_size=2"), _dispatch(trainer, batch):
        pytest.fail("trajectory shuffle must not split forced groups")


def test_fixed_window_rejects_incompatible_static_multiple_before_writing(stub_padding):
    trainer = _trainer(_minibatching_config(mode="fixed_trajectory", dynamic=False))
    with pytest.raises(ValueError, match="must be divisible by 10"):
        with _dispatch(trainer, _batch(["a", "b", "c"]), "train"):
            pytest.fail("must not dispatch a partial static shard")
    stub_padding.assert_not_called()


def test_padding_is_temporary_even_if_worker_fails(stub_padding):
    trainer = _trainer(_minibatching_config(mode="fixed_trajectory"))
    batch = _batch(["a", "b", "c", "d", "e", "f", "g"])
    with pytest.raises(RuntimeError, match="worker failed"):
        with _dispatch(trainer, batch):
            raise RuntimeError("worker failed")
    stub_padding.assert_called_once_with(keys=["pad0_0_0"], partition_id="test")


def test_update_padding_resets_fields_written_after_rollout():
    fields = ["old_log_probs", "ref_log_prob", "values", "returns", "advantages", "rollout_is_weights", "entropy"]
    source = {field: torch.ones(9) for field in fields}
    source["log_probs"] = torch.ones(17)
    row, _ = construct_minimal_padding_template(source, {}, 1)
    for key in fields:
        assert row[key].shape == row["response_mask"].shape == (1,)
        assert row[key].item() == 0
    assert row["log_probs"].shape == row["input_ids"].shape
    assert not row["loss_mask"].any()


def test_critic_padding_lives_until_async_update_finishes(monkeypatch):
    config = _minibatching_config(mode="fixed_trajectory")
    config.actor_rollout_ref.rollout.temperature = 1.0
    trainer = _trainer(config)
    batch = _batch([f"p{i}_0_0" for i in range(6)])
    pending = set()

    def put(keys, fields, tags, partition_id):
        assert partition_id == batch.partition_id
        assert fields["returns"].shape == fields["response_mask"].shape == (2, 1)
        assert not fields["returns"].any()
        assert all(tag["is_padding"] for tag in tags)
        pending.update(keys)

    def train(view):
        assert view.extra_info["global_mini_batch_padding_counts"] == [0, 2]
        assert set(view.keys) == set(batch.keys) | pending

        def finish():
            assert len(pending) == 2
            return {"metrics": {"mfu": 0.0}}

        return SimpleNamespace(get=finish)

    def clear(keys, partition_id):
        assert partition_id == batch.partition_id and set(keys) == pending
        pending.clear()

    monkeypatch.setattr("transfer_queue.kv_batch_get", lambda **kwargs: [{"returns": torch.ones(9)}])
    monkeypatch.setattr("transfer_queue.kv_batch_put", put)
    monkeypatch.setattr("transfer_queue.kv_clear", clear)
    trainer.critic_wg.train_mini_batch = train
    assert trainer._update_critic(batch, {}) is batch
    assert not pending and len(batch) == 6


def test_critic_warmup_reports_seqlen_when_old_log_probs_are_bypassed(monkeypatch):
    config = _minibatching_config()
    config.trainer.critic_warmup = 2
    config.algorithm = {"rollout_correction": {"bypass_mode": True}}
    config.actor_rollout_ref.rollout.temperature = 1.0
    trainer = _trainer(config)
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=object())
    batch = _batch([f"p{i}_0_0" for i in range(4)])
    batch.tags = [{"seq_len": length} for length in (10, 10, 20, 20)]
    trainer._sample_replay = lambda **kwargs: (batch, {}, None)
    trainer._compute_values = lambda batch, metrics: batch
    trainer._compute_advantage = lambda batch, metrics: batch
    trainer._update_actor = MagicMock()
    trainer.critic_wg.train_mini_batch = MagicMock(return_value=SimpleNamespace(get=lambda: {"metrics": {"mfu": 0.5}}))
    rollout_data = TensorDict({"rollout_log_probs": torch.ones(4, 1)}, batch_size=[4])
    monkeypatch.setattr("transfer_queue.kv_batch_get", lambda **kwargs: rollout_data)
    monkeypatch.setattr("transfer_queue.kv_batch_put", MagicMock())

    metrics = {}
    assert trainer._step_once(metrics=metrics, timing_raw={}, sample_batch_size=4) is batch

    trainer._update_actor.assert_not_called()
    trainer.critic_wg.train_mini_batch.assert_called_once()
    assert metrics["global_seqlen/minmax_diff"] == 20
    assert metrics["global_seqlen/balanced_min"] == metrics["global_seqlen/balanced_max"] == 30
    assert metrics["global_seqlen/mean"] == 30


def test_step_keeps_only_real_keys_across_metadata_rebuilds(stub_padding):
    trainer = _trainer(_minibatching_config(dynamic=True), use_critic=False)
    trainer.config.actor_rollout_ref.rollout.temperature = 1.0
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=object())

    source_batch = _batch(["p0_0_0", "p0_0_1", "p1_0_0"])

    trainer._sample_replay = lambda **kwargs: (source_batch, {}, None)

    def rebuild_metadata(batch, metrics):
        assert batch.keys == source_batch.keys
        return KVBatchMeta(
            partition_id=batch.partition_id,
            keys=list(batch.keys),
            tags=list(batch.tags),
            extra_info={},
        )

    def update_actor(batch, metrics):
        with _dispatch(trainer, batch) as view:
            assert view.extra_info["global_mini_batch_sizes"] == [4]
            assert view.extra_info["global_mini_batch_padding_counts"] == [1]
        return batch

    trainer._compute_old_log_prob = rebuild_metadata
    trainer._compute_advantage = rebuild_metadata
    trainer._update_actor = update_actor

    result = trainer._step_once(metrics={}, timing_raw={}, sample_batch_size=2)

    assert result.keys == ["p0_0_0", "p0_0_1", "p1_0_0"]
    assert result.extra_info == {}


@pytest.mark.parametrize("failed_phase", ["old_log_prob", "advantage", "critic", "actor", None])
def test_step_releases_abandoned_r3_routes(monkeypatch, failed_phase):
    config = _minibatching_config()
    config.actor_rollout_ref.actor.strategy = "megatron"
    config.actor_rollout_ref.actor.megatron = {"router_replay": {"mode": "R3"}}
    config.actor_rollout_ref.rollout.temperature = 1.0
    trainer = _trainer(config)
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=object())
    batch = _batch(["p0_0_0"])
    trainer._sample_replay = lambda **kwargs: (batch, {}, None)
    monkeypatch.setenv("VERL_TQ_R3_HANDOFF_MAX_BYTES", "1024")

    worker = SimpleNamespace()
    other_worker = SimpleNamespace()
    other_cache = (("other-token", (), ()), torch.ones(1))
    setattr(other_worker, tqu._R3_CACHE_ATTR, other_cache)
    token = None

    def anchor(batch, metrics):
        nonlocal token
        token, _ = batch.extra_info[tqu._R3_HANDOFF_KEY]
        setattr(worker, tqu._R3_CACHE_ATTR, ((token, (), ()), torch.ones(1)))
        return phase("old_log_prob", batch)

    def phase(name, batch):
        if failed_phase == name:
            raise RuntimeError(name)
        return batch

    def update_actor(batch, metrics):
        assert batch.extra_info[tqu._R3_HANDOFF_KEY][0] == token
        assert getattr(worker, tqu._R3_CACHE_ATTR) is not None
        result = phase("actor", batch)
        setattr(worker, tqu._R3_CACHE_ATTR, None)
        return result

    def clear(token):
        for rank in (worker, other_worker):
            ActorRolloutRefWorker.clear_r3_route_handoff(rank, token)
        return []

    trainer._compute_old_log_prob = anchor
    trainer._compute_values = lambda batch, metrics: batch
    trainer._compute_advantage = lambda batch, metrics: phase("advantage", batch)
    trainer._update_critic = lambda batch, metrics: phase("critic", batch)
    trainer._update_actor = update_actor
    trainer.actor_rollout_wg.clear_r3_route_handoff = MagicMock(side_effect=clear)
    get = MagicMock()
    monkeypatch.setattr("verl.trainer.ppo.v1.trainer_base.ray.get", get)

    if failed_phase is None:
        assert trainer._step_once({}, {}, 1) is batch
        trainer.actor_rollout_wg.clear_r3_route_handoff.assert_not_called()
        get.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match=failed_phase):
            trainer._step_once({}, {}, 1)
        trainer.actor_rollout_wg.clear_r3_route_handoff.assert_called_once_with(token)
        get.assert_called_once_with([], timeout=5)

    assert getattr(worker, tqu._R3_CACHE_ATTR) is None
    assert getattr(other_worker, tqu._R3_CACHE_ATTR) is other_cache
    assert tqu._R3_HANDOFF_KEY not in batch.extra_info


def test_r3_cleanup_failure_preserves_original_error(monkeypatch):
    config = _minibatching_config()
    config.actor_rollout_ref.actor.strategy = "megatron"
    config.actor_rollout_ref.actor.megatron = {"router_replay": {"mode": "R3"}}
    config.actor_rollout_ref.rollout.temperature = 1.0
    trainer = _trainer(config, use_critic=False)
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=object())
    batch = _batch(["p0_0_0"])
    trainer._sample_replay = lambda **kwargs: (batch, {}, None)
    trainer._compute_old_log_prob = lambda batch, metrics: batch
    trainer._compute_advantage = MagicMock(side_effect=RuntimeError("advantage failed"))
    trainer.actor_rollout_wg.clear_r3_route_handoff = MagicMock(side_effect=RuntimeError("worker failed"))
    monkeypatch.setenv("VERL_TQ_R3_HANDOFF_MAX_BYTES", "1024")

    with pytest.raises(RuntimeError, match="advantage failed"):
        trainer._step_once({}, {}, 1)
    trainer.actor_rollout_wg.clear_r3_route_handoff.assert_called_once()
    assert tqu._R3_HANDOFF_KEY not in batch.extra_info


def test_window_helpers_preserve_boundaries_and_order_ends():
    groups = [[0, 1], [2], [3, 4, 5], [6], [7, 8]]
    windows = build_mini_batch_windows(groups, mini_batch_size=2, shuffle_seed=[7, 1])
    assert len(windows) == 3
    assert sorted(idx for window in windows for idx in window) == list(range(9))
    for group in groups:
        assert sum(set(group).issubset(window) for window in windows) == 1

    padded_windows = [[0, 1, 2, 3], [4, 5]]
    workloads = [10, 40, 20, 30, 100, 50]
    layout = get_window_balanced_layout(workloads, padded_windows, k_partitions=2)

    assert len(layout) == 2
    assert [[len(part) for part in step] for step in layout] == [[2, 2], [1, 1]]
    assert set(layout[0][0]) | set(layout[0][1]) == {0, 1, 2, 3}
    assert set(layout[1][0]) | set(layout[1][1]) == {4, 5}
    # Karmarkar-Karp pairs (10, 40) vs (20, 30) in the first window.
    assert sum(workloads[i] for i in layout[0][0]) == 50
    assert sum(workloads[i] for i in layout[0][1]) == 50

    # Within a single 4-item share on 1 rank, smaller workloads sit at both ends: [w0, w2, w3, w1].
    single_rank = get_window_balanced_layout([10, 40, 20, 30], [[0, 1, 2, 3]], k_partitions=1)
    assert [workloads[i] for i in single_rank[0][0]] == [10, 30, 40, 20]
