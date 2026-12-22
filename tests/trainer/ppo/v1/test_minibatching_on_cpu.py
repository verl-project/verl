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

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.padding_utils import construct_minimal_padding_template
from verl.trainer.ppo.utils import validate_minibatching_config
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.trainer.utils.config import validate_config
from verl.utils.profiler.flops_counter import ESTIMATE_FUNC
from verl.utils.tensor import seqlen_balancing as sb
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.batch_plan import DISPATCH_PLAN_KEY, MICRO_PLAN_KEY, BatchPlanSpec
from verl.utils.tensor.seqlen_balancing import build_mini_batch_windows, get_window_balanced_layout
from verl.utils.tensor.tensordict_utils import PADDING_MASK_KEY
from verl.workers.engine.utils import prepare_micro_batches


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


def _dispatch_infos(dp_size: int, spec=None, *, fallback_reason=None):
    return [
        SimpleNamespace(dp_rank=rank, batch_plan_spec=spec, fallback_reason=fallback_reason) for rank in range(dp_size)
    ]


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
    for group in (trainer.actor_rollout_wg, trainer.ref_policy_wg, trainer.critic_wg):
        group.get_batch_plan_spec = lambda role="train", forward_only=False, group=group: [
            {"spec": info.batch_plan_spec, "reason": info.fallback_reason} for info in group._dispatch_info[role]
        ]
    return trainer


def _batch(keys):
    return KVBatchMeta(
        partition_id="test",
        keys=keys,
        tags=[{"seq_len": index + 1} for index in range(len(keys))],
        extra_info={},
    )


def _global_minibatches(batch, global_sizes, dp_size=2):
    if DISPATCH_PLAN_KEY in batch.extra_info:
        plans = batch.extra_info[DISPATCH_PLAN_KEY]
        return [
            [
                batch.keys[plan["sample_indices"][index]]
                for plan in plans
                for index in plan["mini_batches"][step]["indices"]
            ]
            for step in range(len(global_sizes))
        ]
    local_batch_size = len(batch) // dp_size
    shards = [batch.keys[rank * local_batch_size : (rank + 1) * local_batch_size] for rank in range(dp_size)]
    offsets = [0]
    for size in global_sizes:
        offsets.append(offsets[-1] + size // dp_size)
    return [
        [key for shard in shards for key in shard[start:end]]
        for start, end in zip(offsets[:-1], offsets[1:], strict=True)
    ]


def _plan(trainer, batch, mesh="actor", *, update=True):
    group = {"actor": trainer.actor_rollout_wg, "train": trainer.critic_wg, "ref": trainer.ref_policy_wg}[mesh]
    model = trainer.config.critic if mesh == "train" else trainer.config.actor_rollout_ref.actor
    return trainer._planned_batch(
        batch,
        worker_group=group,
        mesh_name=mesh,
        model_config=model if update else None,
        metrics={},
        logging_prefix=mesh,
        extra_info={},
    )


@pytest.mark.parametrize("mesh", ["actor", "ref", "train"])
@pytest.mark.parametrize("update", [False, True])
def test_driver_uses_the_executing_role_model_for_every_kk_stage(mesh, update, monkeypatch):
    trainer = _trainer(_minibatching_config(mode="fixed_trajectory"))
    actor = SimpleNamespace(model_type="actor_workload")
    critic = SimpleNamespace(model_type="critic_workload")
    trainer._batch_plan_hf_configs = {"actor": actor, "ref": actor, "train": critic}
    estimator = MagicMock(side_effect=lambda config, tokens, lengths, time: float(tokens + tokens**2))
    monkeypatch.setitem(ESTIMATE_FUNC, "actor_workload", estimator)
    monkeypatch.setitem(ESTIMATE_FUNC, "critic_workload", estimator)
    for group in (trainer.actor_rollout_wg, trainer.ref_policy_wg, trainer.critic_wg):
        for name, infos in group._dispatch_info.items():
            group._dispatch_info[name] = _dispatch_infos(len(infos), BatchPlanSpec(max_token_len=1024))
    with _plan(trainer, _batch([f"p{i}_0_0" for i in range(8)]), mesh, update=update) as view:
        assert DISPATCH_PLAN_KEY in view.extra_info
        assert "hf_config" not in view.extra_info
    expected = critic if mesh == "train" else actor
    assert estimator.call_count > 0
    assert all(call.args[0] is expected for call in estimator.call_args_list)


def test_tokenizer_initialization_caches_actor_model_without_replacing_critic():
    trainer = _trainer(_minibatching_config())
    trainer.config.actor_rollout_ref.model = {}
    actor = SimpleNamespace(model_type="actor")
    critic = SimpleNamespace(model_type="critic")
    trainer._batch_plan_hf_configs = {"train": critic}
    model_config = SimpleNamespace(hf_config=actor, tokenizer=trainer.tokenizer, processor=None)
    with patch("verl.trainer.ppo.v1.trainer_base.omega_conf_to_dataclass", return_value=model_config):
        trainer._init_tokenizer()
    assert trainer._batch_plan_hf_configs == {"actor": actor, "ref": actor, "train": critic}


@pytest.mark.parametrize(("mesh", "expected"), [("actor", 6), ("ref", 16), ("train", 12)])
def test_inference_uses_only_its_own_static_size_and_mesh(mesh, expected, stub_padding):
    trainer = _trainer(_minibatching_config(dynamic=False))
    batch = _batch([f"p{i}_0_0" for i in range(5)])
    with _plan(trainer, batch, mesh, update=False) as view:
        assert len(view) == expected
        assert "global_mini_batch_sizes" not in view.extra_info
        stub_padding.assert_not_called()
    assert len(batch) == 5 and batch.extra_info == {}
    stub_padding.assert_called_once_with(keys=[f"pad{i}_0_0" for i in range(expected - 5)], partition_id="test")


@pytest.mark.parametrize(
    "configured_forward_size,spec,fallback_reason,expected_rows",
    [
        (None, BatchPlanSpec(use_dynamic_bsz=False, micro_batch_size=1), None, 2),
        (1, BatchPlanSpec(use_dynamic_bsz=False, micro_batch_size=4), None, 8),
        (1, BatchPlanSpec(use_dynamic_bsz=False, micro_batch_size=4), "worker splitter", 8),
        (4, BatchPlanSpec(max_token_len=1024), None, 2),
    ],
    ids=["critic-default", "larger-worker-size", "worker-split", "worker-dynamic"],
)
def test_critic_inference_pads_to_published_worker_size(
    configured_forward_size, spec, fallback_reason, expected_rows, stub_padding
):
    config = _minibatching_config(dynamic=False)
    config.critic.ppo_micro_batch_size_per_gpu = 4
    if configured_forward_size is None:
        # The raw config omits the field; an initialized FSDPCriticConfig defaults to 1.
        del config.critic.forward_micro_batch_size_per_gpu
    else:
        config.critic.forward_micro_batch_size_per_gpu = configured_forward_size
    trainer = _trainer(config)
    trainer.critic_wg._dispatch_info["train"] = _dispatch_infos(2, spec, fallback_reason=fallback_reason)
    batch = _batch(["p0_0_0", "p1_0_0"])

    with _plan(trainer, batch, "train", update=False) as view:
        assert len(view) == expected_rows
        assert (DISPATCH_PLAN_KEY in view.extra_info) == (fallback_reason is None)
        assert sum(not tag.get("is_padding", False) for tag in view.tags) == 2
    assert stub_padding.call_count == int(expected_rows > len(batch))


def test_fixed_sample_multi_epoch_shuffle_is_rejected():
    config = _minibatching_config(shuffle=True, epochs=2)

    with pytest.raises(ValueError, match="does not support actor.shuffle=true"):
        validate_minibatching_config(config, use_critic=False)


def test_fixed_trajectory_multi_epoch_shuffle_is_allowed():
    config = _minibatching_config(mode="fixed_trajectory", shuffle=True, epochs=2)

    validate_minibatching_config(config, use_critic=True)


def test_missing_mode_defaults_to_fixed_trajectory():
    config = _minibatching_config()
    del config.trainer.v1.mini_batch_mode
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = config

    assert trainer._get_mini_batch_mode() == "fixed_trajectory"


def test_invalid_mini_batch_mode_is_rejected():
    config = _minibatching_config(mode="unknown")

    with pytest.raises(ValueError, match="trainer.v1.mini_batch_mode"):
        validate_minibatching_config(config, use_critic=False)


@pytest.mark.parametrize("planned", [False, True])
@pytest.mark.parametrize(("n", "actor_size", "critic_size", "critic_dp"), [(14, 4, 6, 3), (6, 2, 4, 2)])
def test_fixed_trajectory_pads_only_the_role_tail(n, actor_size, critic_size, critic_dp, planned, stub_padding):
    config = _minibatching_config(mode="fixed_trajectory")
    config.actor_rollout_ref.rollout.n = 1
    config.actor_rollout_ref.actor.ppo_mini_batch_size = actor_size
    config.critic.ppo_mini_batch_size = critic_size
    trainer = _trainer(config)
    spec = BatchPlanSpec(max_token_len=1024) if planned else None
    trainer.actor_rollout_wg._dispatch_info["actor"] = _dispatch_infos(2, spec)
    trainer.critic_wg._dispatch_info["train"] = _dispatch_infos(critic_dp, spec)
    keys = [f"row{i}" for i in range(n)]
    batch = _batch(keys.copy())
    for mesh, size in (("train", critic_size), ("actor", actor_size)):
        with _plan(trainer, batch, mesh) as view:
            count = (n + size - 1) // size
            assert (DISPATCH_PLAN_KEY in view.extra_info) == planned
            if planned:
                assert set(view.extra_info) == {DISPATCH_PLAN_KEY}
                for plan in view.extra_info[DISPATCH_PLAN_KEY]:
                    dp = critic_dp if mesh == "train" else 2
                    assert [len(mini["indices"]) * dp for mini in plan["mini_batches"]] == [size] * count
                    assert [mini["global_batch_size"] for mini in plan["mini_batches"]] == [size] * (count - 1) + [
                        n - size * (count - 1)
                    ]
            else:
                assert view.extra_info["global_mini_batch_sizes"] == [size] * count
                assert view.extra_info["global_mini_batch_padding_counts"] == [0] * (count - 1) + [(-n) % size]
            assert sorted(k for k in view.keys if not k.startswith("pad")) == sorted(keys)
            assert len(view) == count * size
    assert batch.keys == keys and batch.extra_info == {}
    assert stub_padding.call_count == int(n % actor_size != 0) + int(n % critic_size != 0)


@pytest.mark.parametrize("n", [13, 16])
def test_fixed_trajectory_multi_epoch_shuffle_is_planned_by_driver(stub_padding, n):
    config = _minibatching_config(mode="fixed_trajectory", dynamic=True, shuffle=True, epochs=2)
    trainer = _trainer(config)
    spec = BatchPlanSpec(max_token_len=1024)
    trainer.actor_rollout_wg._dispatch_info["actor"] = _dispatch_infos(2, spec)
    trainer.critic_wg._dispatch_info["train"] = _dispatch_infos(2, spec)
    batch = _batch([f"row{i}" for i in range(n)])
    with _plan(trainer, batch) as view:
        assert set(view.extra_info) == {DISPATCH_PLAN_KEY}
        plans = view.extra_info[DISPATCH_PLAN_KEY]
        assert len(plans[0]["mini_batches"]) == (n + 7) // 8 * 2
        for step in range(len(plans[0]["mini_batches"])):
            minis = [p["mini_batches"][step] for p in plans]
            assert len({m["global_batch_size"] for m in minis}) == 1
            real = sum(
                not view.tags[p["sample_indices"][i]].get("is_padding", False)
                for p, m in zip(plans, minis, strict=True)
                for i in m["indices"]
            )
            assert minis[0]["global_batch_size"] == real
    with _plan(trainer, batch, "train") as view:
        assert set(view.extra_info) == {DISPATCH_PLAN_KEY}
        for plan in view.extra_info[DISPATCH_PLAN_KEY]:
            assert [len(mini["indices"]) for mini in plan["mini_batches"]] == [2] * 4


def test_critic_shuffle_never_changes_actor_membership():
    config = _minibatching_config(mode="fixed_trajectory")
    trainer = _trainer(config)
    batch = _batch([f"row{i}" for i in range(16)])
    for shuffle in (False, True):
        config.critic.shuffle = shuffle
        with _plan(trainer, batch) as view:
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
        with _plan(trainer, batch, mesh) as view:
            assert view.extra_info["global_mini_batch_sizes"] == sizes
            assert view.extra_info["global_mini_batch_padding_counts"] == pads
            assert [
                {key.rsplit("_", 2)[0] for key in window if not key.startswith("pad")}
                for window in _global_minibatches(view, sizes)
            ] == expected


def test_planned_fixed_sample_uses_equal_dp_shards_and_real_denominators(stub_padding):
    trainer = _trainer(_minibatching_config())
    trainer.actor_rollout_wg._dispatch_info["actor"] = _dispatch_infos(2, BatchPlanSpec(max_token_len=1024))
    batch = _batch(["a_0_0", "b_0_0", "b_1_0", "c_0_0", "d_0_0", "e_0_0"])
    with _plan(trainer, batch) as view:
        assert set(view.extra_info) == {DISPATCH_PLAN_KEY}
        plans = view.extra_info[DISPATCH_PLAN_KEY]
        assert [[len(m["indices"]) for m in p["mini_batches"]] for p in plans] == [[3, 1], [3, 1]]
        assert [[m["global_batch_size"] for m in p["mini_batches"]] for p in plans] == [[5, 1], [5, 1]]
        windows = _global_minibatches(view, [6, 2])
        assert {k.split("_")[0] for k in windows[0] if not k.startswith("pad")} == {"a", "b", "c", "d"}
        assert {k.split("_")[0] for k in windows[1] if not k.startswith("pad")} == {"e"}


@pytest.mark.parametrize("shuffle,expected_dp_calls", [(False, 4), (True, 5)])
def test_driver_reuses_dp_layout_and_prepares_each_cost_vector_once(shuffle, expected_dp_calls):
    config = _minibatching_config(mode="fixed_trajectory" if shuffle else "fixed_sample", shuffle=shuffle, epochs=2)
    trainer = _trainer(config)
    trainer.actor_rollout_wg._dispatch_info["actor"] = _dispatch_infos(
        2, BatchPlanSpec(max_token_len=1024, sequence_length_alignment=4)
    )
    batch = _batch([f"p{i}_0_0" for i in range(16)])
    calculate_workload = sb.calculate_workload
    with (
        patch.object(sb, "get_seqlen_balanced_partitions", wraps=sb.get_seqlen_balanced_partitions) as kk,
        patch.object(sb, "calculate_workload", wraps=calculate_workload) as micro_costs,
        patch("verl.trainer.ppo.v1.trainer_base.calculate_workload", wraps=calculate_workload) as dp_costs,
        _plan(trainer, batch) as view,
    ):
        assert sum(call.kwargs["equal_size"] for call in kk.call_args_list) == expected_dp_calls
        dp_costs.assert_called_once()
        micro_costs.assert_called_once()
        assert dp_costs.call_args.args[0].tolist() == list(range(1, 17))
        assert micro_costs.call_args.args[0].tolist() == [4 * ((i + 3) // 4) for i in range(1, 17)]
        plans = view.extra_info[DISPATCH_PLAN_KEY]
        for step in range(len(plans[0]["mini_batches"])):
            minis = [plan["mini_batches"][step] for plan in plans]
            assert minis[0]["global_token_num"] is minis[1]["global_token_num"]


def test_planned_metadata_discards_inherited_fallback_fields_without_mutating_input():
    trainer = _trainer(_minibatching_config())
    trainer.actor_rollout_wg._dispatch_info["actor"] = _dispatch_infos(2, BatchPlanSpec(max_token_len=1024))
    batch = _batch([f"p{i}_0_0" for i in range(4)])
    legacy = dict(
        mini_batch_size=8,
        epochs=9,
        seed=17,
        dataloader_kwargs={"shuffle": True},
        global_mini_batch_sizes=[8],
        global_mini_batch_padding_counts=[4],
    )
    legacy[PADDING_MASK_KEY] = [False] * 4
    batch.extra_info = {**legacy, "temperature": 0.7}
    with _plan(trainer, batch) as view:
        assert set(view.extra_info) == {DISPATCH_PLAN_KEY, "temperature"}
        assert view.extra_info["temperature"] == 0.7
    assert batch.extra_info == {**legacy, "temperature": 0.7}


@pytest.mark.parametrize("shuffle", [False, True])
def test_failed_dynamic_plan_retains_legacy_order_and_complete_metadata(shuffle, monkeypatch, stub_padding):
    config = _minibatching_config(mode="fixed_trajectory", shuffle=shuffle, epochs=2)
    trainer = _trainer(config)
    batch = _batch([f"row{i}" for i in range(13)])
    batch.extra_info[DISPATCH_PLAN_KEY] = [{"stale": True}]
    with _plan(trainer, batch) as baseline:
        expected_keys, expected_metadata = baseline.keys, baseline.extra_info
    trainer.actor_rollout_wg._dispatch_info["actor"] = _dispatch_infos(2, BatchPlanSpec(max_token_len=1024))
    trainer._batch_plan_specs = {}
    monkeypatch.setattr(
        "verl.trainer.ppo.v1.trainer_base.compile_batch_plan", MagicMock(side_effect=ValueError("cannot fit"))
    )
    with _plan(trainer, batch) as view:
        assert view.keys == expected_keys
        assert view.extra_info == expected_metadata
        assert DISPATCH_PLAN_KEY not in view.extra_info


@pytest.mark.parametrize("planned", [False, True])
@pytest.mark.parametrize("mesh", ["actor", "train"])
def test_update_layout_is_independent_of_loss(mesh, planned):
    config = _minibatching_config(mode="fixed_trajectory")
    trainer = _trainer(config)
    group = trainer.actor_rollout_wg if mesh == "actor" else trainer.critic_wg
    group._dispatch_info[mesh] = _dispatch_infos(2, BatchPlanSpec(max_token_len=10) if planned else None)
    config.actor_rollout_ref.actor.ppo_mini_batch_size = 2
    batch = _batch(["a", "b", "c", "d"])
    batch.tags = [{"seq_len": n} for n in [9, 3, 3, 3]]
    with _plan(trainer, batch, mesh) as baseline:
        if planned:
            assert [len(p["mini_batches"][0]["indices"]) for p in baseline.extra_info[DISPATCH_PLAN_KEY]] == [2, 2]
        else:
            assert DISPATCH_PLAN_KEY not in baseline.extra_info

    config.actor_rollout_ref.actor.policy_loss = {"loss_mode": "geo_mean"}
    config.critic.loss_agg_mode = "seq-mean-token-sum-norm"
    with _plan(trainer, batch, mesh) as view:
        assert view.keys == baseline.keys
        assert view.extra_info == baseline.extra_info


def test_static_update_uses_only_its_own_multiple(stub_padding):
    trainer = _trainer(_minibatching_config(dynamic=False))
    batch = _batch([f"p{i}_0_0" for i in range(5)])
    with _plan(trainer, batch) as actor:
        assert actor.extra_info["global_mini_batch_sizes"] == [4, 4]
        assert actor.extra_info["global_mini_batch_padding_counts"] == [0, 3]
    with _plan(trainer, batch, "train") as critic:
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
    trainer.actor_rollout_wg._dispatch_info["actor"] = _dispatch_infos(
        2, BatchPlanSpec(use_dynamic_bsz=False, micro_batch_size=2)
    )
    with _plan(trainer, _batch([f"p{i}_0_0" for i in range(10)])) as view:
        assert len(view) == 12
        for rank in view.extra_info[DISPATCH_PLAN_KEY]:
            minis = rank["mini_batches"]
            assert [mini["global_batch_size"] for mini in minis] == [4, 4, 2]
            assert [len(mini["indices"]) for mini in minis] == [2, 2, 2]

    # Prompt windows may be padded; invalid GPU meshes may not.
    config.trainer.n_gpus_per_node = 3
    with pytest.raises(AssertionError, match="model_parallel_size"):
        validate_config(config, use_reference_policy=False, use_critic=False)
    config.trainer.n_gpus_per_node = 4
    config.trainer.v1.mini_batch_mode = "fixed_trajectory"
    with pytest.raises(AssertionError, match="real_train_batch_size"):
        validate_config(config, use_reference_policy=False, use_critic=False)


@pytest.mark.parametrize(
    "mesh,update", [("actor", False), ("ref", False), ("train", False), ("actor", True), ("train", True)]
)
@pytest.mark.parametrize(
    "rows,group_size,expected",
    [(10, 1, 16), (2, 1, 8), (18, 2, 32)],
)
def test_static_vpp_padding_makes_each_rank_micro_count_divisible(
    mesh, update, rows, group_size, expected, stub_padding
):
    config = _minibatching_config(dynamic=False)
    config.actor_rollout_ref.actor.ppo_mini_batch_size = rows
    config.critic.ppo_mini_batch_size = rows
    config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu = 2
    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu = 2
    config.critic.ppo_micro_batch_size_per_gpu = 2
    config.critic.forward_micro_batch_size_per_gpu = 2
    trainer = _trainer(config)
    spec = BatchPlanSpec(use_dynamic_bsz=False, micro_batch_size=2, num_batches_divided_by=2)
    group = {"actor": trainer.actor_rollout_wg, "ref": trainer.ref_policy_wg, "train": trainer.critic_wg}[mesh]
    group._dispatch_info[mesh] = _dispatch_infos(2, spec)
    batch = _batch([f"p{i}_0_0" for i in range(rows)])
    batch.extra_info["force_group_size"] = group_size
    with _plan(trainer, batch, mesh, update=update) as view:
        assert len(view) == expected
        assert DISPATCH_PLAN_KEY in view.extra_info, "Static VPP must not fall back with an invalid row count"
        assert sum(not tag.get("is_padding", False) for tag in view.tags) == rows
        assert "global_mini_batch_sizes" not in view.extra_info
        assert "global_mini_batch_padding_counts" not in view.extra_info
        for plan in view.extra_info[DISPATCH_PLAN_KEY]:
            assert len(plan["sample_indices"]) == expected // 2
            micro_plan = plan["mini_batches"][0]["micro_plan"] if update else plan["micro_plan"]
            if update:
                assert plan["mini_batches"][0]["global_batch_size"] == rows
            local = TensorDict({"sample_id": torch.arange(expected // 2)}, batch_size=[expected // 2])
            tu.assign_non_tensor(local, use_dynamic_bsz=False, micro_batch_size_per_gpu=2, force_group_size=group_size)
            tu.assign_non_tensor_data(local, MICRO_PLAN_KEY, micro_plan)
            micros, indices = prepare_micro_batches(local, num_batches_divided_by=2)
            assert len(micros) >= 2 and len(micros) % 2 == 0
            assert all(len(micro) == 2 * group_size for micro in micros)
            assert indices is None
            assert torch.cat([micro["sample_id"] for micro in micros]).tolist() == list(range(expected // 2))
    assert len(batch) == rows


def _use_worker_vpp(trainer):
    spec = BatchPlanSpec(
        max_token_len=512, num_batches_divided_by=2, sequence_length_alignment=16, batch_length_alignment=128
    )
    trainer.actor_rollout_wg._dispatch_info["actor"] = _dispatch_infos(2, spec, fallback_reason="quantized packing")
    return spec


@pytest.mark.parametrize("update", [False, True])
@pytest.mark.parametrize(
    "rows,group_size,length,padded_rows,expected_micro_count",
    [(2, 1, 32, 4, 2), (6, 1, 400, 8, 4), (4, 2, 32, 8, 2)],
)
def test_dynamic_vpp_worker_fallback_pads_variable_windows(
    update, rows, group_size, length, padded_rows, expected_micro_count, stub_padding
):
    config = _minibatching_config()
    config.actor_rollout_ref.actor.ppo_mini_batch_size = rows
    trainer = _trainer(config)
    spec = _use_worker_vpp(trainer)
    batch = _batch([f"p{i}_0_0" for i in range(rows)])
    batch.tags = [{"seq_len": length} for _ in batch.keys]
    batch.extra_info["force_group_size"] = group_size

    with _plan(trainer, batch, update=update) as view:
        assert len(view) == padded_rows
        assert DISPATCH_PLAN_KEY not in view.extra_info
        assert sum(not tag.get("is_padding", False) for tag in view.tags) == rows
        if update:
            assert view.extra_info["global_mini_batch_sizes"] == [padded_rows]
            assert view.extra_info["global_mini_batch_padding_counts"] == [padded_rows - rows]
        for tags in (view.tags[: padded_rows // 2], view.tags[padded_rows // 2 :]):
            ids = tu.nested_tensor_from_tensor_list([torch.arange(tag["seq_len"]) for tag in tags])
            local = TensorDict({"input_ids": ids}, batch_size=[len(tags)])
            tu.assign_non_tensor(local, use_dynamic_bsz=True, max_token_len_per_gpu=512, force_group_size=group_size)
            micros, _ = prepare_micro_batches(
                local,
                num_batches_divided_by=spec.num_batches_divided_by,
                sequence_length_alignment=spec.sequence_length_alignment,
                batch_length_alignment=spec.batch_length_alignment,
            )
            assert len(micros) == expected_micro_count
    stub_padding.assert_called_once()


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("length,valid", [(32, True), (400, False)])
def test_fixed_trajectory_checks_worker_vpp_without_changing_window_size(shuffle, length, valid, stub_padding):
    config = _minibatching_config(mode="fixed_trajectory", shuffle=shuffle, epochs=2)
    config.actor_rollout_ref.actor.ppo_mini_batch_size = 3
    trainer = _trainer(config)  # DP=2 and rollout.n=2: six rows per optimizer step.
    _use_worker_vpp(trainer)
    batch = _batch([f"p{i}_0_0" for i in range(12)])
    batch.tags = [{"seq_len": length} for _ in batch.keys]
    if valid:
        with _plan(trainer, batch) as view:
            assert len(view) == 12 and DISPATCH_PLAN_KEY not in view.extra_info
            metadata = view.extra_info
            assert metadata["epochs"] == 2
            assert metadata["mini_batch_size"] == 6 if shuffle else metadata["global_mini_batch_sizes"] == [6, 6]
    else:
        with pytest.raises(ValueError, match="window size 6 cannot satisfy worker-side VPP divisor 2"):
            with _plan(trainer, batch):
                pytest.fail("must not dispatch a fixed window that needs four micro-batches for three rows per rank")
    stub_padding.assert_not_called()


def test_fixed_trajectory_rejects_window_smaller_than_worker_vpp_minimum(stub_padding):
    config = _minibatching_config(mode="fixed_trajectory")
    config.actor_rollout_ref.actor.ppo_mini_batch_size = 1
    trainer = _trainer(config)
    _use_worker_vpp(trainer)
    with pytest.raises(ValueError, match="window size 2 needs at least 4 rows"):
        with _plan(trainer, _batch(["p0_0_0", "p1_0_0"])):
            pytest.fail("must not dispatch a fixed window that cannot supply two micro-batches per rank")
    stub_padding.assert_not_called()


def test_worker_vpp_rejects_forced_group_over_aligned_token_budget(stub_padding):
    trainer = _trainer(_minibatching_config())
    _use_worker_vpp(trainer)
    batch = _batch(["p0_0_0", "p1_0_0"])
    batch.tags = [{"seq_len": 257} for _ in batch.keys]  # Each row fits; the two aligned rows together do not.
    batch.extra_info["force_group_size"] = 2
    with pytest.raises(ValueError, match="forced group exceeds the aligned token budget"):
        with _plan(trainer, batch):
            pytest.fail("must not dispatch an oversized forced group")
    stub_padding.assert_not_called()


@pytest.mark.parametrize("shuffle", [False, True])
def test_fixed_trajectory_rejects_static_vpp_incompatible_window_before_writing(shuffle, monkeypatch, stub_padding):
    config = _minibatching_config(mode="fixed_trajectory", dynamic=False, shuffle=shuffle, epochs=2)
    config.actor_rollout_ref.actor.ppo_mini_batch_size = 6  # M=12, but DP2 * micro2 * VPP2 requires multiples of 8.
    trainer = _trainer(config)
    trainer.actor_rollout_wg._dispatch_info["actor"] = _dispatch_infos(
        2, BatchPlanSpec(use_dynamic_bsz=False, micro_batch_size=2, num_batches_divided_by=2)
    )
    append = MagicMock(side_effect=_fake_append_padding_samples)
    monkeypatch.setattr("verl.trainer.ppo.v1.trainer_base.append_padding_samples", append)
    with pytest.raises(ValueError, match="must be divisible by 8"):
        with _plan(trainer, _batch([f"p{i}_0_0" for i in range(10)])):
            pytest.fail("must not dispatch an invalid static VPP window")
    append.assert_not_called()
    stub_padding.assert_not_called()


@pytest.mark.parametrize("shuffle", [False, True])
def test_fixed_trajectory_keeps_compatible_static_vpp_window_and_epoch_count(shuffle, stub_padding):
    config = _minibatching_config(mode="fixed_trajectory", dynamic=False, shuffle=shuffle, epochs=2)
    config.actor_rollout_ref.actor.ppo_mini_batch_size = 8  # M=16 fits the static/VPP row multiple of 8.
    trainer = _trainer(config)
    trainer.actor_rollout_wg._dispatch_info["actor"] = _dispatch_infos(
        2, BatchPlanSpec(use_dynamic_bsz=False, micro_batch_size=2, num_batches_divided_by=2)
    )
    with _plan(trainer, _batch([f"p{i}_0_0" for i in range(10)])) as view:
        assert len(view) == 16
        for plan in view.extra_info[DISPATCH_PLAN_KEY]:
            assert len(plan["mini_batches"]) == 2
            for mini in plan["mini_batches"]:
                assert len(mini["indices"]) == 8
                assert mini["global_batch_size"] == 10
                assert len(mini["micro_plan"]["indices"]) == 4
    stub_padding.assert_called_once()


def test_static_plan_error_does_not_dispatch_a_legacy_fallback(monkeypatch, stub_padding):
    trainer = _trainer(_minibatching_config(dynamic=False))
    trainer.actor_rollout_wg._dispatch_info["actor"] = _dispatch_infos(
        2, BatchPlanSpec(use_dynamic_bsz=False, micro_batch_size=2, num_batches_divided_by=2)
    )
    monkeypatch.setattr(
        "verl.trainer.ppo.v1.trainer_base.compile_batch_plan",
        MagicMock(side_effect=ValueError("invalid static plan")),
    )
    append = MagicMock(side_effect=_fake_append_padding_samples)
    monkeypatch.setattr("verl.trainer.ppo.v1.trainer_base.append_padding_samples", append)
    with pytest.raises(ValueError, match="invalid static plan"):
        with _plan(trainer, _batch(["a_0_0", "b_0_0", "c_0_0", "d_0_0"])):
            pytest.fail("must not retry the same invalid static rows on workers")
    append.assert_not_called()
    stub_padding.assert_not_called()


def test_fixed_window_rejects_incompatible_static_multiple_before_writing(stub_padding):
    trainer = _trainer(_minibatching_config(mode="fixed_trajectory", dynamic=False))
    with pytest.raises(ValueError, match="must be divisible by 10"):
        with _plan(trainer, _batch(["a", "b", "c"]), "train"):
            pytest.fail("must not dispatch a partial static shard")
    stub_padding.assert_not_called()


def test_padding_is_temporary_even_if_worker_fails(stub_padding):
    trainer = _trainer(_minibatching_config(mode="fixed_trajectory"))
    batch = _batch(["a", "b", "c", "d", "e", "f", "g"])
    with pytest.raises(RuntimeError, match="worker failed"):
        with _plan(trainer, batch):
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


def test_step_keeps_only_real_keys_across_metadata_rebuilds(stub_padding):
    trainer = _trainer(_minibatching_config(dynamic=True), use_critic=False)
    trainer.config.actor_rollout_ref.rollout.temperature = 1.0
    trainer.actor_step_residency = False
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
        with _plan(trainer, batch) as view:
            assert view.extra_info["global_mini_batch_sizes"] == [4]
            assert view.extra_info["global_mini_batch_padding_counts"] == [1]
        return batch

    trainer._compute_old_log_prob = rebuild_metadata
    trainer._compute_advantage = rebuild_metadata
    trainer._update_actor = update_actor

    result = trainer._step_once(metrics={}, timing_raw={}, sample_batch_size=2)

    assert result.keys == ["p0_0_0", "p0_0_1", "p1_0_0"]
    assert result.extra_info == {}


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
