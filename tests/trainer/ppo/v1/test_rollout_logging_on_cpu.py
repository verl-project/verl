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
"""Driver-side logging with real TransferQueue rows and no model or external logger."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta

from verl.experimental.reward_loop.reward_loop import RewardLoopManager
from verl.protocol import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.v1.rollout_logging import ROLLOUT_LOG_REWARD_FIELD, load_rollout_log_function
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.logger.tracking import ValidationGenerationsLogger
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict


def log_samples(*, step, inputs, outputs, scores, ground_truths, reward_extra_infos, batch, timing, config):
    return True


async def async_hook(**kwargs):
    return False


def test_hook_resolution():
    assert load_rollout_log_function(None) is None
    assert load_rollout_log_function(f"{__name__}.log_samples") is log_samples


@pytest.mark.parametrize("path", ["missing_hook.fn", "math.pi", "math.sqrt", f"{__name__}.async_hook"])
def test_invalid_hook_rejected_at_startup(path):
    with pytest.raises(ValueError, match="trainer.custom_rollout_log_function"):
        PPOTrainerSync(OmegaConf.create({"trainer": {"custom_rollout_log_function": path}}))


@pytest.fixture(scope="module")
def queue():
    tq.init()
    yield
    tq.close()


@pytest.fixture
def trainer(queue):
    trainer = object.__new__(PPOTrainerSync)
    trainer.global_steps = 7
    trainer.config = OmegaConf.create(
        {
            "trainer": {"validation_data_dir": "val", "log_val_generations": 2, "logger": []},
            "data": {},
            "algorithm": {},
            "actor_rollout_ref": {"rollout": {"val_kwargs": {"n": 1}}},
        }
    )
    trainer.tokenizer = SimpleNamespace(pad_token_id=0, decode=lambda ids, **kwargs: str(ids[0].item()))
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=[object()])
    trainer._dump_generations = Mock()
    trainer.validation_generations_logger = Mock()
    trainer._val_metrics_update = Mock(return_value={"val/acc": 0.5})
    yield trainer
    for partition in ("train", "val"):
        keys = list(tq.kv_list(partition_id=partition).get(partition, {}))
        if keys:
            tq.kv_clear(keys=keys, partition_id=partition)


def put_rows(partition, keys, values):
    rows = []
    for v in values:
        rows.append(
            {
                "uid": str(v),
                "prompts": torch.tensor([v] * (1 + v % 2)),
                "responses": torch.tensor([v + 10]),
                "rm_scores": torch.tensor([float(v)]),
                "reward_model": {"ground_truth": f"gt{v}"},
                "extra_fields": {"reward_extra_info": {"odd": v} if v % 2 else {"even": v}},
                "data_source": "test",
                "num_turns": 1,
            }
        )
    tq.kv_batch_put(keys=keys, partition_id=partition, fields=list_of_dict_to_tensordict(rows))
    return KVBatchMeta(keys=keys, partition_id=partition, tags=[{} for _ in keys])


@pytest.mark.parametrize("handled, directory", [(True, "train"), (False, "train"), (False, None)])
def test_train_hook_keeps_columns_aligned_and_skips_padding(trainer, handled, directory):
    batch = put_rows("train", ["b_0_0", "pad_0_0", "a_0_0"], [2, 9, 1])
    batch.tags[1]["is_padding"] = True
    hook = trainer.custom_rollout_log_function = Mock(return_value=handled)
    trainer._log_rollout_data(batch, {"gen": 1.0}, directory)
    hook.assert_called_once()
    args = hook.call_args.kwargs
    assert args["inputs"] == ["2", "1"]
    assert args["outputs"] == ["12", "11"]
    assert args["scores"] == [2.0, 1.0]
    assert args["ground_truths"] == ["gt2", "gt1"]
    assert args["reward_extra_infos"] == {"even": [2, None], "odd": [None, 1]}
    assert args["step"] == 7 and args["config"] is trainer.config and args["timing"]["gen"] == 1.0
    raw = args["batch"]
    assert isinstance(raw, DataProto)
    assert raw.meta_info == {"validate": False, "keys": ["b_0_0", "a_0_0"]}
    assert raw.non_tensor_batch["uid"].tolist() == ["2", "1"]
    assert raw.batch["prompts"][:, 0].tolist() == [2, 1]
    if handled or not directory:
        trainer._dump_generations.assert_not_called()
    else:
        trainer._dump_generations.assert_called_once()
        assert trainer._dump_generations.call_args.kwargs["inputs"] == ["1", "2", "9"]


def test_disabled_hook_does_not_expand_train_fetch(trainer, monkeypatch):
    batch = put_rows("train", ["a_0_0"], [1])
    fetch = Mock(wraps=tq.kv_batch_get)
    monkeypatch.setattr(tq, "kv_batch_get", fetch)
    trainer._log_rollout_data(batch, {}, "train")
    fetch.assert_called_once()
    assert fetch.call_args.kwargs["select_fields"] == ["uid", "prompts", "responses", "rm_scores", "reward_model"]
    trainer._dump_generations.assert_called_once()


@pytest.mark.parametrize("handled", [(True, True), (True, False), (False, False)])
def test_validation_hook_preserves_metrics_and_only_suppresses_handled_batches(trainer, handled):
    trainer.val_dataloader = [{"raw_prompt": ["first"]}, {"raw_prompt": ["second"]}]
    trainer._sample_replay = Mock(
        side_effect=[
            (put_rows("val", ["a_0_1", "a_0_0"], [3, 2]), {}, 2),
            (put_rows("val", ["b_0_0"], [4]), {}, 1),
        ]
    )
    hook = trainer.custom_rollout_log_function = Mock(side_effect=handled)
    assert trainer._validate() == {"val/acc": 0.5}
    assert hook.call_count == 2
    first, second = [call.kwargs for call in hook.call_args_list]
    assert first["batch"].meta_info == {"validate": True, "keys": ["a_0_1"]}
    assert first["inputs"] == ["3"] and first["outputs"] == ["13"]
    assert first["batch"].batch["prompts"][:, 0].tolist() == [3]
    assert first["ground_truths"] == ["gt3"] and first["reward_extra_infos"] == {"odd": [3]}
    assert second["scores"] == [4.0] and second["timing"] == {}
    assert trainer._val_metrics_update.call_args.args[2]["reward"] == [3.0, 4.0]
    assert not tq.kv_list(partition_id="val").get("val")
    if all(handled):
        trainer.validation_generations_logger.log.assert_not_called()
        trainer._dump_generations.assert_not_called()
    else:
        table = trainer.validation_generations_logger.log.call_args.args[1]
        assert sorted(row[0] for row in table) == (["4"] if handled[0] else ["3", "4"])
        dump = trainer._dump_generations.call_args.kwargs
        assert dump["inputs"] == (["4"] if handled[0] else ["2", "3", "4"])
        assert dump["scores"] == ([4.0] if handled[0] else [3.0, 3.0, 4.0])


def test_validation_hook_preserves_wandb_history_across_sample_counts(trainer, monkeypatch):
    import wandb

    monkeypatch.setattr(wandb, "log", Mock())
    monkeypatch.setattr(wandb, "run", object())
    trainer.config.trainer.logger = ["wandb", "swanlab"]
    logger = trainer.validation_generations_logger = ValidationGenerationsLogger(
        wandb_sample_slots=trainer.config.trainer.log_val_generations
    )
    logger.log_generations_to_swanlab = Mock()
    trainer.val_dataloader = [{"raw_prompt": ["first"]}, {"raw_prompt": ["second"]}]
    for step, handled in enumerate([(True, False), (False, False), (False, True), (True, True)], start=1):
        trainer.global_steps = step
        trainer.custom_rollout_log_function = Mock(side_effect=handled)
        trainer._sample_replay = Mock(side_effect=[(put_rows("val", [f"{v}_0_0"], [v]), {}, 1) for v in (1, 2)])
        assert trainer._validate() == {"val/acc": 0.5}
    assert trainer._val_metrics_update.call_count == 4
    assert [len(call.args[0]) for call in logger.log_generations_to_swanlab.call_args_list] == [1, 2, 1]
    tables = [call.args[0]["val/generations"] for call in wandb.log.call_args_list]
    assert len(tables) == 3
    assert all(table.columns == tables[0].columns for table in tables)
    assert tables[-1].data == [
        [1, "2", "12", 2.0, None, None, None],
        [2, "2", "12", 2.0, "1", "11", 1.0],
        [3, "1", "11", 1.0, None, None, None],
    ]


def _colocated_manager(monkeypatch, *worker_outputs):
    manager = object.__new__(RewardLoopManager)
    manager.config = OmegaConf.create({"reward": {"reward_model": {"enable": True, "enable_resource_pool": False}}})
    manager.reward_model_manager = None
    manager.reward_manager_cls = SimpleNamespace(assemble_rm_scores=lambda data, scores: torch.tensor(scores)[:, None])
    manager.reward_loop_workers = [Mock() for _ in worker_outputs]
    for worker, outputs in zip(manager.reward_loop_workers, worker_outputs, strict=True):
        worker.compute_score_batch.remote.return_value = outputs
    monkeypatch.setattr("verl.experimental.reward_loop.reward_loop.ray", SimpleNamespace(get=lambda refs: refs))
    return manager


def test_colocated_reward_keys_exclude_padding_and_include_later_workers(monkeypatch):
    manager = _colocated_manager(
        monkeypatch,
        [{"reward_score": 1}, {"reward_score": 2, "reward_extra_info": {"text": ""}}],
        [
            {"reward_score": 3, "reward_extra_info": {"details": [4, 5], "acc": 0}},
            {"reward_score": 4, "reward_extra_info": {"padding_only": True}},
        ],
    )
    result = manager.compute_rm_score(DataProto.from_dict(tensors={"responses": torch.ones(3, 1)}))
    assert result.meta_info["reward_extra_keys"] == ["text", "details", "acc"]
    assert result.non_tensor_batch["text"].tolist() == [None, "", None]
    assert result.non_tensor_batch["details"].tolist() == [None, None, [4, 5]]
    assert result.non_tensor_batch["acc"].tolist() == [None, None, 0]
    assert result.batch["rm_scores"].flatten().tolist() == [1, 2, 3]


@pytest.mark.parametrize(
    "values",
    [([1], [2, 3]), (0, [1, 2]), ([], [1]), (None, [[1, 2]]), (np.ones((2, 1)), np.ones((2, 2)))],
)
def test_colocated_ragged_details_keep_one_object_per_row(monkeypatch, values):
    manager = _colocated_manager(
        monkeypatch, [{"reward_score": 1, "reward_extra_info": {"detail": value}} for value in values]
    )
    result = manager.compute_rm_score(DataProto.from_dict(tensors={"responses": torch.ones(2, 1)}))
    column = result.non_tensor_batch["detail"]
    assert column.shape == (2,) and column.dtype == object
    for actual, expected in zip(column, values, strict=True):
        np.testing.assert_equal(actual, expected)


def test_colocated_uniform_details_keep_numpy_shape_and_dtype(monkeypatch):
    manager = _colocated_manager(
        monkeypatch,
        [{"reward_score": 1, "reward_extra_info": {"count": i, "pair": [i, i + 1]}} for i in range(2)],
    )
    result = manager.compute_rm_score(DataProto.from_dict(tensors={"responses": torch.ones(2, 1)}))
    np.testing.assert_array_equal(result.non_tensor_batch["count"], np.array([0, 1]), strict=True)
    np.testing.assert_array_equal(result.non_tensor_batch["pair"], np.array([[0, 1], [1, 2]]), strict=True)


def test_hook_rejects_private_field_as_advantage_input():
    cfg = OmegaConf.create(
        {
            "trainer": {"custom_rollout_log_function": f"{__name__}.log_samples"},
            "algorithm": {"adv_extra_fields": [ROLLOUT_LOG_REWARD_FIELD]},
        }
    )
    with pytest.raises(ValueError, match="adv_extra_fields"):
        PPOTrainerSync(cfg)


@pytest.mark.parametrize("enabled", [False, True])
def test_colocated_reward_details_cannot_overwrite_training_fields(trainer, monkeypatch, enabled):
    keys = ["a_0_0", "b_0_0"]
    batch = put_rows("train", keys, [1, 2])
    tq.kv_batch_put(
        keys=keys,
        partition_id="train",
        fields=list_of_dict_to_tensordict([{"raw_prompt": ["one"]}, {"raw_prompt": ["two"]}]),
    )
    hook = Mock(return_value=False)
    trainer.custom_rollout_log_function = hook if enabled else None
    trainer.config.algorithm = {"adv_extra_fields": ["rollout_log_reward_info"]}
    trainer.reward_loop_manager = _colocated_manager(
        monkeypatch,
        [
            {"reward_score": 0.5, "reward_extra_info": {"rollout_log_reward_info": "A"}},
            {
                "reward_score": 0.25,
                "reward_extra_info": {"rollout_log_reward_info": "B", "rm_scores": "detail", "uid": "other"},
            },
        ],
    )
    trainer._compute_reward_colocate(batch)
    data = tq.kv_batch_get(
        keys=keys, partition_id="train", select_fields=["rm_scores", "uid", "rollout_log_reward_info"]
    )
    assert data["rm_scores"].sum(dim=1).tolist() == [0.5, 0.25]
    assert list(data["uid"]) == ["1", "2"]
    assert list(data["rollout_log_reward_info"]) == ["A", "B"]
    if enabled:
        batch.reorder([1, 0])
        trainer._log_rollout_data(batch, {}, None)
        assert hook.call_args.kwargs["reward_extra_infos"] == {
            "rollout_log_reward_info": ["B", "A"],
            "rm_scores": ["detail", None],
            "uid": ["other", None],
        }


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "existing,scored,expected",
    [
        ({0: 1, 1: 2}, {0: 8, 1: 9}, [8, 9]),  # complete scorer column takes precedence
        ({0: 1}, {0: 0, 1: 9}, [0, 9]),
        ({0: 1, 1: 2}, {0: None, 1: 9}, [1, 2]),
        ({0: 1, 1: 2}, {1: 9}, [1, 2]),
        ({0: 1}, {1: 9}, [1, 9]),
        ({1: 2}, {0: 8}, [8, 2]),
        ({1: 2}, {1: 9}, [None, 2]),
        ({}, {1: 9}, [None, 9]),
    ],
)
def test_colocated_advantage_field_ownership(trainer, monkeypatch, enabled, existing, scored, expected):
    keys = ["a_0_0", "b_0_0"]
    batch = put_rows("train", keys, [1, 2])
    rows = [
        {
            "raw_prompt": [str(i)],
            "response_mask": torch.ones(1),
            "rollout_log_probs": torch.zeros(1),
            "old_log_probs": torch.zeros(1),
            "ref_log_prob": torch.zeros(1),
        }
        for i in range(2)
    ]
    # A partial column cannot be constructed by a single rectangular batch put.
    for i, row in enumerate(rows):
        if i in existing:
            row["difficulty"] = existing[i]
        tq.kv_batch_put(keys=[keys[i]], partition_id="train", fields=list_of_dict_to_tensordict([row]))
    trainer.use_critic = False
    trainer.config.actor_rollout_ref.rollout.n = 1
    trainer.config.algorithm = {
        "adv_estimator": "test_field_owner",
        "adv_extra_fields": ["difficulty", "teacher_ids"],
        "gamma": 1.0,
        "lam": 1.0,
        "use_kl_in_reward": False,
    }
    hook = Mock(return_value=False)
    trainer.custom_rollout_log_function = hook if enabled else None
    outputs = []
    for i in range(2):
        details = {"teacher_ids": i + 4}
        if i in scored:
            details["difficulty"] = scored[i]
        outputs.append({"reward_score": 0.5 / (i + 1), "reward_extra_info": details})
    trainer.reward_loop_manager = _colocated_manager(monkeypatch, outputs)
    trainer._compute_reward_colocate(batch)
    batch.reorder([1, 0])

    def estimator(token_level_rewards, response_mask, config, index, *, non_tensor_batch):
        assert list(index) == ["2", "1"]
        assert non_tensor_batch["difficulty"].tolist() == expected[::-1]
        assert non_tensor_batch["teacher_ids"].tolist() == [5, 4]
        assert token_level_rewards.flatten().tolist() == [0.25, 0.5]
        return token_level_rewards, token_level_rewards

    monkeypatch.setitem(core_algos.ADV_ESTIMATOR_REGISTRY, "test_field_owner", estimator)
    trainer._compute_advantage(batch, {})
    if enabled:
        trainer._log_rollout_data(batch, {}, None)
        assert hook.call_args.kwargs["reward_extra_infos"] == {
            "difficulty": [scored.get(1), scored.get(0)],
            "teacher_ids": [5, 4],
        }


def test_colocated_complete_details_respect_training_columns(trainer, monkeypatch):
    keys = ["a_0_0", "b_0_0"]
    batch = put_rows("train", keys, [1, 2])
    tq.kv_batch_put(
        keys=keys,
        partition_id="train",
        fields=list_of_dict_to_tensordict(
            [{"raw_prompt": [str(i)], "feature": torch.tensor([i]), "source": i} for i in range(2)]
        ),
    )
    trainer.config.algorithm = {"adv_extra_fields": ["uid", "feature", "old_log_probs"]}
    hook = trainer.custom_rollout_log_function = Mock(return_value=True)
    details = {"uid": "other", "feature": 9, "source": 8, "old_log_probs": 7, "advantages": 6}
    trainer.reward_loop_manager = _colocated_manager(
        monkeypatch, [{"reward_score": 1.0, "reward_extra_info": details}] * 2
    )
    trainer._compute_reward_colocate(batch)
    data = tq.kv_batch_get(keys=keys, partition_id="train")
    assert list(data["uid"]) == ["1", "2"]
    assert list(data["source"]) == [0, 1]
    assert data["feature"].to_padded_tensor(0).flatten().tolist() == [0, 1]
    # These tensors are produced later in the step, after the reward model runs.
    assert "old_log_probs" not in data and "advantages" not in data
    trainer._log_rollout_data(batch, {}, None)
    assert hook.call_args.kwargs["reward_extra_infos"] == {k: [v, v] for k, v in details.items()}


def test_colocated_validation_does_not_require_training_advantage_fields(trainer, monkeypatch):
    keys = ["a_0_0", "b_0_0"]
    batch = put_rows("val", keys, [1, 2])
    tq.kv_batch_put(keys=keys, partition_id="val", fields=list_of_dict_to_tensordict([{"raw_prompt": []}] * 2))
    tq.kv_put(keys[0], "val", fields={"feature": torch.tensor([1])})
    trainer.config.algorithm.adv_extra_fields = ["feature"]
    trainer.val_dataloader = [{"raw_prompt": ["one", "two"]}]
    trainer._sample_replay = Mock(return_value=(batch, {}, 2))
    trainer.checkpoint_manager = None
    trainer.reward_loop_manager = _colocated_manager(
        monkeypatch, [{"reward_score": 0.5, "reward_extra_info": {"feature": 8}}, {"reward_score": 0.25}]
    )
    hook = trainer.custom_rollout_log_function = Mock(return_value=True)
    trainer._validate()
    assert hook.call_args.kwargs["reward_extra_infos"] == {"feature": [8, None]}
    assert trainer._val_metrics_update.call_args.args[2]["reward"] == [0.5, 0.25]


def test_colocated_hook_rejects_private_field_collision(trainer, monkeypatch):
    batch = put_rows("train", ["a_0_0"], [1])
    tq.kv_put("a_0_0", "train", fields={"raw_prompt": ["one"], ROLLOUT_LOG_REWARD_FIELD: "dataset"})
    trainer.custom_rollout_log_function = Mock()
    trainer.reward_loop_manager = _colocated_manager(monkeypatch, [{"reward_score": 0.5}])
    with pytest.raises(ValueError, match="reserved for sample logging"):
        trainer._compute_reward_colocate(batch)
    data = tq.kv_batch_get(batch.keys, "train", [ROLLOUT_LOG_REWARD_FIELD])
    assert list(data[ROLLOUT_LOG_REWARD_FIELD]) == ["dataset"]


@pytest.mark.parametrize("kind", ["linked", "linked_tensor", "tensor", "unfinalized"])
def test_colocated_partial_advantage_field_respects_producer(trainer, monkeypatch, kind):
    keys = ["a_0_0", "b_0_0"]
    batch = put_rows("train", keys, [1, 2])
    tq.kv_batch_put(keys=keys, partition_id="train", fields=list_of_dict_to_tensordict([{"raw_prompt": []}] * 2))
    trainer.config.algorithm = {"adv_extra_fields": ["difficulty"]}
    trainer.custom_rollout_log_function = None
    trainer.reward_loop_manager = _colocated_manager(
        monkeypatch, [{"reward_score": 1.0, "reward_extra_info": {"difficulty": i}} for i in (8, 9)]
    )
    if kind.startswith("linked"):
        value = torch.tensor([1]) if kind == "linked_tensor" else 1
        tq.kv_put(key="shared", partition_id=tq.PUBLIC_PARTITION, fields={"difficulty": value})
        tq.kv_link(keys[0], "train", "shared", "difficulty")
    elif kind == "tensor":
        tq.kv_put(key=keys[0], partition_id="train", fields={"difficulty": torch.tensor([1])})
    else:
        tq.kv_update(keys[0], "train", {"difficulty": 1}, merge_fn=lambda old, new: new, finalize=False)
    try:
        if kind == "linked":
            trainer._compute_reward_colocate(batch)
            assert list(tq.kv_batch_get(keys, "train", ["difficulty"])["difficulty"]) == [1, 9]
            assert tq.kv_describe(keys, "train")[keys[0]]["links"] == {"difficulty": "shared"}
        else:
            before = tq.kv_describe(keys, "train")
            with pytest.raises(ValueError, match=rf"{kind.removeprefix('linked_')}.*difficulty"):
                trainer._compute_reward_colocate(batch)
            assert tq.kv_describe(keys, "train") == before
    finally:
        if kind.startswith("linked"):
            tq.kv_clear(keys[0], "train", fields="difficulty")
            tq.kv_clear("shared", tq.PUBLIC_PARTITION)


def test_colocated_reward_columns_follow_reordered_trajectories(trainer, monkeypatch):
    hook = trainer.custom_rollout_log_function = Mock(return_value=True)
    keys = ["a_0_0", "b_0_0"]
    batch = put_rows("train", keys, [1, 2])
    tq.kv_batch_put(
        keys=keys,
        partition_id="train",
        fields=list_of_dict_to_tensordict(
            [
                {"raw_prompt": ["one"]},
                {"raw_prompt": ["two"]},
            ]
        ),
    )
    trainer.reward_loop_manager = _colocated_manager(
        monkeypatch,
        [
            {"reward_score": 0.5, "reward_extra_info": {"judge": "A", "early": 0, "steps": [1]}},
            {"reward_score": 0.25, "reward_extra_info": {"judge": "B", "late": False, "steps": [2, 3]}},
        ],
    )
    batch = trainer._compute_reward_colocate(batch)
    batch.reorder([1, 0])
    trainer._log_rollout_data(batch, {}, None)
    assert hook.call_args.kwargs["scores"] == [0.25, 0.5]
    assert hook.call_args.kwargs["reward_extra_infos"] == {
        "judge": ["B", "A"],
        "early": [None, 0],
        "late": [False, None],
        "steps": [[2, 3], [1]],
    }


def test_false_preserves_jsonl_and_true_suppresses_it(trainer, tmp_path):
    del trainer._dump_generations
    trainer._init_dump_executor()
    batch = put_rows("train", ["b_0_0", "a_0_0"], [2, 1])
    trainer.custom_rollout_log_function = Mock(side_effect=[False, True])
    try:
        trainer._log_rollout_data(batch, {}, str(tmp_path))
        trainer.global_steps += 1
        trainer._log_rollout_data(batch, {}, str(tmp_path))
    finally:
        trainer._shutdown_dump_executor()
    rows = [json.loads(line) for line in (tmp_path / "7.jsonl").read_text().splitlines()]
    assert [(r["uid"], r["input"], r["score"]) for r in rows] == [("a_0_0", "1", 1), ("b_0_0", "2", 2)]
    assert not (tmp_path / "8.jsonl").exists()


def test_validation_with_no_default_loggers_uses_existing_reads(trainer, monkeypatch):
    trainer.config.trainer.validation_data_dir = None
    trainer.config.trainer.log_val_generations = 0
    trainer.val_dataloader = [{"raw_prompt": ["prompt"]}]
    trainer._sample_replay = Mock(return_value=(put_rows("val", ["a_0_0"], [1]), {}, 1))
    fetch = Mock(wraps=tq.kv_batch_get)
    monkeypatch.setattr(tq, "kv_batch_get", fetch)
    hook = trainer.custom_rollout_log_function = Mock(wraps=load_rollout_log_function(f"{__name__}.log_samples"))
    trainer._validate()
    hook.assert_called_once()
    assert fetch.call_count == 2  # Existing reads: all text, then only final-session metadata.
    trainer._dump_generations.assert_not_called()
    trainer.validation_generations_logger.log.assert_not_called()
    trainer._val_metrics_update.assert_called_once()


def test_validation_clears_queue_before_propagating_hook_error(trainer):
    trainer.val_dataloader = [{"raw_prompt": ["prompt"]}]
    trainer._sample_replay = Mock(return_value=(put_rows("val", ["a_0_0"], [1]), {}, 1))
    trainer.custom_rollout_log_function = Mock(side_effect=RuntimeError("logger unavailable"))
    with pytest.raises(RuntimeError, match="logger unavailable"):
        trainer._validate()
    assert not tq.kv_list(partition_id="val").get("val")


def test_invalid_hook_result_does_not_silently_disable_logging(trainer):
    trainer.custom_rollout_log_function = Mock(return_value="yes")
    with pytest.raises(TypeError, match="True or False"):
        trainer._log_rollout_data(put_rows("train", ["a_0_0"], [1]), {}, "train")
