# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

import json
import sys
import types
from unittest.mock import MagicMock, call, patch

from verl.utils.logger.tracking import (
    DapoFilteredRewardTableLogger,
    FileLogger,
    Tracking,
    ValidationGenerationsLogger,
)


def test_tracking_finish_finalizes_wandb_once():
    tracking = Tracking.__new__(Tracking)
    tracking.logger = {"wandb": MagicMock()}
    tracking._finished = False

    tracking.finish(exit_code=1)
    tracking.finish(exit_code=0)

    tracking.logger["wandb"].finish.assert_called_once_with(exit_code=1)


def test_tracking_finish_finalizes_mlflow_once():
    tracking = Tracking.__new__(Tracking)
    tracking.logger = {"mlflow": MagicMock()}
    tracking._finished = False

    tracking.finish()
    tracking.finish()

    tracking.logger["mlflow"].finish.assert_called_once()


def test_dapo_filtered_reward_table_logs_incremental_rows():
    mock_wandb = MagicMock()
    mock_wandb.run = object()
    mock_wandb.__version__ = "0.20.0"
    table = mock_wandb.Table.return_value
    logger = DapoFilteredRewardTableLogger()

    with patch.dict(sys.modules, {"wandb": mock_wandb}):
        logger.log(["wandb"], {1.0: 2, 0.0: 3}, step=7)
        logger.log(["wandb"], {0.0: 4}, step=8)

    mock_wandb.Table.assert_called_once_with(columns=["step", "reward_counts"], log_mode="INCREMENTAL")
    assert table.add_data.call_args_list == [call(7, "0:3, 1:2"), call(8, "0:4")]
    assert mock_wandb.log.call_args_list == [
        call({"training/filter_groups/filtered_reward_counts": table}, step=7),
        call({"training/filter_groups/filtered_reward_counts": table}, step=8),
    ]


def test_dapo_filtered_reward_table_falls_back_to_full_history():
    mock_wandb = MagicMock()
    mock_wandb.run = object()
    mock_wandb.__version__ = "0.19.11"
    first_table, second_table = MagicMock(), MagicMock()
    mock_wandb.Table.side_effect = [first_table, second_table]
    logger = DapoFilteredRewardTableLogger()

    with patch.dict(sys.modules, {"wandb": mock_wandb}):
        logger.log(["wandb"], {1.0: 2, 0.0: 3}, step=7)
        logger.log(["wandb"], {0.0: 4}, step=8)

    assert mock_wandb.Table.call_args_list == [
        call(columns=["step", "reward_counts"], data=[[7, "0:3, 1:2"]]),
        call(columns=["step", "reward_counts"], data=[[7, "0:3, 1:2"], [8, "0:4"]]),
    ]
    assert mock_wandb.log.call_args_list == [
        call({"training/filter_groups/filtered_reward_counts": first_table}, step=7),
        call({"training/filter_groups/filtered_reward_counts": second_table}, step=8),
    ]


def test_validation_generations_logger_logs_trackio_traces():
    mock_trackio = MagicMock()
    mock_trackio.context_vars = types.SimpleNamespace(current_run=MagicMock())
    mock_trackio.context_vars.current_run.get.return_value = None
    mock_trackio.Trace.side_effect = lambda messages, metadata=None: {
        "_type": "trackio.trace",
        "messages": messages,
        "metadata": metadata or {},
    }

    with patch.dict(sys.modules, {"trackio": mock_trackio}):
        ValidationGenerationsLogger().log(
            ["trackio"],
            samples=[["question", "answer", 0.5]],
            step=7,
        )

    mock_trackio.Trace.assert_called_once()
    trace_kwargs = mock_trackio.Trace.call_args.kwargs
    assert trace_kwargs["messages"] == [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]
    assert trace_kwargs["metadata"]["source"] == "validation_generations"
    assert trace_kwargs["metadata"]["score"] == 0.5
    mock_trackio.log.assert_called_once()
    assert mock_trackio.log.call_args.kwargs["step"] == 7


def test_file_logger_appends_across_resume_and_preserves_rolled_back_steps(tmp_path, monkeypatch):
    log_path = tmp_path / "logs" / "metrics.jsonl"
    monkeypatch.setenv("VERL_FILE_LOGGER_PATH", str(log_path))

    trial1 = Tracking("proj", "exp", default_backend=["file"], config={"trainer": {"resume_mode": "auto"}})
    trial1.log({"actor/loss": 1.0}, step=1)
    trial1.log({"actor/loss": 0.8}, step=2)
    trial1.log({"actor/loss": 9.9}, step=3)  # pre-crash step later rolled back to checkpoint step 2
    trial1.finish()

    trial2 = Tracking("proj", "exp", default_backend=["file"], config={"trainer": {"resume_mode": "auto"}})
    trial2.log({"actor/loss": 0.7}, step=3)
    trial2.log({"actor/loss": 0.6}, step=4)
    trial2.finish()

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {"step": 1, "data": {"actor/loss": 1.0}},
        {"step": 2, "data": {"actor/loss": 0.8}},
        {"step": 3, "data": {"actor/loss": 9.9}},
        {"step": 3, "data": {"actor/loss": 0.7}},
        {"step": 4, "data": {"actor/loss": 0.6}},
    ]


def test_file_logger_repairs_unterminated_crash_tail_without_deleting_bytes(tmp_path, monkeypatch):
    log_path = tmp_path / "metrics.jsonl"
    raw_prefix = b'{"step":1,"data":{"loss":1.0}}\n{"step":2,"data":{"loss":0.'
    log_path.write_bytes(raw_prefix)
    monkeypatch.setenv("VERL_FILE_LOGGER_PATH", str(log_path))

    resumed = FileLogger("proj", "exp", config={"trainer": {"resume_mode": "resume_path"}})
    resumed.log({"loss": 0.5}, step=2)
    resumed.finish()

    raw_after = log_path.read_bytes()
    assert raw_after.startswith(raw_prefix + b"\n")
    lines = raw_after.decode("utf-8").splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0]) == {"step": 1, "data": {"loss": 1.0}}
    assert lines[1] == '{"step":2,"data":{"loss":0.'
    assert json.loads(lines[2]) == {"step": 2, "data": {"loss": 0.5}}


def test_file_logger_archives_existing_file_when_resume_disabled(tmp_path, monkeypatch):
    monkeypatch.delenv("VERL_FILE_LOGGER_PATH", raising=False)
    monkeypatch.setenv("VERL_FILE_LOGGER_ROOT", str(tmp_path))

    run1 = Tracking("proj", "exp", default_backend=["file"], config={"trainer": {"resume_mode": "disable"}})
    run1.log({"loss": 1.0}, step=1)
    run1.finish()

    run2 = Tracking("proj", "exp", default_backend=["file"], config={"trainer": {"resume_mode": "disable"}})
    run2.log({"loss": 2.0}, step=1)
    run2.finish()

    run3 = Tracking("proj", "exp", default_backend=["file"], config={"trainer": {"resume_mode": "disable"}})
    run3.log({"loss": 3.0}, step=1)
    run3.finish()

    proj_dir = tmp_path / "proj"
    active_jsonl = [p for p in proj_dir.iterdir() if p.name.endswith(".jsonl")]
    backups = sorted(p for p in proj_dir.iterdir() if ".jsonl.bak." in p.name)

    assert [p.name for p in active_jsonl] == ["exp.jsonl"]
    assert len(backups) == 2
    assert all(not p.name.endswith(".jsonl") for p in backups)
    assert [json.loads(line) for line in (proj_dir / "exp.jsonl").read_text(encoding="utf-8").splitlines()] == [
        {"step": 1, "data": {"loss": 3.0}}
    ]
    archived_payloads = [[json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()] for p in backups]
    assert sorted(rows[0]["data"]["loss"] for rows in archived_payloads) == [1.0, 2.0]


def test_file_logger_relative_path_and_object_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VERL_FILE_LOGGER_PATH", "metrics.jsonl")

    first = FileLogger("proj", "exp")
    first.log({"reward": 0.25}, step=1)
    first.finish()

    cfg = types.SimpleNamespace(trainer=types.SimpleNamespace(resume_mode="disable"))
    second = FileLogger("proj", "exp", config=cfg)
    second.log({"reward": 0.75}, step=1)
    second.finish()

    assert [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()] == [
        {"step": 1, "data": {"reward": 0.75}}
    ]
    backups = list(tmp_path.glob("metrics.jsonl.bak.*"))
    assert len(backups) == 1
    assert [json.loads(line) for line in backups[0].read_text(encoding="utf-8").splitlines()] == [
        {"step": 1, "data": {"reward": 0.25}}
    ]
