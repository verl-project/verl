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

"""Validate SFT trainer frequency configs against real Hydra defaults."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from verl.trainer.utils.config import validate_sft_config

REPO_ROOT = Path(__file__).resolve().parents[2]
VAL_FILE = "/data/val.parquet"


def make_config(overrides=None):
    config_dir = REPO_ROOT / "verl" / "trainer" / "config"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        return compose(config_name="sft_trainer_engine", overrides=overrides or [])


def test_shipped_defaults_pass_validation():
    # save_freq=-1, test_freq=-1, val_files=null: validation fully disabled.
    validate_sft_config(make_config())


def test_periodic_validation_with_val_files_is_accepted():
    validate_sft_config(make_config(["trainer.test_freq=10", f"data.val_files={VAL_FILE}"]))


def test_val_files_with_validation_disabled_is_accepted():
    # Validation data present while periodic validation is disabled: only the
    # final-step validation runs. This is a legal configuration, not a B-1 case.
    validate_sft_config(make_config([f"data.val_files={VAL_FILE}"]))


def test_after_each_epoch_with_val_files_is_accepted():
    validate_sft_config(make_config(["trainer.test_freq=after_each_epoch", f"data.val_files={VAL_FILE}"]))


def test_periodic_validation_without_val_files_is_rejected():
    # data.val_files keeps its shipped default (null): the crash combination
    # where fit() would iterate over a None val_dataloader mid-run.
    config = make_config(["trainer.test_freq=10"])
    with pytest.raises(ValueError, match="data.val_files is not configured"):
        validate_sft_config(config)


def test_after_each_epoch_without_val_files_is_rejected():
    config = make_config(["trainer.test_freq=after_each_epoch"])
    with pytest.raises(ValueError, match="data.val_files is not configured"):
        validate_sft_config(config)


def test_empty_val_files_with_periodic_validation_is_rejected():
    config = make_config(["trainer.test_freq=10", "data.val_files=[]"])
    with pytest.raises(ValueError, match="data.val_files is not configured"):
        validate_sft_config(config)


def test_zero_save_freq_is_rejected():
    config = make_config(["trainer.save_freq=0"])
    with pytest.raises(ValueError, match="positive step interval"):
        validate_sft_config(config)


def test_zero_test_freq_is_rejected_even_with_val_files():
    # fit() computes `global_step % test_freq` unconditionally, so 0 must be
    # rejected regardless of validation data.
    config = make_config(["trainer.test_freq=0", f"data.val_files={VAL_FILE}"])
    with pytest.raises(ValueError, match="positive step interval"):
        validate_sft_config(config)
