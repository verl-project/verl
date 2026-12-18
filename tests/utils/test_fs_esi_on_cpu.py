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

import time

from verl.utils.misc.fs import should_save_ckpt_esi


def _set_aws_expiry(monkeypatch, expires_in_seconds):
    monkeypatch.delenv("MLP_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP", raising=False)
    monkeypatch.setenv(
        "SAGEMAKER_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP",
        str(int(time.time() + expires_in_seconds)),
    )


def test_aws_expired_capacity_block_does_not_save(monkeypatch):
    _set_aws_expiry(monkeypatch, expires_in_seconds=-600)
    assert should_save_ckpt_esi(30) is False


def test_aws_zero_step_duration_does_not_save(monkeypatch):
    _set_aws_expiry(monkeypatch, expires_in_seconds=10)
    assert should_save_ckpt_esi(0) is False


def test_aws_saves_only_within_remaining_budget(monkeypatch):
    _set_aws_expiry(monkeypatch, expires_in_seconds=10)
    assert should_save_ckpt_esi(30, save_ckpt_duration=60) is True

    _set_aws_expiry(monkeypatch, expires_in_seconds=1000)
    assert should_save_ckpt_esi(30, save_ckpt_duration=60) is False
