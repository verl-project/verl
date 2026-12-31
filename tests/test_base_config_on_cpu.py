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

from dataclasses import FrozenInstanceError, dataclass

import pytest

from verl.base_config import BaseConfig
from verl.workers.config.distillation import DistillationLossConfig
from verl.workers.config.reward import RewardConfig


@pytest.fixture
def base_config_mock():
    """Fixture to create a mock BaseConfig instance with test attributes."""
    mock_config = BaseConfig()
    mock_config.test_attr = "test_value"
    return mock_config


def test_getitem_success(base_config_mock):
    """Test __getitem__ with existing attribute (happy path)."""
    assert base_config_mock["test_attr"] == "test_value"


def test_getitem_nonexistent_attribute(base_config_mock):
    """Test __getitem__ with non-existent attribute (exception path 1)."""
    with pytest.raises(AttributeError):
        _ = base_config_mock["nonexistent_attr"]


def test_getitem_invalid_key_type(base_config_mock):
    """Test __getitem__ with invalid key type (exception path 2)."""
    with pytest.raises(TypeError):
        _ = base_config_mock[123]  # type: ignore


def test_subclass_mutable_fields_are_isolated():
    """Each BaseConfig subclass must own an independent _mutable_fields set."""

    class InheritedConfig(BaseConfig):
        pass

    class AliasedConfig(BaseConfig):
        _mutable_fields = BaseConfig._mutable_fields

    class ParentMutableConfig(BaseConfig):
        _mutable_fields = {"alpha"}

    class ChildInheritedConfig(ParentMutableConfig):
        pass

    try:
        assert BaseConfig._mutable_fields == set()
        assert InheritedConfig._mutable_fields is not BaseConfig._mutable_fields
        assert AliasedConfig._mutable_fields is not BaseConfig._mutable_fields
        assert RewardConfig._mutable_fields is not BaseConfig._mutable_fields
        assert ChildInheritedConfig._mutable_fields is not ParentMutableConfig._mutable_fields

        InheritedConfig._mutable_fields.add("leaked_field")
        AliasedConfig._mutable_fields.add("aliased_leak")
        ChildInheritedConfig._mutable_fields.add("child_leak")

        assert "leaked_field" not in BaseConfig._mutable_fields
        assert "aliased_leak" not in BaseConfig._mutable_fields
        assert "aliased_leak" not in RewardConfig._mutable_fields
        assert "child_leak" not in ParentMutableConfig._mutable_fields
    finally:
        BaseConfig._mutable_fields.discard("leaked_field")
        BaseConfig._mutable_fields.discard("aliased_leak")
        ParentMutableConfig._mutable_fields.discard("child_leak")


def test_distillation_loss_config_does_not_pollute_base_mutable_fields():
    """Instantiating DistillationLossConfig must not unfreeze fields on unrelated BaseConfig subclasses."""

    @dataclass
    class UnrelatedConfig(BaseConfig):
        loss_settings: str = "initial"

    try:
        distill_cfg = DistillationLossConfig()
        assert "loss_settings" in DistillationLossConfig._mutable_fields
        assert "loss_settings" not in BaseConfig._mutable_fields
        assert "loss_settings" not in RewardConfig._mutable_fields

        # DistillationLossConfig.loss_settings remains mutable at runtime.
        updated_settings = distill_cfg.loss_settings
        distill_cfg.loss_settings = updated_settings

        # Unrelated BaseConfig subclasses must keep loss_settings frozen.
        unrelated = UnrelatedConfig(loss_settings="initial")
        with pytest.raises(FrozenInstanceError):
            unrelated.loss_settings = "mutated"
    finally:
        BaseConfig._mutable_fields.discard("loss_settings")
