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

from verl.utils.tensor.torch_dtypes import PrecisionType


def test_supported_types_returns_registered_precisions():
    assert PrecisionType.supported_types() == ["16", "32", "64", "bf16", "mixed"]


def test_supported_type_checks_precision_values():
    assert PrecisionType.supported_type("16") is True
    assert PrecisionType.supported_type(32) is True
    assert PrecisionType.supported_type("bf16") is True
    assert PrecisionType.supported_type("fp16") is False
    assert PrecisionType.supported_type("unknown") is False
