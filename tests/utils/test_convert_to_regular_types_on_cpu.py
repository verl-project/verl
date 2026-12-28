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

import json
from dataclasses import dataclass
from enum import Enum

from omegaconf import MISSING, DictConfig, ListConfig, OmegaConf

from verl.utils.misc.py_functional import convert_to_regular_types


def _assert_plain_python(obj) -> None:
    """Assert that no OmegaConf DictConfig or ListConfig objects remain."""
    assert not isinstance(obj, DictConfig | ListConfig), f"Unexpected OmegaConf object: {type(obj).__name__}"
    if isinstance(obj, dict):
        for value in obj.values():
            _assert_plain_python(value)
    elif isinstance(obj, list):
        for item in obj:
            _assert_plain_python(item)


def test_list_config_converts_nested_dict_and_list_configs():
    """Verify ListConfig recursively converts nested DictConfig and ListConfig items."""
    cfg = OmegaConf.create([{"a": 1, "nested": [{"b": 2}]}, [3, 4], "leaf"])
    result = convert_to_regular_types(cfg)

    _assert_plain_python(result)
    assert result == [{"a": 1, "nested": [{"b": 2}]}, [3, 4], "leaf"]
    assert json.loads(json.dumps(result)) == result


def test_dict_config_with_nested_list_of_dicts():
    """Verify DictConfig containing a ListConfig of DictConfigs converts every level."""
    cfg = OmegaConf.create(
        {
            "target_modules": ["q_proj", "k_proj"],
            "layers": [{"name": "attn", "dims": [64, 128]}],
        }
    )
    result = convert_to_regular_types(cfg)

    _assert_plain_python(result)
    assert result == {
        "target_modules": ["q_proj", "k_proj"],
        "layers": [{"name": "attn", "dims": [64, 128]}],
    }
    assert json.loads(json.dumps(result)) == result


def test_resolves_interpolations_inside_nested_list_config():
    """Verify OmegaConf interpolations inside ListConfig items are resolved."""
    cfg = OmegaConf.create({"base": 7, "items": [{"val": "${base}"}, ["${base}"]]})

    full_result = convert_to_regular_types(cfg)
    _assert_plain_python(full_result)
    assert full_result == {"base": 7, "items": [{"val": 7}, [7]]}

    child_result = convert_to_regular_types(cfg["items"])
    _assert_plain_python(child_result)
    assert child_result == [{"val": 7}, [7]]


def test_none_valued_omegaconf_containers_convert_to_none():
    """Verify DictConfig(None) and ListConfig(None) convert cleanly to None."""
    assert convert_to_regular_types(DictConfig(None)) is None
    assert convert_to_regular_types(ListConfig(None)) is None


def test_plain_containers_holding_nested_omegaconf_objects():
    """Verify plain Python dict/list/tuple containers recurse into OmegaConf children."""
    nested = {
        "tuple_val": (OmegaConf.create([{"k": [1, 2]}]),),
        "list_val": [OmegaConf.create({"x": [{"y": 3}]})],
    }
    result = convert_to_regular_types(nested)

    _assert_plain_python(result)
    assert result == {
        "tuple_val": [[{"k": [1, 2]}]],
        "list_val": [{"x": [{"y": 3}]}],
    }


def test_allow_objects_omegaconf_with_embedded_containers():
    """Verify allow_objects OmegaConf containers recursively convert embedded tuples and configs."""
    inner = OmegaConf.create({"x": [1, 2]})
    outer = OmegaConf.create({"holder": (inner,)}, flags={"allow_objects": True})
    result = convert_to_regular_types(outer)

    _assert_plain_python(result)
    assert result == {"holder": [{"x": [1, 2]}]}


def test_missing_structured_empty_and_primitives():
    """Verify MISSING values, structured configs, empty containers, and primitives."""

    class Mode(Enum):
        FAST = "fast"

    @dataclass
    class SampleCfg:
        steps: int = 4
        mode: Mode = Mode.FAST

    assert convert_to_regular_types(OmegaConf.create({"a": 1, "b": MISSING})) == {"a": 1, "b": "???"}
    assert convert_to_regular_types(OmegaConf.structured(SampleCfg())) == {"steps": 4, "mode": Mode.FAST}
    assert convert_to_regular_types(OmegaConf.create([])) == []
    assert convert_to_regular_types(OmegaConf.create({})) == {}
    assert convert_to_regular_types(None) is None
    assert convert_to_regular_types("all-linear") == "all-linear"
    assert convert_to_regular_types(42) == 42
