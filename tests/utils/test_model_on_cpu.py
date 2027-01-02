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

from types import SimpleNamespace  # Or use a mock object library

import pytest
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText

from verl.utils.tensor.model import get_hf_auto_model_class, update_model_config


# Parametrize with different override scenarios
@pytest.mark.parametrize(
    "override_kwargs",
    [
        {"param_a": 5, "new_param": "plain_added"},
        {"param_a": 2, "nested_params": {"sub_param_x": "updated_x", "sub_param_z": True}},
    ],
)
def test_update_model_config(override_kwargs):
    """
    Tests that update_model_config correctly updates attributes,
    handling both plain and nested overrides via parametrization.
    """
    # Create a fresh mock config object for each test case
    mock_config = SimpleNamespace(
        param_a=1, nested_params=SimpleNamespace(sub_param_x="original_x", sub_param_y=100), other_param="keep_me"
    )
    # Apply the updates using the parametrized override_kwargs
    update_model_config(mock_config, override_kwargs)

    # Assertions to check if the config was updated correctly
    if "nested_params" in override_kwargs:  # Case 2: Nested override
        override_nested = override_kwargs["nested_params"]
        assert mock_config.nested_params.sub_param_x == override_nested["sub_param_x"], "Nested sub_param_x mismatch"
        assert mock_config.nested_params.sub_param_y == 100, "Nested sub_param_y should be unchanged"
        assert hasattr(mock_config.nested_params, "sub_param_z"), "Expected nested sub_param_z to be added"
        assert mock_config.nested_params.sub_param_z == override_nested["sub_param_z"], "Value of sub_param_z mismatch"
    else:  # Case 1: Plain override (nested params untouched)
        assert mock_config.nested_params.sub_param_x == "original_x", "Nested sub_param_x should be unchanged"
        assert mock_config.nested_params.sub_param_y == 100, "Nested sub_param_y should be unchanged"
        assert not hasattr(mock_config.nested_params, "sub_param_z"), "Nested sub_param_z should not exist"


def test_update_model_config_merges_nested_dicts_and_initializes_none_fields():
    """Dict-valued config fields merge recursively while None/missing fields accept new dicts."""
    config = SimpleNamespace(
        rope_scaling={"type": "linear", "factor": 2.0, "nested": {"keep": 1, "replace": "old"}},
        quantization_config=None,
        text_config=SimpleNamespace(ops={"attention": "eager", "norm": "eager"}),
    )
    override = {
        "rope_scaling": {"factor": 4.0, "nested": {"replace": "new", "added": 2}},
        "quantization_config": {"load_in_4bit": True, "bnb": {"compute_dtype": "bf16"}},
        "new_dict_field": {"enabled": True},
        "text_config": {"ops": {"attention": "fused", "rope": "fused"}},
    }

    update_model_config(config, override)

    assert config.rope_scaling == {
        "type": "linear",
        "factor": 4.0,
        "nested": {"keep": 1, "replace": "new", "added": 2},
    }
    assert config.quantization_config == {"load_in_4bit": True, "bnb": {"compute_dtype": "bf16"}}
    assert config.new_dict_field == {"enabled": True}
    assert config.text_config.ops == {"attention": "fused", "norm": "eager", "rope": "fused"}

    # Newly attached dicts must not alias the caller's override dictionary.
    config.quantization_config["bnb"]["compute_dtype"] = "fp16"
    assert override["quantization_config"]["bnb"]["compute_dtype"] == "bf16"


def test_update_model_config_replaces_dict_value_with_scalar_or_dict():
    """Replacing a dict entry with a scalar (or vice versa) inside a dict config works cleanly."""
    config = SimpleNamespace(options={"a": {"inner": 1}, "b": "scalar"})
    update_model_config(config, {"options": {"a": None, "b": {"nested": 42}}})
    assert config.options == {"a": None, "b": {"nested": 42}}


def test_get_hf_auto_model_class_handles_none_auto_map_list_entries_and_exact_match():
    """get_hf_auto_model_class must tolerate auto_map=None, empty architectures, list auto_map, and exact class names."""
    cfg_none_auto_map = SimpleNamespace(auto_map=None, architectures=["CustomForCausalLM"])
    assert get_hf_auto_model_class(cfg_none_auto_map) is AutoModelForCausalLM

    cfg_empty_arch = SimpleNamespace(auto_map={"AutoModelForCausalLM": "modeling_x.X"}, architectures=[])
    assert get_hf_auto_model_class(cfg_empty_arch) is AutoModel

    cfg_none_arch = SimpleNamespace(auto_map=None, architectures=None)
    assert get_hf_auto_model_class(cfg_none_arch) is AutoModel

    # Substring match on a string auto_map entry must NOT falsely trigger remote-code dispatch.
    cfg_substring = SimpleNamespace(
        auto_map={"AutoModelForTokenClassification": "modeling_custom.CustomForTokenClassification"},
        architectures=["ForToken"],
    )
    assert get_hf_auto_model_class(cfg_substring) is AutoModel

    # Exact match (string, repo-prefixed string, or [local_cls, None] list) must select the mapped AutoModel class.
    cfg_exact_str = SimpleNamespace(
        auto_map={"AutoModelForCausalLM": "org/repo--modeling_custom.CustomTextGen"},
        architectures=["CustomTextGen"],
    )
    assert get_hf_auto_model_class(cfg_exact_str) is AutoModelForCausalLM

    cfg_exact_list = SimpleNamespace(
        auto_map={
            "AutoModelForImageTextToText": ["modeling_vlm.CustomVLMForConditionalGeneration", None],
        },
        architectures=["CustomVLMForConditionalGeneration"],
    )
    assert get_hf_auto_model_class(cfg_exact_list) is AutoModelForImageTextToText
