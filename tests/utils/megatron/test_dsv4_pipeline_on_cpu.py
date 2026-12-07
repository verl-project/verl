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
from types import SimpleNamespace

import pytest

from verl.workers.engine.megatron.utils.dsv4_pipeline import dsv4_logical_layers_per_stage


def test_even_split_kept_when_hash_layers_fit_on_first_stage():
    # DeepSeek-V4-Flash: 43 layers over PP8 -> 6,6,6,5,5,5,5,5; the 3 hash layers fit on stage 0.
    assert dsv4_logical_layers_per_stage(43, 8, 3) is None
    assert dsv4_logical_layers_per_stage(6, 1, 3) is None


def test_first_stage_grows_to_hold_all_hash_layers():
    counts = dsv4_logical_layers_per_stage(16, 8, 3)
    assert counts[0] == 3 and sum(counts) == 16 and min(counts[1:]) >= 1
    assert counts == [3, 2, 2, 2, 2, 2, 2, 1]
    counts = dsv4_logical_layers_per_stage(6, 2, 4)
    assert counts == [4, 2]


def test_impossible_split_raises():
    with pytest.raises(ValueError, match="hash MoE layers"):
        dsv4_logical_layers_per_stage(8, 8, 3)


@pytest.fixture
def apply_layout():
    bridge = pytest.importorskip("megatron.bridge.models.deepseek.deepseek_v4_bridge")
    if not hasattr(bridge, "set_deepseek_v4_pipeline_model_parallel_layout"):
        pytest.skip("Requires the Bridge DeepSeek-V4 hybrid layout helper")
    from verl.workers.engine.megatron.transformer_impl import MegatronEngine

    engine = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v4")))

    def apply(blocks, pp=2, **overrides):
        provider = SimpleNamespace(
            num_layers=2 * blocks,
            hybrid_layer_pattern="WE" * blocks,
            moe_num_hash_layers=3,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            pipeline_model_parallel_layout=None,
        )
        overrides["pipeline_model_parallel_size"] = pp
        MegatronEngine._maybe_set_dsv4_hybrid_pipeline_layout(engine, provider, overrides)
        return overrides

    return apply


@pytest.mark.parametrize("layer_override", [{}, {"num_layers": 12}])
def test_layout_uses_shorter_pattern_and_hash_override(apply_layout, layer_override):
    pattern = "WECEHE" * 2
    result = apply_layout(16, hybrid_layer_pattern=pattern, moe_num_hash_layers=4, **layer_override)
    assert result["num_layers"] == 12
    assert result["hybrid_layer_pattern"] == pattern[:8] + "|" + pattern[8:]
    assert [stage.count("decoder") for stage in result["pipeline_model_parallel_layout"]] == [8, 4]


@pytest.mark.parametrize(
    ("blocks", "overrides", "expected"), [(8, {"moe_num_hash_layers": 0}, [1] * 8), (43, {}, [6, 6, 6, 5, 5, 5, 5, 5])]
)
def test_full_and_zero_hash_layouts(apply_layout, blocks, overrides, expected):
    result = apply_layout(blocks, pp=8, **overrides)
    assert [stage.count("decoder") for stage in result["pipeline_model_parallel_layout"]] == [2 * n for n in expected]


@pytest.mark.parametrize("field", ["num_layers_in_first_pipeline_stage", "num_layers_in_last_pipeline_stage"])
def test_explicit_stage_size_retains_marker_free_allocation(apply_layout, field):
    result = apply_layout(43, pp=8, **{field: 16})
    assert result == {field: 16, "pipeline_model_parallel_size": 8}


def test_preserves_user_stage_boundaries_and_mtp_suffix(apply_layout):
    pattern = "WECEHEWE|CEHE/WE"
    result = apply_layout(6, hybrid_layer_pattern=pattern, mtp_num_layers=1)
    assert result["hybrid_layer_pattern"] == pattern
    first, last = result["pipeline_model_parallel_layout"]
    assert [first.count("decoder"), last.count("decoder")] == [8, 4]
    assert last[-2:] == ["mtp", "loss"]


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"num_layers": 8, "hybrid_layer_pattern": "WE" * 6}, "num_layers"),
        ({"hybrid_layer_pattern": "WEW|ECEHEWE"}, "attention/MoE pairs"),
        ({"hybrid_layer_pattern": "WE|CEHEWECEHE"}, "hash MoE layers"),
    ],
)
def test_rejects_inconsistent_layout_overrides(apply_layout, overrides, error):
    with pytest.raises(ValueError, match=error):
        apply_layout(6, **overrides)
