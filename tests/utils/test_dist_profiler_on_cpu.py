# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

from unittest.mock import patch

import pytest
from omegaconf import OmegaConf

from verl.utils.profiler.config import NsightToolConfig, ProfilerConfig
from verl.utils.profiler.profile import DistProfiler, build_rollout_dist_profiler


@pytest.mark.parametrize("selected", [True, False])
def test_init_uses_rank_selection_result(selected):
    config = ProfilerConfig(enable=True, tool=None, tool_config=None)
    with patch("verl.utils.profiler.profile.profile_rank_selected", return_value=selected) as select_rank:
        profiler = DistProfiler(rank=0, config=config)
    assert profiler.check_this_rank() is selected
    select_rank.assert_called_once_with(config, 0)


@pytest.mark.parametrize("as_omega", [False, True])
def test_constructor_tool_selection(as_omega):
    config = ProfilerConfig(
        tool="nsys",
        enable=True,
        ranks=[8],
        save_path="traces",
        tool_config={"nsys": {"_target_": "verl.utils.profiler.config.NsightToolConfig", "discrete": True}},
    )
    if as_omega:
        config = OmegaConf.create(config)
    with patch("verl.utils.profiler.nvtx_profile.NsightSystemsProfiler"):
        profiler = DistProfiler(8, config, supported_tools=("nsys",))
        override = NsightToolConfig(discrete=False)
        explicit = DistProfiler(8, config, tool_config=override, supported_tools=("nsys",))
        rejected = DistProfiler(8, config, tool_config=override, supported_tools=("torch",))
    assert profiler.tool_config.discrete
    assert isinstance(profiler.config, ProfilerConfig)
    assert rejected.config.ranks == []
    assert not rejected.check_enable()
    assert rejected.tool_config is None
    assert explicit.tool_config is override


@pytest.mark.parametrize("supported_tools, enabled", [(None, True), (["torch"], False), (["torch", None], True)])
def test_no_tool_respects_allowlist(supported_tools, enabled):
    config = ProfilerConfig(tool=None, enable=True, ranks=[0], finish_hook_cmd="echo done")
    profiler = DistProfiler(0, config, supported_tools=supported_tools)
    assert profiler.check_enable() is enabled
    assert profiler.tool_config is None
    with patch.object(profiler, "_run_finish_command") as command:
        profiler.run_finish_hook()
    assert command.called is enabled


def test_missing_backend_entry_is_unconfigured():
    config = ProfilerConfig(tool="custom", tool_config={"torch": {"contents": ["cpu"]}})
    assert DistProfiler(0, config).tool_config is None


class TestBuildRolloutDistProfiler:
    @patch("verl.utils.profiler.profile.DistProfiler")
    @patch("verl.utils.profiler.profile.rollout_replica_ranks", return_value=[1])
    def test_mapped_ranks_are_used_without_mutating_source_config(self, rank_mapper, profiler):
        config = ProfilerConfig(tool="torch", ranks=[8])
        result = build_rollout_dist_profiler(1, 8, config=config, supported_tools=["torch"])

        rank_mapper.assert_called_once_with([8], 8)
        mapped_config = profiler.call_args.kwargs["config"]
        assert mapped_config.ranks == [1]
        assert config.ranks == [8]
        assert mapped_config is not config
        profiler.assert_called_once()
        assert profiler.call_args.kwargs["rank"] == 1
        assert profiler.call_args.kwargs["supported_tools"] == ["torch"]
        assert result is profiler.return_value

    @pytest.mark.parametrize(
        "config, rank",
        [(ProfilerConfig(all_ranks=True, ranks=[0]), 2), (ProfilerConfig(ranks=[]), 0)],
        ids=["all-ranks", "empty-ranks"],
    )
    @patch("verl.utils.profiler.profile.DistProfiler")
    @patch("verl.utils.profiler.profile.rollout_replica_ranks", return_value=[])
    def test_rank_selection_config_is_preserved(self, rank_mapper, profiler, config, rank):
        build_rollout_dist_profiler(rank, 1, config=config)
        passed_config = profiler.call_args.kwargs["config"]
        assert passed_config.all_ranks == config.all_ranks
        assert passed_config.ranks == config.ranks
        profiler.assert_called_once()
        assert profiler.call_args.kwargs["rank"] == rank
