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

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from verl.model_merger.base_model_merger import generate_config_from_args, parse_args
from verl.workers.engine.megatron.models import bridge_checkpoint
from verl.workers.engine.megatron.models.bridge_checkpoint import (
    OptimizerCheckpointSpec,
    _filter_model_space_master_only,
    inspect_optimizer_dist_checkpoint,
    resolve_optimizer_conversion_parallelism,
)


def test_default_hf_model_config_path_falls_back_to_base_model_path(tmp_path: Path):
    ckpt_dir = tmp_path / "actor"
    ckpt_dir.mkdir()
    base_dir = tmp_path / "base_hf"
    base_dir.mkdir()

    args = parse_args(
        [
            "merge",
            "--backend",
            "megatron",
            "--dtype",
            "fp32",
            "--local_dir",
            str(ckpt_dir),
            "--base_model_path",
            str(base_dir),
            "--target_dir",
            str(tmp_path / "out"),
        ]
    )
    cfg = generate_config_from_args(args)
    assert cfg.hf_model_config_path == str(base_dir)


def test_inspect_optimizer_dist_checkpoint_variants(monkeypatch, tmp_path: Path):
    optim_dir = tmp_path / "optimizer" / "dist_ckpt"
    optim_dir.mkdir(parents=True)
    (optim_dir / ".metadata").write_text("stub", encoding="utf-8")
    (tmp_path / "transformer_config.json").write_text(
        json.dumps(
            {
                "tensor_model_parallel_size": 2,
                "pipeline_model_parallel_size": 2,
                "expert_model_parallel_size": 4,
                "expert_tensor_parallel_size": 1,
                "sequence_parallel": True,
                "bf16": True,
                "fp16": False,
            }
        ),
        encoding="utf-8",
    )

    fake_dc = SimpleNamespace(
        load_common_state_dict=lambda _p: {
            "optimizer": {0: {"param_state_sharding_type": "dp_reshardable"}},
        },
        load_content_metadata=lambda **_kw: {"distrib_optim_sharding_type": "dp_reshardable"},
        load_tensors_metadata=lambda _p: {},
    )
    monkeypatch.setattr("megatron.core.dist_checkpointing", fake_dc)

    spec_dp = inspect_optimizer_dist_checkpoint(tmp_path)
    assert spec_dp.use_distributed_optimizer is True
    assert spec_dp.sharding_type == "dp_reshardable"
    assert spec_dp.transformer_config["tensor_model_parallel_size"] == 2

    # Float16OptimizerWithFloat16Params detection without distrib_optim_sharding_type.
    fake_dc.load_common_state_dict = lambda _p: {"optimizer": {"fp32_from_fp16_params": []}}
    fake_dc.load_content_metadata = lambda **_kw: {}
    spec_f16 = inspect_optimizer_dist_checkpoint(tmp_path)
    assert spec_f16.use_distributed_optimizer is False
    assert spec_f16.sharding_type is None

    # Megatron-FSDP DTensor checkpoint rejected cleanly.
    fake_dc.load_content_metadata = lambda **_kw: {"distrib_optim_sharding_type": "fsdp_dtensor"}
    with pytest.raises(NotImplementedError, match="Megatron-FSDP DTensor"):
        inspect_optimizer_dist_checkpoint(tmp_path)

    # Pure FP32 / unsharded non-mixed-precision optimizer rejected cleanly.
    fake_dc.load_common_state_dict = lambda _p: {"optimizer": {"state": {}}}
    fake_dc.load_content_metadata = lambda **_kw: {}
    fake_dc.load_tensors_metadata = lambda _p: {}
    with pytest.raises(ValueError, match="does not expose mixed-precision FP32 master weights"):
        inspect_optimizer_dist_checkpoint(tmp_path)


def test_resolve_optimizer_conversion_parallelism_rules(tmp_path: Path):
    tf_cfg = {
        "tensor_model_parallel_size": 2,
        "pipeline_model_parallel_size": 2,
        "virtual_pipeline_model_parallel_size": 2,
        "expert_model_parallel_size": 4,
        "expert_tensor_parallel_size": 1,
        "sequence_parallel": True,
        "bf16": True,
        "fp16": False,
        "num_layers_in_first_pipeline_stage": 3,
        "num_layers_in_last_pipeline_stage": 3,
    }
    # lcm(TP*PP=4, ETP*EP*PP=8) == 8
    dp_spec = OptimizerCheckpointSpec(
        optim_dist_path=tmp_path,
        content_metadata={"distrib_optim_sharding_type": "dp_reshardable"},
        use_distributed_optimizer=True,
        sharding_type="dp_reshardable",
        transformer_config=tf_cfg,
    )
    with pytest.raises(
        ValueError, match="requires WORLD_SIZE \\(4\\) to be a multiple of training model-parallel size 8"
    ):
        resolve_optimizer_conversion_parallelism(dp_spec, world_size=4)

    resolved_dp1 = resolve_optimizer_conversion_parallelism(dp_spec, world_size=8)
    assert resolved_dp1["tp_size"] == 2
    assert resolved_dp1["pp_size"] == 2
    assert resolved_dp1["vpp_size"] == 2
    assert resolved_dp1["ep_size"] == 4
    assert resolved_dp1["etp_size"] == 1
    assert resolved_dp1["first_stage_layers"] == 3

    # fully_reshardable reshards down to WORLD_SIZE=1 cleanly while preserving training topology when WORLD_SIZE=8.
    fr_spec = OptimizerCheckpointSpec(
        optim_dist_path=tmp_path,
        content_metadata={"distrib_optim_sharding_type": "fully_reshardable"},
        use_distributed_optimizer=True,
        sharding_type="fully_reshardable",
        transformer_config=tf_cfg,
    )
    resolved_fr_1 = resolve_optimizer_conversion_parallelism(fr_spec, world_size=1)
    assert resolved_fr_1["tp_size"] == 1
    assert resolved_fr_1["pp_size"] == 1
    assert resolved_fr_1["ep_size"] == 1
    assert resolved_fr_1["vpp_size"] is None

    resolved_fr_8 = resolve_optimizer_conversion_parallelism(fr_spec, world_size=8)
    assert resolved_fr_8["tp_size"] == 2
    assert resolved_fr_8["ep_size"] == 4


def test_filter_model_space_master_only_strips_moments():
    t_param = torch.ones(4)
    t_m = torch.zeros(4)
    t_v = torch.zeros(4)
    raw = {
        0: {"param": t_param, "exp_avg": t_m, "exp_avg_sq": t_v},
        1: {"fp32_param": t_param, "exp_avg": t_m},
        "meta": "keep",
    }
    filtered = _filter_model_space_master_only(raw)
    assert set(filtered[0].keys()) == {"param"}
    assert set(filtered[1].keys()) == {"fp32_param"}
    assert filtered["meta"] == "keep"
    assert bridge_checkpoint is not None
