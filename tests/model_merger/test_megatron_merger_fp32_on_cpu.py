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
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from transformers import AutoConfig, Qwen2Config

from verl.model_merger import base_model_merger, megatron_model_merger
from verl.model_merger.base_model_merger import ModelMergerConfig, generate_config_from_args, parse_args
from verl.model_merger.megatron_model_merger import MegatronModelMerger
from verl.workers.engine.megatron.models import bridge_checkpoint
from verl.workers.engine.megatron.models.bridge_checkpoint import (
    OptimizerCheckpointSpec,
    _filter_model_space_master_only,
    build_conversion_optimizer,
    inspect_optimizer_dist_checkpoint,
    load_optimizer_master_weights,
    resolve_optimizer_conversion_parallelism,
)


def _install_fake_dist_checkpointing(monkeypatch, fake_dc) -> None:
    """Attach ``fake_dc`` as ``megatron.core.dist_checkpointing`` whether or not ``megatron`` is installed."""
    try:
        import megatron.core as mcore
    except ImportError:
        meg_mod = types.ModuleType("megatron")
        mcore = types.ModuleType("megatron.core")
        meg_mod.core = mcore
        monkeypatch.setitem(sys.modules, "megatron", meg_mod)
        monkeypatch.setitem(sys.modules, "megatron.core", mcore)
    monkeypatch.setattr(mcore, "dist_checkpointing", fake_dc, raising=False)
    monkeypatch.setitem(sys.modules, "megatron.core.dist_checkpointing", fake_dc)


def test_default_hf_model_config_path_falls_back_to_base_model_path(tmp_path: Path):
    ckpt_dir = tmp_path / "actor"
    ckpt_dir.mkdir()
    base_dir = tmp_path / "base_hf"
    base_dir.mkdir()

    def _build_cfg():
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
        return generate_config_from_args(args)

    assert _build_cfg().hf_model_config_path == str(base_dir)

    # Empty <local_dir>/model/huggingface/ directory created by get_hf_model_checkpoint_path()
    # when save_contents=['optimizer', 'extra'] must NOT shadow --base_model_path!
    empty_hf_dir = ckpt_dir / "model" / "huggingface"
    empty_hf_dir.mkdir(parents=True)
    assert _build_cfg().hf_model_config_path == str(base_dir)

    # Once config.json actually exists in <local_dir>/model/huggingface/, prefer the checkpoint copy.
    (empty_hf_dir / "config.json").write_text("{}", encoding="utf-8")
    assert _build_cfg().hf_model_config_path == str(empty_hf_dir)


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
    _install_fake_dist_checkpointing(monkeypatch, fake_dc)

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


@pytest.mark.parametrize(
    ("bad_key", "bad_dtype"),
    [
        ("optimizer.distributed.dp_group_idx_0.gbuf_idx_0.dtype_torch.bfloat16.bucket_idx_0.param", torch.int16),
        ("optimizer.state.param.decoder.layers.0.linear_qkv.weight", torch.int16),
        ("optimizer.state.fp32_param.decoder.layers.0.linear_qkv.weight", torch.int16),
        ("optimizer.state.fp32_from_fp16.decoder.layers.0.linear_qkv.weight", torch.bfloat16),
    ],
)
def test_inspect_optimizer_dist_checkpoint_rejects_int16_remainder_master_weights(
    monkeypatch, tmp_path: Path, bad_key: str, bad_dtype: torch.dtype
):
    optim_dir = tmp_path / "optimizer" / "dist_ckpt"
    optim_dir.mkdir(parents=True)
    (optim_dir / ".metadata").write_text("stub", encoding="utf-8")

    fake_dc = SimpleNamespace(
        load_common_state_dict=lambda _p: {
            "optimizer": {0: {"param_state_sharding_type": "dp_reshardable"}},
        },
        load_content_metadata=lambda **_kw: {"distrib_optim_sharding_type": "dp_reshardable"},
        load_tensors_metadata=lambda _p: {
            bad_key: SimpleNamespace(dtype=bad_dtype),
            "optimizer.state.exp_avg.decoder.layers.0.linear_qkv.weight": SimpleNamespace(dtype=torch.bfloat16),
        },
    )
    _install_fake_dist_checkpointing(monkeypatch, fake_dc)

    with pytest.raises(ValueError, match="does not store standalone FP32 master weights"):
        inspect_optimizer_dist_checkpoint(tmp_path)


def test_resolve_optimizer_conversion_parallelism_requires_transformer_config_when_not_mp_reshardable(tmp_path: Path):
    dp_spec_no_tf = OptimizerCheckpointSpec(
        optim_dist_path=tmp_path / "optimizer" / "dist_ckpt",
        content_metadata={"distrib_optim_sharding_type": "dp_reshardable"},
        use_distributed_optimizer=True,
        sharding_type="dp_reshardable",
        transformer_config={},
    )
    with pytest.raises(FileNotFoundError, match="transformer_config.json"):
        resolve_optimizer_conversion_parallelism(dp_spec_no_tf, world_size=1)


def test_inspect_and_build_optimizer_detect_vpp_overlap_param_gather(monkeypatch, tmp_path: Path):
    optim_dir = tmp_path / "optimizer" / "dist_ckpt"
    optim_dir.mkdir(parents=True)
    (optim_dir / ".metadata").write_text("stub", encoding="utf-8")
    (tmp_path / "transformer_config.json").write_text(
        json.dumps(
            {
                "tensor_model_parallel_size": 1,
                "pipeline_model_parallel_size": 2,
                "virtual_pipeline_model_parallel_size": 2,
                "expert_model_parallel_size": 2,
                "expert_tensor_parallel_size": 1,
                "num_moe_experts": 4,
                "bf16": True,
                "fp16": False,
            }
        ),
        encoding="utf-8",
    )

    # EP=2 + VPP=2 without overlap -> 2 chained sub-optimizers (chained_0 dense, chained_1 MoE).
    fake_dc = SimpleNamespace(
        load_common_state_dict=lambda _p: {"optimizer": {0: {}, 1: {}}},
        load_content_metadata=lambda **_kw: {"distrib_optim_sharding_type": "dp_reshardable"},
        load_tensors_metadata=lambda _p: {
            "chained_0.optimizer.distributed.b0.param": SimpleNamespace(dtype=torch.float32),
            "chained_1.optimizer.distributed.b0.param": SimpleNamespace(dtype=torch.float32),
        },
    )
    _install_fake_dist_checkpointing(monkeypatch, fake_dc)
    spec_no_overlap = inspect_optimizer_dist_checkpoint(tmp_path)
    assert spec_no_overlap.chained_optimizer_count == 2
    assert spec_no_overlap.overlap_param_gather_with_optimizer_step is False

    # EP=2 + VPP=2 with overlap -> 3 chained sub-optimizers (chained_0 chunk0, chained_1 chunk1+, chained_2 MoE).
    fake_dc.load_common_state_dict = lambda _p: {"optimizer": {0: {}, 1: {}, 2: {}}}
    fake_dc.load_tensors_metadata = lambda _p: {
        "chained_0.optimizer.distributed.b0.param": SimpleNamespace(dtype=torch.float32),
        "chained_1.optimizer.distributed.b0.param": SimpleNamespace(dtype=torch.float32),
        "chained_2.optimizer.distributed.b0.param": SimpleNamespace(dtype=torch.float32),
    }
    spec_overlap = inspect_optimizer_dist_checkpoint(tmp_path)
    assert spec_overlap.chained_optimizer_count == 3
    assert spec_overlap.overlap_param_gather_with_optimizer_step is True

    captured_opt_kwargs: list[dict] = []

    class _FakeOptimizerConfig:
        def __init__(self, **kwargs):
            captured_opt_kwargs.append(kwargs)

    fake_opt_mod = types.ModuleType("megatron.core.optimizer")
    fake_opt_mod.OptimizerConfig = _FakeOptimizerConfig
    fake_opt_mod.get_megatron_optimizer = lambda config, model_chunks: ("opt", config, len(model_chunks))
    monkeypatch.setitem(sys.modules, "megatron.core.optimizer", fake_opt_mod)
    monkeypatch.setattr(sys.modules["megatron.core"], "optimizer", fake_opt_mod, raising=False)

    build_conversion_optimizer(
        ["chunk0", "chunk1"],
        use_distributed_optimizer=True,
        bf16=True,
        overlap_param_gather_with_optimizer_step=True,
    )
    assert captured_opt_kwargs[-1].get("overlap_param_gather_with_optimizer_step") is True

    # Single-chunk conversion (e.g. resharded WORLD_SIZE=1) must not enable VPP chunk-0 split.
    build_conversion_optimizer(
        ["chunk0"],
        use_distributed_optimizer=True,
        bf16=True,
        overlap_param_gather_with_optimizer_step=True,
    )
    assert "overlap_param_gather_with_optimizer_step" not in captured_opt_kwargs[-1]


def test_load_optimizer_master_weights_tracks_populated_params_and_restores_vpp_rank(monkeypatch, tmp_path: Path):
    vpp_state = {"rank": 7}

    class _FakeMpu:
        @staticmethod
        def get_data_parallel_group(with_context_parallel=False):
            return "dp_cp"

        @staticmethod
        def get_virtual_pipeline_model_parallel_rank():
            return vpp_state["rank"]

        @staticmethod
        def set_virtual_pipeline_model_parallel_rank(rank):
            vpp_state["rank"] = rank

    class _FakeShardedBase:
        def __init__(self, key: str):
            self.key = key

    class _FakeDistribOptimizer:
        checkpoint_fully_reshardable_formats = {"fully_reshardable", "fully_sharded_model_space", "fsdp_dtensor"}

    class _FakeFloat16Optimizer:
        def __init__(self, f16_param, master_param, fp32_native_param):
            self.is_stub_optimizer = False
            self.float16_groups = [[f16_param]]
            self.fp32_from_float16_groups = [[master_param]]
            self.fp32_from_fp32_groups = [[fp32_native_param]]

        def sharded_state_dict(self, model_sd, is_loading=False, metadata=None):
            return {"fp32_from_fp16_params": [[_FakeShardedBase("opt.p0")]]}

    class _FakeChunk:
        def sharded_state_dict(self, metadata=None):
            return {"vpp_seen": vpp_state["rank"]}

    saved_master = torch.tensor([1.5, -2.5], dtype=torch.float32)

    fake_verl_dc = types.ModuleType("verl.workers.engine.megatron.utils.dist_checkpointing")
    fake_verl_dc.load_dist_checkpointing = lambda req, _path: {"optimizer": {"fp32_from_fp16_params": [[saved_master]]}}
    fake_verl_mu = types.ModuleType("verl.workers.engine.megatron.utils.megatron_utils")
    fake_verl_mu.unwrap_model = lambda m: m

    meg_mod = types.ModuleType("megatron")
    meg_mod.__path__ = []
    core_mod = types.ModuleType("megatron.core")
    core_mod.__path__ = []
    core_mod.mpu = _FakeMpu
    dc_pkg = types.ModuleType("megatron.core.dist_checkpointing")
    dc_pkg.__path__ = []
    dict_utils_mod = types.ModuleType("megatron.core.dist_checkpointing.dict_utils")
    dict_utils_mod.nested_values = lambda d: [x for v in d.values() for row in v for x in row]
    mapping_mod = types.ModuleType("megatron.core.dist_checkpointing.mapping")
    mapping_mod.ShardedBase = _FakeShardedBase
    opt_pkg = types.ModuleType("megatron.core.optimizer")
    opt_pkg.__path__ = []
    distrib_mod = types.ModuleType("megatron.core.optimizer.distrib_optimizer")
    distrib_mod.DistributedOptimizer = _FakeDistribOptimizer
    f16_mod = types.ModuleType("megatron.core.optimizer.optimizer")
    f16_mod.Float16OptimizerWithFloat16Params = _FakeFloat16Optimizer
    tf_pkg = types.ModuleType("megatron.core.transformer")
    tf_pkg.__path__ = []
    tf_utils_mod = types.ModuleType("megatron.core.transformer.utils")
    tf_utils_mod.sharded_state_dict_default = lambda *a, **k: {}

    meg_mod.core = core_mod
    core_mod.dist_checkpointing = dc_pkg
    core_mod.optimizer = opt_pkg
    core_mod.transformer = tf_pkg
    for name, mod in {
        "megatron": meg_mod,
        "megatron.core": core_mod,
        "megatron.core.mpu": _FakeMpu,
        "megatron.core.dist_checkpointing": dc_pkg,
        "megatron.core.dist_checkpointing.dict_utils": dict_utils_mod,
        "megatron.core.dist_checkpointing.mapping": mapping_mod,
        "megatron.core.optimizer": opt_pkg,
        "megatron.core.optimizer.distrib_optimizer": distrib_mod,
        "megatron.core.optimizer.optimizer": f16_mod,
        "megatron.core.transformer": tf_pkg,
        "megatron.core.transformer.utils": tf_utils_mod,
        "verl.workers.engine.megatron.utils.dist_checkpointing": fake_verl_dc,
        "verl.workers.engine.megatron.utils.megatron_utils": fake_verl_mu,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    p_bf16 = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    p_master = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
    p_native_fp32 = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
    fake_opt = _FakeFloat16Optimizer(p_bf16, p_master, p_native_fp32)
    spec = OptimizerCheckpointSpec(
        optim_dist_path=tmp_path,
        content_metadata={},
        use_distributed_optimizer=False,
        sharding_type=None,
        transformer_config={},
    )

    populated = load_optimizer_master_weights([_FakeChunk(), _FakeChunk()], fake_opt, spec)
    assert vpp_state["rank"] == 7, "VPP rank must be restored after load_optimizer_master_weights"
    assert torch.equal(p_master.data, saved_master)
    assert p_bf16 in populated
    assert p_native_fp32 not in populated


def test_ensure_checkpoint_loaded_guards_unpopulated_non_optimizer_tensors(monkeypatch, tmp_path: Path):
    ckpt_dir = tmp_path / "actor"
    ckpt_dir.mkdir()
    base_dir = tmp_path / "base_hf"
    base_dir.mkdir()
    (base_dir / "model.safetensors").write_bytes(b"stub")

    p_populated = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16), requires_grad=True)
    p_frozen = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16), requires_grad=False)
    p_fp32_trainable = torch.nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
    buf_correction = torch.zeros(2, dtype=torch.float32)  # requires_grad=False mutable MoE buffer

    merger = MegatronModelMerger.__new__(MegatronModelMerger)
    merger._checkpoint_loaded = False
    merger._reconstruct_fp32_master = True
    merger._optim_spec = SimpleNamespace()
    merger.optimizer = SimpleNamespace()
    merger.models = ["m0"]

    monkeypatch.setattr(megatron_model_merger, "load_optimizer_master_weights", lambda *_a: {p_populated})

    def _make_task(weight, name: str, hf_param: str):
        return SimpleNamespace(
            param_weight=weight,
            global_param_name=name,
            param_name=name,
            mapping=SimpleNamespace(hf_param=hf_param),
        )

    # 1. No model/dist_ckpt and no HF weights anywhere -> FileNotFoundError even for frozen params.
    merger.config = SimpleNamespace(local_dir=str(ckpt_dir), base_model_path=None, is_value_model=False)
    merger.bridge = SimpleNamespace(
        load_hf_weights=lambda *a, **k: None,
        get_conversion_tasks=lambda _m: [
            _make_task(p_populated, "decoder.q.weight", "model.q.weight"),
            _make_task(p_frozen, "decoder.frozen.weight", "model.frozen.weight"),
        ],
    )
    with pytest.raises(FileNotFoundError, match="refusing to export uninitialized"):
        merger._ensure_checkpoint_loaded()

    # 2. Falling back to --base_model_path with genuinely frozen param -> allowed!
    merger._checkpoint_loaded = False
    merger.config = SimpleNamespace(local_dir=str(ckpt_dir), base_model_path=str(base_dir), is_value_model=False)
    merger._ensure_checkpoint_loaded()
    assert merger._checkpoint_loaded is True

    # 3. Falling back to --base_model_path with unpopulated trainable param (Float16Optimizer fp32 group) -> ValueError!
    merger._checkpoint_loaded = False
    merger.bridge = SimpleNamespace(
        load_hf_weights=lambda *a, **k: None,
        get_conversion_tasks=lambda _m: [
            _make_task(p_populated, "decoder.q.weight", "model.q.weight"),
            _make_task(p_fp32_trainable, "decoder.router.weight", "model.layers.0.mlp.gate.weight"),
        ],
    )
    with pytest.raises(ValueError, match="stale step-0 weights"):
        merger._ensure_checkpoint_loaded()

    # 4. Falling back to --base_model_path with mutable MoE e_score_correction_bias buffer -> ValueError!
    merger._checkpoint_loaded = False
    merger.bridge = SimpleNamespace(
        load_hf_weights=lambda *a, **k: None,
        get_conversion_tasks=lambda _m: [
            _make_task(p_populated, "decoder.q.weight", "model.q.weight"),
            _make_task(
                buf_correction,
                "decoder.layers.0.mlp.router.expert_bias",
                "model.layers.0.mlp.gate.e_score_correction_bias",
            ),
        ],
    )
    with pytest.raises(ValueError, match="e_score_correction_bias"):
        merger._ensure_checkpoint_loaded()


def test_megatron_merger_tied_embeddings_fp16_preserved_custom_code_and_value_model_test(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(base_model_merger, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(base_model_merger, "hf_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(megatron_model_merger.dist, "barrier", lambda *a, **k: None)

    custom_saved: list[object] = []
    monkeypatch.setattr(
        base_model_merger, "custom_object_save", lambda obj, folder, config=None: custom_saved.append(obj)
    )

    # 1. Tied word embeddings + --dtype fp16 preserved buffer + custom_object_save (auto_map).
    hf_cfg_dir = tmp_path / "hf_cfg"
    hf_cfg_dir.mkdir()
    cfg = Qwen2Config(
        architectures=["Qwen2ForCausalLM"],
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    cfg.auto_map = {"AutoModelForCausalLM": "modeling_custom.Qwen2ForCausalLM"}
    cfg.save_pretrained(hf_cfg_dir)

    out_fp16 = tmp_path / "out_fp16"
    m_cfg = ModelMergerConfig(
        operation="merge",
        backend="megatron",
        local_dir=str(tmp_path),
        hf_model_config_path=str(hf_cfg_dir),
        target_dir=str(out_fp16),
        tie_word_embedding=True,
        export_dtype="fp16",
    )
    merger = MegatronModelMerger.__new__(MegatronModelMerger)
    base_model_merger.BaseModelMerger.__init__(merger, m_cfg)
    # Apply the same tie_word_embedding propagation as MegatronModelMerger.__init__.
    merger.model_config.tie_word_embeddings = True
    merger.rank = 0
    merger.world_size = 1
    merger._reconstruct_fp32_master = True
    merger._checkpoint_loaded = True

    embed_w = torch.full((16, 8), 0.25, dtype=torch.float32)
    inv_freq = torch.tensor([1.0, 0.01], dtype=torch.float32)
    monkeypatch.setattr(
        merger,
        "_export_weights",
        lambda: iter(
            [
                ("model.embed_tokens.weight", embed_w),
                ("lm_head.weight", embed_w.clone()),
                ("model.rotary_emb.inv_freq", inv_freq),
            ]
        ),
    )
    monkeypatch.setattr(merger, "get_transformers_auto_model_class", lambda: base_model_merger.AutoModelForCausalLM)

    streamed = dict(merger.iter_hf_tensors())
    assert "lm_head.weight" not in streamed
    assert streamed["model.embed_tokens.weight"].dtype == torch.float32

    merger.merge_and_save()
    # Built-in Qwen2ForCausalLM (is_remote_code() == False) skips custom_object_save even if auto_map is present.
    assert len(custom_saved) == 0
    merger.save_hf_config_and_tokenizer(model=SimpleNamespace(is_remote_code=lambda: True), export_dtype=torch.float16)
    assert len(custom_saved) == 1
    saved_cfg = AutoConfig.from_pretrained(out_fp16)
    assert saved_cfg.tie_word_embeddings is True
    assert saved_cfg.dtype == torch.float16

    index = json.loads((out_fp16 / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert "lm_head.weight" not in index["weight_map"]
    shard_file = out_fp16 / index["weight_map"]["model.embed_tokens.weight"]
    with safe_open(str(shard_file), framework="pt", device="cpu") as f:
        assert f.get_tensor("model.embed_tokens.weight").dtype == torch.float16
        assert f.get_tensor("model.rotary_emb.inv_freq").dtype == torch.float32

    # 2. Value model operation="test" emits missing score.bias and omits tied aliases cleanly.
    val_cfg_dir = tmp_path / "val_cfg"
    val_cfg_dir.mkdir()
    Qwen2Config(
        architectures=["Qwen2ForCausalLM"],
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    ).save_pretrained(val_cfg_dir)

    val_test_cfg = ModelMergerConfig(
        operation="test",
        backend="megatron",
        local_dir=str(tmp_path),
        hf_model_config_path=str(val_cfg_dir),
        test_hf_dir=str(tmp_path / "ref_val"),
        is_value_model=True,
        export_dtype="fp32",
    )
    val_merger = MegatronModelMerger.__new__(MegatronModelMerger)
    base_model_merger.BaseModelMerger.__init__(val_merger, val_test_cfg)
    val_merger.rank = 0
    val_merger.world_size = 1
    val_merger._reconstruct_fp32_master = True
    val_merger._checkpoint_loaded = True
    monkeypatch.setattr(
        val_merger,
        "_export_weights",
        lambda: iter(
            [
                ("model.embed_tokens.weight", embed_w),
                ("score.weight", torch.ones((1, 8), dtype=torch.float32)),
            ]
        ),
    )
    # Stub a TokenClassification model class whose state_dict exposes score.bias so _missing_value_score_bias emits it.
    monkeypatch.setattr(
        val_merger,
        "get_transformers_auto_model_class",
        lambda: SimpleNamespace(
            from_config=lambda *_a, **_kw: SimpleNamespace(
                state_dict=lambda: {"score.bias": torch.zeros((1,), dtype=torch.float32)},
                named_buffers=lambda: iter(()),
                named_parameters=lambda remove_duplicate=True: iter(()),
                named_modules=lambda: iter(()),
            )
        ),
    )

    compared_items: dict[str, torch.Tensor] = {}
    monkeypatch.setattr(
        megatron_model_merger,
        "compare_hf_weights",
        lambda weights, _ref, **_kw: compared_items.update(dict(weights)),
    )
    val_merger.merge_and_save()
    assert "score.weight" in compared_items
    assert "score.bias" in compared_items
    assert torch.equal(compared_items["score.bias"], torch.zeros((1,), dtype=torch.float32))


def _import_checkpoint_manager_with_optional_stub(monkeypatch):
    """Import ``checkpoint_manager`` using real ``megatron.core`` if installed, or a minimal stub on CPU venvs."""
    try:
        import megatron.core  # noqa: F401
    except ImportError:
        meg_mod = types.ModuleType("megatron")
        meg_mod.__path__ = []
        core_mod = types.ModuleType("megatron.core")
        core_mod.__path__ = []
        core_mod.__version__ = "0.19.2"
        core_mod.dist_checkpointing = types.ModuleType("megatron.core.dist_checkpointing")
        core_mod.mpu = types.ModuleType("megatron.core.mpu")
        core_mod.tensor_parallel = types.ModuleType("megatron.core.tensor_parallel")
        dc_map = types.ModuleType("megatron.core.dist_checkpointing.mapping")
        dc_map.ShardedObject = object
        dc_strat_fp = types.ModuleType("megatron.core.dist_checkpointing.strategies.fully_parallel")
        dc_strat_fp.FullyParallelLoadStrategyWrapper = object
        dc_strat_fp.FullyParallelSaveStrategyWrapper = object
        dc_strat_torch = types.ModuleType("megatron.core.dist_checkpointing.strategies.torch")
        dc_strat_torch.TorchDistLoadShardedStrategy = object
        dc_strat_torch.TorchDistSaveShardedStrategy = object
        fake_mu = types.ModuleType("verl.workers.engine.megatron.utils.megatron_utils")
        for fn_name in (
            "get_checkpoint_contents_manifest_path",
            "get_extra_dist_checkpoint_path",
            "get_hf_model_checkpoint_path",
            "get_legacy_dist_checkpoint_path",
            "get_legacy_hf_model_checkpoint_path",
            "get_model_dist_checkpoint_path",
            "get_optimizer_dist_checkpoint_path",
            "get_transformer_config_checkpoint_path",
        ):
            setattr(fake_mu, fn_name, lambda p, _n=fn_name: f"{p}/{_n}")
        meg_mod.core = core_mod
        for mod_name, mod_obj in {
            "megatron": meg_mod,
            "megatron.core": core_mod,
            "megatron.core.dist_checkpointing": core_mod.dist_checkpointing,
            "megatron.core.mpu": core_mod.mpu,
            "megatron.core.tensor_parallel": core_mod.tensor_parallel,
            "megatron.core.dist_checkpointing.mapping": dc_map,
            "megatron.core.dist_checkpointing.strategies.fully_parallel": dc_strat_fp,
            "megatron.core.dist_checkpointing.strategies.torch": dc_strat_torch,
            "verl.workers.engine.megatron.utils.megatron_utils": fake_mu,
        }.items():
            monkeypatch.setitem(sys.modules, mod_name, mod_obj)
        monkeypatch.delitem(sys.modules, "verl.workers.engine.megatron.utils.checkpoint_manager", raising=False)

    import importlib

    return importlib.import_module("verl.workers.engine.megatron.utils.checkpoint_manager")


def test_checkpoint_manager_records_master_remainder_ddp_and_frozen_metadata_and_pp_layout(monkeypatch):
    ckpt_mgr_mod = _import_checkpoint_manager_with_optional_stub(monkeypatch)

    # 1. PipelineParallelLayerLayout serialization via input_data.
    glm_layout_str = "Et*10|t*12|t*8|t*8|t*12|t*12|t*12|t*4L"
    try:
        from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout

        layout_obj = PipelineParallelLayerLayout.from_str(glm_layout_str, pipeline_model_parallel_size=8)
        list_layout_obj = PipelineParallelLayerLayout(
            [["embedding", "decoder"], ["decoder", "decoder", "loss"]], pipeline_model_parallel_size=2
        )
    except Exception:
        layout_obj = SimpleNamespace(input_data=glm_layout_str)
        list_layout_obj = SimpleNamespace(input_data=[["embedding", "decoder"], ["decoder", "decoder", "loss"]])

    serialized_str = ckpt_mgr_mod._to_json_safe_config_dict({"pipeline_model_parallel_layout": layout_obj})
    assert serialized_str["pipeline_model_parallel_layout"] == glm_layout_str
    serialized_list = ckpt_mgr_mod._to_json_safe_config_dict({"pipeline_model_parallel_layout": list_layout_obj})
    assert serialized_list["pipeline_model_parallel_layout"] == [
        ["embedding", "decoder"],
        ["decoder", "decoder", "loss"],
    ]

    # 2. _build_sharded_state_dict_metadata records optim_store_param_remainders,
    #    optim_has_fp32_master_weights, ddp_grad_reduce_in_fp32, and PP-canonical frozen_param_names.
    class _RouterLayer(torch.nn.Module):
        def __init__(self, layer_number: int):
            super().__init__()
            self.layer_number = layer_number
            self.mlp = torch.nn.Module()
            self.mlp.router = torch.nn.Linear(4, 2, bias=False)
            self.mlp.router.weight.requires_grad_(False)
            self.mlp.fc1 = torch.nn.Linear(4, 8, bias=False)

    class _StageChunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = torch.nn.Module()
            # Simulate PP stage 1 owning global layer index 2 (1-indexed layer_number=3).
            self.decoder.layers = torch.nn.ModuleList([_RouterLayer(layer_number=3)])

    class _DDPWrap(torch.nn.Module):
        def __init__(self, module: torch.nn.Module, grad_reduce_in_fp32: bool):
            super().__init__()
            self.module = module
            self.ddp_config = SimpleNamespace(grad_reduce_in_fp32=grad_reduce_in_fp32)

    mgr = ckpt_mgr_mod.MegatronCheckpointManager.__new__(ckpt_mgr_mod.MegatronCheckpointManager)
    mgr.use_megatron_fsdp = False
    mgr.use_distributed_optimizer = True
    mgr.role = "actor"
    mgr.config = SimpleNamespace(
        actor=SimpleNamespace(
            megatron=SimpleNamespace(
                dist_ckpt_optim_fully_reshardable=True,
                distrib_optim_fully_reshardable_mem_efficient=False,
            )
        )
    )
    mgr.model = [_DDPWrap(_StageChunk(), grad_reduce_in_fp32=True)]

    # Standard BF16 optimizer (store_param_remainders=True on config is ignored when precision-aware is False).
    mgr.optimizer = SimpleNamespace(
        config=SimpleNamespace(
            bf16=True,
            fp16=False,
            use_precision_aware_optimizer=False,
            store_param_remainders=True,
            main_params_dtype=torch.float32,
        )
    )
    meta_ok = mgr._build_sharded_state_dict_metadata()
    assert meta_ok["optim_store_param_remainders"] is False
    assert meta_ok["optim_has_fp32_master_weights"] is True
    assert meta_ok["ddp_grad_reduce_in_fp32"] is True
    assert meta_ok["frozen_param_names"] == ["decoder.layers.2.mlp.router.weight"]

    # Precision-aware BF16 optimizer with store_param_remainders=True -> rejected metadata flags!
    mgr.optimizer = SimpleNamespace(
        config=SimpleNamespace(
            bf16=True,
            fp16=False,
            use_precision_aware_optimizer=True,
            store_param_remainders=True,
            main_params_dtype=torch.float32,
        )
    )
    meta_rem = mgr._build_sharded_state_dict_metadata()
    assert meta_rem["optim_store_param_remainders"] is True
    assert meta_rem["optim_has_fp32_master_weights"] is False

    # Precision-aware optimizer with main_params_dtype=torch.float16 -> optim_has_fp32_master_weights=False!
    mgr.optimizer = SimpleNamespace(
        config=SimpleNamespace(
            bf16=False,
            fp16=True,
            use_precision_aware_optimizer=True,
            store_param_remainders=False,
            main_params_dtype=torch.float16,
        )
    )
    meta_fp16_master = mgr._build_sharded_state_dict_metadata()
    assert meta_fp16_master["optim_store_param_remainders"] is False
    assert meta_fp16_master["optim_has_fp32_master_weights"] is False


def test_inspect_and_load_reject_cast_int16_parameter_remainders(monkeypatch, tmp_path: Path):
    optim_dir = tmp_path / "optimizer" / "dist_ckpt"
    optim_dir.mkdir(parents=True)
    (optim_dir / ".metadata").write_text("stub", encoding="utf-8")

    # 1. Metadata attestation optim_has_fp32_master_weights=False or optim_store_param_remainders=True
    #    rejects immediately even when tensors_meta shows float32 (fully_reshardable TE remainder cast).
    for bad_meta in (
        {"distrib_optim_sharding_type": "fully_reshardable", "optim_store_param_remainders": True},
        {"distrib_optim_sharding_type": "fully_reshardable", "optim_has_fp32_master_weights": False},
    ):
        fake_dc = SimpleNamespace(
            load_common_state_dict=lambda _p: {"optimizer": {"param_state_sharding_type": "fully_reshardable"}},
            load_content_metadata=lambda _m=bad_meta, **_kw: dict(_m),
            load_tensors_metadata=lambda _p: {
                "optimizer.state.param.decoder.layers.0.linear_qkv.weight": SimpleNamespace(dtype=torch.float32),
            },
        )
        _install_fake_dist_checkpointing(monkeypatch, fake_dc)
        with pytest.raises(ValueError, match="does not store standalone FP32 master weights"):
            inspect_optimizer_dist_checkpoint(tmp_path)

    # 2. Legacy checkpoints without optim_has_fp32_master_weights metadata: catch int16 remainders
    #    numerically cast to float32 in both fully_reshardable and dp_zero_gather_scatter!
    gen = torch.Generator().manual_seed(42)
    remainder_as_fp32 = torch.randint(-32000, 32000, (64,), generator=gen, dtype=torch.int16).to(torch.float32)
    genuine_fp32 = torch.linspace(-0.25, 0.25, 64, dtype=torch.float32) + 1e-6

    assert bridge_checkpoint._looks_like_cast_int16_remainder(remainder_as_fp32) is True
    assert bridge_checkpoint._looks_like_cast_int16_remainder(genuine_fp32) is False
    assert bridge_checkpoint._looks_like_cast_int16_remainder(torch.ones(64, dtype=torch.float32)) is False
    assert bridge_checkpoint._looks_like_cast_int16_remainder(torch.zeros(64, dtype=torch.float32)) is False

    class _FakeMpu:
        @staticmethod
        def get_data_parallel_group(with_context_parallel=False):
            return "dp_cp"

    class _FakeDistribOpt:
        checkpoint_fully_reshardable_formats = {"fully_reshardable", "fully_sharded_model_space", "fsdp_dtensor"}

        def __init__(self, p: torch.nn.Parameter):
            self.is_stub_optimizer = False
            self.buffers = [SimpleNamespace(param_index_map={p: (0, p.numel(), 0)})]
            self.loaded_state = None

        def sharded_param_state_fully_reshardable(self, model_sd, is_loading=False, metadata=None):
            return {0: {"param": "req"}}

        def sharded_param_state_dp_zero(self, model_sd, is_loading=False, metadata=None):
            return "dp_zero_req"

        def load_parameter_state_from_fully_reshardable(self, state):
            self.loaded_state = state

        def load_parameter_state_from_dp_zero(self, state):
            self.loaded_state = state

    loaded_payload: dict[str, object] = {}
    fake_verl_dc = types.ModuleType("verl.workers.engine.megatron.utils.dist_checkpointing")
    fake_verl_dc.load_dist_checkpointing = lambda _req, _path: loaded_payload["data"]
    fake_verl_mu = types.ModuleType("verl.workers.engine.megatron.utils.megatron_utils")
    fake_verl_mu.unwrap_model = lambda m: m

    meg_mod = types.ModuleType("megatron")
    meg_mod.__path__ = []
    core_mod = types.ModuleType("megatron.core")
    core_mod.__path__ = []
    core_mod.mpu = _FakeMpu
    dc_pkg = types.ModuleType("megatron.core.dist_checkpointing")
    dc_pkg.__path__ = []
    dict_utils_mod = types.ModuleType("megatron.core.dist_checkpointing.dict_utils")
    dict_utils_mod.nested_values = lambda _d: []
    mapping_mod = types.ModuleType("megatron.core.dist_checkpointing.mapping")
    mapping_mod.ShardedBase = object
    opt_pkg = types.ModuleType("megatron.core.optimizer")
    opt_pkg.__path__ = []
    distrib_mod = types.ModuleType("megatron.core.optimizer.distrib_optimizer")
    distrib_mod.DistributedOptimizer = _FakeDistribOpt
    f16_mod = types.ModuleType("megatron.core.optimizer.optimizer")
    f16_mod.Float16OptimizerWithFloat16Params = type("_UnusedF16Opt", (), {})
    tf_pkg = types.ModuleType("megatron.core.transformer")
    tf_pkg.__path__ = []
    tf_utils_mod = types.ModuleType("megatron.core.transformer.utils")
    tf_utils_mod.sharded_state_dict_default = lambda *a, **k: {}

    for name, mod in {
        "megatron": meg_mod,
        "megatron.core": core_mod,
        "megatron.core.mpu": _FakeMpu,
        "megatron.core.dist_checkpointing": dc_pkg,
        "megatron.core.dist_checkpointing.dict_utils": dict_utils_mod,
        "megatron.core.dist_checkpointing.mapping": mapping_mod,
        "megatron.core.optimizer": opt_pkg,
        "megatron.core.optimizer.distrib_optimizer": distrib_mod,
        "megatron.core.optimizer.optimizer": f16_mod,
        "megatron.core.transformer": tf_pkg,
        "megatron.core.transformer.utils": tf_utils_mod,
        "verl.workers.engine.megatron.utils.dist_checkpointing": fake_verl_dc,
        "verl.workers.engine.megatron.utils.megatron_utils": fake_verl_mu,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    p = torch.nn.Parameter(torch.zeros(64, dtype=torch.bfloat16))
    chunk = SimpleNamespace(sharded_state_dict=lambda metadata=None: {})

    # fully_reshardable remainder -> rejected before load_parameter_state_from_fully_reshardable!
    opt_fr = _FakeDistribOpt(p)
    loaded_payload["data"] = {"optimizer": {"param_state": {0: {"param": remainder_as_fp32}}}}
    spec_fr = OptimizerCheckpointSpec(
        optim_dist_path=tmp_path,
        content_metadata={"distrib_optim_sharding_type": "fully_reshardable"},
        use_distributed_optimizer=True,
        sharding_type="fully_reshardable",
        transformer_config={},
    )
    with pytest.raises(ValueError, match="int16 parameter remainders"):
        load_optimizer_master_weights([chunk], opt_fr, spec_fr)
    assert opt_fr.loaded_state is None

    # dp_zero_gather_scatter remainder -> rejected before load_parameter_state_from_dp_zero!
    opt_dpz = _FakeDistribOpt(p)
    loaded_payload["data"] = {
        "optimizer": {
            "param_state": {
                "buckets_coalesced": True,
                0: {(torch.bfloat16, torch.float32): {"param": remainder_as_fp32}},
            }
        }
    }
    spec_dpz = OptimizerCheckpointSpec(
        optim_dist_path=tmp_path,
        content_metadata={"distrib_optim_sharding_type": "dp_zero_gather_scatter"},
        use_distributed_optimizer=True,
        sharding_type="dp_zero_gather_scatter",
        transformer_config={},
    )
    with pytest.raises(ValueError, match="int16 parameter remainders"):
        load_optimizer_master_weights([chunk], opt_dpz, spec_dpz)
    assert opt_dpz.loaded_state is None

    # Genuine FP32 master weights load cleanly!
    loaded_payload["data"] = {"optimizer": {"param_state": {0: {"param": genuine_fp32}}}}
    populated = load_optimizer_master_weights([chunk], opt_fr, spec_fr)
    assert p in populated
    assert opt_fr.loaded_state is not None


def test_dp_reshardable_recreates_training_grad_reduce_in_fp32(monkeypatch, tmp_path: Path):
    optim_dir = tmp_path / "optimizer" / "dist_ckpt"
    optim_dir.mkdir(parents=True)
    (optim_dir / ".metadata").write_text("stub", encoding="utf-8")
    (tmp_path / "transformer_config.json").write_text(
        json.dumps(
            {
                "tensor_model_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "bf16": True,
                "fp16": False,
            }
        ),
        encoding="utf-8",
    )

    # 1. Default MegatronEngine BF16 training bucket key: (torch.bfloat16, torch.float32) -> grad_reduce_in_fp32=True.
    bf16_fp32_key = (
        "optimizer.distributed.dp_group_idx_0.gbuf_idx_0.dtype_(torch.bfloat16, torch.float32).bucket_idx_0.param"
    )
    fake_dc = SimpleNamespace(
        load_common_state_dict=lambda _p: {"optimizer": {"param_state_sharding_type": "dp_reshardable"}},
        load_content_metadata=lambda **_kw: {"distrib_optim_sharding_type": "dp_reshardable"},
        load_tensors_metadata=lambda _p: {bf16_fp32_key: SimpleNamespace(dtype=torch.float32)},
    )
    _install_fake_dist_checkpointing(monkeypatch, fake_dc)
    spec_fp32_grad = inspect_optimizer_dist_checkpoint(tmp_path)
    assert spec_fp32_grad.grad_reduce_in_fp32 is True

    # 2. Low-precision main_grads_dtype=bf16 alongside an FP32 router gbuf:
    #    (torch.bfloat16, torch.bfloat16) + (torch.float32, torch.float32) -> grad_reduce_in_fp32=False!
    fp32_fp32_key = (
        "optimizer.distributed.dp_group_idx_0.gbuf_idx_0.dtype_(torch.float32, torch.float32).bucket_idx_0.param"
    )
    bf16_bf16_key = (
        "optimizer.distributed.dp_group_idx_0.gbuf_idx_1.dtype_(torch.bfloat16, torch.bfloat16).bucket_idx_0.param"
    )
    fake_dc.load_tensors_metadata = lambda _p: {
        fp32_fp32_key: SimpleNamespace(dtype=torch.float32),
        bf16_bf16_key: SimpleNamespace(dtype=torch.float32),
    }
    spec_bf16_grad = inspect_optimizer_dist_checkpoint(tmp_path)
    assert spec_bf16_grad.grad_reduce_in_fp32 is False

    # 3. Simulated dp_reshardable build_conversion_model + load verifying grad_reduce_in_fp32=True
    #    propagates into DDP config and matches saved (torch.bfloat16, torch.float32) bucket keys!
    captured_ddp_overrides: list[dict] = []
    fake_cfg_utils = types.ModuleType("megatron.bridge.training.utils.config_utils")

    def _fake_create_ddp_config(*, wrap_with_ddp, use_distributed_optimizer, use_megatron_fsdp, overrides=None):
        captured_ddp_overrides.append(dict(overrides or {}))
        return SimpleNamespace(
            use_distributed_optimizer=use_distributed_optimizer,
            grad_reduce_in_fp32=bool((overrides or {}).get("grad_reduce_in_fp32", False)),
        )

    fake_cfg_utils.create_ddp_config = _fake_create_ddp_config
    fake_bridge_mod = types.ModuleType("verl.workers.engine.megatron.models.bridge")
    fake_bridge_mod.make_value_model = lambda *_a: (lambda m: m)
    monkeypatch.setitem(sys.modules, "megatron.bridge.training.utils.config_utils", fake_cfg_utils)
    monkeypatch.setitem(sys.modules, "verl.workers.engine.megatron.models.bridge", fake_bridge_mod)
    monkeypatch.setattr(bridge_checkpoint.dist, "get_world_size", lambda: 1)

    class _FakeProvider:
        num_layers = 2
        hidden_size = 8
        sequence_parallel = False

        def __init__(self):
            self.hooks = []
            self.provided_ddp_config = None

        def finalize(self):
            pass

        def initialize_model_parallel(self, seed=0):
            pass

        def register_pre_wrap_hook(self, hook):
            self.hooks.append(hook)

        def provide_distributed_model(self, **kwargs):
            self.provided_ddp_config = kwargs.get("ddp_config")
            chunk = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)
            for h in self.hooks:
                h([chunk])
            grad_dt = torch.float32 if self.provided_ddp_config.grad_reduce_in_fp32 else torch.bfloat16
            chunk._bucket_dtype_key = (torch.bfloat16, grad_dt)
            return [chunk]

    provider = _FakeProvider()
    fake_bridge = SimpleNamespace(to_megatron_provider=lambda load_weights=False: provider)
    models = bridge_checkpoint.build_conversion_model(
        fake_bridge,
        pp_size=1,
        wrap_with_ddp=True,
        use_distributed_optimizer=True,
        grad_reduce_in_fp32=spec_fp32_grad.grad_reduce_in_fp32,
    )
    assert captured_ddp_overrides[-1] == {"grad_reduce_in_fp32": True}
    assert models[0]._bucket_dtype_key == (torch.bfloat16, torch.float32)


def test_config_only_bridge_conversion_tasks_and_value_model_fp32_export(monkeypatch):
    hf_cfg = Qwen2Config(
        architectures=["Qwen2ForCausalLM"],
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )

    inner_module = torch.nn.Linear(8, 1, bias=False)
    try:
        from megatron.core.transformer.module import Float16Module

        ddp_wrapped = Float16Module.__new__(Float16Module)
        torch.nn.Module.__init__(ddp_wrapped)
        ddp_wrapped.module = inner_module
    except Exception:
        ddp_wrapped = SimpleNamespace(module=inner_module)
    expected_task = SimpleNamespace(
        param_name="output_layer.weight",
        global_param_name="output_layer.weight",
        param_weight=inner_module.weight,
        mapping=SimpleNamespace(hf_param="lm_head.weight"),
    )

    build_calls: list[tuple[object, object]] = []

    class _ConfigOnlyShim:
        config = hf_cfg

        @property
        def state(self):
            raise AttributeError("Config-only pretrained wrappers do not have weight state.")

    class _ConfigOnlyBridge:
        hf_pretrained = _ConfigOnlyShim()

        def get_conversion_tasks(self, _models):
            raise ValueError(
                "hf_path is required when hf_pretrained is not a PreTrainedCausalLM or PreTrainedMaskedLM instance"
            )

        @property
        def _model_bridge(self):
            return SimpleNamespace(
                build_conversion_tasks=lambda hf_in, mods: (build_calls.append((hf_in, mods)) or [expected_task])
            )

        def export_hf_weights(self, _models, cpu=True, show_progress=False, conversion_tasks=None):
            tasks_list = list(conversion_tasks or [])
            assert len(tasks_list) == 1
            yield ("lm_head.weight", torch.full((1, 8), 0.125, dtype=torch.float32))

    cfg_bridge = _ConfigOnlyBridge()
    tasks = bridge_checkpoint.get_bridge_conversion_tasks(cfg_bridge, [ddp_wrapped])
    assert tasks == [expected_task]
    assert len(build_calls) == 1
    # Must unwrap _ConfigOnlyShim -> PretrainedConfig and unwrap DDP wrapper -> inner_module!
    assert build_calls[0][0] is hf_cfg
    assert build_calls[0][1] == [inner_module]

    # Verify export_fp32_master_hf_weights and MegatronModelMerger (--is-value-model --dtype fp32) work end-to-end!
    fake_master_export = types.ModuleType("verl.workers.engine.megatron.utils.master_export")
    fake_master_export.iter_fp32_master_conversion_tasks = lambda tasks, _opt, _dev: list(tasks)
    monkeypatch.setitem(sys.modules, "verl.workers.engine.megatron.utils.master_export", fake_master_export)
    monkeypatch.setattr(bridge_checkpoint, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(bridge_checkpoint, "get_device_id", lambda: 0)

    merger = MegatronModelMerger.__new__(MegatronModelMerger)
    merger.config = SimpleNamespace(is_value_model=True)
    merger._checkpoint_loaded = True
    merger._reconstruct_fp32_master = True
    merger.bridge = cfg_bridge
    merger.models = [ddp_wrapped]
    merger.optimizer = SimpleNamespace()

    # _validate_unpopulated_conversion_tasks also uses get_bridge_conversion_tasks on config-only bridge!
    needs_fb = merger._validate_unpopulated_conversion_tasks({inner_module.weight}, source_hf=None, base_hf=None)
    assert needs_fb is False

    exported = dict(merger._export_weights())
    assert "score.weight" in exported
    assert exported["score.weight"].dtype == torch.float32


def test_preserve_pipeline_model_parallel_layout_without_dynamic_shards(monkeypatch, tmp_path: Path):
    glm_layout = "Et*10|t*12|t*8|t*8|t*12|t*12|t*12|t*4L"
    spec = OptimizerCheckpointSpec(
        optim_dist_path=tmp_path / "optimizer" / "dist_ckpt",
        content_metadata={"distrib_optim_sharding_type": "dp_reshardable"},
        use_distributed_optimizer=True,
        sharding_type="dp_reshardable",
        transformer_config={
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 8,
            "expert_model_parallel_size": 1,
            "expert_tensor_parallel_size": 1,
            "bf16": True,
            "fp16": False,
            "num_layers_in_first_pipeline_stage": None,
            "num_layers_in_last_pipeline_stage": None,
            "pipeline_model_parallel_layout": glm_layout,
            "account_for_embedding_in_pipeline_split": False,
            "account_for_loss_in_pipeline_split": False,
            "mtp_num_layers": None,
            "moe_router_dtype": "fp32",
        },
    )
    resolved = resolve_optimizer_conversion_parallelism(spec, world_size=8)
    assert resolved["pipeline_model_parallel_layout"] == glm_layout
    assert resolved["preserve_pipeline_layout"] is True
    assert resolved["mtp_num_layers"] is None
    assert resolved["moe_router_dtype"] == "fp32"

    # When preserving training topology (even with first/last stage None), get_dynamic_pipeline_shards must NOT run!
    monkeypatch.setattr(
        bridge_checkpoint,
        "get_dynamic_pipeline_shards",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("get_dynamic_pipeline_shards must not be called")),
    )
    fake_bridge_mod = types.ModuleType("verl.workers.engine.megatron.models.bridge")
    fake_bridge_mod.make_value_model = lambda *_a: (lambda m: m)
    monkeypatch.setitem(sys.modules, "verl.workers.engine.megatron.models.bridge", fake_bridge_mod)
    monkeypatch.setattr(bridge_checkpoint.dist, "get_world_size", lambda: 8)

    class _LayoutProvider:
        num_layers = 78
        hidden_size = 16
        sequence_parallel = False
        pipeline_model_parallel_layout = None
        account_for_embedding_in_pipeline_split = False
        account_for_loss_in_pipeline_split = False
        mtp_num_layers = 1
        moe_router_dtype = None

        def finalize(self):
            pass

        def initialize_model_parallel(self, seed=0):
            pass

        def register_pre_wrap_hook(self, _hook):
            pass

        def provide_distributed_model(self, **_kwargs):
            return ["stage_model"]

    provider = _LayoutProvider()
    fake_bridge = SimpleNamespace(to_megatron_provider=lambda load_weights=False: provider)
    bridge_checkpoint.build_conversion_model(
        fake_bridge,
        resolved["pp_size"],
        ep_size=resolved["ep_size"],
        tp_size=resolved["tp_size"],
        etp_size=resolved["etp_size"],
        vpp_size=resolved["vpp_size"],
        sequence_parallel=resolved["sequence_parallel"],
        bf16=resolved["bf16"],
        fp16=resolved["fp16"],
        first_stage_layers=resolved["first_stage_layers"],
        last_stage_layers=resolved["last_stage_layers"],
        pipeline_model_parallel_layout=resolved["pipeline_model_parallel_layout"],
        account_for_embedding_in_pipeline_split=resolved["account_for_embedding_in_pipeline_split"],
        account_for_loss_in_pipeline_split=resolved["account_for_loss_in_pipeline_split"],
        mtp_num_layers=resolved["mtp_num_layers"],
        moe_router_dtype=resolved["moe_router_dtype"],
        preserve_pipeline_layout=resolved["preserve_pipeline_layout"],
    )
    assert provider.pipeline_model_parallel_layout == glm_layout
    assert provider.num_layers_in_first_pipeline_stage is None
    assert provider.num_layers_in_last_pipeline_stage is None
    assert provider.mtp_num_layers is None
    assert provider.moe_router_dtype == "fp32"


def test_restore_frozen_router_params_before_conversion_ddp_and_optimizer(monkeypatch, tmp_path: Path):
    optim_dir = tmp_path / "optimizer" / "dist_ckpt"
    optim_dir.mkdir(parents=True)
    (optim_dir / ".metadata").write_text("stub", encoding="utf-8")

    # Legacy model-space checkpoint without frozen_param_names in content_metadata:
    # optimizer.state.param.* only contains fc1.weight, omitting frozen router.weight!
    fake_dc = SimpleNamespace(
        load_common_state_dict=lambda _p: {"optimizer": {"param_state_sharding_type": "fully_reshardable"}},
        load_content_metadata=lambda **_kw: {"distrib_optim_sharding_type": "fully_reshardable"},
        load_tensors_metadata=lambda _p: {
            "optimizer.state.param.decoder.layers.0.mlp.fc1.weight": SimpleNamespace(dtype=torch.float32),
        },
    )
    _install_fake_dist_checkpointing(monkeypatch, fake_dc)
    spec_inferred = inspect_optimizer_dist_checkpoint(tmp_path)
    assert spec_inferred.frozen_param_names is None
    assert spec_inferred.saved_model_space_param_keys == frozenset({"decoder.layers.0.mlp.fc1.weight"})

    # Explicit frozen_param_names in content_metadata (works for dp_reshardable as well!).
    fake_dc.load_content_metadata = lambda **_kw: {
        "distrib_optim_sharding_type": "dp_reshardable",
        "frozen_param_names": ["decoder.layers.0.mlp.router.weight"],
    }
    dp_bucket_key = (
        "optimizer.distributed.dp_group_idx_0.gbuf_idx_0.dtype_(torch.bfloat16, torch.float32).bucket_idx_0.param"
    )
    fake_dc.load_tensors_metadata = lambda _p: {dp_bucket_key: SimpleNamespace(dtype=torch.float32)}
    spec_explicit = inspect_optimizer_dist_checkpoint(tmp_path)
    assert spec_explicit.frozen_param_names == ("decoder.layers.0.mlp.router.weight",)

    fake_bridge_mod = types.ModuleType("verl.workers.engine.megatron.models.bridge")
    fake_bridge_mod.make_value_model = lambda *_a: (lambda m: m)
    monkeypatch.setitem(sys.modules, "verl.workers.engine.megatron.models.bridge", fake_bridge_mod)
    monkeypatch.setattr(bridge_checkpoint.dist, "get_world_size", lambda: 1)

    class _MiniMoEModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            layer = torch.nn.Module()
            layer.layer_number = 1
            layer.mlp = torch.nn.Module()
            layer.mlp.router = torch.nn.Linear(4, 2, bias=False)
            layer.mlp.fc1 = torch.nn.Linear(4, 8, bias=False)
            self.decoder = torch.nn.Module()
            self.decoder.layers = torch.nn.ModuleList([layer])

    class _FrozenTestProvider:
        num_layers = 1
        hidden_size = 4
        sequence_parallel = False

        def __init__(self, snapshot: list[str]):
            self.hooks = []
            self.snapshot = snapshot

        def finalize(self):
            pass

        def initialize_model_parallel(self, seed=0):
            pass

        def register_pre_wrap_hook(self, hook):
            self.hooks.append(hook)

        def provide_distributed_model(self, **_kwargs):
            m = _MiniMoEModel()
            for h in self.hooks:
                h([m])
            # Snapshot requires_grad at the moment DDP & optimizer inspect the model!
            self.snapshot.extend(name for name, p in m.named_parameters() if p.requires_grad)
            return [m]

    for spec in (spec_explicit, spec_inferred):
        ddp_trainable_snapshot: list[str] = []
        provider_inst = _FrozenTestProvider(ddp_trainable_snapshot)
        fake_bridge = SimpleNamespace(to_megatron_provider=lambda load_weights=False, _p=provider_inst: _p)
        built = bridge_checkpoint.build_conversion_model(
            fake_bridge,
            pp_size=1,
            use_distributed_optimizer=True,
            frozen_param_names=spec.frozen_param_names,
            saved_model_space_param_keys=spec.saved_model_space_param_keys,
        )
        assert ddp_trainable_snapshot == ["decoder.layers.0.mlp.fc1.weight"]
        assert built[0].decoder.layers[0].mlp.router.weight.requires_grad is False
        assert built[0].decoder.layers[0].mlp.fc1.weight.requires_grad is True


def test_fully_reshardable_master_only_request_skips_moment_allocation(monkeypatch, tmp_path: Path):
    from dataclasses import dataclass

    @dataclass
    class _FakeShardedTensor:
        key: str
        data: torch.Tensor
        dtype: torch.dtype
        replica_id: tuple[int, ...] = (0, 0, 0)
        flattened_range: slice | None = None

        def validate_metadata_integrity(self):
            assert isinstance(self.data, torch.Tensor)
            assert self.data.dtype == self.dtype

    class _FakeMpu:
        @staticmethod
        def get_data_parallel_group(with_context_parallel=False):
            return "dp_cp"

    class _FakeDistribOptimizer:
        checkpoint_fully_reshardable_formats = {"fully_reshardable", "fully_sharded_model_space", "fsdp_dtensor"}

        def __init__(self, param: torch.nn.Parameter):
            self.is_stub_optimizer = False
            self.gbuf_ranges = [{(torch.bfloat16, torch.float32): []}]
            self.buffers = [SimpleNamespace(param_index_map={param: (0, param.numel(), 0)})]
            self.loaded_param_state = None

        def sharded_param_state_fully_reshardable(self, *_a, **_kw):
            raise AssertionError("sharded_param_state_fully_reshardable must not be called (allocates Adam moments)")

        def get_parameter_state_dp_zero(self, *_a, **_kw):
            raise AssertionError("get_parameter_state_dp_zero must not be called (allocates Adam moments)")

        def load_parameter_state_from_fully_reshardable(self, state):
            self.loaded_param_state = state

    p_bf16 = torch.nn.Parameter(torch.zeros((2, 4), dtype=torch.bfloat16))
    captured_requests: list[dict] = []
    saved_fp32 = torch.arange(8, dtype=torch.float32).reshape(2, 4) * 0.01 + 1e-6

    def _fake_load_dc(req, _path):
        captured_requests.append(req)
        return {"optimizer": {"param_state": {0: {"param": saved_fp32}}}}

    fake_verl_dc = types.ModuleType("verl.workers.engine.megatron.utils.dist_checkpointing")
    fake_verl_dc.load_dist_checkpointing = _fake_load_dc
    fake_verl_mu = types.ModuleType("verl.workers.engine.megatron.utils.megatron_utils")
    fake_verl_mu.unwrap_model = lambda m: m

    meg_mod = types.ModuleType("megatron")
    meg_mod.__path__ = []
    core_mod = types.ModuleType("megatron.core")
    core_mod.__path__ = []
    core_mod.mpu = _FakeMpu
    dc_pkg = types.ModuleType("megatron.core.dist_checkpointing")
    dc_pkg.__path__ = []
    dict_utils_mod = types.ModuleType("megatron.core.dist_checkpointing.dict_utils")
    dict_utils_mod.nested_values = lambda d: [
        v for sub in d.values() for v in (sub.values() if isinstance(sub, dict) else [sub])
    ]
    mapping_mod = types.ModuleType("megatron.core.dist_checkpointing.mapping")
    mapping_mod.ShardedBase = _FakeShardedTensor
    mapping_mod.ShardedTensorFactory = type("_UnusedFactory", (), {})
    dc_utils_mod = types.ModuleType("megatron.core.dist_checkpointing.utils")
    dc_utils_mod.extract_sharded_tensors_and_factories = lambda sd: (sd, {})
    opt_pkg = types.ModuleType("megatron.core.optimizer")
    opt_pkg.__path__ = []
    distrib_mod = types.ModuleType("megatron.core.optimizer.distrib_optimizer")
    distrib_mod.DistributedOptimizer = _FakeDistribOptimizer
    f16_mod = types.ModuleType("megatron.core.optimizer.optimizer")
    f16_mod.Float16OptimizerWithFloat16Params = type("_UnusedF16", (), {})
    tf_pkg = types.ModuleType("megatron.core.transformer")
    tf_pkg.__path__ = []
    tf_utils_mod = types.ModuleType("megatron.core.transformer.utils")
    tf_utils_mod.sharded_state_dict_default = lambda *a, **k: {}

    for name, mod in {
        "megatron": meg_mod,
        "megatron.core": core_mod,
        "megatron.core.mpu": _FakeMpu,
        "megatron.core.dist_checkpointing": dc_pkg,
        "megatron.core.dist_checkpointing.dict_utils": dict_utils_mod,
        "megatron.core.dist_checkpointing.mapping": mapping_mod,
        "megatron.core.dist_checkpointing.utils": dc_utils_mod,
        "megatron.core.optimizer": opt_pkg,
        "megatron.core.optimizer.distrib_optimizer": distrib_mod,
        "megatron.core.optimizer.optimizer": f16_mod,
        "megatron.core.transformer": tf_pkg,
        "megatron.core.transformer.utils": tf_utils_mod,
        "verl.workers.engine.megatron.utils.dist_checkpointing": fake_verl_dc,
        "verl.workers.engine.megatron.utils.megatron_utils": fake_verl_mu,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    chunk = SimpleNamespace(
        sharded_state_dict=lambda metadata=None: {
            "w": _FakeShardedTensor(key="decoder.layers.0.linear_qkv.weight", data=p_bf16, dtype=p_bf16.dtype)
        }
    )
    opt = _FakeDistribOptimizer(p_bf16)
    spec = OptimizerCheckpointSpec(
        optim_dist_path=tmp_path,
        content_metadata={"distrib_optim_sharding_type": "fully_reshardable", "optim_has_fp32_master_weights": True},
        use_distributed_optimizer=True,
        sharding_type="fully_reshardable",
        transformer_config={},
    )
    populated = load_optimizer_master_weights([chunk], opt, spec)
    assert p_bf16 in populated
    req_param_state = captured_requests[-1]["optimizer"]["param_state"]
    assert list(req_param_state[0].keys()) == ["param"]
    assert req_param_state[0]["param"].key == "optimizer.state.param.decoder.layers.0.linear_qkv.weight"
    assert req_param_state[0]["param"].data.shape == (2, 4)
    assert req_param_state[0]["param"].data.dtype == torch.float32


def test_has_hf_weight_files_safetensors_only_and_bin_fallback_handling(monkeypatch, tmp_path: Path):
    # 1. _has_hf_weight_files only accepts Bridge-readable safetensors files, rejecting .bin-only dirs.
    bin_dir = tmp_path / "bin_only"
    bin_dir.mkdir()
    (bin_dir / "pytorch_model.bin").write_bytes(b"stub")
    (bin_dir / "pytorch_model.bin.index.json").write_text("{}", encoding="utf-8")
    assert megatron_model_merger._has_hf_weight_files(bin_dir) is False

    sharded_st_dir = tmp_path / "sharded_st"
    sharded_st_dir.mkdir()
    (sharded_st_dir / "model-00001-of-00002.safetensors").write_bytes(b"stub")
    assert megatron_model_merger._has_hf_weight_files(sharded_st_dir) is True

    # 2. When all conversion tasks are populated by optimizer/dist_ckpt, bridge.load_hf_weights is skipped
    #    entirely (even when --base_model_path only contains pytorch_model.bin!).
    ckpt_dir = tmp_path / "actor"
    hf_ckpt_dir = ckpt_dir / "model" / "huggingface"
    hf_ckpt_dir.mkdir(parents=True)
    (hf_ckpt_dir / "pytorch_model.bin").write_bytes(b"stub")

    p_populated = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16), requires_grad=True)
    p_frozen = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16), requires_grad=False)

    load_hf_calls: list[str] = []
    monkeypatch.setattr(megatron_model_merger, "load_optimizer_master_weights", lambda *_a: {p_populated})

    def _make_task(weight, name: str, hf_param: str):
        return SimpleNamespace(
            param_weight=weight,
            global_param_name=name,
            param_name=name,
            mapping=SimpleNamespace(hf_param=hf_param),
        )

    merger = MegatronModelMerger.__new__(MegatronModelMerger)
    merger._checkpoint_loaded = False
    merger._reconstruct_fp32_master = True
    merger._optim_spec = SimpleNamespace()
    merger.optimizer = SimpleNamespace()
    merger.models = ["m0"]
    merger.config = SimpleNamespace(local_dir=str(ckpt_dir), base_model_path=str(bin_dir), is_value_model=False)
    merger.bridge = SimpleNamespace(
        load_hf_weights=lambda _m, path, **_k: load_hf_calls.append(path),
        get_conversion_tasks=lambda _m: [_make_task(p_populated, "decoder.q.weight", "model.q.weight")],
    )
    merger._ensure_checkpoint_loaded()
    assert load_hf_calls == []

    # 3. Unpopulated frozen task with .bin-only model/huggingface/ does NOT shadow valid safetensors --base_model_path!
    merger._checkpoint_loaded = False
    merger.config = SimpleNamespace(local_dir=str(ckpt_dir), base_model_path=str(sharded_st_dir), is_value_model=False)
    merger.bridge = SimpleNamespace(
        load_hf_weights=lambda _m, path, **_k: load_hf_calls.append(path),
        get_conversion_tasks=lambda _m: [
            _make_task(p_populated, "decoder.q.weight", "model.q.weight"),
            _make_task(p_frozen, "decoder.frozen.weight", "model.frozen.weight"),
        ],
    )
    merger._ensure_checkpoint_loaded()
    assert load_hf_calls == [str(sharded_st_dir)]

    # 4. Unpopulated frozen task when ONLY .bin weights exist raises a clear ValueError mentioning .bin & safetensors!
    merger._checkpoint_loaded = False
    merger.config = SimpleNamespace(local_dir=str(ckpt_dir), base_model_path=str(bin_dir), is_value_model=False)
    with pytest.raises(ValueError, match="SafeTensorsStateSource"):
        merger._ensure_checkpoint_loaded()
