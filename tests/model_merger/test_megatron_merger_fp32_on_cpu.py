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
