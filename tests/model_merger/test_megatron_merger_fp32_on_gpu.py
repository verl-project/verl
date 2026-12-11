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
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, Qwen2Config

pytest.importorskip("megatron.core")
pytest.importorskip("megatron.bridge")

from megatron.core import mpu, parallel_state  # noqa: E402
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer  # noqa: E402

from verl.model_merger import base_model_merger  # noqa: E402
from verl.model_merger.base_model_merger import ModelMergerConfig  # noqa: E402
from verl.model_merger.megatron_model_merger import MegatronModelMerger  # noqa: E402
from verl.workers.engine.megatron.models.bridge import AutoBridge  # noqa: E402
from verl.workers.engine.megatron.models.bridge_checkpoint import build_conversion_model  # noqa: E402
from verl.workers.engine.megatron.utils.dist_checkpointing import save_dist_checkpointing  # noqa: E402
from verl.workers.engine.megatron.utils.megatron_utils import unwrap_model  # noqa: E402


def _load_safetensors_dir(model_dir: Path) -> dict[str, torch.Tensor]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        out: dict[str, torch.Tensor] = {}
        for shard_name in sorted(set(index["weight_map"].values())):
            with safe_open(str(model_dir / shard_name), framework="pt", device="cpu") as f:
                for key in f.keys():
                    out[key] = f.get_tensor(key)
        return out
    with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        return {key: f.get_tensor(key) for key in f.keys()}


@pytest.fixture
def single_rank_nccl(tmp_path: Path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for Megatron dist_checkpointing optimizer test")
    saved_env = {key: os.environ.get(key) for key in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")}
    torch.cuda.set_device(0)
    init_file = tmp_path / "nccl_init_store"
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method=f"file://{init_file}", rank=0, world_size=1)
    try:
        yield
    finally:
        parallel_state.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@pytest.mark.parametrize(
    ("use_distributed_optimizer", "sharding_type", "save_model_dist_ckpt"),
    [
        (True, "dp_reshardable", True),
        (True, "fully_reshardable", False),
        (False, None, True),
    ],
)
def test_megatron_model_merger_reconstructs_exact_fp32_master_weights_from_optimizer_ckpt(
    monkeypatch,
    tmp_path: Path,
    single_rank_nccl,
    use_distributed_optimizer: bool,
    sharding_type: str | None,
    save_model_dist_ckpt: bool,
):
    monkeypatch.setattr(base_model_merger, "hf_processor", lambda *a, **k: None)
    monkeypatch.setattr(base_model_merger, "hf_tokenizer", lambda *a, **k: None)
    # Keep process group alive between simulated save and MegatronModelMerger invocation in one process.
    monkeypatch.setattr(MegatronModelMerger, "cleanup", lambda self: parallel_state.destroy_model_parallel())

    ckpt_dir = tmp_path / "actor_ckpt"
    hf_cfg_dir = ckpt_dir / "model" / "huggingface"
    hf_cfg_dir.mkdir(parents=True)

    cfg = Qwen2Config(
        architectures=["Qwen2ForCausalLM"],
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        tie_word_embeddings=False,
    )
    cfg.save_pretrained(hf_cfg_dir)
    # Create an initial BF16 HF model on disk (matches default use_mbridge=True save_contents).
    init_hf_model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    init_hf_model.save_pretrained(hf_cfg_dir)

    bridge = AutoBridge.from_hf_pretrained(str(hf_cfg_dir))
    models = build_conversion_model(
        bridge,
        pp_size=1,
        wrap_with_ddp=True,
        use_distributed_optimizer=use_distributed_optimizer,
        bf16=True,
    )
    bridge.load_hf_weights(models, str(hf_cfg_dir))

    # Build a real Adam optimizer with non-default LR/WD and run a step so Adam moments exist on disk.
    opt_cfg = OptimizerConfig(
        optimizer="adam",
        lr=3.7e-5,
        min_lr=1.0e-6,
        weight_decay=0.05,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_distributed_optimizer=use_distributed_optimizer,
    )
    train_opt = get_megatron_optimizer(config=opt_cfg, model_chunks=models)

    # Populate synthetic gradients and run one Adam step so exp_avg / exp_avg_sq are allocated & non-zero.
    for chunk in models:
        for p in chunk.parameters():
            grad_attr = "main_grad" if hasattr(p, "main_grad") and p.main_grad is not None else "grad"
            if grad_attr == "main_grad":
                p.main_grad.normal_(mean=0.0, std=1e-2)
            else:
                p.grad = torch.randn_like(p) * 1e-2
    ok, _, _ = train_opt.step()
    assert ok

    # Inject deterministic sub-BF16-ULP FP32 offsets into every FP32 master parameter in the optimizer,
    # while leaving the BF16 module parameters rounded to BF16!
    subs = getattr(train_opt, "chained_optimizers", [train_opt])
    injected = 0
    for sub in subs:
        if use_distributed_optimizer:
            groups = sub.shard_fp32_from_float16_groups
        else:
            groups = sub.fp32_from_float16_groups
        for group in groups:
            for master_param in group:
                assert master_param.dtype == torch.float32
                base_bf16 = master_param.detach().to(torch.bfloat16).to(torch.float32)
                # 1e-5 perturbation around ~0.05-1.0 collapses under .to(bfloat16) for most elements.
                ar = (
                    torch.arange(master_param.numel(), device=master_param.device, dtype=torch.float32) % 17 - 8
                ) * 3e-6
                master_param.data.copy_(base_bf16 + 0.046875 + ar.reshape_as(master_param))
                injected += 1
    assert injected > 0

    # Sync narrowed BF16 copy into module params so model/dist_ckpt only contains BF16-rounded values.
    if hasattr(train_opt, "_copy_main_params_to_model_params"):
        train_opt._copy_main_params_to_model_params()
    else:
        for sub in subs:
            sub._copy_main_params_to_model_params()

    # Capture ground-truth expected FP32 HF export directly from the live training optimizer before teardown.
    from verl.workers.engine.megatron.models.bridge_checkpoint import export_fp32_master_hf_weights

    expected_fp32_hf = {
        name: tensor.detach().cpu().clone()
        for name, tensor in export_fp32_master_hf_weights(bridge, models, train_opt, cpu=True)
    }
    assert any(not torch.equal(t, t.to(torch.bfloat16).to(torch.float32)) for t in expected_fp32_hf.values()), (
        "Sub-BF16-ULP signal must differ from BF16-rounded weights"
    )

    # Save v2 checkpoint layout (optional model/dist_ckpt + mandatory optimizer/dist_ckpt + transformer_config.json).
    metadata: dict[str, object] = {"singleton_local_shards": False, "chained_optim_avoid_prefix": True}
    if use_distributed_optimizer:
        assert sharding_type is not None
        metadata["distrib_optim_sharding_type"] = sharding_type

    unwrapped = [unwrap_model(m) for m in models]
    model_meta = dict(metadata)
    model_meta["dp_cp_group"] = mpu.get_data_parallel_group(with_context_parallel=True)
    model_sharded_sd = {"model": unwrapped[0].sharded_state_dict(metadata=model_meta)}

    optim_sd = {"optimizer": train_opt.sharded_state_dict(model_sharded_sd, is_loading=False, metadata=metadata)}

    if save_model_dist_ckpt:
        model_dist_dir = ckpt_dir / "model" / "dist_ckpt"
        model_dist_dir.mkdir(parents=True, exist_ok=True)
        save_dist_checkpointing(
            sharded_state_dict=model_sharded_sd,
            ckpt_path=str(model_dist_dir),
            async_save=False,
            content_metadata=metadata,
        )

    optim_dist_dir = ckpt_dir / "optimizer" / "dist_ckpt"
    optim_dist_dir.mkdir(parents=True, exist_ok=True)
    save_dist_checkpointing(
        sharded_state_dict=optim_sd,
        ckpt_path=str(optim_dist_dir),
        async_save=False,
        content_metadata=metadata,
    )
    (ckpt_dir / "transformer_config.json").write_text(
        json.dumps(
            {
                "tensor_model_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "expert_model_parallel_size": 1,
                "expert_tensor_parallel_size": 1,
                "sequence_parallel": False,
                "bf16": True,
                "fp16": False,
            }
        ),
        encoding="utf-8",
    )

    del train_opt, models
    parallel_state.destroy_model_parallel()

    # Now run MegatronModelMerger with --dtype fp32 and verify bit-exact FP32 master reconstruction
    # AND zero Adam moment state allocation on the conversion optimizer!
    out_fp32 = tmp_path / "merged_fp32"
    merger_fp32 = MegatronModelMerger(
        ModelMergerConfig(
            operation="merge",
            backend="megatron",
            local_dir=str(ckpt_dir),
            hf_model_config_path=str(hf_cfg_dir),
            target_dir=str(out_fp32),
            export_dtype="fp32",
        )
    )
    try:
        streamed = dict(merger_fp32.iter_hf_tensors())
        assert set(streamed.keys()) == set(expected_fp32_hf.keys())
        for key, ref in expected_fp32_hf.items():
            assert streamed[key].dtype == torch.float32
            assert torch.equal(streamed[key], ref), f"Mismatch in streamed FP32 master weight {key}"

        for sub in getattr(merger_fp32.optimizer, "chained_optimizers", [merger_fp32.optimizer]):
            assert all(len(v) == 0 for v in sub.optimizer.state.values()), (
                "Conversion optimizer should not allocate exp_avg/exp_avg_sq moment tensors"
            )

        merger_fp32.merge_and_save()
    finally:
        merger_fp32.cleanup()

    saved_fp32 = _load_safetensors_dir(out_fp32)
    assert set(saved_fp32.keys()) == set(expected_fp32_hf.keys())
    for key, ref in expected_fp32_hf.items():
        assert saved_fp32[key].dtype == torch.float32
        assert torch.equal(saved_fp32[key], ref), f"Mismatch in saved FP32 safetensors {key}"
    assert AutoConfig.from_pretrained(out_fp32).dtype == torch.float32

    # Verify operation="test" passes at exact FP32 tolerance against out_fp32!
    tester_fp32 = MegatronModelMerger(
        ModelMergerConfig(
            operation="test",
            backend="megatron",
            local_dir=str(ckpt_dir),
            hf_model_config_path=str(hf_cfg_dir),
            test_hf_dir=str(out_fp32),
            export_dtype="fp32",
        )
    )
    try:
        tester_fp32.merge_and_save()
    finally:
        tester_fp32.cleanup()
