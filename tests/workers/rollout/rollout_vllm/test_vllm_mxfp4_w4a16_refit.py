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
"""End-to-end vLLM Marlin MXFP4 W4A16 rollout refit with CUDA graphs and padded experts."""

import gc
import json
import os

import pytest
import torch

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
pytest.importorskip("compressed_tensors")
pytest.importorskip("vllm")

from verl.workers.qat.compressed_tensors import (  # noqa: E402
    CompressedTensorsWeightQuantizer,
    build_compressed_tensors_config,
)
from verl.workers.rollout.vllm.patch.quant_patch import (  # noqa: E402
    apply_vllm_quant_patches,
    set_default_vllm_quantization_backends,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="Marlin MXFP4 W4A16 rollout requires an SM80+ CUDA GPU",
)

PROMPTS = [[11, 523, 97, 1024, 7], [3, 3, 3, 900, 41, 2049], [1500, 8, 77]]


def _build_small_qwen3_moe():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    # moe_intermediate_size=192 is deliberately not a multiple of 256 so Marlin rounds up
    # intermediate_size_per_partition and exercises direct-reload padding zero-fill across refits.
    config = Qwen3MoeConfig(
        vocab_size=4096,
        hidden_size=512,
        intermediate_size=1536,
        moe_intermediate_size=192,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        norm_topk_prob=True,
        max_position_embeddings=512,
        torch_dtype="bfloat16",
    )
    return Qwen3MoeForCausalLM(config)


def _export_quantized_weights(fp32_state: dict[str, torch.Tensor], ct_config: dict, scale: float = 1.0):
    use_gpu_export = torch.cuda.get_device_capability()[0] >= 9
    export_device = "cuda" if use_gpu_export else "cpu"
    inputs = [
        (
            name,
            (tensor.to(device=export_device, dtype=torch.float32) * scale)
            if ".experts." in name
            else tensor.to(device=export_device, dtype=torch.bfloat16),
        )
        for name, tensor in fp32_state.items()
    ]
    quantizer = CompressedTensorsWeightQuantizer(ct_config)
    if use_gpu_export:
        return [(k, v.contiguous()) for k, v in quantizer(inputs)]
    with torch.compiler.set_stance("force_eager"):
        return [(k, v.to("cuda").contiguous()) for k, v in quantizer(inputs)]


def _runner(llm):
    core = llm.llm_engine.engine_core
    core = getattr(core, "engine_core", core)
    return core.model_executor.driver_worker.worker.model_runner


def _moe_layers(model):
    return [
        module
        for module in model.modules()
        if hasattr(module, "quant_method") and hasattr(module.quant_method, "mxfp4_backend")
    ]


def _expert_storage_ptrs(model) -> dict[tuple[int, str], int]:
    ptrs = {}
    for idx, layer in enumerate(_moe_layers(model)):
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            ptrs[(idx, name)] = getattr(layer, name).untyped_storage().data_ptr()
    assert ptrs
    return ptrs


def _refit(llm, weights):
    from vllm.model_executor.model_loader.reload import finish_reload, start_reload

    runner = _runner(llm)
    model = runner.get_model()
    start_reload(model)
    for start in range(0, len(weights), 16):
        model.load_weights(weights[start : start + 16])
    finish_reload(model, runner.vllm_config.model_config, runner.device)


def _logprobs(llm):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=12, logprobs=0)
    outputs = llm.generate([{"prompt_token_ids": p} for p in PROMPTS], params, use_tqdm=False)
    return [[next(iter(lp.values())).logprob for lp in o.outputs[0].logprobs] for o in outputs]


def _set_reload_mode(monkeypatch, mode: str | None) -> None:
    import vllm.envs as vllm_envs

    if mode is None:
        monkeypatch.delenv("VLLM_RELOAD_MODE", raising=False)
    else:
        monkeypatch.setenv("VLLM_RELOAD_MODE", mode)
    if hasattr(vllm_envs.__getattr__, "cache_clear"):
        vllm_envs.__getattr__.cache_clear()


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def test_mxfp4_w4a16_marlin_direct_reload_matches_cold_load_under_cudagraphs(tmp_path, request, monkeypatch):
    from safetensors.torch import save_file
    from vllm import LLM
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        CompressedTensorsMoEMethod,
    )

    from verl.workers.rollout.vllm.patch.nvfp4_per_token_patch import clear_kv_cache

    request.addfinalizer(lambda: _set_reload_mode(monkeypatch, None))
    _set_reload_mode(monkeypatch, "direct")
    apply_vllm_quant_patches()

    torch.manual_seed(0)
    hf_model = _build_small_qwen3_moe()
    # Unpack transformers 5's 3D expert tensors if present so both HF save and trainer export see per-expert 2D weights.
    raw_state = hf_model.to(torch.float32).state_dict()
    fp32_state: dict[str, torch.Tensor] = {}
    for name, tensor in raw_state.items():
        if tensor.ndim == 3 and name.endswith(".experts.gate_up_proj"):
            prefix = name[: -len(".gate_up_proj")]
            for expert_id, expert_weight in enumerate(tensor):
                gate, up = expert_weight.chunk(2, dim=0)
                fp32_state[f"{prefix}.{expert_id}.gate_proj.weight"] = gate.contiguous()
                fp32_state[f"{prefix}.{expert_id}.up_proj.weight"] = up.contiguous()
        elif tensor.ndim == 3 and name.endswith(".experts.down_proj"):
            prefix = name[: -len(".down_proj")]
            for expert_id, expert_weight in enumerate(tensor):
                fp32_state[f"{prefix}.{expert_id}.down_proj.weight"] = expert_weight.contiguous()
        else:
            fp32_state[name] = tensor.contiguous()

    base_dir = tmp_path / "bf16_base"
    hf_model.to(torch.bfloat16).save_pretrained(base_dir)
    del hf_model

    ct_config = build_compressed_tensors_config(
        linear=None, moe="MXFP4", moe_activation="bf16", ignore=[], config_file=None
    )
    engine_kwargs: dict = {}
    set_default_vllm_quantization_backends(ct_config, engine_kwargs)
    assert engine_kwargs["moe_backend"] == "marlin"

    # 1. Cold-load a pre-quantized MXFP4 W4A16 checkpoint as the ground-truth Marlin reference.
    cold_dir = tmp_path / "cold_w4a16"
    cold_dir.mkdir()
    weights_v1 = _export_quantized_weights(fp32_state, ct_config, scale=1.0)
    save_file({k: v.cpu() for k, v in weights_v1}, str(cold_dir / "model.safetensors"))
    with open(base_dir / "config.json", encoding="utf-8") as f:
        hf_cfg = json.load(f)
    hf_cfg["quantization_config"] = ct_config
    with open(cold_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(hf_cfg, f)

    cold_llm = LLM(
        model=str(cold_dir),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=128,
        max_num_seqs=4,
        gpu_memory_utilization=0.08,
        enforce_eager=False,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]},
        enable_flashinfer_autotune=False,
        seed=0,
        moe_backend=engine_kwargs["moe_backend"],
    )
    expected_v1 = _logprobs(cold_llm)
    del cold_llm
    _free()

    # 2. Start rollout-style dummy engine with hf_overrides + CUDA graphs and refit 1.0 -> 1.35 -> 1.0 in place.
    rollout_llm = LLM(
        model=str(base_dir),
        skip_tokenizer_init=True,
        load_format="dummy",
        hf_overrides={"quantization_config": ct_config},
        dtype="bfloat16",
        max_model_len=128,
        max_num_seqs=4,
        gpu_memory_utilization=0.08,
        enforce_eager=False,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]},
        enable_flashinfer_autotune=False,
        seed=0,
        moe_backend=engine_kwargs["moe_backend"],
    )
    model = _runner(rollout_llm).get_model()
    clear_kv_cache(model)

    w4a16_cls = CompressedTensorsMoEMethod._verl_mxfp4_w4a16_method
    moe_modules = _moe_layers(model)
    assert len(moe_modules) == 2
    for layer in moe_modules:
        assert isinstance(layer.quant_method, w4a16_cls)
        assert layer.quant_method.mxfp4_backend in (Mxfp4MoeBackend.MARLIN, Mxfp4MoeBackend.BATCHED_MARLIN)

    initial_ptrs = _expert_storage_ptrs(model)

    _refit(rollout_llm, weights_v1)
    assert _expert_storage_ptrs(model) == initial_ptrs
    actual_v1 = _logprobs(rollout_llm)
    assert actual_v1 == expected_v1

    weights_v2 = _export_quantized_weights(fp32_state, ct_config, scale=1.35)
    _refit(rollout_llm, weights_v2)
    assert _expert_storage_ptrs(model) == initial_ptrs
    actual_v2 = _logprobs(rollout_llm)
    assert actual_v2 != expected_v1

    _refit(rollout_llm, weights_v1)
    assert _expert_storage_ptrs(model) == initial_ptrs
    actual_v1_restored = _logprobs(rollout_llm)
    assert actual_v1_restored == expected_v1

    del rollout_llm
    _free()
