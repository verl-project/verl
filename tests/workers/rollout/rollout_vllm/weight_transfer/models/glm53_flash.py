# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-ascend tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_glm_ipc.py
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Offline GLM-5.3-Flash text fixture for testing verl's vLLM rollout."""

import torch


def rollout_kwargs(device: str) -> dict:
    if device != "npu":
        return {}
    # Ascend expands the TP1 hybrid cache page to 4352 tokens. With a
    # 1024-token limit the sparse MLA table has 34 columns but only 8 slots.
    # Match verl's RL rollout so SFA retains kv_b_proj after building W_UK_T
    # and W_UV, even on the cold reference without a transfer backend.
    return {"block_size": 128, "max_model_len": 16384, "additional_config": {"rl_config": {"enabled": True}}}


def model_config():
    from transformers import Glm5NextConfig, Glm5NextTextConfig

    # Keep production widths and one KDA/KDA/KDA/SFA group, including the first MoE.
    text = Glm5NextTextConfig(
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["indexed_attention"],
        mlp_layer_types=["dense"] * 3 + ["sparse"],
        indexer_types=["full"] * 4,
        first_k_dense_replace=3,
        n_routed_experts=8,
        num_nextn_predict_layers=0,
        index_kpool=4,
        index_kpool_compress=True,
        indexer_rope_interleave=True,
        mla_use_nope=True,
        mhc=True,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        moe_router_dtype="float32",
        dtype="bfloat16",
    )
    return Glm5NextConfig(text_config=text, architectures=["Glm5NextForCausalLM"], dtype="bfloat16")


def checkpoint_shapes(config) -> dict[str, tuple[int, ...]]:
    from transformers import Glm5NextTextModel

    text = config.text_config
    with torch.device("meta"):
        model = Glm5NextTextModel(text)

    # state_dict includes the persistent router correction bias, unlike named_parameters.
    shapes = {"lm_head.weight": (text.vocab_size, text.hidden_size)}
    for key, tensor in model.state_dict(prefix="model.").items():
        name = key.replace(".attn_hc.", ".hc_attn_").replace(".ffn_hc.", ".hc_ffn_").replace(".forget_gate.", ".")
        if name.endswith(".self_attn.conv1d.weight"):
            for proj, part in zip("qkv", tensor.chunk(3), strict=True):
                shapes[name.replace("conv1d", f"{proj}_conv1d")] = tuple(part.shape)
        elif name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            base, proj = name.rsplit(".", 1)
            projections = ("gate_proj", "up_proj") if proj == "gate_up_proj" else ("down_proj",)
            for expert, weights in enumerate(tensor.unbind()):
                for suffix, part in zip(projections, weights.chunk(len(projections)), strict=True):
                    shapes[f"{base}.{expert}.{suffix}.weight"] = tuple(part.shape)
        else:
            shapes[name] = tuple(tensor.shape)
    return shapes
