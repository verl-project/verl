# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""RL training adapter for FSDPTurbo's native Kimi K3.1 DSA model."""

from importlib.util import find_spec

from .configuration_kimi_k31 import KimiK31Config, KimiLinearConfig

if find_spec("fsdp_turbo.models.kimi.kimi_k31") is not None:
    from fsdp_turbo.models.kimi.kimi_k31.dsa import (
        KimiK31ForConditionalGeneration as NativeKimiK31ForConditionalGeneration,
    )
else:
    from fsdp_turbo.models.kimi.kimi_k31_pro.dsa import (
        KimiK31ProForConditionalGeneration as NativeKimiK31ForConditionalGeneration,
    )


class KimiK31ForConditionalGeneration(NativeKimiK31ForConditionalGeneration):
    """Construct native DSA and freeze its discrete auxiliary indexer."""

    def __init__(self, config):
        # Checkpoint remote-code schemas predate the native model rename and
        # implementation-backend fields. Normalize through the selected native
        # schema without changing the checkpoint files or the rollout identity.
        if find_spec("fsdp_turbo.models.kimi.kimi_k31") is None and not isinstance(
            config.text_config, KimiLinearConfig
        ):
            original = config
            config = KimiK31Config(**original.to_dict())
            for source, target in (
                (original, config),
                (original.text_config, config.text_config),
                (original.vision_config, config.vision_config),
            ):
                target._attn_implementation = source._attn_implementation
        text = config.text_config
        dsa = text.dsa_config
        if dsa is None:
            raise ValueError("Kimi K3.1 requires text_config.dsa_config")
        full_layers = set(text.linear_attn_config["full_attn_layers"])
        if set(dsa["dsa_layers"]) != full_layers:
            raise ValueError("K3.1 DSA layers must match the non-KDA layers")
        if dsa.get("index_topk_freq", 1) != 1:
            raise ValueError("This training adapter requires an indexer on each DSA layer")
        if dsa.get("index_rope_dim", 0) != 0 or dsa.get("indexer_use_fp8", False):
            raise ValueError("The native training path requires a BF16 NoPE indexer")
        super().__init__(config)
        for index, layer in enumerate(self.language_model.model.layers):
            if index + 1 in full_layers:
                # Keep the existing RL policy: no auxiliary indexer loss is
                # added to PPO/GRPO, and indexer weights stay fixed.
                layer.self_attn.indexer.requires_grad_(False)
