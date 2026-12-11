# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Native K3.1 configuration exports with existing checkpoint loader aliases."""

from importlib.util import find_spec

if find_spec("fsdp_turbo.models.kimi.kimi_k31") is not None:
    from fsdp_turbo.models.kimi.kimi_k31.configuration_kimi_k31 import (
        KimiK31Config,
        KimiK31VisionConfig,
        KimiLinearConfig,
    )
else:
    from fsdp_turbo.models.kimi.kimi_k31_pro.configuration_kimi_k31_pro import (
        KimiK31ProConfig,
        KimiK31ProVisionConfig,
        KimiLinearConfig,
    )

    class KimiK31Config(KimiK31ProConfig):
        """Keep the existing RL/vLLM checkpoint identity on the renamed native model."""

        model_type = "kimi_k31"

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            # Transformers 5 may retain raw nested config dictionaries after
            # the parent's constructor; restore native configuration objects.
            if isinstance(self.text_config, dict):
                self.text_config = KimiLinearConfig(**self.text_config)
            if isinstance(self.vision_config, dict):
                self.vision_config = KimiK31ProVisionConfig(**self.vision_config)

    KimiK31VisionConfig = KimiK31ProVisionConfig

KimiK3Config = KimiK31Config
KimiK3VisionConfig = KimiK31VisionConfig
__all__ = ["KimiK31Config", "KimiK31VisionConfig", "KimiK3Config", "KimiK3VisionConfig", "KimiLinearConfig"]
