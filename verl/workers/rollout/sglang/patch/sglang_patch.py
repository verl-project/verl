# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""Temporary monkey-patches and issue workarounds for upstream SGLang."""

from __future__ import annotations

import multiprocessing as mp
import os
from typing import Any, Optional

import torch

from verl.utils.distributed.device import get_device_capability


# patch to avoid issue https://github.com/sgl-project/sglang/issues/6723
def _set_envs_and_config(server_args) -> None:
    from sglang.srt.utils import (
        assert_pkg_version,
        is_cuda,
        set_prometheus_multiproc_dir,
        set_ulimit,
    )

    # Set global environments
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["NCCL_CUMEM_ENABLE"] = "0"
    os.environ["NCCL_NVLS_ENABLE"] = str(int(server_args.enable_nccl_nvls))
    os.environ["TORCH_NCCL_AVOID_RECORD_STREAMS"] = "1"
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "4"
    os.environ["CUDA_MODULE_LOADING"] = "AUTO"
    # Enable faulthandler in subprocesses
    os.environ["PYTHONFAULTHANDLER"] = "1"

    # Set prometheus env vars
    if server_args.enable_metrics:
        set_prometheus_multiproc_dir()

    # Set ulimit
    set_ulimit()

    # Check flashinfer version
    if server_args.attention_backend == "flashinfer":
        assert_pkg_version(
            "flashinfer_python",
            "0.2.5",
            "Please uninstall the old version and reinstall the latest version by following the instructions at https://docs.flashinfer.ai/installation.html.",
        )
    if is_cuda():
        try:
            # For sglang 0.5.12 and sglang_kernel > 0.4.2, naming is sglang_kernel
            assert_pkg_version(
                "sglang_kernel",
                "0.1.1",
                "Please reinstall the latest version with `pip install follow https://sgl-project.github.io/get_started/install.html#for-cuda-13`",
            )
        except Exception:
            assert_pkg_version(
                "sgl_kernel",
                "0.1.1",
                "Please reinstall the latest version with `pip install sgl-kernel --force-reinstall`",
            )

    # Set mp start method
    mp.set_start_method("spawn", force=True)


def apply_sglang_envs_patch() -> None:
    """Replace ``sglang.srt.entrypoints.engine._set_envs_and_config`` (sglang#6723)."""
    import sglang.srt.entrypoints.engine

    sglang.srt.entrypoints.engine._set_envs_and_config = _set_envs_and_config


def default_moe_runner_backend(quantization: Optional[str], engine_kwargs: Any, hf_config: Any = None) -> Optional[str]:
    """MoE runner verl asks SGLang for when the user leaves it to ``auto``; None keeps SGLang's choice.

    On Blackwell (compute capability 10.x) SGLang resolves ``moe_runner_backend="auto"`` to ``flashinfer_trtllm``
    for unquantized Qwen3-MoE- and DeepSeek-family checkpoints when no ``moe_a2a_backend`` is set. That runner keeps
    bf16 expert weights in a block layout, and ``update_weights_from_tensor`` restores the load-time shape only for
    ``flashinfer_trtllm_routed``, so the first weight sync fails in ``FusedMoE._load_w13`` and the scheduler exits
    (sgl-project/sglang#27787, still in sglang 0.5.21). Under the same conditions verl asks for the Triton runner,
    which SGLang's unquantized MoE method falls back to everywhere else and which takes weight updates. A quantized
    rollout or checkpoint uses SGLang's quantized MoE methods instead and is left alone.
    """
    if engine_kwargs.get("moe_runner_backend") not in (None, "auto"):
        return None  # the user picked a runner
    if engine_kwargs.get("moe_a2a_backend") not in (None, "none"):
        return None  # with an a2a backend SGLang does not pick flashinfer_trtllm
    if quantization is not None or getattr(hf_config, "quantization_config", None) is not None:
        return None  # quantized rollout or checkpoint: not the bf16 path
    if torch.version.hip is not None:
        return None
    major, _ = get_device_capability()
    return "triton" if major == 10 else None
