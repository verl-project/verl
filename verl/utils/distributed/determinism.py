# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""Determinism and batch-invariance helpers shared by training and rollout workers."""

import importlib
import os
import random

import numpy as np
import torch

from verl.utils.distributed.device import (
    BATCH_INVARIANT_ENV,
    is_npu_available,
)
from verl.utils.distributed.device import manual_seed as device_manual_seed
from verl.utils.distributed.device import manual_seed_all as device_manual_seed_all


def enable_full_determinism(seed: int):
    """Helper function for reproducibility in distributed training and rollout.

    See https://pytorch.org/docs/stable/notes/randomness.html for details.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    os.environ["NCCL_DETERMINISTIC"] = "1"
    os.environ["NCCL_ALGO"] = "Ring"
    os.environ["NCCL_PROTO"] = "Simple"
    # flash-attn's Triton cross-entropy kernel (used by logprobs_from_logits to
    # compute log_probs) has a non-deterministic reduction that is NOT covered by
    # FLASH_ATTENTION_DETERMINISTIC (only governs attention kernels' backward) nor
    # by torch.use_deterministic_algorithms (Triton custom ops don't trigger
    # warn_only). Force the pure-PyTorch log_softmax+gather path instead.
    os.environ.setdefault("VERL_DISABLE_FLASH_ATTN_CE", "1")
    if is_npu_available:
        # The environment variable required to enable deterministic mode on Ascend NPUs.
        os.environ["HCCL_DETERMINISTIC"] = "true"
        os.environ["CLOSE_MATMUL_K_SHIFT"] = "1"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device_manual_seed(seed)
    device_manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    # Enable CUDNN deterministic mode
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False


# vLLM registers backend kernels for these on SM80-family GPUs and ROCm. Without a backend kernel autograd
# differentiates their composite decomposition; with one it uses their own formulas, which call
# aten::linear_backward / aten::matmul_backward, and those have no CUDA kernel, so backward fails.
_SKIPPED_VLLM_OVERRIDES = ("aten::linear", "aten::matmul")


def enable_batch_invariance():
    """Install vLLM's batch-invariant kernel overrides in this process.

    ``init_batch_invariance()`` replaces softmax, log_softmax, mean, bmm (and mm/addmm on SM80) with the
    batch-invariant kernels a rollout under ``VLLM_BATCH_INVARIANT=1`` uses and pins TF32 and cuBLASLt
    the same way. Its ``aten::linear``/``aten::matmul`` overrides are skipped: they break backward
    (``aten::linear_backward``/``aten::matmul_backward`` have no CUDA kernel). Without them linear and
    matmul decompose into the overridden mm/addmm/bmm, so forward and backward stay on the invariant kernels.

    It also writes vLLM's NCCL profile into ``os.environ``; the training communicators are created after
    this call and that profile would throttle them, so every env change is reverted and
    ``BATCH_INVARIANT_ENV`` (which main_ppo already exports) is written back. vLLM 0.29-0.31 also assign
    ``torch.bmm`` to a kernel launch without autograd; the ``aten::bmm`` override keeps the invariant
    kernel, so the original ``torch.bmm`` is restored.
    """
    try:
        batch_invariant = importlib.import_module("vllm.model_executor.determinism.batch_invariant")
    except ImportError as e:
        raise ImportError(
            "batch_invariant needs a vLLM that provides vllm.model_executor.determinism.batch_invariant"
        ) from e

    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    before = dict(os.environ)
    bmm = torch.bmm
    impl = torch.library.Library.impl

    def impl_with_autograd(lib, op_name, *args, **kwargs):
        if lib.ns != "aten" or op_name not in _SKIPPED_VLLM_OVERRIDES:
            return impl(lib, op_name, *args, **kwargs)

    torch.library.Library.impl = impl_with_autograd
    try:
        batch_invariant.init_batch_invariance()
    finally:
        torch.library.Library.impl = impl
    torch.bmm = bmm
    if not batch_invariant._batch_invariant_MODE:
        raise RuntimeError(
            "vLLM did not install its batch-invariant kernels: its cached envs read VLLM_BATCH_INVARIANT as unset; "
            "export it before vLLM is first imported in this process"
        )
    for op in _SKIPPED_VLLM_OVERRIDES:
        for key in ("CPU", "CUDA", "XPU"):
            if torch._C._dispatch_has_kernel_for_dispatch_key(op, key):
                raise RuntimeError(
                    f"{op} has a {key} kernel (vLLM's batch-invariant install ran before verl's), so backward would "
                    "fail; call enable_batch_invariance() before anything else initializes vLLM batch invariance"
                )
    for key in set(before) | set(os.environ):
        if os.environ.get(key) != before.get(key):
            if key in before:
                os.environ[key] = before[key]
            else:
                del os.environ[key]
    os.environ.update(BATCH_INVARIANT_ENV)
