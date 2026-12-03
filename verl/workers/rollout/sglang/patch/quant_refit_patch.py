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
"""SGLang bucket-aware quantized weight-refit loader.

Temporary workaround until SGLang supports native quantized weight reload
(analogous to vLLM's ``start_reload`` / ``finish_reload``) without clobbering
post-processed MXFP8/MXFP4 layouts or CUDA-graph-captured parameter storage.
"""

from collections.abc import Iterable

import torch

REFIT_LOADER_FQN = "verl.workers.rollout.sglang.patch.quant_refit_patch.load_and_reprocess"
LOADER_FQN = REFIT_LOADER_FQN
FINALIZE_MARKER = "__verl_sglang_quant_refit_finalize__"
_SYNC_FP8_ATTR = "_verl_sglang_fp8_refit_staged"
_SYNC_FP4_ATTR = "_verl_sglang_fp4_refit_staged"


def finalize_tensors() -> list[tuple[str, torch.Tensor]]:
    """Return the closing payload sent after the final weight-sync bucket."""
    return [(FINALIZE_MARKER, torch.zeros(1, dtype=torch.uint8))]


def load_and_reprocess(model: torch.nn.Module, named_tensors: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Load one SGLang quantized-refit bucket and finalize kernel layouts once per sync."""
    from verl.workers.rollout.sglang.patch.fp4_refit_patch import stage_mxfp4_moe_params
    from verl.workers.rollout.sglang.patch.fp8_refit_patch import stage_mxfp8_moe_scales

    named_tensors = list(named_tensors)
    finalize = any(name == FINALIZE_MARKER for name, _ in named_tensors)
    named_tensors = [(name, tensor) for name, tensor in named_tensors if name != FINALIZE_MARKER]
    try:
        if named_tensors:
            if _SYNC_FP8_ATTR not in model.__dict__:
                model.__dict__[_SYNC_FP8_ATTR] = stage_mxfp8_moe_scales(model)
                model.__dict__[_SYNC_FP4_ATTR] = stage_mxfp4_moe_params(model)
            model.load_weights(named_tensors)
        if finalize:
            _finish_sync(model)
    except BaseException:
        _abandon_sync(model)
        raise


def _abandon_sync(model: torch.nn.Module) -> None:
    """Restore CUDA-graph-captured storage after a failed bucket or finalize request."""
    from verl.workers.rollout.sglang.patch.fp4_refit_patch import restore_mxfp4_live

    for module, scale_name, live in model.__dict__.pop(_SYNC_FP8_ATTR, ()):
        getattr(module, scale_name).data = live
    restore_mxfp4_live(model.__dict__.pop(_SYNC_FP4_ATTR, ()))


def _finish_sync(model: torch.nn.Module) -> None:
    """Rebuild FP8/FP4 backend layouts after every bucket has been loaded."""
    from verl.workers.rollout.sglang.patch.fp4_refit_patch import reprocess_mxfp4_moe_layers
    from verl.workers.rollout.sglang.patch.fp8_refit_patch import (
        reprocess_mxfp8_layers,
        reprocess_mxfp8_moe_layers,
    )

    if _SYNC_FP8_ATTR not in model.__dict__:
        return
    fp8_staged = model.__dict__[_SYNC_FP8_ATTR]
    fp4_staged = model.__dict__.get(_SYNC_FP4_ATTR, ())
    reprocess_mxfp8_layers(model)
    reprocess_mxfp8_moe_layers(model, fp8_staged)
    reprocess_mxfp4_moe_layers(fp4_staged)
    del model.__dict__[_SYNC_FP8_ATTR]
    model.__dict__.pop(_SYNC_FP4_ATTR, None)
