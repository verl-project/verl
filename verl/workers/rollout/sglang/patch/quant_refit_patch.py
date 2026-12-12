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

Bridges SGLang's ``begin_weight_update`` / ``end_weight_update`` session with
CUDA-graph-preserving staging and post-load reprocessing for MXFP8/MXFP4 layers
(whose quant methods do not implement ``restore_weights_before_loading`` and
whose ``process_weights_after_loading`` would otherwise rebind tensors captured
by CUDA graphs).
"""

from collections.abc import Iterable

import torch

REFIT_LOADER_FQN = "verl.workers.rollout.sglang.patch.quant_refit_patch.load_and_reprocess"
LOADER_FQN = REFIT_LOADER_FQN
_SYNC_FP8_ATTR = "_verl_sglang_fp8_refit_staged"
_SYNC_FP4_ATTR = "_verl_sglang_fp4_refit_staged"
_SYNC_ABORTED_ATTR = "_verl_sglang_quant_refit_aborted"
_POSTPROCESS_PATCHED = False


def _install_postprocess_hook() -> None:
    """Wrap ``DefaultModelLoader.postprocess_weights`` once so ``end_weight_update``
    finalizes staged MXFP8/MXFP4 layers in place instead of running raw
    ``process_weights_after_loading`` over them."""
    global _POSTPROCESS_PATCHED
    if _POSTPROCESS_PATCHED:
        return

    from sglang.srt.model_loader import loader as sglang_loader

    from verl.workers.rollout.sglang.patch.fp4_refit_patch import _is_mxfp4_moe
    from verl.workers.rollout.sglang.patch.fp8_refit_patch import _is_mxfp8_linear, _is_mxfp8_moe

    orig_postprocess = sglang_loader.DefaultModelLoader.postprocess_weights

    def _postprocess_weights(model: torch.nn.Module, target_device) -> None:
        aborted = model.__dict__.pop(_SYNC_ABORTED_ATTR, False)
        staged = _SYNC_FP8_ATTR in model.__dict__
        if not staged and not aborted:
            orig_postprocess(model, target_device)
            return

        if staged:
            try:
                _finish_sync(model)
            except BaseException:
                _abandon_sync(model)
                raise

        if sglang_loader.QuantizedRLModelLoader.is_reload_scenario(model):
            return
        for module, quant_method in sglang_loader._modules_with_quant_method(model):
            if _is_mxfp8_linear(module) or _is_mxfp8_moe(module) or _is_mxfp4_moe(module):
                continue
            with sglang_loader.device_loading_context(module, target_device):
                quant_method.process_weights_after_loading(module)
        sglang_loader.finalize_gfx115_weight_padding(model)

    sglang_loader.DefaultModelLoader.postprocess_weights = staticmethod(_postprocess_weights)
    _POSTPROCESS_PATCHED = True


def load_and_reprocess(model: torch.nn.Module, named_tensors: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Load one SGLang quantized-refit bucket; ``end_weight_update`` finalizes layouts once per sync."""
    from verl.workers.rollout.sglang.patch.fp4_refit_patch import stage_mxfp4_moe_params
    from verl.workers.rollout.sglang.patch.fp8_refit_patch import stage_mxfp8_moe_scales

    _install_postprocess_hook()
    named_tensors = list(named_tensors)
    try:
        if named_tensors:
            model.__dict__.pop(_SYNC_ABORTED_ATTR, None)
            if _SYNC_FP8_ATTR not in model.__dict__:
                model.__dict__[_SYNC_FP8_ATTR] = stage_mxfp8_moe_scales(model)
                model.__dict__[_SYNC_FP4_ATTR] = stage_mxfp4_moe_params(model)
            model.load_weights(named_tensors)
    except BaseException:
        _abandon_sync(model)
        raise


def _abandon_sync(model: torch.nn.Module) -> None:
    """Restore CUDA-graph-captured storage after a failed bucket or finalize request."""
    from verl.workers.rollout.sglang.patch.fp4_refit_patch import restore_mxfp4_live

    for module, scale_name, live in model.__dict__.pop(_SYNC_FP8_ATTR, ()):
        getattr(module, scale_name).data = live
    restore_mxfp4_live(model.__dict__.pop(_SYNC_FP4_ATTR, ()))
    model.__dict__[_SYNC_ABORTED_ATTR] = True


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
