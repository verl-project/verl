# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team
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


import inspect
import logging
import math
import os
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from copy import copy
from functools import wraps

import torch

from verl.utils.distributed.device import is_torch_npu_available

logger = logging.getLogger(__name__)

_GLM52_PATCH_ENV = "VERL_VLLM_ASCEND_GLM52_PATCH"
_GLM52_PATCH_TRUTHY_VALUES = {"1", "true", "yes"}
_GLM52_PATCH_MARKER = "_verl_vllm_ascend_glm52_patched"


def normalize_deepseek_v4_weight_names(
    model: torch.nn.Module, weights: Iterable[tuple[str, torch.Tensor]]
) -> Iterable[tuple[str, torch.Tensor]]:
    """Translate Transformers DeepSeek V4 names for the Ascend weight loader."""
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) != "deepseek_v4":
        return weights

    replacements = (
        (".self_attn.q_a_proj.", ".self_attn.wq_a."),
        (".self_attn.kv_proj.", ".self_attn.wkv."),
        (".self_attn.kv_a_proj_with_mqa.", ".self_attn.wkv."),
        (".self_attn.q_b_proj.", ".self_attn.wq_b."),
        (".self_attn.o_a_proj.", ".self_attn.wo_a."),
        (".self_attn.o_b_proj.", ".self_attn.wo_b."),
        (".self_attn.q_a_norm.", ".self_attn.q_norm."),
        (".self_attn.sinks", ".self_attn.attn_sink"),
        (".self_attn.compressor.kv_proj.", ".self_attn.compressor.wkv."),
        (".self_attn.compressor.gate_proj.", ".self_attn.compressor.wgate."),
        (".self_attn.compressor.kv_norm.", ".self_attn.compressor.norm."),
        (".self_attn.compressor.position_bias", ".self_attn.compressor.ape"),
        (".self_attn.compressor.indexer.position_bias", ".self_attn.indexer.compressor.ape"),
        (".self_attn.compressor.indexer.kv_proj.", ".self_attn.indexer.compressor.wkv."),
        (".self_attn.compressor.indexer.gate_proj.", ".self_attn.indexer.compressor.wgate."),
        (".self_attn.compressor.indexer.q_b_proj.", ".self_attn.indexer.wq_b."),
        (".self_attn.compressor.indexer.kv_norm.", ".self_attn.indexer.compressor.norm."),
        (".self_attn.compressor.indexer.", ".self_attn.indexer."),
        (".self_attn.indexer.scorer.weights_proj.", ".self_attn.indexer.weights_proj."),
        ("hc_head.hc_fn", "hc_head_fn"),
        ("hc_head.hc_base", "hc_head_base"),
        ("hc_head.hc_scale", "hc_head_scale"),
        (".attn_hc.fn", ".hc_attn_fn"),
        (".attn_hc.base", ".hc_attn_base"),
        (".attn_hc.scale", ".hc_attn_scale"),
        (".ffn_hc.fn", ".hc_ffn_fn"),
        (".ffn_hc.base", ".hc_ffn_base"),
        (".ffn_hc.scale", ".hc_ffn_scale"),
    )

    def normalized_weights():
        for name, tensor in weights:
            for source, target in replacements:
                name = name.replace(source, target)
            yield name, tensor

    return normalized_weights()


def normalize_npu_mxfp4_weight_names(
    model: torch.nn.Module, weights: Iterable[tuple[str, torch.Tensor]]
) -> Iterable[tuple[str, torch.Tensor]]:
    """Map compressed-tensors ``.weight_packed`` to ``.weight`` when vllm-ascend W4A8_MXFP uses unpacked param names."""
    if not is_torch_npu_available(check_device=False):
        return weights
    has_packed_param = any(
        n.endswith((".weight_packed", "w13_weight_packed", "w2_weight_packed"))
        for n, _ in model.named_parameters(remove_duplicate=False)
    )
    if has_packed_param:
        return weights
    return ((n[:-7] if n.endswith(".weight_packed") else n, t) for n, t in weights)


def _filter_deepseek_v4_layer_weights(
    model: torch.nn.Module, weights: Iterable[tuple[str, torch.Tensor]]
) -> Iterable[tuple[str, torch.Tensor]]:
    """Skip checkpoint layers beyond the constructed DeepSeek V4 model."""
    config = getattr(model, "config", None)
    layers = getattr(getattr(model, "model", None), "layers", None)
    if getattr(config, "model_type", None) != "deepseek_v4" or layers is None:
        yield from weights
        return

    num_layers = len(layers)
    for name, tensor in weights:
        prefixed_name = name if name.startswith("model") else f"model.{name}"
        if prefixed_name.startswith("model.layers."):
            layer_field = prefixed_name[len("model.layers.") :].split(".", 1)[0]
            if layer_field.isdigit() and int(layer_field) >= num_layers:
                continue
        yield name, tensor


def _patch_deepseek_v4_weight_loader(model_class) -> bool:
    original_load_weights = model_class.load_weights
    if getattr(original_load_weights, "_verl_deepseek_v4_weight_names_patched", False):
        return False

    @wraps(original_load_weights)
    def load_weights(self, weights, *args, **kwargs):
        weights = normalize_deepseek_v4_weight_names(self, weights)
        weights = _filter_deepseek_v4_layer_weights(self, weights)
        return original_load_weights(self, weights, *args, **kwargs)

    load_weights._verl_deepseek_v4_weight_names_patched = True
    model_class.load_weights = load_weights
    return True


def patch_vllm_ascend_deepseek_v4_weight_loader() -> None:
    """Patch DeepSeek V4 initialization and loading without editing vllm-ascend."""
    from vllm_ascend.models.deepseek_v4.model import AscendDeepseekV4ForCausalLM

    _patch_deepseek_v4_weight_loader(AscendDeepseekV4ForCausalLM)


def patch_vllm_ascend_sched_yield():
    """Disable sched_yield in vllm.distributed.utils on ARM hosts.

    On ARM hosts (e.g. Atlas A2 machines) the scheduler busy-wait with
    sched_yield degrades badly, so USE_SCHED_YIELD must stay disabled.
    TODO: Remove this patch once the upstream issue
    https://github.com/vllm-project/vllm/issues/52916 is resolved.
    """
    import sys

    import vllm.distributed.utils
    from vllm.platforms import CpuArchEnum, Platform

    is_arm = Platform.get_cpu_architecture() == CpuArchEnum.ARM

    use_sched_yield = (
        (sys.version_info[:3] >= (3, 11, 1)) or (sys.version_info[:2] == (3, 10) and sys.version_info[2] >= 8)
    ) and not is_arm

    vllm.distributed.utils.USE_SCHED_YIELD = use_sched_yield


def _glm52_patch_enabled() -> bool:
    return os.getenv(_GLM52_PATCH_ENV, "").strip().lower() in _GLM52_PATCH_TRUTHY_VALUES


def _normalized_source(fn) -> str:
    try:
        return "".join(inspect.getsource(fn).split())
    except (OSError, TypeError) as exc:
        raise RuntimeError(f"{_GLM52_PATCH_ENV} requires inspectable vllm/vllm-ascend Python sources.") from exc


def _patch_glm52_ascend_rms_norm(layernorm_module) -> bool:
    ascend_rms_norm = layernorm_module.AscendRMSNorm
    original_forward = ascend_rms_norm.forward_oot
    if getattr(original_forward, _GLM52_PATCH_MARKER, False):
        return False

    source = _normalized_source(original_forward)
    if "residual=x+residual" in source and "npu_rms_norm(residual,self.weight" in source:
        return False
    if "npu_add_rms_norm" not in source or "npu_add_rms_norm_bias" not in source:
        raise RuntimeError(f"{_GLM52_PATCH_ENV} found an unsupported AscendRMSNorm.forward_oot implementation.")

    @wraps(original_forward)
    def patched_forward(self, x, residual=None):
        if residual is None:
            return original_forward(self, x, residual)

        import torch_npu

        residual = x + residual
        x = torch_npu.npu_rms_norm(residual, self.weight, epsilon=self.variance_epsilon)[0]
        return x, residual

    setattr(patched_forward, _GLM52_PATCH_MARKER, True)
    ascend_rms_norm.forward_oot = patched_forward
    return True


def patch_vllm_ascend_glm52() -> None:
    """Apply the vllm-ascend GLM-5.2 fixes from commit ca0420391."""
    try:
        from vllm_ascend.ops import layernorm
    except (AttributeError, ImportError) as exc:
        raise RuntimeError(f"{_GLM52_PATCH_ENV} could not load the required vllm-ascend patch targets.") from exc

    patched = [
        _patch_glm52_ascend_rms_norm(layernorm),
    ]
    status = "applied" if any(patched) else "already present"
    logger.info("GLM-5.2 vllm-ascend compatibility patch %s", status)


def patch_npu_rotary_emb():
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    def npu_rotary_embedding_init_impl(
        self,
        enforce_enable: bool = False,
        is_neox_style: bool = True,
        enable_fp32_compute: bool = False,
    ) -> None:
        super(ApplyRotaryEmb, self).__init__(enforce_enable=enforce_enable)
        self.is_neox_style = is_neox_style
        self.enable_fp32_compute = enable_fp32_compute
        self.apply_rotary_emb_flash_attn = None

    ApplyRotaryEmb.__init__ = npu_rotary_embedding_init_impl


def patch_npu_routed_experts_capture() -> None:
    """Fix vllm-ascend RoutedExpertsCapturer.capture for multi-DP with tp_size == 1.

    In multi-DP All2All/MC2 on Ascend with ``tp_size == 1``, each DP rank right-pads
    its local ``router_logits`` from ``token_num_per_dp`` up to ``max_tokens`` (or
    ``_EXTRA_CTX.padded_num_tokens``) before expert selection without DP all-gather.
    Upstream ``vllm_ascend.patch.worker.patch_routed_experts_capture.capture`` only
    handles ``max_tokens`` padding under ``self.tp_size > 1`` and raises
    ``AssertionError`` when ``self.tp_size == 1`` and ``n == max_tokens`` (e.g.,
    dummy batches on an idle DP rank).
    """
    try:
        import vllm_ascend.patch.worker.patch_routed_experts_capture  # noqa: F401
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.fused_moe.routed_experts_capturer import RoutedExpertsCapturer
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
    except Exception:
        return

    orig_capture = RoutedExpertsCapturer.capture
    if getattr(orig_capture, "_verl_dp_tp1_padded_patched", False):
        return

    _LOCAL_DP_COMM_TYPES = frozenset({MoECommType.ALLTOALL, MoECommType.MC2, MoECommType.FUSED_MC2})

    @wraps(orig_capture)
    def _patched_capture(self, layer_id: int, topk_ids: torch.Tensor) -> None:
        ctx = get_forward_context()
        if ctx.dp_metadata is not None and self.tp_size == 1 and _EXTRA_CTX.moe_comm_type in _LOCAL_DP_COMM_TYPES:
            num_tokens_dp = ctx.dp_metadata.num_tokens_across_dp_cpu
            token_num_per_dp = int(num_tokens_dp[self.dp_rank].item())
            n = topk_ids.shape[0]
            max_tokens = int(num_tokens_dp.max().item())
            padded_num_tokens = getattr(_EXTRA_CTX, "padded_num_tokens", None)
            if n >= token_num_per_dp and (
                n == token_num_per_dp
                or n == max_tokens
                or (isinstance(padded_num_tokens, int) and n == padded_num_tokens)
            ):
                if layer_id < self.device_buffer.shape[1]:
                    self.device_buffer[:token_num_per_dp, layer_id, :] = topk_ids[:token_num_per_dp, :]
                return
        return orig_capture(self, layer_id, topk_ids)

    _patched_capture._verl_dp_tp1_padded_patched = True
    RoutedExpertsCapturer.capture = _patched_capture


def _unwrap_tensor_method(fn):
    raw = getattr(fn, "_verl_orig_view", fn)
    while hasattr(raw, "__wrapped__"):
        raw = raw.__wrapped__
    return raw


def _patch_vllm_reload_trace_view_ops() -> None:
    """Ensure vLLM ``reload.trace.VIEW_OPS`` includes unwrapped C++ ``Tensor`` view descriptors.

    When ``mindspeed.megatron_adaptor`` / ``patch_npu_tensor_view()`` wraps ``torch.Tensor.view``
    with a Python function, calling ``trace.view(...)`` enters the wrapper and invokes the
    underlying C++ descriptor ``torch._C.TensorBase.view``, which then dispatches
    ``TraceTensor.__torch_function__(raw_view, ...)``. If ``VIEW_OPS`` captured the Python wrapper
    instead of ``raw_view``, every ``.view()`` on a ``TraceTensor`` falls through to
    ``__torch_dispatch__`` -> ``sink.unsupported()``, breaking ``reload.plan_loads()``.
    """
    try:
        from vllm.model_executor.model_loader.reload import trace as reload_trace
    except ImportError:
        return

    extra = set()
    for op in reload_trace.VIEW_OPS:
        raw = _unwrap_tensor_method(op)
        if raw not in reload_trace.VIEW_OPS:
            extra.add(raw)
        name = getattr(raw, "__name__", None) or getattr(op, "__name__", None)
        if name:
            cur = getattr(torch.Tensor, name, None)
            if cur is not None and cur not in reload_trace.VIEW_OPS:
                extra.add(cur)
    cur_view = torch.Tensor.view
    raw_view = _unwrap_tensor_method(cur_view)
    for candidate in (cur_view, raw_view):
        if candidate not in reload_trace.VIEW_OPS:
            extra.add(candidate)
    if extra:
        reload_trace.VIEW_OPS = reload_trace.VIEW_OPS | frozenset(extra)


def patch_npu_tensor_view() -> None:
    """Preserve zero-copy ``Tensor.view(dtype)`` and ``TraceTensor`` dispatch under MegatronAdaptor."""
    view_fn = torch.Tensor.view
    orig_view = _unwrap_tensor_method(view_fn)
    if orig_view is not view_fn and not getattr(view_fn, "_verl_dtype_view_fixed", False):

        @wraps(orig_view)
        def _fixed_view(tensor, *args, **kwargs):
            if type(tensor) is not torch.Tensor:
                return orig_view(tensor, *args, **kwargs)
            if not kwargs and len(args) == 1 and isinstance(args[0], torch.dtype):
                if args[0].itemsize == tensor.element_size():
                    return orig_view(tensor, args[0])
            return view_fn(tensor, *args, **kwargs)

        _fixed_view._verl_dtype_view_fixed = True
        _fixed_view._verl_orig_view = orig_view
        torch.Tensor.view = _fixed_view

    _patch_vllm_reload_trace_view_ops()


def apply_npu_vllm_patches() -> None:
    """Apply NPU-specific vLLM patches for weight loading, rotary embedding, etc.

    Must be called before the vLLM engine is created.
    """
    if not is_torch_npu_available(check_device=False):
        return

    patch_npu_tensor_view()

    try:
        import vllm  # noqa: F401
    except ImportError:
        return

    # On ARM hosts (e.g. Atlas A2) the scheduler busy-wait with sched_yield degrades badly.
    patch_vllm_ascend_sched_yield()
    patch_vllm_ascend_deepseek_v4_weight_loader()
    # Disable flash_attn in RotaryEmbedding (NPU).
    patch_npu_rotary_emb()
    # Fix multi-DP + TP=1 routed-experts capture padding in vllm-ascend.
    patch_npu_routed_experts_capture()
    if _glm52_patch_enabled():
        patch_vllm_ascend_glm52()


def _reloads_directly(model: torch.nn.Module) -> bool:
    """Whether ``model`` reloads directly (per-model on vLLM >= 0.35, global on 0.34)."""
    from vllm.model_executor.model_loader.reload import direct as reload_direct

    reloads_directly = getattr(reload_direct, "reloads_directly", None)
    if reloads_directly is not None:
        return reloads_directly(model)
    return reload_direct.direct_reload_enabled()


def _alias_nz_as_nd(
    existing: torch.Tensor,
    target_shape: tuple[int, ...],
    target_dtype: torch.dtype,
) -> torch.Tensor | None:
    """Return a zero-copy ND view aliasing ``existing``'s FRACTAL_NZ storage via DLPack.

    ``torch_npu``'s DLPack round-trip keeps the exact underlying NPU data pointer (zero extra
    HBM allocation) while creating a fresh ND ``NPUStorageDesc`` so direct reload can scatter
    checkpoint bytes into the existing ``CaMemAllocator`` buffer in-place. Repack then converts
    one layer at a time back to ``FRACTAL_NZ`` (~0.8 GiB peak transient instead of ~32 GiB
    across all MoE layers simultaneously).
    """
    if existing.is_meta or existing.device.type != "npu" or existing.storage_offset() != 0:
        return None
    if existing.is_contiguous():
        base = existing.detach()
    elif existing.ndim >= 2 and existing.transpose(-1, -2).is_contiguous():
        base = existing.transpose(-1, -2).detach()
    else:
        return None

    needed_numel = math.prod(target_shape)
    needed_bytes = needed_numel * torch.empty((), dtype=target_dtype).element_size()
    if base.untyped_storage().nbytes() < needed_bytes or base.numel() * base.element_size() < needed_bytes:
        return None

    try:
        # DLPack does not support exotic 1-byte dtypes (e.g. float4_e2m1fn_x2, float8_e4m3fn)
        # uniformly across versions, so round-trip through uint8 when element_size == 1.
        if base.element_size() == 1:
            nd = torch.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(base.view(torch.uint8)))
            if target_dtype != torch.uint8:
                nd = nd.view(target_dtype)
        else:
            if base.dtype != target_dtype:
                return None
            nd = torch.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(base))
    except Exception:
        return None

    if nd.data_ptr() != base.data_ptr():
        return None
    if tuple(nd.shape) != tuple(target_shape):
        if nd.numel() != needed_numel:
            return None
        nd = nd.reshape(target_shape)
    return nd


def _materialize_mxfp4(layer):
    """Restore checkpoint loaders after Direct has switched the model to loading mode."""
    import torch_npu
    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
    from vllm.model_executor.model_loader.reload.meta import materialize_meta_tensor
    from vllm.model_executor.model_loader.reload.sanitize import restore_layer_refs

    # NZ storage cannot be viewed as ND, and split experts lost their parameters.
    # ND scales (e.g. w13_weight_scale / w2_weight_scale) were already viewed back to
    # checkpoint layout in-place by begin_direct_reload(), so skip reallocating them
    # to save ~2 GiB HBM on DeepSeek-V4.1 (40 MoE layers).
    # For FRACTAL_NZ MoE weights (w13_weight / w2_weight), alias their existing
    # CaMemAllocator storage as ND via DLPack so direct reload writes in-place with
    # zero extra HBM (~32 GiB saved across 40 MoE layers on DeepSeek-V4.1).
    nd_formats = (0, 2)
    info = get_layerwise_info(layer)
    with info.restore_device:
        for name, orig_shape in layer._mxfp4_original_shapes.items():
            existing = getattr(layer, name, None)
            if (
                existing is not None
                and isinstance(existing, torch.Tensor)
                and not existing.is_meta
                and existing.device.type == "npu"
                and int(torch_npu.get_npu_format(existing.data)) in nd_formats
                and tuple(existing.shape) == tuple(orig_shape)
            ):
                continue
            param = restore_layer_refs(info.restore_metadata[0][name], layer)
            nd_alias = (
                _alias_nz_as_nd(existing.data, tuple(param.size()), param.dtype)
                if isinstance(existing, torch.Tensor) and not existing.is_meta and isinstance(param, torch.Tensor)
                else None
            )
            if nd_alias is not None:
                nd_alias.zero_()
                nd_alias.requires_grad_(False)
                nd_alias.__class__ = param.__class__
                nd_alias.__dict__ = param.__dict__.copy()
                if hasattr(existing, "_ckpt"):
                    nd_alias._ckpt = existing._ckpt
                setattr(layer, name, nd_alias)
            else:
                materialized = materialize_meta_tensor(param)
                if existing is not None and hasattr(existing, "_ckpt"):
                    materialized._ckpt = existing._ckpt
                setattr(layer, name, materialized)


@contextmanager
def _preserve_mxfp4_buffers(layer):
    """Keep graph references when Ascend >= 0.34 repacks a W4A8 layer in direct reload."""
    params, lists = {}, {}
    for name in layer._mxfp4_original_shapes:
        if hasattr(layer, name):
            param = getattr(layer, name)
            params[name] = (param, param.detach())
        else:
            lists[name + "_list"] = getattr(layer, name + "_list")

    method = layer.quant_method

    def repack(module):
        method.process_weights_after_loading(module)
        for name, original in lists.items():
            for dst, src in zip(original, getattr(module, name), strict=True):
                dst.copy_(src)
            setattr(module, name, original)
        e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
        for name, (param, data) in params.items():
            loaded = getattr(module, name)
            dst, src = data, loaded.detach()
            if name.endswith("weight"):
                # Ascend 950 only copies contiguous, non-view NZ tensors.
                dst = dst.transpose(-1, -2).detach()
                src = src.transpose(-1, -2).detach()
            elif (
                name.endswith("weight_scale")
                and e8m0_dtype is not None
                and dst.dtype == e8m0_dtype
                and not dst.is_contiguous()
            ):
                # Ascend 950 AICPU Transpose fails (507018) on non-contiguous float8_e8m0fnu copy_.
                # Untranspose back to the contiguous (g, n, k//2, 2) base view for the in-place copy.
                dst = dst.transpose(-3, -2).detach()
                src = src.transpose(-3, -2).detach()
            if dst.data_ptr() != src.data_ptr():
                dst.copy_(src)
            param.data = data
            setattr(module, name, param)
            del loaded, src

    # Adapt only this layer for this update. Release each layer's staging
    # tensors as it is processed, without retaining a second packed model.
    layer.quant_method = copy(method)
    layer._mxfp4_transformed = False
    try:
        layer.quant_method.process_weights_after_loading = repack
        yield
    finally:
        layer.quant_method = method
        for name, (param, data) in params.items():
            param.data = data
            setattr(layer, name, param)


@contextmanager
def _preserve_ds_mxfp8_buffers(layer):
    """Preserve ACLGraph / CaMemAllocator buffers across direct reload for DeepSeek V4 MXFP8 linears.

    ``AscendW8A8MXFP8DSDynamicLinearMethod.process_weights_after_loading`` allocates fresh
    non-CaMemAllocator tensors via ``repeat_interleave`` (for every ``weight_scale``) and
    ``.contiguous()`` (for ``wo_a`` and ``wo_b`` weights), rebinding ``layer.weight.data`` and
    ``layer.weight_scale.data``. Without copying back in-place, those fresh tensors (~3 GiB on
    DeepSeek-V4.1) are never freed by ``CaMemAllocator.sleep()`` AND captured ACLGraphs keep
    reading the stale/corrupted original CaMemAllocator buffers.
    """
    orig_weight = layer.weight.detach() if hasattr(layer, "weight") and layer.weight is not None else None
    orig_scale = (
        layer.weight_scale.detach() if hasattr(layer, "weight_scale") and layer.weight_scale is not None else None
    )
    method = layer.quant_method

    def repack(module):
        method.process_weights_after_loading(module)
        if orig_weight is not None and hasattr(module, "weight") and module.weight is not None:
            new_weight = module.weight.detach()
            if orig_weight.data_ptr() != new_weight.data_ptr():
                if orig_weight.is_contiguous():
                    orig_weight.copy_(new_weight)
                elif orig_weight.ndim >= 2 and orig_weight.transpose(0, 1).is_contiguous():
                    orig_weight.transpose(0, 1).copy_(new_weight.transpose(0, 1))
                else:
                    orig_weight.copy_(new_weight)
                module.weight.data = orig_weight
                del new_weight
        if orig_scale is not None and hasattr(module, "weight_scale") and module.weight_scale is not None:
            new_scale = module.weight_scale.detach()
            if orig_scale.data_ptr() != new_scale.data_ptr():
                if orig_scale.is_contiguous():
                    orig_scale.copy_(new_scale)
                elif orig_scale.ndim >= 2 and orig_scale.transpose(0, 1).is_contiguous():
                    orig_scale.transpose(0, 1).copy_(new_scale.transpose(0, 1))
                else:
                    orig_scale.copy_(new_scale)
                module.weight_scale.data = orig_scale
                del new_scale

    layer.quant_method = copy(method)
    try:
        layer.quant_method.process_weights_after_loading = repack
        yield
    finally:
        layer.quant_method = method
        if orig_weight is not None and hasattr(layer, "weight") and layer.weight is not None:
            layer.weight.data = orig_weight
        if orig_scale is not None and hasattr(layer, "weight_scale") and layer.weight_scale is not None:
            layer.weight_scale.data = orig_scale


def _materialize_indexer_qw(indexer):
    """Stage ND writable buffers on DeepseekV41Indexer FRACTAL_NZ weights during direct reload.

    Ascend 950 rejects ``copy_`` into ``FRACTAL_NZ`` tensors (ERR01007). Direct reload skips
    ``wq_b.weight`` and ``weights_proj.weight`` because their logical ``(shape, stride, dtype, offset)``
    still matches checkpoint layout. Reusing persistent ND buffers keeps ``data_ptr()`` stable
    across rounds so ``PlanLoadsSource.is_valid()`` remains ``True`` without re-planning.
    """
    import torch_npu

    # ACL_FORMAT_NCHW=0, ACL_FORMAT_ND=2; any other format (e.g. FRACTAL_NZ=29) rejects copy_.
    nd_formats = (0, 2)

    wq_b = getattr(indexer, "wq_b", None)
    if wq_b is not None and getattr(wq_b, "weight", None) is not None:
        w = wq_b.weight
        if int(torch_npu.get_npu_format(w.data)) not in nd_formats:
            nd_alias = _alias_nz_as_nd(w.data, tuple(w.shape), w.dtype)
            if nd_alias is not None:
                w.data = nd_alias
            else:
                staging = getattr(wq_b, "_verl_nd_staging_buf", None)
                if (
                    staging is None
                    or staging.shape != w.shape
                    or staging.dtype != w.dtype
                    or staging.device != w.device
                ):
                    staging = torch.empty(w.shape, dtype=w.dtype, device=w.device)
                    wq_b._verl_nd_staging_buf = staging
                w.data = staging

    weights_proj = getattr(indexer, "weights_proj", None)
    if weights_proj is not None and getattr(weights_proj, "weight", None) is not None:
        w = weights_proj.weight
        if int(torch_npu.get_npu_format(w.data)) not in nd_formats:
            nd_alias = _alias_nz_as_nd(w.data, tuple(w.shape), w.dtype)
            if nd_alias is not None:
                w.data = nd_alias
            else:
                staging = getattr(weights_proj, "_verl_nd_staging_buf", None)
                if (
                    staging is None
                    or staging.shape != w.shape
                    or staging.dtype != w.dtype
                    or staging.device != w.device
                ):
                    staging = torch.empty(w.shape, dtype=w.dtype, device=w.device)
                    weights_proj._verl_nd_staging_buf = staging
                w.data = staging


@contextmanager
def _preserve_indexer_qw_buffers(indexer):
    """Apply DeepseekV41Indexer's FRACTAL_NZ + output-channel-first transform during direct reload.

    ``DeepseekV41Indexer.process_weights_after_loading`` transposes ``wq_b`` back to (N, K) and
    casts both ``wq_b.weight`` and ``weights_proj.weight`` to FRACTAL_NZ after initial loading.
    ``_materialize_indexer_qw`` temporarily points ``wq_b.weight`` and ``weights_proj.weight`` at
    ND views/staging buffers so direct scatter writes without ERR01007; during
    ``finish_direct_reload``, these hooks repack into FRACTAL_NZ and copy in-place back into the
    original ACLGraph-captured buffers while preventing ``indexer.process_weights_after_loading``
    from allocating fresh NZ buffers that would break ACLGraph addresses.
    """
    import torch_npu
    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

    wq_b = getattr(indexer, "wq_b", None)
    weights_proj = getattr(indexer, "weights_proj", None)
    wq_b_method = getattr(wq_b, "quant_method", None)
    wp_method = getattr(weights_proj, "quant_method", None)
    n_out = indexer.n_heads * indexer.width

    orig_wq_b_weight = wq_b.weight.detach() if (wq_b is not None and hasattr(wq_b, "weight")) else None
    orig_wq_b_scale = wq_b.weight_scale.detach() if (wq_b is not None and hasattr(wq_b, "weight_scale")) else None
    orig_wp_weight = (
        weights_proj.weight.detach() if (weights_proj is not None and hasattr(weights_proj, "weight")) else None
    )
    orig_indexer_pwal = getattr(indexer, "process_weights_after_loading", None)

    if wq_b is not None and wq_b_method is not None:

        def repack_wq_b(module):
            wq_b_method.process_weights_after_loading(module)
            if module.weight_scale.shape[0] != n_out:
                nz_weight = torch_npu.npu_format_cast(module.weight.data.T.contiguous(), ACL_FORMAT_FRACTAL_NZ)
                if orig_wq_b_weight is not None:
                    orig_wq_b_weight.copy_(nz_weight)
                    module.weight.data = orig_wq_b_weight
                if orig_wq_b_scale is not None:
                    new_scale = module.weight_scale.data.transpose(0, 1)
                    if orig_wq_b_scale.data_ptr() != new_scale.data_ptr():
                        if orig_wq_b_scale.is_contiguous():
                            orig_wq_b_scale.copy_(new_scale.contiguous())
                        else:
                            orig_wq_b_scale.transpose(0, 1).copy_(module.weight_scale.data)
                    module.weight_scale.data = orig_wq_b_scale

        wq_b.quant_method = copy(wq_b_method)
        wq_b.quant_method.process_weights_after_loading = repack_wq_b

    if weights_proj is not None and wp_method is not None:

        def repack_weights_proj(module):
            wp_method.process_weights_after_loading(module)
            nz_weight = torch_npu.npu_format_cast(module.weight.data.contiguous(), ACL_FORMAT_FRACTAL_NZ)
            if orig_wp_weight is not None:
                orig_wp_weight.copy_(nz_weight)
                module.weight.data = orig_wp_weight

        weights_proj.quant_method = copy(wp_method)
        weights_proj.quant_method.process_weights_after_loading = repack_weights_proj

    if orig_indexer_pwal is not None:
        # Leaf repack hooks already transformed and copied into the preserved ACLGraph buffers.
        indexer.process_weights_after_loading = lambda: None

    try:
        yield
    finally:
        if orig_indexer_pwal is not None:
            indexer.process_weights_after_loading = orig_indexer_pwal
        if wq_b is not None and wq_b_method is not None:
            wq_b.quant_method = wq_b_method
        if weights_proj is not None and wp_method is not None:
            weights_proj.quant_method = wp_method
        if orig_wq_b_weight is not None:
            wq_b.weight.data = orig_wq_b_weight
        if orig_wq_b_scale is not None:
            wq_b.weight_scale.data = orig_wq_b_scale
        if orig_wp_weight is not None:
            weights_proj.weight.data = orig_wp_weight


@contextmanager
def _skip_shared_expert_validation(shared_experts):
    """Skip startup-only shared-expert consistency check during direct reload PWAL.

    When ``multistream_overlap_shared_expert=True``, ``AscendSharedExperts`` wraps
    ``routed_experts.quant_method.process_weights_after_loading`` to run
    ``validate_consistency()``, which forwards through ``shared_experts``. During
    direct reload ``routed_experts`` can finish PWAL before ``shared_experts`` has
    repacked its own weights, and running test forward passes on every refit is wasteful.
    """
    orig = shared_experts.validate_consistency
    shared_experts.validate_consistency = lambda: None
    try:
        yield
    finally:
        shared_experts.validate_consistency = orig


def _prepare_quantized_reload(models, patches):
    direct_mxfp4 = []
    direct_indexers = []
    indexer_wq_b_ids = set()
    for model, _ in models:
        for layer in model.modules():
            # One norm bias in a ModelSlim description creates zero biases on
            # every Ascend RMSNorm. Dummy randomizes even the absent ones.
            if getattr(layer, "bias_loaded", None) is False and getattr(layer, "bias", None) is not None:
                from vllm_ascend.ops.layernorm import AscendRMSNorm

                if isinstance(layer, AscendRMSNorm):
                    with torch.no_grad():
                        layer.bias.zero_()

            # DeepseekV41Indexer transforms wq_b / weights_proj to FRACTAL_NZ in
            # its parent process_weights_after_loading; mirror that inside leaf reload.
            if getattr(layer, "fused_prologue_qw", None) is not None:
                patches.enter_context(_preserve_indexer_qw_buffers(layer))
                if getattr(layer, "wq_b", None) is not None:
                    indexer_wq_b_ids.add(id(layer.wq_b))
                direct_indexers.append(layer)

            # DeepSeek V4/V4.1 MXFP8 linears allocate fresh weight_scale (repeat_interleave)
            # and wo_a/wo_b weights (.contiguous()) on every process_weights_after_loading().
            # Copy back into the original CaMemAllocator/ACLGraph buffers during direct reload.
            if id(layer) not in indexer_wq_b_ids:
                qm = getattr(layer, "quant_method", None)
                inner_qm = getattr(qm, "quant_method", None)
                if type(inner_qm).__name__ == "AscendW8A8MXFP8DSDynamicLinearMethod":
                    patches.enter_context(_preserve_ds_mxfp8_buffers(layer))

            # Skip startup-only shared-expert validation during refit PWAL.
            shared_experts = getattr(layer, "ascend_shared_experts", None)
            if shared_experts is not None and getattr(shared_experts, "multistream_overlap", False):
                patches.enter_context(_skip_shared_expert_validation(shared_experts))

            # ModelSlim and compressed-tensors share Ascend's one-shot repacking guards.
            if getattr(layer, "_mxfp4_transformed", False):
                if hasattr(layer, "_mxfp4_original_shapes"):
                    patches.enter_context(_preserve_mxfp4_buffers(layer))
                    direct_mxfp4.append(layer)
                else:
                    layer._mxfp4_transformed = False
            if getattr(layer, "_mxfp8_transformed", False):
                # Direct needs the deleted expert parameters before start_reload.
                if hasattr(layer, "_mxfp8_moe_parameters") and not hasattr(layer, "w2_weight"):
                    layer.quant_method.quant_method.restore_weights_for_rl_loading(layer)
                else:
                    layer._mxfp8_transformed = False
    return direct_mxfp4, direct_indexers


def _decode_e8m0_to_fp32(tensor: torch.Tensor) -> torch.Tensor:
    return (tensor.view(torch.uint8).to(torch.int32) << 23).view(torch.float32)


def _wrap_npu_e8m0_weight_loader(weight_loader):
    """Adapt NPU E8M0 scale tensors inside vLLM weight loaders during direct RL reload.

    vLLM-Ascend allocates dense DeepSeek-V4/V4.1 FP8 ``weight_scale`` as float32/uint8
    and routed-expert MXFP4 ``w13/w2_weight_scale`` as ``float8_e8m0fnu``.
    Cold-start safetensors loading succeeds because PyTorch casts CPU E8M0 to
    float32 before H2D copy, whereas RL IPC supplies device tensors and CANN's
    ``aclnnInplaceCopy`` rejects NPU ``DT_FLOAT8_E8M0 -> DT_FLOAT`` (and
    ``DT_UINT8 -> DT_FLOAT8_E8M0`` when a loader bypasses ``copy_weight_``).
    """
    if getattr(weight_loader, "_verl_npu_e8m0_loader_wrapped", False):
        return weight_loader

    @wraps(weight_loader)
    def _loader(*args, **kwargs):
        e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
        if e8m0_dtype is not None:
            param = args[0] if len(args) >= 1 else kwargs.get("param")
            loaded_weight = args[1] if len(args) >= 2 else kwargs.get("loaded_weight")
            if isinstance(param, torch.Tensor) and isinstance(loaded_weight, torch.Tensor) and not param.is_meta:
                converted = None
                if param.dtype == torch.float32 and loaded_weight.dtype == e8m0_dtype:
                    skip_unowned_trace = False
                    if loaded_weight.is_meta and "expert_id" in kwargs:
                        eid = kwargs["expert_id"]
                        if eid == -1:
                            skip_unowned_trace = True
                        else:
                            owner = getattr(weight_loader, "__self__", None)
                            map_fn = getattr(owner, "_map_global_expert_id_to_local_expert_id", None)
                            if callable(map_fn) and map_fn(eid) == -1:
                                skip_unowned_trace = True
                    if not skip_unowned_trace:
                        converted = _decode_e8m0_to_fp32(loaded_weight)
                elif param.dtype == e8m0_dtype and loaded_weight.dtype == torch.uint8:
                    converted = loaded_weight.view(e8m0_dtype)
                elif param.dtype == torch.uint8 and loaded_weight.dtype == e8m0_dtype:
                    converted = loaded_weight.view(torch.uint8)
                if converted is not None:
                    if len(args) >= 2:
                        args = (args[0], converted, *args[2:])
                    else:
                        kwargs = {**kwargs, "loaded_weight": converted}
        return weight_loader(*args, **kwargs)

    _loader._verl_npu_e8m0_loader_wrapped = True
    return _loader


@contextmanager
def _wrap_direct_npu_e8m0_loaders(models):
    """Wrap direct-reloaded float32/uint8/E8M0 parameter loaders during Ascend direct reload."""
    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    if e8m0_dtype is None:
        yield
        return
    try:
        from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    except ImportError:
        default_weight_loader = None

    patched: list[tuple[torch.nn.Parameter, bool, object]] = []
    for model, _ in models:
        for param in model.parameters():
            if param.dtype not in (torch.float32, torch.uint8, e8m0_dtype):
                continue
            had_loader = "weight_loader" in param.__dict__
            orig_loader = param.__dict__.get("weight_loader")
            base_loader = orig_loader if callable(orig_loader) else default_weight_loader
            if callable(base_loader):
                param.weight_loader = _wrap_npu_e8m0_weight_loader(base_loader)
                patched.append((param, had_loader, orig_loader))
    try:
        yield
    finally:
        for param, had_loader, orig_loader in patched:
            if had_loader:
                param.weight_loader = orig_loader
            else:
                param.__dict__.pop("weight_loader", None)


@contextmanager
def ascend_weight_reload(runner, models, reload_context):
    """Adapt Ascend quantization around vLLM >= 0.34 direct weight reload."""
    for model, _ in models:
        if not _reloads_directly(model):
            raise RuntimeError(
                "Ascend NPU weight reload requires vLLM >= 0.34.0 with VLLM_RELOAD_MODE=direct "
                "(layerwise reload is no longer supported on Ascend NPU)."
            )

    _patch_vllm_reload_trace_view_ops()

    # Ascend aclnnInplaceZero rejects DT_FLOAT8_E8M0 (EZ1001). Patch
    # materialize_meta_tensor so E8M0 scale tensors are zeroed via a uint8 view
    # when _materialize_mxfp4 falls back from zero-copy DLPack aliasing.
    try:
        from vllm.model_executor.model_loader.reload import meta as reload_meta
    except ImportError:
        reload_meta = None

    if reload_meta is not None:
        _orig_materialize = getattr(reload_meta, "materialize_meta_tensor", None)
        if callable(_orig_materialize) and not getattr(_orig_materialize, "_verl_npu_e8m0_patched", False):

            @wraps(_orig_materialize)
            def _npu_materialize_meta_tensor(meta_tensor: torch.Tensor) -> torch.Tensor:
                e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
                if e8m0_dtype is not None and isinstance(meta_tensor, torch.Tensor) and meta_tensor.dtype == e8m0_dtype:
                    tensor = torch.empty_strided(
                        size=tuple(meta_tensor.size()),
                        stride=tuple(meta_tensor.stride()),
                        dtype=meta_tensor.dtype,
                        requires_grad=False,
                    )
                    tensor.view(torch.uint8).zero_()
                    tensor.__class__ = meta_tensor.__class__
                    tensor.__dict__ = meta_tensor.__dict__.copy()
                    return tensor
                return _orig_materialize(meta_tensor)

            _npu_materialize_meta_tensor._verl_npu_e8m0_patched = True
            reload_meta.materialize_meta_tensor = _npu_materialize_meta_tensor

    with ExitStack() as patches:
        direct_mxfp4, direct_indexers = (
            _prepare_quantized_reload(models, patches) if runner.vllm_config.quant_config is not None else ((), ())
        )
        try:
            with reload_context as copy_views:
                if direct_mxfp4 and hasattr(torch, "npu") and torch.npu.is_available():
                    torch.npu.empty_cache()
                for layer in direct_mxfp4:
                    _materialize_mxfp4(layer)
                for indexer in direct_indexers:
                    _materialize_indexer_qw(indexer)
                with _wrap_direct_npu_e8m0_loaders(models):
                    yield copy_views
        finally:
            # Release transient FRACTAL_NZ repack / sharded_p2p staging blocks back to
            # the NPU driver before waking KV cache and starting rollout generation.
            if hasattr(torch, "npu") and torch.npu.is_available():
                torch.npu.empty_cache()
