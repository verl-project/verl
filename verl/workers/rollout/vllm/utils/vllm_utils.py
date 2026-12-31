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
import ctypes
import dataclasses
import functools
import json
import logging
import os
import platform
import re
import signal
import threading
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from typing import Any, Literal, Optional, get_args

import torch
from vllm.outputs import RequestOutput

from verl.utils.distributed.device import get_device_name, is_npu_available
from verl.utils.tokenizer import get_processor_token_id
from verl.workers.rollout.vllm.patch.lora_patch import TensorLoRARequest, VLLMHijack, resolve_weight_name
from verl.workers.rollout.vllm.patch.model_patch import (
    drop_tied_alias_updates,
    monkey_patch_compute_logits,
    patch_vllm_moe_model_weight_loader,
)
from verl.workers.rollout.vllm.patch.npu_patch import ascend_weight_reload
from verl.workers.rollout.vllm.patch.quant_patch import (
    apply_vllm_quant_patches,
    configure_fp8_ignored_layers_match_mode,
    is_quantized_model,
    reset_uncalibrated_kv_cache_scales,
)
from verl.workers.rollout.vllm.patch.rocm_patch import rocm_weight_reload
from verl.workers.rollout.vllm.utils.bucketed_weight_transfer import BucketedWeightReceiver
from verl.workers.rollout.vllm.utils.engram import (
    has_unpreserved_device_engram_params,
    is_engram_table_param,
    sync_engram_weights,
)
from verl.workers.rollout.vllm.utils.weight_update_utils import (
    apply_buffer_updates,
    split_buffer_updates,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# magic numbers that ensure we are using the same LoRA adapter during the rollout and training process
VLLM_LORA_INT_ID = 123
VLLM_LORA_NAME = "123"
VLLM_LORA_PATH = "simon_lora_path"

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

ENGRAM_MODEL_ARCHITECTURES = frozenset(
    {
        "DeepseekV41ForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    }
)


def _resolve_vllm_weight_sync_local_rank(worker_local_rank: int, parallel_config: Any) -> int:
    worker_local_rank = int(worker_local_rank)
    if parallel_config is None:
        return worker_local_rank

    tp_size = max(int(getattr(parallel_config, "tensor_parallel_size", 1) or 1), 1)
    dp_size = int(getattr(parallel_config, "data_parallel_size", 1) or 1)
    dp_local_size = int(getattr(parallel_config, "data_parallel_size_local", 1) or 1)
    if dp_size <= 1 and dp_local_size <= 1:
        return worker_local_rank

    dp_local_rank = getattr(parallel_config, "data_parallel_rank_local", None)
    if dp_local_rank is None:
        dp_rank = getattr(parallel_config, "data_parallel_rank", None)
        if dp_rank is None:
            dp_rank = getattr(parallel_config, "data_parallel_index", None)
        if dp_rank is not None and dp_local_size > 0:
            dp_local_rank = int(dp_rank) % dp_local_size

    if dp_local_rank is None:
        return worker_local_rank

    tp_rank = worker_local_rank % tp_size
    return int(dp_local_rank) * tp_size + tp_rank


def set_death_signal():
    """Kill the current process when the parent process exits."""
    if platform.system() != "Linux":
        return
    libc = ctypes.CDLL("libc.so.6")
    libc.prctl(1, signal.SIGKILL)
    if os.getppid() == 1:
        os.kill(os.getpid(), signal.SIGKILL)


def get_vllm_max_lora_rank(lora_rank: int):
    """
    For vLLM, automatically adjusts the `max_lora_rank` to the nearest allowed value.
    The allowed values are retrieved from vLLM's MaxLoRARanks type definition.
    """
    assert lora_rank > 0, f"lora_rank must be greater than 0, get {lora_rank}"

    try:
        from vllm.config.lora import MaxLoRARanks
    except Exception:
        # FIXME: migrate vllm version https://github.com/vllm-project/vllm/blob/main/vllm/config/lora.py#L25
        MaxLoRARanks = Literal[1, 8, 16, 32, 64, 128, 256, 320, 512]

    vllm_max_lora_ranks = sorted(get_args(MaxLoRARanks))
    if lora_rank > vllm_max_lora_ranks[-1]:
        raise ValueError(f"lora_rank must be less than or equal to {vllm_max_lora_ranks[-1]}, but got {lora_rank}")

    for rank in vllm_max_lora_ranks:
        if lora_rank <= rank:
            return rank


def get_vision_placeholder_token_ids(processor) -> list[int]:
    """Vision placeholder token ids the policy must never sample.

    An `<|image_pad|>` or `<|video_pad|>` token only means something when a real image or video
    sits behind it: the k-th run of placeholders pairs with the k-th row of `image_grid_thw` /
    `video_grid_thw`. Nothing stops the policy from sampling one anyway -- it is an ordinary entry
    of the vocabulary -- and then that pairing silently breaks. Every downstream consumer trusts
    it, so each one has its own way of dying: `get_rope_index` walks off the end of the grid
    iterator, and `merge_multimodal_embeddings` scatters into a mask that no longer matches the
    embedding count. Both take the whole training job down with them.

    A tool that returns an image is unaffected: that image arrives in the next turn's prompt, not
    in what the model generates.

    Returns an empty list for text-only models, leaving sampling untouched.
    """
    token_ids = []
    for modality in ("image", "video"):
        token_id = get_processor_token_id(processor, modality)
        if token_id is not None:
            token_ids.append(token_id)
    return token_ids


@contextmanager
def _checkpoint_layout_for_bake(model: torch.nn.Module):
    """Temporarily view PWAL-relaid-out parameters in checkpoint layout during rank_local_bake.

    No-op when ``begin_direct_reload`` is already active (colocated ``apply``) or when the model
    has no recorded checkpoint layouts. Ensures standalone ``get_weight_ownership`` RPCs see the
    same checkpoint layout as reload time (e.g. Ascend FusedMoE weights transposed by PWAL).
    """
    try:
        from vllm.model_executor.model_loader.reload.direct import _checkpoint_views, direct_reload_active
    except ImportError:
        yield
        return

    if direct_reload_active(model) or not hasattr(model, "_ckpt_param_names"):
        yield
        return

    views = _checkpoint_views(model)
    if not views:
        yield
        return

    saved = [(t, t.data) for t, _ in views]
    try:
        for t, view in views:
            t.data = view
        yield
    finally:
        for t, orig in saved:
            t.data = orig


class QuantizedReloadCache:
    """Keep checkpoint-layout siblings together when vLLM repacks a touched quantized module.

    The first full reload discovers the fields of each packed projection or expert layer.
    Later reloads can supply just the changed fields. IPC storage is reused after each bucket.
    """

    def __init__(self, packed_modules_mapping: Mapping[str, Sequence[str]]):
        self.fused = {piece: fused for fused, pieces in packed_modules_mapping.items() for piece in (*pieces, fused)}
        self.groups: dict[str, dict[str, torch.Tensor]] = {}
        self.singletons: set[str] = set()
        self.seeded = False

    def _group(self, name: str) -> str | None:
        module = name.rpartition(".")[0].removesuffix(".base_layer")
        if ".experts." in module:
            return module.split(".experts.", 1)[0] + ".experts"
        parent, sep, leaf = module.rpartition(".")
        if leaf in self.fused:
            return parent + sep + self.fused[leaf]
        return None

    def batches(
        self,
        weights: list[tuple[str, torch.Tensor]],
        pending: dict[str, dict[str, torch.Tensor]],
        device: torch.device,
        is_last: bool,
        *,
        copy_views: bool = True,
    ) -> Iterator[list[tuple[str, torch.Tensor]]]:
        """Yield complete loader groups. Each reload stages its own pending fields until they are loaded."""
        buffered = pending if self.seeded else self.groups
        current = {}
        ready = []
        for name, tensor in weights:
            group = self._group(name)
            if group is None or group in self.singletons:
                # Layerwise loaders may retain even a streamed input after the IPC acknowledgement.
                ready.append((name, tensor.clone() if copy_views else tensor))
                continue
            buffered.setdefault(group, {})[name] = tensor.detach().to("cpu", copy=True)
            current.setdefault(group, {})[name] = tensor

        if ready:
            yield ready
            del ready
        if not self.seeded and not is_last:
            return  # The full seed defines the sibling set, including scales.

        for group in list(buffered) if is_last else current:
            updates = buffered[group]
            cached = self.groups.get(group, {})
            if not is_last and (not cached or not cached.keys() <= updates.keys()):
                continue
            fields = cached | updates if self.seeded else updates
            fresh = current.get(group, {})
            # Only siblings from earlier buckets/reloads need a trip back from the CPU.
            yield [
                (
                    name,
                    (fresh[name].clone() if copy_views else fresh[name])
                    if name in fresh
                    else tensor.to(device, copy=True),
                )
                for name, tensor in fields.items()
            ]
            if len(fields) == 1:
                self.singletons.add(group)
                self.groups.pop(group, None)
            else:
                self.groups[group] = fields
            pending.pop(group, None)
        if is_last:
            self.seeded = True


class vLLMColocateWorkerExtension:
    """
    The class for vLLM's worker to inherit from, in the colocate setting.
    By defining an extension class, the code can work no matter what is
    the underlying worker class. This way, the code can be compatible
    with both vLLM V0 and V1.
    NOTE: we define this class in a separate module, and the main module
    should pass the full qualified name as `worker_extension_cls` argument.

    Feature support:
    1. LoRA
    2. Online FP8 quantization
    """

    # Set per instance in __new__ when the rollout uses per-token NVFP4 experts.
    _nvfp4_per_token_config = None
    _is_engram_model: bool = False
    _engram_weights_loaded: bool = False
    _quantized_reload_cache: Optional[QuantizedReloadCache] = None

    def __new__(cls, **kwargs):
        set_death_signal()

        if os.environ.get("VERL_FULL_DETERMINISM", "0") == "1":
            from verl.utils.distributed.determinism import enable_full_determinism, share_prefix_hash_enabled

            # VERL_SEED is set by vLLMHttpServer.__init__ only when the
            # rollout config has full_determinism=true.  Worker sub-processes
            # inherit their parent's env, so rollout workers will see it but
            # RM workers (whose parent vLLMHttpServer does not set it) won't.
            # If VERL_SEED is missing, skip — RM doesn't need the determinism
            # patch, only rollout does.
            verl_seed = os.environ.get("VERL_SEED")
            if verl_seed is not None:
                enable_full_determinism(
                    seed=int(verl_seed),
                    share_prefix_hash=share_prefix_hash_enabled(),
                )

        # 1. patch for Lora
        VLLMHijack.hijack()
        vllm_config = kwargs.get("vllm_config")

        # 2. patch the refit of quantized weights, whether the quantization_config comes
        # from the checkpoint (e.g. DeepSeek-V4) or from rollout.quantization via hf_overrides.
        nvfp4_per_token_config = None
        if is_quantized_model(vllm_config):
            configure_fp8_ignored_layers_match_mode(vllm_config)
            apply_vllm_quant_patches()
            if not is_npu_available and torch.version.hip is None:
                from verl.workers.rollout.vllm.patch.quant_patch import (
                    nvfp4_per_token_quantization_config,
                )

                nvfp4_per_token_config = nvfp4_per_token_quantization_config(vllm_config)

        # Patch the concrete vLLM worker instead of defining ``sleep`` on the
        # extension: vLLM rejects extension attributes that overlap worker APIs.
        if hasattr(cls, "sleep") and not getattr(cls.sleep, "_verl_engram_sleep_hooked", False):
            orig_sleep = cls.sleep

            @functools.wraps(orig_sleep)
            def _sleep_with_engram_tracking(self, level: int = 1, *args, **sleep_kwargs):
                engram_reset = self._is_engram_model and level == 2 and self._has_unpreserved_device_engram()
                result = orig_sleep(self, level, *args, **sleep_kwargs)
                if engram_reset:
                    self._engram_weights_loaded = False
                return result

            _sleep_with_engram_tracking._verl_engram_sleep_hooked = True
            cls.sleep = _sleep_with_engram_tracking

        load_config = getattr(vllm_config, "load_config", None)
        load_format = str(getattr(load_config, "load_format", "dummy") or "dummy").lower()
        model_config = getattr(vllm_config, "model_config", None)
        architectures = getattr(model_config, "architectures", None) or ()

        instance = super().__new__(cls)
        instance._nvfp4_per_token_config = nvfp4_per_token_config
        instance._is_engram_model = any(arch in ENGRAM_MODEL_ARCHITECTURES for arch in architectures)
        instance._engram_weights_loaded = load_format != "dummy"
        instance._quantized_reload_cache = None
        return instance

    def _get_drafter_model(self):
        """Return the V1 drafter or V2 speculator model, if available."""
        # V2 renamed the draft-model owner to speculator. Resolve both so MTP
        # weight loading, buffer updates, and post-processing include its model.
        for attr in ("drafter", "speculator"):
            owner = getattr(self.model_runner, attr, None)
            model = getattr(owner, "model", None)
            if model is not None:
                return model
        return None

    def _get_draft_model_config(self):
        """Return the draft model config from speculative_config, or None."""
        spec = self.model_runner.vllm_config.speculative_config
        return spec.draft_model_config if spec is not None and spec.draft_model_config is not None else None

    def _use_mtp_drafter_weight_sync(self):
        """Return whether the vLLM MTP drafter should receive actor weights."""
        spec = self.model_runner.vllm_config.speculative_config
        return spec is not None and spec.method == "mtp" and self._get_drafter_model() is not None

    def _iter_all_models(self):
        """Yield models that need weight updates.

        Only vLLM MTP drafter sync is supported for now. Independent non-MTP
        draft models are not compatible with actor weight loading through this path.
        """
        yield self.model_runner.model
        if self._use_mtp_drafter_weight_sync():
            yield self._get_drafter_model()

    def _iter_all_models_with_config(self):
        """Yield (model, model_config) for models that need post-processing."""
        yield self.model_runner.model, self.model_runner.vllm_config.model_config
        if self._use_mtp_drafter_weight_sync():
            draft_cfg = self._get_draft_model_config()
            if draft_cfg is not None:
                yield self._get_drafter_model(), draft_cfg

    def monkey_patch_model(self, vocab_size: int, banned_token_ids: Optional[list[int]] = None):
        for model in self._iter_all_models():
            # patch compute_logits to avoid sampling OOV and other illegal tokens
            monkey_patch_compute_logits(model, vocab_size, banned_token_ids)
            # patch weight loader to support MoE model
            patch_vllm_moe_model_weight_loader(model)
        if self._nvfp4_per_token_config is not None:
            from verl.workers.rollout.vllm.patch.quant_patch import (
                attest_nvfp4_per_token_runtime,
                clear_kv_cache,
            )

            # get_model() unwraps vLLM's CUDA-graph wrapper.
            model = self.model_runner.get_model()
            attest_nvfp4_per_token_runtime(model, self._nvfp4_per_token_config)
            clear_kv_cache(model)

    def _ensure_device(self) -> torch.device:
        if getattr(self, "device", None) is None:
            # vLLM workers may leave self.device unset on non-CUDA platforms (e.g. NPU);
            # fall back to the worker's local rank on the current accelerator.
            self.device = torch.device(f"{get_device_name()}:{self.local_rank}")
        return self.device

    @contextmanager
    def _weight_reload_context(self):
        """Bracket a base-weight update and report whether IPC bucket views must be copied."""
        eplb = getattr(self.model_runner, "eplb_state", None)
        if eplb is not None and not getattr(eplb, "static_mode", False):
            raise NotImplementedError("Dynamic EPLB is not supported during vLLM weight reload")

        from vllm.config import set_current_vllm_config

        device = self._ensure_device()
        models = tuple(self._iter_all_models_with_config())
        with set_current_vllm_config(self.model_runner.vllm_config):
            reload_context = self._native_weight_reload(models, device)
            if is_npu_available:
                reload_context = ascend_weight_reload(self.model_runner, models, reload_context)
            elif torch.version.hip is not None:
                reload_context = rocm_weight_reload(self.model_runner, models, reload_context)
            with reload_context as copy_views:
                yield copy_views

    @staticmethod
    def _should_copy_bucket_views(models) -> bool:
        """Layerwise may retain shards after the next bucket overwrites their storage."""
        from vllm.model_executor.model_loader.reload.direct import direct_reload_active

        # Check after start_reload because the target and MTP drafter can use different modes.
        return any(not direct_reload_active(model) for model, _ in models)

    @contextmanager
    def _native_weight_reload(self, models, device):
        """Share vLLM's native lifecycle across IPC and in-worker pulls."""
        from vllm.model_executor.model_loader.reload import finish_reload, start_reload

        for model, _ in models:
            start_reload(model)

        yield self._should_copy_bucket_views(models)

        for model, model_config in models:
            finish_reload(model, model_config, device)
        if is_quantized_model(self.model_runner.vllm_config):
            for model, _ in models:
                reset_uncalibrated_kv_cache_scales(model)

    def update_weights_from_ipc(
        self,
        peft_config: dict = None,
        base_sync_done=False,
        use_shm: bool = False,
    ):
        """Update the weights of the rollout model."""
        device = self._ensure_device()

        # =========================== step 1: prepare for weight loading ===========================
        lora_sync = bool(peft_config and base_sync_done)
        if lora_sync:
            # Remove the old LoRA before the new one arrives (applied after is_last below).
            self.remove_lora(VLLM_LORA_INT_ID)
            logger.info("LoRA adapter sync: remove old lora and prepare new lora")

        cache: QuantizedReloadCache | None = None
        pending: dict[str, dict[str, torch.Tensor]] = {}
        if not lora_sync and is_quantized_model(self.model_runner.vllm_config):
            cache = self._quantized_reload_cache
            if cache is None:
                get_model = getattr(self.model_runner, "get_model", None)
                model = get_model() if callable(get_model) else self.model_runner.model
                cache = QuantizedReloadCache(getattr(model, "packed_modules_mapping", None) or {})

        # =========================== step 2: receive weights and update ===========================
        # LoRA adapters need a single complete tensor dict per ``add_lora``, but
        # the bucketed transport may split one across buckets. Accumulate and
        # apply only after ``is_last``.
        lora_weights: dict[str, torch.Tensor] | None = {} if lora_sync else None
        lora_config = getattr(getattr(self.model_runner, "lora_manager", None), "lora_config", None)
        lora_dtype = getattr(lora_config, "lora_dtype", None)
        pin_memory = False
        if lora_weights is not None and isinstance(lora_dtype, torch.dtype):
            from vllm.utils.platform_utils import is_pin_memory_available

            pin_memory = is_pin_memory_available()

        received_engram_from_ipc = False
        post_reload_engram = None
        with ExitStack() as reload_stack:
            if cache is None:
                copy_bucket_views = reload_stack.enter_context(
                    nullcontext(False) if lora_sync else self._weight_reload_context()
                )
                reload_started = True
                reload_copy_views = bool(copy_bucket_views)
            else:
                copy_bucket_views = False
                reload_started = False
                reload_copy_views = False

            def start_model_reload() -> None:
                nonlocal reload_started, reload_copy_views
                if not reload_started:
                    reload_copy_views = bool(reload_stack.enter_context(self._weight_reload_context()))
                    reload_started = True

            def on_bucket_received(weights: list[tuple[str, torch.Tensor]], is_last: bool) -> None:
                nonlocal received_engram_from_ipc
                if lora_weights is not None:
                    # Copy: add_lora keeps these past the callback (reused IPC buffer, #6454). One CPU block per
                    # bucket in vLLM's LoRA dtype turns vLLM's per-tensor cast and pin_memory into no-ops.
                    if isinstance(lora_dtype, torch.dtype) and weights:
                        sizes = [tensor.numel() for _, tensor in weights]
                        block = torch.empty(sum(sizes), dtype=lora_dtype, device="cpu", pin_memory=pin_memory)
                        parts = block.split(sizes)
                        for part, (_, tensor) in zip(parts, weights, strict=True):
                            part.copy_(tensor.reshape(-1))
                        lora_weights.update(
                            (name, part.view(tensor.shape)) for (name, tensor), part in zip(weights, parts, strict=True)
                        )
                    else:
                        lora_weights.update((name, tensor.clone()) for name, tensor in weights)
                    if not is_last:
                        return
                    self._update_weights(
                        list(lora_weights.items()),
                        peft_config=peft_config,
                        base_sync_done=base_sync_done,
                    )
                    lora_weights.clear()
                    return
                if (
                    self._is_engram_model
                    and not received_engram_from_ipc
                    and any(is_engram_table_param(name) for name, _ in weights)
                ):
                    received_engram_from_ipc = True
                if cache is not None:
                    if not reload_started:
                        if not weights:
                            return
                        start_model_reload()
                    for batch in cache.batches(weights, pending, device, is_last, copy_views=reload_copy_views):
                        self._update_weights(batch, peft_config=peft_config, base_sync_done=base_sync_done)
                    return
                self._update_weights(
                    weights,
                    peft_config=peft_config,
                    base_sync_done=base_sync_done,
                )

            receiver = BucketedWeightReceiver(
                zmq_handle=self._get_zmq_handle(),
                device=device,
                use_shm=use_shm,
                copy_bucket_views=copy_bucket_views,
            )
            receiver.receive_weights(on_bucket_received=on_bucket_received)
            if cache is not None and not reload_started:
                # An empty IPC stream is a no-op unless Engram tables still need loading from disk.
                if not self._is_engram_model or self._engram_weights_loaded:
                    return
                start_model_reload()
            if lora_weights is None:
                post_reload_engram = self._sync_engram_weights_if_needed(
                    received_engram_from_ipc=received_engram_from_ipc
                )

        if cache is not None and cache.seeded:
            self._quantized_reload_cache = cache

        if post_reload_engram is not None:
            post_reload_engram()

        if lora_sync:
            logger.info("LoRA adapter sync, no post-process needed")

    def _is_vllm_layerwise_reload(self) -> bool:
        try:
            from vllm.model_executor.model_loader.reload.direct import direct_reload_enabled
        except ImportError:
            return False
        try:
            from vllm.model_executor.model_loader.reload.lifecycle import reloads_directly
        except ImportError:
            return not bool(direct_reload_enabled())
        return not all(reloads_directly(model) for model in self._iter_all_models())

    def _get_sharded_p2p_layout(self) -> Optional[dict]:
        """Return RolloutLayout for sharded_p2p planning, or None when EPLB disables ownership."""
        is_layerwise = self._is_vllm_layerwise_reload()
        try:
            layout = self.get_weight_ownership(include_rank_local=not is_layerwise)
        except NotImplementedError:
            return None
        if is_layerwise and layout is not None:
            # Layerwise reload runs model.load_weights() on full tensors; keep EP/PP ownership
            # filtering while stripping TP rank-local slices and forcing named_tensors wire format.
            layout = dict(layout)
            layout.pop("slices", None)
            layout["wire_formats"] = ["named_tensors"]
        return layout

    def sharded_p2p_rpc(self, op: str, payload: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Direct in-worker ShardedP2PCheckpointEngine RPC executed on every vLLM WorkerProc.

        Returns an explicit ``{"ok": bool, ...}`` envelope so ``MultiprocExecutor.collective_rpc``
        always drains every worker's response queue and surfaces full per-worker tracebacks.
        """
        try:
            result = self._exec_sharded_p2p_rpc(op, payload or {})
            return {"ok": True, "result": result}
        except Exception as exc:  # noqa: BLE001
            logger.exception("sharded_p2p_rpc(%s) failed", op)
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            }

    def _exec_sharded_p2p_rpc(self, op: str, payload: dict[str, Any]) -> Any:
        from verl.checkpoint_engine.sharded_p2p_receiver import ShardedP2PWeightReceiver

        receiver: Optional[ShardedP2PWeightReceiver] = getattr(self, "_sharded_p2p_receiver", None)
        if op in ("finalize", "close"):
            if receiver is not None:
                receiver.dispatch_control_op(op, payload)
                if op == "close":
                    self._sharded_p2p_receiver = None
            return None
        if receiver is None:
            receiver = ShardedP2PWeightReceiver()
            self._sharded_p2p_receiver = receiver
        if op in ("prepare", "init"):
            return receiver.dispatch_control_op(op, payload)
        if op == "apply":
            device = self._ensure_device()
            received_engram = False

            def on_bucket(weights: list[tuple[str, torch.Tensor]]) -> None:
                nonlocal received_engram
                if (
                    self._is_engram_model
                    and not received_engram
                    and any(is_engram_table_param(name) for name, _ in weights)
                ):
                    received_engram = True
                self._update_weights(weights, peft_config=None, base_sync_done=False)

            post_reload_engram = None
            with torch.no_grad(), self._weight_reload_context() as copy_bucket_views:
                # Bind rollout layout inside _weight_reload_context() so rank_local_bake dry-run
                # probes see checkpoint-layout parameter views after start_reload() (e.g. Ascend
                # FusedMoE weights that process_weights_after_loading transposes in runtime layout).
                receiver.bind_layout(self._get_sharded_p2p_layout)
                receiver.apply(
                    device=device,
                    on_bucket=on_bucket,
                    global_steps=payload.get("global_steps"),
                    clone_device_views=bool(copy_bucket_views),
                )
                post_reload_engram = self._sync_engram_weights_if_needed(received_engram_from_ipc=received_engram)
            if post_reload_engram is not None:
                post_reload_engram()
            return None
        raise ValueError(f"Unknown sharded_p2p_rpc op: {op!r}")

    def _apply_buffer_updates_all_models(self, buffer_updates, main_named_buffers):
        """Apply buffer updates to the main model and any synced MTP drafter.

        The main model (yielded first) reuses the prebuilt ``named_buffers`` map;
        the drafter builds its own. Returns buffers applied to the main model.
        """
        models = list(self._iter_all_models())
        loaded = apply_buffer_updates(models[0], buffer_updates, named_buffers=main_named_buffers)
        for model in models[1:]:
            apply_buffer_updates(model, buffer_updates)
        return loaded

    def _update_weights(
        self,
        weights: list[tuple[str, torch.Tensor]],
        peft_config: dict,
        base_sync_done: bool,
    ):
        if peft_config and base_sync_done:
            # The caller already copied these out of the receiver's reused IPC bucket buffer (#6454).
            weights = dict(weights)
            lora_request = TensorLoRARequest(
                lora_name=VLLM_LORA_NAME,
                lora_int_id=VLLM_LORA_INT_ID,
                lora_path=VLLM_LORA_PATH,
                peft_config=peft_config,
                lora_tensors=weights,
            )
            self.add_lora(lora_request)
            logger.info(f"vLLM load weights, loaded_params: {len(weights)}")
        else:
            param_updates, buffer_updates, named_buffers = split_buffer_updates(self.model_runner.model, weights)
            plan = getattr(self, "_rank_local_plan", None)
            if plan is not None and param_updates:
                from verl.workers.rollout import rank_local_bake

                param_updates = rank_local_bake.apply(self.model_runner.model, plan, param_updates)
            if param_updates:
                from verl.workers.rollout.vllm.patch.npu_patch import normalize_npu_mxfp4_weight_names

                for model in self._iter_all_models():
                    model_updates = drop_tied_alias_updates(model, param_updates)
                    model_updates = normalize_npu_mxfp4_weight_names(model, model_updates)
                    if peft_config is None:
                        model.load_weights(model_updates)
                    else:
                        names = {n for n, _ in model.named_parameters(remove_duplicate=False)}
                        names.update(n for n, _ in model.named_buffers())
                        model.load_weights((resolve_weight_name(model, n, names), t) for n, t in model_updates)
            loaded_buffers = self._apply_buffer_updates_all_models(buffer_updates, named_buffers)
            logger.info(f"vLLM load weights, loaded_params: {len(param_updates)}, loaded_buffers: {loaded_buffers}")

    def _get_zmq_handle(self) -> str:
        """Get ZMQ handle for communication.

        Uses Ray job id + replica_rank + rollout-local rank to match the sender
        side and avoid cross-job collisions on shared hosts.
        In PD mode, each engine actor's local ranks start at 0; the optional
        VERL_ZMQ_BASE_TRAINER_RANK offset maps them back to trainer ranks.
        """
        replica_rank = os.environ.get("VERL_REPLICA_RANK", "0")
        job_id = os.environ.get("VERL_RAY_JOB_ID", "0")
        vllm_config = getattr(self.model_runner, "vllm_config", None)
        parallel_config = getattr(vllm_config, "parallel_config", None)
        local_rank = _resolve_vllm_weight_sync_local_rank(self.local_rank, parallel_config)
        trainer_rank_base = os.environ.get("VERL_ZMQ_BASE_TRAINER_RANK")
        trainer_rank = int(trainer_rank_base) + local_rank if trainer_rank_base is not None else local_rank
        return f"ipc:///tmp/rl-colocate-zmq-{job_id}-replica-{replica_rank}-rank-{trainer_rank}.sock"

    def get_weight_ownership(self, *, include_rank_local: bool = True) -> dict:
        """This worker's parallel layout and resident experts, as a ``RolloutLayout`` dict."""
        from vllm.distributed import parallel_state as ps

        pc = self.model_runner.vllm_config.parallel_config
        if getattr(pc, "enable_eplb", False):
            raise NotImplementedError(
                "get_weight_ownership does not support EPLB: expert_map indexes physical expert slots, "
                "not logical checkpoint IDs, and EPLB rebalances slots across ranks during generation"
            )
        out = {
            "tp_size": int(pc.tensor_parallel_size),
            "tp_rank": int(ps.get_tensor_model_parallel_rank()),
            "pp_size": int(pc.pipeline_parallel_size),
            "pp_rank": int(ps.get_pp_group().rank_in_group) if pc.pipeline_parallel_size > 1 else 0,
            "ep_size": 1,
            "ep_rank": 0,
            "layer_range": None,
            "local_experts": {},
        }
        model = self.model_runner.model
        # pipeline stage: models built with make_layers() expose start_layer/end_layer. Not set at
        # PP=1, where (0, num_layers) would only drop layers numbered past it (MTP layers)
        if pc.pipeline_parallel_size > 1:
            for mod in model.modules():
                if hasattr(mod, "start_layer") and hasattr(mod, "end_layer"):
                    out["layer_range"] = (int(mod.start_layer), int(mod.end_layer))
                    break
        if getattr(pc, "enable_expert_parallel", False):
            # expert_map: global expert id -> local slot, -1 for experts on other ranks. Newer vLLM keeps
            # it on the expert_map_manager; the module's own expert_map is the 0/1 expert_mask there when
            # an AITER kernel is active, which would make every expert look resident.
            for name, mod in model.named_modules():
                mgr = getattr(mod, "expert_map_manager", None)
                emap = getattr(mgr, "expert_map", None) if mgr is not None else None
                if emap is None:
                    emap = getattr(mod, "expert_map", None)
                if emap is None:
                    continue
                m = _LAYER_RE.search(name + ".")
                if m is None:
                    continue
                emap_cpu = emap.detach().cpu()
                local_ids = [int(i) for i in torch.nonzero(emap_cpu >= 0).flatten().tolist()]
                out["local_experts"][int(m.group(1))] = local_ids
                ep_size = getattr(mod, "ep_size", None) or getattr(mgr, "ep_size", None)
                ep_rank = getattr(mod, "ep_rank", None) or getattr(mgr, "ep_rank", None)
                if ep_size is not None:
                    out["ep_size"], out["ep_rank"] = int(ep_size), int(ep_rank or 0)
        if include_rank_local:
            plan = self._get_rank_local_plan()
            if plan is not None and plan.slices:
                out["wire_formats"] = ["named_tensors", "rank_local_named_tensors"]
                out["slices"] = plan.slices
        return out

    def _get_rank_local_plan(self):
        """The rank-local plan, baked on the first call; ``None`` where boxes cannot be used.

        Plain bf16 TP only: quantized weights are converted on load, LoRA syncs adapters, an MTP
        drafter loads the same names again, and the bake does not handle PP. Under EP each resident
        expert is loaded whole, so experts get no box.
        """
        if not hasattr(self, "_rank_local_plan"):
            self._rank_local_plan = None
            cfg = self.model_runner.vllm_config
            pc = cfg.parallel_config
            if (
                pc.tensor_parallel_size > 1
                and pc.pipeline_parallel_size == 1
                and cfg.quant_config is None
                and cfg.lora_config is None
                and cfg.speculative_config is None
                and os.path.isdir(cfg.model_config.model)  # hub ids are not resolved: full tensors
            ):
                from verl.workers.rollout import rank_local_bake

                hf_config = getattr(cfg.model_config, "hf_config", None)
                model_type = getattr(hf_config, "model_type", None)
                with _checkpoint_layout_for_bake(self.model_runner.model):
                    self._rank_local_plan = rank_local_bake.bake(
                        self.model_runner.model, cfg.model_config.model, model_type=model_type
                    )
        return self._rank_local_plan

    def _has_unpreserved_device_engram(self) -> bool:
        model_runner = getattr(self, "model_runner", None)
        if model_runner is None or getattr(model_runner, "model", None) is None:
            return False
        vllm_config = getattr(model_runner, "vllm_config", None)
        model_config = getattr(vllm_config, "model_config", None)
        preserve_patterns = getattr(model_config, "sleep_preserve_parameter_names", None)
        models_with_prefix: list[tuple[torch.nn.Module, str]] = [(model_runner.model, "")]
        if self._use_mtp_drafter_weight_sync():
            models_with_prefix.append((self._get_drafter_model(), "draft."))
        return has_unpreserved_device_engram_params(models_with_prefix, preserve_patterns)

    def _sync_engram_weights_if_needed(self, *, received_engram_from_ipc: bool) -> Optional[Callable[[], None]]:
        if not self._is_engram_model:
            return None
        if received_engram_from_ipc:
            self._engram_weights_loaded = True
            return None
        if self._engram_weights_loaded:
            return None

        model_config = self.model_runner.vllm_config.model_config
        model_path = getattr(model_config, "model_weights", None) or model_config.model
        loaded, post_reload = sync_engram_weights(
            models=list(self._iter_all_models()),
            model_path=model_path,
            load_batch=lambda batch: self._update_weights(batch, peft_config=None, base_sync_done=False),
        )
        if loaded:
            self._engram_weights_loaded = True
            return None
        if post_reload is None:
            return None

        def _finish_post_reload() -> None:
            post_reload()
            self._engram_weights_loaded = True

        return _finish_post_reload


class SuppressSignalInThread:
    def __enter__(self):
        self.original_signal = signal.signal

        def no_op_signal(sig, action):
            if threading.current_thread() is not threading.main_thread():
                print(f"Ignored signal {sig} in thread {threading.current_thread().name}")
                return
            return self.original_signal(sig, action)

        signal.signal = no_op_signal
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        signal.signal = self.original_signal


@functools.lru_cache(maxsize=1)
def _optional_bool_vllm_args() -> set[str]:
    """Return boolean engine fields for which omitting False changes semantics.

    For such fields an omitted flag leaves the None default, which vLLM can
    resolve to True at engine-config time (e.g. `enable_prefix_caching`), so
    an explicit False must be serialized as `--no-<flag>` instead of being
    dropped. Some vLLM versions annotate delayed-default fields as plain bool
    despite a None default (e.g. enable_flashinfer_autotune in 0.26). Plain
    bool fields defaulting to True also require an explicit negative flag.
    """
    from vllm.engine.arg_utils import AsyncEngineArgs

    return {
        f.name
        for f in dataclasses.fields(AsyncEngineArgs)
        if set(get_args(f.type)) == {bool, type(None)} or (f.type is bool and (f.default is None or f.default is True))
    }


def build_cli_args_from_config(config: dict[str, Any]) -> list[str]:
    """
    Convert a config dictionary to CLI arguments for vLLM server.

    Handles different value types appropriately:
    - None: skipped
    - bool True: adds '--key'
    - bool False: adds '--no-key' for optional boolean engine args or plain
      boolean engine args defaulting to None/True, otherwise skipped
    - list: expands to '--key item1 item2 ...'
    - empty list: skipped (vLLM uses nargs="+" which requires at least one value)
    - dict: JSON serialized
    - other: string converted

    Args:
        config: Dictionary of configuration key-value pairs

    Returns:
        List of CLI argument strings
    """
    cli_args = []
    for k, v in config.items():
        if v is None:
            continue
        if isinstance(v, bool):
            if v:
                cli_args.append(f"--{k}")
            elif k.replace("-", "_") in _optional_bool_vllm_args():
                # Omission may preserve True or resolve a delayed None to True.
                cli_args.append(f"--no-{k}")
        elif isinstance(v, list):
            if not v:
                # Skip empty lists - vLLM uses nargs="+" which requires at least one value
                continue
            # Lists need to be expanded as multiple separate arguments
            # e.g., --cuda-graph-sizes 1 2 4 8 becomes ['--cuda-graph-sizes', '1', '2', '4', '8']
            cli_args.append(f"--{k}")
            cli_args.extend([str(item) for item in v])
        else:
            cli_args.append(f"--{k}")
            # Use json.dumps for dict to ensure valid JSON format
            cli_args.append(json.dumps(v) if isinstance(v, dict) else str(v))
    return cli_args


def build_mtp_speculative_config(
    method: str, num_speculative_tokens: int, engine_speculative_config: Any = None
) -> dict[str, Any]:
    """Build vLLM's MTP speculative config, applying rollout engine overrides."""
    if engine_speculative_config is None:
        engine_speculative_config = {}
    if isinstance(engine_speculative_config, str):
        engine_speculative_config = json.loads(engine_speculative_config)
    if not isinstance(engine_speculative_config, Mapping):
        raise TypeError("rollout.engine_kwargs.vllm.speculative_config must be a mapping when MTP rollout is enabled")

    return {
        "method": method,
        "num_speculative_tokens": num_speculative_tokens,
        **{key: val for key, val in engine_speculative_config.items() if val is not None},
    }


def extract_prompt_logprobs(output: RequestOutput, num_prompt_logprobs: Optional[int], result_dict: dict[str, list]):
    """Extract prompt log probabilities from generation output."""
    if num_prompt_logprobs is None:
        return

    prompt_logprobs_ls, prompt_ids_ls = [], []
    # NOTE: logprob of first prompt token is None. Index instead of slicing [1:]: FlatLogprobs in vLLM < 0.29 raises
    # IndexError on an empty slice, i.e. a one-token prompt.
    for position in range(1, len(output.prompt_logprobs)):
        logprobs_dict = output.prompt_logprobs[position]
        if num_prompt_logprobs == 0:
            token_id_str = list(logprobs_dict.keys())[0]
            logprob = logprobs_dict[token_id_str].logprob
            prompt_logprobs_ls.append([logprob])
            prompt_ids_ls.append([int(token_id_str)])
        else:
            prompt_ids = [None] * num_prompt_logprobs
            prompt_logprobs = [None] * num_prompt_logprobs
            # We get either top-k logprobs or top-k plus the sampled logprob (if sampled token is not in top-k)
            assert len(logprobs_dict) in [num_prompt_logprobs, num_prompt_logprobs + 1], len(logprobs_dict)
            for token_id_str, token_logprob in logprobs_dict.items():
                rank = token_logprob.rank
                if rank > num_prompt_logprobs:
                    continue  # the sampled token is not in the top-k
                logprob = token_logprob.logprob
                prompt_ids[rank - 1] = int(token_id_str)
                prompt_logprobs[rank - 1] = logprob
            prompt_logprobs_ls.append(prompt_logprobs)
            prompt_ids_ls.append(prompt_ids)

    # NOTE: pad a dummy prompt logprob for last prompt token.
    prompt_logprobs_ls.append([0.0] * max(num_prompt_logprobs, 1))
    prompt_ids_ls.append([0] * max(num_prompt_logprobs, 1))

    result_dict["prompt_ids"] = prompt_ids_ls
    result_dict["prompt_logprobs"] = prompt_logprobs_ls
