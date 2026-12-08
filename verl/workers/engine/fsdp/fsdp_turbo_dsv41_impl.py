# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""FSDP-Turbo engine for DeepSeek-V4.1 under verl's packed-TND RL layout.

The generic :mod:`verl.workers.engine.fsdp.fsdp_turbo_impl` builds the model
through verl's HuggingFace path and drives FSDP-Turbo through dense
``[batch, seq]`` inputs. DeepSeek-V4.1 keeps its own training model: its
``config.json`` drives a bespoke backbone (host-offload Engram tables, packed
expert tensors, packed-TND attention), and the reference forward accepts a
single packed token stream plus the per-document lengths. This engine is the
bridge between the two. All model construction knobs come from
``fsdp_config.turbo_config`` (the schema FSDP-Turbo's own trainer consumes) and
the checkpoint path comes from verl's resolved ``HFModelConfig``, so neither
side reads the other's configuration format.

Supported layout: packed TND, i.e. ``model.use_remove_padding=True`` and
``turbo_config.data.sfa_layout='TND'``. The KV-AllGather context-parallel group
cuts the packed stream inside the model's TND runtime, so verl's Ulysses
slicing stays off; the runtime also re-gathers the local log-probs, and the
per-vocabulary chunked head keeps the ``[tokens, vocab]`` fp32 logits out of
device memory.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import asdict

import torch
import torch.distributed as dist

from verl.utils.distributed.device import get_device_id
from verl.utils.tensor import tensordict_utils as tu

from ..base import EngineRegistry
from .fsdp_turbo_impl import FSDPTurboEngineWithLMHead

logger = logging.getLogger(__name__)


_VLLM_CUSTOM_OPP_ENV = "ASCEND_CUSTOM_OPP_PATH"


def _disable_vllm_custom_opp_vendor() -> None:
    """Keep vllm-ascend's vendored CANN operator package out of training workers.

    ``vllm_ascend.utils.bootstrap_custom_op_env()`` prepends its bundled
    ``_cann_ops_custom/vendors/custom_transformer`` to ``ASCEND_CUSTOM_OPP_PATH``.
    That vendor's ``aclnnSparseFlashMlaMetadata`` is incompatible with the
    training contract: with ``has_cmp_kv=false`` it requires ``cmp_ratio=0``,
    while the training path passes ``compress_ratio or 1`` (the standard CANN
    operator accepts 1), and forcing 0 selects the 1024 metadata layout where
    the standard implementation uses 2048 -- the two layouts cannot be mixed.
    ACL resolves ``ASCEND_CUSTOM_OPP_PATH`` on the first operator call and
    ``bootstrap_custom_op_env`` runs lazily, so stripping the
    ``_cann_ops_custom`` entries here (at import time and again right before
    the model is built) keeps the training workers on the standard operator.
    The rollout engine runs in its own process and keeps using the vendor.
    """
    was_set = os.environ.get(_VLLM_CUSTOM_OPP_ENV)

    def _strip_vendor_entries() -> None:
        """Drop only vllm-ascend's ``_cann_ops_custom`` entries; keep other custom vendors."""
        raw = os.environ.get(_VLLM_CUSTOM_OPP_ENV)
        if not raw:
            return
        kept = os.pathsep.join(
            part for part in raw.split(os.pathsep) if part and "_cann_ops_custom" not in part
        )
        if kept:
            os.environ[_VLLM_CUSTOM_OPP_ENV] = kept
        else:
            os.environ.pop(_VLLM_CUSTOM_OPP_ENV, None)

    _strip_vendor_entries()
    if was_set is not None:
        # If the variable was set before ``import torch_npu``, ACL init may have
        # bound the vendor already; the launcher environment should stay free of
        # it. This warning keeps that failure mode visible.
        logger.warning(
            "ASCEND_CUSTOM_OPP_PATH was present when the training vendor guard ran (%s). "
            "If it was set before import torch_npu, the vllm custom vendor is already "
            "bound and packed-TND SFA metadata will fail with EZ0026; otherwise it was "
            "just stripped. Keep the launcher environment free of it.",
            was_set,
        )
    try:
        from vllm_ascend import utils as vllm_ascend_utils
    except ImportError:
        vllm_ascend_utils = None
    if vllm_ascend_utils is not None:
        if not getattr(vllm_ascend_utils, "_VERL_TRAIN_VENDOR_DISABLED", False):
            def _skip_bootstrap_custom_op_env(*args, **kwargs):
                return None

            vllm_ascend_utils.bootstrap_custom_op_env = _skip_bootstrap_custom_op_env
            vllm_ascend_utils._VERL_TRAIN_VENDOR_DISABLED = True
        platform_mod = sys.modules.get("vllm_ascend.platform")
        if platform_mod is not None:
            platform_mod.bootstrap_custom_op_env = vllm_ascend_utils.bootstrap_custom_op_env
    # The imports above can re-prepend the vendor as a side effect; leave the
    # environment clean regardless of ordering.
    _strip_vendor_entries()


_disable_vllm_custom_opp_vendor()

# Packed expert parameters. Every rank has to emit all experts for the rollout
# weight sync, but one block at a time: the all-gather of a complete packed
# tensor does not fit next to the rollout engine's weights in the same HBM.
_FUSED_EXPERT_SUFFIXES = (".ffn.experts.gate_up_proj", ".ffn.experts.down_proj")


# Host-offload Engram table name as exported by a plain module state_dict, and
# the per-EP-shard rename that FSDP-Turbo's ``host_offload_engram`` applies in
# ``_save_to_state_dict`` (``<name>.ep_shard_<rank>_of_<size>``).
_ENGRAM_EMBED_SUFFIX = ".engram.embed.weight"
_EP_SHARD_SUFFIX = re.compile(r"\.ep_shard_\d+_of_\d+$")


def _is_host_engram_param(name: str, param: torch.Tensor) -> bool:
    """Whether ``param`` is a host-offload Engram table (never synced to rollout)."""
    # ``state_dict()`` hands out detached tensors, so the parameter attribute is
    # gone by export time. The name check stays local on purpose: importing the
    # rollout package (``verl.workers.rollout.vllm``) applies the vLLM NPU
    # patches at import time, which must not happen on the trainer side.
    if getattr(param, "_engram_host_offload", False):
        return True
    return _EP_SHARD_SUFFIX.sub("", name).endswith(_ENGRAM_EMBED_SUFFIX)


class _KeepTrainFlagEvalCtx:
    """Run an eval-mode context while leaving the module in ``train()`` mode.

    FSDP-Turbo's context-parallel forward currently implements the training
    path only, and verl's log-prob passes run under ``engine.eval_mode()`` with
    gradients disabled by the caller. Only the ``training`` flag is restored;
    everything else (offload enter/exit, mode bookkeeping) still runs.
    """

    def __init__(self, inner, module: torch.nn.Module):
        self._inner = inner
        self._module = module

    def __enter__(self):
        result = self._inner.__enter__()
        self._module.train()
        return result

    def __exit__(self, *exc_info):
        return self._inner.__exit__(*exc_info)


def _pad_nested_to_multiple(micro_batch, multiple: int) -> None:
    """Pad every nested per-token tensor to a multiple of ``multiple``.

    The packed-TND runtime cuts the packed stream at compression-unit
    boundaries, so every document length must be divisible by the model's
    compression-ratio LCM. Padding is appended per document; only nested
    tensors that share ``input_ids``' offsets are touched (response-side
    tensors such as ``old_log_probs`` keep their own layout).
    """
    input_ids = micro_batch.get("input_ids")
    if not isinstance(input_ids, torch.Tensor) or not input_ids.is_nested or multiple <= 1:
        return

    offsets = input_ids.offsets()
    lengths = offsets.diff()
    new_lengths = (lengths + multiple - 1) // multiple * multiple
    if torch.equal(new_lengths, lengths):
        return

    new_offsets = torch.cat([offsets.new_zeros(1), torch.cumsum(new_lengths, dim=0)])
    pad_token_id = tu.get_non_tensor_data(data=micro_batch, key="pad_token_id", default=0)
    fill_values = {"input_ids": pad_token_id, "token_types": -1}
    for key in list(micro_batch.keys()):
        tensor = micro_batch.get(key)
        if not isinstance(tensor, torch.Tensor) or not tensor.is_nested:
            continue
        if not torch.equal(tensor.offsets(), offsets):
            continue
        values = tensor.values()
        chunks = []
        for start, length, target in zip(
            offsets[:-1].tolist(), lengths.tolist(), new_lengths.tolist(), strict=True
        ):
            chunks.append(values[start : start + length])
            if target > length:
                fill = fill_values.get(key, 0)
                chunks.append(values.new_full((target - length, *values.shape[1:]), fill))
        micro_batch[key] = torch.nested.nested_tensor_from_jagged(torch.cat(chunks), new_offsets)


def _trim_nested_to_offsets(tensor: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Drop the per-document padding appended before the packed-TND split."""
    padded_offsets = tensor.offsets()
    if torch.equal(padded_offsets, offsets):
        return tensor

    lengths = offsets.diff().tolist()
    starts = padded_offsets[:-1].tolist()
    values = tensor.values()
    chunks = [values[start : start + length] for start, length in zip(starts, lengths, strict=True)]
    return torch.nested.nested_tensor_from_jagged(torch.cat(chunks), offsets)


def _normalize_dsv41_images(images):
    """Rehydrate DeepSeek-V4.1 ``ImageInput`` records that crossed a boundary as dicts.

    Pydantic's ``model_dump`` (``AgentLoopOutput.as_dict``) and the TransferQueue's
    object serialization can turn the dataclass image records into plain dicts.
    The model's ``merge_image_embeddings`` indexes ``img.patches``/``img.types``,
    so rebuild the dataclass here (and restore the bf16 patch dtype) instead of
    failing at the first training forward.
    """
    from fsdp_turbo.models.deepseek.deepseek_v41.image_processor import ImageInput

    normalized = []
    for sample in images:
        records = []
        for image in sample or ():
            if isinstance(image, dict):
                records.append(
                    ImageInput(
                        start=int(image["start"]),
                        patches=torch.as_tensor(image["patches"]).to(torch.bfloat16),
                        n_vit_h=int(image["n_vit_h"]),
                        n_vit_w=int(image["n_vit_w"]),
                        types=torch.as_tensor(image["types"], dtype=torch.long),
                    )
                )
            else:
                records.append(image)
        normalized.append(records)
    return normalized


def _tnd_sample_layout(micro_batch, padded_lens):
    """Per-sample real token counts and prompt left padding.

    A padded verl batch carries ``prompts`` [B, prompt_len] with the prompt side
    left-padded and the response side right-padded; the real token count is the
    sum of both ``attention_mask`` halves (same convention as
    ``no_padding_2_padding``). The packed micro-batch has no dense prompts, in
    which case every left pad is zero.
    """
    prompts = micro_batch.get("prompts")
    mask = micro_batch.get("attention_mask")
    if (
        isinstance(prompts, torch.Tensor)
        and isinstance(mask, torch.Tensor)
        and not prompts.is_nested
        and not mask.is_nested
    ):
        prompt_len = int(prompts.shape[1])
        prompt_lens = mask[:, :prompt_len].sum(dim=1)
        response_lens = mask[:, prompt_len:].sum(dim=1)
        real_lens = [int(x) for x in (prompt_lens + response_lens).tolist()]
        left_pads = [prompt_len - int(x) for x in prompt_lens.tolist()]
        if len(real_lens) == len(padded_lens):
            return real_lens, left_pads
    return list(padded_lens), [0] * len(padded_lens)


def _pack_tnd_vision_inputs(model_inputs, micro_batch, offsets) -> None:
    """Fold the per-sample VL records into the single packed TND stream.

    ``super().prepare_model_inputs`` merges ``multi_modal_inputs`` into
    ``model_inputs`` as a dense [B, L] ``token_types`` map plus one image-record
    list per sample. Packed TND is one batch element, so:

    * ``token_types`` is copied into the packed [1, total] stream (the model's
      per-position type map), and
    * every image record's ``start`` is shifted by its document's offset in the
      packed stream (minus the prompt's left padding, which the agent loop's
      coordinates include but the packed stream does not), then all records are
      merged into one entry in document order -- the order the model's
      per-document record flattening expects.
    """
    total = int(offsets[-1].item())
    padded_lens = [int(x) for x in offsets.diff().tolist()]
    real_lens, left_pads = _tnd_sample_layout(micro_batch, padded_lens)

    token_types = model_inputs.get("token_types")
    if token_types is not None and not getattr(token_types, "is_nested", False):
        packed = token_types.new_full((1, total), -1)
        start = 0
        for row, (length, real, left_pad) in enumerate(zip(padded_lens, real_lens, left_pads)):
            take = max(0, min(real, length, int(token_types.shape[1]) - left_pad))
            if take:
                packed[0, start : start + take] = token_types[row, left_pad : left_pad + take]
            start += length
        model_inputs["token_types"] = packed

    images = model_inputs.get("images")
    if images is None:
        return
    from dataclasses import replace

    starts = [int(x) for x in offsets[:-1].tolist()]
    merged = []
    for index, sample in enumerate(images):
        shift = starts[index] - (left_pads[index] if index < len(left_pads) else 0)
        for image in sample or ():
            if isinstance(image, dict):
                image = dict(image)
                image["start"] = int(image["start"]) + shift
            else:
                image = replace(image, start=image.start + shift)
            merged.append(image)
    model_inputs["images"] = _normalize_dsv41_images([merged])
    if os.environ.get("MY_ENV_DSV41_RL_TND_DEBUG") == "1":
        print(
            f"[DSV41 TND] samples={len(padded_lens)} total={total} padded={padded_lens} "
            f"real={real_lens} left_pad={left_pads} images={len(merged)}",
            flush=True,
        )


@EngineRegistry.register(model_type="language_model", backend="fsdp_turbo_dsv41", device=["npu", "cuda"])
class FSDPTurboDSV41EngineWithLMHead(FSDPTurboEngineWithLMHead):
    """FSDP-Turbo training engine for DeepSeek-V4.1 packed-TND micro-batches."""

    def _init_turbo_config(self):
        turbo_config = self.engine_config.turbo_config or {}
        layout = (turbo_config.get("data") or {}).get("sfa_layout")
        if layout != "TND":
            raise ValueError(
                "fsdp_turbo_dsv41 drives DeepSeek-V4.1 through packed TND batches: set "
                "fsdp_config.turbo_config.data.sfa_layout='TND' (uppercase)."
            )
        if not (turbo_config.get("model") or {}).get("use_sparse_flash_attn"):
            raise ValueError(
                "Packed TND requires the sparse flash attention kernel: set "
                "fsdp_config.turbo_config.model.use_sparse_flash_attn=True."
            )
        if not (turbo_config.get("model") or {}).get("engram_storage_backend"):
            # FSDP-Turbo reads a null backend as "drop the Engram layers", which
            # would silently train a different model than the checkpoint.
            raise ValueError(
                "Set fsdp_config.turbo_config.model.engram_storage_backend='host_offload' "
                "(null drops the checkpoint's Engram layers)."
            )
        if self.engine_config.ulysses_sequence_parallel_size > 1:
            raise ValueError(
                "Packed-TND owns the context-parallel axis; leave "
                "fsdp_config.ulysses_sequence_parallel_size=1."
            )

        # Packed TND replays every checkpointed layer with the whole packed
        # stream as one input (flatten_inputs) and never uses the reentrant
        # early-stop variant; FSDP-Turbo's TND validator rejects anything else.
        # A plain module list (what FSDP-Turbo's own configs write) therefore
        # gets the TND replay settings here, so callers do not have to spell
        # out the structured plan.
        memory = turbo_config.get("memory")
        if memory is None:
            memory = turbo_config["memory"] = {}
        if isinstance(memory, dict):
            recompute_plan = memory.get("recompute_plan")
            if memory.get("recompute") and isinstance(recompute_plan, list) and recompute_plan:
                memory["recompute_plan"] = {
                    "apply_modules": recompute_plan,
                    "flatten_inputs": True,
                    "early_stop": False,
                }

        super()._init_turbo_config()

        # The chunked log-prob head needs the full packed sequence, but with
        # KV-AllGather context parallelism the backbone returns only this rank's
        # cut. FSDP-Turbo gathers it when this internal flag is on; set it here
        # so launchers do not have to export environment knobs.
        if self.fsdp_turbo_config.distributed.kv_allgather_parallel_size > 1:
            os.environ.setdefault("MY_ENV_DSV41_CP_GATHER_OUTPUT", "1")

        # The base engine would reuse verl's Ulysses slicing over the CP group.
        # The packed-TND runtime must see the complete packed stream instead and
        # performs the split (and the gradient-aware re-gather) itself.
        self.ulysses_sequence_parallel_size = 1
        self.ulysses_parallel_group = None
        self.use_ulysses_sp = False

    def _model_path(self) -> str:
        """Checkpoint directory handed to FSDP-Turbo's builder and loader."""
        return self.fsdp_turbo_config.model.model_name_or_path or self.model_config.local_path

    def _build_module(self):
        # Rollout initialization can re-prepend the vllm vendor path; re-assert
        # the training-side operator selection right before the model is built.
        _disable_vllm_custom_opp_vendor()
        from fsdp_turbo.models.deepseek.deepseek_v41 import (
            build_deepseek_v41_model,
            build_deepseek_v41_model_args,
            prepare_deepseek_v41_model_for_fsdp,
        )

        config = self.fsdp_turbo_config
        logger.info(
            "Building DeepSeek-V4.1 training model from %s (engram=%s, sparse_flash_attn=%s, tnd=%s)",
            self._model_path(),
            config.model.engram_storage_backend,
            config.model.use_sparse_flash_attn,
            config.distributed.cp_plan.tnd_enabled,
        )
        model_args = build_deepseek_v41_model_args(
            config_path=config.model.config_path,
            model_name_or_path=self._model_path(),
        )
        model = build_deepseek_v41_model(
            model_args=model_args,
            tokenizer=self.model_config.tokenizer,
            engram_storage_backend=config.model.engram_storage_backend,
            use_fused_lightning_indexer_loss=config.model.use_fused_lightning_indexer_loss,
            indexer_loss_coeff=config.model.indexer_loss_coeff,
            # Operator backends live in the top-level ops mapping since the
            # FSDP-Turbo schema migration; unset entries keep the registry's
            # default priority order (ascendc before triton/eager).
            ops={name: value for name, value in asdict(config.ops).items() if value is not None},
            use_fused_clipped_swiglu=config.model.use_fused_clipped_swiglu,
            head_compute_dtype=config.model.head_compute_dtype,
            chunk_loss=config.memory.chunk_loss,
            chunk_loss_size=config.memory.chunk_loss_size,
            # The adapter installs its CP attention class at build time; the
            # packed-TND runtime binds the actual process group after sharding.
            context_parallel=config.distributed.cp_plan.tnd_enabled,
            max_seq_len=config.data.max_seq_length,
        )
        return prepare_deepseek_v41_model_for_fsdp(
            model,
            device=torch.accelerator.current_accelerator(),
            parameter_dtype=config.model.torch_dtype,
        )

    def _build_fsdp_module(self, module):
        from fsdp_turbo.distributed.fully_shard_parallel.fully_shard_parallel import (
            _move_unmanaged_ignored_modules,
            get_ignored_modules,
        )
        from fsdp_turbo.fsdp_turbo import FSDPTurbo
        from fsdp_turbo.models.deepseek.deepseek_v41 import initialize_deepseek_v41_model

        if self.engine_config.offload_policy or self.engine_config.forward_only:
            self._is_offload_param = False
            self._is_offload_optimizer = False
            self._uses_fsdp2_cpu_offload_policy = True

        module = FSDPTurbo(self.fsdp_turbo_config, module).model
        # TND carries the document lengths in ``actual_seq_len``; the adapter
        # rejects verl's packed ``cu_seqlens`` keys, so never add them.
        self.pass_packed_cu_seqlens = False

        # Allocate each rank's shards without initializing them and stream the
        # checkpoint straight into the sharded layout, exactly like FSDP-Turbo's
        # own trainer does for a pretrained run.
        initialize_deepseek_v41_model(
            module,
            device=(
                torch.device("cpu")
                if self.fsdp_turbo_config.distributed.fsdp_plan.cpu_offload
                else torch.accelerator.current_accelerator()
            ),
            initialize_weights=False,
        )
        module.from_pretrained(
            self._model_path(),
            strict=self.fsdp_turbo_config.model.pretrained_strict,
            engram_rows_per_chunk=self.fsdp_turbo_config.model.pretrained_engram_rows_per_chunk,
        )
        logger.info(
            "DeepSeek-V4.1 weights loaded from %s (cpu_offload=%s)",
            self._model_path(),
            self.fsdp_turbo_config.distributed.fsdp_plan.cpu_offload,
        )

        # Parameters outside the FSDP plan are replicated on every rank and
        # never gradient-reduced; any that are still trainable would train on
        # unreduced gradients and the host-swap optimizer rejects plain (non
        # DTensor) parameters outright. Freeze them: this covers the ignored
        # modules (vision tower / aligner) and the model's image-span vectors.
        from torch.distributed.tensor import DTensor

        frozen_replicated = 0
        for _, param in module.named_parameters():
            if param.requires_grad and not isinstance(param, DTensor):
                param.requires_grad_(False)
                frozen_replicated += 1
        if frozen_replicated:
            logger.info("Froze %d replicated parameters outside the FSDP plan", frozen_replicated)

        # Ignored modules are never touched by FSDP, so their parameters are
        # still wherever the shape builder left them; the weight sync exports
        # them, which needs them on the compute device.
        ignored_modules, _ = get_ignored_modules(module, self.fsdp_turbo_config.distributed.fsdp_plan)
        if ignored_modules:
            _move_unmanaged_ignored_modules(module, ignored_modules, torch.accelerator.current_accelerator())

        return module

    def eval_mode(self, **kwargs):
        inner = super().eval_mode(**kwargs)
        if self._is_cp_enabled():
            return _KeepTrainFlagEvalCtx(inner, self.module)
        return inner

    def prepare_model_inputs(self, micro_batch):
        from fsdp_turbo.distributed.context_parallel.kv_allgather.tnd import _runtime_of

        if self.pad_to_length:
            raise NotImplementedError(
                "pad_to_length is verl's Ulysses packing scheme; packed TND rounds each "
                "document up to the model's compression-unit multiple instead."
            )
        if not tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True):
            raise NotImplementedError(
                "fsdp_turbo_dsv41 requires packed micro-batches: set "
                "actor_rollout_ref.model.use_remove_padding=True."
            )
        if tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False):
            raise NotImplementedError(
                "fsdp_turbo_dsv41 computes log-probs with its own chunked head: set "
                "actor_rollout_ref.model.use_fused_kernels=False."
            )
        input_ids = micro_batch.get("input_ids")
        if not isinstance(input_ids, torch.Tensor) or not input_ids.is_nested:
            raise ValueError("fsdp_turbo_dsv41 expects a packed nested input_ids micro-batch.")

        runtime = _runtime_of(self.module)
        if runtime is None:
            raise RuntimeError(
                "The DeepSeek-V4.1 packed-TND runtime is not installed. Build the engine "
                "with turbo_config.data.sfa_layout='TND'."
            )

        original_offsets = input_ids.offsets()
        _pad_nested_to_multiple(micro_batch, runtime.lcm)

        model_inputs, output_args = super().prepare_model_inputs(micro_batch)

        # The base merges the extracted entries (token_types, images, ...) into
        # ``model_inputs``; fold them into the single packed stream before the
        # runtime splits it. Text-only data carries no image records and passes
        # through with only ``token_types`` (if any) repacked.
        # The TND contract derives positions and document offsets from
        # ``actual_seq_len`` itself; verl's packed metadata would be rejected.
        for key in ("cu_seqlens", "cu_seqlens_cpu", "position_ids"):
            model_inputs.pop(key, None)
        offsets = micro_batch["input_ids"].offsets()
        _pack_tnd_vision_inputs(model_inputs, micro_batch, offsets)
        images = model_inputs.get("images")
        if images is not None and any(len(sample or ()) for sample in images) and dist.get_world_size(runtime.group) > 1:
            raise NotImplementedError(
                "Packed-TND context parallelism does not support image inputs yet; run the "
                "vision arm with turbo_config.distributed.kv_allgather_parallel_size=1."
            )
        model_inputs["sfa_layout"] = "TND"
        model_inputs["actual_seq_len"] = offsets[1:].to(
            device=model_inputs["input_ids"].device, dtype=torch.int32
        )
        model_inputs = runtime.split_batch(model_inputs)
        plan = runtime.plan

        # The chunked head reduces the vocabulary in sequence chunks, so it needs
        # the shifted next-token targets on this rank's cut of the stream.
        logprob_targets = output_args["input_ids_rmpad_rolled"]
        model_inputs["logprob_targets"] = logprob_targets[plan.local_start : plan.local_end].unsqueeze(0)
        model_inputs["logprob_chunk_size"] = self.engine_config.logprob_chunk_size
        model_inputs["logprob_need_entropy"] = tu.get_non_tensor_data(
            data=micro_batch, key="calculate_entropy", default=False
        )
        # The packed stream is one batch element and the chunked head scales the
        # whole chunk by one temperature, so every sample must share it.
        logprob_temperature = None
        if not output_args["temperature_is_one"]:
            temperature = micro_batch["temperature"]
            if isinstance(temperature, torch.Tensor):
                temperatures = temperature.reshape(-1).to(torch.float32)
                if temperatures.numel() == 0 or not torch.all(temperatures == temperatures[0]).item():
                    raise NotImplementedError(
                        "Packed TND applies one temperature to the whole micro-batch; "
                        "per-sample temperatures are not supported."
                    )
                temperature = temperatures[:1]
            else:
                temperature = torch.tensor([float(temperature)], dtype=torch.float32)
            logprob_temperature = temperature.to(logprob_targets.device).reshape(1)
        model_inputs["logprob_temperature"] = logprob_temperature
        output_args["chunked_logprob"] = True
        output_args["dsv41_original_offsets"] = original_offsets
        return model_inputs, output_args

    def prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func):
        model_output = super().prepare_model_outputs(output, output_args, micro_batch, logits_processor_func)

        # The model produced one value per (padded) stream token. verl's loss
        # re-packs model outputs against the *unpadded* prompt/response lengths,
        # so drop the per-document pad tails before they reach it.
        original_offsets = output_args.get("dsv41_original_offsets")
        if original_offsets is not None:
            for key in ("log_probs", "entropy"):
                value = model_output.get(key)
                if value is not None:
                    model_output[key] = _trim_nested_to_offsets(value, original_offsets)
        return model_output

    def _export_param(self, name, param):
        """Stream one training parameter as one or more HF/vLLM checkpoint keys.

        Host-offload Engram tables are skipped: the rollout engine loads the same
        table from the checkpoint and keeps it frozen, so re-sending the two
        183 GiB / EP shards it holds every step would only duplicate what it
        already has. Packed
        expert tensors are all-gathered one FSDP block at a time so the peak
        stays at a single block instead of the complete packed tensor.
        """
        from torch.distributed.tensor import DTensor

        from .utils.fsdp_utils import split_fused_expert_tensor

        if _is_host_engram_param(name, param):
            return

        if not name.endswith(_FUSED_EXPERT_SUFFIXES) or not isinstance(param, DTensor) or param.dim() != 3:
            yield from super()._export_param(name, param)
            return

        local = param.to_local()
        if local.shape[0] <= 0 or param.shape[0] % local.shape[0] or local.shape[0] == param.shape[0]:
            yield from super()._export_param(name, param)
            return

        if os.environ.get("VERL_DSV41_LOCAL_EXPERT_EXPORT") == "1":
            yield from self._export_local_experts(name, param)
            return

        for first_expert_id in range(0, param.shape[0], local.shape[0]):
            block = param.narrow(0, first_expert_id, local.shape[0])
            materialized = block.to(get_device_id(), non_blocking=True).full_tensor()
            yield from split_fused_expert_tensor(
                name, materialized, first_expert_id=first_expert_id, dsv41_layout=True
            )

    def _exportable_state_dict(self):
        """Drop the host Engram tables from state-dict-based export paths.

        The shard export (seed and delta transfers) reads ``state_dict()``
        directly, so the per-parameter filter in :meth:`_export_param` never
        runs there; without this the 183 GiB / EP host shards would be staged
        to the device rank by rank and streamed to the rollout, which already
        loads them from the checkpoint once.
        """
        return {
            name: tensor
            for name, tensor in super()._exportable_state_dict().items()
            if not _is_host_engram_param(name, tensor)
        }

    def _export_local_experts(self, name, param):
        """Emit only the experts this rank's shard owns, with their global ids.

        ``VERL_DSV41_LOCAL_EXPERT_EXPORT=1`` targets the colocated layout, where
        the weight-sync endpoint pairs trainer rank ``i`` with rollout worker
        ``i`` and both shard the expert dimension contiguously by rank. It
        requires a single Shard(0) placement covering the expert dimension, so
        any other sharding falls back to the block-wise all-gather.
        """
        from torch.distributed.tensor import Shard

        from .utils.fsdp_utils import split_fused_expert_tensor

        local = param.to_local()
        shard_dims = [
            dim
            for dim, placement in enumerate(param.placements)
            if isinstance(placement, Shard) and placement.dim == 0
        ]
        if (
            len(shard_dims) != 1
            or local.shape[0] * param.device_mesh.size(shard_dims[0]) != param.shape[0]
        ):
            for first_expert_id in range(0, param.shape[0], local.shape[0]):
                block = param.narrow(0, first_expert_id, local.shape[0])
                materialized = block.to(get_device_id(), non_blocking=True).full_tensor()
                yield from split_fused_expert_tensor(
                    name, materialized, first_expert_id=first_expert_id, dsv41_layout=True
                )
            return

        first_expert_id = param.device_mesh.get_coordinate()[shard_dims[0]] * local.shape[0]
        materialized = local.to(get_device_id(), non_blocking=True)
        yield from split_fused_expert_tensor(
            name, materialized, first_expert_id=first_expert_id, dsv41_layout=True
        )

    def _merged_lora_per_tensor_param(self):
        """Stream merged LoRA weights, dropping the host Engram tables.

        The base implementation reads ``state_dict()`` directly, so
        ``_export_param`` never runs; filter the host tables here for the same
        reason (the rollout loads them from the checkpoint once).
        """
        for name, tensor in super()._merged_lora_per_tensor_param():
            if _is_host_engram_param(name, tensor):
                continue
            yield name, tensor
