# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping
from typing import Generator

import ray
import torch
from sglang.srt.utils import MultiprocessingSerializer
from sglang.srt.weight_sync.utils import _preprocess_tensor_for_update_weights
from sglang.srt.weight_sync.utils import update_weights as sgl_update_weights
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from verl.utils.distributed.device import get_device_id
from verl.utils.distributed.net_utils import is_valid_ipv6_address
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.sglang.http_server_engine import AsyncHttpServerAdapter
from verl.workers.rollout.sglang.patch.quant_refit_patch import LOADER_FQN
from verl.workers.rollout.sglang.utils.quant_utils import (
    resolve_sglang_quantization_config,
    uses_sglang_refit_loader,
)
from verl.workers.rollout.sglang.utils.sglang_utils import (
    DEEPSEEK_V4_FUSION_GROUPS,
    SGLANG_LORA_NAME,
    get_named_tensor_buckets,
    lora_base_kept_on_sleep,
    normalize_peft_config_for_sglang,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _uses_quantized_refit(config: RolloutConfig, model_config: HFModelConfig) -> bool:
    quantization_config = resolve_sglang_quantization_config(config, model_config)
    return quantization_config is not None and uses_sglang_refit_loader(quantization_config)


def _strip_lora_base_layer(name: str) -> str:
    """Drop the ``.base_layer`` segment ``replace_lora_wrapper()`` inserts for vLLM; SGLang
    has no such level and its loader raises KeyError on it."""
    return name.replace(".base_layer.", ".") if ".base_layer." in name else name


def _to_ipc_device(tensor: torch.Tensor) -> torch.Tensor:
    """Move a CPU tensor to the device, one at a time: sglang's IPC patch indexes a reducer slot
    that only device tensors have."""
    return tensor.to(get_device_id(), non_blocking=True) if tensor.device.type == "cpu" else tensor


# because chatCompletion is an async method, it makes the whole ray actor be an async actor
# which can not call loop.run_until_complete. So we need to make the engine to be an async class
class ServerAdapter(BaseRollout):
    """SGLang server adapter used in native http server mode, serve as http client to request SGLang server
    to resume/release/update weights and kv_cache.

    - hybrid mode: reside in each hybrid worker to sync weights between training engine and SGLang server.
    - standalone/colocated mode: just a dummy placeholder to occupy the GPU to prevent ray scheduling new GPU actor.
    """

    def __init__(
        self,
        config: RolloutConfig,
        model_config: HFModelConfig,
        device_mesh: DeviceMesh,
        replica_rank: int = -1,
    ):
        super().__init__(config, model_config, device_mesh)
        self._engine: AsyncHttpServerAdapter = None

        rank = int(os.environ["RANK"])
        local_world_size = int(os.environ["RAY_LOCAL_WORLD_SIZE"])
        # PD asymmetric layout inflates per-replica footprint; must match
        # LLMServerManager.replica_world_size in llm_server.py or trainer-to-replica mapping breaks.
        disagg = getattr(self.config, "disaggregation", None)
        prefill_tp = self.config.tensor_model_parallel_size
        if disagg is not None and getattr(disagg, "enabled", False):
            # Inline decode_tp default: OmegaConf/Ray serialization drops dataclass methods.
            decode_tp = (
                disagg.decode_tensor_model_parallel_size
                if disagg.decode_tensor_model_parallel_size is not None
                else prefill_tp
            )
            rollout_world_size = (
                (prefill_tp * disagg.prefill_replicas + decode_tp * disagg.decode_replicas)
                * self.config.data_parallel_size
                * self.config.pipeline_model_parallel_size
            )
        else:
            rollout_world_size = prefill_tp * self.config.data_parallel_size * self.config.pipeline_model_parallel_size
        if replica_rank == -1:
            self.replica_rank = rank // rollout_world_size
        else:
            self.replica_rank = replica_rank
        self.rollout_rank = rank % rollout_world_size
        self.node_rank = self.rollout_rank // local_world_size
        self.local_rank = self.rollout_rank % local_world_size

        # Map each trainer rank to its co-located SGLang server so weight-update
        # IPC handles stay on the GPU where they were created. Offset math
        # assumes prefill_replicas == 1 (enforced by SGLangPDReplica); if that
        # ever lifts, update both this block and SGLangPDReplica.launch_servers.
        self._pd_role = None
        self._pd_server_index = None
        self._pd_tp_local_rank = None
        if disagg is not None and getattr(disagg, "enabled", False):
            decode_tp = (
                disagg.decode_tensor_model_parallel_size
                if disagg.decode_tensor_model_parallel_size is not None
                else prefill_tp
            )
            # Modulo by single-group footprint so if DP>1 is ever enabled,
            # each DP group's ranks resolve to the same role offsets.
            footprint = prefill_tp + disagg.decode_replicas * decode_tp
            local = self.rollout_rank % footprint
            if local < prefill_tp:
                self._pd_role = "prefill"
                self._pd_server_index = 0
                self._pd_tp_local_rank = local
            else:
                off = local - prefill_tp
                self._pd_role = "decode"
                self._pd_server_index = off // decode_tp
                self._pd_tp_local_rank = off % decode_tp
        self._has_server = (disagg is None or not getattr(disagg, "enabled", False)) or (self._pd_role is not None)

        # sleep_level controls what gets released during sleep/release:
        #   2 (default) = release weights + kv_cache (full sleep, merge path or adapter path with resync_base)
        #   1 = release kv_cache only (keep base weights, adapter path)
        # From config, not assigned after the first sync: sleep() branches on the same predicate.
        self.sleep_level = 1 if lora_base_kept_on_sleep(self.model_config) else 2

    async def _init_server_adapter(self):
        if self._engine is not None:
            return

        if not self._has_server:
            return

        # device_mesh is needed to gather cuda ipc handle to update weights.
        if self.device_mesh is None:
            assert torch.distributed.is_initialized(), "torch distributed must be initialized"
            infer_tp = self.config.tensor_model_parallel_size * self.config.data_parallel_size
            infer_pp = self.config.pipeline_model_parallel_size
            infer_world_size = infer_tp * infer_pp
            dp = torch.distributed.get_world_size() // infer_world_size
            self.device_mesh = init_device_mesh(
                "cpu", mesh_shape=(dp, infer_tp, infer_pp), mesh_dim_names=["dp", "infer_tp", "infer_pp"]
            )

        # Only the role's TP-rank-0 builds an adapter; others participate in
        # FSDP collectives but skip HTTP dispatch.
        if self._pd_role is not None:
            if self._pd_tp_local_rank != 0:
                return
        else:
            if self.device_mesh["infer_tp"].get_local_rank() != 0:
                return

        if self._pd_role == "prefill":
            actor_name = f"sglang_server_{self.replica_rank}_0"
            timeout_kwargs = {}
        elif self._pd_role == "decode":
            actor_name = f"sglang_server_decode_{self.replica_rank}_{self._pd_server_index}"
            # Decode init on long-prompt workloads can stall past the default
            # (60s × 12); shorter timeout + fewer attempts avoids trainer lockup.
            timeout_kwargs = {"timeout": 10.0, "max_attempts": 2}
        else:
            actor_name = f"sglang_server_{self.replica_rank}_{self.node_rank}"
            timeout_kwargs = {}

        self.server_actor = ray.get_actor(actor_name)
        server_address, server_port = await self.server_actor.get_server_address.remote()
        admin_api_key = await self.server_actor.get_admin_api_key.remote()
        host = f"[{server_address}]" if is_valid_ipv6_address(server_address) else server_address
        logger.info(
            f"ServerAdapter {self._pd_role or 'colocated'}: "
            f"replica_rank={self.replica_rank}, rollout_rank={self.rollout_rank}, "
            f"server={host}:{server_port}, actor={actor_name}"
        )

        self._engine = AsyncHttpServerAdapter(
            model_path=self.model_config.local_path,
            host=host,
            port=server_port,
            admin_api_key=admin_api_key,
            launch_server=False,
            trust_remote_code=self.model_config.trust_remote_code,
            **timeout_kwargs,
        )

    def _is_server_tp_leader(self) -> bool:
        """True if this rank is TP-rank-0 of its server's group.

        In PD, the role's TP (prefill_tp or decode_tp) may differ from the
        config-level TP that device_mesh was built with, so use
        _pd_tp_local_rank when PD is active.
        """
        if self._pd_role is not None:
            return self._pd_tp_local_rank == 0
        return self.device_mesh["infer_tp"].get_local_rank() == 0

    async def resume(self, tags: list[str]):
        """Resume rollout weights or kv cache in GPU memory.

        Args:
            tag: weights or kv_cache.
        """
        await self._init_server_adapter()
        if self._engine is None:
            return
        if self._is_server_tp_leader() and self.config.free_cache_engine:
            await self._engine.resume_memory_occupation(tags=tags)

    async def release(self):
        """Release weights and kv cache in GPU memory.

        When sleep_level=1 (LoRA adapter mode), only releases kv_cache
        to keep base weights alive across training iterations.
        When sleep_level=2 (default/merge mode, or adapter mode with resync_base), releases everything.
        """
        await self._init_server_adapter()
        if self._engine is None:
            return
        if self._is_server_tp_leader() and self.config.free_cache_engine:
            if self.sleep_level == 1:
                tags = ["kv_cache"]
            else:
                tags = ["kv_cache", "weights"]
            await self._engine.release_memory_occupation(tags=tags)

    async def update_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        global_steps: int = None,
        wire_format: str = "named_tensors",
        preserve_kv_cache: bool = False,
        **kwargs,
    ):
        """
        Update model weights using tensor buckets, similar to THUDM/slime's implementation.

        Notes:
          - For the best performance of `rebuild_cuda_tensor`, it is recommended to:
              1. Enable `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES`.
              2. Manually set `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`
            when using Tensor Parallelism (TP >= 8).
          - See reference implementations in SLIME:
            - Main logic: https://github.com/THUDM/slime/blob/fb7605cc5fb09af0f9369d37f7192f12bddee577/slime/ray/ppo_actor.py#L452
            - runtime envs: https://github.com/THUDM/slime/blob/fb7605cc5fb09af0f9369d37f7192f12bddee577/slime/ray/ppo_actor.py#L39
        """
        if preserve_kv_cache:
            self._validate_preserved_weight_update(wire_format, kwargs.get("peft_config"))
        await self._init_server_adapter()
        if preserve_kv_cache:
            await self._update_weights_preserving_cache(weights, global_steps)
            return
        use_quantized_refit = _uses_quantized_refit(self.config, self.model_config)

        # Delta checkpoint-engine wire (standalone replicas): the generator yields
        # per-flush sparse payloads, applied in place through the verl custom
        # weight loader. Hybrid replicas pass full (name, tensor) pairs with no
        # wire_format kwarg and take the bucketed path below.
        if wire_format == "delta_flush":
            if use_quantized_refit:
                raise ValueError(
                    "SGLang MXFP8/MXFP4 custom refit is not supported with wire_format='delta_flush'; "
                    "use the regular bucketed weight sync"
                )
            await self._update_weights_delta(weights, global_steps=global_steps)
            return

        # All ranks MUST iterate the weights generator below — DTensor.full_tensor()
        # all_gather's across the FSDP group and skipping deadlocks the others.
        # Only HTTP dispatch is gated on self._engine.

        peft_config, base_sync_done = kwargs.get("peft_config", None), kwargs.get("base_sync_done", False)
        if peft_config and base_sync_done:
            if self.device_mesh["infer_tp"].get_local_rank() == 0:
                # unload lora
                models_result = await self._engine.available_models()
                exists = any(item["id"] == SGLANG_LORA_NAME for item in models_result["data"])
                if exists:
                    await self._engine.unload_lora_adapter(SGLANG_LORA_NAME)

                # load lora by tensor
                serialize_peft_config, serialize_named_tensors = self.wrap_lora_params(peft_config, weights)
                from sglang.srt.managers.io_struct import LoadLoRAAdapterFromTensorsReqInput

                req = LoadLoRAAdapterFromTensorsReqInput(
                    lora_name=SGLANG_LORA_NAME,
                    config_dict=serialize_peft_config,
                    serialized_named_tensors=serialize_named_tensors,
                )
                # send http request
                await self._engine.load_lora_adapter_from_tensor(req)
        else:
            update_weights_bucket_bytes = int(self.config.checkpoint_engine.update_weights_bucket_megabytes) << 20
            fusion_groups = (
                DEEPSEEK_V4_FUSION_GROUPS
                if getattr(self.model_config.hf_config, "model_type", None) == "deepseek_v4"
                else ()
            )
            if self._engine is not None and self._is_server_tp_leader():
                await self._engine.begin_weight_update()
            try:
                async for params_batch in get_named_tensor_buckets(
                    weights, update_weights_bucket_bytes, fusion_groups=fusion_groups
                ):
                    load_format = LOADER_FQN if use_quantized_refit else None
                    await sgl_update_weights(
                        engine=self._engine,
                        params_batch=[(_strip_lora_base_layer(name), _to_ipc_device(t)) for name, t in params_batch],
                        device_mesh_key="infer_tp",
                        device_mesh=self.device_mesh,
                        load_format=load_format,
                    )
            finally:
                if self._engine is not None and self._is_server_tp_leader():
                    await self._engine.end_weight_update()

        if self._engine is not None and self._is_server_tp_leader():
            await self._engine.flush_cache()
            if global_steps is not None:
                await self.server_actor.set_global_steps.remote(global_steps)

    def _validate_preserved_weight_update(self, wire_format: str, peft_config) -> None:
        """Reject unsupported modes before initializing or consuming the weight stream."""

        def value(obj, key, default=None):
            return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)

        quantization = value(self.config, "quantization")
        engine_config = value(value(self.config, "engine_kwargs", {}), "sglang", {}) or {}
        lora = value(self.model_config, "lora", {}) or {}
        if wire_format != "named_tensors":
            raise ValueError("preserve_kv_cache requires a complete named_tensors weight update")
        if peft_config is not None or value(self.model_config, "lora_rank", 0) or value(lora, "rank", 0):
            raise ValueError("preserve_kv_cache does not support LoRA weight updates")
        if (
            value(quantization, "enabled", False)
            or any(value(quantization, field) for field in ("linear", "moe", "config_file"))
            or value(value(self.model_config, "hf_config"), "quantization_config")
            or value(engine_config, "quantization")
        ):
            raise ValueError("preserve_kv_cache does not support quantized weight updates")
        if (
            value(self.config, "data_parallel_size", 1) != 1
            or value(self.config, "pipeline_model_parallel_size", 1) != 1
            or value(value(self.config, "disaggregation"), "enabled", False)
        ):
            raise ValueError("preserve_kv_cache requires DP1/PP1 without PD disaggregation")
        mtp = value(self.config, "mtp")
        if (
            value(engine_config, "speculative_algorithm")
            or any(str(key).startswith("speculative") and value for key, value in engine_config.items())
            or value(mtp, "enable", False)
        ):
            raise ValueError("preserve_kv_cache does not support speculative or MTP decoding")
        if "delta" in str(value(value(self.config, "checkpoint_engine"), "backend", "")):
            raise ValueError("preserve_kv_cache does not support delta weight updates")

    async def _preserved_weight_update_rpc(self, operation: str, call=None) -> None:
        """Keep all TP participants on the same control path after a leader RPC."""
        mesh = self.device_mesh["infer_tp"]
        outcome = [True, None]
        if mesh.get_local_rank() == 0:
            try:
                response = await call()
                if not isinstance(response, dict) or response.get("success") is not True:
                    raise RuntimeError(f"SGLang {operation} rejected the preserved weight update")
            except (Exception, asyncio.CancelledError) as exc:
                outcome = [False, f"{type(exc).__name__}: {exc}"]
        torch.distributed.broadcast_object_list(outcome, src=mesh.mesh.tolist()[0], group=mesh.get_group())
        if not outcome[0]:
            raise RuntimeError(f"SGLang {operation} failed during preserved weight update: {outcome[1]}")

    async def _update_weights_preserving_cache(self, weights, global_steps: int = None) -> None:
        """Load complete full weights while the caller keeps generation paused in place."""

        async def begin_weight_update():
            if self._engine is None:
                raise RuntimeError("Missing TP leader SGLang server adapter")
            return await self._engine.begin_weight_update()

        async def end_weight_update():
            if self._engine is None:
                raise RuntimeError("Missing TP leader SGLang server adapter")
            return await self._engine.end_weight_update()

        session_open = False
        first_error: BaseException | None = None
        try:
            await self._preserved_weight_update_rpc("begin_weight_update", begin_weight_update)
            session_open = True
        except BaseException as exc:
            first_error = exc

        bucket_bytes = int(self.config.checkpoint_engine.update_weights_bucket_megabytes) << 20
        fusion_groups = (
            DEEPSEEK_V4_FUSION_GROUPS
            if getattr(self.model_config.hf_config, "model_type", None) == "deepseek_v4"
            else ()
        )
        applied = 0
        try:
            # Always drain the weight stream even after an earlier failure so coupled
            # transports (e.g. NCCL) do not leave the sender blocked on remaining buckets.
            async for params_batch in get_named_tensor_buckets(weights, bucket_bytes, fusion_groups=fusion_groups):
                if first_error is not None:
                    continue
                try:
                    await self._update_weights_preserved_bucket(params_batch)
                    applied += 1
                except BaseException as exc:
                    first_error = exc
        except BaseException as exc:
            if first_error is None:
                first_error = exc

        if first_error is None and not applied:
            first_error = ValueError("preserve_kv_cache requires a nonempty complete weight update")

        if session_open:
            try:
                await self._preserved_weight_update_rpc("end_weight_update", end_weight_update)
                session_open = False
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
                else:
                    logger.warning("Failed to close SGLang weight-update session after failure", exc_info=True)

        if first_error is not None:
            raise first_error

        if global_steps is not None:

            async def set_global_steps():
                await self.server_actor.set_global_steps.remote(global_steps)
                return {"success": True}

            await self._preserved_weight_update_rpc("set_global_steps", set_global_steps)

    async def _update_weights_preserved_bucket(self, params_batch) -> None:
        """Send one full-weight bucket with explicit no-flush/no-abort semantics."""
        from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
        from sglang.srt.model_executor.model_runner_components.weight_updater import LocalSerializedTensor
        from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

        monkey_patch_torch_reductions()
        mesh = self.device_mesh["infer_tp"]
        tp_size = mesh.mesh.size()[0]
        serialized = [
            (
                _strip_lora_base_layer(name),
                MultiprocessingSerializer.serialize(_to_ipc_device(_preprocess_tensor_for_update_weights(t.detach()))),
            )
            for name, t in params_batch
        ]
        gathered = [None for _ in range(tp_size)] if mesh.get_local_rank() == 0 else None
        torch.distributed.gather_object(
            obj=serialized,
            object_gather_list=gathered,
            dst=mesh.mesh.tolist()[0],
            group=mesh.get_group(),
        )

        async def send_bucket():
            named_tensors = [
                (group[0][0], LocalSerializedTensor(values=[part[1] for part in group]))
                for group in zip(*gathered, strict=True)
            ]
            req = UpdateWeightsFromTensorReqInput(
                serialized_named_tensors=[MultiprocessingSerializer.serialize(named_tensors) for _ in range(tp_size)],
                load_format=None,
                flush_cache=False,
                abort_all_requests=False,
            )
            return await self._engine.update_weights_from_tensor(req)

        await self._preserved_weight_update_rpc("update_weights_from_tensor", send_bucket)

    async def _update_weights_delta(self, flushes, global_steps: int = None) -> None:
        """Apply the delta engine's sparse flushes in place.

        ``flushes`` is ``CheckpointEngine.receive_weights``'s generator of
        ``(named_tensors, is_last)`` items: one sentinel-encoded flush at a time,
        already resident on this worker's GPU. Every rank of the replica consumes
        the generator (the gather below is collective); TP0 posts one
        ``update_weights_from_tensor`` per flush with ``load_format`` pointing at
        the verl delta loader, and the radix cache is flushed only on the last
        flush of the stream.
        """
        assert self._pd_role is None, "delta checkpoint engine does not support PD disaggregation"
        if self._engine is not None and self._is_server_tp_leader():
            await self._engine.begin_weight_update()
        applied = 0
        try:
            for named, is_last in flushes:
                await self._update_weights_delta_flush(named, flush_cache=is_last)
                applied += 1
                del named
        finally:
            if self._engine is not None and self._is_server_tp_leader():
                await self._engine.end_weight_update()
        if self._engine is not None and self._is_server_tp_leader() and global_steps is not None:
            await self.server_actor.set_global_steps.remote(global_steps)
        logger.info("delta apply v=%s flushes=%d (in-place via sglang loader)", global_steps, applied)

    async def _update_weights_delta_flush(self, params_batch, flush_cache: bool) -> None:
        """Hand one sparse flush to the colocated SGLang server via same-GPU CUDA IPC.

        SPMD across the replica's CheckpointEngineWorkers: every rank serializes its
        local GPU copy, TP0 gathers the IPC handles and posts one
        ``update_weights_from_tensor`` with ``load_format`` pointing at the verl
        loader. Same flow as ``sglang.srt.weight_sync.utils.update_weights``, inlined
        so the radix cache is flushed only on the stream's last flush instead of on
        every bucket. Checksum is re-verified inside each SGLang worker (fail loud).
        """
        import torch.distributed as dist
        from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
        from sglang.srt.model_executor.model_runner_components.weight_updater import LocalSerializedTensor
        from sglang.srt.utils import MultiprocessingSerializer
        from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

        from verl.workers.rollout.sglang.utils.delta_loader import LOADER_FQN

        monkey_patch_torch_reductions()
        mesh = self.device_mesh["infer_tp"]
        tp_size = mesh.mesh.size()[0]
        serialized = [(name, MultiprocessingSerializer.serialize(t.detach())) for name, t in params_batch]

        gathered = [None for _ in range(tp_size)] if mesh.get_local_rank() == 0 else None
        dist.gather_object(
            obj=serialized,
            object_gather_list=gathered,
            dst=mesh.mesh.tolist()[0],
            group=mesh.get_group(),
        )
        if mesh.get_local_rank() != 0:
            return

        named_tensors = [
            (group[0][0], LocalSerializedTensor(values=[part[1] for part in group]))
            for group in zip(*gathered, strict=True)
        ]
        req = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=[MultiprocessingSerializer.serialize(named_tensors) for _ in range(tp_size)],
            load_format=LOADER_FQN,
            flush_cache=flush_cache,
        )
        await self._engine.update_weights_from_tensor(req)

    def wrap_lora_params(self, peft_config: dict, weights: Generator[tuple[str, torch.Tensor]]):
        # peft config
        peft_config_json = normalize_peft_config_for_sglang(peft_config)

        # lora weights
        processed_weights: dict[str, torch.Tensor] = {
            name: _to_ipc_device(_preprocess_tensor_for_update_weights(tensor.detach())) for name, tensor in weights
        }

        # One serialized copy per TP rank, same field and shape as the weight sync above.
        tp_size = self.device_mesh["infer_tp"].mesh.size()[0]
        serialized_named_tensors = [MultiprocessingSerializer.serialize(processed_weights) for _ in range(tp_size)]

        return peft_config_json, serialized_named_tensors
