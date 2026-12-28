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
"""
The vllm_rollout that can be applied in different backend
When working with FSDP:
- Use DTensor weight loader (recommended) or HF weight loader
- Utilize state_dict from the FSDP to synchronize the weights among tp ranks in vLLM
When working with Megatron:
- Use Megatron weight loader
- During training, only the current pp stage holds the parameters
- Before inference, broadcast the parameters of the current pp rank
  to all other pp ranks (all pp ranks holds all the parameters)
- Bind the parameters to the inference engine
- Do inference in tp. pp is treated as additional dp
- After inference, all the parameters that doesn't belong to this pp rank is freed.
"""

import logging
import os
import time
from typing import Any, Generator, Optional

import ray
import torch
from torch.distributed.device_mesh import DeviceMesh

from verl import DataProto
from verl.utils.distributed.device import is_npu_available, is_support_ipc
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.vllm.utils.bucketed_weight_transfer import BucketedWeightSender

# sleep_mode=2 is not supported on vllm-ascend for now, will remove this restriction when this ability is ready.
VLLM_SLEEP_LEVEL = 1 if is_npu_available else 2

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class ServerAdapter(BaseRollout):
    """
    vLLM server adapter used in native async mode, serve as a client to request vLLM server
    to resume/release/update weights and kv_cache.
    """

    def __init__(
        self,
        config: RolloutConfig,
        model_config: HFModelConfig,
        device_mesh: DeviceMesh,
        replica_rank: int = -1,
    ):
        super().__init__(config, model_config, device_mesh)
        self.server_handle: ray.actor.ActorHandle = None

        rank = int(os.environ["RANK"])
        local_world_size = int(os.environ["RAY_LOCAL_WORLD_SIZE"])
        # PD asymmetric layout inflates per-replica footprint; must match
        # LLMServerManager.replica_world_size in llm_server.py or trainer-to-replica mapping breaks.
        prefill_tp = self.config.tensor_model_parallel_size
        disagg = getattr(self.config, "disaggregation", None)
        if disagg is not None and getattr(disagg, "enabled", False):
            decode_tp = (
                disagg.decode_tensor_model_parallel_size
                if disagg.decode_tensor_model_parallel_size is not None
                else prefill_tp
            )
            per_replica = prefill_tp * disagg.prefill_replicas + decode_tp * disagg.decode_replicas
        else:
            decode_tp = prefill_tp
            per_replica = prefill_tp
        rollout_world_size = per_replica * self.config.data_parallel_size * self.config.pipeline_model_parallel_size
        if replica_rank == -1:
            self.replica_rank = rank // rollout_world_size
        else:
            self.replica_rank = replica_rank
        self.rollout_rank = rank % rollout_world_size
        self.node_rank = self.rollout_rank // local_world_size

        # Match launch_servers: all prefill engines, then all decode engines.
        # Each engine's TP-rank-0 controls that engine's weight-update RPC.
        self._pd_role: Optional[str] = None
        self._pd_server_index: Optional[int] = None
        self._pd_tp_local_rank: Optional[int] = None
        if disagg is not None and getattr(disagg, "enabled", False):
            prefill_span = prefill_tp * disagg.prefill_replicas
            footprint = prefill_span + disagg.decode_replicas * decode_tp
            local = self.rollout_rank % footprint
            if local < prefill_span:
                self._pd_role = "prefill"
                self._pd_server_index = local // prefill_tp
                self._pd_tp_local_rank = local % prefill_tp
            else:
                off = local - prefill_span
                self._pd_role = "decode"
                self._pd_server_index = off // decode_tp
                self._pd_tp_local_rank = off % decode_tp
            # Each role's TP-rank-0 owns the adapter (vs colocated where every
            # rollout_rank=0 owns it). One log line per PD rank at startup so
            # a deadlock report can be traced back to the role mapping.
            self._has_server = self._pd_tp_local_rank == 0
            logger.info(
                "vllm PD ServerAdapter: rank=%d replica=%d rollout=%d role=%s server_idx=%s tp_local=%s has_server=%s",
                rank,
                self.replica_rank,
                self.rollout_rank,
                self._pd_role,
                self._pd_server_index,
                self._pd_tp_local_rank,
                self._has_server,
            )
        else:
            self._has_server = self.rollout_rank == 0

        if config.layered_summon:
            logger.warning("Setting the sleep level to 1 may cause a memory overflow.")
            self.sleep_level = 1
        else:
            self.sleep_level = VLLM_SLEEP_LEVEL

        # PD receivers add VERL_ZMQ_BASE_TRAINER_RANK to the engine-local rank.
        # Ordinary replicas retain node-local IPC ranks. Job/replica identifiers
        # keep independent engines and jobs out of each other's IPC namespace.
        local_rank = self.rollout_rank if self._pd_role is not None else self.rollout_rank % local_world_size
        job_id = ray.get_runtime_context().get_job_id()
        self.zmq_handle = f"ipc:///tmp/rl-colocate-zmq-{job_id}-replica-{self.replica_rank}-rank-{local_rank}.sock"

        self.use_shm = not is_support_ipc()
        if self.use_shm:
            logger.warning(
                "IPC is not supported on your devices. Falling back to shared memory for weight transfer, "
                "which may cause performance degradation. If you are using Ascend NPUs, please ensure that "
                "your software and CANN toolkit versions meet the requirements for IPC support. (Ascend HDK version "
                ">= 25.3.rc1 and CANN toolkit version >= 8.3.RC1)"
            )

    def _ensure_server_handle(self) -> bool:
        """Lazy-init server handle. Returns False if this rank should not proceed."""
        if not self._has_server:
            return False
        # Lazy init http server adapter because http server is launched after hybrid engine.
        if self.server_handle is None:
            prefix = self._get_server_name_prefix()
            if self._pd_role == "prefill":
                if self.config.disaggregation.prefill_replicas == 1:
                    actor_name = f"{prefix}server_{self.replica_rank}_0"
                else:
                    actor_name = f"{prefix}server_prefill_{self.replica_rank}_{self._pd_server_index}_0"
            elif self._pd_role == "decode":
                actor_name = f"{prefix}server_decode_{self.replica_rank}_{self._pd_server_index}"
            else:
                actor_name = f"{prefix}server_{self.replica_rank}_{self.node_rank}"
            self.server_handle = ray.get_actor(actor_name)
        return True

    async def _execute_method(
        self,
        method: str,
        non_block: bool = False,
        timeout: Optional[float] = None,
        args: tuple = (),
        kwargs: Optional[dict] = None,
    ) -> Any:
        """Execute method on inference engine via ray.

        Args:
            method: The method name to execute on the server.
            non_block: If True, execute the method asynchronously and return immediately.
            timeout: Timeout for the collective_rpc call.
            args: Positional arguments for the method.
            kwargs: Keyword arguments for the method.

        Returns:
            The result of the method execution, or None if non_block=True.
        """
        if not self._ensure_server_handle():
            return None

        future = self.server_handle.collective_rpc.remote(method, timeout=timeout, args=args, kwargs=kwargs)
        return future if non_block else await future

    async def get_ep_local_export_plan(self):
        """Query once per rollout replica, before trainers enter shared DTensor collectives."""
        import asyncio

        from verl.workers.engine.fsdp.expert_export import validate_layout

        if self._pd_role is not None or self.config.pipeline_model_parallel_size != 1:
            return None
        ep_size = self.config.expert_parallel_size
        if ep_size <= 1 or ep_size != self.config.tensor_model_parallel_size * self.config.data_parallel_size:
            return None

        dist = torch.distributed
        group = self.device_mesh.get_group("infer_tp")
        if dist.get_world_size(group) != ep_size:
            return None
        endpoint = (ray.get_runtime_context().get_node_id(), self.zmq_handle)
        endpoints = [None] * ep_size
        dist.all_gather_object(endpoints, endpoint, group=group)

        result = [None, None]
        leader = dist.get_global_rank(group, 0)
        if dist.get_rank() == leader:
            try:
                reports = await asyncio.wait_for(
                    self._execute_method("get_ep_local_export_layout", timeout=60), timeout=75
                )
                result[0] = validate_layout(reports, endpoints)
                if result[0] is None:
                    logger.warning(
                        "EP-local export: incomplete or unsupported ownership in replica %s", self.replica_rank
                    )
            except Exception as exc:
                result[1] = f"replica {self.replica_rank}: {type(exc).__name__}: {exc}"
        dist.broadcast_object_list(result, src=leader, group=group)
        plans, error = result

        # FSDP can span multiple rollout replicas. Agree on failure/fallback before full_tensor().
        status = (error, plans is not None)
        statuses = [status]
        if dist.get_world_size() > ep_size:
            statuses = [None] * dist.get_world_size()
            dist.all_gather_object(statuses, status)
        for failure, _ in statuses:
            if failure is not None:
                raise RuntimeError(f"EP-local export layout query failed on {failure}")
        return plans[endpoint] if all(valid for _, valid in statuses) else None

    async def resume(self, tags: list[str]):
        """Resume rollout weights or kv cache in GPU memory.

        Args:
            tags: weights or kv_cache.
        """
        if self.config.free_cache_engine and self._ensure_server_handle():
            await self.server_handle.wake_up.remote(tags=tags)

    async def release(self):
        """Release weights and kv cache in GPU memory."""
        if self.config.free_cache_engine and self._ensure_server_handle():
            await self.server_handle.sleep.remote()

    async def get_weight_ownership(self):
        """This worker's ``RolloutLayout``, reported by its vLLM worker.

        Every rollout worker needs its own layout, not only the one holding the server handle, so
        each asks the replica's server and picks its entry from the per-worker ``collective_rpc``
        results, which are ordered by rank within the replica.
        """
        from verl.workers.rollout.base import RolloutLayout

        if self._pd_role is not None:
            return None
        if self.server_handle is None:
            # node 0's server: the other nodes of a multi-node replica run vLLM headless, without an engine
            actor_name = f"{self._get_server_name_prefix()}server_{self.replica_rank}_0"
            try:
                handle = ray.get_actor(actor_name)
            except ValueError:
                logger.warning(f"get_weight_ownership: server actor {actor_name} not found; assuming full ownership")
                return None
        else:
            handle = self.server_handle
        results = await handle.collective_rpc.remote("get_weight_ownership")
        if not results or self.rollout_rank >= len(results):
            logger.warning(
                f"get_weight_ownership: {len(results or [])} vLLM workers for rollout rank {self.rollout_rank}; "
                "assuming full ownership"
            )
            return None
        return RolloutLayout.from_dict(results[self.rollout_rank])

    @torch.no_grad()
    async def update_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        global_steps: int = None,
        wire_format: str = "named_tensors",
        **kwargs,
    ):
        """Update rollout weights via colocated CUDA IPC or shared memory."""
        assert wire_format == "named_tensors", (
            f"vLLM ServerAdapter supports wire_format='named_tensors'; got {wire_format!r}"
        )
        start_time = time.time()

        future = await self._execute_method(
            "update_weights_from_ipc",
            non_block=True,
            kwargs={**kwargs, "use_shm": self.use_shm},
        )

        bucket_size_mb = self.config.checkpoint_engine.update_weights_bucket_megabytes
        sender = BucketedWeightSender(
            zmq_handle=self.zmq_handle,
            bucket_size_mb=bucket_size_mb,
            use_shm=self.use_shm,
        )
        await sender.async_send_weights(weights)

        if future is not None:
            await future

        # reset caches after updating weights
        if self._has_server:
            await self.server_handle.clear_kv_cache.remote()
            if global_steps is not None:
                await self.server_handle.set_global_steps.remote(global_steps)

        if self.replica_rank == 0 and self.rollout_rank == 0:
            logger.info(f"update_weights done, time cost: {time.time() - start_time:.2f}s")

    def _get_server_name_prefix(self) -> str:
        """Return the Ray actor name prefix matching the rollout type (e.g. 'vllm_')."""
        return f"{self.config.get('name', 'vllm')}_"

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """Batch generate sequences in sync mode.

        Note: ServerAdapter uses async server mode and does not support synchronous
        generation. Since SPMD mode was retired (PR #4411), the generation workflow
        should use the async server interface instead.

        Raises:
            NotImplementedError: Always raised as sync generation is not supported.
        """
        raise NotImplementedError(
            "ServerAdapter does not support synchronous generate_sequences(). "
            "The vLLM SPMD mode was retired in PR #4411. For batch generation, "
            "please use the async server interface via vLLMReplica and LLMServerClient. "
            "See https://github.com/verl-project/verl/issues/4682 for more details."
        )
