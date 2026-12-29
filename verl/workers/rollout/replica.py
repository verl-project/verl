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
import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional

import ray
from omegaconf import DictConfig
from pydantic import BaseModel
from ray.actor import ActorHandle
from ray.util.placement_group import remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from verl.plugin.platform import get_platform
from verl.single_controller.ray import (
    RayClassWithInitArgs,
    RayResourcePool,
    RayWorkerGroup,
    ResourcePoolManager,
    SubRayResourcePool,
)
from verl.single_controller.ray.base import get_master_addr_port, sort_placement_group_by_node_ip
from verl.utils.distributed.device import get_device_name, get_resource_name
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.rollout.fault_tolerance import (
    ReplicaRestartError,
    ReplicaTeardownError,
    WeightSourceOverride,
    _query_actor_state,
    confirm_process_dead,
)

logger = logging.getLogger(__file__)

# Shared by every replica this process creates, and fresh per run, so a cache entry left in an
# external KV store by an earlier run never matches even when it reaches the same global step.
_PREFIX_CACHE_NAMESPACE = uuid.uuid4().hex


def prefix_cache_salt(config: RolloutConfig, global_steps: Optional[int]) -> Optional[str]:
    """Engine cache_salt for a request served by weights of ``global_steps``.

    None under ``external_kv_cache_invalidation="reset"``, where verl resets caches instead.
    The server computes the salt after its pause gate, so a request parked across a weight
    update is salted with the weights it actually runs on.
    """
    if config.external_kv_cache_invalidation != "salt":
        return None
    # Set by RolloutReplica; without it, salts from different runs would collide in a shared store.
    assert config.prefix_cache_namespace, "prefix_cache_namespace is unset; servers must be launched by RolloutReplica"
    return f"{config.prefix_cache_namespace}:{global_steps}"


async def finish_replicas_after_drain(replicas, finish_method: str) -> None:
    """Drain every replica, disconnect KV peers on replicas that support it, then run ``finish_method``."""
    if not replicas:
        return
    await asyncio.gather(*[replica.drain_requests() for replica in replicas])
    disconnects = [
        replica.disconnect_kv_transfer_peers()
        for replica in replicas
        if hasattr(replica, "disconnect_kv_transfer_peers")
    ]
    if disconnects:
        await asyncio.gather(*disconnects)
    await asyncio.gather(*[getattr(replica, finish_method)() for replica in replicas])


class TokenOutput(BaseModel):
    token_ids: list[int]
    """response token ids"""
    log_probs: Optional[list[float]] = None
    """logprobs of response token ids"""
    routed_experts: Optional[Any] = None
    """routed experts of response token ids"""
    stop_reason: Optional[str] = None
    """stop reason: 'completed', 'length', 'aborted', 'engine_failed', or None for unknown"""
    num_preempted: Optional[int] = None
    """number of preempted times for metric calculation"""
    extra_fields: dict[str, Any] = {}
    """Extra fields for dynamic addition."""


def engine_failure_receipt(global_steps: Optional[int]) -> TokenOutput:
    """Build the ``engine_failed`` receipt for a request whose engine core died.

    The receipt carries no tokens: whatever the engine produced before dying
    is dropped and the whole request is recomputed elsewhere (recompute beats
    corrupt data). The server serves this receipt when the engine core dies
    mid-request (or is already known dead); the client recognizes it and
    bounded-replays (request-path self-healing only — the client reports
    nothing, detection is the manager's polling channel).
    """
    return TokenOutput(
        token_ids=[],
        log_probs=None,
        routed_experts=None,
        stop_reason="engine_failed",
        num_preempted=None,
        extra_fields={"engine_failed": True, "global_steps": global_steps},
    )


class RolloutMode(Enum):
    # Rollout engine and training engine(fsdp/megatron) fused in same process
    # Rollout and trainer share GPUs, switch context with weight synchronization.
    # Usage scenarios: on-policy training.
    HYBRID = "hybrid"

    # Rollout engine colocated with hybrid engine in same ray placement group but in separate process.
    # Rollout and hybrid processes share GPUs, switch context without weight synchronization.
    # Usage scenarios: GRM (LLM as a judge).
    COLOCATED = "colocated"

    # Standalone rollout server with separate GPU resource, disaggregated architecture.
    # Usage scenarios: off-policy training.
    STANDALONE = "standalone"


# Mirrors verl.checkpoint_engine.vllm_weight_transfer.VLLM_NATIVE_BACKENDS without a circular import.
VLLM_NATIVE_BACKEND_NAMES = frozenset(
    {"vllm_ipc", "vllm_nccl", "vllm_sparse_nccl", "vllm_sharded_rdt", "vllm_nccl_m2n"}
)


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict | DictConfig):
        return obj.get(key, default)
    return getattr(obj, key, default)


def supports_direct_sharded_p2p_config(rollout_config: Any, model_config: Any = None) -> bool:
    """Single source of truth for whether a rollout config uses direct server-driven sharded_p2p."""
    ce_backend = _cfg_get(_cfg_get(rollout_config, "checkpoint_engine"), "backend")
    if ce_backend != "sharded_p2p":
        return False
    name = _cfg_get(rollout_config, "name")
    if name != "vllm":
        return False
    disagg_enabled = bool(_cfg_get(_cfg_get(rollout_config, "disaggregation"), "enabled", False))
    return not disagg_enabled


def resolve_hybrid_weight_sync_backend(rollout_config: Any, model_config: Any = None) -> str:
    """Resolve the effective checkpoint-engine backend for a hybrid (actor+rollout) pool.

    Shared by trainer setup and ``ActorRolloutRefWorker.init_model()`` so the worker skips
    ``ServerAdapter`` creation if and only if the hybrid pool runs a non-naive backend
    (preserving the hybrid ``naive`` adapter when ``separate_async`` runs standalone native
    rollout alongside a switchable hybrid pool).
    """
    ce_backend = _cfg_get(_cfg_get(rollout_config, "checkpoint_engine"), "backend")
    name = _cfg_get(rollout_config, "name")
    disagg_enabled = bool(_cfg_get(_cfg_get(rollout_config, "disaggregation"), "enabled", False))
    if ce_backend == "vllm_ipc" and name == "vllm" and not disagg_enabled:
        return "vllm_ipc"
    if supports_direct_sharded_p2p_config(rollout_config, model_config):
        return "sharded_p2p"
    return "naive"


@dataclass(frozen=True)
class RolloutPlacement:
    """Placement metadata for one rollout GPU slot without spawning a CheckpointEngineWorker."""

    node_id: str
    accelerator_ids: list[str]


@ray.remote(num_cpus=0.01)
def _probe_bundle_placement(resource_name: str) -> RolloutPlacement:
    """Short-lived no-CUDA probe returning the node and accelerator IDs of a PG bundle."""
    ctx = ray.get_runtime_context()
    return RolloutPlacement(
        node_id=ctx.get_node_id(),
        accelerator_ids=list(ctx.get_accelerator_ids().get(resource_name, [])),
    )


async def _wait_actor_terminal(handle, timeout: float = 10.0) -> None:
    """Bounded wait for a ``ray.kill``-ed actor to leave ALIVE — Ray GCS can
    publish DEAD before the OS process dies; this sequences killing old
    actors against respawning under the same names."""
    deadline = time.monotonic() + timeout
    last_query_failed = False
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        # Blocking query to Ray's state API — keep it off the manager actor's
        # event loop, and bound the wait to the remaining terminal-wait budget.
        try:
            ok, state_dict = await asyncio.wait_for(
                asyncio.to_thread(_query_actor_state, handle),
                timeout=remaining,
            )
        except asyncio.TimeoutError:
            last_query_failed = True
            break
        if ok:
            last_query_failed = False
            if state_dict is None or state_dict.get("state") != "ALIVE":
                return
        else:
            last_query_failed = True
        sleep_s = min(0.2, deadline - time.monotonic())
        if sleep_s <= 0:
            break
        await asyncio.sleep(sleep_s)
    if last_query_failed:
        raise ReplicaTeardownError(
            f"actor termination could not be confirmed within {timeout}s (Ray state query unavailable): a rebuild "
            "depends on Ray's state API, which the head node's dashboard serves, and it did not answer from this "
            "node. On more than one node, start the head with --dashboard-host=0.0.0.0 (docs/start/multinode.rst)"
        )
    raise ReplicaTeardownError(f"actor did not leave the ALIVE state within {timeout}s after ray.kill")


class RolloutReplica(ABC):
    """Rollout replica is an individual server instance, which may be deployed on single or multiple nodes.
    It is equivalent to launch server in each node with command line:

    SGLang:
    ```
    python -m sglang.launch_server --node-rank 0 --nnode 2 ...
    python -m sglang.launch_server --node-rank 1 --nnode 2 ...
    ```

    vLLM:
    ```
    vllm serve --data-parallel-size 16 --data-parallel-size-local 8 --data-parallel-start-rank 0 ...
    vllm serve --data-parallel-size 16 --data-parallel-size-local 8 --data-parallel-start-rank 8 ...
    ```

    Args:
        replica_rank: int, rank of this rollout replica.
        config: RolloutConfig, full config.
        model_config: DictConfig, model config.
        gpus_per_node: int, number of gpus per node.
    """

    _restart_in_progress: bool = False
    """Re-entry guard for restart(); the supervisor's per-replica mutex is the
    primary defense, this is the belt-and-braces one."""

    def __init__(
        self,
        replica_rank: int,
        config: RolloutConfig,
        model_config: DictConfig,
        gpus_per_node: int = 8,
        is_reward_model: bool = False,
        is_teacher_model: bool = False,
        name_suffix: str = "",
    ) -> None:
        self.replica_rank = replica_rank
        self.config: RolloutConfig = omega_conf_to_dataclass(config)
        if self.config.prefix_cache_namespace is None:
            self.config.prefix_cache_namespace = _PREFIX_CACHE_NAMESPACE
        self.model_config: HFModelConfig = model_config

        self.world_size = (
            self.config.tensor_model_parallel_size
            * self.config.data_parallel_size
            * self.config.pipeline_model_parallel_size
        )
        self.gpus_per_node = gpus_per_node
        self.gpus_per_replica_node = min(gpus_per_node, self.world_size)
        assert self.world_size % self.gpus_per_replica_node == 0, (
            f"world_size {self.world_size} must be divisible by gpus_per_node {self.gpus_per_replica_node}"
        )
        self.nnodes = self.world_size // self.gpus_per_replica_node
        self.is_reward_model = is_reward_model
        self.is_teacher_model = is_teacher_model
        self.name_suffix = f"_{name_suffix}" if name_suffix else ""

        self.rollout_mode: RolloutMode = None
        self.workers: list[ActorHandle] = []
        self.placements: list[RolloutPlacement] = []
        self.resource_pool: RayResourcePool = None
        self._owns_standalone_resource_pool = False
        self.bundle_indices: list[int] = []

        self.servers: list[ActorHandle] = []
        self.server_node_id: Optional[str] = None
        """Ray node id of the node the servers run on (set by ``launch_servers``); an
        in-place restart runs its node-local steps there."""
        self._server_address: str = None
        self._server_handle: ActorHandle = None

    def supports_server_driven_weight_sync(self) -> bool:
        """Whether this replica's configured transfer runs directly on server actors without CEWorkers."""
        return False

    def supports_direct_sharded_p2p(self) -> bool:
        """Whether this replica runs sharded_p2p directly inside model-owning engine workers."""
        return False

    def uses_server_driven_weight_sync(self) -> bool:
        """Whether standalone launch skips CheckpointEngineWorker creation and uses placement probes."""
        if self.is_reward_model or self.is_teacher_model:
            return False
        return bool(self.supports_server_driven_weight_sync())

    async def resolve_placements(self) -> tuple[list[str], list[list[str]]]:
        """Return ``(node_ids, accelerator_ids)`` per rollout rank from workers or probed placements."""
        workers = getattr(self, "workers", None) or []
        if workers:
            assert len(workers) == self.world_size, (
                f"worker number {len(workers)} not equal to world size {self.world_size}"
            )
            worker_infos = await asyncio.gather(
                *[
                    worker.__ray_call__.remote(
                        lambda self: (
                            ray.get_runtime_context().get_node_id(),
                            ray.get_runtime_context().get_accelerator_ids().get(get_resource_name(), []),
                        )
                    )
                    for worker in workers
                ]
            )
            return [info[0] for info in worker_infos], [info[1] for info in worker_infos]
        placements = getattr(self, "placements", None) or []
        assert len(placements) == self.world_size, (
            f"placement number {len(placements)} not equal to world size {self.world_size}"
        )
        return [p.node_id for p in placements], [p.accelerator_ids for p in placements]

    async def init_hybrid(self, worker_handles: list[ActorHandle]):
        """Init hybrid rollout server, rollout engine and training engine(fsdp/megatron) fused in same process.

        Args:
            worker_handles: The training workers this replica runs on. The caller
                assigns a disjoint slice of the training workers to each replica.
        """
        self.rollout_mode = RolloutMode.HYBRID
        self.workers = worker_handles
        await self.launch_servers()

    async def init_hybrid_colocated(
        self,
        worker_handles: list[ActorHandle],
        resource_pool: RayResourcePool,
        bundle_offset: int | None = None,
    ):
        """Init hybrid rollout server, rollout engine and training engine(fsdp/megatron) fused in same process.

        Args:
            worker_handles: The training workers this replica runs on. The caller
                assigns a disjoint slice of the training workers to each replica.
            resource_pool: RayResourcePool, ray placement group where hybrid engine processes have been launched.
            bundle_offset: Index of this replica's first bundle in ``resource_pool``.
                Defaults to ``replica_rank * world_size``, which is right when the
                replica ranks number the replicas of the pool from 0.
        """
        self.rollout_mode = RolloutMode.HYBRID
        self.workers = worker_handles
        self.resource_pool = resource_pool
        if bundle_offset is None:
            bundle_offset = self.replica_rank * self.world_size
        self.bundle_indices = [bundle_offset + idx for idx in range(self.world_size)]
        await self.launch_servers()

    # TODO(sgm): this should be the default solution, but need to make the RolloutMode more clear.
    async def init_colocated(self, resource_pool: RayResourcePool):
        """Init colocated rollout server, rollout engine and hybrid engine colocated in same ray placement group
        but in separate processes.

        Args:
            resource_pool: RayResourcePool, ray placement group where hybrid engine processes have been launched.
        """
        self.rollout_mode = RolloutMode.COLOCATED
        self.resource_pool = resource_pool
        use_gpu = self.rollout_worker_use_gpu()

        if self.is_reward_model:
            name_prefix = f"rollout_reward_colocate_{self.replica_rank}{self.name_suffix}"
        elif self.is_teacher_model:
            name_prefix = f"rollout_teacher_colocate_{self.replica_rank}{self.name_suffix}"
        else:
            name_prefix = f"rollout_colocate_{self.replica_rank}{self.name_suffix}"

        worker_group = RayWorkerGroup(
            resource_pool=self.resource_pool,
            ray_cls_with_init=self.get_ray_class_with_init_args(),
            bin_pack=False,
            name_prefix=name_prefix,
            use_gpu=use_gpu,
            device_name=get_device_name(),
        )
        self.workers = worker_group.workers
        await self.launch_servers()

    async def prepare_standalone(self, resource_pool: Optional[RayResourcePool] = None):
        """Create the resource pool and the worker group of a standalone replica.

        The placement group of a pool it creates is awaited, not waited for, so
        the event loop of the caller stays free. Finish the launch with
        ``await replica.launch_servers()``.

        Args:
            resource_pool: Existing pool to attach. If omitted, create a new
                per-replica pool as before. Callers that already sliced a parent
                pool (e.g. async-RL) pass the slice here so replica placement
                stays under their ResourcePoolManager.

        TPU, with more than one slice per pool: the platform object records
        slice claims per process, and standalone replicas are created in the
        ``LLMServerManager`` actor, whose record is empty. A second slice claims
        the trainer's again and its placement group never becomes ready, without
        an error. Until verl-hardware-plugin#224 lands (it reads the claims from
        Ray), run such jobs on one slice per pool.
        """
        self.rollout_mode = RolloutMode.STANDALONE
        # Ownership must be decided before the branch below replaces a None
        # pool with a self-created one; a failed launch only releases owned pools.
        owns_resource_pool = resource_pool is None
        if resource_pool is None:
            if self.is_reward_model:
                resource_pool_name = f"rollout_pool_reward_{self.replica_rank}{self.name_suffix}"
            elif self.is_teacher_model:
                resource_pool_name = f"rollout_pool_teacher_{self.replica_rank}{self.name_suffix}"
            else:
                resource_pool_name = f"rollout_pool_{self.replica_rank}{self.name_suffix}"
            resource_pool_spec = {
                resource_pool_name: [self.gpus_per_replica_node] * self.nnodes,
            }
            resource_pool_manager = ResourcePoolManager(
                resource_pool_spec=resource_pool_spec,
                mapping=None,
                max_colocate_count=2,
            )
            resource_pool_manager.create_resource_pool()
            resource_pool = resource_pool_manager.resource_pool_dict[resource_pool_name]
        self._owns_standalone_resource_pool = owns_resource_pool
        self.resource_pool = resource_pool
        master_addr_port = await self._standalone_master_addr_port()
        if master_addr_port is not None:
            self._create_standalone_worker_group(*master_addr_port)

    async def _standalone_master_addr_port(self) -> Optional[tuple[str, str]]:
        """Address of the first bundle of the replica's pool, for its workers' communication group.

        The placement groups of a pool the replica creates are awaited, not waited for, so
        the event loop of the caller stays free. A restart asks again: the respawned
        workers get an address of their own. ``None`` for a replica that runs
        server-driven weight sync: it has no checkpoint-engine workers, and only its
        probed placements are refreshed here.
        """
        pool = self.resource_pool
        if pool.pgs is None:
            pool.pgs = pool.request_placement_groups(strategy="PACK", device_name=get_device_name())
            await asyncio.gather(*(pg.ready() for pg in pool.pgs))
            pool.pgs = sort_placement_group_by_node_ip(pool.pgs)

        if self.uses_server_driven_weight_sync():
            # Server-driven weight transfer runs directly on the inference server's workers, so skip
            # CheckpointEngineWorker creation and probe only (node_id, accelerator_ids) per bundle.
            local_world_size = pool.store[0]
            start_bundle = getattr(pool, "start_bundle_index", 0)
            resource_name = get_resource_name()
            probe_opts = (
                get_platform().ray_resource_options(0.01) if get_platform().supports_colocated_worker_groups() else {}
            )
            refs = [
                _probe_bundle_placement.options(
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=pool.pgs[curr_rank // local_world_size],
                        placement_group_bundle_index=curr_rank % local_world_size,
                    ),
                    **probe_opts,
                ).remote(resource_name)
                for curr_rank in range(start_bundle, start_bundle + self.world_size)
            ]
            self.placements = list(await asyncio.gather(*refs))
            self.workers = []
            return

        if isinstance(pool, SubRayResourcePool):
            first = pool.start_bundle_index
            pg, bundle_index = pool.pgs[first // pool.store[0]], first % pool.store[0]
        else:
            pg, bundle_index = pool.pgs[0], 0
        return await get_master_addr_port.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg, placement_group_bundle_index=bundle_index
            )
        ).remote()

    def _create_standalone_worker_group(self, master_addr: str, master_port: str) -> None:
        """Create the checkpoint-engine worker group of this standalone replica on its resource pool.

        The constructor only submits the worker actors' creation, but it does make
        synchronous Ray state queries (the node and placement-group tables). The
        first launch calls it directly, on the manager's loop, before any client
        exists; a restart runs it on a thread to respawn the workers on the pool
        the replica already owns.
        """
        # These workers share each bundle's device with the rollout engine's own workers. Where a
        # device cannot be shared between processes (TPU), they must not claim it.
        worker_group = RayWorkerGroup(
            resource_pool=self.resource_pool,
            ray_cls_with_init=self.get_ray_class_with_init_args(),
            bin_pack=False,
            name_prefix=self._standalone_worker_name_prefix(),
            use_gpu=get_platform().supports_colocated_worker_groups(),
            device_name=get_device_name(),
            master_addr=master_addr,
            master_port=master_port,
        )
        self.workers = worker_group.workers

    def release_standalone_resources(self) -> None:
        """Release the placement groups that :meth:`prepare_standalone` created for this replica.

        Called after the launch of a standalone replica failed and its actors
        were destroyed. The placement groups outlive those actors: they belong
        to the process that created them, the rollout manager, and keep their
        GPU bundles reserved. A resource pool the caller passed in is not
        touched; it stays under the caller's control.
        """
        if not self._owns_standalone_resource_pool or self.resource_pool is None:
            return
        for pg in self.resource_pool.pgs or []:
            remove_placement_group(pg)
        self.resource_pool.pgs = None

    async def init_standalone(self, resource_pool: Optional[RayResourcePool] = None):
        """Init standalone rollout server.

        Equivalent to :meth:`prepare_standalone` followed by
        ``await self.launch_servers()``.

        Args:
            resource_pool: Existing pool to attach. If omitted, create a new
                per-replica pool as before. Callers that already sliced a parent
                pool (e.g. async-RL) pass the slice here so replica placement
                stays under their ResourcePoolManager.
        """
        await self.prepare_standalone(resource_pool)
        await self.launch_servers()

    def _standalone_worker_name_prefix(self) -> str:
        if self.is_reward_model:
            return f"rollout_reward_standalone_{self.replica_rank}{self.name_suffix}"
        elif self.is_teacher_model:
            return f"rollout_teacher_standalone_{self.replica_rank}{self.name_suffix}"
        return f"rollout_standalone_{self.replica_rank}{self.name_suffix}"

    def get_ray_class_with_init_args(self) -> RayClassWithInitArgs:
        """Get rollout worker actor class for colocated and standalone mode."""
        from verl.checkpoint_engine.base import CheckpointEngineWorker

        rollout_worker_actor_cls = ray.remote(CheckpointEngineWorker)

        return RayClassWithInitArgs(
            cls=rollout_worker_actor_cls,
            rollout_config=self.config,
            model_config=self.model_config,
            replica_rank=self.replica_rank,
        )

    @abstractmethod
    async def launch_servers(self):
        """Launch http server in each node.

        A restart relaunch hands the checkpoint cold-start weight source down
        through this launch chain; backends without restart support keep the
        zero-argument signature.
        """
        raise NotImplementedError

    @property
    def server_address(self) -> str:
        """Get rollout server address for OpenAI chat completion."""
        return self._server_address

    @property
    def server_handle(self) -> ActorHandle:
        """Get rollout server handle for Token-in-token-out generation."""
        return self._server_handle

    def get_request_server_endpoints(self) -> list[tuple[str, ActorHandle]]:
        """Return the entries that can accept complete generation requests."""
        return [(self._server_address, self._server_handle)]

    def get_metrics_server_endpoints(self) -> list[tuple[str, dict[str, Any]]]:
        """Return scrape addresses and RL-Insight labels after servers launch.

        Ordinary replicas keep their existing single metrics entry. Backends
        with independent engines can expose additional scrape targets without
        adding those engines to the generation router.
        """
        return [(self._server_address, {"replica": self.replica_rank})]

    def rollout_worker_use_gpu(self) -> bool:
        return True

    async def wake_up(self):
        """Wake up each rollout server."""
        await asyncio.gather(*[server.wake_up.remote() for server in self.servers])

    async def drain_requests(self):
        """Wait until this replica has no in-flight requests. Backends that need it override this."""
        return

    async def sleep_engines(self):
        """Sleep each rollout server after drain."""
        await asyncio.gather(*[server.sleep.remote() for server in self.servers])

    async def sleep(self):
        """Sleep each rollout server."""
        await self.drain_requests()
        await self.sleep_engines()

    async def abort_all_requests(self, reject_request: bool = False):
        """Partial rollout: abort and save all unfinished requests in each rollout server.

        Args:
            reject_request: Fail requests that arrive while generation is blocked instead
                of holding them until the next resume_generation(). Pass True when the
                replica is leaving the load balancer and no resume is coming soon.
                Backends that cannot intercept their own admission path log a warning
                and ignore it.
        """
        await asyncio.gather(
            *[server.abort_all_requests.remote(reject_request=reject_request) for server in self.servers]
        )

    async def resume_generation(self):
        """Resume generation on all servers after abort_all_requests."""
        await asyncio.gather(*[server.resume_generation.remote() for server in self.servers])

    async def clear_kv_cache(self):
        """reset kv cache in each rollout server."""
        await asyncio.gather(*[server.clear_kv_cache.remote() for server in self.servers])

    async def release_kv_cache_engines(self):
        """Release KV cache on each server after drain."""
        await asyncio.gather(*[server.release_kv_cache.remote() for server in self.servers])

    async def release_kv_cache(self):
        """Release only the kv_cache GPU memory, keeping model weights in place."""
        await self.drain_requests()
        await self.release_kv_cache_engines()

    async def resume_kv_cache(self):
        """Restore the kv_cache GPU memory after a weight sync."""
        await asyncio.gather(*[server.resume_kv_cache.remote() for server in self.servers])

    async def check_health(self) -> None:
        """Liveness probe: the head server's ``check_health`` (raises when the
        engine is gone); a replica without a live server actor is a restart
        error rather than a silent pass."""
        if not self.servers:
            raise ReplicaRestartError(f"replica {self.replica_rank}: no live server actor to probe")
        await self.servers[0].check_health.remote()

    async def restart(
        self,
        *,
        cleanup_timeout_s: float = 60.0,
        server_kill_timeout_s: float = 10.0,
        weight_source: Optional[WeightSourceOverride] = None,
    ) -> None:
        """Unified whole-replica restart (orchestrated by the supervisor —
        distinct from Ray's per-actor auto-restart).

        Sequence: verified server shutdown -> server actor kill with bounded
        terminal wait -> confirmation, from the replica's node, that the old
        server process has exited -> checkpoint-engine kill + terminal wait
        -> same-pool respawn (bundles survive actor death) -> cleanup on the
        replica's node -> relaunch of the server actors.

        The replica stays on its node, so the node-local steps (the process
        check, the cleanup) do not depend on where the caller runs.

        The caller is the manager actor, whose event loop also serves the
        embedded load balancer, so every blocking primitive here (``ray.kill``
        GCS round trips, the worker-group construction with its GCS table
        queries and master addr/port fetch) is offloaded to worker threads.
        Each is a plain blocking function with nothing to await, which is the
        only case that gets a thread; none of these waits is given up on a
        timeout, so no thread is left behind here. That addr/port fetch is
        unbounded: it completes once the bundle's CPU is free. A replica whose
        bundle never frees stays RESTARTING, a state the supervisor does not
        probe (a known limit).

        ``weight_source`` is the checkpoint cold-start source: it rides the
        launch chain; backends without restart support keep the
        zero-argument signature. The caller (supervisor) owns the LB fence,
        the group-generation bump, and the VERIFYING gate; on any failure
        the replica keeps no half-registered state and stays ISOLATED.
        """
        if self._restart_in_progress:
            raise ReplicaRestartError(f"replica {self.replica_rank}: restart already in progress")
        if self.rollout_mode != RolloutMode.STANDALONE or self.nnodes != 1:
            raise NotImplementedError(
                f"restart() requires a single-node STANDALONE replica (mode={self.rollout_mode}, nnodes={self.nnodes})"
            )
        if self.resource_pool is None:
            raise ReplicaRestartError(f"replica {self.replica_rank}: no resource pool to respawn onto")

        launch_kwargs = {"weight_source": weight_source} if weight_source is not None else {}
        self._restart_in_progress = True
        try:
            old_server = self.servers[0] if self.servers else None
            old_workers = list(self.workers)

            server_identity = None
            if old_server is not None:
                # S1: verified shutdown — engine-owned children exit under the
                # accounting ladder. Only a dead actor is swallowed without a
                # witness; an unanswered or refused shutdown fails closed (DEAD).
                shutdown_timed_out = False
                try:
                    server_identity = await asyncio.wait_for(old_server.shutdown.remote(), timeout=cleanup_timeout_s)
                except asyncio.TimeoutError:
                    shutdown_timed_out = True
                    logger.warning(
                        "server actor shutdown timed out; killing actor and failing closed without process witness"
                    )
                except ray.exceptions.RayActorError:
                    logger.warning(
                        "server actor shutdown unavailable (dead actor); "
                        "continuing teardown with kill and terminal wait"
                    )
                except Exception as exc:
                    raise ReplicaTeardownError(f"replica {self.replica_rank}: server shutdown refused ({exc})") from exc
                # S2: kill the server actor; the bounded terminal wait is required
                # because Ray GCS can publish DEAD before the OS process dies.
                await asyncio.to_thread(ray.kill, old_server, no_restart=True)
                await _wait_actor_terminal(old_server, timeout=server_kill_timeout_s)
                if shutdown_timed_out:
                    raise ReplicaTeardownError(
                        f"replica {self.replica_rank}: server shutdown timed out without a process witness; "
                        "refusing to relaunch on the same devices"
                    )
            if server_identity is not None:
                # S3: confirm the old server process has left the replica's node — the
                # replacement is about to use the same devices and the port.
                pid, create_time = server_identity
                try:
                    await confirm_process_dead(self.server_node_id, pid, create_time)
                except Exception as exc:
                    raise ReplicaTeardownError(
                        f"replica {self.replica_rank}: old server process could not be confirmed dead ({exc})"
                    ) from exc
            # S4: kill the remaining checkpoint-engine actors — a fault that
            # killed one worker is not disprovable for its siblings (clean slate).
            for worker in old_workers:
                try:
                    await asyncio.to_thread(ray.kill, worker, no_restart=True)
                except Exception:
                    logger.warning("failed to kill a checkpoint-engine worker; terminal wait follows", exc_info=True)
            await asyncio.gather(*[_wait_actor_terminal(w, timeout=server_kill_timeout_s) for w in old_workers])
            # S5: respawn the checkpoint-engine workers on the same resource pool (a replica
            # that runs server-driven weight sync has none and only refreshes its placements).
            master_addr_port = await self._standalone_master_addr_port()
            if master_addr_port is not None:
                await asyncio.to_thread(self._create_standalone_worker_group, *master_addr_port)
            # S6: relaunch — the weight source rides the launch chain into the
            # new server's constructor; the replica re-registers with the LB
            # only after VERIFYING.
            self._reset_server_state()
            await self._pre_relaunch_cleanup()
            try:
                await self.launch_servers(**launch_kwargs)
            except BaseException:
                for partial in list(self.servers):
                    try:
                        await asyncio.to_thread(ray.kill, partial, no_restart=True)
                    except Exception:
                        logger.warning("failed to kill partially launched server actor", exc_info=True)
                    await _wait_actor_terminal(partial, timeout=server_kill_timeout_s)
                raise
        except BaseException:
            self._reset_server_state()
            raise
        finally:
            self._restart_in_progress = False

    def _reset_server_state(self) -> None:
        """Drop all server registration state (no half-updated fields survive a failed restart).

        The replica's node is kept: an in-place restart relaunches on it, and the cleanup
        before the relaunch runs there.
        """
        self.servers = []
        self._server_handle = None
        self._server_address = None

    async def _pre_relaunch_cleanup(self) -> None:
        """Engine-specific cleanup before the relaunch (e.g. stale IPC sockets); no-op by default."""
        return None  # noqa: B027 — optional hook, not an abstract obligation

    async def start_profile(self, **kwargs):
        """Start profiling on the replica."""
        await asyncio.gather(*[server.start_profile.remote(**kwargs) for server in self.servers])

    async def stop_profile(self):
        """Stop profiling on the replica."""
        await asyncio.gather(*[server.stop_profile.remote() for server in self.servers])


@dataclass
class RolloutPoolTargets:
    """The rollout-side actors a weight update has to reach, as they are when the call is made.

    Weight synchronization asks the pool's owner for this before every update instead of
    keeping its own copy of the replicas, so a replica replaced in between is picked up
    without any further bookkeeping.
    """

    worker_handles: list[ActorHandle]
    """Worker actors of every replica in the pool, one replica after the other."""

    server_handles: list[ActorHandle]
    """Server actors that receive weights through the inference engine's own transfer."""

    replica_world_sizes: list[int]
    """World size of the replica behind each entry of ``server_handles``."""

    wake_server_handles: list[ActorHandle]
    """Entries of ``server_handles`` whose engine frees its KV cache between updates."""

    requires_global_steps: bool
    """Whether any replica tells weight versions apart by ``global_steps`` in a shared KV
    cache. Every weight update must then carry ``global_steps``."""

    supports_direct_sharded_p2p: bool = False
    """Whether every replica in the pool supports direct server-driven sharded_p2p weight sync."""
    group_generation: int = 0
    """Fencing generation of the weight-sync group under rollout.fault_tolerance. The
    manager raises it at every fault conviction and whenever a replica joins the
    group again, so that the group is rebuilt under a name never used before.
    ``0`` without fault tolerance."""

    fatal_error: Optional[str] = None
    """Not ``None`` when rollout.fault_tolerance has given up on every replica of the
    pool: the weight update fails instead of running."""

    async def wake_up(self, *, tags: list[str] | None = None) -> None:
        """Wake engines that release memory between updates (e.g. vLLM native IPC tags)."""
        if self.wake_server_handles:
            await asyncio.gather(*[h.wake_up.remote(tags=tags) for h in self.wake_server_handles])

    async def clear_kv_cache(self) -> None:
        """Invalidate prefix/KV caches on every target server."""
        if self.server_handles:
            await asyncio.gather(*[h.clear_kv_cache.remote() for h in self.server_handles])

    async def set_global_steps(self, global_steps: int) -> None:
        """Record the active training step on every target server."""
        if self.server_handles:
            await asyncio.gather(*[h.set_global_steps.remote(global_steps) for h in self.server_handles])

    async def resume_weights(self) -> None:
        """Colocate Phase-1 wake-up: restore model weight buffers while keeping KV cache asleep."""
        if self.wake_server_handles:
            await asyncio.gather(*[h.resume_weights.remote() for h in self.wake_server_handles])

    async def resume_kv_cache(self) -> None:
        """Colocate Phase-2 wake-up: restore KV cache memory after weights are installed."""
        if self.wake_server_handles:
            await asyncio.gather(*[h.resume_kv_cache.remote() for h in self.wake_server_handles])

    async def sharded_p2p_rpc(
        self,
        op: str,
        payload: dict[str, Any] | None = None,
    ) -> list[Any]:
        """Broadcast one direct sharded_p2p RPC op across all target servers, preserving order."""
        if not self.server_handles:
            return []
        wire = {} if payload is None else payload
        return list(await asyncio.gather(*[h.sharded_p2p_rpc.remote(op, wire) for h in self.server_handles]))


def collect_rollout_pool_targets(replicas: list[RolloutReplica]) -> RolloutPoolTargets:
    """Sum up :class:`RolloutPoolTargets` over the replicas of one pool."""
    worker_handles: list[ActorHandle] = []
    server_handles: list[ActorHandle] = []
    replica_world_sizes: list[int] = []
    wake_server_handles: list[ActorHandle] = []
    requires_global_steps = False
    supports_direct_sharded_p2p = bool(replicas)
    for replica in replicas:
        worker_handles.extend(replica.workers)
        # Ordinary replicas expose one transfer target (their first server); backends with
        # several independent engines per replica list them explicitly.
        targets = (
            replica.get_weight_transfer_targets()
            if hasattr(replica, "get_weight_transfer_targets")
            else ([(replica.servers[0], replica.world_size)] if replica.servers else [])
        )
        free_cache_engine = bool(getattr(getattr(replica, "config", None), "free_cache_engine", False))
        for handle, world_size in targets:
            server_handles.append(handle)
            replica_world_sizes.append(world_size)
            if free_cache_engine:
                wake_server_handles.append(handle)
        requires_global_steps |= replica.config.external_kv_cache_invalidation == "salt"
        supports_direct_sharded_p2p &= bool(
            replica.supports_direct_sharded_p2p() if hasattr(replica, "supports_direct_sharded_p2p") else False
        )
    return RolloutPoolTargets(
        worker_handles=worker_handles,
        server_handles=server_handles,
        replica_world_sizes=replica_world_sizes,
        wake_server_handles=wake_server_handles,
        requires_global_steps=requires_global_steps,
        supports_direct_sharded_p2p=supports_direct_sharded_p2p,
    )


class RolloutReplicaRegistry:
    """Factory for managing rollout replica implementations."""

    _registry: dict[str, Callable[[], type[RolloutReplica]]] = {}

    @classmethod
    def register(cls, name: str, loader: Callable[[], type[RolloutReplica]]) -> None:
        """Register a new rollout replica type."""
        cls._registry[name] = loader

    @classmethod
    def get(cls, name: str) -> type[RolloutReplica]:
        """Get a rollout replica class by name."""
        if name not in cls._registry:
            raise ValueError(f"Unknown rollout mode: {name}. Available: {list(cls._registry.keys())}")
        return cls._registry[name]()


# Loader functions for built-in types
def _load_vllm():
    from verl.workers.rollout.vllm.vllm_async_server import vLLMReplica

    return vLLMReplica


def _load_sglang():
    try:
        import vllm  # noqa: F401
    except ImportError:
        import sys
        import types
        from unittest.mock import Mock

        mock_vllm = types.ModuleType("vllm")

        mock_custom_ops = types.ModuleType("vllm._custom_ops")
        mock_custom_ops.scaled_fp8_quant = Mock()
        mock_vllm._custom_ops = mock_custom_ops

        mock_model_executor = types.ModuleType("vllm.model_executor")
        mock_layers = types.ModuleType("vllm.model_executor.layers")
        mock_activation = types.ModuleType("vllm.model_executor.layers.activation")

        class GeluAndMul:  # noqa: N801
            pass

        class SiluAndMul:  # noqa: N801
            pass

        mock_activation.GeluAndMul = GeluAndMul
        mock_activation.SiluAndMul = SiluAndMul
        mock_layers.activation = mock_activation
        mock_model_executor.layers = mock_layers
        mock_vllm.model_executor = mock_model_executor

        sys.modules["vllm"] = mock_vllm
        sys.modules["vllm._custom_ops"] = mock_custom_ops
        sys.modules["vllm.model_executor"] = mock_model_executor
        sys.modules["vllm.model_executor.layers"] = mock_layers
        sys.modules["vllm.model_executor.layers.activation"] = mock_activation

    from verl.workers.rollout.sglang.async_sglang_server import SGLangReplica

    return SGLangReplica


def _load_trtllm():
    from verl.workers.rollout.trtllm.trtllm_async_server import TRTLLMReplica

    return TRTLLMReplica


# Register built-in types
RolloutReplicaRegistry.register("vllm", _load_vllm)
RolloutReplicaRegistry.register("sglang", _load_sglang)
RolloutReplicaRegistry.register("trtllm", _load_trtllm)


def get_rollout_replica_class(rollout: str, disaggregation_enabled: bool = False) -> type[RolloutReplica]:
    """Resolve a replica class by backend name.

    PD-disaggregated rollouts reuse the base backend name (``sglang`` /
    ``vllm``); the dispatch here picks the PD class only when the caller
    asserts ``disaggregation_enabled=True`` (sourced from
    ``RolloutConfig.disaggregation.enabled``). Validation in
    ``RolloutConfig.__post_init__`` rejects the flag for backends without a
    PD class.
    """
    if disaggregation_enabled:
        if rollout == "sglang":
            # _load_sglang side-effect: installs vllm mocks needed by SGLangPDReplica's
            # transitive imports. Cheap if already installed.
            RolloutReplicaRegistry.get("sglang")
            from verl.workers.rollout.sglang.sglang_pd_replica import SGLangPDReplica

            return SGLangPDReplica
        if rollout == "vllm":
            from verl.workers.rollout.vllm.vllm_pd_replica import vLLMPDReplica

            return vLLMPDReplica
        raise NotImplementedError(
            f"PD disaggregation is only supported with rollout in ('sglang', 'vllm'); got {rollout!r}."
        )
    return RolloutReplicaRegistry.get(rollout)
