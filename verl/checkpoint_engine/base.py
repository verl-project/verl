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
import concurrent.futures
import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Generator

import ray
import torch

from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup
from verl.utils.distributed.distributed import initialize_global_process_group_ray
from verl.utils.distributed.ray_utils import auto_await
from verl.utils.misc.import_utils import import_external_libs
from verl.utils.misc.py_functional import ensure_async_iterator
from verl.workers.config import CheckpointEngineConfig, HFModelConfig, RolloutConfig
from verl.workers.rollout import BaseRollout, RolloutReplica, get_rollout_class
from verl.workers.rollout.replica import RolloutMode, RolloutPoolTargets, collect_rollout_pool_targets
from verl.workers.rollout.fault_tolerance import CONVICTED_MEMBER_POLL_S

logger = logging.getLogger(__name__)

# Fault-tolerant weight-sync tunables (the wait-and-retry update of a pool that
# runs rollout fault tolerance): bounded commit wait, post-failure detection grace,
# max attempts, finalize bound.
# The commit wait only backstops a transfer that hangs: it sits well above any healthy
# transfer, because a collective whose member died times out in the backend itself.
# It is not sat out when a target replica is convicted after the trainer side has published
# (see CheckpointEngineManager._await_commit).
_BOUNDED_ABORT_S = 1800.0
_PROBE_GRACE_S = 30.0
_MAX_SYNC_ATTEMPTS = 3
_FINALIZE_TIMEOUT_S = 30.0

# Zero-syncable-members wait (single-replica / all-restarting deployments):
# poll cadence and overall bound while the restart pipeline runs. These waits
# are not sync attempts — there is nothing to transfer to while nobody is
# syncable, so they must not consume the attempt budget.
_EMPTY_MEMBERSHIP_POLL_S = 10.0
_RECOVERY_WAIT_TIMEOUT_S = 1800.0

# Preparation-phase bounds (fault tolerance only): overtime fails closed — the manager
# cannot un-wedge a worker; only a checkpoint restart recovers the job.
_SYNC_PREPARE_TIMEOUT_S = 120.0
_GROUP_BUILD_TIMEOUT_S = 600.0


class WeightSyncWedgedError(RuntimeError):
    """A sync worker stayed unreachable through a preparation step: the quiesce
    overran ``_SYNC_PREPARE_TIMEOUT_S`` or a group build overran
    ``_GROUP_BUILD_TIMEOUT_S``. The retry loop fails closed instead of retrying
    — the manager cannot un-wedge a worker."""


class _SyncMemberConvicted(RuntimeError):
    """A replica the pool issued for this weight sync was convicted while the sync was in
    flight. It can no longer take part, so the attempt is ended at once instead of
    waiting out its bound; the retry loop then runs the next attempt without it."""


@dataclass
class TensorMeta:
    name: str
    """The name of the weight tensor."""
    shape: torch.Size
    """The shape of the weight tensor."""
    dtype: torch.dtype
    """The dtype of the weight tensor."""
    chunk_offset: int
    """The chunk offset of the weight tensor."""
    chunk_size: int
    """The chunk size of the weight tensor."""
    offset: int
    """The offset of the weight tensor in the bucket."""


class CheckpointEngineRegistry:
    """Checkpoint engine registry."""

    _registry: dict[str, type["CheckpointEngine"]] = {}

    # Engine modules whose import failed, keyed by module name. Each engine pulls
    # its own transport dependency (cupy for nccl/nixl, nixl, torch_npu for hccl,
    # ...) and `verl.checkpoint_engine` imports them all optionally, so a missing
    # dependency would otherwise only show up as an unregistered backend.
    _import_errors: dict[str, ImportError] = {}

    def register(backend: str):
        """Register a checkpoint engine.

        Args:
            backend: The backend of the checkpoint engine.
        """

        def wrapper(cls: type["CheckpointEngine"]):
            CheckpointEngineRegistry._registry[backend] = cls
            return cls

        return wrapper

    @classmethod
    def record_import_error(cls, module: str, error: ImportError):
        """Record an engine module that could not be imported.

        Args:
            module: The name of the checkpoint engine module.
            error: The import error raised by the module.
        """
        cls._import_errors[module] = error

    @classmethod
    def get(cls, backend: str) -> type["CheckpointEngine"]:
        """Get the checkpoint engine class.

        Args:
            backend: The backend of the checkpoint engine.

        Returns:
            The checkpoint engine class.
        """
        if backend not in cls._registry:
            message = f"Checkpoint engine {backend} not registered, registered backends: {sorted(cls._registry)}"
            if cls._import_errors:
                unavailable = ", ".join(f"{module}: {error}" for module, error in sorted(cls._import_errors.items()))
                message += f". Engine modules that failed to import: {unavailable}"
            raise ValueError(message)
        return cls._registry[backend]

    @classmethod
    def new(cls, backend: str, *args, **kwargs) -> "CheckpointEngine":
        """Create a new checkpoint engine instance.

        Args:
            backend: The backend of the checkpoint engine.
            *args: Variable length argument pass to the checkpoint engine constructor.
            **kwargs: Arbitrary keyword arguments pass to the checkpoint engine constructor.

        Returns:
            A new checkpoint engine instance.
        """
        return cls.get(backend)(*args, **kwargs)


class CheckpointEngine(ABC):
    """CheckpointEngine is an abstraction to transfer weights from actor to rollout.

    In actor process:
    >>> actor = EngineRegistry.new(...) # FSDP, Megatron, VeOmini, TorchTitan, ...
    >>> engine = CheckpointEngine.new(...) # NCCLCheckpointEngine, NIXLCheckpointEngine, ...
    >>> await engine.send_weights(actor.get_per_tensor_param())

    In rollout process:
    >>> engine = CheckpointEngine.new(...)
    >>> server_adapter = ServerAdapter()
    >>> await server_adapter.update_weights(engine.get_weights()) # update weights via cuda ipc
    """

    # Whether send_weights() publishes an immutable trainer-side snapshot independently
    # of rollout consumers. When True, the manager may return after publishing while
    # rollout commits the snapshot in the background. Coupled transports such as NCCL
    # and NIXL must keep this False so update_weights() waits for rollout commit.
    support_publish_weights = False

    # How receive_weights yields weights to the server adapter:
    #   "named_tensors" -- (name, tensor) pairs, bucketed into full-tensor loads.
    #   "delta_flush"   -- (named_tensors, is_last) flushes; the seed may be dense,
    #                       while steady updates carry sparse patches.
    wire_format = "named_tensors"

    # True: ``send_weights`` takes the training engine instead of a ``(name, tensor)`` iterator,
    # so the backend picks its own export path (local shards, deltas).
    send_weights_takes_engine: bool = False

    # True: ``CheckpointEngineWorker.fetch_rollout_layout`` passes the rollout worker's
    # ``RolloutLayout`` to ``set_rollout_layout`` once, before its first receive.
    needs_rollout_layout: bool = False

    # True: the engine keeps its communication group across syncs, so ``init_process_group`` takes
    # ``group_generation`` and rebuilds or renames its group by it. Rollout fault tolerance sends a
    # new one after a membership change or a failed attempt, and refuses an engine whose declaration
    # and signature disagree. An engine that rebuilds its peers every round keeps this False and
    # takes no such argument.
    needs_group_generation: bool = False

    def set_rollout_layout(self, layout) -> None:  # noqa: B027
        """Receive this worker's :class:`~verl.workers.rollout.base.RolloutLayout` (or ``None``)."""

    @abstractmethod
    def prepare(self) -> dict[str, Any]:
        """Prepare checkpoint engine before each step send_weights/receive_weights.

        1. Allocate weight bucket.
        2. [Optional] Register weight bucket for RDMA.
        3. Return metadata to build communication topology: master ip:port, register RDMA description, etc.

        Args:
            worker_group: The worker group that the checkpoint engine will be used.

        Returns:
            A dictionary that contains the metadata of the worker group.
        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def build_topology(
        cls, actor_wg_world_size: int, rollout_world_size: int, metadata: list[dict]
    ) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
        """Build communication topology between all workers.

        Args:
            actor_wg_world_size: The world size of the actor worker group.
            rollout_world_size: The world size of the rollout replica.
            metadata: A list of metadata `prepare` from all workers.

        Returns:
            A tuple of two dictionaries that contains the communication topology for actor and rollout worker group.
            Each dict value should be a list argument equal to the world size of the worker group to dispatch to
            `init_process_group`.

            ```
            world_size = rollout.world_size + actor_wg.world_size
            kwargs = {
                "rank": list(range(world_size)),
                "world_size": [world_size] * world_size,
                "master_metadata": [metadata[0]] * world_size,
            }
            ```
        """
        raise NotImplementedError

    @abstractmethod
    def init_process_group(self, **kwargs):
        """Init process group for checkpoint engine.

        Args:
            **kwargs: Keyword arguments from `build_topology`.
        """
        raise NotImplementedError

    @abstractmethod
    def finalize(self):
        """Finalize checkpoint engine after each step send_weights/receive_weights.

        1. Free weight bucket.
        1. [Optional] Deregister weight bucket for RDMA.
        2. [Optional] Destroy process group.
        """
        raise NotImplementedError

    @abstractmethod
    async def send_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        global_steps: int | None = None,
    ):
        """Send the weights of the model.

        Args:
            weights: A generator that yields the name of the weight tensor and the tensor itself.
            global_steps: Optional trainer step/version associated with this weight update.
        """
        raise NotImplementedError

    @abstractmethod
    async def receive_weights(
        self,
        global_steps: int | None = None,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Receive the weights of the model.

        Args:
            global_steps: Optional trainer step/version associated with this weight update.

        Yields:
            A tuple of the name of the weight tensor and the tensor itself.
        """
        raise NotImplementedError


class CheckpointEngineWithCache(CheckpointEngine):
    """Checkpoint engine with local cache: shm, disk, etc. This allow to synchronize weights without interrupting
    rollout ongoing requests (partial rollout). After requests exhausted, rollout can get weights from local cache.

    Laminar: https://arxiv.org/abs/2510.12633
    """

    @abstractmethod
    async def get_weights(self) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Get the weights of the model from local cache.

        Yields:
            A tuple of the name of the weight tensor and the tensor itself.
        """
        raise NotImplementedError


@CheckpointEngineRegistry.register("naive")
class ColocatedCheckpointEngine(CheckpointEngine):
    """Checkpoint engine for actor and rollout colocated on same GPU.

    In actor process:
    >>> engine = ColocatedCheckpointEngine()
    >>> actor = Actor()
    >>> server_adapter = ServerAdapter()
    >>> engine.send_weights(actor.get_per_tensor_param())
    >>> server_adapter.update_weights(engine.receive_weights())
    """

    def __init__(self, bucket_size: int, is_master: bool = False) -> None:
        self.bucket_size = bucket_size
        self.is_master = is_master

    def prepare(self):
        raise NotImplementedError

    def init_process_group(self, **kwargs):
        raise NotImplementedError

    def finalize(self):
        raise NotImplementedError

    @classmethod
    def build_topology(cls, *args, **kwargs):
        raise NotImplementedError

    def send_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        global_steps: int | None = None,
    ):
        """Send the weights of the model.

        Args:
            weights: A generator that yields the name of the weight tensor and the tensor itself.
            global_steps: Optional trainer step/version associated with this weight update.
        """
        self.weights = weights

    def receive_weights(
        self,
        global_steps: int | None = None,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Receive the weights of the model.

        Args:
            global_steps: Optional trainer step/version associated with this weight update.

        Yields:
            A tuple of the name of the weight tensor and the tensor itself.
        """
        yield from self.weights
        self.weights = None


class CheckpointEngineWorker(Worker):
    """CheckpointEngineWorker colocated with inference engine's WorkerProc on same GPU.

    Args:
        rollout_config: The rollout configuration.
        model_config: The model configuration.
        server_adapter: The server adapter to update weights.
    """

    def __init__(
        self,
        rollout_config: RolloutConfig,
        model_config: HFModelConfig,
        server_adapter: BaseRollout = None,
        *args,
        **kwargs,
    ) -> None:
        super().__init__()
        self.rollout_config = rollout_config
        self.model_config = model_config

        self.server_adapter: BaseRollout = server_adapter
        backend = self.rollout_config.checkpoint_engine.backend
        if backend == "delta_sharded" and self.rollout_config.name != "sglang":
            hint = (
                "use checkpoint_engine.backend='vllm_sparse_nccl' for vLLM"
                if self.rollout_config.name == "vllm"
                else "use sglang"
            )
            raise NotImplementedError(
                f"checkpoint_engine.backend={backend!r} has no delta weight consumer for "
                f"rollout.name={self.rollout_config.name!r}; {hint}"
            )
        bucket_size = self.rollout_config.checkpoint_engine.update_weights_bucket_megabytes << 20
        engine_kwargs = self.rollout_config.checkpoint_engine.engine_kwargs.get(backend, {})
        # If custom_backend_module is set, import it so plugins can register
        # in CheckpointEngineRegistry before the backend is instantiated.
        import_external_libs(self.rollout_config.checkpoint_engine.custom_backend_module or None)
        self.checkpoint_engine: CheckpointEngine = CheckpointEngineRegistry.new(
            backend, bucket_size=bucket_size, **engine_kwargs
        )
        self._rollout_layout_sent = False
        self.extra_rollout_args = args
        self.extra_rollout_kwargs = kwargs
        if self.server_adapter is None:
            self.server_adapter = get_rollout_class(self.rollout_config.name, self.rollout_config.mode)(
                *self.extra_rollout_args,
                config=self.rollout_config,
                model_config=self.model_config,
                device_mesh=None,
                **self.extra_rollout_kwargs,
            )
        # sglang and trt-llm need device_mesh for internal communication
        initialize_global_process_group_ray(timeout_second=None, backend="cpu:gloo")

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    async def fetch_rollout_layout(self):
        # Must finish on every worker before any update_weights starts: the leader's
        # update_weights_from_ipc holds all vLLM workers, so a later get_weight_ownership
        # RPC would queue behind it and the sync would deadlock.
        if getattr(self.checkpoint_engine, "needs_rollout_layout", False) and not self._rollout_layout_sent:
            layout = await self.server_adapter.get_weight_ownership()
            self.checkpoint_engine.set_rollout_layout(layout)
            self._rollout_layout_sent = True

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def fetch_rollout_layout_async(self):
        await self.fetch_rollout_layout()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def update_weights(self, global_steps: int = None):
        weights = self.checkpoint_engine.receive_weights(global_steps=global_steps)
        await self.server_adapter.update_weights(
            weights,
            global_steps=global_steps,
            wire_format=getattr(self.checkpoint_engine, "wire_format", "named_tensors"),
        )

    @register(dispatch_mode=Dispatch.DP_COMPUTE, blocking=False)
    def execute_checkpoint_engine(self, method: str, *args, **kwargs):
        return getattr(self.checkpoint_engine, method)(*args, **kwargs)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def get_replica_rank(self) -> int:
        """Get replica rank from the underlying rollout server adapter."""
        return self.server_adapter.replica_rank

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def is_leader_rank(self) -> bool:
        """Get leader rank flag from the underlying rollout server adapter."""
        return self.server_adapter.is_leader_rank


_worker_cls = ray.remote(CheckpointEngineWorker)


@dataclass
class WeightUpdateTicket:
    version: int | None
    trainer_published: list[ray.ObjectRef]
    rollout_committed: concurrent.futures.Future

    async def wait_published(self):
        """Wait until trainer workers have published this weight version."""
        return await asyncio.gather(*self.trainer_published)

    async def wait_committed(self):
        """Wait until rollout workers have installed this weight version."""
        return await asyncio.wrap_future(self.rollout_committed)


class RolloutPoolHandle:
    """Trainer-side handle to one replica pool of the ``LLMServerManager`` actor.

    The trainer holds no replica objects of its own. Every method is one remote
    call on the pool, so the actor always acts on the replicas it holds at that
    moment, including any it replaced since the last call.
    """

    def __init__(self, manager: "ray.actor.ActorHandle", name: str):
        self._manager = manager
        self.name = name

    async def sleep(self):
        await self._manager.sleep_pool.remote(self.name)

    async def wake_up(self):
        await self._manager.wake_up_pool.remote(self.name)

    async def abort_all_requests(self, reject_request: bool = False):
        await self._manager.abort_pool.remote(self.name, reject_request=reject_request)

    async def resume_generation(self):
        await self._manager.resume_generation_pool.remote(self.name)

    async def release_kv_cache(self):
        await self._manager.release_kv_cache_pool.remote(self.name)

    async def resume_kv_cache(self):
        await self._manager.resume_kv_cache_pool.remote(self.name)

    async def weight_transfer_targets(self) -> RolloutPoolTargets:
        return await self._manager.get_pool_weight_transfer_targets.remote(self.name)

    async def issued_member_convicted(self) -> bool:
        """Whether the pool convicted a replica it issued for the weight sync in flight,
        so that the sync can stop waiting on it (see ``CheckpointEngineManager._await_commit``)."""
        return await self._manager.issued_member_convicted.remote(self.name)

    async def runs_fault_tolerance(self) -> bool:
        """Whether the pool runs rollout fault tolerance. Its mode is fixed when it
        is created, so a weight update asks once and reads no rollout config."""
        return await self._manager.pool_fault_tolerance.remote(self.name)

    def notify_weight_sync_succeeded(self, global_steps: int | None) -> None:
        """Tell the pool that an update installing ``global_steps`` finished, so that
        rebuilt replicas holding that version return to service. Not awaited: a
        lost notification is repeated by the next update."""
        self._manager.weight_sync_succeeded.remote(global_steps)


class CheckpointEngineManager:
    """Checkpoint engine manager to coordinate weight synchronization between actor and rollout replicas.

    - ME: model engine, FSDP, MCore, VeOmni, export full tensor generator `get_per_tensor_param`
    - CE: checkpoint engine, NCCL, NIXL, etc

    In actor, model engine and checkpoint engine are in same process.
    In rollout, checkpoint engine and rollout worker are in separate process, update weights via cuda ipc.

    ```
    ┌────────┬────────┬─────┬────────┐         ┌───────────────────┬───────────────────┐
    │ ┌────┐ │ ┌────┐ │     │ ┌────┐ │         │     Replica 0     │     Replica 1     │
    │ │ ME0│ │ │ ME1│ │     │ │ MEn│ │         ├────┬────┬────┬────┼────┬────┬────┬────┤
    │ └──┬─┘ │ └────┘ │ ... │ └────┘ │         │ 0  │ 1  │ 2  │ 3  │ 0  │ 1  │ 2  │ 3  │
    │    v   |        |     |        |         └──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┘
    | ┌──┴─┐ │ ┌────┐ │     │ ┌────┐ │            ^    ^    ^   cuda ipc   ^    ^    ^
    │ │ CE │ │ │ CE │ │     │ │ CE │ │         ┌──┴─┬──┴─┬──┴─┬──┴─┬──┴─┬──┴─┬──┴─┬──┴─┐
    │ └──┬─┘ │ └────┘ │     │ └────┘ │         │ CE │ CE │ CE │ CE │ CE │ CE │ CE │ CE |
    └────┼───┴────────┴─────┴────────┘         └──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┘
         v                                        |    |    |    |    |    |    |    |
         └─────────────(nccl/nixl/..)─────────────┴────┴────┴────┴────┴────┴────┴────┘
    ```

    Design notes:

    1. Coupled strong synchronization (``support_publish_weights=False``), such as NCCL/NIXL:
       the trainer sender and rollout receiver must participate in the same transfer. The manager waits for the
       previous update to commit, aborts in-flight generation, releases the rollout KV cache, builds the communication
       topology, and starts trainer send plus rollout receive. ``update_weights`` returns only after rollout installs
       the version, both sides finalize the transfer, and rollout generation resumes.

    2. Decoupled publish/commit (``support_publish_weights=True``), such as a trainer D2H snapshot followed by an
       asynchronous rollout RDMA read: after synchronously building the control-plane topology, the manager starts
       trainer publish and schedules rollout commit on its background event loop. ``update_weights`` returns once the
       immutable trainer snapshot is published; in parallel, the background task aborts generation, releases the KV
       cache, fetches and installs that version, finalizes the transfer, and resumes rollout.

    The manager allows at most one uncommitted version. Every new update first waits for the previous rollout commit,
    which bounds snapshot lifetime and prevents versions from being installed out of order.

    Args:
        config: The checkpoint engine config.
        actor_wg: The actor worker group (the training side that produces weights).
        replicas: The list of rollout replicas, kept by this manager. Mutually
            exclusive with ``rollout``.
        rollout: Handle to the rollout pool of an ``LLMServerManager`` actor. The
            replicas stay in that actor and are looked up before every use, so
            weight updates reach the replicas the pool holds at that moment.
            Mutually exclusive with ``replicas``.
    """

    # Rollout fault tolerance. Whether an update is fault tolerant is the pool's decision:
    # the first update asks the pool (RolloutPoolHandle.runs_fault_tolerance) and remembers
    # the answer. Under it the pool's owner decides which replicas an update reaches and
    # reports the fencing state with the targets; this manager keeps no replica state of
    # its own.
    _fault_tolerant: bool | None = None
    """``None`` until the first update asked the pool whether it runs rollout fault
    tolerance; from then on ``True`` for such a pool (the wait-and-retry update) and
    ``False`` for every other (the fail-fast pipeline)."""
    _group_generation: int = 0
    _retry_epoch: int = 0
    _fatal_error: str | None = None

    def __init__(
        self,
        config: CheckpointEngineConfig,
        actor_wg: RayWorkerGroup,
        replicas: list[RolloutReplica] | None = None,
        rollout: RolloutPoolHandle | None = None,
    ) -> None:
        if (replicas is None) == (rollout is None):
            raise ValueError("Pass either replicas or rollout.")
        self.config = config
        self.backend = config.backend
        import_external_libs(self.config.custom_backend_module or None)
        self.backend_cls = CheckpointEngineRegistry.get(config.backend)
        self.actor_wg = actor_wg
        self.replicas = replicas
        self._rollout = rollout
        self._direct_sync_step = 0
        # Fault tolerance only: set while a fault-tolerant sync installs rollout weights. A failed
        # attempt leaves it set, so generation stays blocked until a later sync completes. A job without
        # fault tolerance never sets it; a failed sync there fails the job.
        self._weights_dirty = False
        self._applied_global_steps = None

        self._update_ticket = None
        self._background_loop = asyncio.new_event_loop()
        self._background_loop_ready = threading.Event()
        self._background_loop_thread = threading.Thread(
            target=self._run_background_loop,
            name="checkpoint-engine-manager",
            daemon=True,
        )
        self._background_loop_thread.start()
        if not self._background_loop_ready.wait(timeout=5):
            self.close()
            raise RuntimeError("Failed to start CheckpointEngineManager background event loop.")

    def _run_background_loop(self):
        asyncio.set_event_loop(self._background_loop)
        self._background_loop_ready.set()
        self._background_loop.run_forever()

    def close(self):
        """Stop and close the background event loop."""
        loop = getattr(self, "_background_loop", None)
        thread = getattr(self, "_background_loop_thread", None)
        if loop is None or thread is None:
            return

        if thread.is_alive():
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
        if not loop.is_closed():
            loop.close()

    def _group_init_kwargs(self, actor_world_size: int, rollout_world_size: int, metadata) -> tuple[dict, dict]:
        """The ``init_process_group`` arguments of both sides: the communication topology
        between all workers, under the fencing state of this build."""
        actor_wg_kwargs, rollout_kwargs = self.backend_cls.build_topology(
            actor_world_size, rollout_world_size, metadata
        )
        for kwargs, world_size, side in (
            (actor_wg_kwargs, actor_world_size, "actor_wg_kwargs"),
            (rollout_kwargs, rollout_world_size, "rollout_kwargs"),
        ):
            for name, values in kwargs.items():
                assert len(values) == world_size, f"{side}[{name}] must have length of {world_size}"
        actor_wg_kwargs["method"] = ["init_process_group"] * actor_world_size
        rollout_kwargs["method"] = ["init_process_group"] * rollout_world_size

        # Membership fencing: generation = manager conviction count + retry
        # epoch, so a membership change or a failed attempt builds under a
        # never-used name (each worker destroys its previous group on the
        # rename). An engine that rebuilds its peers every round takes no such
        # argument, so it is sent only to one that asks for it.
        fence = self._group_generation + self._retry_epoch
        if self._fault_tolerant and fence > 0 and self.backend_cls.needs_group_generation:
            actor_wg_kwargs["group_generation"] = [fence] * actor_world_size
            rollout_kwargs["group_generation"] = [fence] * rollout_world_size
        return actor_wg_kwargs, rollout_kwargs

    def build_process_group(self, rollout: RayWorkerGroup):
        """Build process group for actor worker group and rollout replicas.

        Blocking: for a caller without an event loop (the fail-fast weight update).
        """
        actor_wg = self.actor_wg
        # 1. prepare all workers
        metadata = ray.get(
            actor_wg.execute_checkpoint_engine(["prepare"] * actor_wg.world_size)
            + rollout.execute_checkpoint_engine(["prepare"] * rollout.world_size)
        )
        actor_wg_kwargs, rollout_kwargs = self._group_init_kwargs(actor_wg.world_size, rollout.world_size, metadata)
        # 2. init process group between all workers
        ray.get(
            actor_wg.execute_checkpoint_engine(**actor_wg_kwargs) + rollout.execute_checkpoint_engine(**rollout_kwargs)
        )

    async def build_process_group_async(self, rollout: RayWorkerGroup) -> None:
        """:meth:`build_process_group` for a caller that runs an event loop: the same two
        steps, with the Ray tasks of each awaited directly instead of waited for on a
        thread. A thread cannot be cancelled, so a bounded build on one would outlive its
        bound and keep waiting on the workers; an awaited task is simply cancelled."""
        actor_wg = self.actor_wg
        # 1. prepare all workers
        prepare_refs = actor_wg.execute_checkpoint_engine(
            ["prepare"] * actor_wg.world_size
        ) + rollout.execute_checkpoint_engine(["prepare"] * rollout.world_size)
        metadata = await asyncio.gather(*prepare_refs)
        actor_wg_kwargs, rollout_kwargs = self._group_init_kwargs(actor_wg.world_size, rollout.world_size, metadata)
        # 2. init process group between all workers
        init_refs = actor_wg.execute_checkpoint_engine(**actor_wg_kwargs) + rollout.execute_checkpoint_engine(
            **rollout_kwargs
        )
        await asyncio.gather(*init_refs)

    @property
    def _rollout_pool(self) -> RolloutPoolHandle | None:
        """The pool handle, or ``None`` when this manager keeps its own replica list.

        Read on every use: a manager built without ``__init__`` may receive its
        ``replicas`` list later.
        """
        return getattr(self, "_rollout", None)

    async def _pool_targets(self) -> RolloutPoolTargets | None:
        """The rollout-side actors to reach, or ``None`` when ``self.replicas`` is the source."""
        if self._rollout_pool is None:
            return None
        return await self._rollout_pool.weight_transfer_targets()

    def _requires_global_steps(self, pool_targets: RolloutPoolTargets | None) -> bool:
        """Whether the rollout side tells weight versions apart by ``global_steps`` in a shared KV cache."""
        if pool_targets is not None:
            return pool_targets.requires_global_steps
        return any(r.config.external_kv_cache_invalidation == "salt" for r in self.replicas)

    def add_replicas(self, replicas: list[RolloutReplica]):
        """Add rollout replicas to the manager for elastic scale up, will rebuild process group.

        Only for a manager that keeps its own replicas.

        Args:
            replicas: The list of rollout replicas to add.
        """
        if self._rollout_pool is not None:
            raise RuntimeError(
                "Cannot add replicas to a manager that works on a rollout pool: "
                "its replicas are owned by the LLMServerManager actor."
            )
        self.replicas.extend(replicas)

    def remove_replicas(self, replicas: list[RolloutReplica]):
        """Remove rollout replicas from the manager for elastic scale down, will rebuild process group.

        Only for a manager that keeps its own replicas.

        Args:
            replicas: The list of rollout replicas to remove.
        """
        if self._rollout_pool is not None:
            raise RuntimeError(
                "Cannot remove replicas from a manager that works on a rollout pool: "
                "its replicas are owned by the LLMServerManager actor."
            )
        replicas_set = set(replicas)
        self.replicas = [r for r in self.replicas if r not in replicas_set]

    @auto_await
    async def sleep_replicas(self):
        """Sleep all rollout replicas: free weight and kv_cache device memory."""
        if self._rollout_pool is not None:
            await self._rollout_pool.sleep()
            return
        await asyncio.gather(*[r.sleep() for r in self.replicas])

    @auto_await
    async def wake_up_replicas(self):
        """Resume all rollout replicas: recover kv_cache and weights device memory."""
        if self._rollout_pool is not None:
            await self._rollout_pool.wake_up()
            return
        await asyncio.gather(*[r.wake_up() for r in self.replicas])

    @auto_await
    async def abort_replicas(self, reject_request: bool = False):
        """Abort all in-flight requests on every replica.

        Args:
            reject_request: Fail requests arriving behind the closed gate instead of
                parking them, for replicas that will not resume generation soon.
        """
        if self._rollout_pool is not None:
            await self._rollout_pool.abort_all_requests(reject_request=reject_request)
            return
        await asyncio.gather(*[r.abort_all_requests(reject_request=reject_request) for r in self.replicas])

    @auto_await
    async def resume_generation_replicas(self):
        """Resume generation on all replicas after abort_all_requests."""
        if self._weights_dirty:
            raise RuntimeError(
                "rollout weights are mixed after a failed weight sync (last complete sync: global step "
                f"{self._applied_global_steps}); run update_weights again before resuming generation"
            )
        if self._rollout_pool is not None:
            await self._rollout_pool.resume_generation()
            return
        await asyncio.gather(*[r.resume_generation() for r in self.replicas])

    @auto_await
    async def release_kv_cache_replicas(self):
        """Release kv_cache of all rollout replicas before NCCL weight sync.

        Unlike sleep_replicas(), this only frees the kv_cache and leaves model
        weights untouched, so the NCCL transfer can write directly into the
        existing weight buffers.  Call resume_kv_cache_replicas() after sync.
        """
        if self._rollout_pool is not None:
            await self._rollout_pool.release_kv_cache()
            return
        await asyncio.gather(*[r.release_kv_cache() for r in self.replicas])

    @auto_await
    async def resume_kv_cache_replicas(self):
        """Restore kv_cache of all rollout replicas after NCCL weight sync.

        Counterpart to release_kv_cache_replicas().
        """
        if self._rollout_pool is not None:
            await self._rollout_pool.resume_kv_cache()
            return
        await asyncio.gather(*[r.resume_kv_cache() for r in self.replicas])

    @staticmethod
    def _merge_sync_metrics(results: list[Any]) -> dict[str, Any]:
        sync_metrics = {}
        for result in results:
            if isinstance(result, dict):
                sync_metrics.update(result)
        return sync_metrics

    @auto_await
    async def wait_for_weight_update(self):
        """Wait until the rollout replicas hold the weights of the last ``update_weights``.

        With a backend that publishes weights (``support_publish_weights=True``), ``update_weights`` returns
        once the trainer has published them, and the rollout commit finishes on the background loop. Trainers
        call this before anything that must see the new weights (validation) and before the training loop
        exits. For coupled backends the last update is already committed, so this returns at once.
        """
        if self._update_ticket is not None:
            await self._update_ticket.wait_committed()

    @auto_await
    async def update_weights(self, global_steps: int = None):
        """Update weights from actor worker group to rollout replicas.

        Args:
            global_steps: The global steps of the actor worker group.

        For a pool that runs rollout fault tolerance this is the wait-and-retry
        loop over member failures; otherwise the fail-fast pipeline. Which one
        is the pool's decision: the first update asks it
        (:meth:`_pool_runs_fault_tolerance`).
        """
        if self._fault_tolerant is None:
            self._fault_tolerant = await self._pool_runs_fault_tolerance()
        if not self._fault_tolerant:
            return await self._update_weights_pipeline(global_steps)
        return await self._update_weights_with_retry(global_steps)

    async def _pool_runs_fault_tolerance(self) -> bool:
        """Whether the pool runs rollout fault tolerance.

        Only a manager that works on a rollout pool can be fault tolerant: the
        pool's owner detects and rebuilds a failed replica, decides which replicas
        an update reaches, and tells rebuilt replicas when an update has installed
        their weights. A manager that keeps its own replica list has nobody to do
        either, so it does not ask. Nor does the naive backend, which updates
        colocated replicas in process and never involves the pool."""
        if self._rollout_pool is None or self.backend == "naive":
            return False
        return await self._rollout_pool.runs_fault_tolerance()

    async def _update_weights_with_retry(self, global_steps: int = None):
        """Fatal gate, then bounded attempts with the replicas the pool can
        offer; an empty offer waits for recovery (nobody to sync to, so the
        loop must not burn the attempt budget on doomed empty-group builds).
        After a failure, hold for the detection grace window only and attempt
        again with whatever the pool offers then (a fenced-out replica
        rejoins at a following update)."""
        attempts = 0
        while True:
            pool_targets = await self._sync_entry_targets()
            self._gate_on_fatal()
            pool_targets = await self._wait_for_syncable_replicas(pool_targets)
            try:
                return await self._update_weights_pipeline(global_steps, pool_targets)
            except WeightSyncWedgedError:
                raise
            except Exception as exc:
                # Drop the abandoned ticket (it never resolves) and rename
                # the next attempt's group: a failed attempt must not be
                # retried on its own communicator.
                self._update_ticket = None
                self._retry_epoch += 1
                attempts += 1
                if attempts >= _MAX_SYNC_ATTEMPTS:
                    raise RuntimeError(f"weight sync failed after {attempts} attempts (last: {exc})") from exc
                logger.warning(
                    "weight sync attempt %d/%d failed (%s: %s) — retrying after the detection grace window",
                    attempts,
                    _MAX_SYNC_ATTEMPTS,
                    type(exc).__name__,
                    exc,
                )
                await self._wait_for_detection()

    async def _sync_entry_targets(self) -> RolloutPoolTargets:
        """Ask the pool for the replicas this update has to reach, and adopt
        the fencing state reported with them.

        Under fault tolerance the pool answers after one fresh detection
        round, so a replica that died since the last poll is left out here.
        The targets and the fencing generation come from the same answer, so
        they describe the same set of replicas."""
        targets = await self._rollout_pool.weight_transfer_targets()
        self._group_generation = targets.group_generation
        self._fatal_error = targets.fatal_error
        return targets

    def _gate_on_fatal(self) -> None:
        if self._fatal_error is not None:
            raise RuntimeError(f"rollout fault tolerance is in a fatal state: {self._fatal_error}")

    async def _wait_for_detection(self) -> None:
        """Hold off the retry for the fault-detection grace window. The next
        attempt asks the pool again, which runs a fresh detection round, so
        the surviving replicas sync without waiting for any rebuild to
        settle."""
        await asyncio.sleep(_PROBE_GRACE_S)

    async def _wait_for_syncable_replicas(self, pool_targets: RolloutPoolTargets) -> RolloutPoolTargets:
        """Hold while no replica can receive the update (every replica is
        mid-recovery or fenced out): with nobody to sync to, a fast retry
        would only burn the attempt budget on doomed empty-group builds and
        fail the step before recovery lands. Terminal states: the fatal flag
        (all replicas DEAD) and the overall recovery-wait bound. Waits here
        are not sync attempts."""
        if pool_targets.worker_handles:
            return pool_targets
        logger.warning("no rollout replica can receive the weight update — waiting for recovery")
        deadline = time.monotonic() + _RECOVERY_WAIT_TIMEOUT_S
        while True:
            self._gate_on_fatal()
            if time.monotonic() >= deadline:
                raise RuntimeError(f"no rollout replica became available within {_RECOVERY_WAIT_TIMEOUT_S:.0f}s")
            await asyncio.sleep(_EMPTY_MEMBERSHIP_POLL_S)
            pool_targets = await self._sync_entry_targets()
            if pool_targets.worker_handles:
                return pool_targets

    async def _update_weights_pipeline(self, global_steps: int = None, pool_targets: RolloutPoolTargets | None = None):
        """Run one weight update. ``pool_targets`` are the rollout-side actors
        of a pool, when the caller already asked the pool for them; otherwise
        they are looked up here."""
        # 0. update weights for sync training with colocated actor and rollout
        if self.backend == "naive":
            await asyncio.gather(*self.actor_wg.update_weights(global_steps=global_steps, mode=self.backend))
            return {}

        if getattr(getattr(self, "backend_cls", None), "is_vllm_native", False):
            # Without targets keep the pre-pool call shape, so an override with the older
            # signature still works (as with submit_update below).
            if pool_targets is None:
                return await self._update_weights_vllm_native(global_steps=global_steps)
            return await self._update_weights_vllm_native(global_steps=global_steps, pool_targets=pool_targets)

        # Wait previous update to be committed
        if self._update_ticket is not None:
            await self._update_ticket.wait_committed()

        if self.backend == "sharded_p2p":
            pool_targets = await self._pool_targets()
            if pool_targets is None:
                pool_targets = collect_rollout_pool_targets(self.replicas)
            if pool_targets.supports_direct_sharded_p2p:
                return await self._update_weights_direct_sharded_p2p(
                    global_steps=global_steps,
                    pool_targets=pool_targets,
                )

        if pool_targets is None:
            # Keeps the pre-pool call shape, so overrides and doubles of submit_update(global_steps) still work.
            self._update_ticket = await self.submit_update(global_steps=global_steps)
        else:
            self._update_ticket = await self.submit_update(global_steps=global_steps, pool_targets=pool_targets)
        if self.backend_cls.support_publish_weights:
            published = await self._update_ticket.wait_published()
            return self._merge_sync_metrics(published)
        else:
            return await self._update_ticket.wait_committed()

    async def _update_weights_vllm_native(
        self, global_steps: int | None, pool_targets: RolloutPoolTargets | None = None
    ) -> dict[str, Any]:
        """Drive vLLM's native WeightTransferEngine directly from trainer to vLLM servers."""
        if pool_targets is None:
            pool_targets = await self._pool_targets()
        if global_steps is None and self._requires_global_steps(pool_targets):
            raise ValueError("external_kv_cache_invalidation='salt' requires global_steps on every weight update")
        if pool_targets is None:
            pool_targets = collect_rollout_pool_targets(self.replicas)
        if not pool_targets.server_handles:
            return {}

        is_colocated = bool(getattr(self.backend_cls, "is_colocated", False))
        if is_colocated:
            await pool_targets.wake_up(tags=["weights"])
        else:
            await self.abort_replicas()
            await self.release_kv_cache_replicas()

        n = self.actor_wg.world_size
        await asyncio.gather(
            *self.actor_wg.execute_checkpoint_engine(
                ["configure_targets"] * n,
                server_handles=[pool_targets.server_handles] * n,
                replica_world_sizes=[pool_targets.replica_world_sizes] * n,
            )
        )
        results = await asyncio.gather(*self.actor_wg.update_weights(global_steps=global_steps, mode=self.backend))
        await asyncio.gather(*self.actor_wg.execute_checkpoint_engine(["finalize"] * n))

        await pool_targets.clear_kv_cache()
        if global_steps is not None:
            await pool_targets.set_global_steps(global_steps)

        if is_colocated:
            await pool_targets.wake_up(tags=["kv_cache"])
        else:
            await self.resume_kv_cache_replicas()
            await self.resume_generation_replicas()
        return self._merge_sync_metrics(results)

    def _is_colocated_rollout(self) -> bool:
        """Whether this manager targets colocated/hybrid replicas sharing GPUs with the trainer."""
        if self._rollout_pool is not None:
            return self._rollout_pool.name == "hybrid"
        return bool(self.replicas) and all(
            getattr(r, "rollout_mode", None) in (RolloutMode.HYBRID, RolloutMode.COLOCATED) for r in self.replicas
        )

    async def _update_weights_direct_sharded_p2p(
        self,
        global_steps: int | None = None,
        pool_targets: RolloutPoolTargets | None = None,
    ) -> dict[str, Any]:
        """Direct server-driven ShardedP2P sync (shared by colocated and standalone, zero CEWorkers)."""
        from verl.checkpoint_engine.sharded_p2p_checkpoint_engine import ShardedP2PWorkerMeta

        if pool_targets is None:
            pool_targets = await self._pool_targets()
            if pool_targets is None:
                pool_targets = collect_rollout_pool_targets(self.replicas)

        if global_steps is None and self._requires_global_steps(pool_targets):
            raise ValueError("external_kv_cache_invalidation='salt' requires global_steps on every weight update")

        if not pool_targets.server_handles:
            return {}

        is_colocated = self._is_colocated_rollout()
        n_trainers = self.actor_wg.world_size
        bucket_size = int(self.config.update_weights_bucket_megabytes) << 20
        wire_engine_kwargs = dict((self.config.engine_kwargs or {}).get("sharded_p2p", {}) or {})
        wire_engine_kwargs.setdefault("ephemeral_buffers", is_colocated)

        # Step 0: Quiesce generation (standalone) and prepare weight / KV memory state.
        if is_colocated:
            if pool_targets.wake_server_handles:
                await pool_targets.resume_weights()
        else:
            await self.abort_replicas()
            await self.release_kv_cache_replicas()

        prepare_started = False
        finalized = False
        try:
            prepare_started = True
            # Step 1: Prepare trainers and all model-owning rollout workers concurrently.
            trainer_metas_coro = asyncio.gather(*self.actor_wg.execute_checkpoint_engine(["prepare"] * n_trainers))
            rollout_wire_coro = pool_targets.sharded_p2p_rpc(
                "prepare",
                {"bucket_size": bucket_size, "engine_kwargs": wire_engine_kwargs},
            )
            trainer_metas, per_server_wire = await asyncio.gather(trainer_metas_coro, rollout_wire_coro)

            rollout_metas: list[ShardedP2PWorkerMeta] = []
            for idx, (server_items, expected_ws) in enumerate(
                zip(per_server_wire, pool_targets.replica_world_sizes, strict=True)
            ):
                if not isinstance(server_items, list) or len(server_items) != expected_ws:
                    got = len(server_items) if isinstance(server_items, list) else type(server_items).__name__
                    raise RuntimeError(
                        f"sharded_p2p direct: server {idx} sharded_p2p_rpc('prepare') returned {got} "
                        f"workers, expected replica_world_size={expected_ws}"
                    )
                for item in server_items:
                    rollout_metas.append(ShardedP2PWorkerMeta.from_wire_dict(item))

            all_metas = list(trainer_metas) + rollout_metas
            seen_peer_ids: set[str] = set()
            for meta in all_metas:
                if meta.peer_id in seen_peer_ids:
                    raise RuntimeError(
                        f"sharded_p2p direct: duplicate peer_id {meta.peer_id!r} detected across "
                        f"{len(all_metas)} prepared workers"
                    )
                seen_peer_ids.add(meta.peer_id)

            # Step 2: Build trainer <-> rollout P2P topology and self-addressed peer_id -> rank map.
            actor_kwargs, rollout_kwargs = self.backend_cls.build_topology(n_trainers, len(rollout_metas), all_metas)
            peer_rank_map = {
                meta.peer_id: int(rank) for meta, rank in zip(rollout_metas, rollout_kwargs["rank"], strict=True)
            }
            init_payload = {
                "world_size": int(rollout_kwargs["world_size"][0]),
                "num_trainers": int(rollout_kwargs["num_trainers"][0]),
                "peer_metas": [m.to_wire_dict() for m in rollout_kwargs["peers"][0]],
                "peer_rank_map": peer_rank_map,
            }

            # Step 3: Connect peers on trainers and rollout workers concurrently.
            actor_init_kwargs = dict(actor_kwargs)
            actor_init_kwargs["method"] = ["init_process_group"] * n_trainers
            await asyncio.gather(
                *self.actor_wg.execute_checkpoint_engine(**actor_init_kwargs),
                pool_targets.sharded_p2p_rpc("init", init_payload),
            )

            # Step 4: Stream weights directly into rollout workers.
            # When global_steps is omitted, assign a shared monotonic sync ID so trainers and newly
            # joined rollout pools agree on the hello sync ID instead of diverging on per-process counters.
            if global_steps is not None:
                sync_step = int(global_steps)
                self._direct_sync_step = max(getattr(self, "_direct_sync_step", 0), sync_step)
            else:
                self._direct_sync_step = getattr(self, "_direct_sync_step", 0) + 1
                sync_step = self._direct_sync_step

            trainer_refs = self.actor_wg.update_weights(global_steps=sync_step, mode=self.backend)

            async def _run_trainers() -> list[Any]:
                return list(await asyncio.gather(*trainer_refs))

            trainer_task = asyncio.create_task(_run_trainers())
            rollout_task = asyncio.create_task(pool_targets.sharded_p2p_rpc("apply", {"global_steps": sync_step}))
            pending: set[asyncio.Task[Any]] = {trainer_task, rollout_task}
            try:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_EXCEPTION)
                first_exc: BaseException | None = None
                for task in done:
                    exc = asyncio.CancelledError() if task.cancelled() else task.exception()
                    if exc is not None and first_exc is None:
                        first_exc = exc
                if first_exc is not None:
                    raise first_exc
                trainer_results = trainer_task.result()
            except BaseException:
                for task in pending:
                    task.cancel()
                if trainer_task in pending:
                    for ref in trainer_refs:
                        if isinstance(ref, ray.ObjectRef):
                            try:
                                ray.cancel(ref, force=False)
                            except Exception:  # noqa: BLE001
                                pass
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                raise

            # Step 5: Finalize trainers before receivers (so ephemeral receiver buffers are only freed
            # after senders finish), restore KV cache, invalidate prefix caches, and record global_steps.
            await asyncio.gather(*self.actor_wg.execute_checkpoint_engine(["finalize"] * n_trainers))
            await pool_targets.sharded_p2p_rpc("finalize", {})
            finalized = True
        finally:
            if prepare_started and not finalized:
                # Best-effort cleanup of ephemeral staging buffers on partial failure; bounded timeout
                # avoids blocking error propagation if a peer worker is stuck mid-transfer.
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*self.actor_wg.execute_checkpoint_engine(["finalize"] * n_trainers)),
                        timeout=15.0,
                    )
                except Exception as cleanup_exc:  # noqa: BLE001
                    logger.warning("sharded_p2p direct: trainer finalize cleanup after failure failed: %s", cleanup_exc)
                try:
                    await asyncio.wait_for(pool_targets.sharded_p2p_rpc("finalize", {}), timeout=15.0)
                except Exception as cleanup_exc:  # noqa: BLE001
                    logger.warning("sharded_p2p direct: rollout finalize cleanup after failure failed: %s", cleanup_exc)

        if is_colocated:
            await pool_targets.resume_kv_cache()
        else:
            await self.resume_kv_cache_replicas()

        await pool_targets.clear_kv_cache()
        if global_steps is not None:
            await pool_targets.set_global_steps(global_steps)

        if not is_colocated:
            await self.resume_generation_replicas()

        return self._merge_sync_metrics(list(trainer_results))

    async def submit_update(
        self,
        global_steps: int | None,
        rollout_quiesced: bool = False,
        pool_targets: RolloutPoolTargets | None = None,
    ) -> WeightUpdateTicket:
        if pool_targets is None:
            pool_targets = await self._pool_targets()
        # Salted external KV caches tell weights apart only by global_steps, and the shared KV store
        # is no longer wiped, so a weight change without a new version would serve stale KV.
        if global_steps is None and self._requires_global_steps(pool_targets):
            raise ValueError("external_kv_cache_invalidation='salt' requires global_steps on every weight update")

        # 1. create a temporay worker group for all replicas
        if pool_targets is not None:
            workers = list(pool_targets.worker_handles)
        else:
            workers = []
            for replica in self.replicas:
                workers.extend(replica.workers)
        # An empty set must fail here with a clear error: an empty worker list would surface
        # as an opaque single-controller TypeError.
        if not workers:
            raise RuntimeError("no rollout replica is available for the weight update")
        rollout = RayWorkerGroup(worker_handles=workers, ray_cls_with_init=RayClassWithInitArgs(cls=_worker_cls))

        # 2. prepare for the transfer (quiesce + process-group build + rollout
        # layout fetch), bounded under fault tolerance (see _prepare_sync_bounded).
        if self._fault_tolerant:
            await self._prepare_sync_bounded(rollout)
        else:
            if not self.backend_cls.support_publish_weights:
                # Coupled transports allocate receive buffers and start collectives in
                # build_process_group(), so preserve the original ordering: quiesce
                # rollout and release its KV cache before either of those operations.
                await self._quiesce_replicas()
            self.build_process_group(rollout)
            rollout.fetch_rollout_layout()

        # 3. trainer publish weights
        trainer_published = self.actor_wg.update_weights(global_steps=global_steps, mode=self.backend)

        # 4. rollout consume weights
        rollout_committed = asyncio.run_coroutine_threadsafe(
            self._commit_update(
                rollout=rollout,
                trainer_published=trainer_published,
                global_steps=global_steps,
            ),
            self._background_loop,
        )
        return WeightUpdateTicket(
            version=global_steps,
            trainer_published=trainer_published,
            rollout_committed=rollout_committed,
        )

    async def _quiesce_replicas(self) -> None:
        """Abort the rollout's requests and release its KV cache. Under fault
        tolerance the pool leaves out the replicas an update cannot use, and
        a failure on a replica that is reached fails the call, as it does without
        fault tolerance."""
        await self.abort_replicas()
        await self.release_kv_cache_replicas()

    @staticmethod
    def _wedged_sync_error(phase: str, timeout_s: float, cause: str) -> WeightSyncWedgedError:
        """Log and build the fail-closed error for a preparation-phase
        overrun (see :meth:`_prepare_sync_bounded`)."""
        logger.error(
            "%s stalled for over %.0fs — %s; failing closed (restart the job from a checkpoint)",
            phase,
            timeout_s,
            cause,
        )
        return WeightSyncWedgedError(
            f"{phase} stalled for over {timeout_s:.0f}s: {cause}; failing closed — restart the job from a checkpoint"
        )

    async def _quiesce_replicas_bounded(self) -> None:
        """Fault tolerance only: quiesce under the preparation bound."""
        try:
            await asyncio.wait_for(self._quiesce_replicas(), timeout=_SYNC_PREPARE_TIMEOUT_S)
        except asyncio.TimeoutError as exc:
            raise self._wedged_sync_error(
                "weight-sync replica quiesce",
                _SYNC_PREPARE_TIMEOUT_S,
                "a replica did not answer the abort-and-pause calls in time (typically an engine that is alive "
                "but stuck)",
            ) from exc

    async def _prepare_sync_bounded(self, rollout: RayWorkerGroup) -> None:
        """Fault tolerance only: quiesce under the preparation bound, then the
        group build under ``_GROUP_BUILD_TIMEOUT_S`` (600s, covering common backend
        collective timeouts). Overtime raises :class:`WeightSyncWedgedError`, which
        the retry loop does not retry: the manager cannot un-wedge a worker. The
        build's Ray tasks are awaited directly, so a build that overruns its bound
        leaves no thread waiting on the workers."""
        if not self.backend_cls.support_publish_weights:
            await self._quiesce_replicas_bounded()
        try:
            await asyncio.wait_for(self.build_process_group_async(rollout), timeout=_GROUP_BUILD_TIMEOUT_S)
        except asyncio.TimeoutError as exc:
            raise self._wedged_sync_error(
                "weight-sync group build",
                _GROUP_BUILD_TIMEOUT_S,
                "a sync worker is wedged inside a previous failed transfer (its collective is blocked on a dead peer)",
            ) from exc
        layout_fn = getattr(rollout, "fetch_rollout_layout_async", None)
        sync_layout_fn = getattr(rollout, "fetch_rollout_layout", None)
        if layout_fn is not None or sync_layout_fn is not None:
            try:
                if layout_fn is not None:
                    await asyncio.wait_for(asyncio.gather(*layout_fn()), timeout=_SYNC_PREPARE_TIMEOUT_S)
                else:
                    await asyncio.wait_for(asyncio.to_thread(sync_layout_fn), timeout=_SYNC_PREPARE_TIMEOUT_S)
            except asyncio.TimeoutError as exc:
                raise self._wedged_sync_error(
                    "weight-sync rollout layout fetch",
                    _SYNC_PREPARE_TIMEOUT_S,
                    "a rollout worker did not answer fetch_rollout_layout in time",
                ) from exc

    async def _commit_update(
        self,
        rollout: RayWorkerGroup,
        trainer_published: list[ray.ObjectRef],
        global_steps: int | None,
    ):
        """Install a published weight version on rollout workers."""
        if self.backend_cls.support_publish_weights:
            if self._fault_tolerant:
                await self._quiesce_replicas_bounded()
            else:
                await self._quiesce_replicas()

        rollout_committed = rollout.update_weights(global_steps=global_steps)
        if not self._fault_tolerant:
            return await self._commit_strict(rollout, trainer_published, rollout_committed, global_steps)
        return await self._commit_fault_tolerant(rollout, trainer_published, rollout_committed, global_steps)

    async def _commit_strict(
        self,
        rollout: RayWorkerGroup,
        trainer_published: list[ray.ObjectRef],
        rollout_committed: list,
        global_steps: int | None,
    ):
        results = await asyncio.gather(*trainer_published, *rollout_committed)

        await asyncio.gather(
            *self.actor_wg.execute_checkpoint_engine(["finalize"] * self.actor_wg.world_size),
            *rollout.execute_checkpoint_engine(["finalize"] * rollout.world_size),
        )

        await self.resume_kv_cache_replicas()
        await self.resume_generation_replicas()
        return self._merge_sync_metrics(results[: self.actor_wg.world_size])

    async def _commit_fault_tolerant(
        self,
        rollout: RayWorkerGroup,
        trainer_published: list[ray.ObjectRef],
        rollout_committed: list,
        global_steps: int | None,
    ):
        """All-or-nothing commit: the transfer completes within the bounded
        abort or the attempt fails and the wait-retry loop owns the follow-up
        under a fresh fenced name. The version stamp moves only on a complete
        transfer, so a failed attempt leaves every replica serving its last
        installed version (and keeps the weights marked dirty)."""
        self._weights_dirty = True
        futures = [asyncio.ensure_future(ref) for ref in (*trainer_published, *rollout_committed)]
        try:
            results = await self._await_commit(futures, published=len(trainer_published))
        except Exception as exc:
            # A worker raised or stalled (a dead peer's collective holds the
            # survivors), or a target replica was convicted meanwhile: fail the
            # attempt — the retry renames the group and each worker destroys its
            # previous group on the rename. The siblings stop being awaited here.
            if isinstance(exc, _SyncMemberConvicted):
                raise RuntimeError(f"weight sync commit abandoned: {exc}") from exc
            raise RuntimeError(
                f"weight sync commit failed or stalled within {_BOUNDED_ABORT_S}s ({type(exc).__name__}: {exc})"
            ) from exc
        self._weights_dirty = False
        self._applied_global_steps = global_steps

        finalize_refs = self.actor_wg.execute_checkpoint_engine(
            ["finalize"] * self.actor_wg.world_size
        ) + rollout.execute_checkpoint_engine(["finalize"] * rollout.world_size)
        try:
            # The weights are installed on every worker by now (the commit gathered all of
            # them), so a finalize that fails or stalls does not fail the update. The
            # failure is reported, not dropped.
            finalized = await asyncio.wait_for(
                asyncio.gather(*finalize_refs, return_exceptions=True), timeout=_FINALIZE_TIMEOUT_S
            )
        except asyncio.TimeoutError:
            # A stuck worker's finalize queues behind its blocked collective;
            # the straggler is the manager's polling business.
            logger.warning("engine finalize did not finish within 30s (stuck worker assumed); continuing")
        else:
            for result in finalized:
                if isinstance(result, BaseException):
                    logger.warning("a weight-sync worker raised in finalize: %s", result)

        try:
            await asyncio.wait_for(
                self._resume_replicas(),
                timeout=_SYNC_PREPARE_TIMEOUT_S,
            )
        except asyncio.TimeoutError as exc:
            raise self._wedged_sync_error(
                "weight-sync replica resume",
                _SYNC_PREPARE_TIMEOUT_S,
                "a replica did not answer cache wake-up or generation resume in time",
            ) from exc
        self._rollout_pool.notify_weight_sync_succeeded(global_steps)
        return self._merge_sync_metrics(results[: len(trainer_published)])

    async def _await_commit(self, futures: list, published: int) -> list:
        """Gather a fault-tolerant commit within ``_BOUNDED_ABORT_S``, failing at the first
        worker that raises.

        Once every trainer worker has published (the first ``published`` futures), a target
        replica that the pool convicts meanwhile ends the wait at once: the replica's rollout
        worker is left waiting on its dead engine and never answers, and waiting for it holds
        the attempt, and through it the replica's own restart, until the bound. Before the
        publish is complete the wait is left alone: with a coupled transport the survivors are
        inside a collective with the dead member, and a retry issued now would only queue its
        group build behind that. The pool is asked through a request of its own, which is read
        on a later pass: a slow answer holds up neither the commit nor the bound."""
        deadline = time.monotonic() + _BOUNDED_ABORT_S
        convicted = None  # the pool's answer in flight to "was a replica of this sync convicted?"
        try:
            while True:
                done, _ = await asyncio.wait(
                    futures,
                    timeout=min(CONVICTED_MEMBER_POLL_S, max(0.0, deadline - time.monotonic())),
                    return_when=asyncio.FIRST_EXCEPTION,
                )
                for future in done:
                    if future.exception() is not None:
                        raise future.exception()
                if len(done) == len(futures):
                    return [future.result() for future in futures]
                if time.monotonic() >= deadline:
                    raise asyncio.TimeoutError
                if not all(future.done() for future in futures[:published]):
                    continue
                if convicted is None:
                    convicted = asyncio.ensure_future(self._rollout_pool.issued_member_convicted())
                elif convicted.done():
                    answered, convicted = convicted.result(), None
                    if answered:
                        raise _SyncMemberConvicted("a target replica was convicted while the sync was in flight")
        finally:
            # Nothing keeps waiting on the workers, or on the pool, once this wait has ended.
            for future in futures:
                future.cancel()
            if convicted is not None:
                convicted.cancel()

    async def _resume_replicas(self) -> None:
        await self.resume_kv_cache_replicas()
        await self.resume_generation_replicas()


async def split_weight_chunks(
    weights: Generator[tuple[str, torch.Tensor], None, None], bucket_size: int, meta_only: bool = False
) -> AsyncGenerator[tuple[TensorMeta, torch.Tensor | None], None]:
    """Split the weight into chunks.

    Args:
        weights: The weights generator.
        bucket_size: Max bucket size in bytes.

    Yields:
        A tuple of the weight chunk metadata and the buffer.
    """
    async for name, weight in ensure_async_iterator(weights):
        buffer = weight.view(-1).view(torch.uint8)
        chunk_offset = 0
        while chunk_offset < weight.nbytes:
            chunk_size = min(bucket_size, weight.nbytes - chunk_offset)
            tensor_meta = TensorMeta(
                name=name,
                shape=weight.shape,
                dtype=weight.dtype,
                chunk_offset=chunk_offset,
                chunk_size=chunk_size,
                offset=None,
            )
            yield (tensor_meta, None if meta_only else buffer[chunk_offset : chunk_offset + chunk_size])
            chunk_offset += chunk_size


async def merge_weight_chunks(
    chunks: Generator[tuple[TensorMeta, torch.Tensor], None, None], bucket_size: int
) -> AsyncGenerator[tuple[str, torch.Tensor], None]:
    """Merge the weight chunks into the original weight.

    Args:
        chunks: The chunks generator.
        bucket_size: Max bucket size in bytes.

    Yields:
        A tuple of the name of the weight tensor and the tensor itself.
    """
    merge_name, merge_weight, merge_buffer, merge_offset = None, None, None, 0
    async for tensor_meta, chunk in chunks:
        assert chunk.dtype == torch.uint8, f"Chunk dtype must be uint8, but got {chunk.dtype}"
        nbytes = tensor_meta.shape.numel() * tensor_meta.dtype.itemsize

        # weight is small enough to fit in one bucket
        if nbytes <= bucket_size:
            assert merge_weight is None, f"Weight must be None, but got {merge_name}"
            name, weight = tensor_meta.name, chunk.view(tensor_meta.dtype).view(tensor_meta.shape)
            yield (name, weight)
            continue

        if merge_weight is None:
            assert tensor_meta.chunk_offset == 0, f"Chunk offset must be 0, but got {tensor_meta}"
            merge_name, merge_weight = (
                tensor_meta.name,
                torch.empty(tensor_meta.shape, dtype=tensor_meta.dtype, device=chunk.device),
            )
            merge_buffer = merge_weight.view(-1).view(torch.uint8)
            merge_offset = 0

        assert tensor_meta.name == merge_name
        assert merge_offset == tensor_meta.chunk_offset
        merge_buffer[tensor_meta.chunk_offset : tensor_meta.chunk_offset + tensor_meta.chunk_size] = chunk
        merge_offset += tensor_meta.chunk_size
        if tensor_meta.chunk_offset + tensor_meta.chunk_size == nbytes:
            yield (merge_name, merge_weight)
            merge_name, merge_weight, merge_buffer, merge_offset = None, None, None, 0
