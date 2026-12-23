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
from verl.workers.rollout.replica import RolloutPoolTargets, collect_rollout_pool_targets

logger = logging.getLogger(__name__)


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

    # Delta snapshots advance while exporting. A failed update requires a full
    # seed on every trainer rank before those snapshots can be used again.
    uses_delta_snapshots = False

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

    def set_rollout_layout(self, layout) -> None:  # noqa: B027
        """Receive this worker's :class:`~verl.workers.rollout.base.RolloutLayout` (or ``None``)."""

    def reset_delta_state(self) -> None:  # noqa: B027
        """Discard incremental baselines before retrying a failed weight update.

        Called on every trainer worker after the previous transfer has settled.
        Incremental backends must make the next send cover all weights, since a
        failed attempt may have advanced snapshots and partially updated rollout.
        Full-weight backends need no additional action.
        """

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
        # set while a sync is writing rollout weights; a failed sync leaves it set, so generation stays
        # blocked until a later sync completes. It lives in this manager, so a replica resumed through
        # another handle (fully_async rollouter rebalance) bypasses it; move it onto the server actors
        # if those paths need it
        self._weights_dirty = False
        self._applied_global_steps = None
        self._delta_transfer_cancelled = False
        self._delta_cleanup_failed = False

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

    def build_process_group(self, rollout: RayWorkerGroup):
        """Build process group for actor worker group and rollout replicas."""
        actor_wg = self.actor_wg

        # 1. prepare all workers
        metadata = ray.get(
            actor_wg.execute_checkpoint_engine(["prepare"] * actor_wg.world_size)
            + rollout.execute_checkpoint_engine(["prepare"] * rollout.world_size)
        )

        # 2. build communication topology between all workers
        actor_wg_kwargs, rollout_kwargs = self.backend_cls.build_topology(
            actor_wg.world_size, rollout.world_size, metadata
        )
        for k, v in actor_wg_kwargs.items():
            assert len(v) == actor_wg.world_size, f"actor_wg_kwargs[{k}] must have length of {actor_wg.world_size}"
        for k, v in rollout_kwargs.items():
            assert len(v) == rollout.world_size, f"rollout_kwargs[{k}] must have length of {rollout.world_size}"

        actor_wg_kwargs["method"] = ["init_process_group"] * actor_wg.world_size
        rollout_kwargs["method"] = ["init_process_group"] * rollout.world_size

        # 3. init process group between all workers
        ray.get(
            actor_wg.execute_checkpoint_engine(**actor_wg_kwargs) + rollout.execute_checkpoint_engine(**rollout_kwargs)
        )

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

    async def _wait_for_transfer(self, *updates) -> list[Any]:
        if not getattr(self.backend_cls, "uses_delta_snapshots", False):
            return await asyncio.gather(*updates)
        # Settlement permits retry, but a metadata reader has no timeout and may
        # never get an abort (e.g. a trainer dies before entering send_weights).
        failed = asyncio.Event()
        first_error: BaseException | None = None
        deadline: float | None = None
        loop = asyncio.get_running_loop()

        def observe(task):
            nonlocal first_error, deadline
            error = asyncio.CancelledError() if task.cancelled() else task.exception()
            if isinstance(error, asyncio.CancelledError):
                self._delta_transfer_cancelled = True
            if error is not None and first_error is None:
                first_error = error
                deadline = loop.time() + self.config.delta_settle_timeout_s
                logger.error(
                    "Delta transfer call failed; allowing up to %s seconds for peers to settle.",
                    self.config.delta_settle_timeout_s,
                    exc_info=(type(error), error, error.__traceback__),
                )
                failed.set()

        tasks = [asyncio.ensure_future(update) for update in updates]
        for task in tasks:
            task.add_done_callback(observe)
        settled = asyncio.gather(*tasks, return_exceptions=True)
        failure_signal = asyncio.create_task(failed.wait())
        try:
            await asyncio.wait([settled, failure_signal], return_when=asyncio.FIRST_COMPLETED)
            if not settled.done():
                assert deadline is not None
                done, _ = await asyncio.wait([settled], timeout=max(0, deadline - loop.time()))
                if not done:
                    self._delta_transfer_cancelled = True
                    logger.error("Delta transfer peers did not settle; recreate the workers and checkpoint manager.")
            if first_error is not None:
                raise first_error
            return settled.result()
        except asyncio.CancelledError:
            # Cancelling the local wait does not stop a remote Ray worker.
            self._delta_transfer_cancelled = True
            raise
        finally:
            failure_signal.cancel()
            if not settled.done():
                # Release local waiters only; remote work may still be running.
                # Do not await cancellation of a task that may itself be stuck.
                settled.cancel()
                settled.add_done_callback(lambda result: None if result.cancelled() else result.exception())

    async def _reset_delta_state_on_retry(self):
        if not getattr(self.backend_cls, "uses_delta_snapshots", False):
            return
        if self._delta_transfer_cancelled:
            raise RuntimeError(
                "A delta weight update was cancelled or did not settle while remote workers could still be active. "
                "Recreate the workers and checkpoint manager before syncing again."
            )
        if self._delta_cleanup_failed:
            raise RuntimeError(
                "Delta transfer cleanup failed. Recreate the workers and checkpoint manager before syncing again."
            )
        if self._weights_dirty:
            await self._wait_for_transfer(
                *self.actor_wg.execute_checkpoint_engine(["reset_delta_state"] * self.actor_wg.world_size)
            )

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
        """
        # 0. update weights for sync training with colocated actor and rollout
        # No global_steps check here: the only caller without one wakes replicas back up on unchanged
        # weights, so the current salt still matches what the external KV store holds.
        if self.backend == "naive":
            await asyncio.gather(*self.actor_wg.update_weights(global_steps=global_steps, mode=self.backend))
            return {}

        if getattr(getattr(self, "backend_cls", None), "is_vllm_native", False):
            return await self._update_weights_vllm_native(global_steps=global_steps)

        # Wait previous update to be committed
        if self._update_ticket is not None:
            await self._update_ticket.wait_committed()

        self._update_ticket = await self.submit_update(global_steps=global_steps)
        if self.backend_cls.support_publish_weights:
            published = await self._update_ticket.wait_published()
            return self._merge_sync_metrics(published)
        else:
            try:
                return await self._update_ticket.wait_committed()
            except Exception:
                # raised to this caller already, so a retry must not raise it again from the wait above
                self._update_ticket = None
                raise

    async def _update_weights_vllm_native(self, global_steps: int | None = None) -> dict[str, Any]:
        """Drive vLLM's native WeightTransferEngine directly from trainer to vLLM servers."""
        pool_targets = await self._pool_targets()
        if global_steps is None and self._requires_global_steps(pool_targets):
            raise ValueError("external_kv_cache_invalidation='salt' requires global_steps on every weight update")
        if pool_targets is None:
            pool_targets = collect_rollout_pool_targets(self.replicas)
        server_handles = pool_targets.server_handles
        replica_world_sizes = pool_targets.replica_world_sizes
        wake_servers = pool_targets.wake_server_handles
        if not server_handles:
            return {}

        is_colocated = bool(getattr(self.backend_cls, "is_colocated", False))
        if is_colocated:
            if wake_servers:
                await asyncio.gather(*[h.wake_up.remote(tags=["weights"]) for h in wake_servers])
        else:
            await self.abort_replicas()
            await self.release_kv_cache_replicas()

        await self._reset_delta_state_on_retry()
        n = self.actor_wg.world_size
        await asyncio.gather(
            *self.actor_wg.execute_checkpoint_engine(
                ["configure_targets"] * n,
                server_handles=[server_handles] * n,
                replica_world_sizes=[replica_world_sizes] * n,
            )
        )
        self._weights_dirty = True
        results = await self._wait_for_transfer(
            *self.actor_wg.update_weights(global_steps=global_steps, mode=self.backend)
        )
        await asyncio.gather(*self.actor_wg.execute_checkpoint_engine(["finalize"] * n))

        await asyncio.gather(*[h.clear_kv_cache.remote() for h in server_handles])
        if global_steps is not None:
            await asyncio.gather(*[h.set_global_steps.remote(global_steps) for h in server_handles])

        self._weights_dirty = False
        self._applied_global_steps = global_steps
        if is_colocated:
            if wake_servers:
                await asyncio.gather(*[h.wake_up.remote(tags=["kv_cache"]) for h in wake_servers])
        else:
            await self.resume_kv_cache_replicas()
            await self.resume_generation_replicas()
        return self._merge_sync_metrics(results)

    async def submit_update(self, global_steps: int | None, rollout_quiesced: bool = False) -> WeightUpdateTicket:
        # Salted external KV caches tell weights apart only by global_steps, and the shared KV store
        # is no longer wiped, so a weight change without a new version would serve stale KV.
        pool_targets = await self._pool_targets()
        if global_steps is None and self._requires_global_steps(pool_targets):
            raise ValueError("external_kv_cache_invalidation='salt' requires global_steps on every weight update")

        # 1. create a temporay worker group for all replicas
        if pool_targets is not None:
            workers = list(pool_targets.worker_handles)
        else:
            workers = []
            for replica in self.replicas:
                workers.extend(replica.workers)
        rollout = RayWorkerGroup(worker_handles=workers, ray_cls_with_init=RayClassWithInitArgs(cls=_worker_cls))

        if not self.backend_cls.support_publish_weights:
            # Coupled transports allocate receive buffers and start collectives in
            # build_process_group(), so preserve the original ordering: quiesce
            # rollout and release its KV cache before either of those operations.
            await self.abort_replicas()
            await self.release_kv_cache_replicas()

        await self._reset_delta_state_on_retry()
        # 2. build process group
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

    async def _commit_update(
        self,
        rollout: RayWorkerGroup,
        trainer_published: list[ray.ObjectRef],
        global_steps: int | None,
    ):
        """Install a published weight version on rollout workers."""
        if self.backend_cls.support_publish_weights:
            await self.abort_replicas()
            await self.release_kv_cache_replicas()

        self._weights_dirty = True
        rollout_committed = rollout.update_weights(global_steps=global_steps)
        try:
            results = await self._wait_for_transfer(*trainer_published, *rollout_committed)
        except Exception as transfer_error:
            if getattr(self.backend_cls, "uses_delta_snapshots", False) and not self._delta_transfer_cancelled:
                # Every transfer call settled. Retire the old groups on both
                # sides before a retry can rebuild them under the same names.
                try:
                    await self._finalize_transfer(rollout, after_failure=True)
                except Exception as cleanup_error:
                    logger.exception("Delta transfer cleanup failed; workers and checkpoint manager must be recreated.")
                    raise transfer_error from cleanup_error
            raise
        await self._finalize_transfer(rollout)
        self._weights_dirty = False
        self._applied_global_steps = global_steps

        await self.resume_kv_cache_replicas()
        await self.resume_generation_replicas()
        return self._merge_sync_metrics(results[: self.actor_wg.world_size])

    async def _finalize_transfer(self, rollout: RayWorkerGroup, *, after_failure: bool = False):
        try:
            finalize = self._wait_for_transfer(
                *self.actor_wg.execute_checkpoint_engine(["finalize"] * self.actor_wg.world_size),
                *rollout.execute_checkpoint_engine(["finalize"] * rollout.world_size),
            )
            if after_failure:
                # The original transfer error has already settled. Cleanup must
                # not replace its bounded failure path with another silent wait.
                await asyncio.wait_for(finalize, timeout=self.config.delta_settle_timeout_s)
            else:
                await finalize
        except BaseException:
            # Cleanup may have partly destroyed a group. Retrying cleanup is
            # not proof that every participant is safe to initialize again.
            self._delta_cleanup_failed = True
            raise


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
