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
from verl.workers.rollout.replica import (
    RolloutMode,
    RolloutPoolTargets,
    collect_rollout_pool_targets,
    prefix_cache_salting_enabled,
)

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

    # How receive_weights yields weights to the server adapter:
    #   "named_tensors" -- (name, tensor) pairs, bucketed into full-tensor loads.
    #   "delta_flush"   -- (named_tensors, is_last) flushes; the seed may be dense,
    #                       while steady updates carry sparse patches.
    wire_format = "named_tensors"

    # True: ``send_weights`` takes the training engine instead of a ``(name, tensor)`` iterator,
    # so the backend picks its own export path (local shards, deltas).
    send_weights_takes_engine: bool = False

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
        self._direct_sync_step = 0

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

    def _next_sharded_p2p_session_id(self, global_steps: int | None) -> int:
        """Allocate a strictly monotonic transport session ID (never reused across retries)."""
        prev = getattr(self, "_sharded_p2p_session_seq", 0)
        seq = int(global_steps) if (global_steps is not None and int(global_steps) > prev) else (prev + 1)
        self._sharded_p2p_session_seq = seq
        return seq

    def _ensure_sharded_p2p_plan_bundle(
        self,
        bucket_size: int,
        layout_mode: str = "canonical",
        *,
        force_replan: bool = False,
    ) -> tuple[tuple[Any, ...], str, dict[str, Any], list[tuple[Any, ...]]]:
        """Compile and cache ``(windows, plan_id, compressed_wire_plan, per_rank_windows)``."""
        from verl.checkpoint_engine.sharded_p2p.layout import slice_windows_for_rank
        from verl.checkpoint_engine.sharded_p2p.wire import compress_stream_plan_wire, stream_plan_to_wire
        from verl.checkpoint_engine.sharded_p2p_checkpoint_engine import ShardedP2PCheckpointEngine

        n_trainers = int(self.actor_wg.world_size)
        cache_key = (int(bucket_size), str(layout_mode), n_trainers)
        cached = getattr(self, "_sharded_p2p_bundle_cache", None)
        if not force_replan and cached is not None and cached[0] == cache_key:
            return cached[1], cached[2], cached[3], cached[4]

        replan = force_replan or (cached is not None)
        all_rank_groups = (
            self.actor_wg.plan_sharded_p2p(force_replan=True) if replan else self.actor_wg.plan_sharded_p2p()
        )
        windows = ShardedP2PCheckpointEngine.compile_plan(
            all_rank_groups,
            bucket_size=int(bucket_size),
            layout_mode=str(layout_mode),
        )
        wire_plan = stream_plan_to_wire(windows)
        plan_id, compressed_wire_plan = compress_stream_plan_wire(wire_plan)
        per_rank_windows = [slice_windows_for_rank(windows, r) for r in range(n_trainers)]
        self._sharded_p2p_bundle_cache = (cache_key, windows, plan_id, compressed_wire_plan, per_rank_windows)
        return windows, plan_id, compressed_wire_plan, per_rank_windows

    def _resolve_sharded_p2p_layout_mode(
        self,
        engine_kwargs: dict[str, Any],
        pool_targets: RolloutPoolTargets | None = None,
    ) -> str:
        """Select ``sharded_p2p`` slab orientation.

        Uses ``raw`` (row-major, zero transpose copies on both trainer and rollout) when rollout
        never shards along dim 1 (``tensor_model_parallel_size == 1``), and ``canonical``
        (column-major for RowParallelLinear weights) when ``TP > 1`` or unknown. An explicit
        ``engine_kwargs["layout_mode"]`` (other than ``"auto"``) always overrides auto-selection.
        """
        explicit = engine_kwargs.get("layout_mode")
        if explicit is not None and str(explicit) not in ("", "auto"):
            return str(explicit)
        max_tp = int(getattr(pool_targets, "max_tensor_model_parallel_size", 0) or 0) if pool_targets is not None else 0
        if max_tp <= 0 and self.replicas:
            tps = [
                int(getattr(getattr(r, "config", None), "tensor_model_parallel_size", 0) or 0) for r in self.replicas
            ]
            max_tp = max(tps, default=0)
        return "raw" if max_tp == 1 else "canonical"

    def build_process_group(self, rollout: RayWorkerGroup):
        """Build process group for actor worker group and rollout replicas."""
        actor_wg = self.actor_wg

        if self.backend == "sharded_p2p":
            bucket_size = int(self.config.update_weights_bucket_megabytes) << 20
            engine_kwargs = dict((self.config.engine_kwargs or {}).get("sharded_p2p", {}) or {})
            layout_mode = self._resolve_sharded_p2p_layout_mode(engine_kwargs)
            windows, _plan_id, _wire_plan, _per_rank = self._ensure_sharded_p2p_plan_bundle(
                bucket_size=bucket_size, layout_mode=layout_mode
            )
            metadata = ray.get(
                actor_wg.execute_checkpoint_engine(
                    ["prepare"] * actor_wg.world_size,
                    rank=list(range(actor_wg.world_size)),
                    role=["trainer"] * actor_wg.world_size,
                )
                + rollout.execute_checkpoint_engine(
                    ["prepare"] * rollout.world_size,
                    rank=list(range(rollout.world_size)),
                    role=["rollout"] * rollout.world_size,
                )
            )
            actor_wg_kwargs, rollout_kwargs = self.backend_cls.build_topology(
                actor_wg.world_size, rollout.world_size, metadata, windows=windows
            )
        else:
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
        return any(prefix_cache_salting_enabled(r.config) for r in self.replicas)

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
            ticket = self._update_ticket
            try:
                await ticket.wait_committed()
            finally:
                if self._update_ticket is ticket:
                    self._update_ticket = None

    @auto_await
    async def update_weights(self, global_steps: int = None):
        """Update weights from actor worker group to rollout replicas.

        Args:
            global_steps: The global steps of the actor worker group.
        """
        # 0. update weights for sync training with colocated actor and rollout
        if self.backend == "naive":
            await asyncio.gather(*self.actor_wg.update_weights(global_steps=global_steps, mode=self.backend))
            return {}

        if getattr(getattr(self, "backend_cls", None), "is_vllm_native", False):
            return await self._update_weights_vllm_native(global_steps=global_steps)

        # Wait previous update to be committed (clear failed ticket so future updates can recover).
        if self._update_ticket is not None:
            ticket = self._update_ticket
            try:
                await ticket.wait_committed()
            finally:
                if self._update_ticket is ticket:
                    self._update_ticket = None

        if self.backend == "sharded_p2p":
            pool_targets = await self._pool_targets()
            if pool_targets is None:
                pool_targets = collect_rollout_pool_targets(self.replicas)
            if pool_targets.supports_direct_sharded_p2p:
                return await self._update_weights_direct_sharded_p2p(
                    global_steps=global_steps,
                    pool_targets=pool_targets,
                )

        self._update_ticket = await self.submit_update(global_steps=global_steps)
        if self.backend_cls.support_publish_weights:
            published = await self._update_ticket.wait_published()
            return self._merge_sync_metrics(published)
        else:
            return await self._update_ticket.wait_committed()

    async def _update_weights_vllm_native(self, global_steps: int | None = None) -> dict[str, Any]:
        """Drive vLLM's native WeightTransferEngine directly from trainer to vLLM servers."""
        pool_targets = await self._pool_targets()
        if global_steps is None and self._requires_global_steps(pool_targets):
            raise ValueError("prefix cache salting requires global_steps on every weight update")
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
        """Direct server-driven one-sided READ ShardedP2P sync (colocated + standalone, zero CEWorkers)."""
        from verl.checkpoint_engine.sharded_p2p.topology import (
            PeerLocality,
            align_readers_to_trainer_domains,
            summarize_domain_alignment,
        )
        from verl.checkpoint_engine.sharded_p2p.wire import ShardedP2PTargetMeta

        if pool_targets is None:
            pool_targets = await self._pool_targets()
            if pool_targets is None:
                pool_targets = collect_rollout_pool_targets(self.replicas)

        if global_steps is None and self._requires_global_steps(pool_targets):
            raise ValueError("prefix cache salting requires global_steps on every weight update")

        if not pool_targets.server_handles:
            return {}

        is_colocated = self._is_colocated_rollout()
        n_trainers = self.actor_wg.world_size
        bucket_size = int(self.config.update_weights_bucket_megabytes) << 20
        wire_engine_kwargs = dict((self.config.engine_kwargs or {}).get("sharded_p2p", {}) or {})
        layout_mode = self._resolve_sharded_p2p_layout_mode(wire_engine_kwargs, pool_targets=pool_targets)
        wire_engine_kwargs.setdefault("ephemeral_buffers", is_colocated)

        # Step 0 & Step 1: Quiesce generation (standalone) / wake weights (colocated), cold-plan
        # global lockstep stream windows once (cached after first sync), and prepare trainer targets
        # + rollout initiators. When the stream plan is already cached in colocated mode, overlap
        # trainer `prepare` with rollout `resume_weights()` to hide trainer RPC latency.
        plan_was_cached = getattr(self, "_sharded_p2p_bundle_cache", None) is not None
        prepare_started = False
        finalized = False
        try:
            trainer_metas_future: asyncio.Future[list[Any]] | None = None
            if is_colocated:
                if plan_was_cached:
                    prepare_started = True
                    trainer_metas_future = asyncio.gather(
                        *self.actor_wg.execute_checkpoint_engine(
                            ["prepare"] * n_trainers,
                            rank=list(range(n_trainers)),
                            role=["trainer"] * n_trainers,
                        )
                    )
                if pool_targets.wake_server_handles:
                    await pool_targets.resume_weights()
            else:
                await self.abort_replicas()
                await self.release_kv_cache_replicas()

            prepare_started = True
            windows, plan_id, compressed_wire_plan, per_rank_windows = self._ensure_sharded_p2p_plan_bundle(
                bucket_size=bucket_size,
                layout_mode=layout_mode,
            )
            if trainer_metas_future is None:
                trainer_metas_coro = asyncio.gather(
                    *self.actor_wg.execute_checkpoint_engine(
                        ["prepare"] * n_trainers,
                        rank=list(range(n_trainers)),
                        role=["trainer"] * n_trainers,
                    )
                )
            else:
                trainer_metas_coro = trainer_metas_future
            rollout_wire_coro = pool_targets.sharded_p2p_rpc(
                "prepare",
                {"bucket_size": bucket_size, "engine_kwargs": wire_engine_kwargs},
            )
            raw_trainer_metas, per_server_wire = await asyncio.gather(trainer_metas_coro, rollout_wire_coro)

            trainer_metas: list[ShardedP2PTargetMeta] = [
                m if isinstance(m, ShardedP2PTargetMeta) else ShardedP2PTargetMeta.from_wire_dict(m)
                for m in raw_trainer_metas
            ]

            # If a trainer rank restarted after a prior sync and lost its cached plan_id (and its
            # HFShardSource plan cache), invalidate the manager's cached plan and collectively re-plan
            # across ALL trainer ranks so WORLD collectives (e.g. Megatron fallback agreement) stay in
            # lockstep and every trainer & rollout receives a fresh consistent plan.
            trainer_restarted = plan_was_cached and any(m.cached_plan_id != plan_id for m in trainer_metas)
            if trainer_restarted:
                logger.warning(
                    "sharded_p2p direct: trainer rank lost cached plan_id %s; "
                    "collectively re-planning across all %d ranks",
                    plan_id,
                    n_trainers,
                )
                self._sharded_p2p_bundle_cache = None
                windows, plan_id, compressed_wire_plan, per_rank_windows = self._ensure_sharded_p2p_plan_bundle(
                    bucket_size=bucket_size,
                    layout_mode=layout_mode,
                    force_replan=True,
                )

            rollout_peer_ids: list[str] = []
            raw_rollout_localities: list[PeerLocality] = []
            all_rollout_cached = not trainer_restarted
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
                    rollout_peer_ids.append(str(item["peer_id"]))
                    raw_rollout_localities.append(PeerLocality.from_wire_dict(item.get("locality")))
                    if item.get("plan_id") != plan_id:
                        all_rollout_cached = False

            all_peer_ids = [m.peer_id for m in trainer_metas] + rollout_peer_ids
            seen_peer_ids: set[str] = set()
            for pid in all_peer_ids:
                if pid in seen_peer_ids:
                    raise RuntimeError(
                        f"sharded_p2p direct: duplicate peer_id {pid!r} detected across "
                        f"{len(all_peer_ids)} prepared workers"
                    )
                seen_peer_ids.add(pid)

            n_readers = len(rollout_peer_ids)
            trainer_dp_ranks = tuple(m.dp_replica_rank for m in trainer_metas)
            topo_cache = getattr(self, "_sharded_p2p_topo_cache", None)
            topo_cache_key = (
                plan_id,
                tuple(m.peer_id for m in trainer_metas),
                trainer_dp_ranks,
                tuple(rollout_peer_ids),
            )
            if not trainer_restarted and topo_cache is not None and topo_cache[0] == topo_cache_key:
                peer_rank_map, dp_groups, trainer_locs, rollout_locs = topo_cache[1]
            else:
                trainer_locs = [PeerLocality.from_wire_dict(m.locality) for m in trainer_metas]
                rollout_locs = raw_rollout_localities
                peer_rank_map, dp_groups = align_readers_to_trainer_domains(
                    trainer_dp_ranks=trainer_dp_ranks,
                    trainer_localities=trainer_locs,
                    rollout_peer_ids=rollout_peer_ids,
                    rollout_localities=rollout_locs,
                )
                self._sharded_p2p_topo_cache = (
                    topo_cache_key,
                    (peer_rank_map, dp_groups, trainer_locs, rollout_locs),
                )

            init_payload: dict[str, Any] = {
                "target_metas": [m.to_wire_dict() for m in trainer_metas],
                "plan_id": plan_id,
                "peer_rank_map": peer_rank_map,
                "num_readers": n_readers,
                "active_only": True,
            }
            if not all_rollout_cached:
                init_payload["stream_plan"] = compressed_wire_plan

            # Step 2: Configure trainer windows + exact active reader counts and connect rollout
            # initiators ONLY to their active publishing trainer ranks (O(dp_shard) peer degree).
            trainer_windows = (
                list(per_rank_windows)
                if trainer_restarted
                else [
                    None if m.cached_plan_id == plan_id else per_rank_windows[idx]
                    for idx, m in enumerate(trainer_metas)
                ]
            )
            reader_counts_cache = getattr(self, "_sharded_p2p_reader_counts_cache", None)
            counts_cache_key = (plan_id, tuple(rollout_peer_ids), tuple(peer_rank_map[pid] for pid in rollout_peer_ids))
            cached_counts = (
                reader_counts_cache[1]
                if (
                    not trainer_restarted
                    and reader_counts_cache is not None
                    and reader_counts_cache[0] == counts_cache_key
                    and len(reader_counts_cache[1]) == n_trainers
                )
                else None
            )

            if cached_counts is not None:
                actor_init_kwargs = {
                    "method": ["init_process_group"] * n_trainers,
                    "rank": list(range(n_trainers)),
                    "world_size": [n_trainers + n_readers] * n_trainers,
                    "role": ["trainer"] * n_trainers,
                    "num_trainers": [n_trainers] * n_trainers,
                    "num_readers": list(cached_counts),
                    "windows": trainer_windows,
                    "plan_id": [plan_id] * n_trainers,
                }
                await asyncio.gather(
                    *self.actor_wg.execute_checkpoint_engine(**actor_init_kwargs),
                    pool_targets.sharded_p2p_rpc("init", init_payload),
                )
            else:
                rollout_init_results = await pool_targets.sharded_p2p_rpc("init", init_payload)
                exact_counts = [0] * n_trainers
                per_reader_active: list[list[int]] = []
                have_active_info = True
                for server_items in rollout_init_results:
                    if not isinstance(server_items, list):
                        have_active_info = False
                        break
                    for item in server_items:
                        if not isinstance(item, dict) or "active_publishers" not in item:
                            have_active_info = False
                            break
                        pubs = [int(pub_rank) for pub_rank in item["active_publishers"]]
                        per_reader_active.append(pubs)
                        for pub_rank in pubs:
                            exact_counts[pub_rank] += 1
                    if not have_active_info:
                        break
                trainer_num_readers = exact_counts if have_active_info else [n_readers] * n_trainers
                self._sharded_p2p_reader_counts_cache = (counts_cache_key, list(trainer_num_readers))
                if have_active_info:
                    alignment_summary = summarize_domain_alignment(
                        dp_groups=dp_groups,
                        trainer_localities=trainer_locs,
                        rollout_localities=rollout_locs,
                        per_reader_active_publishers=per_reader_active,
                    )
                    self._sharded_p2p_alignment_summary = alignment_summary
                    logger.info("sharded_p2p direct domain alignment: %s", alignment_summary)
                actor_init_kwargs = {
                    "method": ["init_process_group"] * n_trainers,
                    "rank": list(range(n_trainers)),
                    "world_size": [n_trainers + n_readers] * n_trainers,
                    "role": ["trainer"] * n_trainers,
                    "num_trainers": [n_trainers] * n_trainers,
                    "num_readers": trainer_num_readers,
                    "windows": trainer_windows,
                    "plan_id": [plan_id] * n_trainers,
                }
                await asyncio.gather(*self.actor_wg.execute_checkpoint_engine(**actor_init_kwargs))

            # Step 3: Stream windows via one-sided READ directly into rollout workers.
            session_id = self._next_sharded_p2p_session_id(global_steps)
            trainer_refs = self.actor_wg.update_weights(global_steps=session_id, mode=self.backend)

            async def _run_trainers() -> list[Any]:
                return list(await asyncio.gather(*trainer_refs))

            trainer_task = asyncio.create_task(_run_trainers())
            rollout_task = asyncio.create_task(
                pool_targets.sharded_p2p_rpc("apply", {"global_steps": global_steps, "session_id": session_id})
            )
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
                # Cancel all unresolved trainer Ray tasks even if trainer_task already raised on one rank.
                for ref in trainer_refs:
                    if isinstance(ref, ray.ObjectRef):
                        try:
                            ray.cancel(ref, force=False)
                        except Exception:  # noqa: BLE001
                            pass
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                raise

            # Step 4: Finalize rollout initiators before trainer targets (all CONSUMED ACKs already
            # drained), restore KV cache, invalidate prefix caches, and record global_steps.
            await pool_targets.sharded_p2p_rpc("finalize", {})
            await asyncio.gather(*self.actor_wg.execute_checkpoint_engine(["finalize"] * n_trainers))
            finalized = True
        finally:
            if prepare_started and not finalized:
                # Finalize rollout initiators first; only release trainer slabs once readers have
                # cleanly quiesced so we never unregister/free memory under an active remote READ.
                readers_quiesced = False
                try:
                    await asyncio.wait_for(pool_targets.sharded_p2p_rpc("finalize", {}), timeout=15.0)
                    readers_quiesced = True
                except Exception as cleanup_exc:  # noqa: BLE001
                    logger.warning("sharded_p2p direct: rollout finalize cleanup after failure failed: %s", cleanup_exc)
                if readers_quiesced:
                    try:
                        await asyncio.wait_for(
                            asyncio.gather(*self.actor_wg.execute_checkpoint_engine(["finalize"] * n_trainers)),
                            timeout=15.0,
                        )
                    except Exception as cleanup_exc:  # noqa: BLE001
                        logger.warning(
                            "sharded_p2p direct: trainer finalize cleanup after failure failed: %s", cleanup_exc
                        )
                else:
                    logger.warning(
                        "sharded_p2p direct: skipping trainer finalize cleanup; rollout initiators did not quiesce"
                    )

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

    async def submit_update(self, global_steps: int | None, rollout_quiesced: bool = False) -> WeightUpdateTicket:
        # Salted external KV caches tell weights apart only by global_steps, and the shared KV store
        # is no longer wiped, so a weight change without a new version would serve stale KV.
        pool_targets = await self._pool_targets()
        if global_steps is None and self._requires_global_steps(pool_targets):
            raise ValueError("prefix cache salting requires global_steps on every weight update")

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

        # 2. build process group
        self.build_process_group(rollout)

        # 3. trainer publish weights
        wire_steps = self._next_sharded_p2p_session_id(global_steps) if self.backend == "sharded_p2p" else global_steps
        trainer_published = self.actor_wg.update_weights(global_steps=wire_steps, mode=self.backend)

        # 4. rollout consume weights
        rollout_committed = asyncio.run_coroutine_threadsafe(
            self._commit_update(
                rollout=rollout,
                trainer_published=trainer_published,
                global_steps=wire_steps,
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

        rollout_committed: list[Any] = []
        is_sharded_p2p = self.backend == "sharded_p2p"
        try:
            rollout_committed = rollout.update_weights(global_steps=global_steps)
            results = await asyncio.gather(*trainer_published, *rollout_committed)

            if is_sharded_p2p:
                # One-sided READ: finalize rollout initiators before trainer targets so remote reads quiesce first.
                await asyncio.gather(*rollout.execute_checkpoint_engine(["finalize"] * rollout.world_size))
                await asyncio.gather(*self.actor_wg.execute_checkpoint_engine(["finalize"] * self.actor_wg.world_size))
            else:
                # Collective backends (NCCL/HCCL/Kimi) may destroy shared communicators concurrently.
                await asyncio.gather(
                    *self.actor_wg.execute_checkpoint_engine(["finalize"] * self.actor_wg.world_size),
                    *rollout.execute_checkpoint_engine(["finalize"] * rollout.world_size),
                )
        except BaseException:
            for ref in (*trainer_published, *rollout_committed):
                if isinstance(ref, ray.ObjectRef):
                    try:
                        ray.cancel(ref, force=False)
                    except Exception:  # noqa: BLE001
                        pass
            if is_sharded_p2p:
                readers_quiesced = False
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*rollout.execute_checkpoint_engine(["finalize"] * rollout.world_size)),
                        timeout=15.0,
                    )
                    readers_quiesced = True
                except Exception as cleanup_exc:  # noqa: BLE001
                    logger.warning("_commit_update: rollout finalize cleanup after failure failed: %s", cleanup_exc)
                if readers_quiesced:
                    try:
                        await asyncio.wait_for(
                            asyncio.gather(
                                *self.actor_wg.execute_checkpoint_engine(["finalize"] * self.actor_wg.world_size)
                            ),
                            timeout=15.0,
                        )
                    except Exception as cleanup_exc:  # noqa: BLE001
                        logger.warning("_commit_update: trainer finalize cleanup after failure failed: %s", cleanup_exc)
                else:
                    logger.warning(
                        "_commit_update: skipping trainer finalize cleanup because rollout initiators did not quiesce"
                    )
            else:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(
                            *self.actor_wg.execute_checkpoint_engine(["finalize"] * self.actor_wg.world_size),
                            *rollout.execute_checkpoint_engine(["finalize"] * rollout.world_size),
                        ),
                        timeout=15.0,
                    )
                except Exception as cleanup_exc:  # noqa: BLE001
                    logger.warning("_commit_update: finalize cleanup after failure failed: %s", cleanup_exc)
            raise

        await self.resume_kv_cache_replicas()
        await self.resume_generation_replicas()
        return self._merge_sync_metrics(results[: self.actor_wg.world_size])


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
