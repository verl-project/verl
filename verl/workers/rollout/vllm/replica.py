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
from typing import Any

import ray
from ray.actor import ActorHandle

from verl.plugin.platform import get_platform
from verl.utils.distributed.device import get_resource_name
from verl.utils.distributed.net_utils import is_valid_ipv6_address
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.rollout.replica import RolloutReplica, RolloutServerLauncher
from verl.workers.rollout.utils import get_node_visible_devices


class vLLMReplica(RolloutReplica):
    def __init__(
        self,
        replica_rank: int,
        config: RolloutConfig,
        model_config: HFModelConfig,
        gpus_per_node: int = 8,
        is_reward_model: bool = False,
        is_teacher_model: bool = False,
        name_suffix: str = "",
    ):
        super().__init__(
            replica_rank, config, model_config, gpus_per_node, is_reward_model, is_teacher_model, name_suffix
        )
        self.server_class = None
        if self.config.runtime.py_executable is None:
            from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer

            self.server_class = ray.remote(vLLMHttpServer)

    def _get_server_env_vars(self, node_ids: list[str]) -> dict[str, str]:
        """Environment variables of this replica's server actors (one per node, ``node_ids`` in node-rank order).

        Platforms whose engine needs per-replica settings (e.g. the device topology of the replica's hosts) can
        override this instead of ``launch_servers``.
        """
        return {
            **{var: "1" for var in get_platform().ray_noset_envvars()},
            **get_platform().rollout_env_vars(),
        }

    async def launch_servers(self):
        """Launch the replica and bound startup when using a separate interpreter."""
        runtime = self.config.runtime
        if runtime.py_executable is None:
            await self._launch_servers()
            return
        try:
            await asyncio.wait_for(self._launch_servers(), timeout=runtime.startup_timeout_s)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(
                f"Timed out launching vLLM replica {self.replica_rank} with {runtime.py_executable}"
            ) from exc

    async def _launch_servers(self):
        plan = self.runtime_plan()
        assert len(self.workers) == self.world_size, (
            f"worker number {len(self.workers)} not equal to world size {self.world_size}"
        )

        # get (node_id, accelerator ids) of all workers; a worker that holds no accelerator has no ids
        worker_infos = await asyncio.gather(
            *[
                worker.__ray_call__.remote(
                    lambda self: (
                        ray.get_runtime_context().get_node_id(),
                        ray.get_runtime_context().get_accelerator_ids().get(get_resource_name(), []),
                    )
                )
                for worker in self.workers
            ]
        )
        worker_accelerator_ids = [worker_info[1] for worker_info in worker_infos]
        worker_node_ids = [worker_info[0] for worker_info in worker_infos]

        # create server actor in each node with node affinity and cuda visible devices
        nnodes, gpus_per_replica_node = self.nnodes, self.gpus_per_replica_node
        env_vars = self._get_server_env_vars(worker_node_ids[::gpus_per_replica_node])
        placement_group = None
        vllm_ek = (self.config.get("engine_kwargs", {}) or {}).get("vllm", {}) or {}
        checkpoint_backend = getattr(getattr(self.config, "checkpoint_engine", None), "backend", None)
        wtc_backend = (vllm_ek.get("weight_transfer_config") or {}).get("backend")
        if checkpoint_backend == "vllm_ipc" or wtc_backend == "ipc":
            # CUDA IPC handles (reduce_tensor tuples) require pickle fallback on vLLM's ZMQ RPC.
            env_vars = {**env_vars, "VLLM_ALLOW_INSECURE_SERIALIZATION": "1"}
        if checkpoint_backend == "vllm_nccl_m2n" or wtc_backend == "nccl_m2n":
            # ncclDevCommCreate (NCCL Device API used by nccl_m2n) requires cuMem enabled.
            env_vars = {**env_vars, "NCCL_CUMEM_ENABLE": "1"}
        uses_ray_executor = (
            checkpoint_backend == "vllm_sharded_rdt"
            or wtc_backend == "sharded_rdt"
            or vllm_ek.get("distributed_executor_backend") == "ray"
        )
        pgs = getattr(self.resource_pool, "pgs", None) if self.resource_pool is not None else None
        if uses_ray_executor and pgs and len(pgs) == 1:
            placement_group = pgs[0]
            start_idx = int(getattr(self.resource_pool, "start_bundle_index", 0))
            bundle_indices = list(range(start_idx, start_idx + self.world_size))
            max_colocate = max(int(getattr(self.resource_pool, "max_colocate_count", 2)), 2)
            env_vars = {
                **env_vars,
                "VLLM_RAY_BUNDLE_INDICES": ",".join(str(i) for i in bundle_indices),
                "VLLM_RAY_PER_WORKER_GPUS": str(round(1.0 / max_colocate, 4)),
            }
        for node_rank in range(nnodes):
            workers = self.workers[node_rank * gpus_per_replica_node : (node_rank + 1) * gpus_per_replica_node]
            node_cuda_visible_devices = get_node_visible_devices(
                worker_accelerator_ids[node_rank * gpus_per_replica_node : (node_rank + 1) * gpus_per_replica_node]
            )
            node_id = worker_node_ids[node_rank * gpus_per_replica_node]
            prefix = self._get_server_name_prefix()
            if self.is_reward_model:
                name = f"{prefix}server_reward_{self.replica_rank}_{node_rank}{self.name_suffix}"
            elif self.is_teacher_model:
                name = f"{prefix}server_teacher_{self.replica_rank}_{node_rank}{self.name_suffix}"
            else:
                name = f"{prefix}server_{self.replica_rank}_{node_rank}{self.name_suffix}"
            options = dict(
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=node_id,
                    soft=False,
                ),
                runtime_env=plan.server_runtime_env({"env_vars": env_vars}),
                name=name,
                max_concurrency=self.config.ray_actor_max_concurrency,
            )
            kwargs = dict(
                config=self.config,
                model_config=self.model_config,
                rollout_mode=self.rollout_mode,
                workers=workers,
                replica_rank=self.replica_rank,
                node_rank=node_rank,
                gpus_per_node=gpus_per_replica_node,
                nnodes=nnodes,
                cuda_visible_devices=node_cuda_visible_devices,
                placement_group=placement_group,
            )
            if self.server_class is not None:
                server = self.server_class.options(**options).remote(**kwargs)
            else:
                launcher = RolloutServerLauncher.options(
                    scheduling_strategy=options["scheduling_strategy"],
                    runtime_env=options["runtime_env"],
                ).remote()
                self.server_launchers.append(launcher)
                try:
                    server = await launcher.launch.remote(
                        "verl.workers.rollout.vllm.vllm_async_server", "vLLMHttpServer", options, kwargs
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to launch vLLM replica {self.replica_rank} on node {node_id} "
                        f"with {plan.server_py_executable}"
                    ) from exc
            self.servers.append(server)

        # launch http server in each node
        master_address, master_port, dp_rpc_port = await self.servers[0].get_master_address.remote()
        await asyncio.gather(
            *[
                server.launch_server.remote(
                    master_address=master_address, master_port=master_port, dp_rpc_port=dp_rpc_port
                )
                for server in self.servers
            ]
        )

        # get http server address from first server
        server_address, server_port = await self.servers[0].get_server_address.remote()
        self._server_handle = self.servers[0]
        self._server_address = (
            f"[{server_address}]:{server_port}"
            if is_valid_ipv6_address(server_address)
            else f"{server_address}:{server_port}"
        )

    async def sleep(self):
        """Sleep each rollout server."""
        # Drain DP engines for safe sleep.
        await self.servers[0].wait_for_requests_to_drain.remote()
        await asyncio.gather(*[server.sleep.remote() for server in self.servers])

    async def abort_all_requests(
        self,
        reject_request: bool = False,
        reset_prefix_cache: bool = True,
        abort_only: bool = False,
    ) -> dict[str, Any]:
        """Abort in-flight requests on every server.

        abort_only=False (default) also closes admission. See
        vLLMHttpServer.abort_all_requests(). reset_prefix_cache and
        reject_request apply only when abort_only is False.
        """
        results = await asyncio.gather(
            *[
                server.abort_all_requests.remote(
                    reject_request=reject_request,
                    reset_prefix_cache=reset_prefix_cache,
                    abort_only=abort_only,
                )
                for server in self.servers
            ]
        )

        total_aborted = sum(r.get("aborted_count", 0) for r in results)
        all_request_ids = []
        for r in results:
            all_request_ids.extend(r.get("request_ids", []))

        return {
            "aborted_count": total_aborted,
            "request_ids": all_request_ids,
            "server_results": results,
        }

    async def resume_generation(self):
        """Resume the DP engines before admitting requests on any server."""
        # KV-cache wake-up may already have resumed scheduling. Keep admission
        # closed during this resume too: new requests could otherwise start a
        # DP wave while only some ranks are still in the resume collective.
        await self.servers[0].resume_engine_generation.remote()
        await asyncio.gather(*[server.open_submission_gate.remote() for server in self.servers])

    async def abort_request(self, request_id: str) -> dict[str, Any]:
        """Abort a specific request. Tries all servers since we don't know which one has it.

        Args:
            request_id: The ID of the request to abort.

        Returns:
            dict[str, Any]: Abort result.
        """
        # TODO(petersh6): we should only abort on the server that has the request.
        results = await asyncio.gather(*[server.abort_request.remote(request_id) for server in self.servers])

        for r in results:
            if r.get("aborted", False):
                return r

        return {"aborted": False, "request_id": request_id, "error": "Request not found on any server"}

    async def snapshot(self) -> dict[str, Any]:
        """Return live KV-cache and scheduler observations from the head server.

        Colocated / non-PD replicas report the head HTTP server. PD is out of
        scope: prefill and decode engines have independent KV pools.
        """
        # TODO: aggregate prefill + decode snapshots for PD replicas.
        if self.config.disaggregation.enabled:
            raise NotImplementedError("vLLMReplica.snapshot() does not support PD disaggregation")
        return await self.servers[0].snapshot.remote()

    async def release_kv_cache(self):
        # Drain all in-flight requests so that vLLM worker threads go idle
        # before we touch engine.release_kv_cache()
        await self.servers[0].wait_for_requests_to_drain.remote()
        await asyncio.gather(*[server.release_kv_cache.remote() for server in self.servers])

    # -----------------------------------------------------------------------
    # Hook methods for subclass overrides
    # -----------------------------------------------------------------------

    def get_weight_transfer_targets(self) -> list[tuple[ActorHandle, int]]:
        """Return (server_handle, world_size) pairs for native weight transfer."""
        return [(self.servers[0], self.world_size)]

    def _get_server_name_prefix(self) -> str:
        """Return the Ray actor name prefix (e.g. 'vllm_')."""
        return "vllm_"
