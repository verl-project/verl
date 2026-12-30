# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""A single-role vLLM engine as one standalone replica for separated PD disaggregation.

Unlike :class:`vLLMPDReplica` (one replica holding N prefill + M decode engines on one
node), a separated replica IS one prefill or decode engine with its own cards and
actor. Different replicas may land on different nodes and use asymmetric TP; the
client (:mod:`verl.workers.rollout.pd_transport`) orchestrates P -> D generation.
"""

import asyncio
import copy
import logging
import os
import uuid
from dataclasses import replace as _dc_replace
from typing import Any, Optional

import ray
from ray.actor import ActorHandle
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from verl.single_controller.ray import RayClassWithInitArgs
from verl.utils.distributed.device import get_resource_name
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.rollout.pd_ports import release_pd_ports, reserve_pd_ports
from verl.workers.rollout.pd_transport import PDEndpoint
from verl.workers.rollout.vllm.kv_cache_pool import mooncake_json_path_for_pool
from verl.workers.rollout.vllm.vllm_async_server import vLLMReplica
from verl.workers.rollout.vllm.vllm_pd_replica import vLLMPDReplica

logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)


class vLLMSeparatedPDReplica(vLLMReplica):
    """One prefill or decode engine, placed on its own cards, as a rollout replica."""

    def __init__(
        self,
        replica_rank: int,
        config: RolloutConfig,
        model_config: HFModelConfig,
        gpus_per_node: int = 8,
        is_reward_model: bool = False,
        is_teacher_model: bool = False,
        name_suffix: str = "",
        role: str = "prefill",
    ):
        if role not in ("prefill", "decode"):
            raise ValueError(f"role must be 'prefill' or 'decode', got {role!r}")
        config = omega_conf_to_dataclass(config)
        disagg = config.disaggregation
        if not disagg.enabled or getattr(disagg, "deployment", "replica") != "separated":
            raise ValueError(
                "vLLMSeparatedPDReplica requires rollout.disaggregation.enabled=True with deployment='separated'"
            )
        if config.data_parallel_size != 1 or config.pipeline_model_parallel_size != 1:
            raise NotImplementedError(
                "separated PD requires data_parallel_size=1 and pipeline_model_parallel_size=1 "
                f"(got dp={config.data_parallel_size}, pp={config.pipeline_model_parallel_size})"
            )
        if disagg.transfer_backend not in ("nixl", "mooncake"):
            raise NotImplementedError(
                f"separated PD supports transfer_backend in ('nixl', 'mooncake'); got {disagg.transfer_backend!r}"
            )

        prefill_tp = config.tensor_model_parallel_size
        decode_tp = (
            disagg.decode_tensor_model_parallel_size
            if disagg.decode_tensor_model_parallel_size is not None
            else prefill_tp
        )
        role_tp = prefill_tp if role == "prefill" else decode_tp
        if role_tp > gpus_per_node:
            # One engine must fit inside one node; different replicas may use different nodes.
            raise NotImplementedError(
                f"separated PD {role} engine needs {role_tp} GPUs on a single node but gpus_per_node={gpus_per_node}"
            )

        # Per-role engine kwargs and memory fraction, mirroring vLLMPDReplica._spawn_pd_server.
        memory_utilization = (
            disagg.prefill_gpu_memory_utilization if role == "prefill" else disagg.decode_gpu_memory_utilization
        )
        role_overrides = disagg.prefill_engine_kwargs if role == "prefill" else disagg.decode_engine_kwargs
        engine_kwargs = copy.deepcopy(config.engine_kwargs)
        engine_kwargs["vllm"] = engine_kwargs.get("vllm") or {}
        engine_kwargs["vllm"].update({key: value for key, value in role_overrides.items() if value is not None})
        if memory_utilization is not None:
            # Explicit role fractions must also win in the final vLLM CLI args.
            engine_kwargs["vllm"].pop("gpu-memory-utilization", None)
            engine_kwargs["vllm"]["gpu_memory_utilization"] = memory_utilization
        role_config = _dc_replace(
            config,
            tensor_model_parallel_size=role_tp,
            expert_parallel_size=role_tp if config.expert_parallel_size > 1 else 1,
            gpu_memory_utilization=(
                config.gpu_memory_utilization if memory_utilization is None else memory_utilization
            ),
            engine_kwargs=engine_kwargs,
        )

        super().__init__(
            replica_rank, role_config, model_config, gpus_per_node, is_reward_model, is_teacher_model, name_suffix
        )

        self.pd_role = role
        self._role_tp = role_tp
        self._prefill_tp = prefill_tp
        self._decode_tp = decode_tp
        self._engine_id: Optional[str] = None
        self._side_channel_host: Optional[str] = None
        self._side_channel_port: Optional[int] = None
        self._kv_transfer_config: Optional[dict] = None

    def get_ray_class_with_init_args(self) -> RayClassWithInitArgs:
        from verl.checkpoint_engine.base import CheckpointEngineWorker

        return RayClassWithInitArgs(
            cls=ray.remote(CheckpointEngineWorker),
            rollout_config=self.config,
            model_config=self.model_config,
            replica_rank=self.replica_rank,
            pd_role=self.pd_role,
        )

    async def launch_servers(self):
        assert len(self.workers) == self.world_size, (
            f"worker count {len(self.workers)} != separated PD world size {self.world_size}"
        )
        use_ascend_mooncake = vLLMPDReplica._is_ascend_platform()
        transfer_backend = self.config.disaggregation.transfer_backend
        if use_ascend_mooncake:
            assert transfer_backend == "mooncake", (
                "Ascend separated PD requires rollout.disaggregation.transfer_backend='mooncake'"
            )
        pool = self.config.kv_cache_pool
        if pool.enabled:
            if getattr(self, "is_reward_model", False) or getattr(self, "is_teacher_model", False):
                raise ValueError("kv_cache_pool.enabled=True is not supported on reward or teacher replicas")

        worker_infos = await asyncio.gather(
            *[
                worker.__ray_call__.remote(
                    lambda self: (
                        ray.get_runtime_context().get_node_id(),
                        ray.get_runtime_context().get_accelerator_ids()[get_resource_name()][0],
                        ray.util.get_node_ip_address().strip("[]"),
                    )
                )
                for worker in self.workers
            ]
        )
        if len({info[0] for info in worker_infos}) != 1:
            raise ValueError("All workers of a separated PD replica must be placed on the same node")
        host_ip = worker_infos[0][2]
        port_owner = self.workers[0]
        reservation_id = uuid.uuid4().hex
        try:
            # Reserve this engine's TP-sized port block: Ascend Mooncake V2 worker ports are
            # [kv_port, kv_port+tp) plus the scheduler port at kv_port+tp; GPU keeps a
            # bootstrap port. The other role lives on another replica and reserves its own block.
            handshake_extra = 1 if use_ascend_mooncake else 0
            width = self._role_tp + handshake_extra
            if self.pd_role == "prefill":
                prefill_ports, _ = await port_owner.__ray_call__.remote(
                    reserve_pd_ports,
                    reservation_id,
                    host_ip,
                    use_ascend_mooncake,
                    [width],
                    [],
                )
                side_channel_port = prefill_ports[0]
            else:
                _, decode_ports = await port_owner.__ray_call__.remote(
                    reserve_pd_ports,
                    reservation_id,
                    host_ip,
                    use_ascend_mooncake,
                    [],
                    [width],
                )
                side_channel_port = decode_ports[0]
            self._engine_id = uuid.uuid4().hex
            self._side_channel_host = host_ip
            self._side_channel_port = side_channel_port
            self._kv_transfer_config = vLLMPDReplica._build_kv_transfer_config(
                role=self.pd_role,
                engine_id=self._engine_id,
                transfer_backend=transfer_backend,
                mooncake_protocol=self.config.disaggregation.mooncake_protocol,
                use_ascend_mooncake=use_ascend_mooncake,
                kv_port=side_channel_port,
                prefill_tp=self._prefill_tp,
                decode_tp=self._decode_tp,
                kv_cache_pool=pool,
            )
            server = self._spawn_server(
                workers=self.workers,
                node_id=worker_infos[0][0],
                cuda_visible_devices=vLLMPDReplica._collect_cuda_devices(worker_infos),
                kv_transfer_config=self._kv_transfer_config,
                side_channel_host=host_ip,
                side_channel_port=side_channel_port,
                # GPU Mooncake keeps one bootstrap per P. Ascend V2 has no bootstrap port;
                # a separated decode learns P's address per request via decode kv params.
                mooncake_bootstrap_port=(None if use_ascend_mooncake else side_channel_port),
            )
            # Owned from the moment the actor exists so a failed launch is still cleaned up.
            self.servers.append(server)
            await server.launch_server.remote(master_address=None, master_port=None, dp_rpc_port=None)
        finally:
            if not use_ascend_mooncake:
                await port_owner.__ray_call__.remote(release_pd_ports, reservation_id)

        self._server_handle = self.servers[0]
        host, port = await self.servers[0].get_server_address.remote()
        self._server_address = vLLMPDReplica._format_server_address(host, port)
        logger.info(
            "vLLMSeparatedPDReplica rank=%s role=%s tp=%s launched at %s",
            self.replica_rank,
            self.pd_role,
            self._role_tp,
            self._server_address,
        )

    def _spawn_server(
        self,
        workers: list[ActorHandle],
        node_id: str,
        cuda_visible_devices: str,
        kv_transfer_config: dict,
        side_channel_host: str,
        side_channel_port: int,
        mooncake_bootstrap_port: Optional[int],
    ) -> ActorHandle:
        """Construct this role's single ``vLLMHttpServer`` actor on its own node."""
        checkpoint_backend = getattr(self.config.checkpoint_engine, "backend", None)
        job_id = ray.get_runtime_context().get_job_id()
        env_vars = {
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
            "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "1",
            "NCCL_CUMEM_ENABLE": "1" if checkpoint_backend == "vllm_nccl_m2n" else "0",
            "VLLM_NIXL_SIDE_CHANNEL_HOST": side_channel_host,
            "VLLM_NIXL_SIDE_CHANNEL_PORT": str(side_channel_port),
            # Avoid Mooncake TCP port exhaustion under validation concurrency.
            "MC_TCP_ENABLE_CONNECTION_POOL": os.environ.get("MC_TCP_ENABLE_CONNECTION_POOL", "1"),
            "VERL_ZMQ_BASE_TRAINER_RANK": "0",
            "VERL_RAY_JOB_ID": job_id,
        }
        if checkpoint_backend == "vllm_ipc":
            env_vars["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        pool = self.config.kv_cache_pool
        if pool.enabled:
            env_vars["PYTHONHASHSEED"] = "0"
            env_vars["MOONCAKE_CONFIG_PATH"] = pool.mooncake_store.config_path or mooncake_json_path_for_pool(
                job_id, pool, vLLMPDReplica._is_ascend_platform()
            )
        if mooncake_bootstrap_port is not None:
            env_vars["VLLM_MOONCAKE_BOOTSTRAP_PORT"] = str(mooncake_bootstrap_port)

        # Actor names follow the ServerAdapter lookup: a separated prefill is
        # server_{rank}_0, a separated decode is server_decode_{rank}_0.
        if self.pd_role == "decode":
            actor_name = f"{self._get_server_name_prefix()}server_decode_{self.replica_rank}_0{self.name_suffix}"
        else:
            actor_name = f"{self._get_server_name_prefix()}server_{self.replica_rank}_0{self.name_suffix}"

        return self.server_class.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=node_id,
                soft=False,
            ),
            runtime_env={"env_vars": env_vars},
            name=actor_name,
            max_concurrency=self.config.ray_actor_max_concurrency,
        ).remote(
            config=self.config,
            model_config=self.model_config,
            rollout_mode=self.rollout_mode,
            workers=workers,
            replica_rank=self.replica_rank,
            node_rank=0,
            gpus_per_node=self.gpus_per_replica_node,
            nnodes=1,
            cuda_visible_devices=cuda_visible_devices,
            disaggregation_role=self.pd_role,
            disaggregation_kv_transfer_config=kv_transfer_config,
        )

    # ── endpoints for the client transport, metrics and weight transfer ─────────

    def get_pd_role_handles(self, role: str) -> list[ActorHandle]:
        """Server handles of this replica when it plays ``role``; empty otherwise."""
        return list(self.servers) if role == self.pd_role else []

    def _p2p_connector(self) -> Optional[str]:
        config = self._kv_transfer_config or {}
        connector = config.get("kv_connector")
        if connector == "MultiConnector":
            children = (config.get("kv_connector_extra_config") or {}).get("connectors") or []
            if children:
                return children[0].get("kv_connector")
        return connector

    def get_pd_endpoints(self) -> list[PDEndpoint]:
        if not self.servers:
            return []
        return [
            PDEndpoint(
                address=self._server_address,
                handle=self.servers[0],
                tp_size=self._role_tp,
                engine_id=self._engine_id,
                side_channel_host=self._side_channel_host,
                side_channel_port=self._side_channel_port,
                kv_connector=self._p2p_connector(),
                role=self.pd_role,
            )
        ]

    def get_request_server_endpoints(self) -> list[tuple[str, ActorHandle]]:
        # Only the prefill replica takes load-balancer requests; decode is reachable
        # exclusively through PDTransport, never through the LB.
        if self.pd_role == "prefill" and self.servers:
            return [(self._server_address, self.servers[0])]
        return []

    def get_metrics_server_endpoints(self) -> list[tuple[str, dict[str, Any]]]:
        if not self.servers:
            raise RuntimeError("separated PD metrics endpoints are not ready")
        return [
            (
                self._server_address,
                {"replica": f"{self.replica_rank}-{self.pd_role}", "pd_role": self.pd_role, "pd_index": 0},
            )
        ]

    def get_weight_transfer_targets(self) -> list[tuple[ActorHandle, int]]:
        if self.servers:
            return [(self.servers[0], self._role_tp)]
        return []
