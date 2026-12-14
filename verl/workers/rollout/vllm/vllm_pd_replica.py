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
"""vLLM PD-disaggregated replica with N prefill and M decode servers.

Asymmetric TP is supported, and the complete PD replica must fit on one node.
GPU keeps vLLM's native NIXL/Mooncake connectors; Ascend uses
vLLM-Ascend's MooncakeConnectorV1.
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

from verl.utils.distributed.device import get_device_name, get_resource_name
from verl.utils.distributed.net_utils import is_valid_ipv6_address
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.rollout.pd_ports import release_pd_ports, reserve_pd_ports
from verl.workers.rollout.vllm.vllm_async_server import vLLMReplica

logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)


class vLLMPDReplica(vLLMReplica):
    """Replica that runs vLLM in prefill-decode disaggregated mode."""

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
            replica_rank,
            config,
            model_config,
            gpus_per_node,
            is_reward_model,
            is_teacher_model,
            name_suffix,
        )

        disagg = self.config.disaggregation
        assert disagg.enabled, "vLLMPDReplica requires rollout.disaggregation.enabled=True"

        if disagg.transfer_backend not in ("nixl", "mooncake"):
            raise NotImplementedError(
                f"vLLMPDReplica supports transfer_backend in ('nixl', 'mooncake') in this "
                f"revision; got {disagg.transfer_backend!r}. mori/ascend/fake are reserved "
                f"in DisaggregationConfig and will land in follow-ups."
            )
        self._n_prefill = disagg.prefill_replicas
        self._n_decode = disagg.decode_replicas

        self._prefill_tp = self.config.tensor_model_parallel_size
        # Inline decode_tp default: OmegaConf/Ray serialization drops dataclass methods.
        self._decode_tp = (
            disagg.decode_tensor_model_parallel_size
            if disagg.decode_tensor_model_parallel_size is not None
            else self._prefill_tp
        )

        pd_world_size = self._n_prefill * self._prefill_tp + self._n_decode * self._decode_tp
        if pd_world_size > gpus_per_node:
            raise NotImplementedError(
                f"PD replica needs {pd_world_size} GPUs but gpus_per_node={gpus_per_node}; "
                f"single-node only in this revision (use more replicas to span nodes once "
                f"multi-node lands)"
            )
        if self.config.data_parallel_size != 1:
            raise NotImplementedError(f"data_parallel_size=1 only (got {self.config.data_parallel_size})")
        if self.config.pipeline_model_parallel_size != 1:
            raise NotImplementedError(
                f"pipeline_model_parallel_size=1 only "
                f"(got {self.config.pipeline_model_parallel_size}); PD path does not model PP yet"
            )

        self.world_size = pd_world_size
        self.gpus_per_replica_node = min(self.gpus_per_node, self.world_size)
        assert self.world_size % self.gpus_per_replica_node == 0
        self.nnodes = self.world_size // self.gpus_per_replica_node

        self._prefill_servers: list[ActorHandle] = []
        self._decode_servers: list[ActorHandle] = []
        self._prefill_server_addresses: list[str] = []
        self._decode_server_addresses: list[str] = []

    async def launch_servers(self):
        assert len(self.workers) == self.world_size, (
            f"worker count {len(self.workers)} != PD world size {self.world_size}"
        )
        use_ascend_mooncake_v1 = self._is_ascend_platform()
        transfer_backend = self.config.disaggregation.transfer_backend
        if use_ascend_mooncake_v1:
            assert transfer_backend == "mooncake", (
                "Ascend PD requires rollout.disaggregation.transfer_backend='mooncake'; NixlConnector is not supported."
            )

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
            raise ValueError("All workers of a PD replica must be placed on the same node")

        prefill_host_ip = worker_infos[0][2]
        port_owner = self.workers[0]
        reservation_id = uuid.uuid4().hex
        prefill_peers = []
        try:
            prefill_side_channel_ports, decode_side_channel_ports = await port_owner.__ray_call__.remote(
                reserve_pd_ports,
                reservation_id,
                prefill_host_ip,
                use_ascend_mooncake_v1,
                [self._prefill_tp] * self._n_prefill,
                [self._decode_tp] * self._n_decode,
            )
            for i in range(self._n_prefill):
                start = i * self._prefill_tp
                end = start + self._prefill_tp
                prefill_engine_id = uuid.uuid4().hex
                prefill_side_channel_port = prefill_side_channel_ports[i]
                prefill_kv_cfg = self._build_kv_transfer_config(
                    role="prefill",
                    engine_id=prefill_engine_id,
                    transfer_backend=transfer_backend,
                    mooncake_protocol=self.config.disaggregation.mooncake_protocol,
                    use_ascend_mooncake_v1=use_ascend_mooncake_v1,
                    kv_port=prefill_side_channel_port,
                    prefill_tp=self._prefill_tp,
                    decode_tp=self._decode_tp,
                )
                # Keep the existing actor name for 1P callers and weight adapters.
                if self._n_prefill == 1:
                    actor_name = f"vllm_server_{self.replica_rank}_0{self.name_suffix}"
                else:
                    actor_name = f"vllm_server_prefill_{self.replica_rank}_{i}_0{self.name_suffix}"
                server = self._spawn_pd_server(
                    role="prefill",
                    workers=self.workers[start:end],
                    node_id=worker_infos[start][0],
                    cuda_visible_devices=self._collect_cuda_devices(worker_infos[start:end]),
                    tp=self._prefill_tp,
                    kv_transfer_config=prefill_kv_cfg,
                    side_channel_host=prefill_host_ip,
                    side_channel_port=prefill_side_channel_port,
                    # GPU Mooncake keeps one bootstrap per P; Ascend V1 uses kv_port instead.
                    mooncake_bootstrap_port=(None if use_ascend_mooncake_v1 else prefill_side_channel_port),
                    actor_name=actor_name,
                    zmq_base_trainer_rank=start,
                )
                self._prefill_servers.append(server)
                # Owned from the moment the actor exists: a later spawn or engine launch
                # can fail, and the caller destroys what this replica launched through it.
                self.servers.append(server)
                prefill_peers.append((server, prefill_side_channel_port, prefill_engine_id))

            for i in range(self._n_decode):
                start = self._n_prefill * self._prefill_tp + i * self._decode_tp
                end = start + self._decode_tp
                workers_i = self.workers[start:end]
                node_id_i = worker_infos[start][0]
                devs_i = self._collect_cuda_devices(worker_infos[start:end])

                decode_side_channel_port = decode_side_channel_ports[i]
                decode_kv_cfg = self._build_kv_transfer_config(
                    role="decode",
                    engine_id=uuid.uuid4().hex,
                    transfer_backend=transfer_backend,
                    mooncake_protocol=self.config.disaggregation.mooncake_protocol,
                    use_ascend_mooncake_v1=use_ascend_mooncake_v1,
                    kv_port=decode_side_channel_port,
                    prefill_tp=self._prefill_tp,
                    decode_tp=self._decode_tp,
                )
                self._decode_servers.append(
                    self._spawn_pd_server(
                        role="decode",
                        workers=workers_i,
                        node_id=node_id_i,
                        cuda_visible_devices=devs_i,
                        tp=self._decode_tp,
                        kv_transfer_config=decode_kv_cfg,
                        side_channel_host=prefill_host_ip,
                        side_channel_port=decode_side_channel_port,
                        mooncake_bootstrap_port=(None if use_ascend_mooncake_v1 else prefill_side_channel_ports[0]),
                        actor_name=f"vllm_server_decode_{self.replica_rank}_{i}{self.name_suffix}",
                        zmq_base_trainer_rank=start,
                    )
                )
                self.servers.append(self._decode_servers[-1])

            # Every server actor is recorded above, prefill handles before decode handles,
            # so address collection still partitions ``servers`` by PD role.
            await asyncio.gather(
                *[
                    server.launch_server.remote(master_address=None, master_port=None, dp_rpc_port=None)
                    for server in self.servers
                ]
            )
        finally:
            if not use_ascend_mooncake_v1:
                await port_owner.__ray_call__.remote(release_pd_ports, reservation_id)

        await asyncio.gather(
            *[
                server.set_pd_peer.remote(
                    decode_peers=self._decode_servers,
                    prefill_side_channel_port=port,
                    prefill_engine_id=engine_id,
                )
                for server, port, engine_id in prefill_peers
            ]
        )

        self._server_handle = self._prefill_servers[0]
        # Every independent engine exposes metrics on both GPU and Ascend.
        addresses = await asyncio.gather(*[server.get_server_address.remote() for server in self.servers])
        self._prefill_server_addresses = [
            self._format_server_address(host, port) for host, port in addresses[: len(self._prefill_servers)]
        ]
        self._decode_server_addresses = [
            self._format_server_address(host, port) for host, port in addresses[len(self._prefill_servers) :]
        ]
        logger.info(
            "vLLMPDReplica rank=%s launched: prefills=%s, decodes=%s",
            self.replica_rank,
            self._prefill_server_addresses,
            self._decode_server_addresses,
        )

    def get_request_server_endpoints(self) -> list[tuple[str, ActorHandle]]:
        """Expose every prefill engine, using addresses collected at startup."""
        return list(zip(self._prefill_server_addresses, self._prefill_servers, strict=True))

    async def collect_prefix_cache_metrics(self, reset_step_counters: bool = True) -> Optional[dict[str, Any]]:
        """Count each prompt once: all prefill engines, never the decode handoff."""
        results = await asyncio.gather(
            *(
                server.collect_prefix_cache_metrics.remote(reset_step_counters=reset_step_counters)
                for server in self._prefill_servers
            )
        )
        snapshots = [snap for snap in results if snap]
        if not snapshots:
            return None
        # Only combine counters available on every reporting engine (including fallback).
        common = set.intersection(*(set(snap) for snap in snapshots)) - {"replica_rank"}
        totals = {key: sum(snap[key] for snap in snapshots) for key in common}
        return {"replica_rank": self.replica_rank, **totals}

    def get_metrics_server_endpoints(self) -> list[tuple[str, dict[str, Any]]]:
        if len(self._prefill_server_addresses) != len(self._prefill_servers):
            raise RuntimeError("PD prefill metrics endpoints are not ready")
        if len(self._decode_server_addresses) != len(self._decode_servers):
            raise RuntimeError("PD decode metrics endpoints are not ready")
        endpoints = []
        for index, address in enumerate(self._prefill_server_addresses):
            if len(self._prefill_servers) == 1:
                replica_label = f"{self.replica_rank}-prefill"
            else:
                replica_label = f"{self.replica_rank}-prefill{index}"
            endpoints.append(
                (
                    address,
                    {
                        "replica": replica_label,
                        "pd_role": "prefill",
                        "pd_index": index,
                    },
                )
            )
        for index, address in enumerate(self._decode_server_addresses):
            endpoints.append(
                (address, {"replica": f"{self.replica_rank}-decode{index}", "pd_role": "decode", "pd_index": index})
            )
        return endpoints

    @staticmethod
    def _is_ascend_platform() -> bool:
        """Follow Verl's existing NPU availability convention."""
        return get_device_name() == "npu"

    @staticmethod
    def _format_server_address(host: str, port: int) -> str:
        return f"[{host}]:{port}" if is_valid_ipv6_address(host) else f"{host}:{port}"

    @staticmethod
    def _collect_cuda_devices(worker_infos) -> str:
        return ",".join(worker_info[1] for worker_info in worker_infos)

    @staticmethod
    def _build_kv_transfer_config(
        role: str,
        engine_id: str,
        transfer_backend: str,
        mooncake_protocol: Optional[str] = None,
        use_ascend_mooncake_v1: bool = False,
        kv_port: Optional[int] = None,
        prefill_tp: Optional[int] = None,
        decode_tp: Optional[int] = None,
    ) -> dict:
        """Assemble vLLM's ``--kv-transfer-config`` payload."""
        role_to_kv_role = {
            "prefill": "kv_producer",
            "decode": "kv_consumer",
        }
        if use_ascend_mooncake_v1:
            if transfer_backend != "mooncake":
                raise ValueError("Ascend PD requires transfer_backend='mooncake'")
            if kv_port is None or prefill_tp is None or decode_tp is None:
                raise ValueError("MooncakeConnectorV1 requires kv_port, prefill_tp, and decode_tp")
            connector = "MooncakeConnectorV1"
        else:
            connector = {
                "nixl": "NixlConnector",
                "mooncake": "MooncakeConnector",
            }[transfer_backend]
        cfg: dict = {
            "kv_connector": connector,
            "kv_role": role_to_kv_role[role],
            "engine_id": engine_id,
            "kv_buffer_device": get_device_name(),
        }
        if use_ascend_mooncake_v1:
            cfg["kv_port"] = kv_port
            cfg["kv_connector_extra_config"] = {
                "prefill": {"dp_size": 1, "tp_size": prefill_tp},
                "decode": {"dp_size": 1, "tp_size": decode_tp},
            }
        elif transfer_backend == "mooncake" and mooncake_protocol:
            cfg["kv_connector_extra_config"] = {"mooncake_protocol": mooncake_protocol}
        return cfg

    def get_weight_transfer_targets(self) -> list[tuple[ActorHandle, int]]:
        """Return (server_handle, world_size) for prefill and every decode server."""
        return [(s, self._prefill_tp) for s in self._prefill_servers] + [
            (s, self._decode_tp) for s in self._decode_servers
        ]

    async def resume_generation(self):
        """Resume engine generation and submission gates on prefill and every decode server."""
        await asyncio.gather(*[server.resume_engine_generation.remote() for server in self.servers])
        await asyncio.gather(*[server.open_submission_gate.remote() for server in self.servers])

    async def sleep(self):
        """Drain every engine, then sleep Mooncake consumers before producers."""
        await asyncio.gather(*[server.wait_for_requests_to_drain.remote() for server in self.servers])
        if self._is_ascend_platform() or self.config.disaggregation.transfer_backend == "mooncake":
            await asyncio.gather(*[server.sleep.remote() for server in self._decode_servers])
            await asyncio.gather(*[server.sleep.remote() for server in self._prefill_servers])
        else:
            await asyncio.gather(*[server.sleep.remote() for server in self.servers])

    async def release_kv_cache(self):
        """Drain and release KV caches on prefill and every decode server."""
        await asyncio.gather(*[server.wait_for_requests_to_drain.remote() for server in self.servers])
        await asyncio.gather(*[server.release_kv_cache.remote() for server in self.servers])

    def _spawn_pd_server(
        self,
        role: str,
        workers: list[ActorHandle],
        node_id: str,
        cuda_visible_devices: str,
        tp: int,
        kv_transfer_config: dict,
        side_channel_host: str,
        side_channel_port: int,
        mooncake_bootstrap_port: Optional[int],
        actor_name: str,
        zmq_base_trainer_rank: int = 0,
    ) -> ActorHandle:
        """Construct one PD ``vLLMHttpServer`` actor."""
        disagg = self.config.disaggregation
        memory_utilization = (
            disagg.prefill_gpu_memory_utilization if role == "prefill" else disagg.decode_gpu_memory_utilization
        )
        role_overrides = disagg.prefill_engine_kwargs if role == "prefill" else disagg.decode_engine_kwargs
        engine_kwargs = copy.deepcopy(self.config.engine_kwargs)
        engine_kwargs["vllm"] = engine_kwargs.get("vllm") or {}
        engine_kwargs["vllm"].update({key: value for key, value in role_overrides.items() if value is not None})
        if memory_utilization is not None:
            # Explicit role fractions must also win in the final vLLM CLI args.
            engine_kwargs["vllm"].pop("gpu-memory-utilization", None)
            engine_kwargs["vllm"]["gpu_memory_utilization"] = memory_utilization
        per_role_config = _dc_replace(
            self.config,
            tensor_model_parallel_size=tp,
            expert_parallel_size=tp if self.config.expert_parallel_size > 1 else 1,
            gpu_memory_utilization=(
                self.config.gpu_memory_utilization if memory_utilization is None else memory_utilization
            ),
            engine_kwargs=engine_kwargs,
        )

        env_vars = {
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
            "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "1",
            "NCCL_CUMEM_ENABLE": "1" if self.config.checkpoint_engine.backend == "vllm_nccl_m2n" else "0",
            "VLLM_NIXL_SIDE_CHANNEL_HOST": side_channel_host,
            "VLLM_NIXL_SIDE_CHANNEL_PORT": str(side_channel_port),
            # Avoid Mooncake TCP port exhaustion under validation concurrency.
            "MC_TCP_ENABLE_CONNECTION_POOL": os.environ.get("MC_TCP_ENABLE_CONNECTION_POOL", "1"),
            "VERL_ZMQ_BASE_TRAINER_RANK": str(zmq_base_trainer_rank),
            "VERL_RAY_JOB_ID": ray.get_runtime_context().get_job_id(),
        }
        # GPU Mooncake uses bootstrap; Ascend V1 handshakes use kv_port.
        if mooncake_bootstrap_port is not None:
            env_vars["VLLM_MOONCAKE_BOOTSTRAP_PORT"] = str(mooncake_bootstrap_port)

        return self.server_class.options(
            scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                node_id=node_id,
                soft=False,
            ),
            runtime_env={"env_vars": env_vars},
            name=actor_name,
            max_concurrency=self.config.ray_actor_max_concurrency,
        ).remote(
            config=per_role_config,
            model_config=self.model_config,
            rollout_mode=self.rollout_mode,
            workers=workers,
            replica_rank=self.replica_rank,
            node_rank=0,
            gpus_per_node=self.gpus_per_replica_node,
            nnodes=1,
            cuda_visible_devices=cuda_visible_devices,
            disaggregation_role=role,
            disaggregation_kv_transfer_config=kv_transfer_config,
        )
