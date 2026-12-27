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
"""SGLang PD-disaggregated replica: 1 prefill + N decode servers per replica,
asymmetric TP supported. MVP: prefill_replicas=1, whole replica on one node."""

import asyncio
import logging
import os
import uuid
from dataclasses import replace as _dc_replace
from typing import Optional

import ray
from omegaconf import DictConfig
from ray.actor import ActorHandle

from verl.utils.distributed.device import is_torch_npu_available
from verl.utils.distributed.net_utils import is_valid_ipv6_address
from verl.workers.config import RolloutConfig
from verl.workers.rollout.pd_ports import release_pd_ports, reserve_bootstrap_port
from verl.workers.rollout.sglang.async_sglang_server import (
    SGLangReplica,
    visible_devices_keyword,
)

logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)


class SGLangPDReplica(SGLangReplica):
    """Replica that runs SGLang in prefill-decode disaggregated mode."""

    def __init__(
        self,
        replica_rank: int,
        config: RolloutConfig,
        model_config: DictConfig,
        gpus_per_node: int = 8,
        is_reward_model: bool = False,
        is_teacher_model: bool = False,
    ):
        super().__init__(
            replica_rank,
            config,
            model_config,
            gpus_per_node,
            is_reward_model,
            is_teacher_model,
        )
        disagg = self.config.disaggregation
        assert disagg.enabled, "SGLangPDReplica requires rollout.disaggregation.enabled=True"

        if disagg.prefill_replicas != 1:
            raise NotImplementedError(f"prefill_replicas=1 only (got {disagg.prefill_replicas})")
        self._n_prefill = disagg.prefill_replicas
        self._n_decode = disagg.decode_replicas

        self._prefill_tp = self.config.tensor_model_parallel_size
        # Inline decode_tp default: OmegaConf/Ray serialization drops dataclass methods.
        self._decode_tp = (
            disagg.decode_tensor_model_parallel_size
            if disagg.decode_tensor_model_parallel_size is not None
            else self._prefill_tp
        )

        pd_world_size = self._prefill_tp + self._n_decode * self._decode_tp
        if pd_world_size > gpus_per_node:
            raise NotImplementedError(
                f"PD replica needs {pd_world_size} GPUs but gpus_per_node={gpus_per_node}; "
                f"use more replicas to span nodes"
            )

        if self.config.data_parallel_size != 1:
            raise NotImplementedError(f"data_parallel_size=1 only (got {self.config.data_parallel_size})")
        self.world_size = pd_world_size
        self.gpus_per_replica_node = min(self.gpus_per_node, self.world_size)
        assert self.world_size % self.gpus_per_replica_node == 0
        self.nnodes = self.world_size // self.gpus_per_replica_node

        self._prefill_servers: list[ActorHandle] = []
        self._decode_servers: list[ActorHandle] = []
        self._prefill_server_address: Optional[str] = None
        self._decode_server_addresses: list[str] = []
        self._bootstrap_port: Optional[int] = None

    async def launch_servers(self):
        assert len(self.workers) == self.world_size
        assert not is_torch_npu_available(check_device=False), "PD on NPU not validated"

        worker_infos = await asyncio.gather(
            *[
                worker.__ray_call__.remote(
                    lambda self: (
                        ray.get_runtime_context().get_node_id(),
                        os.environ[visible_devices_keyword],
                        ray.util.get_node_ip_address().strip("[]"),
                    )
                )
                for worker in self.workers
            ]
        )

        prefill_end = self._prefill_tp
        prefill_workers = self.workers[0:prefill_end]
        prefill_node_id = worker_infos[0][0]
        prefill_devs = self._collect_cuda_devices(worker_infos[0:prefill_end])

        bootstrap_port = self.config.disaggregation.bootstrap_port
        reservation_id = uuid.uuid4().hex
        if bootstrap_port is None:
            # The bootstrap server listens on the prefill node. Its worker holds the port
            # there until the engines have started, so no other process can take it first.
            bootstrap_port = await prefill_workers[0].__ray_call__.remote(
                reserve_bootstrap_port, reservation_id, worker_infos[0][2]
            )
        self._bootstrap_port = bootstrap_port

        try:
            [prefill_server] = await self._launch_one(
                role="prefill",
                workers=prefill_workers,
                node_id=prefill_node_id,
                cuda_visible_devices=prefill_devs,
                bootstrap_port=self._bootstrap_port,
                tp=self._prefill_tp,
                actor_name=f"sglang_server_{self.replica_rank}_0",
            )
            self._prefill_servers = [prefill_server]

            prefill_address, prefill_port = await prefill_server.get_server_address.remote()

            def _fmt(addr, port):
                return f"[{addr}]:{port}" if is_valid_ipv6_address(addr) else f"{addr}:{port}"

            self._prefill_server_address = _fmt(prefill_address, prefill_port)

            self._decode_servers = []
            self._decode_server_addresses = []
            for i in range(self._n_decode):
                start = self._prefill_tp + i * self._decode_tp
                end = start + self._decode_tp
                workers_i = self.workers[start:end]
                node_id_i = worker_infos[start][0]
                devs_i = self._collect_cuda_devices(worker_infos[start:end])

                [decode_server] = await self._launch_one(
                    role="decode",
                    workers=workers_i,
                    node_id=node_id_i,
                    cuda_visible_devices=devs_i,
                    bootstrap_port=self._bootstrap_port,
                    tp=self._decode_tp,
                    actor_name=f"sglang_server_decode_{self.replica_rank}_{i}",
                )
                self._decode_servers.append(decode_server)

                d_addr, d_port = await decode_server.get_server_address.remote()
                self._decode_server_addresses.append(_fmt(d_addr, d_port))

            self._server_address = self._prefill_server_address
            self._server_handle = prefill_server

            await prefill_server.set_pd_peer.remote(list(self._decode_servers), prefill_address)
        except BaseException:
            # The launch error is on its way out. The reservation is still given back, so that
            # a retry can bind the port, but a release that fails on its own (its worker may be
            # the reason the launch failed) must not take the launch error's place.
            await self._release_bootstrap_port(prefill_workers[0], reservation_id, raise_on_failure=False)
            raise
        await self._release_bootstrap_port(prefill_workers[0], reservation_id, raise_on_failure=True)

        logger.info(
            f"SGLangPDReplica rank={self.replica_rank} launched: "
            f"prefill={self._prefill_server_address}, "
            f"decodes=[{', '.join(self._decode_server_addresses)}], "
            f"bootstrap_port={self._bootstrap_port}"
        )

    def get_endpoint_descriptors(self, pool_name: str = "default") -> list[object]:
        """Return typed handle-free descriptors for both prefill and decode engines."""
        from verl.workers.rollout.service_contracts import EndpointDescriptor, EndpointState, ServerRole

        prefill_addresses = [self._prefill_server_address] if self._prefill_server_address else []
        if len(prefill_addresses) != len(self._prefill_servers):
            raise RuntimeError("SGLang PD prefill endpoint descriptors are not ready")
        if len(self._decode_server_addresses) != len(self._decode_servers):
            raise RuntimeError("SGLang PD decode endpoint descriptors are not ready")
        kv_endpoint = None
        if self._prefill_server_address and self._bootstrap_port is not None:
            if self._prefill_server_address.startswith("["):
                host = self._prefill_server_address.rsplit("]:", 1)[0] + "]"
            else:
                host = self._prefill_server_address.rsplit(":", 1)[0]
            kv_endpoint = f"{host}:{self._bootstrap_port}"
        descriptors: list[EndpointDescriptor] = []
        for index, address in enumerate(prefill_addresses):
            descriptors.append(
                EndpointDescriptor(
                    server_id=address,
                    role=ServerRole.PREFILL,
                    pool_name=pool_name,
                    replica_rank=self.replica_rank,
                    state=EndpointState.READY,
                    http_address=address,
                    kv_endpoint=kv_endpoint,
                    metadata={"pd_role": "prefill", "pd_index": index, "backend": "sglang"},
                )
            )
        for index, address in enumerate(self._decode_server_addresses):
            decode_meta: dict[str, object] = {"pd_role": "decode", "pd_index": index, "backend": "sglang"}
            if kv_endpoint is not None:
                decode_meta["bootstrap_endpoint"] = kv_endpoint
            descriptors.append(
                EndpointDescriptor(
                    server_id=address,
                    role=ServerRole.DECODE,
                    pool_name=pool_name,
                    replica_rank=self.replica_rank,
                    state=EndpointState.READY,
                    http_address=address,
                    kv_endpoint=None,
                    metadata=decode_meta,
                )
            )
        return descriptors

    async def _release_bootstrap_port(self, worker, reservation_id: str, *, raise_on_failure: bool) -> None:
        """Give the bootstrap port back that ``launch_servers`` reserved on ``worker``.

        Args:
            worker: The prefill worker that holds the reservation.
            reservation_id: Id of the reservation to release.
            raise_on_failure: Set after a launch that succeeded: the reservation has to be
                gone then, or the port stays taken for every later launch of the replica.
                Cleared while a launch error is on its way out.
        """
        if self.config.disaggregation.bootstrap_port is not None:
            return
        try:
            await worker.__ray_call__.remote(release_pd_ports, reservation_id)
        except Exception:
            if raise_on_failure:
                raise
            logger.warning(
                f"SGLangPDReplica rank={self.replica_rank}: failed to release the bootstrap port "
                f"reservation {reservation_id}:",
                exc_info=True,
            )

    @staticmethod
    def _collect_cuda_devices(worker_infos) -> str:
        devs = set()
        for worker_info in worker_infos:
            for d in worker_info[1].split(","):
                if d.strip():
                    devs.add(int(d))
        return ",".join(str(d) for d in sorted(devs))

    async def _launch_one(
        self,
        role: str,
        workers: list[ActorHandle],
        node_id: str,
        cuda_visible_devices: str,
        bootstrap_port: int,
        tp: int,
        actor_name: str,
    ) -> list[ActorHandle]:
        base_gpu_id = 0
        if os.environ.get(f"RAY_EXPERIMENTAL_NOSET_{visible_devices_keyword}", None):
            base_gpu_id = (0 + self.replica_rank * self.world_size) % self.gpus_per_node

        pool_config = _dc_replace(self.config, tensor_model_parallel_size=tp)

        server = self.server_class.options(
            scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                node_id=node_id, soft=False
            ),
            runtime_env={"env_vars": {f"RAY_EXPERIMENTAL_NOSET_{visible_devices_keyword}": "1"}},
            name=actor_name,
            max_concurrency=self.config.ray_actor_max_concurrency,
        ).remote(
            config=pool_config,
            model_config=self.model_config,
            rollout_mode=self.rollout_mode,
            workers=workers,
            replica_rank=self.replica_rank,
            node_rank=0,
            nnodes=1,
            cuda_visible_devices=cuda_visible_devices,
            base_gpu_id=base_gpu_id,
            disaggregation_role=role,
            disaggregation_bootstrap_port=bootstrap_port,
        )
        # The replica owns the server from the moment its actor exists, so that the
        # caller can also find and destroy it when the launch below fails.
        self.servers.append(server)
        await server.launch_server.remote(master_address=None, master_port=None)
        return [server]
