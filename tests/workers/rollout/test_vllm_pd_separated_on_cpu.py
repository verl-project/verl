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
"""GPU-free unit tests for separated (cross-card) vLLM PD disaggregation.

Covers ``rollout.disaggregation.deployment='separated'``:
  * ``DisaggregationConfig`` / ``RolloutConfig`` validation
  * replica class dispatch (``vLLMSeparatedPDReplica``)
  * ``vLLMSeparatedPDReplica`` role/TP/footprint validation
  * ``PDTransport`` planning and decode KV-parameter assembly
  * separated-PD weight-update transaction ordering (pause / publish / continue)
"""

from __future__ import annotations

import asyncio
import types
from unittest.mock import patch

import pytest

from verl.workers.config import DisaggregationConfig, RolloutConfig
from verl.workers.rollout.pd_transport import (
    PDEndpoint,
    PDGenerationPlan,
    PDTransport,
    build_pd_decode_kv_params,
    continue_pd_server_groups,
    pause_pd_server_groups,
    pd_session_index_for_request,
    publish_pd_server_version,
    separated_pd_enabled,
)
from verl.workers.rollout.replica import get_rollout_replica_class

from test_pd_contracts_on_cpu import MANAGER, _load_functions

# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------


def test_disaggregation_defaults_to_replica_deployment():
    cfg = DisaggregationConfig()
    assert cfg.deployment == "replica"
    assert cfg.quiesce_timeout_s > 0
    assert cfg.request_timeout_s > 0


def test_disaggregation_accepts_separated_deployment():
    cfg = DisaggregationConfig(enabled=True, deployment="separated")
    assert cfg.deployment == "separated"


def test_disaggregation_rejects_unknown_deployment():
    with pytest.raises(ValueError, match="deployment"):
        DisaggregationConfig(enabled=True, deployment="sidecar")


@pytest.mark.parametrize("field", ["quiesce_timeout_s", "request_timeout_s"])
@pytest.mark.parametrize("value", [0, -1.0])
def test_disaggregation_rejects_non_positive_timeouts(field, value):
    with pytest.raises(ValueError, match=field):
        DisaggregationConfig(enabled=True, **{field: value})


def test_rollout_config_accepts_vllm_separated():
    cfg = RolloutConfig(
        name="vllm",
        disaggregation=DisaggregationConfig(enabled=True, deployment="separated"),
    )
    assert cfg.disaggregation.deployment == "separated"


def test_rollout_config_separated_requires_vllm():
    with pytest.raises(ValueError, match="only supported with"):
        RolloutConfig(
            name="sglang",
            disaggregation=DisaggregationConfig(enabled=True, deployment="separated"),
        )


def test_rollout_config_separated_rejects_data_parallel():
    with pytest.raises(ValueError, match="data_parallel_size=1"):
        RolloutConfig(
            name="vllm",
            data_parallel_size=2,
            disaggregation=DisaggregationConfig(enabled=True, deployment="separated"),
        )


# ---------------------------------------------------------------------------
# Replica dispatch
# ---------------------------------------------------------------------------


def test_replica_dispatch_separated_returns_separated_replica():
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm.vllm_pd_replica import vLLMPDReplica
    from verl.workers.rollout.vllm.vllm_pd_separated import vLLMSeparatedPDReplica

    assert get_rollout_replica_class("vllm", disaggregation_enabled=True) is vLLMPDReplica
    assert (
        get_rollout_replica_class("vllm", disaggregation_enabled=True, deployment="separated")
        is vLLMSeparatedPDReplica
    )


def test_separated_pd_enabled_checks_flag_and_deployment():
    separated = types.SimpleNamespace(enabled=True, deployment="separated")
    replica = types.SimpleNamespace(enabled=True, deployment="replica")
    disabled = types.SimpleNamespace(enabled=False, deployment="separated")
    assert separated_pd_enabled(types.SimpleNamespace(disaggregation=separated)) is True
    assert separated_pd_enabled(types.SimpleNamespace(disaggregation=replica)) is False
    assert separated_pd_enabled(types.SimpleNamespace(disaggregation=disabled)) is False
    assert separated_pd_enabled(None) is False


# ---------------------------------------------------------------------------
# vLLMSeparatedPDReplica.__init__ validation
# ---------------------------------------------------------------------------


def _make_separated_config(**overrides) -> RolloutConfig:
    disagg = DisaggregationConfig(
        enabled=overrides.pop("enabled", True),
        deployment=overrides.pop("deployment", "separated"),
        prefill_replicas=overrides.pop("prefill_replicas", 2),
        decode_replicas=overrides.pop("decode_replicas", 2),
        transfer_backend=overrides.pop("transfer_backend", "mooncake"),
        decode_tensor_model_parallel_size=overrides.pop("decode_tensor_model_parallel_size", None),
        prefill_gpu_memory_utilization=overrides.pop("prefill_gpu_memory_utilization", None),
        decode_gpu_memory_utilization=overrides.pop("decode_gpu_memory_utilization", None),
        prefill_engine_kwargs=overrides.pop("prefill_engine_kwargs", {}),
        decode_engine_kwargs=overrides.pop("decode_engine_kwargs", {}),
    )
    return RolloutConfig(
        name="vllm",
        tensor_model_parallel_size=overrides.pop("tensor_model_parallel_size", 2),
        data_parallel_size=overrides.pop("data_parallel_size", 1),
        disaggregation=disagg,
        **overrides,
    )


@pytest.fixture
def patched_separated_replica_cls():
    """Patch parent ``vLLMReplica.__init__`` so the separated validation can run without Ray."""
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm import vllm_pd_separated as mod

    def _stub_super_init(self, replica_rank, config, model_config, gpus_per_node, *_a, **_kw):
        from verl.utils.misc.config import omega_conf_to_dataclass

        self.replica_rank = replica_rank
        self.config = omega_conf_to_dataclass(config)
        self.model_config = model_config
        self.gpus_per_node = gpus_per_node
        self.world_size = self.config.tensor_model_parallel_size
        self.gpus_per_replica_node = min(gpus_per_node, self.world_size)
        self.nnodes = max(1, self.world_size // self.gpus_per_replica_node)
        self.name_suffix = ""
        self.workers = []
        self.servers = []
        self.server_class = None
        self._server_address = None
        self._server_handle = None

    with patch.object(mod.vLLMReplica, "__init__", _stub_super_init):
        yield mod.vLLMSeparatedPDReplica


def test_separated_replica_prefill_and_decode_footprint(patched_separated_replica_cls):
    cfg = _make_separated_config(
        tensor_model_parallel_size=2,
        decode_tensor_model_parallel_size=4,
    )
    prefill = patched_separated_replica_cls(
        replica_rank=0, config=cfg, model_config=None, gpus_per_node=8, role="prefill"
    )
    decode = patched_separated_replica_cls(
        replica_rank=1, config=cfg, model_config=None, gpus_per_node=8, role="decode"
    )
    assert prefill.pd_role == "prefill"
    assert prefill.world_size == prefill.gpus_per_replica_node == 2
    assert prefill.nnodes == 1
    assert decode.pd_role == "decode"
    assert decode.world_size == decode.gpus_per_replica_node == 4
    assert decode.nnodes == 1
    assert prefill._prefill_tp == 2 and prefill._decode_tp == 4


def test_separated_replica_applies_role_memory_and_engine_kwargs(patched_separated_replica_cls):
    cfg = _make_separated_config(
        tensor_model_parallel_size=2,
        decode_tensor_model_parallel_size=2,
        prefill_gpu_memory_utilization=0.5,
        decode_gpu_memory_utilization=0.7,
        prefill_engine_kwargs={"max_num_seqs": 16},
        decode_engine_kwargs={"max_num_seqs": 32},
    )
    prefill = patched_separated_replica_cls(
        replica_rank=0, config=cfg, model_config=None, gpus_per_node=8, role="prefill"
    )
    decode = patched_separated_replica_cls(
        replica_rank=1, config=cfg, model_config=None, gpus_per_node=8, role="decode"
    )
    assert prefill.config.gpu_memory_utilization == 0.5
    assert prefill.config.engine_kwargs["vllm"]["max_num_seqs"] == 16
    assert decode.config.gpu_memory_utilization == 0.7
    assert decode.config.engine_kwargs["vllm"]["max_num_seqs"] == 32


def test_separated_replica_rejects_invalid_role(patched_separated_replica_cls):
    cfg = _make_separated_config()
    with pytest.raises(ValueError, match="role must be"):
        patched_separated_replica_cls(replica_rank=0, config=cfg, model_config=None, role="router")


def test_separated_replica_requires_separated_deployment(patched_separated_replica_cls):
    cfg = _make_separated_config(deployment="replica")
    with pytest.raises(ValueError, match="deployment='separated'"):
        patched_separated_replica_cls(replica_rank=0, config=cfg, model_config=None)


def test_separated_replica_rejects_unsupported_backend(patched_separated_replica_cls):
    cfg = _make_separated_config(transfer_backend="mori")
    with pytest.raises(NotImplementedError, match="transfer_backend"):
        patched_separated_replica_cls(replica_rank=0, config=cfg, model_config=None)


def test_separated_replica_rejects_engine_larger_than_node(patched_separated_replica_cls):
    cfg = _make_separated_config(tensor_model_parallel_size=4)
    with pytest.raises(NotImplementedError, match="gpus_per_node=2"):
        patched_separated_replica_cls(
            replica_rank=0, config=cfg, model_config=None, gpus_per_node=2, role="prefill"
        )


# ---------------------------------------------------------------------------
# PDTransport planning and decode KV parameters
# ---------------------------------------------------------------------------


def test_transport_plan_pins_session_to_one_pd_pair():
    prefill = [PDEndpoint(address=f"p{i}:8000", role="prefill") for i in range(2)]
    decode = [PDEndpoint(address=f"d{i}:8001", role="decode") for i in range(2)]
    transport = PDTransport(prefill=prefill, decode=decode)
    plan_a = transport.plan(5)
    plan_b = transport.plan(5)
    assert isinstance(plan_a, PDGenerationPlan)
    assert plan_a == plan_b
    assert plan_a.prefill is prefill[1] and plan_a.decode is decode[1]
    assert pd_session_index_for_request("session-a") == pd_session_index_for_request("session-a")


def test_build_pd_decode_kv_params_nixl_passthrough():
    endpoint = PDEndpoint(address="p:8000", role="prefill", kv_connector="NixlConnector")
    plan = PDGenerationPlan(prefill=endpoint, decode=PDEndpoint(address="d:8001", role="decode"))
    metadata = {"remote_block_ids": [[0, 1]], "remote_engine_id": "e0", "transfer_id": "t0"}
    prefill_out = types.SimpleNamespace(extra_fields={"kv_transfer_params": metadata})
    params = build_pd_decode_kv_params(prefill_out, plan, "NixlConnector", "t1")
    assert params == metadata


def test_build_pd_decode_kv_params_nixl_requires_prefill_metadata():
    endpoint = PDEndpoint(address="p:8000", role="prefill", kv_connector="NixlConnector")
    plan = PDGenerationPlan(prefill=endpoint, decode=PDEndpoint(address="d:8001", role="decode"))
    prefill_out = types.SimpleNamespace(extra_fields={})
    with pytest.raises(RuntimeError, match="no kv_transfer_params"):
        build_pd_decode_kv_params(prefill_out, plan, "NixlConnector", "t1")


def test_build_pd_decode_kv_params_gpu_mooncake_uses_endpoint():
    endpoint = PDEndpoint(
        address="p:8000",
        role="prefill",
        engine_id="eid",
        side_channel_host="10.0.0.2",
        side_channel_port=5559,
        kv_connector="MooncakeConnector",
    )
    plan = PDGenerationPlan(prefill=endpoint, decode=PDEndpoint(address="d:8001", role="decode"))
    prefill_out = types.SimpleNamespace(extra_fields={})
    params = build_pd_decode_kv_params(prefill_out, plan, "MooncakeConnector", "tid")
    assert params == {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_engine_id": "eid",
        "remote_bootstrap_addr": "http://10.0.0.2:5559",
        "transfer_id": "tid",
    }


@pytest.mark.parametrize("connector", ["MooncakeConnectorV1", "MooncakeConnectorV2"])
def test_build_pd_decode_kv_params_ascend_mooncake_uses_prefill_blocks(connector):
    endpoint = PDEndpoint(
        address="p:8000",
        role="prefill",
        engine_id="eid",
        side_channel_host="10.0.0.2",
        side_channel_port=5559,
        kv_connector=connector,
    )
    plan = PDGenerationPlan(prefill=endpoint, decode=PDEndpoint(address="d:8001", role="decode"))
    prefill_out = types.SimpleNamespace(
        extra_fields={"kv_transfer_params": {"remote_block_ids": [[1, 2]], "remote_engine_id": "eid"}}
    )
    params = build_pd_decode_kv_params(prefill_out, plan, connector, "tid")
    assert params["do_remote_prefill"] is True
    assert params["do_remote_decode"] is False
    assert params["remote_engine_id"] == "eid"
    assert params["remote_bootstrap_addr"] == "http://10.0.0.2:5559"
    assert params["transfer_id"] == "tid"


@pytest.mark.parametrize("connector", ["MooncakeConnectorV1", "MooncakeConnectorV2"])
def test_build_pd_decode_kv_params_ascend_mooncake_empty_blocks_falls_back_to_local_decode(connector):
    endpoint = PDEndpoint(
        address="p:8000",
        role="prefill",
        engine_id="eid",
        side_channel_host="10.0.0.2",
        side_channel_port=5559,
        kv_connector=connector,
    )
    plan = PDGenerationPlan(prefill=endpoint, decode=PDEndpoint(address="d:8001", role="decode"))
    prefill_out = types.SimpleNamespace(extra_fields={"kv_transfer_params": {"remote_block_ids": []}})
    params = build_pd_decode_kv_params(prefill_out, plan, connector, "tid")
    assert params["do_remote_prefill"] is False
    assert params["do_remote_decode"] is False


# ---------------------------------------------------------------------------
# LLMServerManager separated-PD pool planning
# ---------------------------------------------------------------------------


def _make_rollout_config_for_plan(**overrides):
    disagg = types.SimpleNamespace(
        prefill_replicas=overrides.pop("prefill_replicas", 2),
        decode_replicas=overrides.pop("decode_replicas", 2),
        decode_tensor_model_parallel_size=overrides.pop("decode_tensor_model_parallel_size", None),
    )
    return types.SimpleNamespace(
        tensor_model_parallel_size=overrides.pop("tensor_model_parallel_size", 2),
        n_gpus_per_node=overrides.pop("n_gpus_per_node", 8),
        nnodes=overrides.pop("nnodes", 1),
        disaggregation=disagg,
    )


def test_plan_separated_pd_replicas_sizes_to_budget():
    plan = _load_functions(MANAGER, ["_plan_separated_pd_replicas"], "LLMServerManager")._plan_separated_pd_replicas
    num_replicas, roles = plan(_make_rollout_config_for_plan())
    assert num_replicas == 4
    assert roles == ["prefill", "prefill", "decode", "decode"]


def test_plan_separated_pd_replicas_supports_asymmetric_tp():
    plan = _load_functions(MANAGER, ["_plan_separated_pd_replicas"], "LLMServerManager")._plan_separated_pd_replicas
    cfg = _make_rollout_config_for_plan(
        tensor_model_parallel_size=2,
        decode_tensor_model_parallel_size=4,
        prefill_replicas=2,
        decode_replicas=1,
        n_gpus_per_node=8,
    )
    num_replicas, roles = plan(cfg)
    assert num_replicas == 3
    assert roles == ["prefill", "prefill", "decode"]


def test_plan_separated_pd_replicas_rejects_budget_mismatch():
    plan = _load_functions(MANAGER, ["_plan_separated_pd_replicas"], "LLMServerManager")._plan_separated_pd_replicas
    cfg = _make_rollout_config_for_plan(n_gpus_per_node=16)
    with pytest.raises(ValueError, match="exactly 8 GPUs"):
        plan(cfg)


# ---------------------------------------------------------------------------
# Weight-update transaction ordering (pause / publish / continue)
# ---------------------------------------------------------------------------


class _ServerHandle:
    def __init__(self, name, events, fail_quiesce=False):
        self.name = name
        self.events = events
        self.fail_quiesce = fail_quiesce
        self.pd_freeze_generation = types.SimpleNamespace(remote=self._freeze)
        self.pd_quiesce_generation = types.SimpleNamespace(remote=self._quiesce)
        self.pd_interrupt_requests = types.SimpleNamespace(remote=self._interrupt)
        self.pd_publish_policy_version = types.SimpleNamespace(remote=self._publish)
        self.resume_generation = types.SimpleNamespace(remote=self._resume)

    async def _freeze(self):
        self.events.append(("freeze", self.name))

    async def _quiesce(self, timeout):
        if self.fail_quiesce:
            raise RuntimeError(f"quiesce failed on {self.name}")
        self.events.append(("quiesce", self.name))

    async def _interrupt(self, request_ids=None):
        self.events.append(("interrupt", self.name))
        return {"aborted_count": 0}

    async def _publish(self, version):
        self.events.append(("publish", self.name, version))

    async def _resume(self):
        self.events.append(("resume", self.name))


def test_pause_pd_server_groups_freezes_prefill_then_quiesces_prefill_then_decode():
    events = []
    prefill = [_ServerHandle("p0", events), _ServerHandle("p1", events)]
    decode = [_ServerHandle("d0", events), _ServerHandle("d1", events)]
    asyncio.run(pause_pd_server_groups(prefill, decode, timeout=5.0, interrupt_interval=0.001))

    freezes = [i for i, e in enumerate(events) if e[0] == "freeze"]
    quiesces = [e[1] for e in events if e[0] == "quiesce"]
    interrupts = {e[1] for e in events if e[0] == "interrupt"}
    assert len(freezes) == 2 and max(freezes) < next(i for i, e in enumerate(events) if e[0] == "quiesce")
    assert quiesces == ["p0", "p1", "d0", "d1"]
    assert interrupts == {"d0", "d1"}


def test_pause_pd_server_groups_freezes_decode_on_failure():
    events = []
    prefill = [_ServerHandle("p0", events, fail_quiesce=True)]
    decode = [_ServerHandle("d0", events)]
    with pytest.raises(RuntimeError, match="quiesce failed"):
        asyncio.run(pause_pd_server_groups(prefill, decode, timeout=5.0, interrupt_interval=0.001))
    assert ("freeze", "d0") in events


def test_pause_pd_server_groups_requires_both_roles():
    events = []
    with pytest.raises(ValueError, match="both prefill and decode"):
        asyncio.run(pause_pd_server_groups([_ServerHandle("p0", events)], [], timeout=5.0))


def test_publish_pd_server_version_sets_every_server():
    events = []
    prefill = [_ServerHandle("p0", events)]
    decode = [_ServerHandle("d0", events)]
    asyncio.run(publish_pd_server_version(prefill, decode, 7))
    assert ("publish", "p0", 7) in events
    assert ("publish", "d0", 7) in events


def test_continue_pd_server_groups_resumes_decode_before_prefill():
    events = []
    prefill = [_ServerHandle("p0", events)]
    decode = [_ServerHandle("d0", events)]
    asyncio.run(continue_pd_server_groups(prefill, decode))
    resumes = [e[1] for e in events if e[0] == "resume"]
    assert resumes == ["d0", "p0"]
