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
"""GPU-free unit tests for vLLM PD disaggregation config + replica plumbing.

Covers Phase 1 of the verl-vllm-pd-disagg series:
  * ``DisaggregationConfig`` validation rules
  * ``RolloutConfig`` post_init coercion + name-vs-disagg.enabled gate
  * ``get_rollout_replica_class("vllm", disaggregation_enabled=True)`` resolves to ``vLLMPDReplica``
  * ``vLLMPDReplica`` config validation paths (NIXL-only, single-node MVP)
  * ``vLLMPDReplica._build_kv_transfer_config`` JSON shape

Phase 2 (NIXL 1P:1D smoke) and Phase 3 (1P:ND scaling) add live Ray-actor and
vLLM-engine tests behind ``@pytest.mark.skipif(not CUDA_AVAILABLE)``.
"""

from __future__ import annotations

from collections import Counter
from unittest.mock import patch

import pytest

from verl.utils.device import get_device_name
from verl.workers.config import DisaggregationConfig, RolloutConfig

# ---------------------------------------------------------------------------
# DisaggregationConfig validation
# ---------------------------------------------------------------------------


def test_disaggregation_defaults_disabled_and_valid():
    cfg = DisaggregationConfig()
    assert cfg.enabled is False
    assert cfg.prefill_replicas == 1
    assert cfg.decode_replicas == 1
    assert cfg.transfer_backend == "nixl"
    assert cfg.bootstrap_port is None
    assert cfg.ib_device is None


def test_disaggregation_enabled_nixl_accepted():
    cfg = DisaggregationConfig(enabled=True, transfer_backend="nixl")
    assert cfg.enabled is True
    assert cfg.transfer_backend == "nixl"


@pytest.mark.parametrize("backend", ["nixl", "mooncake", "ascend", "mori", "fake"])
def test_disaggregation_all_known_backends_pass_config_validation(backend):
    cfg = DisaggregationConfig(enabled=True, transfer_backend=backend)
    assert cfg.transfer_backend == backend


def test_disaggregation_unknown_backend_rejected():
    with pytest.raises(ValueError, match="transfer_backend"):
        DisaggregationConfig(enabled=True, transfer_backend="bogus")


def test_disaggregation_zero_replicas_rejected():
    with pytest.raises(ValueError, match="prefill_replicas"):
        DisaggregationConfig(enabled=True, prefill_replicas=0)
    with pytest.raises(ValueError, match="decode_replicas"):
        DisaggregationConfig(enabled=True, decode_replicas=0)


def test_disaggregation_bad_bootstrap_port_rejected():
    with pytest.raises(ValueError, match="bootstrap_port"):
        DisaggregationConfig(enabled=True, bootstrap_port=70000)


def test_disaggregation_disabled_skips_validation():
    """When enabled=False, even bad values are tolerated (matches YAML defaults)."""
    cfg = DisaggregationConfig(enabled=False, transfer_backend="bogus", bootstrap_port=70000)
    assert cfg.enabled is False


def test_effective_decode_tp_defaults_to_prefill_tp():
    cfg = DisaggregationConfig(enabled=True)
    assert cfg.effective_decode_tp(prefill_tp=4) == 4


def test_effective_decode_tp_respects_override():
    cfg = DisaggregationConfig(enabled=True, decode_tensor_model_parallel_size=2)
    assert cfg.effective_decode_tp(prefill_tp=4) == 2


# ---------------------------------------------------------------------------
# RolloutConfig wiring
# ---------------------------------------------------------------------------


def test_rollout_config_vllm_pd_enabled_ok():
    cfg = RolloutConfig(
        name="vllm",
        disaggregation=DisaggregationConfig(enabled=True),
    )
    assert cfg.disaggregation.enabled is True
    assert cfg.disaggregation.transfer_backend == "nixl"


@pytest.mark.parametrize("name", ["sglang", "vllm"])
def test_rollout_config_pd_enabled_passes_name_gate(name):
    """RolloutConfig accepts ``sglang`` / ``vllm`` when
    ``disaggregation.enabled=True`` — the canonical post-#6117 pattern."""
    cfg = RolloutConfig(
        name=name,
        disaggregation=DisaggregationConfig(enabled=True),
    )
    assert cfg.disaggregation.enabled is True


@pytest.mark.parametrize("name", ["trtllm"])
def test_rollout_config_non_pd_name_rejects_pd(name):
    with pytest.raises(ValueError, match="disaggregation.enabled=True"):
        RolloutConfig(
            name=name,
            disaggregation=DisaggregationConfig(enabled=True),
        )


def test_rollout_config_disabled_pd_works_on_any_backend():
    for name in ("sglang", "vllm", "trtllm"):
        cfg = RolloutConfig(name=name)
        assert cfg.disaggregation.enabled is False


def test_rollout_config_accepts_dict_disaggregation():
    """Hydra/OmegaConf hands the field as a plain dict; post_init must coerce."""
    cfg = RolloutConfig(
        name="vllm",
        disaggregation={"enabled": True, "decode_replicas": 3},
    )
    assert isinstance(cfg.disaggregation, DisaggregationConfig)
    assert cfg.disaggregation.decode_replicas == 3


def test_rollout_config_accepts_dictconfig_disaggregation():
    from omegaconf import OmegaConf

    dc = OmegaConf.create({"enabled": True, "transfer_backend": "nixl", "decode_replicas": 2})
    cfg = RolloutConfig(name="vllm", disaggregation=dc)
    assert isinstance(cfg.disaggregation, DisaggregationConfig)
    assert cfg.disaggregation.decode_replicas == 2


# ---------------------------------------------------------------------------
# Replica dispatcher
# ---------------------------------------------------------------------------


def test_dispatcher_vllm_with_flag_returns_pd_replica():
    """``get_rollout_replica_class('vllm', disaggregation_enabled=True)``
    resolves to ``vLLMPDReplica``; the same name without the flag resolves to
    the colocated ``vLLMReplica``. Mirrors the SGLang dispatch from PR #6117."""
    # Both branches import the vLLM engine modules eagerly, and
    # verl.third_party.vllm raises (not ImportError) when neither vllm nor
    # sglang is installed, as in the CPU-only CI env.
    pytest.importorskip("vllm")
    from verl.workers.rollout.replica import get_rollout_replica_class

    plain_cls = get_rollout_replica_class("vllm", disaggregation_enabled=False)
    pd_cls = get_rollout_replica_class("vllm", disaggregation_enabled=True)
    assert plain_cls.__name__ == "vLLMReplica"
    assert pd_cls.__name__ == "vLLMPDReplica"
    assert issubclass(pd_cls, plain_cls)


# ---------------------------------------------------------------------------
# vLLMPDReplica._build_kv_transfer_config
# ---------------------------------------------------------------------------


def _build_kv_cfg(
    *,
    role: str,
    engine_id: str = "test-eid",
    transfer_backend: str = "nixl",
    mooncake_protocol=None,
    mori_info=None,
):
    # Lazy import: only meaningful when vllm-rollout deps are importable.
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm_rollout.vllm_pd_replica import vLLMPDReplica

    return vLLMPDReplica._build_kv_transfer_config(
        role=role,
        engine_id=engine_id,
        transfer_backend=transfer_backend,
        mooncake_protocol=mooncake_protocol,
        mori_info=mori_info,
    )


def test_build_kv_transfer_config_prefill_role_maps_to_kv_producer():
    cfg = _build_kv_cfg(role="prefill", engine_id="e0")
    assert cfg["kv_connector"] == "NixlConnector"
    assert cfg["kv_role"] == "kv_producer"
    assert cfg["engine_id"] == "e0"
    assert cfg["kv_buffer_device"] == get_device_name()
    assert "kv_connector_extra_config" not in cfg


def test_build_kv_transfer_config_decode_role_maps_to_kv_consumer():
    cfg = _build_kv_cfg(role="decode", engine_id="e1")
    assert cfg["kv_role"] == "kv_consumer"
    assert cfg["engine_id"] == "e1"


@pytest.mark.parametrize("role,expected_role", [("prefill", "kv_producer"), ("decode", "kv_consumer")])
def test_build_kv_transfer_config_mooncake_backend(role, expected_role):
    """Under transfer_backend='mooncake' the connector name must be
    'MooncakeConnector' on both prefill and decode legs. Earlier rev had a
    bug where decode silently fell back to NixlConnector because the
    decode call site forgot to pass transfer_backend through."""
    cfg = _build_kv_cfg(role=role, transfer_backend="mooncake")
    assert cfg["kv_connector"] == "MooncakeConnector"
    assert cfg["kv_role"] == expected_role


@pytest.mark.parametrize("mode,expected", [("read", "true"), ("write", "false")])
def test_build_kv_transfer_config_mori_mode(mode, expected):
    info = {"host": "h", "handshake_port": 1, "notify_port": 2, "tp_size": 1, "backend": "xgmi", "mode": mode}
    cfg = _build_kv_cfg(role="prefill", transfer_backend="mori", mori_info=info)
    assert cfg["kv_connector_extra_config"]["read_mode"] == expected


def test_disaggregation_config_mori_mode_default_and_validation():
    assert DisaggregationConfig(enabled=True, transfer_backend="mori").mori_mode == "read"
    with pytest.raises(ValueError, match="mori_mode"):
        DisaggregationConfig(enabled=True, transfer_backend="mori", mori_mode="push")


@pytest.mark.parametrize("role,expected_role", [("prefill", "kv_producer"), ("decode", "kv_consumer")])
def test_build_kv_transfer_config_mori_backend(role, expected_role):
    info = {
        "host": "10.0.0.1",
        "handshake_port": 6301,
        "notify_port": 6105,
        "tp_size": 1,
        "backend": "xgmi",
        "mode": "read",
    }
    cfg = _build_kv_cfg(role=role, transfer_backend="mori", mori_info=info)
    assert cfg["kv_connector"] == "MoRIIOConnector"
    assert cfg["kv_role"] == expected_role
    extra = cfg["kv_connector_extra_config"]
    # No proxy: empty proxy_ip disables MoRI's discovery heartbeat.
    assert extra["proxy_ip"] == ""
    assert extra["host_ip"] == "10.0.0.1"
    assert extra["handshake_port"] == "6301"
    assert extra["notify_port"] == "6105"
    assert extra["backend"] == "xgmi"


def test_disaggregation_config_rejects_bad_mori_backend():
    with pytest.raises(ValueError, match="mori_backend"):
        DisaggregationConfig(enabled=True, transfer_backend="mori", mori_backend="tcp")


def test_build_kv_transfer_config_mooncake_protocol_pinned():
    """``mooncake_protocol`` lands in ``kv_connector_extra_config`` so vLLM's
    MooncakeConnector pins the requested transport instead of taking the
    upstream default ``"rdma"`` (which silently falls back to TCP on hosts
    without an RDMA NIC)."""
    cfg = _build_kv_cfg(role="prefill", transfer_backend="mooncake", mooncake_protocol="nvlink")
    assert cfg["kv_connector_extra_config"] == {"mooncake_protocol": "nvlink"}


def test_build_kv_transfer_config_mooncake_protocol_omitted_when_none():
    """When ``mooncake_protocol`` is not supplied, the field is absent so vLLM
    keeps its own default. Useful for the NIXL path where the field is moot."""
    cfg = _build_kv_cfg(role="prefill", transfer_backend="mooncake", mooncake_protocol=None)
    assert "kv_connector_extra_config" not in cfg


def test_build_kv_transfer_config_mooncake_protocol_ignored_for_nixl():
    """``mooncake_protocol`` is meaningful only for the Mooncake connector;
    the NIXL connector ignores it (UCX picks transport on its own)."""
    cfg = _build_kv_cfg(role="prefill", transfer_backend="nixl", mooncake_protocol="nvlink")
    assert "kv_connector_extra_config" not in cfg


@pytest.mark.parametrize("protocol", ["nvlink", "local", "rdma", "tcp"])
def test_disagg_config_accepts_known_mooncake_protocols(protocol):
    DisaggregationConfig(enabled=True, transfer_backend="mooncake", mooncake_protocol=protocol)


def test_disagg_config_rejects_unknown_mooncake_protocol():
    with pytest.raises(ValueError, match="mooncake_protocol"):
        DisaggregationConfig(enabled=True, transfer_backend="mooncake", mooncake_protocol="bogus")


def test_disagg_config_default_mooncake_protocol_is_nvlink():
    """Default to ``nvlink`` so single-node PD on H100/H200 actually uses the
    NVLink fabric. vLLM's upstream Mooncake default is ``rdma``, which on a
    no-RDMA rack silently falls back to TCP loopback."""
    assert DisaggregationConfig().mooncake_protocol == "nvlink"


# ---------------------------------------------------------------------------
# vLLMPDReplica.__init__ validation paths
#
# We bypass the parent ``vLLMReplica.__init__`` (which calls ``ray.remote``)
# because that's a Phase-2 integration concern; here we only probe the new
# validation block that vLLMPDReplica adds on top.
# ---------------------------------------------------------------------------


def _make_pd_config(**overrides) -> RolloutConfig:
    disagg = DisaggregationConfig(
        enabled=overrides.pop("enabled", True),
        prefill_replicas=overrides.pop("prefill_replicas", 1),
        decode_replicas=overrides.pop("decode_replicas", 1),
        transfer_backend=overrides.pop("transfer_backend", "nixl"),
        decode_tensor_model_parallel_size=overrides.pop("decode_tensor_model_parallel_size", None),
        ib_device=overrides.pop("ib_device", None),
    )
    return RolloutConfig(
        name="vllm",
        tensor_model_parallel_size=overrides.pop("tensor_model_parallel_size", 1),
        data_parallel_size=overrides.pop("data_parallel_size", 1),
        disaggregation=disagg,
        **overrides,
    )


@pytest.fixture
def patched_replica_cls():
    """Patch parent ``vLLMReplica.__init__`` so we can exercise the PD validation
    in isolation (no Ray, no vLLMHttpServer remote-class construction)."""
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm_rollout import vllm_pd_replica as mod

    def _stub_super_init(self, replica_rank, config, model_config, gpus_per_node, *_a, **_kw):
        # Faithful subset of RolloutReplica + vLLMReplica state needed by
        # vLLMPDReplica.__init__ to run its validation block.
        from verl.utils.config import omega_conf_to_dataclass

        self.replica_rank = replica_rank
        self.config = omega_conf_to_dataclass(config)
        self.model_config = model_config
        self.gpus_per_node = gpus_per_node
        self.world_size = self.config.tensor_model_parallel_size * self.config.data_parallel_size
        self.gpus_per_replica_node = min(gpus_per_node, self.world_size)
        self.nnodes = max(1, self.world_size // self.gpus_per_replica_node)
        self.name_suffix = ""
        self.workers = []
        self.servers = []
        self.server_class = None  # ray.remote(vLLMHttpServer) is Phase 2 territory
        self._server_address = None
        self._server_handle = None

    with patch.object(mod.vLLMReplica, "__init__", _stub_super_init):
        yield mod.vLLMPDReplica


def test_pd_replica_init_happy_path_1p1d(patched_replica_cls):
    cfg = _make_pd_config()
    replica = patched_replica_cls(
        replica_rank=0,
        config=cfg,
        model_config=None,
        gpus_per_node=8,
    )
    assert replica._n_prefill == 1
    assert replica._n_decode == 1
    assert replica._prefill_tp == 1
    assert replica._decode_tp == 1
    assert replica.world_size == 2  # 1 prefill + 1 decode
    assert replica._prefill_servers == [] and replica._decode_servers == []


def test_pd_replica_init_happy_path_1p3d(patched_replica_cls):
    cfg = _make_pd_config(decode_replicas=3)
    replica = patched_replica_cls(
        replica_rank=0,
        config=cfg,
        model_config=None,
        gpus_per_node=8,
    )
    assert replica._n_decode == 3
    assert replica.world_size == 4


def test_pd_replica_init_accepts_tp_gt_1(patched_replica_cls):
    """TP>1 per PD engine works as long as the worker_group footprint adds
    up. Each worker independently computes its socket key as
    base + self.local_rank (see utils.py::_get_zmq_handle), so the single
    per-actor VERL_ZMQ_BASE_TRAINER_RANK env covers all TP-ranks of that
    actor."""
    cfg = _make_pd_config(
        tensor_model_parallel_size=2,
        decode_tensor_model_parallel_size=2,
        decode_replicas=2,
    )
    replica = patched_replica_cls(replica_rank=0, config=cfg, model_config=None, gpus_per_node=8)
    # prefill_tp=2 + decode_replicas=2 * decode_tp=2 = 6 GPUs
    assert replica.world_size == 6
    assert replica._prefill_tp == 2
    assert replica._decode_tp == 2


def test_pd_replica_init_accepts_mooncake(patched_replica_cls):
    """Mooncake is now an accepted transfer_backend (requires
    `mooncake-transfer-engine` pip pkg at runtime in the engine actor)."""
    cfg = _make_pd_config(transfer_backend="mooncake")
    replica = patched_replica_cls(replica_rank=0, config=cfg, model_config=None, gpus_per_node=8)
    assert replica.config.disaggregation.transfer_backend == "mooncake"


def test_pd_replica_init_rejects_unsupported_backend(patched_replica_cls):
    cfg = _make_pd_config(transfer_backend="ascend")
    with pytest.raises(NotImplementedError, match="transfer_backend in"):
        patched_replica_cls(replica_rank=0, config=cfg, model_config=None, gpus_per_node=8)


def test_pd_replica_init_accepts_mori_without_sleep_mode(patched_replica_cls):
    cfg = _make_pd_config(transfer_backend="mori", enable_sleep_mode=False, free_cache_engine=False)
    replica = patched_replica_cls(replica_rank=0, config=cfg, model_config=None, gpus_per_node=8)
    assert replica.config.disaggregation.transfer_backend == "mori"
    assert replica.config.disaggregation.mori_backend == "xgmi"


def test_pd_replica_mori_ports_are_fixed_blocks_outside_ephemeral_range(patched_replica_cls):
    """MoRI binds its ports minutes after reservation, so they must not come from the ephemeral range."""
    cfg = _make_pd_config(transfer_backend="mori", enable_sleep_mode=False, free_cache_engine=False, decode_replicas=2)
    replica = patched_replica_cls(replica_rank=0, config=cfg, model_config=None, gpus_per_node=8)
    replica.name_suffix = ""
    socks: list = []
    try:
        infos = [replica._reserve_mori_ports("127.0.0.1", 2, socks, server_index=i) for i in range(3)]
    finally:
        for sock in socks:
            sock.close()
        replica._unlock_mori_slot()
    used: set[int] = set()
    for info in infos:
        # MoRI binds handshake_port + tp_rank and notify_port + tp_rank.
        ports = {info[key] + tp_rank for key in ("handshake_port", "notify_port") for tp_rank in range(2)}
        assert len(ports) == 4 and all(20000 <= port < 30000 for port in ports)
        assert not (ports & used)
        used |= ports


@pytest.mark.parametrize(
    "enable_sleep_mode,free_cache_engine", [(True, True), (True, False), (False, True)], ids=["both", "sleep", "free"]
)
def test_pd_replica_init_mori_rejects_sleep_mode(patched_replica_cls, enable_sleep_mode, free_cache_engine):
    """vLLM sleep mode puts the KV cache in VMM memory, which MoRI-IO cannot export; free_cache_engine
    puts the engines to sleep between steps."""
    cfg = _make_pd_config(
        transfer_backend="mori", enable_sleep_mode=enable_sleep_mode, free_cache_engine=free_cache_engine
    )
    with pytest.raises(ValueError, match="enable_sleep_mode=False and rollout.free_cache_engine=False"):
        patched_replica_cls(replica_rank=0, config=cfg, model_config=None, gpus_per_node=8)


def test_pd_replica_mori_port_slot_stays_reserved_after_probe_sockets_close(patched_replica_cls):
    """MoRI binds its ports long after the probe sockets are closed. A second replica (or job) that
    starts on the same host in that window must still get a different port block."""
    cfg = _make_pd_config(transfer_backend="mori", enable_sleep_mode=False, free_cache_engine=False)
    first = patched_replica_cls(replica_rank=0, config=cfg, model_config=None, gpus_per_node=8)
    second = patched_replica_cls(replica_rank=0, config=cfg, model_config=None, gpus_per_node=8)
    first.name_suffix = second.name_suffix = ""
    try:
        socks: list = []
        first_info = first._reserve_mori_ports("127.0.0.1", 2, socks, server_index=0)
        for sock in socks:
            sock.close()  # released before launch, as in launch_servers
        socks = []
        second_info = second._reserve_mori_ports("127.0.0.1", 2, socks, server_index=0)
        for sock in socks:
            sock.close()
        assert first._mori_slot != second._mori_slot
        assert abs(first_info["handshake_port"] - second_info["handshake_port"]) >= 32 * 16
        # Servers of one replica share its slot.
        socks = []
        third_info = first._reserve_mori_ports("127.0.0.1", 2, socks, server_index=1)
        for sock in socks:
            sock.close()
        assert third_info["handshake_port"] == first_info["handshake_port"] + 32
    finally:
        first._unlock_mori_slot()
        second._unlock_mori_slot()


class _RecordingServer:
    """Stands in for a PD server actor handle: records the order of lifecycle calls."""

    def __init__(self, name, calls):
        self._name, self._calls = name, calls

    def __getattr__(self, method):
        outer = self

        class _Remote:
            def remote(self, *args, **kwargs):
                async def _call():
                    outer._calls.append((outer._name, method))

                return _call()

        return _Remote()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,engine_call,final_call",
    [
        ("resume_generation", "resume_engine_generation", "open_submission_gate"),
        ("sleep", "wait_for_requests_to_drain", "sleep"),
        ("release_kv_cache", "wait_for_requests_to_drain", "release_kv_cache"),
    ],
)
async def test_pd_replica_lifecycle_reaches_every_engine(patched_replica_cls, method, engine_call, final_call):
    """Prefill and decode servers each own an engine, so engine-level lifecycle calls go to all of
    them (a plain replica only addresses servers[0]), and before the per-server final call."""
    r = patched_replica_cls(0, _make_pd_config(decode_replicas=2), None, 8)
    calls = []
    r.servers = [_RecordingServer(name, calls) for name in ("prefill", "decode0", "decode1")]
    r._prefill_servers, r._decode_servers = r.servers[:1], r.servers[1:]

    await getattr(r, method)()

    engine_calls = [name for name, m in calls if m == engine_call]
    assert sorted(engine_calls) == ["decode0", "decode1", "prefill"]
    if final_call != engine_call:
        last_engine = max(i for i, (_, m) in enumerate(calls) if m == engine_call)
        first_final = min(i for i, (_, m) in enumerate(calls) if m == final_call)
        assert last_engine < first_final
    final = [name for name, m in calls if m == final_call]
    assert sorted(final[-3:]) == ["decode0", "decode1", "prefill"]
    if method == "resume_generation":
        # the prefill gate (the only one clients reach) opens after every decode gate
        assert final[-1] == "prefill"


def test_pd_replica_init_rejects_multi_prefill(patched_replica_cls):
    cfg = _make_pd_config(prefill_replicas=2)
    with pytest.raises(NotImplementedError, match="prefill_replicas=1"):
        patched_replica_cls(replica_rank=0, config=cfg, model_config=None, gpus_per_node=8)


def test_pd_replica_init_rejects_dp_gt_1(patched_replica_cls):
    cfg = _make_pd_config(data_parallel_size=2)
    with pytest.raises(NotImplementedError, match="data_parallel_size=1"):
        patched_replica_cls(replica_rank=0, config=cfg, model_config=None, gpus_per_node=8)


def test_pd_replica_init_rejects_oversized_world(patched_replica_cls):
    cfg = _make_pd_config(decode_replicas=8)  # 1 + 8 = 9 GPUs needed
    with pytest.raises(NotImplementedError, match="single-node only"):
        patched_replica_cls(replica_rank=0, config=cfg, model_config=None, gpus_per_node=8)


def test_pd_replica_init_requires_disaggregation_enabled(patched_replica_cls):
    cfg = _make_pd_config(enabled=False)
    # RolloutConfig validation lets `name='vllm'` + `enabled=False` through
    # (that's the colocated path). But constructing vLLMPDReplica directly
    # without disagg.enabled is invalid — class-level assertion guards.
    with pytest.raises(AssertionError, match="disaggregation.enabled=True"):
        patched_replica_cls(replica_rank=0, config=cfg, model_config=None, gpus_per_node=8)


# ---------------------------------------------------------------------------
# vLLMHttpServer PD dispatch (Phase 2)
#
# We only need a minimal stub that carries the dispatch state — neither the
# real engine nor a Ray cluster. ``_select_decode_peer`` and ``_pd_dispatch``
# are unbound methods on vLLMHttpServer; the stub supplies the few attributes
# they read.
# ---------------------------------------------------------------------------


class _DispatchStub:
    """Minimal vLLMHttpServer-like instance for unbound-method tests."""

    def __init__(self, decode_peers, role="prefill", connector="NixlConnector"):
        self._disaggregation_role = role
        self._pd_decode_peers = list(decode_peers)
        self._pd_peer_idx = 0
        # Used by _pd_dispatch to branch between NIXL (read kv_transfer_params
        # back from prefill) and Mooncake (construct it locally from prefill
        # engine_id + bootstrap addr).
        self._disaggregation_kv_transfer_config = {"kv_connector": connector}
        self._pd_prefill_engine_id = "eid-prefill"
        self._pd_prefill_side_channel_host = "127.0.0.1"
        self._pd_prefill_side_channel_port = 5559

    def _select_decode_peer(self):
        # Borrow the real implementation to keep the stub aligned with
        # production rotation semantics — _pd_dispatch's behavior must not
        # depend on the test's peer-selection policy.
        from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

        return vLLMHttpServer._select_decode_peer(self)


def _import_http_server():
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

    return vLLMHttpServer


def test_select_decode_peer_round_robin_cycles():
    server_cls = _import_http_server()
    stub = _DispatchStub(decode_peers=["peer0", "peer1", "peer2"])
    picks = [server_cls._select_decode_peer(stub) for _ in range(7)]
    assert picks == ["peer0", "peer1", "peer2", "peer0", "peer1", "peer2", "peer0"]
    # Internal counter advances exactly once per call.
    assert stub._pd_peer_idx == 7


def test_select_decode_peer_idx_sticks_to_session():
    """MoRI-IO dispatch keeps every turn of a session on the same decode peer (prefix-cache reuse)."""
    server_cls = _import_http_server()
    stub = _DispatchStub(decode_peers=["peer0", "peer1", "peer2"])
    picks = {sid: {server_cls._select_decode_peer_idx(stub, sid) for _ in range(5)} for sid in ("a", "b", "c", "d")}
    assert all(len(p) == 1 for p in picks.values())
    assert stub._pd_peer_idx == 0  # sticky picks do not advance the round-robin counter
    assert [server_cls._select_decode_peer_idx(stub)[1] for _ in range(3)] == ["peer0", "peer1", "peer2"]


def test_select_decode_peer_single_peer_returns_same():
    server_cls = _import_http_server()
    stub = _DispatchStub(decode_peers=["only_peer"])
    assert all(server_cls._select_decode_peer(stub) == "only_peer" for _ in range(5))


def test_select_decode_peer_distribution_balanced_at_32_with_3_peers():
    """Lock in the empirical Phase-3a observation: 32 sequential dispatches
    across 3 decode peers land in an exact (floor, ceil) split of (10, 11),
    spread of 1. Catches accidental drift away from strict cycle (e.g., a
    future change that randomizes for cache-locality but loses balance)."""
    server_cls = _import_http_server()
    stub = _DispatchStub(decode_peers=["peer0", "peer1", "peer2"])
    counts = Counter(server_cls._select_decode_peer(stub) for _ in range(32))
    assert sorted(counts.values()) == [10, 11, 11], (
        f"expected (10, 11, 11) hit counts under strict round-robin, got {dict(counts)}"
    )
    assert max(counts.values()) - min(counts.values()) <= 1


def _make_moriio_stub(decode_peer, read_mode: bool):
    """_DispatchStub wired for the MoRI-IO path (peer addresses + read/write mode)."""
    server_cls = _import_http_server()
    stub = _DispatchStub(decode_peers=[decode_peer], connector="MoRIIOConnector")
    stub._disaggregation_kv_transfer_config["kv_connector_extra_config"] = {
        "read_mode": "true" if read_mode else "false"
    }
    stub._pd_prefill_mori_info = {"host": "10.0.0.1", "handshake_port": 20000, "notify_port": 20016, "tp_size": 2}
    stub._submission_paused = False
    stub._rejecting = False
    stub.global_steps = 3
    stub._wait_for_open_gate = lambda request_id: server_cls._wait_for_open_gate(stub, request_id)
    stub._aborted_output = lambda: server_cls._aborted_output(stub)
    stub._check_same_weights = lambda *a: server_cls._check_same_weights(stub, *a)
    stub._pd_decode_mori_infos = [{"host": "10.0.0.2", "handshake_port": 20032, "notify_port": 20048, "tp_size": 2}]
    stub._select_decode_peer_idx = lambda session_id=None: server_cls._select_decode_peer_idx(stub, session_id)
    stub._moriio_read_mode = lambda: server_cls._moriio_read_mode(stub)
    stub._pd_dispatch_moriio = lambda *a, **kw: server_cls._pd_dispatch_moriio(stub, *a, **kw)
    stub._pd_join_write_legs = lambda *a, **kw: server_cls._pd_join_write_legs(stub, *a, **kw)
    stub._cancel_remote_leg = server_cls._cancel_remote_leg
    return server_cls, stub


@pytest.mark.asyncio
@pytest.mark.parametrize("read_mode", [True, False])
async def test_pd_dispatch_moriio_read_and_write_modes(read_mode):
    """READ mode forwards the prefill leg's block ids to the decode leg; WRITE mode sends the
    decode leg without them. Both legs always carry the peer's MoRI-IO address."""
    from unittest.mock import MagicMock

    from verl.workers.rollout.replica import TokenOutput

    decode_peer = MagicMock()
    decode_peer.generate.remote = MagicMock(return_value=_make_awaitable_token_output([7, 8, 9]))
    prefill_calls = []

    async def fake_generate(prompt_ids, sampling_params, request_id, **kw):
        prefill_calls.append({"sampling_params": dict(sampling_params), "request_id": request_id, **kw})
        returned = {"remote_engine_id": "eid-p", "remote_block_ids": [[3, 4]], "transfer_id": "tx-from-prefill"}
        return TokenOutput(token_ids=[1], stop_reason="completed", extra_fields={"kv_transfer_params": returned})

    server_cls, stub = _make_moriio_stub(decode_peer, read_mode)
    stub.generate = fake_generate

    caller_sp = {"max_tokens": 64, "stop_token_ids": [2], "min_tokens": 4}
    result = await server_cls._pd_dispatch(stub, [1, 2, 3], caller_sp, "req", session_id="s1")
    assert result.token_ids == [7, 8, 9]

    prefill = prefill_calls[0]
    assert prefill["sampling_params"]["max_tokens"] == 1
    # the prefill token must be length-capped, never EOS/stop-terminated, or no KV is handed over
    assert prefill["sampling_params"]["ignore_eos"] is True
    assert "stop_token_ids" not in prefill["sampling_params"] and "min_tokens" not in prefill["sampling_params"]
    assert prefill["request_id"] == "req_P"
    assert prefill["kv_transfer_params"]["do_remote_decode"] is True
    assert prefill["kv_transfer_params"]["remote_host"] == "10.0.0.2"
    assert prefill["kv_transfer_params"]["remote_handshake_port"] == 20032

    decode_args, decode_kwargs = decode_peer.generate.remote.call_args
    assert decode_args[1] == caller_sp and decode_args[2] == "req_D"
    decode_kv = decode_kwargs["kv_transfer_params"]
    assert decode_kv["do_remote_prefill"] is True
    assert decode_kv["remote_host"] == "10.0.0.1" and decode_kv["remote_notify_port"] == 20016
    if read_mode:
        assert decode_kv["remote_block_ids"] == [[3, 4]]
        assert decode_kv["remote_engine_id"] == "eid-p"
        assert decode_kv["transfer_id"] == "tx-from-prefill"
    else:
        assert decode_kv["remote_block_ids"] is None
        assert decode_kv["transfer_id"] == prefill["kv_transfer_params"]["transfer_id"]


def _aborted_token_output():
    from verl.workers.rollout.replica import TokenOutput

    return TokenOutput(token_ids=[], stop_reason="aborted", extra_fields={"global_steps": 3})


@pytest.mark.asyncio
async def test_pd_dispatch_moriio_read_mode_returns_aborted_prefill():
    """A READ-mode prefill leg aborted by a weight sync yields the aborted output, not an error,
    and the decode leg is never sent."""
    from unittest.mock import MagicMock

    decode_peer = MagicMock()

    async def fake_generate(prompt_ids, sampling_params, request_id, **kw):
        return _aborted_token_output()

    server_cls, stub = _make_moriio_stub(decode_peer, read_mode=True)
    stub.generate = fake_generate

    result = await server_cls._pd_dispatch(stub, [1, 2, 3], {"max_tokens": 64}, "req", session_id="s1")
    assert result.stop_reason == "aborted"
    decode_peer.generate.remote.assert_not_called()


def _make_write_mode_stub_with_pending_decode():
    """WRITE-mode stub whose decode leg stays pending until ``_cancel_remote_leg`` cancels it."""
    import asyncio
    from unittest.mock import MagicMock

    decode_future = asyncio.get_event_loop().create_future()
    decode_peer = MagicMock()
    decode_peer.generate.remote = MagicMock(return_value=decode_future)
    server_cls, stub = _make_moriio_stub(decode_peer, read_mode=False)
    cancelled = []

    def cancel_remote_leg(ref):
        cancelled.append(ref)
        if not ref.done():
            ref.set_exception(RuntimeError("task cancelled"))

    stub._cancel_remote_leg = cancel_remote_leg
    return server_cls, stub, decode_future, cancelled


@pytest.mark.asyncio
async def test_pd_dispatch_moriio_write_mode_aborted_prefill_cancels_decode():
    """WRITE mode: when the prefill leg is aborted, the decode leg (waiting for KV that will never
    be pushed) is cancelled and the request comes back aborted."""
    server_cls, stub, decode_future, cancelled = _make_write_mode_stub_with_pending_decode()

    async def fake_generate(prompt_ids, sampling_params, request_id, **kw):
        return _aborted_token_output()

    stub.generate = fake_generate
    result = await server_cls._pd_dispatch(stub, [1, 2, 3], {"max_tokens": 64}, "req", session_id="s1")
    assert result.stop_reason == "aborted"
    assert cancelled == [decode_future]


@pytest.mark.asyncio
async def test_pd_dispatch_moriio_write_mode_failed_prefill_cancels_decode_and_raises():
    server_cls, stub, decode_future, cancelled = _make_write_mode_stub_with_pending_decode()

    async def fake_generate(prompt_ids, sampling_params, request_id, **kw):
        raise ValueError("prefill failed")

    stub.generate = fake_generate
    with pytest.raises(ValueError, match="prefill failed"):
        await server_cls._pd_dispatch(stub, [1, 2, 3], {"max_tokens": 64}, "req", session_id="s1")
    assert cancelled == [decode_future]


@pytest.mark.asyncio
async def test_pd_dispatch_moriio_write_mode_aborted_decode_cancels_prefill():
    """WRITE mode: when the decode leg is rejected or aborted first, the prefill leg (waiting for
    the decode leg's block ids) is cancelled and the decode leg's aborted output is returned."""
    import asyncio
    from unittest.mock import MagicMock

    decode_peer = MagicMock()

    async def aborted_decode():
        return _aborted_token_output()

    decode_peer.generate.remote = MagicMock(return_value=aborted_decode())
    server_cls, stub = _make_moriio_stub(decode_peer, read_mode=False)
    prefill_cancelled = asyncio.Event()

    async def fake_generate(prompt_ids, sampling_params, request_id, **kw):
        try:
            await asyncio.Event().wait()  # waits for block ids that never come
        except asyncio.CancelledError:
            prefill_cancelled.set()
            raise

    stub.generate = fake_generate
    result = await server_cls._pd_dispatch(stub, [1, 2, 3], {"max_tokens": 64}, "req", session_id="s1")
    assert result.stop_reason == "aborted"
    assert prefill_cancelled.is_set()


def test_drop_expandable_segments_keeps_other_allocator_options():
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm_rollout.vllm_async_server import _drop_expandable_segments

    env = {
        "PYTORCH_ALLOC_CONF": "max_split_size_mb:512,expandable_segments:True",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_HIP_ALLOC_CONF": "garbage_collection_threshold:0.8",
        "OTHER": "expandable_segments:True",
    }
    _drop_expandable_segments(env)
    assert env == {
        "PYTORCH_ALLOC_CONF": "max_split_size_mb:512",
        "PYTORCH_HIP_ALLOC_CONF": "garbage_collection_threshold:0.8",
        "OTHER": "expandable_segments:True",
    }


@pytest.mark.asyncio
async def test_pd_dispatch_routes_prefill_leg_then_decode_peer():
    """End-to-end shape of ``_pd_dispatch``: prefill leg sets max_tokens=1 +
    do_remote_decode, decode leg gets the prefill's kv_transfer_params."""
    from unittest.mock import MagicMock

    server_cls = _import_http_server()

    # Mock decode peer (Ray actor handle): peer.generate.remote(...) returns
    # a TokenOutput-shaped result.
    decode_peer = MagicMock()
    expected_decode_token_ids = [10, 20, 30]
    decode_peer.generate.remote = MagicMock(return_value=_make_awaitable_token_output(expected_decode_token_ids))

    # Stub server.generate: returns a TokenOutput with kv_transfer_params in
    # extra_fields, simulating the response NixlConnector populates.
    server_decode_kv = {
        "do_remote_prefill": True,
        "remote_engine_id": "eid-prefill",
        "remote_block_ids": [0, 1, 2],
        "remote_host": "10.0.0.1",
        "remote_port": 5559,
        "remote_request_id": "req-foo_P",
        "tp_size": 1,
    }
    captured_prefill_calls = []

    async def fake_generate(prompt_ids, sampling_params, request_id, **kw):
        captured_prefill_calls.append({"sampling_params": dict(sampling_params), "request_id": request_id, **kw})
        from verl.workers.rollout.replica import TokenOutput

        return TokenOutput(
            token_ids=[42],
            stop_reason="completed",
            extra_fields={"kv_transfer_params": server_decode_kv},
        )

    stub = _DispatchStub(decode_peers=[decode_peer])
    stub.generate = fake_generate

    result = await server_cls._pd_dispatch(
        stub,
        prompt_ids=[1, 2, 3],
        sampling_params={"max_tokens": 64, "temperature": 0.0},
        request_id="req-foo",
    )

    # Prefill leg was called once with max_tokens=1 + do_remote_decode params.
    assert len(captured_prefill_calls) == 1
    pcall = captured_prefill_calls[0]
    assert pcall["request_id"] == "req-foo_P"
    assert pcall["sampling_params"]["max_tokens"] == 1
    # `transfer_id` is added unconditionally (Mooncake requires it; NIXL
    # ignores it). Check the other two flags but allow the extra field.
    assert pcall["kv_transfer_params"]["do_remote_decode"] is True
    assert pcall["kv_transfer_params"]["do_remote_prefill"] is False
    assert "transfer_id" in pcall["kv_transfer_params"]

    # Decode peer was called with full sampling_params + the prefill's kv_transfer_params.
    decode_peer.generate.remote.assert_called_once()
    dkw = decode_peer.generate.remote.call_args
    # generate(prompt_ids, sampling_params, request_id, **kw); first three are positional.
    assert dkw.args[0] == [1, 2, 3]
    assert dkw.args[1]["max_tokens"] == 64  # NOT clamped to 1 on decode leg
    assert dkw.args[2] == "req-foo_D"
    assert dkw.kwargs["kv_transfer_params"] == server_decode_kv
    assert dkw.kwargs["priority"] == 0

    assert result.token_ids == expected_decode_token_ids


@pytest.mark.asyncio
async def test_pd_dispatch_mooncake_constructs_decode_kv_params_locally():
    """Under Mooncake, prefill's request_finished returns (_, None) — no
    kv_transfer_params come back. _pd_dispatch must instead construct decode
    kv_transfer_params from the prefill state set by set_pd_peer (engine_id +
    bootstrap addr), preserving transfer_id across the two legs."""
    from unittest.mock import MagicMock

    server_cls = _import_http_server()

    decode_peer = MagicMock()
    decode_peer.generate.remote = MagicMock(return_value=_make_awaitable_token_output([7]))
    captured_prefill = []

    async def fake_generate(prompt_ids, sampling_params, request_id, **kw):
        captured_prefill.append(kw["kv_transfer_params"])
        from verl.workers.rollout.replica import TokenOutput

        # Mooncake's prefill response carries no kv_transfer_params.
        return TokenOutput(token_ids=[42], stop_reason="completed", extra_fields={})

    stub = _DispatchStub(decode_peers=[decode_peer], connector="MooncakeConnector")
    stub.generate = fake_generate

    await server_cls._pd_dispatch(
        stub,
        prompt_ids=[1, 2],
        sampling_params={"max_tokens": 16, "temperature": 0.0},
        request_id="req-mc",
    )

    assert len(captured_prefill) == 1
    pkv = captured_prefill[0]
    assert pkv["do_remote_decode"] is True
    transfer_id = pkv["transfer_id"]

    decode_peer.generate.remote.assert_called_once()
    dkw = decode_peer.generate.remote.call_args
    dkv = dkw.kwargs["kv_transfer_params"]
    assert dkv["do_remote_prefill"] is True
    assert dkv["do_remote_decode"] is False
    assert dkv["remote_engine_id"] == stub._pd_prefill_engine_id
    assert dkv["remote_bootstrap_addr"] == f"http://127.0.0.1:{stub._pd_prefill_side_channel_port}"
    # transfer_id must match across legs so prefill and decode rendezvous.
    assert dkv["transfer_id"] == transfer_id


@pytest.mark.asyncio
async def test_pd_dispatch_raises_when_prefill_returns_no_kv_params():
    """Sanity: if NixlConnector silently produced no kv_transfer_params, fail
    fast rather than handing an empty dict to the decode peer."""
    server_cls = _import_http_server()
    from verl.workers.rollout.replica import TokenOutput

    async def empty_prefill(prompt_ids, sampling_params, request_id, **kw):
        return TokenOutput(token_ids=[0], stop_reason="completed", extra_fields={})

    stub = _DispatchStub(decode_peers=["peer0"])
    stub.generate = empty_prefill

    with pytest.raises(RuntimeError, match="no kv_transfer_params"):
        await server_cls._pd_dispatch(
            stub,
            prompt_ids=[1],
            sampling_params={"max_tokens": 8},
            request_id="req-bare",
        )


def _make_awaitable_token_output(token_ids):
    """Wrap a TokenOutput in an awaitable so the test can ``await`` the
    decode_peer.generate.remote(...) MagicMock return value."""
    from verl.workers.rollout.replica import TokenOutput

    out = TokenOutput(token_ids=token_ids, stop_reason="completed")

    async def _coro():
        return out

    return _coro()


@pytest.mark.asyncio
async def test_pd_dispatch_moriio_read_mode_cancel_drops_decode_leg():
    """READ mode: when the caller is cancelled while the decode leg runs, the decode leg is
    cancelled on its peer instead of running to completion."""
    import asyncio
    from unittest.mock import MagicMock

    from verl.workers.rollout.replica import TokenOutput

    never = asyncio.get_event_loop().create_future()
    decode_peer = MagicMock()
    decode_peer.generate.remote = MagicMock(return_value=never)

    async def fake_generate(prompt_ids, sampling_params, request_id, **kw):
        returned = {"remote_engine_id": "eid-p", "remote_block_ids": [[3, 4]], "transfer_id": "tx"}
        return TokenOutput(token_ids=[1], stop_reason="completed", extra_fields={"kv_transfer_params": returned})

    server_cls, stub = _make_moriio_stub(decode_peer, read_mode=True)
    stub.generate = fake_generate
    cancelled = []
    stub._cancel_remote_leg = cancelled.append

    task = asyncio.ensure_future(server_cls._pd_dispatch(stub, [1, 2, 3], {"max_tokens": 64}, "req"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled == [never]


@pytest.mark.asyncio
@pytest.mark.parametrize("read_mode", [True, False])
async def test_pd_dispatch_moriio_legs_on_different_weights_come_back_aborted(read_mode):
    """A request whose prefill and decode legs ran on different weight versions (it straddled a weight
    sync) must not be returned as a normal completion: the decode used old-weight KV."""
    import asyncio
    from unittest.mock import MagicMock

    from verl.workers.rollout.replica import TokenOutput

    decode_out = TokenOutput(token_ids=[7, 8], stop_reason="completed", extra_fields={"global_steps": 4})

    async def _decode():
        return decode_out

    decode_peer = MagicMock()
    decode_peer.generate.remote = MagicMock(return_value=asyncio.ensure_future(_decode()))

    async def fake_generate(prompt_ids, sampling_params, request_id, **kw):
        returned = {"remote_engine_id": "eid-p", "remote_block_ids": [[3, 4]], "transfer_id": "tx"}
        return TokenOutput(
            token_ids=[1], stop_reason="length", extra_fields={"kv_transfer_params": returned, "global_steps": 3}
        )

    server_cls, stub = _make_moriio_stub(decode_peer, read_mode)
    stub.generate = fake_generate
    result = await server_cls._pd_dispatch(stub, [1, 2, 3], {"max_tokens": 64}, "req")
    assert result.stop_reason == "aborted" and result.token_ids == []


@pytest.mark.asyncio
async def test_pd_dispatch_moriio_waits_for_the_prefill_gate_before_starting_any_leg():
    """While the prefill server's gate is closed (weight sync), a PD request starts neither leg; it
    starts both once the gate opens. A rejecting gate returns it as aborted."""
    import asyncio
    from unittest.mock import MagicMock

    from verl.workers.rollout.replica import TokenOutput

    decode_peer = MagicMock()
    decode_peer.generate.remote = MagicMock(return_value=_make_awaitable_token_output([7, 8, 9]))
    started = []

    async def fake_generate(prompt_ids, sampling_params, request_id, **kw):
        started.append(request_id)
        returned = {"remote_engine_id": "eid-p", "remote_block_ids": [[3, 4]], "transfer_id": "tx"}
        return TokenOutput(token_ids=[1], stop_reason="length", extra_fields={"kv_transfer_params": returned})

    server_cls, stub = _make_moriio_stub(decode_peer, read_mode=True)
    stub.generate = fake_generate
    stub._submission_paused = True
    stub._resume_event = asyncio.Event()

    task = asyncio.ensure_future(server_cls._pd_dispatch(stub, [1, 2, 3], {"max_tokens": 64}, "req"))
    await asyncio.sleep(0.05)
    assert not started and not decode_peer.generate.remote.called
    stub._submission_paused = False
    stub._resume_event.set()
    assert (await task).token_ids == [7, 8, 9]
    assert started == ["req_P"]

    stub._submission_paused = True
    stub._rejecting = True
    assert (await server_cls._pd_dispatch(stub, [1, 2, 3], {"max_tokens": 64}, "req2")).stop_reason == "aborted"
    assert started == ["req_P"]
