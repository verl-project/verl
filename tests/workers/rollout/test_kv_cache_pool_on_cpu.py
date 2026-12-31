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
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from omegaconf import OmegaConf
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from verl.workers.config.kv_cache_pool import KVCachePoolConfig, MooncakeMasterConfig
from verl.workers.rollout.vllm.kv_cache_pool import (
    _MASTER_EXIT_HOOKS,
    MooncakeMasterActor,
    MooncakeMasterProcess,
    _set_death_signal,
    _stop_master_on_exit,
    build_kv_transfer_config,
    build_mooncake_json,
    build_mooncake_master_cmd,
    build_pd_kv_transfer_config,
    build_pd_store_connector_config,
    materialize_mooncake_config,
    mooncake_json_path,
    mooncake_json_path_for_pool,
    probe_tcp,
    setup_kv_cache_pool,
)


def test_mooncake_json_path_differs_when_payload_differs():
    payload = build_mooncake_json(KVCachePoolConfig().mooncake_store, "10.0.0.1:50051", is_npu=False)
    larger = build_mooncake_json(
        KVCachePoolConfig(mooncake_store={"global_segment_size": "8GB"}).mooncake_store,
        "10.0.0.1:50051",
        is_npu=False,
    )
    assert mooncake_json_path("job-1", payload) != mooncake_json_path("job-1", larger)


def test_gpu_json_keys():
    cfg = KVCachePoolConfig()
    data = build_mooncake_json(mooncake_store=cfg.mooncake_store, master_address="10.0.0.1:50051", is_npu=False)
    assert set(data) == {
        "mode",
        "metadata_server",
        "master_server_address",
        "global_segment_size",
        "local_buffer_size",
        "protocol",
        "device_name",
    }


def test_gpu_json_honors_protocol_and_device_name():
    cfg = KVCachePoolConfig(mooncake_store={"protocol": "tcp", "device_name": "mlx5_0"})
    data = build_mooncake_json(mooncake_store=cfg.mooncake_store, master_address="10.0.0.1:50051", is_npu=False)
    assert data["protocol"] == "tcp"
    assert data["device_name"] == "mlx5_0"


def test_npu_json_pins_protocol_and_device_name():
    cfg = KVCachePoolConfig(mooncake_store={"protocol": "tcp", "device_name": "mlx5_0"})
    data = build_mooncake_json(mooncake_store=cfg.mooncake_store, master_address="10.0.0.1:50051", is_npu=True)
    assert data["protocol"] == "ascend"
    assert data["device_name"] == ""


def test_gpu_multiconnector_prefill():
    pool = KVCachePoolConfig(enabled=True)
    cfg = build_pd_kv_transfer_config(
        role="prefill",
        engine_id="e0",
        kv_buffer_device="cuda",
        transfer_backend="mooncake",
        mooncake_protocol="nvlink",
        use_ascend_mooncake=False,
        kv_port=1,
        prefill_tp=4,
        decode_tp=2,
        kv_cache_pool=pool,
    )
    assert cfg["kv_connector"] == "MultiConnector"
    assert cfg["kv_role"] == "kv_producer"
    p2p, store = cfg["kv_connector_extra_config"]["connectors"]
    assert p2p["kv_connector"] == "MooncakeConnector"
    assert p2p["kv_role"] == "kv_producer"
    assert p2p["kv_connector_extra_config"] == {"mooncake_protocol": "nvlink"}
    assert store["kv_connector"] == "MooncakeStoreConnector"
    assert store["kv_connector_extra_config"]["reuse_pd_transfer_engine"] is True
    assert store["kv_role"] == "kv_both"
    assert "save_decode_cache" not in store["kv_connector_extra_config"]


def test_gpu_multiconnector_decode_save_decode_cache():
    pool = KVCachePoolConfig(enabled=True, kv_connector={"save_decode_cache": True})
    cfg = build_pd_kv_transfer_config(
        role="decode",
        engine_id="e1",
        kv_buffer_device="cuda",
        transfer_backend="mooncake",
        mooncake_protocol="nvlink",
        use_ascend_mooncake=False,
        kv_port=1,
        prefill_tp=4,
        decode_tp=2,
        kv_cache_pool=pool,
    )
    store = cfg["kv_connector_extra_config"]["connectors"][1]
    assert store["kv_role"] == "kv_consumer"
    assert store["kv_connector_extra_config"]["save_decode_cache"] is True


def test_npu_multiconnector():
    pool = KVCachePoolConfig(enabled=True)
    cfg = build_pd_kv_transfer_config(
        role="prefill",
        engine_id="e0",
        kv_buffer_device="npu",
        transfer_backend="mooncake",
        mooncake_protocol="nvlink",
        use_ascend_mooncake=True,
        kv_port=20001,
        prefill_tp=4,
        decode_tp=2,
        kv_cache_pool=pool,
    )
    p2p, store = cfg["kv_connector_extra_config"]["connectors"]
    assert p2p["kv_connector"] == "MooncakeConnectorV2"
    assert p2p["kv_port"] == 20001
    assert "reuse_pd_transfer_engine" not in store["kv_connector_extra_config"]
    assert store["kv_connector"] == "AscendStoreConnector"
    assert store["kv_role"] == "kv_producer"


def test_npu_multiconnector_decode():
    pool = KVCachePoolConfig(enabled=True)
    cfg = build_pd_kv_transfer_config(
        role="decode",
        engine_id="e1",
        kv_buffer_device="npu",
        transfer_backend="mooncake",
        mooncake_protocol="nvlink",
        use_ascend_mooncake=True,
        kv_port=20001,
        prefill_tp=4,
        decode_tp=2,
        kv_cache_pool=pool,
    )
    store = cfg["kv_connector_extra_config"]["connectors"][1]
    assert store["kv_role"] == "kv_consumer"


def _store_lookup(engine_id):
    pool = KVCachePoolConfig(enabled=True)
    return build_pd_store_connector_config(
        role="prefill",
        is_npu=True,
        kv_cache_pool=pool,
        engine_id=engine_id,
        prefill_tp=4,
        decode_tp=2,
    )["kv_connector_extra_config"]["lookup_rpc_port"]


@pytest.mark.parametrize("value", ["", 19001])
def test_build_store_rejects_non_engine_id_lookup(value):
    with pytest.raises(ValueError, match="engine_id"):
        _store_lookup(value)


def test_unified_gpu_store_connector():
    pool = KVCachePoolConfig(enabled=True)
    cfg = build_kv_transfer_config(
        is_npu=False,
        kv_cache_pool=pool,
        kv_buffer_device="cuda",
    )
    other = build_kv_transfer_config(
        is_npu=False,
        kv_cache_pool=pool,
        kv_buffer_device="cuda",
    )
    assert cfg["kv_connector"] == "MooncakeStoreConnector"
    assert cfg["kv_load_failure_policy"] == "recompute"
    extra = cfg["kv_connector_extra_config"]
    assert "reuse_pd_transfer_engine" not in extra
    assert extra["save_decode_cache"] is True
    assert isinstance(extra["lookup_rpc_port"], str) and extra["lookup_rpc_port"]
    assert extra["lookup_rpc_port"] != other["kv_connector_extra_config"]["lookup_rpc_port"]


def test_extra_config_cannot_override_lookup_rpc_port():
    pool = KVCachePoolConfig(
        enabled=True,
        kv_connector={"save_decode_cache": False},
        extra_config={"lookup_rpc_port": 19001, "save_decode_cache": True},
    )
    cfg = build_pd_kv_transfer_config(
        role="decode",
        engine_id="e0",
        kv_buffer_device="cuda",
        transfer_backend="mooncake",
        mooncake_protocol="nvlink",
        use_ascend_mooncake=False,
        kv_port=1,
        prefill_tp=4,
        decode_tp=4,
        kv_cache_pool=pool,
    )
    extra = cfg["kv_connector_extra_config"]["connectors"][1]["kv_connector_extra_config"]
    assert extra["lookup_rpc_port"] == "e0"
    assert "save_decode_cache" not in extra


def test_gpu_store_tp_size_is_lcm():
    pool = KVCachePoolConfig(enabled=True)

    def extra(prefill_tp, decode_tp):
        cfg = build_pd_store_connector_config(
            role="prefill",
            is_npu=False,
            kv_cache_pool=pool,
            engine_id="e0",
            prefill_tp=prefill_tp,
            decode_tp=decode_tp,
        )
        return cfg["kv_connector_extra_config"]

    mismatched = extra(3, 2)
    assert mismatched["store_tp_size"] == 6
    assert "store_tp_size" not in extra(4, 4)


@pytest.mark.parametrize(
    "role,prefill_tp,decode_tp,peer_key,peer_tp",
    [
        ("prefill", 4, 2, "decode_tp_size", 2),
        ("decode", 4, 2, "prefill_tp_size", 4),
        ("prefill", 4, 4, None, None),
    ],
)
def test_npu_peer_tp_size_only_when_mismatch(role, prefill_tp, decode_tp, peer_key, peer_tp):
    pool = KVCachePoolConfig(enabled=True)
    cfg = build_pd_store_connector_config(
        role=role,
        is_npu=True,
        kv_cache_pool=pool,
        engine_id="e0",
        prefill_tp=prefill_tp,
        decode_tp=decode_tp,
    )
    extra = cfg["kv_connector_extra_config"]
    if peer_key is None:
        assert "prefill_tp_size" not in extra
        assert "decode_tp_size" not in extra
    else:
        assert extra[peer_key] == peer_tp
        other = "prefill_tp_size" if peer_key == "decode_tp_size" else "decode_tp_size"
        assert other not in extra


def test_extra_config_can_override_store_tp_size():
    pool = KVCachePoolConfig(enabled=True, extra_config={"store_tp_size": 8})
    cfg = build_pd_store_connector_config(
        role="decode",
        is_npu=False,
        kv_cache_pool=pool,
        engine_id="e1",
        prefill_tp=4,
        decode_tp=2,
    )
    extra = cfg["kv_connector_extra_config"]
    assert extra["store_tp_size"] == 8


def _make_actor():
    return MooncakeMasterActor()


def _fake_popen(*, poll=None, output=""):
    fake = MagicMock()
    fake.poll.return_value = poll
    fake.stdout = MagicMock()
    fake.stdout.read.side_effect = [output, ""] if output else [""]
    return fake


def test_master_cmd_defaults():
    cmd = build_mooncake_master_cmd(mooncake_master=MooncakeMasterConfig(), port=50051, rpc_address="10.0.0.1")
    assert cmd[:5] == ["mooncake_master", "--rpc_port", "50051", "--rpc_address", "10.0.0.1"]
    assert "--eviction_high_watermark_ratio" in cmd
    assert "--eviction_ratio" in cmd
    assert "--default_kv_lease_ttl" in cmd
    assert "--client_ttl" in cmd


def test_master_cmd_omits_unset_eviction_flags():
    mooncake_master = MooncakeMasterConfig(
        eviction_high_watermark_ratio=None,
        eviction_ratio=None,
        default_kv_lease_ttl=None,
        client_ttl=None,
    )
    cmd = build_mooncake_master_cmd(mooncake_master=mooncake_master, port=50051, rpc_address="10.0.0.1")
    assert "--eviction_high_watermark_ratio" not in cmd
    assert "--eviction_ratio" not in cmd
    assert "--default_kv_lease_ttl" not in cmd
    assert "--client_ttl" not in cmd


def test_master_cmd_eviction():
    mooncake_master = MooncakeMasterConfig(
        client_ttl=60,
        eviction_high_watermark_ratio=0.8,
        eviction_ratio=0.2,
        default_kv_lease_ttl=30000,
    )
    cmd = build_mooncake_master_cmd(mooncake_master=mooncake_master, port=50088, rpc_address="10.0.0.1")
    assert cmd[cmd.index("--client_ttl") + 1] == "60"
    assert cmd[cmd.index("--eviction_high_watermark_ratio") + 1] == "0.8"
    assert cmd[cmd.index("--eviction_ratio") + 1] == "0.2"
    assert cmd[cmd.index("--default_kv_lease_ttl") + 1] == "30000"


def test_process_stop_idempotent():
    proc = MooncakeMasterProcess()
    fake = MagicMock()
    fake.poll.return_value = None
    proc._proc = fake
    proc.stop()
    proc.stop()
    fake.terminate.assert_called_once()


def test_probe_tcp_retries_until_success():
    conn = MagicMock()
    with patch(
        "verl.workers.rollout.vllm.kv_cache_pool.socket.create_connection",
        side_effect=[OSError("fail"), conn],
    ) as create_conn:
        probe_tcp("127.0.0.1", 50051, timeout_s=5.0, interval_s=0.0)
    assert create_conn.call_count == 2


def test_probe_tcp_timeout():
    with patch(
        "verl.workers.rollout.vllm.kv_cache_pool.socket.create_connection",
        side_effect=OSError("fail"),
    ):
        with pytest.raises(RuntimeError):
            probe_tcp("127.0.0.1", 50051, timeout_s=0.01, interval_s=0.01)


def test_missing_binary_uses_gpu_hint(monkeypatch):
    monkeypatch.setattr("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", lambda: "cuda")
    actor = _make_actor()
    with (
        patch("ray.util.get_node_ip_address", return_value="127.0.0.1"),
        patch("subprocess.Popen", side_effect=FileNotFoundError("mooncake_master")),
    ):
        with pytest.raises(RuntimeError, match="mooncake-transfer-engine") as ei:
            actor.start({"port": 1})
    assert "mooncake-transfer-engine-npu" not in str(ei.value)


def test_probe_timeout_includes_cmd_and_output():
    actor = _make_actor()
    fake = _fake_popen(output="master stderr/stdout")
    with (
        patch("ray.util.get_node_ip_address", return_value="127.0.0.1"),
        patch("subprocess.Popen", return_value=fake),
        patch(
            "verl.workers.rollout.vllm.kv_cache_pool.probe_tcp",
            side_effect=RuntimeError("timeout"),
        ),
    ):
        with pytest.raises(RuntimeError, match="mooncake_master") as ei:
            actor.start({"port": 50051})
    message = str(ei.value)
    assert "master stderr/stdout" in message
    fake.terminate.assert_called()


def test_dead_child_fails_even_if_probe_would_succeed():
    actor = _make_actor()
    fake = _fake_popen(poll=1, output="Address already in use")
    with (
        patch("ray.util.get_node_ip_address", return_value="127.0.0.1"),
        patch("subprocess.Popen", return_value=fake),
        patch("verl.workers.rollout.vllm.kv_cache_pool.probe_tcp") as probe,
    ):
        with pytest.raises(RuntimeError, match="mooncake_master") as ei:
            actor.start({"port": 50051})
    probe.assert_not_called()
    message = str(ei.value)
    assert "Address already in use" in message


def test_process_start_does_not_probe():
    proc = MooncakeMasterProcess()
    fake = _fake_popen()
    with (
        patch("subprocess.Popen", return_value=fake) as popen,
        patch("verl.workers.rollout.vllm.kv_cache_pool.probe_tcp") as probe,
    ):
        proc.start(["mooncake_master", "--port", "1"])
    popen.assert_called_once()
    assert popen.call_args.kwargs["preexec_fn"] is _set_death_signal
    probe.assert_not_called()
    proc.stop()


def test_actor_start_treats_port_zero_as_ephemeral():
    actor = _make_actor()
    fake = _fake_popen()
    reserve = MagicMock()
    order = []
    reserve.close.side_effect = lambda: order.append("close")

    def popen(*args, **kwargs):
        order.append("popen")
        return fake

    with (
        patch("ray.util.get_node_ip_address", return_value="127.0.0.1"),
        patch("subprocess.Popen", side_effect=popen),
        patch("verl.workers.rollout.vllm.kv_cache_pool.probe_tcp"),
        patch(
            "verl.workers.rollout.vllm.kv_cache_pool.get_free_port",
            return_value=(54321, reserve),
        ) as get_port,
    ):
        addr = actor.start({"port": 0})
    get_port.assert_called_once_with("127.0.0.1", with_alive_sock=True)
    assert order == ["close", "popen"]
    assert addr == "127.0.0.1:54321"
    actor.stop()


def test_free_port_retries_when_address_in_use():
    actor = _make_actor()
    first = _fake_popen(poll=1, output="bind: Address already in use\n")
    second = _fake_popen()
    reserves = [MagicMock(), MagicMock()]
    with (
        patch("ray.util.get_node_ip_address", return_value="10.0.0.1"),
        patch("subprocess.Popen", side_effect=[first, second]),
        patch("verl.workers.rollout.vllm.kv_cache_pool.probe_tcp"),
        patch(
            "verl.workers.rollout.vllm.kv_cache_pool.get_free_port",
            side_effect=[(1111, reserves[0]), (2222, reserves[1])],
        ) as get_port,
    ):
        addr = actor.start({"port": None})
    assert get_port.call_count == 2
    assert addr == "10.0.0.1:2222"
    reserves[0].close.assert_called_once()
    reserves[1].close.assert_called_once()
    actor.stop()


def test_free_port_does_not_retry_other_exit():
    actor = _make_actor()
    fake = _fake_popen(poll=1, output="invalid flag\n")
    with (
        patch("ray.util.get_node_ip_address", return_value="10.0.0.1"),
        patch("subprocess.Popen", return_value=fake),
        patch("verl.workers.rollout.vllm.kv_cache_pool.probe_tcp"),
        patch(
            "verl.workers.rollout.vllm.kv_cache_pool.get_free_port",
            return_value=(1111, MagicMock()),
        ) as get_port,
    ):
        with pytest.raises(RuntimeError, match="invalid flag"):
            actor.start({"port": 0})
    get_port.assert_called_once()
    actor.stop()


def test_actor_start_formats_ipv6_address():
    actor = _make_actor()
    fake = _fake_popen()
    with (
        patch("ray.util.get_node_ip_address", return_value="[2001:db8::1]"),
        patch("subprocess.Popen", return_value=fake) as popen,
        patch("verl.workers.rollout.vllm.kv_cache_pool.probe_tcp"),
    ):
        addr = actor.start({"port": 50051})
    cmd = popen.call_args.args[0]
    assert cmd[cmd.index("--rpc_address") + 1] == "2001:db8::1"
    assert addr == "[2001:db8::1]:50051"
    actor.stop()


def test_actor_start_returns_existing_address():
    actor = _make_actor()
    fake = _fake_popen()
    with (
        patch("ray.util.get_node_ip_address", return_value="10.0.0.1"),
        patch("subprocess.Popen", return_value=fake) as popen,
        patch("verl.workers.rollout.vllm.kv_cache_pool.probe_tcp"),
    ):
        first = actor.start({"port": 50051})
        second = actor.start({"port": 50051})
    assert first == second == "10.0.0.1:50051"
    popen.assert_called_once()
    actor.stop()


_DRIVER_NODE_ID = "a" * 56
_MASTER_ADDRESS = "10.0.0.1:50051"


def _rollout_cfg(*, enabled=True, auto_start=True):
    return OmegaConf.create(
        {
            "kv_cache_pool": {
                "enabled": enabled,
                "mooncake_master": {"auto_start": auto_start, "address": None},
            }
        }
    )


@contextmanager
def _patch_setup_ray():
    runtime = MagicMock()
    runtime.get_job_id.return_value = "job-1"
    runtime.get_node_id.return_value = _DRIVER_NODE_ID
    actor = MagicMock()
    actor.start.remote.return_value = "start-ref"
    options_handle = MagicMock()
    options_handle.remote.return_value = actor
    actor_cls = MagicMock()
    actor_cls.options.return_value = options_handle
    with (
        patch("ray.get", return_value=_MASTER_ADDRESS) as ray_get,
        patch("ray.get_runtime_context", return_value=runtime) as runtime_ctx,
        patch("ray.kill") as kill,
        patch("atexit.register") as atexit_reg,
        patch("verl.workers.rollout.vllm.kv_cache_pool.ray.remote", return_value=actor_cls),
    ):
        _MASTER_EXIT_HOOKS.clear()
        yield SimpleNamespace(
            ray_get=ray_get,
            runtime=runtime_ctx,
            kill=kill,
            atexit_reg=atexit_reg,
            options=actor_cls.options,
            actor=actor,
            options_handle=options_handle,
        )


def test_setup_kv_cache_pool_disabled_skips_ray():
    cfg = _rollout_cfg(enabled=False)
    with _patch_setup_ray() as p:
        setup_kv_cache_pool(cfg)
    p.runtime.assert_not_called()


def test_setup_kv_cache_pool_gets_or_creates_named_actor():
    cfg = _rollout_cfg()
    with _patch_setup_ray() as p:
        setup_kv_cache_pool(cfg)
    p.options.assert_called_once()
    kwargs = p.options.call_args.kwargs
    assert kwargs["name"] == "verl_mooncake_master_job-1"
    assert kwargs["get_if_exists"] is True
    strategy = kwargs["scheduling_strategy"]
    assert isinstance(strategy, NodeAffinitySchedulingStrategy)
    assert strategy.node_id == _DRIVER_NODE_ID
    p.options_handle.remote.assert_called_once()
    p.actor.start.remote.assert_called_once()
    assert cfg.kv_cache_pool.mooncake_master.address == _MASTER_ADDRESS
    p.atexit_reg.assert_called_once_with(_stop_master_on_exit, p.actor)


def test_setup_kv_cache_pool_registers_exit_hook_once_per_actor_name():
    cfg = _rollout_cfg()
    with _patch_setup_ray() as p:
        setup_kv_cache_pool(cfg)
        setup_kv_cache_pool(cfg)
    p.atexit_reg.assert_called_once_with(_stop_master_on_exit, p.actor)
    assert cfg.kv_cache_pool.mooncake_master.address == _MASTER_ADDRESS


def test_stop_master_on_exit_is_best_effort():
    actor = MagicMock()
    actor.stop.remote.return_value = "stop-ref"
    with (
        patch("verl.workers.rollout.vllm.kv_cache_pool.ray.is_initialized", return_value=False),
        patch("verl.workers.rollout.vllm.kv_cache_pool.ray.get") as ray_get,
    ):
        _stop_master_on_exit(actor)
    ray_get.assert_not_called()
    with (
        patch("verl.workers.rollout.vllm.kv_cache_pool.ray.is_initialized", return_value=True),
        patch("verl.workers.rollout.vllm.kv_cache_pool.ray.get", side_effect=RuntimeError("ray down")) as ray_get,
    ):
        _stop_master_on_exit(actor)
    ray_get.assert_called_once_with("stop-ref", timeout=10)


def test_setup_kv_cache_pool_rejects_actor_without_address():
    cfg = _rollout_cfg()
    with _patch_setup_ray() as p:
        p.ray_get.return_value = None
        with pytest.raises(RuntimeError, match="has no address"):
            setup_kv_cache_pool(cfg)


def test_setup_kv_cache_pool_auto_start_false_skips_actor():
    cfg = _rollout_cfg(auto_start=False)
    with _patch_setup_ray():
        setup_kv_cache_pool(cfg)
    assert cfg.kv_cache_pool.mooncake_master.address is None


def test_setup_kv_cache_pool_keeps_actor_if_start_fails():
    cfg = _rollout_cfg()
    with _patch_setup_ray() as p:
        p.ray_get.side_effect = RuntimeError("start failed")
        with pytest.raises(RuntimeError, match="start failed"):
            setup_kv_cache_pool(cfg)
    p.kill.assert_not_called()
    p.atexit_reg.assert_not_called()
    assert cfg.kv_cache_pool.mooncake_master.address is None


def test_llm_server_import_does_not_load_vllm():
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[3]
    script = (
        "import sys\n"
        "import verl.workers.rollout.llm_server\n"
        "loaded = [name for name in sys.modules if name.startswith('verl.workers.rollout.vllm')]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.check_call([sys.executable, "-c", script], cwd=repo_root)


def test_create_sets_up_pool_only_for_enabled_vllm(monkeypatch):
    from verl.workers.rollout import llm_server

    seen = []

    def fake_setup(cfg):
        seen.append(cfg.get("name"))

    class _Remote:
        def remote(self):
            async def _done():
                return None

            return _done()

    class _Handle:
        _init_global_load_balancer = _Remote()

    def fake_launch(cls, args, kwargs):
        return _Handle()

    monkeypatch.setattr(llm_server.LLMServerManager, "_launch_manager_actor", classmethod(fake_launch))
    monkeypatch.setattr("verl.workers.rollout.vllm.kv_cache_pool.setup_kv_cache_pool", fake_setup)

    def run(name, enabled):
        seen.clear()
        cfg = OmegaConf.create(
            {
                "actor_rollout_ref": {
                    "rollout": {
                        "name": name,
                        "router_config_path": None,
                        "kv_cache_pool": {"enabled": enabled},
                    }
                }
            }
        )
        llm_server.LLMServerManager.create(config=cfg)
        return list(seen)

    assert run("vllm", False) == []
    assert run("sglang", True) == []
    assert run("vllm", True) == ["vllm"]


def _pool_rollout(*, address=None, auto_start=True, enabled=True, name="vllm"):
    return OmegaConf.create(
        {
            "name": name,
            "kv_cache_pool": {
                "enabled": enabled,
                "mooncake_master": {"auto_start": auto_start, "address": address},
            },
        }
    )


def test_apply_kv_cache_pool_address_copies_without_ray():
    from verl.workers.rollout.llm_server import _apply_kv_cache_pool_address

    cfg = _pool_rollout()
    with patch("ray.get") as ray_get:
        _apply_kv_cache_pool_address(cfg, _pool_rollout(address=_MASTER_ADDRESS))
    ray_get.assert_not_called()
    assert cfg.kv_cache_pool.mooncake_master.address == _MASTER_ADDRESS


def test_apply_kv_cache_pool_address_requires_driver_start():
    from verl.workers.rollout.llm_server import _apply_kv_cache_pool_address

    cfg = _pool_rollout()
    with pytest.raises(ValueError, match="LLMServerManager.create"):
        _apply_kv_cache_pool_address(cfg, _pool_rollout(enabled=False))


def test_apply_kv_cache_pool_address_leaves_existing_and_manual_master():
    from verl.workers.rollout.llm_server import _apply_kv_cache_pool_address

    source = _pool_rollout(address=_MASTER_ADDRESS)
    existing = _pool_rollout(address="10.0.0.2:1")
    _apply_kv_cache_pool_address(existing, source)
    assert existing.kv_cache_pool.mooncake_master.address == "10.0.0.2:1"

    manual = _pool_rollout(auto_start=False)
    _apply_kv_cache_pool_address(manual, source)
    assert manual.kv_cache_pool.mooncake_master.address is None


def test_materialize_requires_master_address_before_launch():
    config = SimpleNamespace(kv_cache_pool=KVCachePoolConfig(enabled=True))
    with pytest.raises(ValueError, match="must be set before launching vLLM"):
        materialize_mooncake_config(config, {})


@pytest.mark.parametrize("device", ["npu", "cuda"])
def test_materialize_mooncake_config_user_file_missing_master(tmp_path, device):
    if device == "cuda":
        pytest.importorskip("vllm.distributed.mooncake_store")
    path = tmp_path / "user.json"
    path.write_text("{}")
    config = SimpleNamespace(
        kv_cache_pool=KVCachePoolConfig(
            enabled=True,
            mooncake_master={"auto_start": False},
            mooncake_store={"config_path": str(path)},
        ),
    )
    with (
        patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value=device),
        pytest.raises(ValueError, match="master_server_address"),
    ):
        materialize_mooncake_config(config, {})


def test_validate_gpu_store_missing_vllm_module_raises_version_hint(tmp_path, monkeypatch):
    path = tmp_path / "user.json"
    path.write_text('{"master_server_address": "10.0.0.1:50051"}')
    config = SimpleNamespace(
        kv_cache_pool=KVCachePoolConfig(
            enabled=True,
            mooncake_master={"auto_start": False},
            mooncake_store={"config_path": str(path)},
        ),
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed.mooncake_store", None)
    with patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value="cuda"):
        with pytest.raises(RuntimeError, match=r"vLLM >= 0\.35\.0"):
            materialize_mooncake_config(config, {})


def test_materialize_does_not_write_destination_in_place(tmp_path):
    pytest.importorskip("vllm.distributed.mooncake_store")
    dest = tmp_path / "mooncake.json"
    dest.write_text('{"placeholder": true}')
    original = Path.write_text

    def guarded(self, data, *args, **kwargs):
        if self.resolve() == dest.resolve():
            raise AssertionError("must not truncate destination in place")
        return original(self, data, *args, **kwargs)

    config = SimpleNamespace(
        enable_sleep_mode=True,
        kv_cache_pool=KVCachePoolConfig(
            enabled=True,
            mooncake_master={"address": "10.0.0.1:50051"},
            mooncake_store={"device_name": "mlx5_0"},
        ),
    )
    with (
        patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value="cuda"),
        patch.object(Path, "write_text", guarded),
    ):
        materialize_mooncake_config(config, {"MOONCAKE_CONFIG_PATH": str(dest)})
    data = json.loads(dest.read_text())
    assert data["master_server_address"] == "10.0.0.1:50051"
    assert data["protocol"] == "rdma"
    assert data["device_name"] == "mlx5_0"


def test_materialize_uses_ascend_json_when_device_is_npu(tmp_path):
    dest = tmp_path / "mooncake.json"
    config = SimpleNamespace(
        kv_cache_pool=KVCachePoolConfig(enabled=True, mooncake_master={"address": "10.0.0.1:50051"}),
    )
    with patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value="npu"):
        materialize_mooncake_config(config, {"MOONCAKE_CONFIG_PATH": str(dest)})
    data = json.loads(dest.read_text())
    assert data["protocol"] == "ascend"
    assert data["device_name"] == ""


@pytest.mark.parametrize(
    ("sleep", "vllm_kwargs", "store", "extra", "user_json", "rejects"),
    [
        (True, {}, {}, {}, None, True),
        (True, {}, {"protocol": "tcp", "device_name": "mlx5_0"}, {}, None, True),
        (True, {"enable_sleep_mode": False}, {}, {}, None, False),
        (True, {"enable-sleep-mode": False}, {}, {}, None, True),  # False emits no flag to cancel the base True.
        (False, {"enable_sleep_mode": True}, {}, {}, None, True),
        (False, {"enable-sleep-mode": True}, {}, {}, None, True),
        (False, {"enable_sleep_mode": True, "enable-sleep-mode": False}, {}, {}, None, True),
        (True, {"enable_sleep_mode": None}, {}, {}, None, True),
        (
            True,
            {},
            {},
            {},
            {"master_server_address": "10.0.0.1:50051", "protocol": "tcp", "device_name": "mlx5_0"},
            True,
        ),
        (
            True,
            {},
            {},
            {},
            {"master_server_address": "10.0.0.1:50051", "device_name_per_gpu": ["mlx5_0"]},
            False,
        ),
    ],
)
def test_gpu_sleep_follows_effective_flag_and_store_protocol(
    tmp_path, sleep, vllm_kwargs, store, extra, user_json, rejects
):
    pytest.importorskip("vllm.distributed.mooncake_store")
    store = dict(store)
    if user_json is not None:
        path = tmp_path / "user.json"
        path.write_text(json.dumps({"metadata_server": "P2PHANDSHAKE", **user_json}))
        store["config_path"] = str(path)
        master = {"auto_start": False}
    else:
        master = {"address": "10.0.0.1:50051"}
    config = SimpleNamespace(
        enable_sleep_mode=sleep,
        engine_kwargs={"vllm": vllm_kwargs},
        kv_cache_pool=KVCachePoolConfig(
            enabled=True,
            mooncake_master=master,
            mooncake_store=store,
            extra_config=extra,
        ),
    )
    dest = tmp_path / "mooncake.json"
    with patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value="cuda"):
        if rejects:
            with pytest.raises(ValueError, match="sleep mode enabled"):
                materialize_mooncake_config(config, {"MOONCAKE_CONFIG_PATH": str(dest)})
            return
        materialize_mooncake_config(config, {"MOONCAKE_CONFIG_PATH": str(dest)})


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ({"mode": "standalone-store", "global_segment_size": "1GB"}, None),  # rejected by vLLM
        ({"global_segment_size": -1}, "global_segment_size"),
        ({"device_name_per_gpu": ["mlx5_0", "mlx5_1"]}, "physical GPU"),
    ],
)
def test_cuda_user_json_validated_even_without_sleep(tmp_path, payload, error):
    pytest.importorskip("vllm.distributed.mooncake_store")
    path = tmp_path / "store.json"
    path.write_text(
        json.dumps({"master_server_address": _MASTER_ADDRESS, "metadata_server": "P2PHANDSHAKE", **payload})
    )
    config = SimpleNamespace(
        enable_sleep_mode=False,
        kv_cache_pool=KVCachePoolConfig(
            enabled=True, mooncake_master={"auto_start": False}, mooncake_store={"config_path": str(path)}
        ),
    )
    with patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value="cuda"):
        with pytest.raises(ValueError, match=error):
            materialize_mooncake_config(config, {"CUDA_VISIBLE_DEVICES": "4,5"})


@pytest.mark.parametrize(("sleep", "free"), [(True, False), (False, True), (False, False)])
def test_gpu_pd_sleep_reuse_does_not_bypass_custom_pool(tmp_path, sleep, free):
    pytest.importorskip("vllm.distributed.mooncake_store")
    config = SimpleNamespace(
        enable_sleep_mode=sleep,
        free_cache_engine=free,
        disaggregation=SimpleNamespace(enabled=True, transfer_backend="mooncake"),
        kv_cache_pool=KVCachePoolConfig(
            enabled=True, mooncake_master={"address": _MASTER_ADDRESS}, extra_config={"custom_mem_pool": "NVLINK"}
        ),
    )
    env = {"MOONCAKE_CONFIG_PATH": str(tmp_path / "generated.json")}
    with patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value="cuda"):
        if sleep or free:
            with pytest.raises(ValueError, match="custom_mem_pool"):
                materialize_mooncake_config(config, env)
        else:
            materialize_mooncake_config(config, env)


@pytest.mark.parametrize(
    ("pool", "vllm_kwargs", "rejects"),
    [
        ("NVLINK", {"enable_cumem_allocator": True}, True),
        ("BAREX", {"enable-cumem-allocator": True}, True),
        ("NVLINK", {"enable_cumem_allocator": True, "enable-cumem-allocator": False}, True),
        ("NVLINK", {"enable_cumem_allocator": False}, False),
        (None, {"enable_cumem_allocator": True}, False),
    ],
)
def test_gpu_store_custom_pool_with_independent_cumem_allocator(tmp_path, pool, vllm_kwargs, rejects):
    pytest.importorskip("vllm.distributed.mooncake_store")
    config = SimpleNamespace(
        enable_sleep_mode=False,
        free_cache_engine=False,
        engine_kwargs={"vllm": vllm_kwargs},
        kv_cache_pool=KVCachePoolConfig(
            enabled=True,
            mooncake_master={"address": _MASTER_ADDRESS},
            extra_config={"custom_mem_pool": pool} if pool else {},
        ),
    )
    env = {"MOONCAKE_CONFIG_PATH": str(tmp_path / "store.json")}
    with patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value="cuda"):
        if rejects:
            with pytest.raises(ValueError, match="custom_mem_pool.*enable_cumem_allocator"):
                materialize_mooncake_config(config, env)
        else:
            materialize_mooncake_config(config, env)


def test_gpu_reuse_requires_matching_p2p_connector():
    with pytest.raises(ValueError, match="reuse_pd_transfer_engine"):
        build_kv_transfer_config(False, KVCachePoolConfig(extra_config={"reuse_pd_transfer_engine": True}), "cuda")
    cfg = build_pd_kv_transfer_config(
        "decode", "e1", "cuda", "nixl", "", False, 1, 2, 2, KVCachePoolConfig(enabled=True)
    )
    assert (
        "reuse_pd_transfer_engine" not in cfg["kv_connector_extra_config"]["connectors"][1]["kv_connector_extra_config"]
    )


def test_gpu_pd_can_opt_out_of_reuse(caplog):
    pool = KVCachePoolConfig(enabled=True, extra_config={"reuse_pd_transfer_engine": False})
    cfg = build_pd_kv_transfer_config("decode", "e1", "cuda", "mooncake", "rdma", False, 1, 2, 2, pool)
    store = cfg["kv_connector_extra_config"]["connectors"][1]
    assert store["kv_connector_extra_config"]["reuse_pd_transfer_engine"] is False
    assert "reuse_pd_transfer_engine=false" in caplog.text


@pytest.mark.parametrize(
    ("reuse", "store_json", "error"),
    [
        (True, {"master_server_address": _MASTER_ADDRESS}, None),
        (False, {"master_server_address": _MASTER_ADDRESS}, "metadata_server"),
        (True, {"metadata_server": "P2PHANDSHAKE"}, "master_server_address"),
        (False, {"metadata_server": "P2PHANDSHAKE"}, "master_server_address"),
    ],
)
def test_gpu_pd_store_required_addresses(tmp_path, reuse, store_json, error):
    pytest.importorskip("vllm.distributed.mooncake_store")
    path = tmp_path / "store.json"
    path.write_text(json.dumps(store_json))
    config = SimpleNamespace(
        enable_sleep_mode=False,
        disaggregation=SimpleNamespace(enabled=True, transfer_backend="mooncake"),
        kv_cache_pool=KVCachePoolConfig(
            enabled=True,
            mooncake_master={"auto_start": False},
            mooncake_store={"config_path": str(path)},
            extra_config={"reuse_pd_transfer_engine": reuse},
        ),
    )
    with patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value="cuda"):
        if error is None:
            materialize_mooncake_config(config, {})
        else:
            with pytest.raises(ValueError, match=error):
                materialize_mooncake_config(config, {})


@pytest.mark.parametrize("mapping_size", [5, 6])
def test_gpu_pd_uuid_device_mapping_only_checked_for_own_engine(tmp_path, mapping_size):
    pytest.importorskip("vllm.distributed.mooncake_store")
    path = tmp_path / "store.json"
    path.write_text(
        json.dumps(
            {
                "master_server_address": _MASTER_ADDRESS,
                "metadata_server": "P2PHANDSHAKE",
                "device_name_per_gpu": [f"mlx5_{i}" for i in range(mapping_size)],
            }
        )
    )
    pool = KVCachePoolConfig(
        enabled=True, mooncake_master={"auto_start": False}, mooncake_store={"config_path": str(path)}
    )
    config = SimpleNamespace(
        n_gpus_per_node=2, disaggregation=SimpleNamespace(enabled=True, transfer_backend="mooncake"), kv_cache_pool=pool
    )
    gpu_ids = {"GPU-test-a": 4, "GPU-test-b": 5}
    env = {"CUDA_VISIBLE_DEVICES": ",".join(gpu_ids)}
    with (
        patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value="cuda"),
        patch(
            "vllm.platforms.current_platform.device_control_id_to_physical_device_id", side_effect=gpu_ids.__getitem__
        ) as resolve,
    ):
        materialize_mooncake_config(config, env)  # PD reuses the P2P engine by default.
        resolve.assert_not_called()
        pool.extra_config["reuse_pd_transfer_engine"] = False
        if mapping_size == 5:
            with pytest.raises(ValueError, match="physical GPU IDs through 5"):
                materialize_mooncake_config(config, env)
        else:
            materialize_mooncake_config(config, env)


def test_gpu_pd_opt_out_keeps_store_sleep_checks(tmp_path):
    pytest.importorskip("vllm.distributed.mooncake_store")
    config = SimpleNamespace(
        enable_sleep_mode=True,
        disaggregation=SimpleNamespace(enabled=True, transfer_backend="mooncake"),
        kv_cache_pool=KVCachePoolConfig(
            enabled=True, mooncake_master={"address": _MASTER_ADDRESS}, extra_config={"reuse_pd_transfer_engine": False}
        ),
    )
    with patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value="cuda"):
        with pytest.raises(ValueError, match="device_name"):
            materialize_mooncake_config(config, {"MOONCAKE_CONFIG_PATH": str(tmp_path / "store.json")})


def _make_spawn_replica(*, kv_cache_pool=None, **rollout_kwargs):
    pytest.importorskip("vllm")
    from verl.utils.misc.config import omega_conf_to_dataclass
    from verl.workers.config import RolloutConfig
    from verl.workers.rollout.replica import RolloutMode
    from verl.workers.rollout.vllm.vllm_pd_replica import vLLMPDReplica

    pool = kv_cache_pool or {"enabled": True}
    cfg = omega_conf_to_dataclass(
        RolloutConfig(
            name="vllm",
            tensor_model_parallel_size=4,
            disaggregation={"enabled": True, "transfer_backend": "mooncake", "decode_replicas": 1},
            kv_cache_pool=pool,
            **rollout_kwargs,
        )
    )
    replica = vLLMPDReplica.__new__(vLLMPDReplica)
    replica.replica_rank = 0
    replica.config = cfg
    replica.model_config = None
    replica.gpus_per_node = 8
    replica.gpus_per_replica_node = 8
    replica.nnodes = 1
    replica.rollout_mode = RolloutMode.HYBRID
    replica._prefill_tp = 4
    replica._decode_tp = 2
    replica.server_class = MagicMock()
    options = MagicMock()
    replica.server_class.options.return_value = options
    options.remote.return_value = "server-handle"
    return replica


def _spawn(replica, **overrides):
    kwargs = {
        "role": "prefill",
        "workers": [],
        "node_id": "a" * 56,
        "cuda_visible_devices": "0",
        "tp": 4,
        "kv_transfer_config": {"kv_connector": "preexisting"},
        "side_channel_host": "127.0.0.1",
        "side_channel_port": 19000,
        "mooncake_bootstrap_port": 19000,
        "actor_name": "vllm_server_test",
    }
    kwargs.update(overrides)
    runtime = MagicMock()
    runtime.get_job_id.return_value = "job-1"
    with patch("ray.get_runtime_context", return_value=runtime):
        handle = replica._spawn_pd_server(**kwargs)
    env_vars = replica.server_class.options.call_args.kwargs["runtime_env"]["env_vars"]
    remote_kwargs = replica.server_class.options.return_value.remote.call_args.kwargs
    return handle, env_vars, remote_kwargs


def test_gpu_store_cumem_allocator_uses_per_role_override(tmp_path):
    pytest.importorskip("vllm.distributed.mooncake_store")
    replica = _make_spawn_replica(
        enable_sleep_mode=False,
        free_cache_engine=False,
        engine_kwargs={"vllm": {"enable_cumem_allocator": True}},
        kv_cache_pool={
            "enabled": True,
            "mooncake_master": {"address": _MASTER_ADDRESS},
            "extra_config": {"custom_mem_pool": "NVLINK"},
        },
    )
    replica.config.disaggregation.decode_engine_kwargs["enable_cumem_allocator"] = False
    _, _, prefill = _spawn(replica, role="prefill")
    _, _, decode = _spawn(replica, role="decode")
    env = {"MOONCAKE_CONFIG_PATH": str(tmp_path / "store.json")}
    with patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value="cuda"):
        with pytest.raises(ValueError, match="custom_mem_pool.*enable_cumem_allocator"):
            materialize_mooncake_config(prefill["config"], env)
        materialize_mooncake_config(decode["config"], env)


def test_spawn_injects_pool_env():
    replica = _make_spawn_replica()
    preexisting = {"kv_connector": "preexisting"}
    _, env_vars, remote_kwargs = _spawn(replica, kv_transfer_config=preexisting)
    assert env_vars["MOONCAKE_CONFIG_PATH"] == mooncake_json_path_for_pool(
        "job-1", replica.config.kv_cache_pool, replica._is_ascend_platform()
    )
    assert remote_kwargs["disaggregation_kv_transfer_config"] is preexisting


def test_spawn_uses_user_config_path_for_env():
    replica = _make_spawn_replica(
        kv_cache_pool={
            "enabled": True,
            "mooncake_master": {"auto_start": False},
            "mooncake_store": {"config_path": "/tmp/user_mooncake.json"},
        }
    )
    _, env_vars, _ = _spawn(replica)
    assert env_vars["MOONCAKE_CONFIG_PATH"] == "/tmp/user_mooncake.json"


def _make_unified_replica(*, kv_cache_pool=None, engine_kwargs=None, is_reward=False, is_teacher=False, tp=4):
    pytest.importorskip("vllm")
    from verl.workers.config import RolloutConfig
    from verl.workers.rollout.vllm.vllm_async_server import vLLMReplica

    cfg = RolloutConfig(
        name="vllm",
        tensor_model_parallel_size=tp,
        kv_cache_pool=kv_cache_pool or {"enabled": True},
        engine_kwargs=engine_kwargs or {},
    )
    replica = vLLMReplica.__new__(vLLMReplica)
    replica.config = cfg
    replica.is_reward_model = is_reward
    replica.is_teacher_model = is_teacher
    return replica


def _prepare_kv_transfer_config(replica, *, device="cuda"):
    runtime = MagicMock()
    runtime.get_job_id.return_value = "job-1"
    with (
        patch(
            "verl.workers.rollout.vllm.vllm_async_server.get_device_name",
            return_value=device,
        ),
        patch(
            "verl.workers.rollout.vllm.vllm_async_server.ray.get_runtime_context",
            return_value=runtime,
        ),
    ):
        return replica._prepare_kv_transfer_config()


def test_prepare_kv_transfer_config_gpu_injects_store_and_env():
    replica = _make_unified_replica()
    kv_cfg, env_vars = _prepare_kv_transfer_config(replica)
    assert kv_cfg["kv_connector"] == "MooncakeStoreConnector"
    assert env_vars["MOONCAKE_CONFIG_PATH"] == mooncake_json_path_for_pool("job-1", replica.config.kv_cache_pool, False)
    assert env_vars["VERL_RAY_JOB_ID"] == "job-1"


def test_prepare_kv_transfer_config_npu_uses_ascend_store():
    replica = _make_unified_replica()
    kv_cfg, _ = _prepare_kv_transfer_config(replica, device="npu")
    assert kv_cfg["kv_connector"] == "AscendStoreConnector"


@pytest.mark.parametrize("kwargs", [{"is_reward": True}, {"is_teacher": True}])
def test_prepare_kv_transfer_config_rejects_reward_and_teacher(kwargs):
    replica = _make_unified_replica(**kwargs)
    with pytest.raises(ValueError, match="reward or teacher"):
        _prepare_kv_transfer_config(replica)


def test_prepare_kv_transfer_config_disabled_pool_skips():
    replica = _make_unified_replica(kv_cache_pool={"enabled": False})
    assert _prepare_kv_transfer_config(replica) == (None, {})


def test_spawn_disabled_pool_skips_pool_env_and_keeps_kv_cfg():
    replica = _make_spawn_replica(kv_cache_pool={"enabled": False})
    preexisting = {"kv_connector": "MooncakeConnector"}
    _, env_vars, remote_kwargs = _spawn(replica, kv_transfer_config=preexisting)
    assert "MOONCAKE_CONFIG_PATH" not in env_vars
    assert remote_kwargs["disaggregation_kv_transfer_config"] is preexisting
