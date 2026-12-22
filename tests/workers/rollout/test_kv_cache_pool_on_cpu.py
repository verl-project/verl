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
import asyncio
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from omegaconf import OmegaConf
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from verl.workers.config.kv_cache_pool import KVCachePoolConfig, MooncakeMasterConfig
from verl.workers.rollout.vllm.kv_cache_pool import (
    MooncakeMasterActor,
    MooncakeMasterProcess,
    _stop_master_at_exit,
    build_kv_transfer_config,
    build_mooncake_json,
    build_mooncake_master_cmd,
    build_pd_kv_transfer_config,
    build_pd_store_connector_config,
    check_pool_invalidation,
    materialize_mooncake_config,
    mooncake_json_path,
    probe_tcp,
    setup_kv_cache_pool,
    warn_if_shared_reset,
)


@pytest.mark.parametrize("mode,fail", [("reset", False), ("salt", False), ("reset", True)])
def test_reset_after_every_replica_pauses(mode, fail):
    from verl.workers.rollout.replica import abort_rollout_replicas

    events = []
    config = SimpleNamespace(kv_cache_pool=SimpleNamespace(enabled=True), external_kv_cache_invalidation=mode)

    def replica(rank):
        async def abort(reject_request):
            if rank:
                await asyncio.sleep(0)
                if fail:
                    raise RuntimeError("pause failed")
            events.append(rank)

        async def reset():
            events.append("reset")

        server = SimpleNamespace(reset_managed_store=SimpleNamespace(remote=reset))
        return SimpleNamespace(config=config, servers=[server], abort_all_requests=abort)

    pause = abort_rollout_replicas([replica(0), replica(1)])
    if fail:
        with pytest.raises(RuntimeError, match="pause failed"):
            asyncio.run(pause)
        assert "reset" not in events
    else:
        asyncio.run(pause)
        assert events == ([0, 1, "reset"] if mode == "reset" else [0, 1])


def test_mooncake_paths_isolate_stores_in_one_job():
    def path(address):
        pool = KVCachePoolConfig(enabled=True, mooncake_master={"auto_start": False, "address": address})
        return mooncake_json_path("same-job", pool)

    assert path("a:1234") == path("a:1234")
    assert path("a:1234") != path("b:1234")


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
    assert store["kv_role"] == "kv_both"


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
    extra = cfg["kv_connector_extra_config"]
    assert isinstance(extra["lookup_rpc_port"], str) and extra["lookup_rpc_port"]
    assert extra["lookup_rpc_port"] != other["kv_connector_extra_config"]["lookup_rpc_port"]


def test_extra_config_cannot_override_lookup_rpc_port():
    pool = KVCachePoolConfig(enabled=True, extra_config={"lookup_rpc_port": 19001})
    cfg = build_pd_kv_transfer_config(
        role="prefill",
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
        patch("verl.workers.rollout.vllm.kv_cache_pool._registered_stop_hooks", set()),
    ):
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
    # Concurrent callers converge on one actor instead of racing on the name.
    assert kwargs["get_if_exists"] is True
    # Like the manager actor, the master reserves no CPU slot.
    assert kwargs["num_cpus"] == 0
    strategy = kwargs["scheduling_strategy"]
    assert isinstance(strategy, NodeAffinitySchedulingStrategy)
    assert strategy.node_id == _DRIVER_NODE_ID
    assert strategy.soft is False
    p.options_handle.remote.assert_called_once()
    p.actor.start.remote.assert_called_once()
    assert cfg.kv_cache_pool.mooncake_master.address == _MASTER_ADDRESS
    p.atexit_reg.assert_called_once()
    p.kill.assert_not_called()


def test_setup_retains_new_master_when_ray_reuses_job_id():
    with _patch_setup_ray() as p:
        setup_kv_cache_pool(_rollout_cfg())
        p.runtime.return_value.get_node_id.return_value = "b" * 56
        new_actor = MagicMock()
        p.options_handle.remote.return_value = new_actor
        setup_kv_cache_pool(_rollout_cfg())
    assert p.atexit_reg.call_count == 2
    assert p.atexit_reg.call_args.args[1] is new_actor


def test_setup_kv_cache_pool_second_call_reuses_actor_and_registers_one_hook():
    first, second = _rollout_cfg(), _rollout_cfg()
    with _patch_setup_ray() as p:
        setup_kv_cache_pool(first)
        setup_kv_cache_pool(second)
    # Both calls go through get_if_exists + start(); start() is idempotent on the actor.
    assert p.actor.start.remote.call_count == 2
    assert first.kv_cache_pool.mooncake_master.address == _MASTER_ADDRESS
    assert second.kv_cache_pool.mooncake_master.address == _MASTER_ADDRESS
    p.atexit_reg.assert_called_once()


def test_setup_kv_cache_pool_auto_start_false_skips_actor():
    cfg = _rollout_cfg(auto_start=False)
    with _patch_setup_ray() as p:
        setup_kv_cache_pool(cfg)
    p.options.assert_not_called()
    assert cfg.kv_cache_pool.mooncake_master.address is None


def test_setup_kv_cache_pool_kills_actor_if_start_fails():
    cfg = _rollout_cfg()
    with _patch_setup_ray() as p:
        p.ray_get.side_effect = RuntimeError("start failed")
        with pytest.raises(RuntimeError, match="start failed"):
            setup_kv_cache_pool(cfg)
    p.kill.assert_called_once_with(p.actor)
    p.atexit_reg.assert_not_called()
    assert cfg.kv_cache_pool.mooncake_master.address is None


def test_stop_master_at_exit_tolerates_ray_shutdown():
    actor = MagicMock()
    with patch("ray.is_initialized", return_value=False), patch("ray.get") as ray_get:
        _stop_master_at_exit(actor)
    ray_get.assert_not_called()
    with patch("ray.is_initialized", return_value=True), patch("ray.get", side_effect=RuntimeError("gone")):
        _stop_master_at_exit(actor)  # must not raise during interpreter exit


def test_actor_start_is_idempotent_while_master_alive():
    actor = MooncakeMasterActor()
    actor._address = "10.0.0.1:50051"
    with (
        patch.object(actor, "_child_is_alive", return_value=True),
        patch.object(actor._proc, "start") as proc_start,
    ):
        assert actor.start({"port": 0}) == "10.0.0.1:50051"
    proc_start.assert_not_called()


def test_actor_start_restarts_after_master_died():
    actor = MooncakeMasterActor()
    actor._address = "10.0.0.1:50051"
    with (
        patch("verl.workers.rollout.vllm.kv_cache_pool.ray.util.get_node_ip_address", return_value="10.0.0.2"),
        patch.object(actor, "_child_is_alive", return_value=False),
        patch.object(actor._proc, "start") as proc_start,
        patch.object(actor, "_wait_until_listening"),
    ):
        assert actor.start({"port": 50052}) == "10.0.0.2:50052"
    proc_start.assert_called_once()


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


def test_materialize_mooncake_config_user_file_missing_master(tmp_path):
    path = tmp_path / "user.json"
    path.write_text("{}")
    config = SimpleNamespace(
        kv_cache_pool=KVCachePoolConfig(
            enabled=True,
            mooncake_master={"auto_start": False},
            mooncake_store={"config_path": str(path)},
        ),
    )
    with pytest.raises(ValueError, match="master_server_address"):
        materialize_mooncake_config(config, {})


def test_materialize_does_not_write_destination_in_place(tmp_path):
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


def _make_spawn_replica(*, kv_cache_pool=None):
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
        )
    )
    replica = vLLMPDReplica.__new__(vLLMPDReplica)
    replica.replica_rank = 0
    replica.config = cfg
    replica.model_config = None
    replica.gpus_per_node = 8
    replica.gpus_per_replica_node = 8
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


def test_spawn_injects_pool_env():
    replica = _make_spawn_replica()
    preexisting = {"kv_connector": "preexisting"}
    _, env_vars, remote_kwargs = _spawn(replica, kv_transfer_config=preexisting)
    assert env_vars["MOONCAKE_CONFIG_PATH"] == mooncake_json_path("job-1", replica.config.kv_cache_pool)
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
    assert env_vars["MOONCAKE_CONFIG_PATH"] == mooncake_json_path("job-1", replica.config.kv_cache_pool)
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


def _gpu_materialize(tmp_path, *, store, sleep=True, address="10.0.0.1:50051"):
    config = SimpleNamespace(
        enable_sleep_mode=sleep,
        kv_cache_pool=KVCachePoolConfig(enabled=True, mooncake_master={"address": address}, mooncake_store=store),
    )
    dest = tmp_path / "mooncake.json"
    with patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value="cuda"):
        materialize_mooncake_config(config, {"MOONCAKE_CONFIG_PATH": str(dest)})
    return json.loads(dest.read_text())


def test_materialize_missing_address_explains_setup(tmp_path):
    with pytest.raises(ValueError, match="setup_kv_cache_pool"):
        _gpu_materialize(tmp_path, store={"device_name": "mlx5_0"}, address=None)


def test_materialize_tcp_with_sleep_says_how_to_fix(tmp_path):
    with pytest.raises(ValueError, match="only sleeps over RDMA") as ei:
        _gpu_materialize(tmp_path, store={"protocol": "tcp"})
    assert "enable_sleep_mode=False" in str(ei.value)


def test_materialize_rdma_without_device_name_names_the_nic(tmp_path):
    with pytest.raises(ValueError, match="ibv_devices"):
        _gpu_materialize(tmp_path, store={"protocol": "rdma"})


def test_materialize_tcp_without_sleep_writes_json(tmp_path):
    data = _gpu_materialize(tmp_path, store={"protocol": "tcp"}, sleep=False)
    assert data["protocol"] == "tcp"
    assert data["device_name"] == ""


def test_materialize_npu_skips_gpu_sleep_rules(tmp_path):
    dest = tmp_path / "mooncake.json"
    config = SimpleNamespace(
        enable_sleep_mode=True,
        kv_cache_pool=KVCachePoolConfig(
            enabled=True, mooncake_master={"address": "10.0.0.1:50051"}, mooncake_store={"protocol": "tcp"}
        ),
    )
    with patch("verl.workers.rollout.vllm.kv_cache_pool.get_device_name", return_value="npu"):
        materialize_mooncake_config(config, {"MOONCAKE_CONFIG_PATH": str(dest)})
    assert json.loads(dest.read_text())["protocol"] == "ascend"


def test_check_pool_invalidation_accepts_gpu_store_under_salt():
    kv_cfg = build_kv_transfer_config(
        is_npu=False, kv_cache_pool=KVCachePoolConfig(enabled=True), kv_buffer_device="cuda"
    )
    check_pool_invalidation("salt", kv_cfg)


def test_check_pool_invalidation_rejects_unverified_npu_store_under_salt():
    # RolloutConfig cannot see this connector: the pool builds it after config validation.
    kv_cfg = build_kv_transfer_config(
        is_npu=True, kv_cache_pool=KVCachePoolConfig(enabled=True), kv_buffer_device="npu"
    )
    with pytest.raises(ValueError, match="AscendStoreConnector"):
        check_pool_invalidation("salt", kv_cfg)


def test_check_pool_invalidation_ignores_reset():
    kv_cfg = build_kv_transfer_config(
        is_npu=True, kv_cache_pool=KVCachePoolConfig(enabled=True), kv_buffer_device="npu"
    )
    check_pool_invalidation("reset", kv_cfg)


def _warn_cfg(*, enabled=True, invalidation="reset", pd=False, auto_start=True):
    return OmegaConf.create(
        {
            "external_kv_cache_invalidation": invalidation,
            "disaggregation": {"enabled": pd},
            "kv_cache_pool": {"enabled": enabled, "mooncake_master": {"auto_start": auto_start, "address": None}},
        }
    )


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, True),
        ({"invalidation": "salt"}, False),
        ({"enabled": False}, False),
    ],
)
def test_warn_if_shared_reset(kwargs, expected, caplog):
    with caplog.at_level("WARNING", logger="verl.workers.rollout.vllm.kv_cache_pool"):
        assert warn_if_shared_reset(_warn_cfg(**kwargs)) is expected
    assert ("remove_all" in caplog.text) is expected


def test_warn_if_shared_reset_pd_explains_salt_gap(caplog):
    with caplog.at_level("WARNING", logger="verl.workers.rollout.vllm.kv_cache_pool"):
        warn_if_shared_reset(_warn_cfg(pd=True))
    assert "PD rollout does not support 'salt'" in caplog.text


def test_setup_warns_even_without_auto_start(caplog):
    with _patch_setup_ray() as p, caplog.at_level("WARNING", logger="verl.workers.rollout.vllm.kv_cache_pool"):
        setup_kv_cache_pool(_warn_cfg(auto_start=False))
    p.options.assert_not_called()
    assert "remove_all" in caplog.text
