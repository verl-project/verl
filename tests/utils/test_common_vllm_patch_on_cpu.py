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

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


def _load_common_vllm_patch_module():
    module_path = Path(__file__).parents[2] / "verl" / "workers" / "rollout" / "vllm" / "patch" / "common_patch.py"
    spec = importlib.util.spec_from_file_location("test_common_vllm_patch", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_fake_vllm(monkeypatch, *, pick_fn, create_tcp_store_fn, launch_core_engines_fn):
    vllm_pkg = ModuleType("vllm")
    vllm_config_pkg = ModuleType("vllm.config")
    vllm_parallel_mod = ModuleType("vllm.config.parallel")
    vllm_dist_pkg = ModuleType("vllm.distributed")
    vllm_dist_utils_mod = ModuleType("vllm.distributed.utils")
    vllm_v1_pkg = ModuleType("vllm.v1")
    vllm_v1_engine_pkg = ModuleType("vllm.v1.engine")
    vllm_v1_engine_utils_mod = ModuleType("vllm.v1.engine.utils")
    vllm_v1_core_client_mod = ModuleType("vllm.v1.engine.core_client")
    vllm_entrypoints_pkg = ModuleType("vllm.entrypoints")
    vllm_cli_pkg = ModuleType("vllm.entrypoints.cli")
    vllm_serve_mod = ModuleType("vllm.entrypoints.cli.serve")

    class ParallelConfig:
        pass

    if pick_fn is not None:
        ParallelConfig._pick_stateless_dp_port = pick_fn

    vllm_parallel_mod.ParallelConfig = ParallelConfig
    vllm_dist_utils_mod.create_tcp_store = create_tcp_store_fn
    vllm_v1_engine_utils_mod.launch_core_engines = launch_core_engines_fn
    vllm_v1_core_client_mod.launch_core_engines = launch_core_engines_fn
    vllm_serve_mod.launch_core_engines = launch_core_engines_fn

    vllm_pkg.config = vllm_config_pkg
    vllm_config_pkg.parallel = vllm_parallel_mod
    vllm_pkg.distributed = vllm_dist_pkg
    vllm_dist_pkg.utils = vllm_dist_utils_mod
    vllm_pkg.v1 = vllm_v1_pkg
    vllm_v1_pkg.engine = vllm_v1_engine_pkg
    vllm_v1_engine_pkg.utils = vllm_v1_engine_utils_mod
    vllm_v1_engine_pkg.core_client = vllm_v1_core_client_mod
    vllm_pkg.entrypoints = vllm_entrypoints_pkg
    vllm_entrypoints_pkg.cli = vllm_cli_pkg
    vllm_cli_pkg.serve = vllm_serve_mod

    for name, mod in (
        ("vllm", vllm_pkg),
        ("vllm.config", vllm_config_pkg),
        ("vllm.config.parallel", vllm_parallel_mod),
        ("vllm.distributed", vllm_dist_pkg),
        ("vllm.distributed.utils", vllm_dist_utils_mod),
        ("vllm.v1", vllm_v1_pkg),
        ("vllm.v1.engine", vllm_v1_engine_pkg),
        ("vllm.v1.engine.utils", vllm_v1_engine_utils_mod),
        ("vllm.v1.engine.core_client", vllm_v1_core_client_mod),
        ("vllm.entrypoints", vllm_entrypoints_pkg),
        ("vllm.entrypoints.cli", vllm_cli_pkg),
        ("vllm.entrypoints.cli.serve", vllm_serve_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    return vllm_dist_utils_mod, vllm_v1_engine_utils_mod, vllm_v1_core_client_mod, vllm_serve_mod


def _buggy_pick_stateless_dp_port(self):
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    return 0, s


def _fixed_pick_stateless_dp_port(self):
    import socket

    family = socket.AF_INET6 if ":" in self.data_parallel_master_ip else socket.AF_INET
    s = socket.socket(family, socket.SOCK_STREAM)
    return 0, s


def test_patch_bypasses_ipv6_coord_store_and_propagates_reexports(monkeypatch):
    patch_module = _load_common_vllm_patch_module()
    calls = []

    def fake_create_tcp_store(host, port, *args, **kwargs):
        calls.append((host, port, kwargs))
        return SimpleNamespace(port=45678)

    @contextmanager
    def fake_launch_core_engines(vllm_config):
        from vllm.distributed.utils import create_tcp_store

        pc = vllm_config.parallel_config
        store = create_tcp_store(
            pc.data_parallel_master_ip,
            0,
            is_master=True,
            world_size=-1,
            wait_for_workers=False,
        )
        pc._coord_store_port = store.port
        # Non-coord-store calls must still pass through untouched.
        other = create_tcp_store(pc.data_parallel_master_ip, 12345, is_master=False, world_size=4)
        yield (pc._coord_store_port, other.port)

    dist_utils, engine_utils, core_client, serve = _install_fake_vllm(
        monkeypatch,
        pick_fn=_buggy_pick_stateless_dp_port,
        create_tcp_store_fn=fake_create_tcp_store,
        launch_core_engines_fn=fake_launch_core_engines,
    )

    assert patch_module.patch_vllm_ipv6_dp_coord_store() is True
    assert patch_module.patch_vllm_ipv6_dp_coord_store() is False
    assert core_client.launch_core_engines is engine_utils.launch_core_engines
    assert serve.launch_core_engines is engine_utils.launch_core_engines

    ipv6_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=4,
            enable_elastic_ep=False,
            data_parallel_master_ip="fdbd:dc61:11:168::85",
            _coord_store_port=0,
        )
    )
    with core_client.launch_core_engines(ipv6_cfg) as (coord_port, other_port):
        assert coord_port == 0
        assert other_port == 45678
    assert dist_utils.create_tcp_store is fake_create_tcp_store
    assert calls == [("fdbd:dc61:11:168::85", 12345, {"is_master": False, "world_size": 4})]


@pytest.mark.parametrize(
    ("dp_size", "enable_elastic_ep", "master_ip"),
    [
        (4, False, "127.0.0.1"),
        (1, False, "fdbd:dc61:11:168::85"),
        (4, True, "fdbd:dc61:11:168::85"),
    ],
)
def test_disable_vllm_ipv6_coord_store_noop_when_not_applicable(monkeypatch, dp_size, enable_elastic_ep, master_ip):
    patch_module = _load_common_vllm_patch_module()
    calls = []

    def fake_create_tcp_store(host, port, *args, **kwargs):
        calls.append((host, port, kwargs))
        return SimpleNamespace(port=55555)

    @contextmanager
    def fake_launch_core_engines(vllm_config):
        yield vllm_config

    dist_utils, _, _, _ = _install_fake_vllm(
        monkeypatch,
        pick_fn=_buggy_pick_stateless_dp_port,
        create_tcp_store_fn=fake_create_tcp_store,
        launch_core_engines_fn=fake_launch_core_engines,
    )

    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            enable_elastic_ep=enable_elastic_ep,
            data_parallel_master_ip=master_ip,
        )
    )
    with patch_module.disable_vllm_ipv6_coord_store(cfg):
        assert dist_utils.create_tcp_store is fake_create_tcp_store
        store = dist_utils.create_tcp_store(master_ip, 0, is_master=True, world_size=-1)
        assert store.port == 55555

    assert len(calls) == 1


def test_patch_skips_when_upstream_supports_af_inet6_or_missing(monkeypatch):
    patch_module = _load_common_vllm_patch_module()

    @contextmanager
    def fake_launch_core_engines(vllm_config):
        yield vllm_config

    for pick_fn in (_fixed_pick_stateless_dp_port, None):
        _, engine_utils, _, _ = _install_fake_vllm(
            monkeypatch,
            pick_fn=pick_fn,
            create_tcp_store_fn=lambda *a, **k: SimpleNamespace(port=1),
            launch_core_engines_fn=fake_launch_core_engines,
        )
        assert patch_module.patch_vllm_ipv6_dp_coord_store() is False
        assert engine_utils.launch_core_engines is fake_launch_core_engines


def test_disable_vllm_ipv6_coord_store_restores_on_exception(monkeypatch):
    patch_module = _load_common_vllm_patch_module()

    def fake_create_tcp_store(host, port, *args, **kwargs):
        return SimpleNamespace(port=1234)

    @contextmanager
    def fake_launch_core_engines(vllm_config):
        yield vllm_config

    dist_utils, _, _, _ = _install_fake_vllm(
        monkeypatch,
        pick_fn=_buggy_pick_stateless_dp_port,
        create_tcp_store_fn=fake_create_tcp_store,
        launch_core_engines_fn=fake_launch_core_engines,
    )
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=4,
            enable_elastic_ep=False,
            data_parallel_master_ip="::1",
        )
    )
    with pytest.raises(RuntimeError, match="boom"):
        with patch_module.disable_vllm_ipv6_coord_store(cfg):
            assert dist_utils.create_tcp_store is not fake_create_tcp_store
            raise RuntimeError("boom")
    assert dist_utils.create_tcp_store is fake_create_tcp_store
