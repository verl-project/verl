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

import json
from dataclasses import make_dataclass
from types import SimpleNamespace

import pytest

# vllm is not part of the `cpu` extra (it conflicts with the cpu torch world), so
# cpu_unit_tests skips this module; vllm.yml runs it in the vllm venv.
pytest.importorskip("vllm")

from verl.workers.rollout.vllm.utils.vllm_utils import (
    _optional_bool_vllm_args,
    _resolve_vllm_weight_sync_local_rank,
    build_cli_args_from_config,
    vLLMColocateWorkerExtension,
)


class TestBuildCliArgsFromConfig:
    """Tests for CLI argument serialization from config dictionaries."""

    def test_string_value(self):
        """String values become '--key value'."""
        config = {"model": "gpt2"}
        result = build_cli_args_from_config(config)
        assert result == ["--model", "gpt2"]

    def test_integer_value(self):
        """Integer values are converted to strings."""
        config = {"tensor-parallel-size": 4}
        result = build_cli_args_from_config(config)
        assert result == ["--tensor-parallel-size", "4"]

    def test_float_value(self):
        """Float values are converted to strings."""
        config = {"temperature": 0.7}
        result = build_cli_args_from_config(config)
        assert result == ["--temperature", "0.7"]

    def test_bool_true(self):
        """Bool True adds flag without value."""
        config = {"enable-prefix-caching": True}
        result = build_cli_args_from_config(config)
        assert result == ["--enable-prefix-caching"]

    def test_bool_false(self):
        """Optional[bool] args emit '--no-key' for an explicit False."""
        config = {"enable-prefix-caching": False}
        result = build_cli_args_from_config(config)
        assert result == ["--no-enable-prefix-caching"]

    def test_bool_false_plain_bool_omitted(self):
        """Bool False on a plain-bool arg is skipped (parser default is False)."""
        config = {"enforce_eager": False}
        result = build_cli_args_from_config(config)
        assert result == []

    def test_bool_false_union_str_arg_omitted(self):
        """Bool False on a `bool | str | None` arg is skipped (string flag, no --no- form)."""
        config = {"hf_token": False}
        result = build_cli_args_from_config(config)
        assert result == []

    def test_bool_false_underscore_key(self):
        """Underscore keys emit the negative flag in the key's own spelling."""
        config = {"enable_prefix_caching": False}
        result = build_cli_args_from_config(config)
        assert result == ["--no-enable_prefix_caching"]

    def test_bool_false_non_engine_arg_omitted(self):
        """Bool False on args unknown to AsyncEngineArgs is omitted."""
        config = {"disable-log-requests": False}
        result = build_cli_args_from_config(config)
        assert result == []

    def test_delayed_and_true_plain_bool_defaults(self, monkeypatch):
        import vllm.engine.arg_utils as arg_utils

        args_class = make_dataclass(
            "Args",
            [
                ("delayed", bool, None),
                ("enabled", bool, True),
                ("disabled", bool, False),
                ("optional", bool | None, None),
                ("token", bool | str | None, None),
            ],
        )
        _optional_bool_vllm_args.cache_clear()
        try:
            monkeypatch.setattr(arg_utils, "AsyncEngineArgs", args_class)
            result = build_cli_args_from_config(
                dict.fromkeys(["delayed", "enabled", "disabled", "optional", "token", "unknown"], False)
            )
            assert result == ["--no-delayed", "--no-enabled", "--no-optional"]
        finally:
            _optional_bool_vllm_args.cache_clear()

    def test_none_value(self):
        """None values are skipped."""
        config = {"lora-path": None}
        result = build_cli_args_from_config(config)
        assert result == []

    def test_list_values(self):
        """List values are expanded into multiple arguments."""
        config = {"cudagraph-capture-sizes": [1, 2, 4, 8]}
        result = build_cli_args_from_config(config)
        assert result == ["--cudagraph-capture-sizes", "1", "2", "4", "8"]

    def test_empty_list(self):
        """Empty lists are skipped (vLLM nargs='+' requires at least one value)."""
        config = {"cudagraph-capture-sizes": []}
        result = build_cli_args_from_config(config)
        assert result == []

    def test_list_with_strings(self):
        """List of strings is properly expanded."""
        config = {"allowed-origins": ["http://localhost", "http://example.com"]}
        result = build_cli_args_from_config(config)
        assert result == ["--allowed-origins", "http://localhost", "http://example.com"]

    def test_dict_value(self):
        """Dict values are JSON serialized."""
        config = {"extra-config": {"key": "value", "nested": True}}
        result = build_cli_args_from_config(config)
        assert result[0] == "--extra-config"
        # JSON output may have different key ordering, so parse and compare
        assert json.loads(result[1]) == {"key": "value", "nested": True}

    def test_mixed_config(self):
        """Test a realistic mixed configuration."""
        config = {
            "tensor-parallel-size": 4,
            "enable-prefix-caching": True,
            "disable-log-requests": False,
            "lora-path": None,
            "cudagraph-capture-sizes": [1, 2, 4, 8],
            "max-model-len": 2048,
        }
        result = build_cli_args_from_config(config)

        # Check expected args are present
        assert "--tensor-parallel-size" in result
        assert "4" in result
        assert "--enable-prefix-caching" in result
        assert "--cudagraph-capture-sizes" in result
        assert "1" in result
        assert "8" in result
        assert "--max-model-len" in result
        assert "2048" in result

        # Check skipped values are not present
        assert "--disable-log-requests" not in result
        assert "--lora-path" not in result

    def test_preserves_order(self):
        """Arguments should preserve dictionary order (Python 3.7+)."""
        config = {"first": "a", "second": "b", "third": "c"}
        result = build_cli_args_from_config(config)
        assert result == ["--first", "a", "--second", "b", "--third", "c"]

    def test_empty_config(self):
        """Empty config returns empty list."""
        config = {}
        result = build_cli_args_from_config(config)
        assert result == []

    def test_single_element_list(self):
        """Single element list works correctly."""
        config = {"sizes": [42]}
        result = build_cli_args_from_config(config)
        assert result == ["--sizes", "42"]


class TestCliArgsVllmParserRoundTrip:
    """Serialized args must round-trip through vLLM's serve CLI parser."""

    @staticmethod
    def _build_parser():
        import vllm.entrypoints.cli.serve as serve_mod
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        parser = FlexibleArgumentParser(description="test")
        subparsers = parser.add_subparsers(required=False, dest="subparser")
        for cmd in serve_mod.cmd_init():
            cmd.subparser_init(subparsers).set_defaults(dispatch_function=cmd.cmd)
        return parser

    def test_explicit_false_survives_parsing(self):
        """Explicit False survives parse_args and AsyncEngineArgs.from_cli_args."""
        from vllm.engine.arg_utils import AsyncEngineArgs

        parser = self._build_parser()
        config = {
            "skip_tokenizer_init": False,
            "enable_chunked_prefill": True,
            "enable_prefix_caching": False,
            "enable_sleep_mode": True,
            "enforce_eager": False,
            "disable_log_stats": False,
        }
        argv = ["serve", "dummy-model"] + build_cli_args_from_config(config)
        namespace = parser.parse_args(args=argv)
        engine_args = AsyncEngineArgs.from_cli_args(namespace)
        assert engine_args.enable_prefix_caching is False
        assert engine_args.enable_chunked_prefill is True
        assert engine_args.enable_sleep_mode is True
        assert engine_args.skip_tokenizer_init is False
        assert engine_args.enforce_eager is False
        assert engine_args.disable_log_stats is False

    @pytest.mark.parametrize("spelling", ["enable_flashinfer_autotune", "enable-flashinfer-autotune"])
    @pytest.mark.parametrize("enabled", [False, True])
    def test_autotune_explicit_value_survives_parser(self, spelling, enabled):
        from vllm.engine.arg_utils import AsyncEngineArgs

        if "enable_flashinfer_autotune" not in AsyncEngineArgs.__dataclass_fields__:
            pytest.skip("installed vLLM predates the autotune engine flag")
        parser = self._build_parser()
        argv = ["serve", "dummy-model"] + build_cli_args_from_config({spelling: enabled})
        namespace = parser.parse_args(args=argv)
        engine_args = AsyncEngineArgs.from_cli_args(namespace)
        assert engine_args.enable_flashinfer_autotune is enabled


class TestEngineKwargsManagedArgs:
    """engine_kwargs may not set vLLM args that verl derives from its own config."""

    @staticmethod
    def _preprocess(engine_kwargs, backend=None):
        from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer

        checkpoint_engine = SimpleNamespace(backend=backend) if backend else None
        server = SimpleNamespace(
            config=SimpleNamespace(checkpoint_engine=checkpoint_engine),
            _mooncake_lookup_rpc_port=12345,
        )
        vLLMHttpServer._preprocess_engine_kwargs(server, engine_kwargs)

    @pytest.mark.parametrize(
        "key,points_to",
        [
            ("enable_expert_parallel", "rollout.expert_parallel_size"),
            ("enable-expert-parallel", "rollout.expert_parallel_size"),
            ("tensor_parallel_size", "rollout.tensor_model_parallel_size"),
            ("enable_return_routed_experts", "rollout.enable_rollout_routing_replay"),
            ("enable_tower_connector_lora", "actor_rollout_ref.model.lora"),
        ],
        ids=["ep", "ep-hyphen", "tp", "r3", "tower-connector-lora"],
    )
    def test_rejects_managed_arg(self, key, points_to):
        with pytest.raises(ValueError, match=points_to):
            self._preprocess({key: True})

    def test_passes_through_other_args(self, monkeypatch):
        monkeypatch.setenv("VLLM_RELOAD_MODE", "")
        monkeypatch.delenv("VLLM_RELOAD_MODE", raising=False)
        engine_kwargs = {"max_num_seqs": 8}
        self._preprocess(engine_kwargs)
        assert engine_kwargs["max_num_seqs"] == 8

    @pytest.mark.parametrize("key", ["mamba_cache_mode", "mamba-cache-mode"])
    def test_obsolete_mamba_align_only_removed_on_new_vllm(self, key, monkeypatch):
        from packaging.version import Version

        from verl.workers.rollout.vllm import vllm_async_server

        for release, mode, expected in (
            ("0.34.0", "align", "align"),
            ("0.35.0", "align", None),
            ("0.35.0", "all", "all"),
        ):
            monkeypatch.setattr(vllm_async_server, "_VLLM_VERSION", Version(release))
            kwargs = {key: mode}
            self._preprocess(kwargs)
            assert kwargs.get(key) == expected

    @pytest.mark.parametrize("key", ["enable_eplb", "enable-eplb"])
    def test_sharded_nixl_rejects_eplb(self, key):
        with pytest.raises(NotImplementedError, match="EPLB"):
            self._preprocess({key: True}, backend="sharded_nixl")

    @pytest.mark.parametrize("spelling", ["kv_transfer_config", "kv-transfer-config"])
    def test_mooncake_store_gets_server_lookup_ipc_discriminator(self, spelling):
        first = {
            spelling: {
                "kv_connector": "MooncakeStoreConnector",
                "kv_role": "kv_both",
            }
        }
        second = json.loads(json.dumps(first))

        self._preprocess(first)
        self._preprocess(second)

        first_port = first[spelling]["kv_connector_extra_config"]["lookup_rpc_port"]
        second_port = second[spelling]["kv_connector_extra_config"]["lookup_rpc_port"]
        assert isinstance(first_port, int)
        assert first_port > 0
        assert second_port == first_port

    def test_mooncake_store_lookup_ipc_discriminator_changes_per_server(self):
        from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer

        def configured_port(port):
            engine_kwargs = {
                "kv_transfer_config": {
                    "kv_connector": "MooncakeStoreConnector",
                    "kv_role": "kv_both",
                }
            }
            server = SimpleNamespace(
                config=SimpleNamespace(checkpoint_engine=None),
                _mooncake_lookup_rpc_port=port,
            )
            vLLMHttpServer._preprocess_engine_kwargs(server, engine_kwargs)
            return engine_kwargs["kv_transfer_config"]["kv_connector_extra_config"]["lookup_rpc_port"]

        assert configured_port(12345) != configured_port(67890)

    def test_mooncake_store_preserves_explicit_lookup_rpc_port(self):
        engine_kwargs = {
            "kv_transfer_config": json.dumps(
                {
                    "kv_connector": "MooncakeStoreConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"lookup_rpc_port": 4567},
                }
            )
        }

        self._preprocess(engine_kwargs)

        assert engine_kwargs["kv_transfer_config"]["kv_connector_extra_config"]["lookup_rpc_port"] == 4567

    def test_zero_lookup_port_in_multiconnector_gets_actor_specific_ipc_path(self):
        connector = {"kv_connector": "MooncakeStoreConnector", "kv_connector_extra_config": {"lookup_rpc_port": 0}}
        transfer = {"kv_connector": "MultiConnector", "kv_connector_extra_config": {"connectors": [connector]}}
        kwargs = {"kv-transfer-config": transfer}
        self._preprocess(kwargs)
        updated = kwargs["kv-transfer-config"]["kv_connector_extra_config"]["connectors"][0]
        assert updated["kv_connector_extra_config"]["lookup_rpc_port"] == 12345
        assert connector["kv_connector_extra_config"]["lookup_rpc_port"] == 0

    def test_store_ipv6_address_selection(self, monkeypatch):
        from verl.workers.rollout.vllm import vllm_async_server as server

        addresses = "127.0.0.1 :: ::1 fe80::1%eth0 fd00::1 2001:4860::1"
        monkeypatch.setattr(server.subprocess, "check_output", lambda *a, **kw: addresses)
        assert server._resolve_local_ipv6_address("fd00::2") == "2001:4860::1"
        addresses = ":: ::1 fe80::1%eth0"
        assert server._resolve_local_ipv6_address("10.0.0.1") is None
        assert server._resolve_local_ipv6_address("fd00::2") == "fd00::2"

    def test_node_preflight_uses_physical_device_ids(self, tmp_path, monkeypatch):
        pytest.importorskip("vllm.distributed.mooncake_store")
        from verl.workers.rollout.vllm.vllm_async_server import _validate_mooncake_node

        path = tmp_path / "store.json"
        monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
        cfg = dict(
            metadata_server="P2PHANDSHAKE",
            master_server_address="127.0.0.1:50051",
            mode="standalone-store",
            global_segment_size=0,
            local_buffer_size="512MB",
            device_name_per_gpu=["mlx5_0", "mlx5_1"],
        )
        path.write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match="physical GPU 4"):
            _validate_mooncake_node()
        cfg["device_name_per_gpu"] *= 4
        path.write_text(json.dumps(cfg))
        _validate_mooncake_node()
        cfg["global_segment_size"] = "1GB"
        path.write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match="standalone-store"):
            _validate_mooncake_node()

    @pytest.mark.parametrize("store,expected", [(True, "0"), (False, "43")])
    def test_determinism_preserves_store_hash_seed_across_replicas(self, monkeypatch, store, expected):
        import os

        from verl.utils.distributed import determinism
        from verl.workers.rollout.vllm.utils.vllm_utils import enable_rollout_determinism

        monkeypatch.setenv("PYTHONHASHSEED", "0")
        monkeypatch.setattr(
            determinism, "enable_full_determinism", lambda seed: os.environ.update(PYTHONHASHSEED=str(seed))
        )
        enable_rollout_determinism(43, uses_mooncake_store=store)
        assert os.environ["PYTHONHASHSEED"] == expected

    def test_only_store_servers_receive_shared_env(self, monkeypatch):
        from verl.workers.rollout.vllm.vllm_async_server import vLLMReplica

        monkeypatch.setenv("MC_MTU", "4096")
        monkeypatch.setenv("MOONCAKE_HOST_ID", "head")
        monkeypatch.delenv("PYTHONHASHSEED", raising=False)
        replica = SimpleNamespace(config=SimpleNamespace(engine_kwargs={}))
        assert "MC_MTU" not in vLLMReplica._get_server_env_vars(replica, [])
        replica.config.engine_kwargs = {"vllm": {"kv_transfer_config": {"kv_connector": "MooncakeStoreConnector"}}}
        env = vLLMReplica._get_server_env_vars(replica, [])
        assert env["MC_MTU"] == "4096"
        assert env["PYTHONHASHSEED"] == "0"
        assert "MOONCAKE_HOST_ID" not in env

    def test_ascend_rl_and_mooncake_defaults_apply_together(self, monkeypatch):
        from packaging.version import Version

        from verl.workers.rollout.vllm import vllm_async_server

        monkeypatch.setattr(vllm_async_server, "_VLLM_VERSION", Version("0.27.1"))
        monkeypatch.setattr(vllm_async_server, "is_torch_npu_available", lambda check_device: True)
        engine_kwargs = {"kv_transfer_config": {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"}}

        self._preprocess(engine_kwargs)

        assert engine_kwargs["additional_config"]["rl_config"]["enabled"] is True
        assert engine_kwargs["kv_transfer_config"]["kv_connector_extra_config"]["lookup_rpc_port"] == 12345


class TestVllmColocateZmqHandle:
    def test_dp_local_rank_offsets_tensor_parallel_rank(self):
        """DP workers on the same node must not reuse the same TP-local socket."""
        parallel_config = SimpleNamespace(
            tensor_parallel_size=2,
            data_parallel_size=4,
            data_parallel_size_local=2,
            data_parallel_rank_local=1,
        )

        assert _resolve_vllm_weight_sync_local_rank(1, parallel_config) == 3
        assert _resolve_vllm_weight_sync_local_rank(3, parallel_config) == 3

    def test_single_dp_keeps_local_rank(self):
        """The old single-DP handle layout remains unchanged."""
        parallel_config = SimpleNamespace(
            tensor_parallel_size=2,
            data_parallel_size=1,
            data_parallel_size_local=1,
            data_parallel_rank_local=0,
        )

        assert _resolve_vllm_weight_sync_local_rank(1, parallel_config) == 1

    def test_uses_global_dp_rank_when_local_rank_is_unset(self):
        parallel_config = SimpleNamespace(
            tensor_parallel_size=2,
            data_parallel_size=4,
            data_parallel_size_local=2,
            data_parallel_rank_local=None,
            data_parallel_rank=3,
        )

        assert _resolve_vllm_weight_sync_local_rank(0, parallel_config) == 2

    def test_zmq_handle_uses_resolved_dp_rank(self, monkeypatch):
        parallel_config = SimpleNamespace(
            tensor_parallel_size=2,
            data_parallel_size=4,
            data_parallel_size_local=2,
            data_parallel_rank_local=1,
        )
        worker = SimpleNamespace(
            local_rank=1,
            model_runner=SimpleNamespace(
                vllm_config=SimpleNamespace(parallel_config=parallel_config),
            ),
        )
        monkeypatch.setenv("VERL_REPLICA_RANK", "2")
        monkeypatch.setenv("VERL_RAY_JOB_ID", "job-123")

        handle = vLLMColocateWorkerExtension._get_zmq_handle(worker)

        assert handle == "ipc:///tmp/rl-colocate-zmq-job-123-replica-2-rank-3.sock"


@pytest.mark.parametrize(
    ("moe", "inherited_group", "wrap_in_hf_config"),
    [
        pytest.param("MXFP8", None, False, id="bare-recipe"),
        pytest.param("MXFP8", "group_0", True, id="hf-inherited-mxfp8"),
        pytest.param("FP8_BLOCK", "group_moe", False, id="explicit-mxfp8-other-default"),
    ],
)
def test_ascend_mxfp8_hf_overrides_match_presets_and_config_file(
    monkeypatch, tmp_path, moe, inherited_group, wrap_in_hf_config
):
    """Exercise group format inheritance when serializing the engine's HF overrides."""
    from verl.workers.config.rollout import RolloutQuantizationConfig
    from verl.workers.rollout.vllm import vllm_async_server

    monkeypatch.setattr(vllm_async_server, "get_platform", lambda: SimpleNamespace(device_name="npu"))
    presets = RolloutQuantizationConfig(linear="MXFP8", moe=moe)
    server = object.__new__(vllm_async_server.vLLMHttpServer)
    server.config = SimpleNamespace(quantization=presets)
    server.model_config = SimpleNamespace(local_path=str(tmp_path))
    expected = server._apply_quantization()
    recipe = presets.build_quantization_config(str(tmp_path))
    assert expected == {"quantization_config": {**recipe, "format": "mixed-precision"}}

    if inherited_group is not None:
        recipe["format"] = recipe["config_groups"][inherited_group].pop("format")
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"quantization_config": recipe} if wrap_in_hf_config else recipe))
    server.config.quantization = RolloutQuantizationConfig(config_file=str(path))
    assert server._apply_quantization() == expected


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
