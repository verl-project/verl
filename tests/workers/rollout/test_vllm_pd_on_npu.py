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
"""Ascend PD system tests with real vLLM-Ascend engines and Mooncake.

Set VERL_PD_ST_MODEL_PATH to local Qwen2.5-1.5B-Instruct weights and run
bash tests/special_npu/run_vllm_pd_st.sh on an eight-NPU host.
"""

import asyncio
import importlib
import os
from collections import Counter
from pathlib import Path
from uuid import uuid4

import pytest


def _unavailable(reason):
    # Dedicated ST runs must fail, rather than turn a broken environment into a green skip.
    if os.environ.get("VERL_ASCEND_PD_ST_REQUIRED") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture
def npu_runtime(monkeypatch):
    env = {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "1",
        "HCCL_HOST_SOCKET_PORT_RANGE": "auto",
        "HCCL_NPU_SOCKET_PORT_RANGE": "auto",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    for name in ("torch_npu", "torch", "ray", "vllm_ascend", "mooncake.engine"):
        try:
            importlib.import_module(name)
        except ImportError as exc:
            _unavailable(f"Ascend PD ST requires {name}: {exc}")

    import ray
    import torch

    if not torch.npu.is_available():
        _unavailable("Ascend PD ST requires real NPU devices")
    assert not ray.is_initialized(), "Run this ST in a fresh pytest process"
    ray.init(address="local", include_dashboard=False, runtime_env={"env_vars": env})
    try:
        yield ray
    finally:
        # All actors belong to this job; do not stop somebody else's Ray cluster.
        ray.shutdown()


def _observed_server_class():
    from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

    class ObservedPDServer(vLLMHttpServer):
        """Add assertions/response provenance while preserving the real engines and connector."""

        def _build_pd_decode_kv_params(self, prefill_out, connector, transfer_id, request_id):
            assert connector == "MooncakeConnectorV1"
            returned = prefill_out.extra_fields.get("kv_transfer_params")
            assert returned, f"{request_id}: P returned no KV handoff"
            for name in ("remote_block_ids", "remote_engine_id", "remote_request_id", "remote_host", "remote_port"):
                assert name in returned, f"{request_id}: missing native connector field {name}"
            assert returned["remote_engine_id"], f"{request_id}: missing native producer identity"
            params = super()._build_pd_decode_kv_params(prefill_out, connector, transfer_id, request_id)
            assert params["remote_engine_id"] == returned["remote_engine_id"]
            # A successful local-prompt fallback on D must not count as successful PD coverage.
            assert params["do_remote_prefill"] is True, f"{request_id}: no transferable KV; D would fall back"
            assert params["do_remote_decode"] is False
            return params

        async def generate(self, *args, **kwargs):
            if self._disaggregation_role == "decode":
                params = kwargs.get("kv_transfer_params") or {}
                assert params.get("do_remote_prefill") is True
                assert params.get("do_remote_decode") is False
                assert params.get("remote_block_ids")
            output = await super().generate(*args, **kwargs)
            if self._disaggregation_role == "decode":
                output.extra_fields["st_decode_engine_id"] = self._disaggregation_kv_transfer_config["engine_id"]
            return output

        def st_engine_identity(self):
            return self._disaggregation_role, self._disaggregation_kv_transfer_config["engine_id"]

    return ObservedPDServer


@pytest.mark.parametrize(
    "n_prefill,n_decode,prefill_tp,decode_tp",
    [(1, 1, 1, 1), (2, 2, 2, 2), (1, 2, 2, 1)],
    ids=["1p1d-tp1", "2p2d-tp2", "1p2d-ptp2-dtp1"],
)
def test_ascend_mooncake_pd(npu_runtime, n_prefill, n_decode, prefill_tp, decode_tp):
    from verl.workers.config import DisaggregationConfig, HFModelConfig, RolloutConfig
    from verl.workers.rollout.replica import get_rollout_replica_class

    ray = npu_runtime
    world_size = n_prefill * prefill_tp + n_decode * decode_tp
    assert ray.cluster_resources().get("NPU", 0) >= world_size, f"This case requires {world_size} NPUs"
    model_path = Path(os.environ.get("VERL_PD_ST_MODEL_PATH", "~/models/Qwen/Qwen2.5-1.5B-Instruct")).expanduser()
    assert model_path.is_dir(), f"Prepare local model weights first: {model_path}"
    model_config = HFModelConfig(path=str(model_path))
    config = RolloutConfig(
        name="vllm",
        mode="async",
        load_format="auto",  # No trainer in this test: load real pretrained weights from disk.
        tensor_model_parallel_size=prefill_tp,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        prompt_length=512,
        response_length=16,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=8,
        gpu_memory_utilization=0.3,
        enforce_eager=True,
        enable_prefix_caching=False,
        disaggregation=DisaggregationConfig(
            enabled=True,
            transfer_backend="mooncake",
            prefill_replicas=n_prefill,
            decode_replicas=n_decode,
            decode_tensor_model_parallel_size=decode_tp,
        ),
    )
    replica_class = get_rollout_replica_class("vllm", disaggregation_enabled=True)
    replica = replica_class(0, config, model_config, gpus_per_node=world_size)
    replica.server_class = ray.remote(_observed_server_class())

    async def exercise():
        # Driver and engines deliberately share one machine, matching the supported PD layout.
        await asyncio.wait_for(replica.init_standalone(), timeout=900)
        entries = replica.get_request_server_endpoints()
        metrics = replica.get_metrics_server_endpoints()
        assert len(entries) == n_prefill
        assert len(metrics) == n_prefill + n_decode
        assert len({address for address, _ in metrics}) == n_prefill + n_decode
        assert {address for address, _ in entries} == {
            address for address, labels in metrics if labels["pd_role"] == "prefill"
        }
        identities = await asyncio.gather(*[server.st_engine_identity.remote() for server in replica.servers])
        assert [role for role, _ in identities] == ["prefill"] * n_prefill + ["decode"] * n_decode
        assert len({engine_id for _, engine_id in identities}) == n_prefill + n_decode
        decode_ids = [engine_id for role, engine_id in identities if role == "decode"]

        async def exercise_prefill(index, handle):
            refs = []
            for request_index in range(2 * n_decode):
                messages = [{"role": "user", "content": f"Explain gravity in simple terms. Example {request_index}."}]
                prompt_ids = model_config.tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True, return_dict=False
                )
                refs.append(
                    handle.generate.remote(
                        prompt_ids=prompt_ids,
                        sampling_params={"temperature": 0.0, "max_tokens": 16, "ignore_eos": True},
                        request_id=f"pd_st_p{index}_{uuid4().hex}",
                    )
                )
            outputs = await asyncio.wait_for(asyncio.gather(*refs), timeout=180)
            for output in outputs:
                assert output.stop_reason == "length", output
                assert len(output.token_ids) == 16, output
                assert all(0 <= token < len(model_config.tokenizer) for token in output.token_ids)
            # Each P owns an independent round-robin cursor: every D must serve two requests per P.
            assert Counter(output.extra_fields["st_decode_engine_id"] for output in outputs) == Counter(
                {engine_id: 2 for engine_id in decode_ids}
            )

        await asyncio.gather(*[exercise_prefill(i, handle) for i, (_, handle) in enumerate(entries)])

    asyncio.run(exercise())
