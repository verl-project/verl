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
"""GPU PD system tests with real vLLM engines: NIXL, Mooncake, and Mooncake + kv_cache_pool.

GPU counterpart of test_vllm_pd_on_npu.py. Prefill and decode engines run standalone on one
host (no trainer), so vLLM sleep mode is off and every case also runs without RDMA NICs:
NIXL over UCX (CUDA IPC / TCP) and Mooncake with mooncake_protocol / store protocol "tcp".

Cases
  nixl-1p1d-tp1, nixl-1p1d-tp2          NixlConnector handoff (2 / 4 GPUs)
  mooncake-1p1d-tp1, mooncake-1p1d-tp2  MooncakeConnector over TCP; tp2 re-checks the TP>1
                                        caveat reported in #6243 (2 / 4 GPUs)
  mooncake-pool-1p1d-tp1                MultiConnector [MooncakeConnector, MooncakeStoreConnector]
                                        from rollout.kv_cache_pool (2 GPUs)

Usage:
  pip install nixl "mooncake-transfer-engine-cuda13==0.3.14"
  VERL_PD_GPU_MODEL_PATH=~/models/Qwen/Qwen2.5-0.5B-Instruct \
    pytest tests/workers/rollout/test_vllm_pd_on_gpu.py -v -s
"""

import asyncio
import importlib
import importlib.util
import os
import shutil
from collections import Counter
from pathlib import Path
from uuid import uuid4

import pytest

_CASES = [
    # id, backend, use_pool, prefill_tp, decode_tp
    ("nixl-1p1d-tp1", "nixl", False, 1, 1),
    ("nixl-1p1d-tp2", "nixl", False, 2, 2),
    ("mooncake-1p1d-tp1", "mooncake", False, 1, 1),
    ("mooncake-1p1d-tp2", "mooncake", False, 2, 2),
    ("mooncake-pool-1p1d-tp1", "mooncake", True, 1, 1),
]


@pytest.fixture
def gpu_runtime():
    for name in ("torch", "ray", "vllm"):
        try:
            importlib.import_module(name)
        except ImportError as exc:
            pytest.skip(f"GPU PD test requires {name}: {exc}")
    import ray
    import torch

    if not torch.cuda.is_available():
        pytest.skip("GPU PD test requires CUDA devices")
    assert not ray.is_initialized(), "Run this test in a fresh pytest process"
    ray.init(address="local", include_dashboard=False, runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "false"}})
    try:
        yield ray
    finally:
        ray.shutdown()


def _observed_server_class():
    from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer

    class ObservedPDServer(vLLMHttpServer):
        """Assert that every decode request takes the remote-prefill path; keep real engines."""

        def _build_pd_decode_kv_params(self, prefill_out, connector, transfer_id, request_id):
            params = super()._build_pd_decode_kv_params(prefill_out, connector, transfer_id, request_id)
            if connector == "NixlConnector":
                assert prefill_out.extra_fields.get("kv_transfer_params"), f"{request_id}: P returned no handoff"
            # A local-prompt fallback on D must not count as PD coverage.
            assert params["do_remote_prefill"] is True, f"{request_id}: no transferable KV"
            assert params["do_remote_decode"] is False
            return params

        async def generate(self, *args, **kwargs):
            if self._disaggregation_role == "decode":
                params = kwargs.get("kv_transfer_params") or {}
                assert params.get("do_remote_prefill") is True
            output = await super().generate(*args, **kwargs)
            if self._disaggregation_role == "decode":
                output.extra_fields["st_decode_engine_id"] = self._disaggregation_kv_transfer_config["engine_id"]
            return output

        def st_engine_identity(self):
            return self._disaggregation_role, self._disaggregation_kv_transfer_config["engine_id"]

        def st_connector_names(self):
            cfg = self._disaggregation_kv_transfer_config
            if cfg["kv_connector"] == "MultiConnector":
                return [c["kv_connector"] for c in cfg["kv_connector_extra_config"]["connectors"]]
            return [cfg["kv_connector"]]

    return ObservedPDServer


def _start_pool_master(ray):
    """Start the job-level mooncake_master the way LLMServerManager.create does."""
    from omegaconf import OmegaConf

    from verl.workers.config.kv_cache_pool import MooncakeMasterConfig
    from verl.workers.rollout.vllm.kv_cache_pool import setup_kv_cache_pool

    if shutil.which("mooncake_master") is None:
        pytest.skip("mooncake_master not on PATH (install mooncake-transfer-engine-cuda13)")
    cfg = OmegaConf.create(
        {"kv_cache_pool": {"enabled": True, "mooncake_master": OmegaConf.structured(MooncakeMasterConfig())}}
    )
    setup_kv_cache_pool(cfg)
    return cfg.kv_cache_pool.mooncake_master.address


@pytest.mark.parametrize(
    "backend,use_pool,prefill_tp,decode_tp",
    [case[1:] for case in _CASES],
    ids=[case[0] for case in _CASES],
)
def test_vllm_pd_on_gpu(gpu_runtime, backend, use_pool, prefill_tp, decode_tp):
    from verl.workers.config import DisaggregationConfig, HFModelConfig, RolloutConfig
    from verl.workers.rollout.replica import get_rollout_replica_class

    ray = gpu_runtime
    world_size = prefill_tp + decode_tp
    if ray.cluster_resources().get("GPU", 0) < world_size:
        pytest.skip(f"This case requires {world_size} GPUs")
    if backend == "nixl":
        pytest.importorskip("nixl")
    elif shutil.which("mooncake_master") is None and importlib.util.find_spec("mooncake") is None:
        pytest.skip("Mooncake PD requires mooncake-transfer-engine-cuda13")

    model_path = Path(os.environ.get("VERL_PD_GPU_MODEL_PATH", "~/models/Qwen/Qwen2.5-0.5B-Instruct")).expanduser()
    assert model_path.is_dir(), f"Prepare local model weights first: {model_path}"
    model_config = HFModelConfig(path=str(model_path))

    kv_cache_pool = {"enabled": False}
    if use_pool:
        kv_cache_pool = {
            "enabled": True,
            "mooncake_master": {"address": _start_pool_master(ray)},
            "mooncake_store": {"protocol": "tcp", "global_segment_size": "2GB", "local_buffer_size": "1GB"},
        }
    config = RolloutConfig(
        name="vllm",
        mode="async",
        load_format="auto",  # No trainer: load real pretrained weights from disk.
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
        # The pool requires prefix caching; plain PD keeps it off so D cannot hit a local cache.
        enable_prefix_caching=use_pool,
        # TCP transports cannot sleep in vLLM; standalone engines never need to.
        enable_sleep_mode=False,
        kv_cache_pool=kv_cache_pool,
        disaggregation=DisaggregationConfig(
            enabled=True,
            transfer_backend=backend,
            mooncake_protocol="tcp",
            prefill_replicas=1,
            decode_replicas=1,
            decode_tensor_model_parallel_size=decode_tp,
        ),
    )
    replica_class = get_rollout_replica_class("vllm", disaggregation_enabled=True)
    replica = replica_class(0, config, model_config, gpus_per_node=world_size)
    replica.server_class = ray.remote(_observed_server_class())

    async def exercise():
        await asyncio.wait_for(replica.init_standalone(), timeout=900)
        identities = await asyncio.gather(*[server.st_engine_identity.remote() for server in replica.servers])
        assert [role for role, _ in identities] == ["prefill", "decode"]
        decode_id = identities[1][1]
        connectors = await replica.servers[0].st_connector_names.remote()
        if use_pool:
            assert connectors == ["MooncakeConnector", "MooncakeStoreConnector"], connectors
        else:
            assert connectors == ["NixlConnector" if backend == "nixl" else "MooncakeConnector"], connectors

        (_, handle) = replica.get_request_server_endpoints()[0]
        refs = []
        for i in range(4):
            messages = [{"role": "user", "content": f"Explain gravity in simple terms. Example {i}."}]
            prompt_ids = model_config.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=False
            )
            refs.append(
                handle.generate.remote(
                    prompt_ids=prompt_ids,
                    sampling_params={"temperature": 0.0, "max_tokens": 16, "ignore_eos": True},
                    request_id=f"pd_gpu_{uuid4().hex}",
                )
            )
        outputs = await asyncio.wait_for(asyncio.gather(*refs), timeout=300)
        for output in outputs:
            assert output.stop_reason == "length", output
            assert len(output.token_ids) == 16, output
        assert Counter(o.extra_fields["st_decode_engine_id"] for o in outputs) == Counter({decode_id: 4})

    asyncio.run(exercise())
