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
"""CPU unit tests for standalone external remote vLLM rollout configuration and zero-GPU forwarder."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import aiohttp.web
import numpy as np
import pytest
from omegaconf import OmegaConf

from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync
from verl.workers.config import HFModelConfig, RemoteRolloutConfig, RolloutConfig
from verl.workers.config.rollout import normalize_remote_endpoint_url, parse_remote_endpoints
from verl.workers.rollout.vllm.remote_vllm_replica import (
    RemoteVLLMHttpServer,
    RemoteVLLMReplica,
    decode_ndarray_payload,
    encode_ndarray_payload,
)


def _local_hf_model_config(tmp_path: Path) -> HFModelConfig:
    model_dir = tmp_path / "tiny_qwen2"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2ForCausalLM"],
                "model_type": "qwen2",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_hidden_layers": 2,
                "num_key_value_heads": 4,
                "vocab_size": 256,
            }
        ),
        encoding="utf-8",
    )
    return HFModelConfig(path=str(model_dir), load_tokenizer=False)


def test_remote_rollout_config_validation_and_ndarray_envelope(tmp_path: Path) -> None:
    cfg = RemoteRolloutConfig(endpoints="rollout-a.example:19080/, https://rollout-b.example:19081/v1/")
    assert cfg.enabled is True
    assert cfg.endpoints == ["http://rollout-a.example:19080", "https://rollout-b.example:19081/v1"]
    assert normalize_remote_endpoint_url("127.0.0.1:19080/") == ("http://127.0.0.1:19080", "127.0.0.1:19080")
    assert parse_remote_endpoints("a:80, b:81", normalize=True) == ["http://a:80", "http://b:81"]

    with pytest.raises(ValueError, match="duplicates"):
        RemoteRolloutConfig(endpoints=["http://127.0.0.1:19080", "127.0.0.1:19080/"])
    bad_auth_url = "http://" + "u" + ":" + "p" + "@127.0.0.1:19080"
    with pytest.raises(ValueError, match="Invalid remote rollout endpoint URL"):
        RemoteRolloutConfig(endpoints=[bad_auth_url])
    with pytest.raises(ValueError, match="query or fragment"):
        RemoteRolloutConfig(endpoints=["http://127.0.0.1:19080?x=1"])
    with pytest.raises(ValueError, match="rollout.name='vllm'"):
        RolloutConfig(name="sglang", prompt_length=64, response_length=64, remote={"endpoints": ["127.0.0.1:19080"]})

    rcfg = RolloutConfig(
        name="vllm",
        prompt_length=64,
        response_length=64,
        tensor_model_parallel_size=2,
        remote={
            "endpoints": ["http://127.0.0.1:19080", "http://127.0.0.1:19081"],
            "peer_endpoints": ["http://10.0.1.10:19080", "http://10.0.1.11:19081"],
        },
    )
    rep = RemoteVLLMReplica(replica_rank=1, config=rcfg, model_config=_local_hf_model_config(tmp_path), gpus_per_node=0)
    assert rep.endpoint == "http://127.0.0.1:19081"
    assert rep.peer_endpoint == "http://10.0.1.11:19081"
    rep_offset = RemoteVLLMReplica(
        replica_rank=5,
        config=rcfg,
        model_config=_local_hf_model_config(tmp_path),
        gpus_per_node=0,
        endpoint="http://127.0.0.1:19081",
    )
    assert rep_offset.peer_endpoint == "http://10.0.1.11:19081"
    with pytest.raises(ValueError, match="must match"):
        RemoteRolloutConfig(endpoints=["127.0.0.1:19080", "127.0.0.1:19081"], peer_endpoints=["10.0.1.10:19080"])
    assert rep.rollout_worker_use_gpu() is False
    assert rep.get_metrics_server_endpoints() == []

    # Throughput GPU accounting uses remote endpoints regardless of nnodes
    stub = PPOTrainerSeparateAsync.__new__(PPOTrainerSeparateAsync)
    stub.resource_pool_manager = SimpleNamespace(get_n_gpus=lambda: 2)
    stub.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "nnodes": 1,
                    "n_gpus_per_node": 8,
                    "tensor_model_parallel_size": 2,
                    "data_parallel_size": 1,
                    "pipeline_model_parallel_size": 1,
                    "remote": {"endpoints": ["http://127.0.0.1:19080", "http://127.0.0.1:19081"]},
                }
            }
        }
    )
    assert stub._get_n_gpus_for_throughput() == 2 + 2 * 2

    for arr in (
        np.array([[1, 2], [3, 4]], dtype=np.int32),
        np.array([[-0.1, -2.5]], dtype=np.float32),
        np.array([True, False, True], dtype=np.bool_),
    ):
        decoded = decode_ndarray_payload(encode_ndarray_payload(arr))
        assert decoded.dtype == arr.dtype
        assert np.array_equal(decoded, arr)


def test_remote_vllm_http_server_forwarder_and_deadline_budget(tmp_path: Path) -> None:
    async def _run() -> None:
        seen_auth: list[str | None] = []
        uploaded: dict[int, tuple[bytes, str | None]] = {}
        stall_health = False

        async def handle_health(request: aiohttp.web.Request) -> aiohttp.web.Response:
            seen_auth.append(request.headers.get("Authorization"))
            if stall_health:
                await asyncio.sleep(5.0)
            return aiohttp.web.json_response({"status": "ok", "world_size": 2, "tensor_parallel_size": 2})

        async def handle_generate(request: aiohttp.web.Request) -> aiohttp.web.Response:
            body = await request.json()
            topk_ids = np.array([[7, 8]], dtype=np.int32)
            return aiohttp.web.json_response(
                {
                    "token_ids": [body["prompt_ids"][0] + 1],
                    "log_probs": [-0.25],
                    "stop_reason": "completed",
                    "num_preempted": 0,
                    "extra_fields": {"response_topk_ids": encode_ndarray_payload(topk_ids)},
                }
            )

        async def handle_ctrl(request: aiohttp.web.Request) -> aiohttp.web.Response:
            return aiohttp.web.json_response({"status": "ok", "action": request.match_info["action"]})

        async def handle_put_patch(request: aiohttp.web.Request) -> aiohttp.web.Response:
            ver = int(request.match_info["ver"])
            raw = await request.read()
            uploaded[ver] = (raw, request.headers.get("X-Payload-SHA256"))
            return aiohttp.web.json_response({"status": "uploaded", "version": ver, "bytes": len(raw)})

        app = aiohttp.web.Application()
        app.router.add_get("/v1/verl/health", handle_health)
        app.router.add_post("/v1/verl/generate", handle_generate)
        app.router.add_post("/v1/verl/control/{action}", handle_ctrl)
        app.router.add_put("/v1/verl/delta/patches/{ver}", handle_put_patch)

        runner = aiohttp.web.AppRunner(app)
        await runner.setup()
        site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        fwd = RemoteVLLMHttpServer(
            endpoint=f"127.0.0.1:{port}",
            replica_rank=0,
            api_key="test-token",
            max_retries=2,
            retry_backoff_s=0.05,
        )
        try:
            health = await fwd.wait_until_healthy(timeout_s=2.0)
            assert health["world_size"] == 2
            assert fwd.remote_world_size == 2
            assert seen_auth[-1] == "Bearer test-token"

            await fwd.set_global_steps(3)
            out = await fwd.generate([10, 20], {"max_tokens": 4}, request_id="r1")
            assert out.token_ids == [11]
            assert out.extra_fields["global_steps"] == 3
            assert np.array_equal(out.extra_fields["response_topk_ids"], np.array([[7, 8]], dtype=np.int32))

            patch_path = tmp_path / "p1.bin"
            patch_path.write_bytes(b"delta-bytes-1234")
            up_res = await fwd.delta_upload_patch(1, patch_path)
            assert up_res["bytes"] == 16
            assert uploaded[1][0] == b"delta-bytes-1234"

            # Verify startup deadline strictly bounds stalled health checks instead of waiting 30s
            stall_health = True
            t0 = time.monotonic()
            with pytest.raises(TimeoutError):
                await fwd.wait_until_healthy(timeout_s=0.35)
            assert (time.monotonic() - t0) < 1.5
        finally:
            await fwd.close()
            await runner.cleanup()

    asyncio.run(_run())
