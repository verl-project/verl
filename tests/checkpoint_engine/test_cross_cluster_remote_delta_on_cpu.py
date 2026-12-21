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
"""CPU & live HTTP integration tests for standalone remote rollout service and ``vllm_remote_delta`` engine."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pytest
import torch
import uvicorn

from verl.checkpoint_engine.base import CheckpointEngineRegistry
from verl.checkpoint_engine.delta_sync.sparse_disk_v2 import apply_patch_file_to_state, patch_file, tensor_sha256
from verl.checkpoint_engine.remote_delta_checkpoint_engine import CrossClusterDeltaCheckpointEngine
from verl.workers.rollout.vllm.remote_rollout_service import (
    RemoteDeltaWorkerExtension,
    RemoteRolloutBackendState,
    create_remote_rollout_app,
    encode_ndarray_payload,
    parse_args,
)
from verl.workers.rollout.vllm.remote_vllm_replica import RemoteVLLMHttpServer


def _state_digests(state: dict[str, torch.Tensor]) -> dict[str, str]:
    return {k: tensor_sha256(v) for k, v in state.items()}


class _StrictSparseDiskTestEngine:
    """In-memory mock vLLM engine enforcing exact ``SparseDiskWeightTransferEngine`` two-stage contracts."""

    def __init__(self, initial_weights: dict[str, torch.Tensor], *, fail_commit_at_version: int | None = None) -> None:
        self.cold_start_weights = {k: v.clone() for k, v in initial_weights.items()}
        self.gpu_weights = {k: v.clone() for k, v in initial_weights.items()}
        self.host_copy: dict[str, torch.Tensor] | None = None
        self.host_copy_version: int = 0
        self.loaded_version: int = 0
        self.patch_dir: Path | None = None
        self.verify_sha256: bool = True
        self.frozen_prefixes: tuple[str, ...] = ()
        self.in_weight_update: bool = False
        self.fail_commit_at_version = fail_commit_at_version
        self.stage_delay_s: float = 0.0
        self.commit_entered_event: asyncio.Event | None = None
        self.commit_release_event: asyncio.Event | None = None

    async def generate_tokens_for_test(
        self,
        *,
        request_id: str,
        prompt_ids: list[int],
        max_tokens: int,
        sampling_params: dict[str, Any],
        global_steps: int | None,
        weight_version: int,
    ) -> dict[str, Any]:
        sig = int(round(float(self.gpu_weights["layer.0.weight"].float().sum().item()) * 100)) % 10000
        toks = [(prompt_ids[0] + sig + i) % 32000 for i in range(min(max_tokens, 4))]
        extra: dict[str, Any] = {"global_steps": global_steps, "weight_version": weight_version}
        if sampling_params.get("logprobs"):
            k = int(sampling_params["logprobs"])
            extra["response_topk_ids"] = encode_ndarray_payload(
                np.arange(len(toks) * k, dtype=np.int32).reshape(len(toks), k)
            )
            extra["response_topk_log_probs"] = encode_ndarray_payload(np.full((len(toks), k), -0.5, dtype=np.float32))
            extra["response_support_complete"] = encode_ndarray_payload(np.zeros((len(toks),), dtype=np.bool_))
        return {
            "token_ids": toks,
            "log_probs": [-0.25] * len(toks) if sampling_params.get("logprobs") is not None else None,
            "stop_reason": "completed",
            "num_preempted": 0,
            "extra_fields": extra,
        }

    async def abort_all_for_test(self, abort_only: bool = False) -> dict[str, Any]:
        return {"aborted_count": 0, "request_ids": []}

    async def resume_generation(self) -> None:
        return None

    async def delta_init_for_test(self, init_info: dict[str, Any]) -> None:
        self.patch_dir = Path(init_info["patch_dir"])
        self.verify_sha256 = bool(init_info.get("verify_sha256", False))
        self.frozen_prefixes = tuple(init_info.get("frozen_prefixes") or ())
        self.host_copy = {k: v.clone() for k, v in self.cold_start_weights.items()}
        self.host_copy_version = int(init_info.get("base_version", 0))
        self.loaded_version = self.host_copy_version

    async def delta_reset_for_test(self) -> None:
        self.host_copy = None
        self.host_copy_version = 0
        self.loaded_version = 0
        self.patch_dir = None

    async def catalog_info_for_test(self, include_digests: bool = False) -> dict[str, Any]:
        src = self.host_copy if self.host_copy is not None else self.cold_start_weights
        dtypes = {k: str(v.dtype).removeprefix("torch.") for k, v in src.items()}
        digests = {k: tensor_sha256(v) for k, v in src.items() if v.numel() > 0} if include_digests else {}
        return {"dtypes": dtypes, "base_sha256": digests}

    async def delta_start_for_test(self) -> None:
        if self.in_weight_update:
            raise RuntimeError("Weight update already active")
        self.in_weight_update = True

    def _apply_up_to(self, target: int) -> None:
        assert self.host_copy is not None and self.patch_dir is not None
        while self.host_copy_version < target:
            p = patch_file(self.patch_dir, self.host_copy_version + 1)
            apply_patch_file_to_state(
                self.host_copy,
                p,
                verify_sha256=self.verify_sha256,
                require_base_sha256=self.verify_sha256,
                frozen_prefixes=self.frozen_prefixes,
            )
            self.host_copy_version += 1

    async def delta_stage_for_test(self, version: int) -> None:
        if self.stage_delay_s > 0:
            await asyncio.sleep(self.stage_delay_s)
        await asyncio.to_thread(self._apply_up_to, int(version))

    async def delta_update_for_test(self, update_info: dict[str, Any]) -> None:
        ver = int(update_info["version"])
        stage_only = bool(update_info.get("stage_only", False))
        await asyncio.to_thread(self._apply_up_to, ver)
        if not stage_only:
            if not self.in_weight_update:
                raise RuntimeError("update_weights(stage_only=False) called outside start_weight_update")
            if self.commit_entered_event is not None:
                self.commit_entered_event.set()
            if self.commit_release_event is not None:
                await self.commit_release_event.wait()
            if self.fail_commit_at_version is not None and ver == self.fail_commit_at_version:
                for t in self.gpu_weights.values():
                    t.fill_(float("nan"))
                raise RuntimeError(f"Simulated mid-commit GPU reload crash at version {ver}")
            assert self.host_copy is not None
            for k, v in self.host_copy.items():
                self.gpu_weights[k].copy_(v)
            self.loaded_version = ver

    async def delta_finish_for_test(self, weight_version: str | None) -> None:
        self.in_weight_update = False

    async def parameter_sha256_for_test(self, names: list[str] | None = None) -> dict[str, Any]:
        wanted = set(names) if names is not None else None
        digests = {
            k: tensor_sha256(v)
            for k, v in self.gpu_weights.items()
            if (wanted is None or k in wanted) and v.numel() > 0
        }
        return {
            "weight_version": self.loaded_version,
            "workers": [{"rank": 0, "has_reload_plan": False, "num_parameters": len(digests), "digests": digests}],
        }


class _LiveUvicornServer:
    def __init__(
        self,
        initial_weights: dict[str, torch.Tensor],
        patch_dir: Path,
        api_key: str = "unit-test-secret",
        *,
        fail_commit_at_version: int | None = None,
        sparse_disk_version: int = 2,
        supported_compressions: list[str] | None = None,
    ) -> None:
        self.mock_engine = _StrictSparseDiskTestEngine(initial_weights, fail_commit_at_version=fail_commit_at_version)
        self.backend = RemoteRolloutBackendState(
            engine=self.mock_engine,
            patch_dir=patch_dir,
            model_path="mock/qwen-test",
            max_model_len=256,
            dtype="bfloat16",
            sparse_disk_version=sparse_disk_version,
            supported_compressions=supported_compressions,
        )
        self.app = create_remote_rollout_app(self.backend, api_key=api_key)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._server = uvicorn.Server(
            uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning", lifespan="off")
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self) -> None:
        self._thread.start()
        deadline = time.monotonic() + 15.0
        while not self._server.started:
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out starting live test uvicorn server")
            time.sleep(0.02)

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10.0)
        self.backend.close()


class _FakeTrainerModelEngine:
    def __init__(self, weights: dict[str, torch.Tensor]) -> None:
        self.weights = weights

    def get_per_tensor_param(self, layered_summon: bool = False, base_sync_done: bool = True):
        return ((k, v) for k, v in self.weights.items()), None


def test_cross_cluster_http_two_stage_delta_auth_catchup_and_dirty_fence(tmp_path: Path) -> None:
    torch.manual_seed(77)
    init_w = {
        "layer.0.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "layer.1.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "layer.1.norm_fp32": torch.randn(32, dtype=torch.float32),
    }

    srv0 = _LiveUvicornServer(init_w, tmp_path / "r0_patches", api_key="cluster-key-123")
    srv1 = _LiveUvicornServer(init_w, tmp_path / "r1_patches", api_key="cluster-key-123")
    srv0.start()
    srv1.start()

    async def _exercise() -> None:
        # 1. Unauthorized requests must be rejected with HTTP 401
        bad_fwd = RemoteVLLMHttpServer(endpoint=srv0.url, replica_rank=0, api_key="wrong-key", max_retries=1)
        try:
            with pytest.raises(RuntimeError, match="HTTP 401"):
                await bad_fwd.check_health()
        finally:
            await bad_fwd.close()

        fwd0 = RemoteVLLMHttpServer(endpoint=srv0.url, replica_rank=0, api_key="cluster-key-123")
        fwd1 = RemoteVLLMHttpServer(endpoint=srv1.url, replica_rank=1, api_key="cluster-key-123")
        trainer_weights = {k: v.clone() for k, v in init_w.items()}
        fake_engine = _FakeTrainerModelEngine(trainer_weights)
        ckpt_engine = CrossClusterDeltaCheckpointEngine(
            bucket_size=64 << 20,
            is_master=True,
            mode="xor",
            compression="auto",
            block_bytes=32,
            verify_sha256=True,
            skip_seed=False,
            max_retained_versions=2,
            verify_live_gpu_sha256=True,
        )
        assert CheckpointEngineRegistry.get("vllm_remote_delta") is CrossClusterDeltaCheckpointEngine
        try:
            await fwd0.wait_until_healthy(timeout_s=5.0)
            await fwd1.wait_until_healthy(timeout_s=5.0)
            ckpt_engine.configure_targets([fwd0, fwd1], [1, 1])

            # Initial full seed (v1) + incremental XOR step (v2)
            m0 = await ckpt_engine.send_weights(fake_engine, global_steps=0)
            assert m0 is not None and m0["checkpoint_engine/version"] == 1.0
            trainer_weights["layer.0.weight"][0, :8] += 0.5
            trainer_weights["layer.1.norm_fp32"][:4] -= 0.25
            m1 = await ckpt_engine.send_weights(fake_engine, global_steps=1)
            assert m1 is not None and m1["checkpoint_engine/version"] == 2.0
            assert _state_digests(srv0.mock_engine.gpu_weights) == _state_digests(trainer_weights)
            assert _state_digests(srv1.mock_engine.gpu_weights) == _state_digests(trainer_weights)

            gen_out = await fwd0.generate([10, 20, 30], {"max_tokens": 3, "topk_log_probs": 2}, request_id="req-step1")
            assert gen_out.extra_fields["global_steps"] == 1
            assert gen_out.extra_fields["response_topk_ids"].shape == (3, 2)

            # Mid-run restart of replica 1 within retained history -> incremental XOR replay
            srv1.stop()
            srv1_restarted = _LiveUvicornServer(init_w, tmp_path / "r1_patches_new1", api_key="cluster-key-123")
            srv1_restarted.start()
            await fwd1.close()
            fwd1_new = RemoteVLLMHttpServer(endpoint=srv1_restarted.url, replica_rank=1, api_key="cluster-key-123")
            try:
                ckpt_engine.configure_targets([fwd0, fwd1_new], [1, 1])
                trainer_weights["layer.1.weight"][3, :16] -= 0.75
                m2 = await ckpt_engine.send_weights(fake_engine, global_steps=2)
                assert m2 is not None and m2["checkpoint_engine/version"] == 3.0
                assert _state_digests(srv1_restarted.mock_engine.gpu_weights) == _state_digests(trainer_weights)
            finally:
                await fwd1_new.close()
                srv1_restarted.stop()

            # Pruned history (v1 evicted since max_retained_versions=2) -> automatic full replace resync
            srv1_pruned = _LiveUvicornServer(init_w, tmp_path / "r1_patches_new2", api_key="cluster-key-123")
            srv1_pruned.start()
            fwd1_pruned = RemoteVLLMHttpServer(endpoint=srv1_pruned.url, replica_rank=1, api_key="cluster-key-123")
            try:
                ckpt_engine.configure_targets([fwd0, fwd1_pruned], [1, 1])
                trainer_weights["layer.0.weight"][5, :] += 0.125
                m3 = await ckpt_engine.send_weights(fake_engine, global_steps=3)
                assert m3 is not None and m3["checkpoint_engine/version"] == 4.0
                assert _state_digests(srv1_pruned.mock_engine.gpu_weights) == _state_digests(trainer_weights)
                assert (await fwd1_pruned.check_health())["base_version"] == 3
            finally:
                await fwd1_pruned.close()
                srv1_pruned.stop()

            # Mid-commit GPU reload crash latches weights_dirty=True and rejects generation with HTTP 503
            srv_fail = _LiveUvicornServer(
                init_w, tmp_path / "r_fail_patches", api_key="cluster-key-123", fail_commit_at_version=1
            )
            srv_fail.start()
            fwd_fail = RemoteVLLMHttpServer(endpoint=srv_fail.url, replica_rank=0, api_key="cluster-key-123")
            fail_ckpt = CrossClusterDeltaCheckpointEngine(
                bucket_size=64 << 20, is_master=True, mode="xor", skip_seed=False
            )
            try:
                fail_ckpt.configure_targets([fwd_fail], [1])
                with pytest.raises(RuntimeError, match="commit_failed"):
                    await fail_ckpt.send_weights(fake_engine, global_steps=1)
                assert (await fwd_fail.check_health())["weights_dirty"] is True
                with pytest.raises(RuntimeError, match="HTTP 503"):
                    await fwd_fail.generate([1, 2], {"max_tokens": 2}, request_id="dirty-req")
                with pytest.raises(RuntimeError, match="HTTP 409"):
                    await fwd_fail.resume_generation()
            finally:
                fail_ckpt.close_local_resources()
                await fwd_fail.close()
                srv_fail.stop()
        finally:
            ckpt_engine.close_local_resources()
            await fwd0.close()
            await fwd1.close()

    try:
        asyncio.run(_exercise())
    finally:
        srv0.stop()
        srv1.stop()


def test_event_synchronized_commit_parking_pending_baseline_guard_and_cli_tls(tmp_path: Path) -> None:
    torch.manual_seed(303)
    init_w = {"layer.0.weight": torch.randn(16, 16, dtype=torch.bfloat16)}
    srv = _LiveUvicornServer(init_w, tmp_path / "park_srv", api_key="park-key")
    srv.start()

    async def _run() -> None:
        fwd = RemoteVLLMHttpServer(endpoint=srv.url, replica_rank=0, api_key="park-key")
        weights = {"layer.0.weight": init_w["layer.0.weight"].clone()}
        fake_eng = _FakeTrainerModelEngine(weights)
        ce = CrossClusterDeltaCheckpointEngine(
            bucket_size=64 << 20,
            is_master=True,
            mode="xor",
            skip_seed=True,
            verify_live_gpu_sha256=True,
        )
        try:
            ce.configure_targets([fwd], [1])
            await ce.send_weights(fake_eng, global_steps=0)

            # Deterministic event-synchronized commit parking test (zero timing flake)
            commit_entered = asyncio.Event()
            commit_release = asyncio.Event()
            srv.mock_engine.commit_entered_event = commit_entered
            srv.mock_engine.commit_release_event = commit_release

            weights["layer.0.weight"] += 1.0
            sync_task = asyncio.create_task(ce.send_weights(fake_eng, global_steps=1))
            await asyncio.wait_for(commit_entered.wait(), timeout=10.0)
            assert srv.backend._submission_paused is True
            assert srv.backend.weights_dirty is False

            gen_task = asyncio.create_task(fwd.generate([5, 6], {"max_tokens": 2}, request_id="parked-1"))
            await asyncio.sleep(0.05)
            assert not gen_task.done()
            commit_release.set()

            _, gen_res = await asyncio.gather(sync_task, gen_task)
            assert gen_res.stop_reason == "completed"
            assert gen_res.extra_fields["global_steps"] == 1
            srv.mock_engine.commit_entered_event = None
            srv.mock_engine.commit_release_event = None

            # Pending baseline commit guard: resume_generation must reject before replacement delta_commit
            await fwd.delta_init(base_version=2, verify_sha256=True, run_id="manual-resync", keep_paused=True)
            with pytest.raises(RuntimeError, match="HTTP 409"):
                await fwd.resume_generation()
        finally:
            ce.close_local_resources()
            await fwd.close()

    try:
        asyncio.run(_run())
    finally:
        srv.stop()

    with pytest.raises(SystemExit):
        parse_args(["--model", "Qwen/Qwen3-0.6B", "--load-format", "dummy"])
    with pytest.raises(SystemExit):
        parse_args(["--model", "Qwen/Qwen3-0.6B", "--ssl-keyfile", "/tmp/k.pem"])
    parsed_tls = parse_args(
        ["--model", "Qwen/Qwen3-0.6B", "--ssl-keyfile", "/tmp/k.pem", "--ssl-certfile", "/tmp/c.pem"]
    )
    assert parsed_tls.ssl_keyfile == "/tmp/k.pem" and parsed_tls.ssl_certfile == "/tmp/c.pem"


def test_mixed_v1_v2_capability_and_multiworker_poll_idempotence(tmp_path: Path) -> None:
    # Multi-worker poll idempotence
    class _DummyWorker(RemoteDeltaWorkerExtension):
        def __init__(self, rank: int, fail: bool) -> None:
            self.rank = rank
            self.weight_transfer_engine = object()
            ex = self._get_verl_stage_executor()
            self._verl_last_stage_status = None
            if fail:
                self._verl_stage_future = ex.submit(lambda: (_ for _ in ()).throw(ValueError("bad base sha")))
            else:

                def _slow() -> int:
                    time.sleep(0.06)
                    return 3

                self._verl_stage_future = ex.submit(_slow)

    w0, w1 = _DummyWorker(0, fail=True), _DummyWorker(1, fail=False)
    time.sleep(0.01)
    first_w0 = w0.verl_poll_stage_sparse_disk()
    assert first_w0["done"] is True and "bad base sha" in (first_w0["error"] or "")
    time.sleep(0.08)
    assert w0.verl_poll_stage_sparse_disk() == first_w0
    assert w1.verl_poll_stage_sparse_disk()["version"] == 3

    # Mixed sparse_disk/1 + sparse_disk/2 fleet negotiation & mid-run resync
    torch.manual_seed(909)
    init_w = {"layer.0.weight": torch.randn(16, 16, dtype=torch.bfloat16)}
    srv_v2 = _LiveUvicornServer(init_w, tmp_path / "m_v2", api_key="mix-k", sparse_disk_version=2)
    srv_v1 = _LiveUvicornServer(
        init_w, tmp_path / "m_v1", api_key="mix-k", sparse_disk_version=1, supported_compressions=["none"]
    )
    srv_v2.start()
    srv_v1.start()

    async def _run_mixed() -> None:
        f_v2 = RemoteVLLMHttpServer(endpoint=srv_v2.url, replica_rank=0, api_key="mix-k")
        f_v1 = RemoteVLLMHttpServer(endpoint=srv_v1.url, replica_rank=1, api_key="mix-k")
        weights = {"layer.0.weight": init_w["layer.0.weight"].clone()}
        fake_eng = _FakeTrainerModelEngine(weights)
        ce = CrossClusterDeltaCheckpointEngine(
            bucket_size=64 << 20, is_master=True, mode="xor", skip_seed=True, max_retained_versions=1
        )
        try:
            ce.configure_targets([f_v2, f_v1], [1, 1])
            await ce.send_weights(fake_eng, global_steps=0)
            weights["layer.0.weight"][0, :4] += 0.5
            await ce.send_weights(fake_eng, global_steps=1)
            weights["layer.0.weight"][1, :4] -= 0.25
            await ce.send_weights(fake_eng, global_steps=2)
            assert _state_digests(srv_v1.mock_engine.gpu_weights) == _state_digests(weights)

            srv_v1.stop()
            srv_v1_new = _LiveUvicornServer(
                init_w, tmp_path / "m_v1_new", api_key="mix-k", sparse_disk_version=1, supported_compressions=["none"]
            )
            srv_v1_new.start()
            f_v1_new = RemoteVLLMHttpServer(endpoint=srv_v1_new.url, replica_rank=1, api_key="mix-k")
            try:
                ce.configure_targets([f_v2, f_v1_new], [1, 1])
                weights["layer.0.weight"][2, :4] += 0.75
                await ce.send_weights(fake_eng, global_steps=3)
                assert _state_digests(srv_v2.mock_engine.gpu_weights) == _state_digests(weights)
                assert _state_digests(srv_v1_new.mock_engine.gpu_weights) == _state_digests(weights)
            finally:
                await f_v1_new.close()
                srv_v1_new.stop()
        finally:
            ce.close_local_resources()
            await f_v2.close()
            await f_v1.close()

    try:
        asyncio.run(_run_mixed())
    finally:
        srv_v2.stop()
        srv_v1.stop()


def test_striped_upload_tree_peer_fanout_dead_donor_failover_and_ssrf_guards(tmp_path: Path) -> None:
    torch.manual_seed(20261219)
    init_w = {
        "layer.0.weight": torch.randn(512, 512, dtype=torch.bfloat16),
        "layer.1.weight": torch.randn(512, 512, dtype=torch.bfloat16),
    }
    servers = [_LiveUvicornServer(init_w, tmp_path / f"fan_r{i}", api_key="fanout-secret") for i in range(3)]
    for s in servers:
        s.start()

    async def _run() -> None:
        fwds = [
            RemoteVLLMHttpServer(
                endpoint=servers[i].url,
                peer_endpoint=servers[i].url,
                replica_rank=i,
                api_key="fanout-secret",
            )
            for i in range(3)
        ]
        weights = {k: v.clone() for k, v in init_w.items()}
        fake_eng = _FakeTrainerModelEngine(weights)
        ce = CrossClusterDeltaCheckpointEngine(
            bucket_size=64 << 20,
            is_master=True,
            mode="xor",
            compression="none",
            skip_seed=True,
            upload_num_streams=4,
            upload_chunk_mbytes=1,
            peer_fanout=True,
            fanout_degree=1,
            verify_live_gpu_sha256=True,
        )
        try:
            ce.configure_targets(fwds, [1, 1, 1])
            await ce.send_weights(fake_eng, global_steps=0)

            weights["layer.0.weight"] += 0.25
            weights["layer.1.weight"] -= 0.125
            m1 = await ce.send_weights(fake_eng, global_steps=1)
            assert m1 is not None
            assert abs(m1["checkpoint_engine/wan_uploaded_mbytes"] - m1["checkpoint_engine/payload_mbytes"]) < 1e-4
            assert abs(m1["checkpoint_engine/peer_pulled_mbytes"] - 2.0 * m1["checkpoint_engine/payload_mbytes"]) < 1e-4
            for s in servers:
                assert _state_digests(s.mock_engine.gpu_weights) == _state_digests(weights)

            # Dead-donor eviction & automatic direct WAN upload fallback
            fwds_dead = [
                RemoteVLLMHttpServer(
                    endpoint=servers[0].url, peer_endpoint="http://127.0.0.1:1", replica_rank=0, api_key="fanout-secret"
                ),
                fwds[1],
                fwds[2],
            ]
            try:
                ce.configure_targets(fwds_dead, [1, 1, 1])
                weights["layer.0.weight"][0, :32] += 0.5
                m2 = await ce.send_weights(fake_eng, global_steps=2)
                assert m2 is not None and m2["checkpoint_engine/version"] == 2.0
                for s in servers:
                    assert _state_digests(s.mock_engine.gpu_weights) == _state_digests(weights)
            finally:
                await fwds_dead[0].close()

            # SSRF guard verification on /v1/verl/delta/pull_patch
            bad_cred_url = "http://" + "u" + ":" + "p" + "@127.0.0.1:19080"
            async with aiohttp.ClientSession(headers={"Authorization": "Bearer fanout-secret"}) as sess:
                for forbidden_url in (
                    "http://169.254.169.254/latest/meta-data",
                    "http://[::ffff:169.254.169.254]/latest/meta-data",
                    "http://[fd00:ec2::254]/latest/meta-data",
                    "http://[64:ff9b::a9fe:a9fe]/latest/meta-data",
                    "http://100.100.100.200/latest/meta-data",
                    "http://metadata.google.internal/computeMetadata/v1",
                    "ftp://127.0.0.1:19080",
                    bad_cred_url,
                    "http://127.0.0.1:19080?foo=bar",
                ):
                    async with sess.post(
                        f"{servers[0].url}/v1/verl/delta/pull_patch",
                        json={"version": 1, "source_url": forbidden_url, "expected_sha256": "b" * 64},
                    ) as resp:
                        assert resp.status == 400, f"Expected 400 for {forbidden_url}, got {resp.status}"
        finally:
            ce.close_local_resources()
            for f in fwds:
                await f.close()

    try:
        asyncio.run(_run())
    finally:
        for s in servers:
            s.stop()
