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
"""Per-teacher rollout config binding in MultiTeacherModelManager and LLMServerClient."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from omegaconf import OmegaConf

from verl.experimental.teacher_loop.teacher_manager import AsyncTeacherLLMServerManager
from verl.experimental.teacher_loop.teacher_model import MultiTeacherModelManager, TeacherModelManager
from verl.workers.config import DistillationTeacherModelConfig, RolloutConfig
from verl.workers.rollout import router as rollout_router
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerClient
from verl.workers.rollout.replica import TokenOutput


class _AsyncMethod:
    """Mimics an awaited Ray actor method handle (``.remote(...)``)."""

    def __init__(self, fn):
        self._fn = fn

    async def remote(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class _SyncMethod:
    """Mimics a fire-and-forget Ray actor method handle (``.remote(...)``)."""

    def __init__(self, fn):
        self._fn = fn

    def remote(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class _RecordingServerHandle:
    """Fake rollout server actor recording kwargs passed to ``server.generate.remote``."""

    def __init__(self, server_id: str, *, num_prompt_tokens: int = 3):
        self.server_id = server_id
        self.calls: list[dict[str, Any]] = []
        self._num_prompt_tokens = num_prompt_tokens
        self.generate = _AsyncMethod(self._generate)

    def _generate(self, **kwargs) -> TokenOutput:
        self.calls.append(kwargs)
        prompt_len = len(kwargs.get("prompt_ids", [])) or self._num_prompt_tokens
        return TokenOutput(
            token_ids=[1],
            log_probs=[-0.1],
            extra_fields={
                "prompt_ids": [[i] for i in range(prompt_len)],
                "prompt_logprobs": [[-0.5] for _ in range(prompt_len)],
            },
        )


class _FakeLoadBalancerHandle:
    """Fake load-balancer actor routing every acquire to a single recording server."""

    def __init__(self, server: _RecordingServerHandle):
        self.server = server
        self.released: list[str] = []
        self.require_acquire_fields = _AsyncMethod(lambda: [])
        self.require_release_fields = _AsyncMethod(lambda: [])
        self.acquire_server = _AsyncMethod(lambda request_id: (self.server.server_id, self.server))
        self.release_server = _SyncMethod(lambda server_id: self.released.append(server_id))


def _make_teacher_manager(
    key: str,
    *,
    engine_name: str,
    full_determinism: bool = False,
) -> tuple[TeacherModelManager, _RecordingServerHandle]:
    """Build a TeacherModelManager instance without launching Ray actors."""
    server = _RecordingServerHandle(server_id=f"teacher-{key}-{engine_name}")
    lb = _FakeLoadBalancerHandle(server)
    manager = TeacherModelManager.__new__(TeacherModelManager)
    manager.teacher_model_config = DistillationTeacherModelConfig(
        key=key,
        model_path=f"synthetic/{key}",
        num_replicas=1,
        inference=RolloutConfig(
            name=engine_name,
            full_determinism=full_determinism,
            tensor_model_parallel_size=1,
            prompt_length=16,
            response_length=8,
        ),
    )
    manager.load_balancer_handle = lb
    manager.server_addresses = [f"127.0.0.1:{8000 + len(key)}"]
    manager.server_handles = [server]
    return manager, server


def _make_multi_teacher_manager(
    *,
    student_engine: str,
    student_full_determinism: bool,
    teachers: dict[str, tuple[TeacherModelManager, _RecordingServerHandle]],
) -> MultiTeacherModelManager:
    """Build a MultiTeacherModelManager wired to prebuilt TeacherModelManagers."""
    multi = MultiTeacherModelManager.__new__(MultiTeacherModelManager)
    multi.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "name": student_engine,
                    "full_determinism": student_full_determinism,
                    "response_length": 128,
                }
            }
        }
    )
    multi.teacher_model_managers = {k: mgr for k, (mgr, _) in teachers.items()}
    return multi


@pytest.mark.asyncio
async def test_cross_engine_video_vllm_student_with_sglang_teacher():
    """SGLang teacher must receive mm_processor_output instead of raw frames even when student uses vLLM."""
    sglang_mgr, sglang_server = _make_teacher_manager("default", engine_name="sglang")
    multi = _make_multi_teacher_manager(
        student_engine="vllm",
        student_full_determinism=False,
        teachers={"default": (sglang_mgr, sglang_server)},
    )
    clients = multi.get_client()

    raw_frames = [("raw-video-tensor", {"fps": 1})]
    sglang_payload = [{"format": "processor_output", "pixel_values_videos": "pv", "video_grid_thw": [[1, 2, 2]]}]

    await clients["default"].generate(
        request_id="req-video-1",
        prompt_ids=[10, 20, 30],
        sampling_params={"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0},
        video_data=raw_frames,
        mm_processor_output=sglang_payload,
        priority=5,
    )

    assert len(sglang_server.calls) == 1
    call = sglang_server.calls[0]
    assert call["video_data"] == sglang_payload
    assert "mm_processor_output" not in call
    assert "priority" not in call


@pytest.mark.asyncio
async def test_cross_engine_video_sglang_student_with_vllm_teacher():
    """vLLM teacher must keep raw video frames and accept priority even when student uses SGLang."""
    vllm_mgr, vllm_server = _make_teacher_manager("default", engine_name="vllm")
    multi = _make_multi_teacher_manager(
        student_engine="sglang",
        student_full_determinism=False,
        teachers={"default": (vllm_mgr, vllm_server)},
    )
    clients = multi.get_client()

    raw_frames = [("raw-video-tensor", {"fps": 1})]
    sglang_payload = [{"format": "processor_output", "pixel_values_videos": "pv", "video_grid_thw": [[1, 2, 2]]}]

    await clients["default"].generate(
        request_id="req-video-2",
        prompt_ids=[10, 20, 30],
        sampling_params={"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0},
        video_data=raw_frames,
        mm_processor_output=sglang_payload,
        priority=3,
    )

    assert len(vllm_server.calls) == 1
    call = vllm_server.calls[0]
    assert call["video_data"] == raw_frames
    assert call["priority"] == 3
    assert "mm_processor_output" not in call


@pytest.mark.asyncio
async def test_sglang_teacher_drops_raw_frames_when_mm_processor_output_is_none():
    """When processor produced no video features, SGLang teacher gets None instead of raw frames."""
    sglang_mgr, sglang_server = _make_teacher_manager("default", engine_name="sglang")
    multi = _make_multi_teacher_manager(
        student_engine="vllm",
        student_full_determinism=False,
        teachers={"default": (sglang_mgr, sglang_server)},
    )
    client = multi.get_client()["default"]

    await client.generate(
        request_id="req-video-none",
        prompt_ids=[1, 2],
        sampling_params={"max_tokens": 1},
        video_data=[("raw-frames", {})],
        mm_processor_output=None,
    )

    assert len(sglang_server.calls) == 1
    assert sglang_server.calls[0]["video_data"] is None


@pytest.mark.asyncio
async def test_heterogeneous_multi_teacher_end_to_end_via_async_teacher_manager():
    """Multi-teacher OPD with one vLLM teacher and one SGLang teacher dispatches per teacher engine."""
    vllm_mgr, vllm_server = _make_teacher_manager("vllm_teacher", engine_name="vllm", full_determinism=True)
    sglang_mgr, sglang_server = _make_teacher_manager("sglang_teacher", engine_name="sglang", full_determinism=False)
    multi = _make_multi_teacher_manager(
        student_engine="vllm",
        student_full_determinism=False,
        teachers={
            "vllm_teacher": (vllm_mgr, vllm_server),
            "sglang_teacher": (sglang_mgr, sglang_server),
        },
    )
    clients = multi.get_client()

    full_cfg = OmegaConf.create(
        {
            "distillation": {
                "_target_": "verl.workers.config.DistillationConfig",
                "enabled": True,
                "n_gpus_per_node": 2,
                "nnodes": 1,
                "teacher_key": "data_source",
                "distillation_loss": {
                    "_target_": "verl.workers.config.DistillationLossConfig",
                    "loss_mode": "k3",
                    "topk": 32,
                },
                "teacher_models": {
                    "teacher_model": {
                        "_target_": "verl.workers.config.DistillationTeacherModelConfig",
                        "key": None,
                        "model_path": None,
                        "num_replicas": 0,
                    },
                    "t1": {
                        "_target_": "verl.workers.config.DistillationTeacherModelConfig",
                        "key": "vllm_teacher",
                        "model_path": "synthetic/vllm_teacher",
                        "num_replicas": 1,
                        "inference": {
                            "_target_": "verl.workers.config.RolloutConfig",
                            "name": "vllm",
                            "tensor_model_parallel_size": 1,
                            "prompt_length": 16,
                            "response_length": 8,
                            "full_determinism": True,
                        },
                    },
                    "t2": {
                        "_target_": "verl.workers.config.DistillationTeacherModelConfig",
                        "key": "sglang_teacher",
                        "model_path": "synthetic/sglang_teacher",
                        "num_replicas": 1,
                        "inference": {
                            "_target_": "verl.workers.config.RolloutConfig",
                            "name": "sglang",
                            "tensor_model_parallel_size": 1,
                            "prompt_length": 16,
                            "response_length": 8,
                            "full_determinism": False,
                        },
                    },
                },
            }
        }
    )

    teacher_manager = AsyncTeacherLLMServerManager(config=full_cfg, teacher_client=clients)
    raw_frames = [("raw-frames", {"fps": 2})]
    sglang_payload = [{"format": "processor_output", "pixel_values_videos": "pv", "video_grid_thw": [[1, 2, 2]]}]

    await teacher_manager.compute_teacher_logprobs_single(
        sequence_ids=[1, 2, 3],
        multi_modal_data={"videos": raw_frames},
        mm_processor_output=sglang_payload,
        routing_key="vllm_teacher",
    )
    await teacher_manager.compute_teacher_logprobs_single(
        sequence_ids=[4, 5, 6],
        multi_modal_data={"videos": raw_frames},
        mm_processor_output=sglang_payload,
        routing_key="sglang_teacher",
    )

    assert len(vllm_server.calls) == 1
    assert len(sglang_server.calls) == 1
    assert vllm_server.calls[0]["video_data"] == raw_frames
    assert sglang_server.calls[0]["video_data"] == sglang_payload


def test_teacher_full_determinism_overrides_student_config():
    """Each teacher client uses its own inference.full_determinism rather than student rollout config."""
    det_mgr, det_server = _make_teacher_manager("det_teacher", engine_name="vllm", full_determinism=True)
    nondet_mgr, nondet_server = _make_teacher_manager("nondet_teacher", engine_name="vllm", full_determinism=False)

    multi_student_false = _make_multi_teacher_manager(
        student_engine="vllm",
        student_full_determinism=False,
        teachers={"det_teacher": (det_mgr, det_server)},
    )
    det_client = multi_student_false.get_client()["det_teacher"]
    assert det_client._vllm_request_id("det-req-0") == "det-req-0"

    multi_student_true = _make_multi_teacher_manager(
        student_engine="vllm",
        student_full_determinism=True,
        teachers={"nondet_teacher": (nondet_mgr, nondet_server)},
    )
    nondet_client = multi_student_true.get_client()["nondet_teacher"]
    assert nondet_client._vllm_request_id("det-req-0") != "det-req-0"


def test_teacher_model_manager_forwards_full_determinism_to_router(monkeypatch: pytest.MonkeyPatch):
    """TeacherModelManager._initialize_load_balancer_handle must forward inference.full_determinism."""
    captured: dict[str, Any] = {}

    def fake_get_router_handle(**kwargs):
        captured.update(kwargs)
        return "fake-router-handle"

    monkeypatch.setattr(rollout_router, "get_router_handle", fake_get_router_handle)

    mgr, _ = _make_teacher_manager("det", engine_name="vllm", full_determinism=True)
    mgr._initialize_load_balancer_handle()

    assert mgr.load_balancer_handle == "fake-router-handle"
    assert captured["full_determinism"] is True


@pytest.mark.asyncio
async def test_llm_server_client_default_rollout_config_and_minimal_config_compat():
    """LLMServerClient falls back to config.actor_rollout_ref.rollout when rollout_config is omitted."""
    server = _RecordingServerHandle("student-server")
    lb = _FakeLoadBalancerHandle(server)
    student_cfg = OmegaConf.create(
        {"actor_rollout_ref": {"rollout": {"name": "sglang", "full_determinism": True, "response_length": 64}}}
    )
    client = LLMServerClient(config=student_cfg, load_balancer_handle=lb)
    assert client._vllm_request_id("stable-id") == "stable-id"

    sglang_payload = [{"format": "processor_output", "pixel_values_videos": "pv"}]
    await client.generate(
        request_id="stable-id",
        prompt_ids=[1, 2],
        sampling_params={"max_tokens": 1},
        video_data=[("raw", {})],
        mm_processor_output=sglang_payload,
        priority=2,
    )
    assert server.calls[0]["request_id"] == "stable-id"
    assert server.calls[0]["video_data"] == sglang_payload
    assert "priority" not in server.calls[0]

    # Lightweight stub configs without actor_rollout_ref must remain safe.
    stub_client = LLMServerClient(config=SimpleNamespace(), load_balancer_handle=lb)
    assert stub_client._vllm_request_id("x") != "x"

    # FullyAsyncLLMServerClient honors explicit rollout_config for response_length capping.
    teacher_rollout = RolloutConfig(name="vllm", response_length=32)
    async_client = FullyAsyncLLMServerClient(
        config=student_cfg,
        load_balancer_handle=None,
        rollout_config=teacher_rollout,
    )
    assert async_client._configured_response_length() == 32
