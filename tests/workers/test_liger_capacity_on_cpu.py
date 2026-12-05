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

import pytest
from omegaconf import OmegaConf

from verl.workers.engine_workers import _plan_liger_flsce_capacity


@pytest.fixture
def config():
    return OmegaConf.create(
        {
            "model": {
                "use_liger": False,
                "use_fused_kernels": True,
                "fused_kernel_options": {"impl_backend": "liger"},
            },
            "actor": {
                "strategy": "megatron",
                "ppo_max_token_len_per_gpu": 32768,
                "megatron": {"context_parallel_size": 2, "tensor_model_parallel_size": 4},
            },
            "rollout": {"log_prob_max_token_len_per_gpu": 65536},
            "ref": {
                "strategy": "megatron",
                "log_prob_max_token_len_per_gpu": 16384,
                "megatron": {"context_parallel_size": 1, "tensor_model_parallel_size": 2},
            },
        }
    )


@pytest.mark.parametrize(
    "role, expected",
    [("actor_rollout_ref", (131072, 2)), ("actor_rollout", (131072, 4)), ("ref", (16384, 2))],
)
def test_head_only_liger_reserves_all_colocated_consumers(config, role, expected):
    assert _plan_liger_flsce_capacity(config, role) == expected


@pytest.mark.parametrize(
    "backend, use_liger, fused, expected",
    [
        ("triton", True, True, (131072, 2)),
        ("tilelang", False, True, None),
        ("triton", False, True, None),
        ("liger", False, False, None),
        ("liger", True, False, None),
    ],
)
def test_capacity_uses_effective_fused_backend(config, backend, use_liger, fused, expected):
    config.model.fused_kernel_options.impl_backend = backend
    config.model.use_liger = use_liger
    config.model.use_fused_kernels = fused

    assert _plan_liger_flsce_capacity(config, "actor_rollout_ref") == expected


def test_auto_backend_does_not_reserve_liger(config, monkeypatch):
    monkeypatch.setattr("verl.workers.config.model.resolve_fused_kernel_backend", lambda _: "tilelang")
    config.model.fused_kernel_options.impl_backend = "auto"

    assert _plan_liger_flsce_capacity(config, "actor_rollout_ref") is None


def test_capacity_ignores_non_native_consumers(config):
    config.actor.megatron.dtype = "float16"

    assert _plan_liger_flsce_capacity(config, "actor_rollout_ref") == (16384, 2)

    config.ref.strategy = "fsdp2"
    assert _plan_liger_flsce_capacity(config, "actor_rollout_ref") is None
