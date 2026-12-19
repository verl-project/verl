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
"""GPU test: rollout.kv_cache_pool shares prefix KV across vLLM replicas through a real Mooncake store.

Complements test_vllm_prefix_cache_versioning.py, which uses vLLM CPU offloading as a stand-in
for a shared store. Here two replicas (one GPU each) attach MooncakeStoreConnector to one
job-level mooncake_master over TCP, so it runs on any 2-GPU box without RDMA NICs.
vLLM's MooncakeStoreConnector.supports_sleep_mode only accepts protocol='rdma' with a device
name, so TCP runs need enable_sleep_mode=False (standalone rollout, no trainer colocation).

What it checks
  1. Cross-replica hit: replica 0 computes a prompt, replica 1 serves the same prompt from the
     store. This fails if PYTHONHASHSEED differs between replicas.
  2. A new weight version starts cold on both replicas ("reset" and "salt").
  3. After a local-only reset, "salt" still hits the shared store and "reset" does not.

Usage (two GPUs):
  pip install "vllm==0.35.0" "mooncake-transfer-engine-cuda13==0.3.14"
  pytest tests/workers/rollout/rollout_vllm/test_vllm_kv_cache_pool.py -v -s

Environment overrides:
  KV_POOL_TEST_MODEL_PATH  model (default ~/models/Qwen/Qwen2.5-0.5B-Instruct)
  KV_POOL_DEVICE_NAME      Mooncake device_name; empty by default (TCP needs no NIC name)
"""

import asyncio
import os
import shutil
import time

import pytest
import ray
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from verl.workers.rollout.replica import abort_rollout_replicas, get_rollout_replica_class
from verl.workers.rollout.vllm.kv_cache_pool import setup_kv_cache_pool

MODEL_PATH = os.path.expanduser(os.getenv("KV_POOL_TEST_MODEL_PATH", "~/models/Qwen/Qwen2.5-0.5B-Instruct"))
DEVICE_NAME = os.getenv("KV_POOL_DEVICE_NAME", "")
CONFIG_DIR = os.path.join(os.path.dirname(__file__), "../../../../verl/trainer/config")

# Long enough to fill several KV blocks (block size 16).
PROMPT_IDS = list(range(1000, 1400))

pytestmark = pytest.mark.skipif(
    shutil.which("mooncake_master") is None,
    reason="mooncake_master not on PATH (install mooncake-transfer-engine-cuda13)",
)


def _make_config(mode):
    with initialize_config_dir(config_dir=os.path.abspath(CONFIG_DIR), version_base=None):
        config = compose(config_name="ppo_trainer")
    rollout = config.actor_rollout_ref.rollout
    config.actor_rollout_ref.model.path = MODEL_PATH
    rollout.name = "vllm"
    rollout.tensor_model_parallel_size = 1
    rollout.prompt_length = 512
    rollout.response_length = 16
    rollout.max_model_len = 1024
    rollout.max_num_seqs = 8
    rollout.gpu_memory_utilization = 0.4
    rollout.enforce_eager = True
    rollout.load_format = "auto"
    rollout.enable_prefix_caching = True
    rollout.external_kv_cache_invalidation = mode
    with open_dict(rollout):
        # TCP cannot sleep (vLLM 0.35 rejects it); this test never colocates a trainer.
        rollout.enable_sleep_mode = False
        rollout.kv_cache_pool.enabled = True
        rollout.kv_cache_pool.mooncake_store.protocol = "tcp"
        rollout.kv_cache_pool.mooncake_store.device_name = DEVICE_NAME
        # Keep host RAM modest: 2 replicas x (segment + buffer).
        rollout.kv_cache_pool.mooncake_store.global_segment_size = "2GB"
        rollout.kv_cache_pool.mooncake_store.local_buffer_size = "1GB"
        rollout.kv_cache_pool.mooncake_master.log_output = True
    return config


def _cached_tokens(handle, request_id):
    output = ray.get(
        handle.generate.remote(
            prompt_ids=PROMPT_IDS,
            sampling_params={"temperature": 0.0, "max_tokens": 4},
            request_id=request_id,
        )
    )
    # Let the Store connector finish its async put before the next request.
    time.sleep(2)
    return output.extra_fields["num_cached_tokens"]


def _weight_sync(replicas, global_steps):
    # The trainer pauses every replica before it changes weights; mirror that ordering.
    asyncio.run(abort_rollout_replicas(replicas))
    if global_steps is not None:
        ray.get([r._server_handle.set_global_steps.remote(global_steps) for r in replicas])
    asyncio.run(_gather(*[r.resume_generation() for r in replicas]))


async def _gather(*coros):
    return await asyncio.gather(*coros)


@pytest.mark.parametrize("mode", ["reset", "salt"])
def test_kv_cache_pool_shares_prefix_across_replicas(mode):
    ray.init(ignore_reinit_error=True, runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "false"}})
    try:
        if ray.cluster_resources().get("GPU", 0) < 2:
            pytest.skip("The two standalone replicas require at least two Ray GPUs")
        config = _make_config(mode)
        rollout_cfg = config.actor_rollout_ref.rollout
        # LLMServerManager.create normally does this; standalone replicas need it explicitly.
        setup_kv_cache_pool(rollout_cfg)
        assert rollout_cfg.kv_cache_pool.mooncake_master.address

        replica_cls = get_rollout_replica_class("vllm")
        replicas = [
            replica_cls(
                replica_rank=rank, config=rollout_cfg, model_config=config.actor_rollout_ref.model, gpus_per_node=1
            )
            for rank in range(2)
        ]
        asyncio.run(_gather(*[r.init_standalone() for r in replicas]))
        h0, h1 = (r._server_handle for r in replicas)

        _weight_sync(replicas, 1)
        assert _cached_tokens(h0, "r0-v1-first") == 0, "first request on a fresh pool must be cold"
        cross = _cached_tokens(h1, "r1-v1-first")
        assert cross > 0, "replica 1 must hit KV that replica 0 stored (shared prefix hashes)"

        _weight_sync(replicas, 2)
        assert _cached_tokens(h1, "r1-v2-first") == 0, "a new weight version must start cold"
        assert _cached_tokens(h0, "r0-v2-cross") > 0, "same version, other replica, must hit"

        # Abort without a version change: local caches clear in both modes.
        _weight_sync(replicas, None)
        hit = _cached_tokens(h0, "r0-v2-after-local-reset")
        if mode == "salt":
            assert hit > 0, "salt keeps the shared store"
        else:
            assert hit == 0, "reset wipes the shared store"
    finally:
        ray.shutdown()
