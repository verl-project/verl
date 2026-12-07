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
import multiprocessing as mp
import time
from pathlib import Path

import pytest
import torch

from verl.utils.misc.tq_node_cache import (
    NodeSharedFieldCache,
    make_shard_key,
)


def _make_jagged_routed_experts(
    seq_lens: list[int],
    num_layers: int = 8,
    top_k: int = 4,
    seed: int = 42,
) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    samples = []
    for slen in seq_lens:
        t = torch.randint(-1, 256, (slen, num_layers, top_k), dtype=torch.int16, generator=gen)
        samples.append(t)
    return torch.nested.nested_tensor(samples, layout=torch.jagged)


def _mp_worker_pull(
    rank: int,
    cache_dir_str: str,
    shard_key: str,
    barrier,
    fetch_counter,
    result_queue,
) -> None:
    """Simulated trainer rank pulling routed_experts in compute_log_prob and update_actor."""
    cache = NodeSharedFieldCache(cache_dir=Path(cache_dir_str), max_entries=4)
    seq_lens = [64, 128, 96, 160]

    async def fake_tq_fetch() -> torch.Tensor:
        with fetch_counter.get_lock():
            fetch_counter.value += 1
        # Simulate slow TransferQueue network/serialization pull.
        await asyncio.sleep(0.08)
        return _make_jagged_routed_experts(seq_lens, num_layers=8, top_k=4, seed=123)

    async def run() -> tuple[int, int, int, int, int]:
        # Phase 1: compute_log_prob (all ranks arrive simultaneously)
        barrier.wait()
        t_phase1 = await cache.get_or_fetch(shard_key, fake_tq_fetch)
        checksum1 = int(t_phase1.values().to(torch.int64).sum().item())

        # Phase 2: update_actor (all ranks reuse the exact same shard)
        barrier.wait()
        t_phase2 = await cache.get_or_fetch(shard_key, fake_tq_fetch)
        checksum2 = int(t_phase2.values().to(torch.int64).sum().item())
        return (rank, checksum1, checksum2, cache.hits, cache.peer_hits + cache.misses)

    result_queue.put(asyncio.run(run()))


@pytest.mark.parametrize("dtype", [torch.int16, torch.bfloat16, torch.float32, torch.int64])
def test_dense_tensor_roundtrip_and_cow_isolation(tmp_path: Path, dtype: torch.dtype):
    cache = NodeSharedFieldCache(cache_dir=tmp_path, max_entries=2)
    src = torch.arange(24, dtype=torch.int64).to(dtype).reshape(4, 6)
    key = make_shard_key(["p0"], [0, 1, 2, 3], f"dense_{dtype}")

    async def _fetch():
        return src

    t1 = asyncio.run(cache.get_or_fetch(key, _fetch))
    t2 = asyncio.run(cache.get_or_fetch(key, _fetch))
    assert cache.misses == 1
    assert cache.hits == 1
    assert t1.dtype == dtype and t1.shape == (4, 6)
    assert torch.equal(t1, src)
    assert torch.equal(t2, src)

    # ACCESS_COPY (MAP_PRIVATE) ensures local mutation never corrupts peer mappings.
    t1[0, 0] = 99
    assert torch.equal(t2, src)


def test_jagged_routed_experts_int16_roundtrip(tmp_path: Path):
    cache = NodeSharedFieldCache(cache_dir=tmp_path, max_entries=2)
    src = _make_jagged_routed_experts([32, 97, 15, 211], num_layers=16, top_k=8, seed=7)
    key = make_shard_key(["train_0"], [10, 11, 12, 13], "routed_experts")
    fetches = 0

    async def _fetch():
        nonlocal fetches
        fetches += 1
        return src

    out1 = asyncio.run(cache.get_or_fetch(key, _fetch))
    out2 = asyncio.run(cache.get_or_fetch(key, _fetch))
    assert fetches == 1
    assert out1.is_nested and out1.layout == torch.jagged
    assert out2.is_nested and out2.layout == torch.jagged
    assert torch.equal(out1.offsets(), src.offsets())
    assert torch.equal(out1.values(), src.values())
    assert torch.equal(out2.values(), src.values())


def test_multiprocess_single_flight_and_cross_phase_dedup(tmp_path: Path):
    """8 co-located worker processes x 2 phases (16 pulls) must issue exactly 1 TQ fetch."""
    ctx = mp.get_context("spawn")
    num_ranks = 8
    barrier = ctx.Barrier(num_ranks)
    fetch_counter = ctx.Value("i", 0)
    result_queue = ctx.Queue()
    shard_key = make_shard_key(["step_1"], list(range(4)), "routed_experts")

    expected = _make_jagged_routed_experts([64, 128, 96, 160], num_layers=8, top_k=4, seed=123)
    expected_checksum = int(expected.values().to(torch.int64).sum().item())

    procs = [
        ctx.Process(
            target=_mp_worker_pull,
            args=(r, str(tmp_path), shard_key, barrier, fetch_counter, result_queue),
        )
        for r in range(num_ranks)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    results = [result_queue.get(timeout=5) for _ in range(num_ranks)]
    assert len(results) == num_ranks
    assert fetch_counter.value == 1
    for _rank, c1, c2, fast_hits, _ in results:
        assert c1 == expected_checksum
        assert c2 == expected_checksum
        assert fast_hits >= 1  # Phase 2 hit fast path on every rank


def test_lru_eviction_keeps_mapped_views_valid(tmp_path: Path):
    cache = NodeSharedFieldCache(cache_dir=tmp_path, max_entries=2)
    tensors = []
    for step in range(4):
        key = make_shard_key([f"step_{step}"], [step], "routed_experts")
        src = torch.full((8, 4), step + 1, dtype=torch.int16)

        async def _fetch(s=src):
            return s

        t = asyncio.run(cache.get_or_fetch(key, _fetch))
        tensors.append((step + 1, t))
        time.sleep(0.01)

    # On disk at most max_entries=2 files remain.
    bin_files = list(tmp_path.glob("*.bin"))
    assert len(bin_files) == 2

    # POSIX unlink preserves already-mapped views cleanly.
    for expected_val, t in tensors:
        assert int(t[0, 0].item()) == expected_val


def test_corrupt_cache_file_recovers_by_refetching(tmp_path: Path):
    cache = NodeSharedFieldCache(cache_dir=tmp_path, max_entries=2)
    key = make_shard_key(["p0"], [1, 2], "routed_experts")
    # Write garbage bytes into the cache file before lookup.
    (tmp_path / f"{key}.bin").write_bytes(b"corrupted-garbage")

    expected = torch.tensor([[1, 2], [3, 4]], dtype=torch.int16)
    fetches = 0

    async def _fetch():
        nonlocal fetches
        fetches += 1
        return expected

    out = asyncio.run(cache.get_or_fetch(key, _fetch))
    assert fetches == 1
    assert torch.equal(out, expected)
