# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""CUDA ordering regressions for pinned host snapshots."""

import pytest
import torch

from verl.workers.engine.spec import ShardSpec
from verl.workers.engine.utils import _hf_entry_identity, hf_delta_export, prime_delta_snapshots

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("overwrite", [False, True], ids=["host-read", "cross-stream-write"])
def test_prime_delta_snapshots_waits_for_both_copy_streams(overwrite):
    sources = [torch.full((1 << 20,), float(i + 1), device="cuda") for i in range(2)]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    writer = torch.cuda.Stream()
    snaps = {str(i): torch.full(src.shape, -1.0, pin_memory=True) for i, src in enumerate(sources)}
    spec = ShardSpec(full_shape=sources[0].shape, place=0)
    torch.cuda.current_stream().synchronize()

    def shards():
        for i, (stream, src) in enumerate(zip(streams, sources, strict=True)):
            with torch.cuda.stream(stream):
                torch.cuda._sleep(10_000_000)
                yield str(i), src, spec

    try:
        prime_delta_snapshots(shards(), snaps, pin=True)
        if overwrite:
            with torch.cuda.stream(writer):
                for src in sources:
                    src.fill_(99)
            writer.synchronize()
            for stream in streams:
                stream.synchronize()
        for i, src in enumerate(sources):
            assert torch.equal(snaps[str(i)], torch.full(src.shape, float(i + 1)))
    finally:
        for stream in streams:
            stream.synchronize()


@pytest.mark.parametrize("close_early", [False, True], ids=["exhausted", "closed"])
def test_hf_delta_export_waits_for_replica_snapshot(close_early):
    source = torch.full((1 << 20,), 42.0, device="cuda")
    snap = torch.full(source.shape, -1.0, pin_memory=True)
    spec = ShardSpec(full_shape=source.shape, place=0, contributes=False)
    copy_stream = torch.cuda.Stream()
    torch.cuda.current_stream().synchronize()

    def shards():
        with torch.cuda.stream(copy_stream):
            torch.cuda._sleep(10_000_000)
        # The producer stream context has been restored before the iterator
        # returns or closes. The copy must still be waited on its own stream.
        yield "w", source, spec

    weights = hf_delta_export(shards(), {"w": snap}, _hf_entry_identity)
    try:
        with torch.cuda.stream(copy_stream):
            entry = next(weights)
        if close_early:
            weights.close()
        else:
            assert list(weights) == []
        assert torch.equal(snap, torch.full(source.shape, 42.0))
        assert entry[3].numel() == entry[4].numel() == 0
    finally:
        weights.close()
        copy_stream.synchronize()


def test_prime_delta_snapshots_keeps_temporary_shard_alive():
    allocation_stream = torch.cuda.current_stream()
    copy_stream = torch.cuda.Stream()
    shape = (1 << 20,)
    spec = ShardSpec(full_shape=shape, place=0)
    snaps = {name: torch.full(shape, -1.0, pin_memory=True) for name in ("w", "next")}

    def shards():
        source = torch.full(shape, 42.0, device="cuda")
        copy_stream.wait_stream(allocation_stream)
        with torch.cuda.stream(copy_stream):
            torch.cuda._sleep(20_000_000)
            yield "w", source, spec
        del source
        with torch.cuda.stream(copy_stream):
            yield "next", torch.full(shape, 7.0, device="cuda"), spec
        replacement = torch.full(shape, 99.0, device="cuda")
        allocation_stream.synchronize()
        del replacement

    prime_delta_snapshots(shards(), snaps, pin=True)
    assert torch.equal(snaps["w"], torch.full(shape, 42.0))
