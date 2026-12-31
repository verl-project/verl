# Copyright 2026 Individual Contributor: Zupeng Wang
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


"""CPU probe for checkpoint recomputation. Run with python -m tests.workers.benchmark_indexer_replay."""

import json
import statistics
import time
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save

from verl.workers.engine import indexer_replay as replay

LAYERS, TOPK = 61, 2048


def _payload(tokens):
    # One plain layer followed by a single dependency chain. Every copy
    # changes the first key of each query and preserves the other 2047 slots.
    first = np.ones((tokens, TOPK), dtype=np.uint8)
    first[:, -1] = 0  # -1 sentinel
    mask = np.full((tokens, TOPK // 8), 255, dtype=np.uint8)
    mask[:, 0] = 254
    chunks = [first.ravel()]
    for i in range(1, LAYERS):
        chunks.extend((mask.ravel(), np.full(tokens, i + 1, dtype=np.uint8)))
    layout = {
        "encoding": "indexer_topk_delta_bitpack",
        "codec_version": 1,
        "dtype": "int32",
        "shape": [LAYERS, tokens, TOPK],
        "layer_axis": 0,
        "bit_widths": [8] * LAYERS,
        "modes": ["plain"] + ["copy"] * (LAYERS - 1),
    }
    return save(
        {"indexer_topk": np.concatenate(chunks)},
        metadata={"indexer_topk_codec": json.dumps(layout), "checksum": "none"},
    )


def _measure(payload, tokens):
    consumer = replay.IndexerTopkReplayConsumer([payload], lengths=[tokens])
    # Exclude deserialization and metadata validation from both directions.
    _ = consumer._sources
    frames = 0
    unpack = replay._Frame.unpack

    def counted(*args):
        nonlocal frames
        frames += 1
        return unpack(*args)

    def sweep(order):
        nonlocal frames
        frames = 0
        cpu = peak = 0
        for i in order:
            start = time.process_time_ns()
            result = consumer.get_layer_topk(i)
            cpu += time.process_time_ns() - start
            assert result[0, 0, 0].item() == i and result[0, -1, -1].item() == -1
            # Count retained decoded checkpoint buffers only, excluding the
            # current layer, packed source, transient workspace and output.
            retained = sum(a.nbytes for cache in getattr(consumer, "_checkpoints", {}).values() for a in cache.values())
            peak = max(peak, retained)
        return frames, cpu / 1e9, peak / 2**20

    with patch.object(replay._Frame, "unpack", counted):
        return sweep(range(LAYERS)), sweep(reversed(range(LAYERS)))


def main():
    """Report median CPU time over three fresh consumers per sequence length."""
    for tokens in (1024, 2048):
        payload = _payload(tokens)
        trials = [_measure(payload, tokens) for _ in range(3)]
        for direction, runs in zip(("forward", "reverse"), zip(*trials, strict=True), strict=True):
            frames, seconds, mib = zip(*runs, strict=True)
            assert len(set(frames)) == len(set(mib)) == 1
            print(
                tokens,
                direction,
                f"frames={frames[0]} cpu_s={statistics.median(seconds):.6f} checkpoints_MiB={mib[0]:g}",
                f"trials={seconds}",
                flush=True,
            )


if __name__ == "__main__":
    main()
