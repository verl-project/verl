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
"""Benchmark FlashKL (fused Triton kernel) against the naive full-logits KL.

Compares:

- ``naive``: materializes ``[num_tokens, vocab]`` logits (and log-softmax buffers),
  the baseline FlashKL is meant to replace.
- ``torch_ref``: the chunked online reference (``flash_kl_reference``), which keeps
  memory ``O(chunk)`` but pays Python-launched GEMMs per chunk.
- ``triton``: the fused FlashKL kernel (available on CUDA).

Usage:
    python tests/utils/kernel/flash_kl/benchmark_flash_kl.py \\
        --num-tokens 8192 --vocab-size 128000 --hidden-size 1024
"""

from __future__ import annotations

import argparse

import torch

from verl.workers.kernel.flash_kl.reference import flash_kl_reference


def _naive_kl(hidden_p, weight_p, hidden_q, weight_q, is_reverse=False):
    z_p = hidden_p.float() @ weight_p.float().t()
    z_q = hidden_q.float() @ weight_q.float().t()
    log_p = torch.log_softmax(z_p, dim=-1)
    log_q = torch.log_softmax(z_q, dim=-1)
    if is_reverse:
        return (log_q.exp() * (log_q - log_p)).sum(dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1)


def _bench(fn, warmup: int, iters: int, device: str):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    time_ms = start.elapsed_time(end) / iters
    # Extra memory allocated on top of the inputs held before the call.
    peak_gb = (torch.cuda.max_memory_allocated() - base) / (1024**3)
    return time_ms, peak_gb


def main():
    parser = argparse.ArgumentParser(description="Benchmark FlashKL against naive full-logits KL.")
    parser.add_argument("--num-tokens", type=int, default=4096)
    parser.add_argument("--vocab-size", type=int, default=128000)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda"
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(args.seed)

    hidden_p = torch.randn(args.num_tokens, args.hidden_size, device=device, dtype=dtype)
    weight_p = torch.randn(args.vocab_size, args.hidden_size, device=device, dtype=dtype)
    hidden_q = torch.randn(args.num_tokens, args.hidden_size, device=device, dtype=dtype)
    weight_q = torch.randn(args.vocab_size, args.hidden_size, device=device, dtype=dtype)

    # Reference values (chunked so the oracle itself does not need full logits).
    ref_kl, _, _ = flash_kl_reference(hidden_p, weight_p, hidden_q, weight_q, chunk_size=args.chunk_size)

    rows = []

    def add(name, fn, check=True):
        try:
            time_ms, peak_gb = _bench(fn, args.warmup, args.iters, device)
            out = fn()
            diff = ""
            if check:
                kl = out[0] if isinstance(out, tuple) else out
                diff = f"{(kl - ref_kl).abs().max().item():.3e}"
            rows.append((name, time_ms, peak_gb, diff))
        except torch.OutOfMemoryError:
            rows.append((name, float("inf"), float("inf"), "OOM"))
            torch.cuda.empty_cache()

    add("naive", lambda: _naive_kl(hidden_p, weight_p, hidden_q, weight_q))
    add(
        "torch_ref",
        lambda: flash_kl_reference(hidden_p, weight_p, hidden_q, weight_q, chunk_size=args.chunk_size),
    )

    try:
        from verl.workers.kernel.flash_kl.triton import flash_kl

        add("triton", lambda: flash_kl(hidden_p, weight_p, hidden_q, weight_q))
    except Exception as exc:  # pragma: no cover - triton optional
        rows.append(("triton", float("nan"), float("nan"), f"unavailable: {exc}"))

    print(f"shape: tokens={args.num_tokens} vocab={args.vocab_size} hidden={args.hidden_size} dtype={args.dtype}")
    print(f"{'impl':<10} {'time(ms)':>10} {'extra(GiB)':>10} {'max|diff|':>10}")
    for name, time_ms, peak_gb, diff in rows:
        print(f"{name:<10} {time_ms:>10.2f} {peak_gb:>10.3f} {diff:>10}")


if __name__ == "__main__":
    main()
