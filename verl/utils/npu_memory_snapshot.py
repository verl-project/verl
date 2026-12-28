"""Optional NPU allocator snapshots around selected training regions.

Enable recording with ``VERL_NPU_MEMORY_SNAPSHOT_DIR=<output directory>`` or by
creating the file named by ``VERL_NPU_MEMORY_SNAPSHOT_MARKER``. The optional
marker keeps the feature dormant in normal runs while still allowing an
operator to turn it on for a single experiment.

All ranks write a text ``memory_summary`` so the peak state is always visible.
The much larger pickle snapshot is written only when the wrapped region raises
(typically an OOM) or when ``VERL_NPU_MEMORY_SNAPSHOT_ALL_RANKS=1``.
"""

from __future__ import annotations

import os
from contextlib import contextmanager


def _snapshot_dir() -> str | None:
    explicit_dir = os.getenv("VERL_NPU_MEMORY_SNAPSHOT_DIR")
    if explicit_dir:
        return explicit_dir

    marker = os.getenv("VERL_NPU_MEMORY_SNAPSHOT_MARKER")
    if marker and os.path.exists(marker):
        marker_dir = os.path.dirname(os.path.abspath(marker))
        return os.path.join(marker_dir, "npu_mem_snapshots")
    return None


def npu_memory_snapshot_enabled() -> bool:
    """Return whether an NPU allocator snapshot region is currently enabled."""
    return _snapshot_dir() is not None


@contextmanager
def maybe_npu_memory_snapshot(tag: str, enabled: bool = True):
    """Record and optionally dump an NPU allocator snapshot around a block.

    The context manager is a no-op on non-NPU hosts or when snapshots are not
    enabled, so it can stay at hot training call sites without affecting normal
    execution.
    """
    out_dir = _snapshot_dir() if enabled else None
    if not out_dir:
        yield
        return

    try:
        import torch
        import torch_npu
    except ImportError:
        yield
        return

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        yield
        return

    os.makedirs(out_dir, exist_ok=True)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    device = torch.npu.current_device()
    max_entries = int(os.getenv("VERL_NPU_MEMORY_SNAPSHOT_MAX_ENTRIES", "200000"))

    torch_npu.npu.memory._record_memory_history(
        enabled="all",
        context="all",
        stacks="python",
        max_entries=max_entries,
    )
    torch_npu.npu.memory.reset_peak_memory_stats()

    crashed = False
    try:
        yield
    except BaseException:
        crashed = True
        raise
    finally:
        try:
            allocated = torch_npu.npu.memory.memory_allocated()
            peak = torch_npu.npu.memory.max_memory_allocated()
            dump_all_ranks = os.getenv("VERL_NPU_MEMORY_SNAPSHOT_ALL_RANKS", "0") == "1"
            state = "oom" if crashed else "ok"
            base = os.path.join(out_dir, f"snapshot_{tag}_{state}_rank{rank}_npu{device}")
            print(
                f"[NPU-MEM] tag={tag} state={state} rank={rank} npu={device} "
                f"allocated={allocated / 2**30:.2f}GiB peak={peak / 2**30:.2f}GiB",
                flush=True,
            )
            try:
                summary = torch_npu.npu.memory.memory_summary(device=device, abbreviated=False)
                with open(base + ".summary.txt", "w", encoding="utf-8") as stream:
                    stream.write(summary)
            except Exception as exc:  # noqa: BLE001
                print(f"[NPU-MEM] summary failed: {exc}", flush=True)
            if crashed or dump_all_ranks:
                try:
                    torch_npu.npu.memory._dump_snapshot(base + ".pickle")
                    print(f"[NPU-MEM] pickle={base}.pickle", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"[NPU-MEM] failed to dump snapshot {base}: {exc}", flush=True)
        finally:
            try:
                torch_npu.npu.memory._record_memory_history(None)
            except Exception:  # noqa: BLE001
                pass
