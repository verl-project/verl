# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Replay this environment's trusted native snapshots and audit allocator peaks.

Usage: python replay_actor_memory.py UPDATE_DIR --output replay.json
512-byte alignment was calibrated against torch_npu post6. This program checks
snapshot anchors and the recorded peak; a mismatch invalidates exact attribution.
"""

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path


def replay(directory, alignment=512):
    paths = sorted(Path(directory).glob("[0-9]*.pickle"))
    if not paths:
        raise ValueError("No snapshots in " + str(directory))
    with paths[0].open("rb") as f:
        initial = pickle.load(f)
    with paths[-1].open("rb") as f:
        final = pickle.load(f)
    metadata = json.loads((Path(directory) / "metadata.json").read_text())
    device = metadata["device"]
    if isinstance(device, str):
        device = int(device.rsplit(":", 1)[-1])
    traces = final["device_traces"][device]
    baseline = {
        b["address"]: {"size": b["size"], "frames": b.get("frames", []), "preexisting": True}
        for s in initial["segments"]
        if s["device"] == device
        for b in s["blocks"]
        if b["state"] == "active_allocated"
    }
    current = sum(b["size"] for b in baseline.values())
    peak = current
    peak_index = -1
    mismatches = []

    def rounded(size):
        return (size + alignment - 1) // alignment * alignment

    for index, event in enumerate(traces):
        action = event["action"]
        if action == "snapshot" and current != event["size"]:
            mismatches.append(
                {
                    "index": index,
                    "replayed_bytes": current,
                    "snapshot_bytes": event["size"],
                    "difference": current - event["size"],
                }
            )
        elif action == "alloc":
            current += rounded(event["size"])
        elif action == "free_requested":
            current -= rounded(event["size"])
        if current > peak:
            peak = current
            peak_index = index
    live = dict(baseline)
    for index, event in enumerate(traces):
        if index > peak_index:
            break
        if event["action"] == "alloc":
            live[event["addr"]] = {
                "size": rounded(event["size"]),
                "requested_trace_bytes": event["size"],
                "frames": event.get("frames", []),
                "trace_index": index,
            }
        elif event["action"] == "free_requested":
            live.pop(event["addr"], None)
    by_stack = defaultdict(int)
    for block in live.values():
        frames = block.get("frames", [])
        python_frames = [f for f in frames if f.get("filename", "").endswith(".py")]
        key = " <- ".join(f"{f['filename']}:{f.get('line', 0)}:{f.get('name', '')}" for f in python_frames[-8:])
        by_stack[key or ("preexisting" if block.get("preexisting") else "native_or_unknown")] += block["size"]
    summary_file = Path(directory) / "summary.json"
    summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}
    recorded_peak = summary.get("peak_allocated_bytes")
    recorded_end = summary.get("allocated_bytes")
    truncated = len(traces) >= metadata["history_max_entries"]
    return {
        "directory": str(directory),
        "device": device,
        "alignment_bytes": alignment,
        "trace_count": len(traces),
        "history_may_be_truncated": truncated,
        "replayed_peak_allocated_bytes": peak,
        "recorded_peak_allocated_bytes": recorded_peak,
        "peak_trace_index": peak_index,
        "replayed_end_allocated_bytes": current,
        "recorded_end_allocated_bytes": recorded_end,
        "snapshot_anchor_mismatches": mismatches,
        "exact_peak_audit_passed": not truncated
        and not mismatches
        and peak == recorded_peak
        and current == recorded_end,
        "peak_live_blocks": [{"address": a, **b} for a, b in live.items()],
        "peak_live_bytes_by_python_stack": dict(sorted(by_stack.items(), key=lambda p: -p[1])),
        "notes": [
            "free_requested reduces allocated; free_completed governs deferred device reuse.",
            "Check exact_peak_audit_passed before using live blocks as exact attribution.",
            "Preexisting blocks need tensor ownership JSON for actor/reference classification.",
            "Native events have no timestamps in this build; use snapshot intervals and module counters.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("update_dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--alignment", type=int, default=512)
    args = parser.parse_args()
    result = replay(args.update_dir, args.alignment)
    args.output.write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("peak_live_blocks", "peak_live_bytes_by_python_stack", "notes")
            }
        )
    )
