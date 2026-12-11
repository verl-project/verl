# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Summarize actor capture completeness and per-rank/stage allocator counters.

Usage: python report_actor_memory.py RESULT_ROOT --output report.json
Reads JSON sidecars; raw native pickle snapshots remain unchanged.
"""

import argparse
import json
from pathlib import Path


def summarize(root, expected_ranks=16):
    root = Path(root)
    variants = {}
    for variant in ("old", "shared"):
        memory = root / variant / "actor-memory"
        ranks = {}
        for rank_dir in sorted(memory.glob("rank*-pid*")):
            updates = []
            for update_dir in sorted(rank_dir.glob("update*")):
                metadata_file = update_dir / "metadata.json"
                metadata = json.loads(metadata_file.read_text()) if metadata_file.exists() else {}
                summary_file = update_dir / "summary.json"
                summary = json.loads(summary_file.read_text()) if summary_file.exists() else None
                stages = []
                for stats_file in sorted(update_dir.glob("*-stats.json")):
                    stats = json.loads(stats_file.read_text())
                    stem = stats_file.name.removesuffix("-stats.json")
                    snapshot = update_dir / (stem + ".pickle")
                    stages.append(
                        {
                            "stage": stem,
                            **stats["counters"],
                            "process_memory": stats.get("process_memory"),
                            "device_memory": stats.get("device_memory"),
                            "history_entries_per_device": stats.get("history_entries_per_device"),
                            "history_may_be_truncated": stats.get("history_may_be_truncated"),
                            "pickle_path": str(snapshot),
                            "pickle_bytes": snapshot.stat().st_size if snapshot.exists() else None,
                        }
                    )
                module_max = {}
                events_file = update_dir / "events.jsonl"
                if events_file.exists():
                    with events_file.open() as events:
                        for line in events:
                            try:
                                event = json.loads(line)
                            except json.JSONDecodeError:
                                continue  # Live collection may have an incomplete final line.
                            if "module" in event:
                                key = event["phase"] + "/" + event["module"]
                                module_max[key] = max(module_max.get(key, 0), event["allocated_bytes"])
                updates.append(
                    {
                        "directory": str(update_dir),
                        "metadata": metadata,
                        "summary": summary,
                        "stages": stages,
                        "module_max_allocated_bytes_nonadditive": module_max,
                    }
                )
            ranks[rank_dir.name] = updates
        detailed = [u for updates in ranks.values() for u in updates if u["metadata"].get("detailed")]
        complete = [
            u
            for u in detailed
            if u["summary"] is not None
            and u["summary"].get("training_exception") is None
            and not u["summary"].get("capture_error")
            and not u["summary"].get("capture_errors")
            and u["stages"]
            and all(s["pickle_bytes"] for s in u["stages"])
        ]
        variants[variant] = {
            "rank_process_count": len(ranks),
            "expected_ranks": expected_ranks,
            "completed_detailed_captures": len(complete),
            "all_ranks_completed": len(complete) == expected_ranks,
            "history_truncated": any(s["history_may_be_truncated"] for u in detailed for s in u["stages"]),
            "ranks": ranks,
        }
    return {
        "root": str(root),
        "variants": variants,
        "notes": [
            "Update 1 includes allocator-history and snapshot overhead; use later updates for timing.",
            "Actor and reference can share a process; use tensor and ownership JSON for separation.",
            "Module maxima are overlapping observations and must not be added together.",
            "Reserved minus allocated is allocator cache, not necessarily fragmentation.",
            "Device HBM includes other processes, CANN/HCCL and driver allocations; compare host samples.",
            "Snapshots are asynchronous unless metadata explicitly records synchronization.",
            "Native torch_npu trace entries may have no timestamps; phase snapshots bound trace intervals.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-ranks", type=int, default=16)
    args = parser.parse_args()
    result = summarize(args.result_root, args.expected_ranks)
    args.output.write_text(json.dumps(result, indent=2))
    for name, data in result["variants"].items():
        print(
            name,
            "completed captures",
            data["completed_detailed_captures"],
            "/",
            data["expected_ranks"],
            "history truncated",
            data["history_truncated"],
        )
