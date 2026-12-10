"""Run off/on sequentially and sample total device HBM without stopping other jobs."""

import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

root = Path("/mnt/share/g00815994/kimi-k31")
parser = argparse.ArgumentParser()
parser.add_argument(
    "--output", type=Path, default=root / "runtime-multinode/results/udma-mc2-ab-4layers-16experts-20261127"
)
args = parser.parse_args()
result = args.output
result.mkdir(exist_ok=False)
script = root / "verl/examples/ascend_extras/grpo_trainer/kimi_k31/benchmark_udma_mc2.sh"
summary = {
    "result": str(result),
    "variants": {},
    "sampling": "npu-smi total HBM, ~1s; includes driver baseline",
    "steps": 3,
    "warmup_step_excluded_from_steady_state": 1,
}


def smi():
    text = subprocess.check_output(["npu-smi", "info"], text=True, timeout=12)
    hbm = [int(x) for x in re.findall(r"(\d+)\s*/\s*98304", text)]
    assert len(hbm) == 8, text
    return hbm, text.count("No running processes found in NPU")


try:
    for variant in ["off", "on"]:
        initial, idle = smi()
        assert idle == 8, f"NPUs not idle before {variant}; no other jobs will be stopped"
        out = result / variant
        out.mkdir()
        (out / "baseline-hbm.json").write_text(json.dumps(initial))
        env = dict(os.environ)
        env.pop("KIMI_CONFIG_DRY_RUN", None)
        env.pop("KIMI_CONFIG_DRY_RUN_OUTPUT", None)
        with (out / "driver.log").open("w") as log, (out / "hbm-samples.jsonl").open("w") as samples:
            proc = subprocess.Popen(
                ["bash", str(script), variant, str(out)],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            start = time.monotonic()
            peaks = list(initial)
            while proc.poll() is None:
                try:
                    values, _ = smi()
                    peaks = [max(a, b) for a, b in zip(peaks, values, strict=False)]
                    samples.write(
                        json.dumps({"elapsed_s": round(time.monotonic() - start, 2), "hbm_mib": values}) + "\n"
                    )
                    samples.flush()
                except Exception as e:
                    samples.write(json.dumps({"sample_error": str(e)}) + "\n")
                    samples.flush()
                if time.monotonic() - start > 2400:
                    os.killpg(proc.pid, signal.SIGTERM)
                    raise RuntimeError("Variant exceeded 40 minute execution limit")
                time.sleep(1)
            rc = proc.wait()
            duration = time.monotonic() - start
        (out / "exit-code").write_text(str(rc) + "\n")
        summary["variants"][variant] = {
            "exit_code": rc,
            "wall_seconds": round(duration, 2),
            "baseline_hbm_mib": initial,
            "peak_hbm_mib": peaks,
            "increment_hbm_mib": [p - b for p, b in zip(peaks, initial, strict=False)],
        }
        (result / "summary.json").write_text(json.dumps(summary, indent=2))
        print("VARIANT_FINISHED", variant, json.dumps(summary["variants"][variant]), flush=True)
        if rc:
            raise RuntimeError(f"{variant} failed; inspect {out}/driver.log")
        for attempt in range(30):
            if smi()[1] == 8:
                break
            time.sleep(2)
        else:
            raise RuntimeError("Previous benchmark workers have not released NPUs; not launching next variant")
    summary["status"] = "completed"
except Exception as e:
    summary["status"] = "failed"
    summary["error"] = str(e)
    raise
finally:
    (result / "summary.json").write_text(json.dumps(summary, indent=2))
    (result / "controller-finished").write_text(summary["status"])
