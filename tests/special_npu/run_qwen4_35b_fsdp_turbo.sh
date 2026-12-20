#!/usr/bin/env bash
# Qwen4-35B-A3B GRPO with R3 on one 8-NPU A5 node. Use the example's model and Geo3K paths.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
launcher=examples/ascend_extras/grpo_trainer/run_qwen4_35b_fsdp_turbo.sh
output_root=${CHECKPOINT_DIR:-$PWD/checkpoints}
mkdir -p "$output_root"
CHECKPOINT_DIR=$(mktemp -d "$output_root/qwen4-st.XXXXXXXX")
export CHECKPOINT_DIR
echo "ST artifacts: $CHECKPOINT_DIR"

run_phase() {
    local steps=$1
    export LOG_DIR="$CHECKPOINT_DIR/logs-$steps"
    TOTAL_TRAINING_STEPS=$steps SAVE_FREQ=$2 bash "$launcher" a5 \
        trainer.val_before_train=False trainer.test_freq=-1 \
        '+ray_kwargs.ray_init.runtime_env.env_vars.VERL_LOGGING_LEVEL="INFO"'
    python3 - "$steps" "$LOG_DIR"/*.log <<'PY'
import math
import re
import sys

_, target, log_path = sys.argv
steps = []
frozen = rollout_loaded = False
with open(log_path, errors="replace") as log:
    for line in log:
        if "[Q4_NGRAM]" in line and "frozen CPU tables=" in line:
            frozen = True
        if "Engram/PLE tensor(s) from safetensors" in line:
            rollout_loaded = True
        if " - training/global_step:" not in line:
            continue
        metrics = dict(re.findall(r" - ([\w/]+):([^\s]+)", line))
        steps.append(float(metrics["training/global_step"]))
        for name in ("actor/grad_norm", "timing_s/update_weights"):
            if not math.isfinite(float(metrics[name])):
                raise ValueError(f"Non-finite {name} at step {steps[-1]}")
        if float(metrics["training/rollout_probs_diff_valid"]) != 1:
            raise ValueError("Missing valid rollout log-probabilities")
        diff = float(metrics["training/rollout_logprobs_diff_mean"])
        if not 0 <= diff < 0.01:
            raise ValueError(f"R3 mean absolute log-probability difference at step {steps[-1]} was {diff}")
        if float(metrics["actor/old_logprobs_mismatch_count"]) != 0:
            raise ValueError(f"Actor log-probabilities changed between forwards at step {steps[-1]}")
if not frozen:
    raise ValueError("Missing frozen CPU n-gram initialization")
if not rollout_loaded:
    raise ValueError("Missing rollout n-gram restore from safetensors")
expected = [1, 2] if target == "2" else [3]
if steps != expected:
    raise ValueError(f"Expected steps {expected}, got {steps}")
PY
}

run_phase 2 2
test "$(cat "$CHECKPOINT_DIR/latest_checkpointed_iteration.txt")" = 2
test -d "$CHECKPOINT_DIR/global_step_2/actor"
run_phase 3 -1
