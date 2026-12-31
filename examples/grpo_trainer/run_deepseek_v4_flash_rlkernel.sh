#!/usr/bin/env bash
# Copyright 2026 Individual Contributor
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

# GRPO | DeepSeek-V4-Flash (43 layers) | RL-Kernel ROCm engine | 2 x 8 AMD MI308X (gfx942) GPUs
# Guide: docs/advance/rl_kernel_zero_mismatch.md
# Extra arguments go to RL-Kernel's launcher, e.g. --lr-decay-style constant --fixed-data-order.

set -euo pipefail

# ---- user-adjustable ----
DEVICE=${DEVICE:-rocm}
PROFILE=${PROFILE:-M2F-1}            # M2F-1 | M2F-2 | M2F-3
STEPS=${STEPS:-3}                    # at least 3
LR=${LR:-1e-6}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
PYTHON=${PYTHON:-python}
: "${MODEL_PATH:?original 43-layer DeepSeek-V4-Flash checkpoint directory}"
: "${TRAIN_DATA:?DAPO-Math-17k training parquet}"
: "${VALIDATION_DATA:?validation parquet}"
: "${NODE_IPS:?two Ray node IPs, sorted, PP stage 0 first}"
: "${RAY_ADDRESS:?address of the existing two-node Ray cluster}"
: "${OUTPUT:?new absolute run directory on the shared filesystem}"
: "${RL_KERNEL_COMMIT:?40-character commit of the installed RL-Kernel}"
# ---- end user-adjustable ----

########################### derived defaults ###########################
if [[ "$DEVICE" != rocm ]]; then
  echo "This example requires DEVICE=rocm; for CUDA see examples/tuning/lora/run_deepseek_v4_rlkernel.sh." >&2
  exit 2
fi

exec "$PYTHON" -m rl_engine.integrations.orchestrators.verl.plugin_launch \
  --profile "$PROFILE" --checkpoint "$MODEL_PATH" \
  --train "$TRAIN_DATA" --validation "$VALIDATION_DATA" \
  --node-ips "$NODE_IPS" --ray-address "$RAY_ADDRESS" --output "$OUTPUT" \
  --steps "$STEPS" --learning-rate "$LR" --weight-decay "$WEIGHT_DECAY" "$@"
