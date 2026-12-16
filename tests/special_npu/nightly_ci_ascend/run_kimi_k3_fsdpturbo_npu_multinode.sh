#!/usr/bin/env bash
# Kimi-K3 4-node CI launcher.
#
# Mirrors examples/ray_start_4nodes_a3.sh from the Kimi-K3 patch, but reuses
# the Ray cluster created by KubeRay instead of starting Ray itself. All
# training settings are left to the patched release script created by
# verl.patch:
#   $REPO_ROOT/examples/ascend_extras/grpo_trainer/run_kimi_k3_fsdpturbo.sh
#
# CI-specific settings include:
#   - build the multi-repo layout expected by the release script
#     ($ROOT/{verl,FSDPTurbo,vllm,vllm-ascend}) from the installed packages;
#   - use the ambient Ray cluster (RAY_ADDRESS) instead of `ray start`;
#   - use inter-node RoCE and place TransferQueue storage on nodes with CPUs;
#   - keep caches on node-local /tmp instead of the shared /root/.cache.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="${KIMI_REPO_ROOT:-$(cd -- "$SCRIPT_DIR/../../.." && pwd -P)}"
ROOT="${KIMI_BACKEND_ROOT:-/root/.cache/verl_ci/kimi-k3/kimi_backend}"

# ── Multi-repo layout expected by run_kimi_k3_fsdpturbo.sh ──────────────
mkdir -p "$ROOT/models" "$ROOT/.runtime-site" "$ROOT/runs" "$ROOT/logs" "$ROOT/rollout_dump"
ln -sfnT "$REPO_ROOT" "$ROOT/verl"
SITE_PACKAGES="$(python3 -c 'import site; print(site.getsitepackages()[0])')"
FSDP_BACKEND_ROOT="${KIMI_FSDP_BACKEND_ROOT:-$SITE_PACKAGES}"
VLLM_ASCEND_BACKEND_ROOT="${KIMI_VLLM_ASCEND_BACKEND_ROOT:-$SITE_PACKAGES}"
ln -sfnT "$FSDP_BACKEND_ROOT" "$ROOT/FSDPTurbo"
ln -sfnT "$SITE_PACKAGES" "$ROOT/vllm"
ln -sfnT "$VLLM_ASCEND_BACKEND_ROOT" "$ROOT/vllm-ascend"

TRAINER="$REPO_ROOT/examples/ascend_extras/grpo_trainer/run_kimi_k3_fsdpturbo.sh"
[[ -f "$TRAINER" ]] || { echo "Missing trainer: $TRAINER" >&2; exit 1; }

# ── Environment ────────────────────────────────────────────────────────
export KIMI_BACKEND_ROOT="$ROOT"
export ASCEND_CANN_HOME="$(readlink -f "${ASCEND_CANN_HOME:-${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}}")"
[[ -f "$ASCEND_CANN_HOME/set_env.sh" ]] || { echo "Missing CANN environment: $ASCEND_CANN_HOME" >&2; exit 1; }
export ASCEND_TOOLKIT_HOME="$ASCEND_CANN_HOME"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# Node-local caches: /root/.cache is a shared mount in CI pods.
export TMPDIR="${TMPDIR:-/tmp}" XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/kimi_ci_cache}"
export HF_HOME="$XDG_CACHE_HOME/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_MODULES_CACHE="$HF_HOME/modules" HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 WANDB_MODE=disabled
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" ASCEND_CACHE_PATH="$XDG_CACHE_HOME/ascend"
export ASCEND_PROCESS_LOG_PATH="${ASCEND_PROCESS_LOG_PATH:-$ROOT/ascend}" ASCEND_WORK_PATH="${ASCEND_WORK_PATH:-$ROOT/ascend}"
export ACL_OP_COMPILER_CACHE_DIR="$XDG_CACHE_HOME/acl"
mkdir -p "$HF_MODULES_CACHE" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" "$ASCEND_CACHE_PATH" "$ACL_OP_COMPILER_CACHE_DIR"
set +u
for setup in "$ASCEND_CANN_HOME/set_env.sh" /usr/local/Ascend/nnal/atb/set_env.sh \
    "$ASCEND_CANN_HOME/opp/vendors/custom_transformer/bin/set_env.bash"; do
    [[ ! -f "$setup" ]] || source "$setup"
done
set -u
PYTHON_BIN="$(command -v python3)"
JEMALLOC="/usr/lib/$(uname -m)-linux-gnu/libjemalloc.so.2"
if [[ -f "$JEMALLOC" && ":${LD_PRELOAD:-}:" != *":$JEMALLOC:"* ]]; then
    export LD_PRELOAD="$JEMALLOC${LD_PRELOAD:+:$LD_PRELOAD}"
fi
export LD_LIBRARY_PATH="/usr/local/lib:/usr/lib/aarch64-linux-gnu:/usr/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 RAY_DEDUP_LOGS=0 RAY_USAGE_STATS_ENABLED=0
# Match the GLM multinode job's default HCCL executor and inter-node RoCE.
# The trainer forwards exported HCCL variables to Ray workers.
unset HCCL_OP_EXPANSION_MODE
export HCCL_INTER_HCCS_DISABLE=TRUE
export HCCL_HOST_SOCKET_PORT_RANGE=30000-30999 HCCL_NPU_SOCKET_PORT_RANGE=31000-31999 HCCL_IF_BASE_PORT=30000
export HCCL_CONNECT_TIMEOUT=1500 HCCL_EXEC_TIMEOUT=17340 HCCL_BUFFSIZE=256
export OMP_NUM_THREADS=10 OMP_PROC_BIND=false VLLM_USE_V1=1 VLLM_USE_V2_MODEL_RUNNER=1
export TASK_QUEUE_ENABLE=1 STREAMS_PER_DEVICE=32 CUDA_DEVICE_MAX_CONNECTIONS=1 TORCHDYNAMO_DISABLE=1
unset VLLM_KV_CACHE_LAYOUT
ulimit -n 65536
cd "$ROOT"

# ── CI cluster: reuse the KubeRay cluster ───────────────────────────────
export KIMI_RUN_MODE=multinode
export NNODES="${NNODES:-4}" NPUS_PER_NODE="${NPUS_PER_NODE:-16}"
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"
export ASCEND_RT_VISIBLE_DEVICES="$(seq -s, 0 $((NPUS_PER_NODE - 1)))"

export VERL_RUN_NAME="${VERL_RUN_NAME:-kimi_k3_ci64}"
[[ "$VERL_RUN_NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid VERL_RUN_NAME' >&2; exit 1; }
RUN_DIR="$ROOT/runs/$VERL_RUN_NAME"
mkdir -p "$RUN_DIR"
export VERL_PROJECT_NAME="${VERL_PROJECT_NAME:-Kimi-K3-ci}"
export VERL_EXPERIMENT_NAME="${VERL_EXPERIMENT_NAME:-${VERL_RUN_NAME}}"

export MODEL_PATH="${KIMI_MODEL_PATH:-/root/.cache/modelscope/hub/models/wangdongleix/Kimi-K3-expert16-top8-100B-CountBenchQA}"
export TRAIN_FILE="${KIMI_TRAIN_FILE:-/root/.cache/modelscope/hub/datasets/wangdongleix/CountBenchQA/train_448.parquet}"
export TEST_FILE="$TRAIN_FILE"
[[ -f "$MODEL_PATH/config.json" ]] || { echo "Missing model config: $MODEL_PATH/config.json" >&2; exit 1; }
[[ -f "$TRAIN_FILE" ]] || { echo "Missing train file: $TRAIN_FILE" >&2; exit 1; }
export VERL_TOTAL_TRAINING_STEPS="${VERL_TOTAL_TRAINING_STEPS:-1}" VERL_SAVE_FREQ=-1 VERL_RESUME_MODE=disable
unset VERL_RESUME_FROM_PATH VERL_CHECKPOINT_DIR VERL_MAX_ACTOR_CKPT_TO_KEEP KIMI_RESUME_STEP
export TRAIN_BATCH_SIZE=16 ROLLOUT_N=4 PPO_MINI_BATCH_SIZE=16
export ROLLOUT_TP=16 ROLLOUT_DP=1 TURBO_EP_SIZE=16 TURBO_CP_SIZE=1
export VLLM_ASCEND_ENABLE_MC2_HIERARCHY_COMM=False
export VERL_MAX_RESPONSE_LENGTH=2048 VERL_VLLM_MAX_NUM_SEQS=64 VERL_VLLM_MAX_NUM_BATCHED_TOKENS=8192
export VERL_VLLM_ENFORCE_EAGER=False VERL_VLLM_MULTIMODAL_TOKEN_MARGIN=16384 VERL_VLLM_MAX_MODEL_LEN=19456
export VERL_ROLLOUT_DATA_DIR="$RUN_DIR/rollout_dump"
case "${VERL_SAVE_ROLLOUT:-false}" in
    true) ROLLOUT_DATA_DIR="$VERL_ROLLOUT_DATA_DIR" ;;
    false) ROLLOUT_DATA_DIR=null ;;
    *) echo 'VERL_SAVE_ROLLOUT must be true or false' >&2; exit 1 ;;
esac

"$PYTHON_BIN" - "$MODEL_PATH/config.json" <<'PY'
import json, pathlib, sys
config = json.loads(pathlib.Path(sys.argv[1]).read_text())
if config.get('text_config', config).get('num_hidden_layers') != 93:
    raise SystemExit('Expected the full 93-layer model')
PY

# The KubeRay head can advertise NPUs even with num-cpus=0. Check capacity
# and availability on the same workers that can host verl's CPU + NPU bundles.
"$PYTHON_BIN" - <<'PY'
import os

import ray
from ray._private.state import available_resources_per_node

ray.init(address=os.environ['RAY_ADDRESS'], logging_level='ERROR')
expected, per_node = int(os.environ['NNODES']), int(os.environ['NPUS_PER_NODE'])
available = available_resources_per_node()
workers = []
for node in ray.nodes():
    if not node.get('Alive'):
        continue
    resources = node['Resources']
    cpu, total = resources.get('CPU', 0), resources.get('NPU', 0)
    free = available.get(node['NodeID'], {}).get('NPU', 0)
    is_worker = cpu > 0 and total > 0 and not resources.get('node:__internal_head__')
    print(f"Ray node {node['NodeManagerAddress']}: CPU={cpu}, NPU={total}, free NPU={free}, "
          f"training worker={is_worker}", flush=True)
    if is_worker:
        workers.append((total, free))
ray.shutdown()
if len(workers) != expected:
    raise SystemExit(f"Expected {expected} training workers, got {len(workers)}")
if any(total != per_node or free != per_node for total, free in workers):
    raise SystemExit(f"Expected {per_node} NPUs per worker, all free. Got (total, free): {workers}")
PY

# Transformers copies local model code non-atomically. Let Ray's worker shell
# expand $$ so concurrent workers never import a partially copied module.
WORKER_PYTHON="env -u HCCL_OP_EXPANSION_MODE HF_MODULES_CACHE=$HF_MODULES_CACHE/worker-\$\$ $PYTHON_BIN"
EXTRA_ENV=("++ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR"
    "++ray_kwargs.ray_init.runtime_env.py_executable='$WORKER_PYTHON'")
[[ -z "${IBV_DRIVERS:-}" ]] || EXTRA_ENV+=("++ray_kwargs.ray_init.runtime_env.env_vars.IBV_DRIVERS=$IBV_DRIVERS")
printf 'Source trainer: %s\nCheckpoint save/resume: disabled\n' "$TRAINER"
set +e
bash "$TRAINER" \
    "trainer.default_local_dir=$RUN_DIR" trainer.checkpoint_callback_class=null \
    "trainer.rollout_data_dir=$ROLLOUT_DATA_DIR" \
    +transfer_queue.backend.SimpleStorage.required_node_resource=CPU \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=3072 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=3072 \
    "${EXTRA_ENV[@]}" \
    ++actor_rollout_ref.actor.fsdp_config.turbo_config.model.attn_implementation=flash_attention_2 \
    ++actor_rollout_ref.ref.fsdp_config.turbo_config.model.attn_implementation=flash_attention_2 \
    '+actor_rollout_ref.model.override_config.attn_implementation=flash_attention_2' \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY \
    '++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[1,2,4,8,16,32,64]' \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.max_cudagraph_capture_size=64 \
    "hydra.run.dir=$RUN_DIR/hydra/$VERL_EXPERIMENT_NAME" "$@"
TRAIN_EXIT=$?
set -e
printf '%s\n' "$TRAIN_EXIT" > "$RUN_DIR/training_exit_code.txt"
exit "$TRAIN_EXIT"
