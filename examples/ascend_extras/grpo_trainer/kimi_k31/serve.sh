#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="${KIMI_BACKEND_ROOT:-$(cd -- "$SCRIPT_DIR/../../../../.." && pwd -P)}"
if [[ -n "${KIMI_RUNTIME_CONFIG:-}" ]]; then source "$KIMI_RUNTIME_CONFIG"; fi
source "$SCRIPT_DIR/runtime_env.sh"

RUN_DIR="${KIMI_SERVE_RUN_DIR:-$PROJECT_ROOT/.codex_cache/serve-kimi-k31}"
mkdir -p "$RUN_DIR"
exec > >(tee "$RUN_DIR/server.log") 2>&1
trap 'rc=$?; echo "$rc" > "$RUN_DIR/exit_code"; date -Is > "$RUN_DIR/finished_at"' EXIT
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-enp35s0f2}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export KIMI_SERVE_RUN_ID="${KIMI_SERVE_RUN_ID:-kimi-k31-serve}"
model_path="${MODEL_PATH:-$PROJECT_ROOT/models/kimi-k31-8layer-32expert-random}"
python3 "$SCRIPT_DIR/prepare_random_model.py" --refresh-code --target "$model_path" --turbo "$fsdp_turbo_path" --verl "$verl_path"

shared_expert_dp=false
case "${VERL_KIMI_SHARED_EXPERT_DP:-False}" in
    [Tt]rue|1|yes|on) shared_expert_dp=true ;;
esac
precision_alignment=false
case "${VERL_KIMI_PRECISION_ALIGNMENT:-False}" in
    [Tt]rue|1|yes|on) precision_alignment=true ;;
esac
serve_args=(
    serve "$model_path"
    --served-model-name "${KIMI_SERVED_MODEL_NAME:-kimi-k31}"
    --trust-remote-code
    --load-format "${KIMI_SERVE_LOAD_FORMAT:-auto}"
    --tensor-parallel-size "${ROLLOUT_TP:-8}"
    --data-parallel-size "${ROLLOUT_DP:-1}"
    --port "${KIMI_SERVE_PORT:-21006}"
    --enable-expert-parallel
    --max-model-len "${VERL_VLLM_MAX_MODEL_LEN:-2048}"
    --max-num-seqs "${VERL_VLLM_MAX_NUM_SEQS:-24}"
    --max-num-batched-tokens "${VERL_VLLM_MAX_NUM_BATCHED_TOKENS:-4096}"
    --gpu-memory-utilization "${VERL_VLLM_GPU_MEMORY_UTILIZATION:-0.95}"
    --additional-config "{\"rl_config\":{\"enabled\":true,\"kimi_precision_alignment\":${precision_alignment}},\"enable_shared_expert_dp\":${shared_expert_dp}}"
)
if [[ -n "${VERL_VLLM_KV_CACHE_MEMORY_BYTES:-}" ]]; then
    serve_args+=(--kv-cache-memory-bytes "$VERL_VLLM_KV_CACHE_MEMORY_BYTES")
fi
case "${VERL_VLLM_ENFORCE_EAGER:-False}" in
    [Tt]rue|1|yes|on) serve_args+=(--enforce-eager) ;;
    *) serve_args+=(--compilation_config '{"cudagraph_mode":"FULL_DECODE_ONLY"}') ;;
esac
cd "$verl_path"
echo "Starting Kimi K3.1: model=$model_path port=${KIMI_SERVE_PORT:-21006} load_format=${KIMI_SERVE_LOAD_FORMAT:-auto}"
vllm "${serve_args[@]}" "$@" &
server_pid=$!
echo "$server_pid" > "$RUN_DIR/server.pid"
date -Is > "$RUN_DIR/started_at"
wait "$server_pid"
