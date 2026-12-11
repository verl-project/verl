#!/usr/bin/env bash
# Same script on every NPU container; MASTER_ADDR + NODE_RANK supplied by platform.
set -Eeuo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export KIMI_PROJECT_ROOT=${KIMI_PROJECT_ROOT:-$(dirname "$SCRIPT_DIR")}
export KIMI_BACKEND_ROOT="$KIMI_PROJECT_ROOT/code/e12_full896_28n_isolated_20261126"
export NNODES=${KIMI_NNODES:-28} NPUS_PER_NODE=${KIMI_NPUS_PER_NODE:-16}
export MASTER_ADDR=${MASTER_ADDR:-${KIMI_MASTER_IP:-}}
export NODE_RANK=${NODE_RANK:-${KIMI_NODE_RANK:-}}
# Align algorithm/runtime behavior with the successful full93/top32 two-node run.
export TURBO_EP_SIZE=224 ROLLOUT_TP=16
export VERL_TOTAL_TRAINING_STEPS=1
# Match AdamWSwap settings from the historical successful 28-node first step.
export VERL_FSDP_TURBO_ADAMW_SWAP=1 VERL_FSDP_TURBO_ADAMW_SWAP_BUCKET=0
export VERL_ADAMW_SWAP_MEM_FRACTION=0.9 VERL_ADAMW_SWAP_PARAM_PREFETCH=0
export VERL_ADAMW_SWAP_BUCKET_MIB=512 VERL_ADAMW_SWAP_RESERVE_MIB=8192 VERL_ADAMW_SWAP_BUCKET_LOG=0
export HCCL_OP_EXPANSION_MODE=AIV KIMI_WS_HOST_STAGING=0
# Existing local directory: no custom nested IPC directory to disappear.
export VLLM_RPC_BASE_PATH=/tmp
export VERL_VLLM_SLEEP_LEVEL=2
export KIMI_HBM_KV_BYTES=${KIMI_HBM_KV_BYTES:-2147483648}
export KIMI_PROFILE_ENABLE=1
MODE=${1:-train}
[[ "$MODE" =~ ^(train|preflight|config)$ ]] || { echo 'Usage: launcher [train|preflight|config]'; exit 2; }
export KIMI_RUN_ID=${KIMI_RUN_ID:-e12_full93_all896_28n_aligned}
[[ "$KIMI_RUN_ID" =~ ^[A-Za-z0-9_.-]+$ ]] || exit 2
export KIMI_RUN_DIR="$KIMI_PROJECT_ROOT/runs/$KIMI_RUN_ID"
export KIMI_DATASET=${KIMI_DATASET:-$(dirname "$KIMI_PROJECT_ROOT")/datasets/dapo-math-17k/dapo-math-17k-prompt1024.parquet}
export KIMI_VAL_DATASET=${KIMI_VAL_DATASET:-$(dirname "$KIMI_PROJECT_ROOT")/datasets/dapo-math-17k/dapo-math-17k-prompt1024.parquet}
export MODEL_PATH=${MODEL_PATH:-$KIMI_RUN_DIR/model_view}
export RAY_ADDRESS="${MASTER_ADDR:-127.0.0.1}:${KIMI_RAY_PORT:-6471}"
[[ "$NNODES" =~ ^[1-9][0-9]*$ && "$NPUS_PER_NODE" =~ ^[1-9][0-9]*$ ]] || exit 2
[[ "$NNODES" == 28 && "$NPUS_PER_NODE" == 16 ]] || { echo 'Expected 28 nodes x 16 NPUs'; exit 2; }
if [[ "$MODE" == config ]]; then exec python3 "$SCRIPT_DIR/kimi31_yundao_full896_28n_aligned_driver.py" config; fi
# Capture failures before runtime/CANN/dataset checks, including platform discovery.
mkdir -p "$KIMI_RUN_DIR"
bootstrap_log="$KIMI_RUN_DIR/launcher_bootstrap_$(hostname)_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
exec > >(tee -a "$bootstrap_log") 2>&1
trap 'rc=$?; echo "Launcher exited status=$rc at $(date -u +%FT%TZ)"' EXIT
trap 'rc=$?; echo "Launcher command failed status=$rc line=$LINENO"' ERR
echo "START host=$(hostname) mode=$MODE nodes=$NNODES run=$KIMI_RUN_DIR"
# Restore platform discovery used by the original one-click launcher.
if [[ -z "$MASTER_ADDR" ]]; then
  for hosts in "${MA_VJ_WORKER_HOSTS:-}" "${VC_WORKER_HOSTS:-}" "${KIMI_NODE_IPS:-}"; do
    [[ -n "$hosts" ]] || continue
    first_host=${hosts%%,*}
    if [[ "$first_host" =~ ^[0-9]+(\.[0-9]+){3}$ ]]; then
      MASTER_ADDR=$first_host
    else
      MASTER_ADDR=$(getent ahostsv4 "$first_host" 2>/dev/null | awk 'NR==1 {print $1}' || true)
    fi
    [[ -z "$MASTER_ADDR" ]] || break
  done
fi
# ModelArts vj replicas may expose topology through DNS rather than host-list envs.
platform_host=$(hostname)
if [[ "$platform_host" =~ ^(.+-vj-)([0-9]+)(-worker-0)$ ]]; then
  platform_rank=${BASH_REMATCH[2]}
  platform_master="${BASH_REMATCH[1]}0${BASH_REMATCH[3]}"
  [[ -n "$NODE_RANK" ]] || NODE_RANK=$platform_rank
  if [[ -z "$MASTER_ADDR" ]]; then
    for attempt in {1..12}; do
      MASTER_ADDR=$(getent ahostsv4 "$platform_master" 2>/dev/null | awk 'NR==1 {print $1}' || true)
      [[ -z "$MASTER_ADDR" ]] || break
      sleep 1
    done
    echo "PLATFORM_DNS host=$platform_host head=$platform_master resolved=${MASTER_ADDR:-unresolved}"
  fi
fi
if [[ -z "$NODE_RANK" && -n "$MASTER_ADDR" && "$NNODES" == 2 ]]; then
  current_ip=${KIMI_NODE_IP:-$(ip route get "$MASTER_ADDR" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") {print $(i+1);exit}}' || true)}
  if [[ -n "$current_ip" ]]; then
    if [[ "$current_ip" == "$MASTER_ADDR" ]]; then NODE_RANK=0; else NODE_RANK=1; fi
  fi
fi
export MASTER_ADDR NODE_RANK
# Rebuild after platform discovery; the initial MASTER_ADDR may have been empty.
export RAY_ADDRESS="${MASTER_ADDR}:${KIMI_RAY_PORT:-6471}"
[[ -n "$MASTER_ADDR" && "$NODE_RANK" =~ ^[0-9]+$ ]] || { echo 'ERROR: cannot resolve MASTER_ADDR/NODE_RANK; set them explicitly or provide MA_VJ_WORKER_HOSTS/VC_WORKER_HOSTS/KIMI_NODE_IPS'; exit 2; }
echo "PLATFORM_RESOLVED master=$MASTER_ADDR rank=$NODE_RANK"

(( NODE_RANK < NNODES )) || exit 2
RUNTIME=${KIMI_RUNTIME_ENV:-/opt/kimi31/bin/kimi31_env_oneclick.sh}
[[ -f "$RUNTIME" ]] || { echo "Missing runtime: $RUNTIME"; exit 2; }
bash "$SCRIPT_DIR/ensure_ascend920.sh"
# Preserve this launcher's settings when the image initializes its own defaults.
saved_tree=$KIMI_BACKEND_ROOT; saved_model=$MODEL_PATH; saved_ray=$RAY_ADDRESS
set +u; source "$RUNTIME"; set -u
export KIMI_BACKEND_ROOT=$saved_tree MODEL_PATH=$saved_model RAY_ADDRESS=$saved_ray
export VERL_VLLM_SLEEP_LEVEL=2
# Stable extension cache for this code-tree series; shared by workers and later runs.
export TORCH_EXTENSIONS_DIR="$KIMI_PROJECT_ROOT/cache/torch_extensions/$(basename "$KIMI_BACKEND_ROOT")/torch210_py312_cann920_v1"
mkdir -p "$TORCH_EXTENSIONS_DIR"
export TURBO_EP_SIZE=224 ROLLOUT_TP=16

# Pin both runtime components; do not use version-ambiguous latest paths.
export CANN_HOME=/usr/local/Ascend/cann-9.2.0
export ATB_HOME_PATH=/usr/local/Ascend/nnal/atb/9.2.0/atb/cxx_abi_1
if [[ ! -d "$CANN_HOME" || ! -d "$ATB_HOME_PATH/lib" ]]; then
  echo "ERROR: required CANN directory=$CANN_HOME ATB directory=$ATB_HOME_PATH/lib"
  for required in "$CANN_HOME" "$ATB_HOME_PATH/lib"; do
    if [[ -d "$required" ]]; then echo "FOUND $required"; else echo "MISSING $required"; fi
  done
  echo 'Installed Ascend runtime directories and ATB libraries:'
  find /usr/local/Ascend -maxdepth 8 \( -name 'libatb.so' -o -name '*version*.info' -o -name '*9.2*' \) -print 2>/dev/null || true
  exit 2
fi
[[ "$(readlink -f "$CANN_HOME")" == *9.2.0* && "$(readlink -f "$ATB_HOME_PATH")" == *9.2.0* ]] || exit 2
export ASCEND_HOME_PATH=$CANN_HOME ASCEND_TOOLKIT_HOME=$CANN_HOME ASCEND_AICPU_PATH=$CANN_HOME ASCEND_OPP_PATH=$CANN_HOME/opp
export ATB_CXX_ABI=1
# Remove stale runtime library/Python paths introduced by the image initializer.
clean_paths() {
  local entry out=""
  local -a entries
  IFS=: read -ra entries <<< "$1"
  for entry in "${entries[@]}"; do
    [[ -n "$entry" ]] || continue
    case "$entry" in *Ascend/cann-*|*Ascend/ascend-toolkit/*|*Ascend/nnal/atb/*) continue;; esac
    out="${out:+$out:}$entry"
  done
  printf '%s' "$out"
}
export LD_LIBRARY_PATH="$ATB_HOME_PATH/lib:$CANN_HOME/lib64:$CANN_HOME/aarch64-linux/lib64:$CANN_HOME/lib64/plugin/opskernel:$CANN_HOME/lib64/plugin/nnengine:$(clean_paths "${LD_LIBRARY_PATH:-}")"
export PYTHONPATH="$CANN_HOME/python/site-packages:$(clean_paths "${PYTHONPATH:-}")"
export PATH="$CANN_HOME/tools/bisheng_compiler/bin:$CANN_HOME/tools/bishengir/bin:$CANN_HOME/bin:$(clean_paths "$PATH")"
export LD_PRELOAD="$(clean_paths "${LD_PRELOAD:-}")"
[[ ! -f "$CANN_HOME/aarch64-linux/lib64/libprofapi.so" ]] || export LD_PRELOAD="$CANN_HOME/aarch64-linux/lib64/libprofapi.so${LD_PRELOAD:+:$LD_PRELOAD}"
# MSTX is loaded lazily when profiling starts (step 3). Resolve it before Ray.
if [[ "$KIMI_PROFILE_ENABLE" == 1 ]]; then
  mstx_found=0
  for mstx_dir in "$CANN_HOME/tools/mstx/lib64" "$CANN_HOME/aarch64-linux/lib64" "$KIMI_PROJECT_ROOT/runtime/ascend920/cann-9.2.0/tools/mstx/lib64"; do
    if [[ -s "$mstx_dir/libms_tools_ext.so" ]]; then
      export LD_LIBRARY_PATH="$mstx_dir:$LD_LIBRARY_PATH"
      export LD_PRELOAD="$mstx_dir/libms_tools_ext.so${LD_PRELOAD:+:$LD_PRELOAD}"
      mstx_found=1
      echo "PROFILING_MSTX host=$(hostname) library=$mstx_dir/libms_tools_ext.so"
      break
    fi
  done
  [[ "$mstx_found" == 1 ]] || { echo 'ERROR: CANN 9.2.0 libms_tools_ext.so missing; refusing expensive training initialization'; exit 2; }
  python3 - <<'PYMSTX'
import ctypes, os
ctypes.CDLL('libms_tools_ext.so', mode=ctypes.RTLD_GLOBAL)
import torch_npu
handle = torch_npu.npu.mstx.range_start('kimi31_profiling_preflight')
torch_npu.npu.mstx.range_end(handle)
print('PROFILING_MSTX_PREFLIGHT_OK rank=' + os.environ['NODE_RANK'], flush=True)
PYMSTX
fi
echo "Runtime CANN=$(readlink -f "$CANN_HOME") ATB=$(readlink -f "$ATB_HOME_PATH")"
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 $((NPUS_PER_NODE-1)))}
export HCCL_SOCKET_IFNAME=${KIMI_NET_IFNAME:-${HCCL_SOCKET_IFNAME:-eth0}}
export GLOO_SOCKET_IFNAME=$HCCL_SOCKET_IFNAME TP_SOCKET_IFNAME=$HCCL_SOCKET_IFNAME
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1
vendor="$KIMI_BACKEND_ROOT/.runtime-site-cann920/fla_npu/opp/vendors/fla_npu_transformer"
custom="$KIMI_BACKEND_ROOT/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
# Some training images contain CANN 9.2.0 without the custom operator package.
# Prefer the code tree, then the verified shared 9.2.0 package, then local CANN.
custom_candidates=("$custom" "$KIMI_PROJECT_ROOT/runtime/ascend920/cann-9.2.0/opp/vendors/custom_transformer" "$CANN_HOME/opp/vendors/custom_transformer")
custom=""
for candidate in "${custom_candidates[@]}"; do
  if [[ -d "$candidate/op_impl" && -s "$candidate/op_api/lib/libcust_opapi.so" ]]; then
    custom=$candidate
    break
  fi
done
[[ -n "$custom" ]] || { printf 'ERROR: custom operators unavailable; checked %s\n' "${custom_candidates[@]}"; exit 2; }
for op_root in "$vendor" "$custom"; do
  [[ -d "$op_root/op_impl" && -s "$op_root/op_api/lib/libcust_opapi.so" ]] || {
    echo "ERROR: missing custom operator payload: $op_root"; exit 2;
  }
done
echo "Custom operators FLA=$vendor VLLM=$custom"
export ASCEND_CUSTOM_OPP_PATH="$vendor:$vendor/op_api/lib:$custom:$custom/op_api/lib"
export LD_LIBRARY_PATH="$vendor/op_api/lib:$custom/op_api/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$KIMI_BACKEND_ROOT/.runtime-site-cann920:$KIMI_BACKEND_ROOT/verl:$KIMI_BACKEND_ROOT/vllm:$KIMI_BACKEND_ROOT/vllm-ascend:$KIMI_BACKEND_ROOT/FSDPTurbo:${PYTHONPATH:-}"
[[ -s "$KIMI_DATASET" && -s "$KIMI_VAL_DATASET" ]] || { echo "Missing dataset: $KIMI_DATASET; set KIMI_DATASET (and optionally KIMI_VAL_DATASET)"; exit 2; }
mkdir -p "$KIMI_RUN_DIR"
exec > >(tee -a "$KIMI_RUN_DIR/launcher_rank${NODE_RANK}.log") 2>&1
if [[ "$MODEL_PATH" == "$KIMI_RUN_DIR/model_view" ]]; then
  # Container-local flock is insufficient for a shared filesystem across nodes.
  prepare_key=$MASTER_ADDR
  if [[ "$platform_host" == *-vj-*-worker-0 ]]; then prepare_key=${platform_host%-vj-*}; fi
  prepare_ready="$KIMI_RUN_DIR/model_prepare_${prepare_key}.ready"
  if (( NODE_RANK == 0 )); then
    rm -f "$prepare_ready"
    flock "$KIMI_RUN_DIR/model_prepare.lock" python3 "$SCRIPT_DIR/scripts/prepare_kimi_k3_model.py" \
      "${KIMI_MODEL_SOURCE:-$(dirname "$KIMI_PROJECT_ROOT")/Kimi-K3.1-Pro-bf16}" "$MODEL_PATH" \
      --code "$KIMI_BACKEND_ROOT/FSDPTurbo/fsdp_turbo/models/kimi"
    touch "$prepare_ready"
  else
    deadline=$((SECONDS+${KIMI_CLUSTER_TIMEOUT:-900}))
    until [[ -f "$prepare_ready" ]]; do
      (( SECONDS < deadline )) || { echo "Model preparation timed out: $prepare_ready"; exit 2; }
      sleep 2
    done
  fi
fi
python3 "$SCRIPT_DIR/kimi31_yundao_full896_28n_aligned_driver.py" preflight
[[ "$MODE" == preflight ]] && exit 0
# Dedicated NPU containers only: refuse to stop or reuse another Ray session.
if pgrep -x raylet >/dev/null; then echo 'Existing Ray found; use a clean training container'; exit 2; fi
export KIMI_MONITOR_DIR="$KIMI_RUN_DIR/monitoring"
export KIMI_MONITOR_INTERVAL=${KIMI_MONITOR_INTERVAL:-2}
export PYTHONPATH="$SCRIPT_DIR/monitoring:${PYTHONPATH:-}"
python3 -c 'import os; assert float(os.environ["KIMI_MONITOR_INTERVAL"]) > 0, "KIMI_MONITOR_INTERVAL must be positive"'
mkdir -p "$KIMI_MONITOR_DIR"
python3 "$SCRIPT_DIR/monitoring/kimi_memory.py" >"$KIMI_MONITOR_DIR/node_rank${NODE_RANK}.log" 2>&1 &
monitor_pid=$!
cleanup() {
  ray stop >/dev/null 2>&1 || true
  kill "$monitor_pid" 2>/dev/null || true
  wait "$monitor_pid" 2>/dev/null || true
  python3 "$SCRIPT_DIR/monitoring/summarize.py" "$KIMI_MONITOR_DIR" --output "per_step_memory_rank${NODE_RANK}.csv" >"$KIMI_MONITOR_DIR/summary_rank${NODE_RANK}.log" 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
node_ip=${KIMI_NODE_IP:-$(python3 - <<'PYIP'
import os,socket
with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
    sock.connect((os.environ['MASTER_ADDR'],int(os.getenv('KIMI_RAY_PORT','6471'))))
    print(sock.getsockname()[0])
PYIP
)}
echo "Resolved node IP=$node_ip rank=$NODE_RANK Ray head=$RAY_ADDRESS"
[[ -n "$node_ip" ]] || exit 2
resources="{\"NPU\":$NPUS_PER_NODE}"
if (( NODE_RANK != 0 )); then
  deadline=$((SECONDS+${KIMI_CLUSTER_TIMEOUT:-900}))
  until ray start --address="$RAY_ADDRESS" --node-ip-address="$node_ip" --resources="$resources"; do
    (( SECONDS < deadline )) || exit 1
    sleep 5
  done
  # --block keeps workers alive until the platform terminates the job.
  while pgrep -x raylet >/dev/null; do sleep 10; done
  exit 1
fi
ray start --head --port="${KIMI_RAY_PORT:-6471}" --node-ip-address="$node_ip" --resources="$resources" --include-dashboard=false
python3 - <<'PY'
import os,time,ray
ray.init(address=os.environ['RAY_ADDRESS'])
deadline=time.monotonic()+int(os.getenv('KIMI_CLUSTER_TIMEOUT','900'))
while True:
    nodes=[n for n in ray.nodes() if n['Alive']]
    npu=sum(n['Resources'].get('NPU',0) for n in nodes)
    if len(nodes)==int(os.environ['NNODES']) and npu==int(os.environ['NNODES'])*int(os.environ['NPUS_PER_NODE']): break
    if time.monotonic()>deadline: raise TimeoutError(f'Cluster incomplete: nodes={len(nodes)}, NPU={npu}')
    time.sleep(5)
ray.shutdown()
PY
# Prevent accidental concurrent head launches into the same output directory.
flock -n "$KIMI_RUN_DIR/train.lock" python3 "$SCRIPT_DIR/kimi31_yundao_full896_28n_aligned_driver.py" train
