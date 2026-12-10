#!/usr/bin/env bash
# Kimi K3.1 full BF16: 93 layers / 896 experts / top16, 28 nodes x 8 NPUs.
# Environment, validation and trainer command are embedded in this file.
# Requires prepared Ascend/FSDPTurbo/vLLM packages and an existing 28-node Ray cluster.
# Example: bash run_kimi_k31_28_nodes.sh run --ray-address HEAD:PORT --hccl-ifname NIC --gloo-ifname NIC
# Usage: bash "$0" [run|plan|dry-run] [options]. Default action: run.
set -euo pipefail

# Fused SiTU is the default for inference; training selects AscendC below.
export KIMI_INFER_FUSED_SITU="${KIMI_INFER_FUSED_SITU:-1}"
export KIMI_ROLLOUT_ENV_KIMI_INFER_FUSED_SITU="$KIMI_INFER_FUSED_SITU"

# ===== Job settings: edit here, or pass the corresponding options below =====
NNODES=28
NPUS_PER_NODE=8
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
VERL_REPO_ROOT="${VERL_REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd -P)}"
ROOT=${KIMI_BACKEND_ROOT:-/mnt/share/g00815994/kimi-k31}
MODEL_PATH=${MODEL_PATH:-$ROOT/runtime-multinode/results/k31-128p-dapo-midnight-20261119/model-bf16}
TRAIN_FILE=${TRAIN_FILE:-$ROOT/runtime-multinode/results/k31-128p-dapo-midnight-20261119/dapo-train.parquet}
TEST_FILE=${TEST_FILE:-$ROOT/runtime-multinode/results/k31-128p-dapo-midnight-20261119/dapo-val.parquet}
ACTOR_EP=${ACTOR_EP:-112}             # E-FSDP = world / EP = 2
ROLLOUT_TP=${ROLLOUT_TP:-8}
ROLLOUT_DP=${ROLLOUT_DP:-28}         # Per replica; one full-model rollout replica (EP=224)
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-112}
ROLLOUT_N=${ROLLOUT_N:-4}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-112}
STEPS=${STEPS:-3}
LR=${LR:-1e-5}
PROMPT_LENGTH=${PROMPT_LENGTH:-1024}
RESPONSE_LENGTH=${RESPONSE_LENGTH:-2048}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-56}
ROLLOUT_MEMORY=${ROLLOUT_MEMORY:-0.65}
ROLLOUT_KV_CACHE_BYTES=${ROLLOUT_KV_CACHE_BYTES:-2147483648}
SAVE_FREQ=${SAVE_FREQ:--1}             # Set >0 for sharded checkpoints
RESUME_PATH=${RESUME_PATH:-}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-}
HOST_STATE_FACTOR=${HOST_STATE_FACTOR:-5}  # BF16 actor/ref + two moments + gradient
HOST_MEMORY_MARGIN=${HOST_MEMORY_MARGIN:-1.25}
HOST_MEMORY_RESERVE_GIB=${HOST_MEMORY_RESERVE_GIB:-64}
RAY_ENDPOINT=${RAY_ADDRESS:-}          # Existing Ray head IP:PORT
HCCL_IFNAME=${HCCL_SOCKET_IFNAME:-}    # Explicit, valid on every node
GLOO_IFNAME=${GLOO_SOCKET_IFNAME:-}
OUTPUT=${OUTPUT:-}
MODE=run

while (($#)); do
    case "$1" in
        run|plan|dry-run) MODE=$1; shift ;;
        --root) ROOT=${2:?}; shift 2 ;;
        --model) MODEL_PATH=${2:?}; shift 2 ;;
        --output) OUTPUT=${2:?}; shift 2 ;;
        --ray-address) RAY_ENDPOINT=${2:?}; shift 2 ;;
        --hccl-ifname) HCCL_IFNAME=${2:?}; shift 2 ;;
        --gloo-ifname) GLOO_IFNAME=${2:?}; shift 2 ;;
        --actor-ep) ACTOR_EP=${2:?}; shift 2 ;;
        --rollout-tp) ROLLOUT_TP=${2:?}; shift 2 ;;
        --rollout-dp) ROLLOUT_DP=${2:?}; shift 2 ;;
        --steps) STEPS=${2:?}; shift 2 ;;
        --prompt-length) PROMPT_LENGTH=${2:?}; shift 2 ;;
        --response-length) RESPONSE_LENGTH=${2:?}; shift 2 ;;
        --max-num-seqs) MAX_NUM_SEQS=${2:?}; shift 2 ;;
        --rollout-memory) ROLLOUT_MEMORY=${2:?}; shift 2 ;;
        --save-freq) SAVE_FREQ=${2:?}; shift 2 ;;
        --checkpoint-dir) CHECKPOINT_DIR=${2:?}; shift 2 ;;
        --resume-path) RESUME_PATH=${2:?}; shift 2 ;;
        --host-state-factor) HOST_STATE_FACTOR=${2:?}; shift 2 ;;
        --host-memory-margin) HOST_MEMORY_MARGIN=${2:?}; shift 2 ;;
        --host-memory-reserve-gib) HOST_MEMORY_RESERVE_GIB=${2:?}; shift 2 ;;
        -h|--help)
            echo "Usage: bash $0 [run|plan|dry-run] [--ray-address IP:PORT --hccl-ifname NIC --gloo-ifname NIC]"
            echo 'Default: run, 3 steps. Edit the settings at the top; plan/dry-run never start training.'
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
if [[ $MODE == run ]]; then
    [[ -n $RAY_ENDPOINT && $RAY_ENDPOINT != auto && -n $HCCL_IFNAME && -n $GLOO_IFNAME && $HCCL_IFNAME != lo && $GLOO_IFNAME != lo ]] || {
        echo 'Set RAY_ADDRESS, HCCL_SOCKET_IFNAME and GLOO_SOCKET_IFNAME, or pass the corresponding flags.' >&2; exit 2;
    }
fi
OUTPUT=${OUTPUT:-$ROOT/runtime-multinode/results/full93-e896-${NNODES}nodes-$(date +%Y%m%d_%H%M%S)}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-$OUTPUT/checkpoints}
export ROOT NNODES NPUS_PER_NODE MODEL_PATH TRAIN_FILE TEST_FILE ACTOR_EP ROLLOUT_TP ROLLOUT_DP
export TRAIN_BATCH_SIZE ROLLOUT_N PPO_MINI_BATCH_SIZE STEPS LR PROMPT_LENGTH RESPONSE_LENGTH MAX_NUM_SEQS ROLLOUT_MEMORY
export SAVE_FREQ RESUME_PATH CHECKPOINT_DIR HOST_STATE_FACTOR HOST_MEMORY_MARGIN HOST_MEMORY_RESERVE_GIB OUTPUT MODE

# Read metadata only; validate topology and calculate Host RAM before touching Ray/NPU.
PLAN_JSON=$(python3 - <<'PLAN_PY'
import os,json,math
from pathlib import Path
e=os.environ
GIB = 1024 ** 3
def memory_requirement(weight_bytes, nodes, state_factor=5.0, margin=1.25, reserve_gib=64):
    if not all(math.isfinite(v) for v in (state_factor, margin, reserve_gib)) or state_factor < 5 or margin < 1 or reserve_gib < 0:
        raise ValueError('Host memory budget requires factor>=5, margin>=1, reserve>=0')
    shard = weight_bytes / nodes / GIB
    return {'bf16_weight_shard_per_host': round(shard, 2),
            'state_factor': state_factor, 'margin': margin, 'reserve_gib': reserve_gib,
            'resident_actor_ref_bf16_moments_per_host': round(shard * 4, 2),
            'actor_ref_bf16_moments_and_grad_per_host': round(shard * state_factor, 2),
            'required_available_per_host': round(shard * state_factor * margin + reserve_gib, 2),
            'basis': 'BF16 actor/ref, two BF16 AdamWSwap moments and BF16 gradient; estimates, not measured peaks'}

nodes=int(e['NNODES']); world=nodes*8; ep=int(e['ACTOR_EP']); tp=int(e['ROLLOUT_TP']); dp=int(e['ROLLOUT_DP'])
assert min(ep,tp,dp)>0 and world%ep==0 and 896%ep==0, 'Actor EP must divide world and 896'
assert world%(tp*dp)==0 and 96%tp==0 and 7168%tp==0, 'Invalid rollout topology'
assert 896%(tp*dp)==0, f'Ascend rollout requires evenly sharded experts: 896 is not divisible by rollout EP={tp*dp} (TP={tp}, DP={dp}); uneven Ascend expert dispatch is not validated'
assert min(int(e[k]) for k in ['STEPS','PROMPT_LENGTH','RESPONSE_LENGTH','MAX_NUM_SEQS','TRAIN_BATCH_SIZE','ROLLOUT_N','PPO_MINI_BATCH_SIZE'])>0
assert 0<float(e['ROLLOUT_MEMORY'])<1 and int(e['SAVE_FREQ'])>=-1
# The v1 trainer expands both prompt batches and PPO mini-batches by rollout.n.
mini=int(e['PPO_MINI_BATCH_SIZE']); n=int(e['ROLLOUT_N']); batch=int(e['TRAIN_BATCH_SIZE'])
assert batch%mini==0, 'PPO mini-batch must divide the prompt batch'
assert (mini*n)%world==0, 'Expanded PPO mini-batch must divide across the training world'
weight_bytes=5560242971648; shards=None
if e['MODE']!='plan':
    model=Path(e['MODEL_PATH']);cfg=json.loads((model/'config.json').read_text());cfg=cfg.get('text_config',cfg)
    for k,v in {'num_hidden_layers':93,'num_experts':896,'num_experts_per_token':16}.items():
        assert cfg.get(k)==v, f'Full model required: {k}={v}'
    index=json.loads((model/'model.safetensors.index.json').read_text());weight_bytes=index['metadata']['total_size']
    assert weight_bytes>=5_000_000_000_000, 'Full BF16 checkpoint required'
    files=[model/n for n in set(index['weight_map'].values())];assert all(p.is_file() for p in files), 'Missing model shards'
    assert sum(p.stat().st_size for p in files)>=weight_bytes, 'Checkpoint shard bytes too small'
    shards=len(files)
budget=memory_requirement(weight_bytes,nodes,float(e['HOST_STATE_FACTOR']),float(e['HOST_MEMORY_MARGIN']),float(e['HOST_MEMORY_RESERVE_GIB']))
print(json.dumps({'nodes':nodes,'world_size':world,'actor_ep':ep,'actor_expert_fsdp':world//ep,
 'actor_local_experts':896//ep,'rollout_tp':tp,'rollout_dp_per_replica':dp,'rollout_ep_per_replica':tp*dp,
 'rollout_replicas':world//(tp*dp),'layers':93,'experts':896,'top_k':16,'weight_bytes':weight_bytes,
 'checkpoint_shards_checked':shards,'host_memory':budget,'steps':int(e['STEPS']),
 'train_batch_size':int(e['TRAIN_BATCH_SIZE']),'rollout_n':int(e['ROLLOUT_N']),'ppo_mini_batch_size':int(e['PPO_MINI_BATCH_SIZE']),
 'model':e['MODEL_PATH'],'output':e['OUTPUT'],'validation':'Configuration only; no full-scale run completed'},indent=2))
PLAN_PY
)
printf '%s\n' "$PLAN_JSON"
[[ $MODE != plan ]] || exit 0

# Environment setup only. No other launcher or generated launch.sh is invoked.
unset KIMI_RUNTIME_ENV_SCRIPT KIMI_PROFILE_PLAN_ROOT KIMI_INFER_PROFILE KIMI_INFERENCE_AUDIT KIMI_AUTO_FIRST_NO_SYNC KIMI_OVERLAP_MODE KIMI_OVERLAP_FIRST_TOKEN
export KIMI_BACKEND_ROOT="$ROOT"
# Embedded runtime environment.
#!/usr/bin/env bash
set -eo pipefail
# Remove inherited toolkit/ATB paths before selecting one CANN installation.
for _kimi_var in LD_LIBRARY_PATH PATH PYTHONPATH; do
    _kimi_clean=""
    IFS=: read -r -a _kimi_parts <<< "${!_kimi_var:-}"
    for _kimi_path in "${_kimi_parts[@]}"; do
        case "$_kimi_path" in
            /usr/local/Ascend/driver/*) ;;
            /usr/local/Ascend/*|/home/cann/*) continue ;;
        esac
        [[ -z "$_kimi_path" ]] && continue
        _kimi_clean="${_kimi_clean:+$_kimi_clean:}$_kimi_path"
    done
    export "$_kimi_var=$_kimi_clean"
done
unset _kimi_var _kimi_clean _kimi_parts _kimi_path
source "${CANN_ENV_SCRIPT:-/home/cann/920_b111/ascend-toolkit/set_env.sh}"
export ASCEND_TOOLKIT_LATEST_HOME=/home/cann/920_b111/cann-9.2.0
export KIMI_BACKEND_ROOT="$ROOT"
# Source from Kimi K3.1 launchers for both single-node and multi-node runs.
kimi_fsdp_turbo_path="${PROJECT_ROOT:-${KIMI_BACKEND_ROOT:?}}/runtime-multinode/fsdpturbo-k31-mc2-20261117"
kimi_actor_ep_dispatcher=custom_ep_forward_mc2
kimi_ref_ep_dispatcher=custom_ep_forward_fused

export FSDP_TURBO_ROOT="$kimi_fsdp_turbo_path"
export PYTHONPATH=$KIMI_BACKEND_ROOT/runtime-multinode/python-site:${VERL_REPO_ROOT}:$KIMI_BACKEND_ROOT/runtime-verify3/vllm:$KIMI_BACKEND_ROOT/runtime-verify3/vllm-ascend:$FSDP_TURBO_ROOT:/home/cann/920_b111/cann-9.2.0/python/site-packages
export HCCL_SOCKET_IFNAME=enp35s0f2 GLOO_SOCKET_IFNAME=enp35s0f2
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 RAY_USAGE_STATS_ENABLED=0
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=true
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ASCEND_ENABLE_FLASHCOMM=1 VLLM_ASCEND_ENABLE_NZ=0
export NON_MEGATRON=true PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
ulimit -n 65536
ulimit -l unlimited

export VERL_VLLM_LAYERWISE_RELOAD_CPU=0

export VERL_METRICS_GATHER_ON_NPU=1

export PYTHONPATH="/mnt/share/g00815994/kimi-k31/runtime-multinode/triton-ascend-kernels/src:${PYTHONPATH}"

# Padding/buffer accounting is fixed; use direct device weight transfer.
# CPU staging remains available as an explicit troubleshooting fallback.
export VERL_ROLLOUT_EXPORT_CPU_STAGE=0

# Embedded native extension environment.
# Source this file after the Kimi runtime environment and final PYTHONPATH setup.
# It exposes the native package; selecting an EP dispatcher remains explicit.
export KIMI_UDMA_EXTENSION_ROOT="${KIMI_UDMA_EXTENSION_ROOT:-/mnt/share/g00815994/kimi-k31/runtime-multinode/udma-extension-0.4.0/python}"
if [[ ! -f "$KIMI_UDMA_EXTENSION_ROOT/ops_transformer_catccos_udma/_C.abi3.so" ]]; then
    echo "Missing pinned UDMA package: $KIMI_UDMA_EXTENSION_ROOT" >&2
    exit 1
fi
case ":${PYTHONPATH:-}:" in
    *":$KIMI_UDMA_EXTENSION_ROOT:"*) ;;
    *) export PYTHONPATH="$KIMI_UDMA_EXTENSION_ROOT${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

verl_path="$VERL_REPO_ROOT"
fsdp_turbo_path="$ROOT/runtime-multinode/fsdpturbo-k31-mc2-20261117"
vllm_path="$ROOT/runtime-verify3/vllm"
vllm_ascend_path="$ROOT/runtime-verify3/vllm-ascend"
runtime_site="$ROOT/runtime-multinode/python-site"
cann_python_site=/home/cann/920_b111/cann-9.2.0/python/site-packages
visible_devices_default=0,1,2,3,4,5,6,7
profiler_log_level_default=WARN
export PYTHONPATH="${verl_path}:${fsdp_turbo_path}:${PYTHONPATH:+${PYTHONPATH}:}${KIMI_TORCH_NPU_SITE:+${KIMI_TORCH_NPU_SITE}:}${ROOT}/runtime-multinode/triton-ascend-kernels/src:${ROOT}/.python_deps/modelopt-0.46.0:${runtime_site}:${verl_path}:${vllm_path}:${vllm_ascend_path}:${fsdp_turbo_path}:${fsdp_turbo_path}/examples:${cann_python_site}"
export FSDP_TURBO_ROOT="${fsdp_turbo_path}"
export VLLM_ASCEND_PATH="${vllm_ascend_path}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-${visible_devices_default}}"
# Retain free actor buffers between reference inference and actor update.
export VERL_REF_TO_ACTOR_EMPTY_CACHE="${VERL_REF_TO_ACTOR_EMPTY_CACHE:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NON_MEGATRON="${NON_MEGATRON:-true}"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV="${RAY_ENABLE_UV_RUN_RUNTIME_ENV:-0}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-${profiler_log_level_default}}"
export VERL_LOGGING_LEVEL="${VERL_LOGGING_LEVEL:-${profiler_log_level_default}}"
export VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE:-1}"
export VLLM_BATCH_INVARIANT="${VLLM_BATCH_INVARIANT:-0}"
export VLLM_ALLOW_RUNTIME_LORA_UPDATING="${VLLM_ALLOW_RUNTIME_LORA_UPDATING:-true}"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export VLLM_ASCEND_ENABLE_FLASHCOMM1="${VLLM_ASCEND_ENABLE_FLASHCOMM1:-1}"
export VLLM_ASCEND_ENABLE_NZ="${VLLM_ASCEND_ENABLE_NZ:-0}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-1}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1,npu0:144-155,npu1:156-167,npu2:0-11,npu3:12-23,npu4:24-35,npu5:36-47,npu6:168-179,npu7:180-191}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-auto}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-50000}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-17340}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
export HCCL_ASYNC_ERROR_HANDLING="${HCCL_ASYNC_ERROR_HANDLING:-0}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-256}"
export P2P_HCCL_BUFFSIZE="${P2P_HCCL_BUFFSIZE:-20}"
export VLLM_VERSION="${VLLM_VERSION:-0.30.0}"
export VERL_KIMI_MLP_CHUNK_TOKENS="${VERL_KIMI_MLP_CHUNK_TOKENS:-128}"

# Apply the job settings after sourcing the shared environment.
WORLD_SIZE=$((NNODES * NPUS_PER_NODE))
EXPERT_FSDP=$((WORLD_SIZE / ACTOR_EP))
ROLLOUT_EP=$((ROLLOUT_TP * ROLLOUT_DP))
MAX_MODEL_LEN=$((PROMPT_LENGTH + RESPONSE_LENGTH))
RESUME_MODE=disable
[[ -z $RESUME_PATH ]] || RESUME_MODE=resume_path
export KIMI_BACKEND_ROOT="$ROOT"
export KIMI_RUN_MODE=multinode
export KIMI_TRAINING_MODE=full
export NNODES="$NNODES"
export NPUS_PER_NODE=8
export TURBO_EP_SIZE="$ACTOR_EP"
export ROLLOUT_TP="$ROLLOUT_TP"
export ROLLOUT_DP="$ROLLOUT_DP"
export MODEL_PATH="$MODEL_PATH"
export TOKENIZER_PATH="$MODEL_PATH"
export VERL_KIMI_ZERO_INIT=0
export KIMI_ENABLE_R3=False
export KIMI_TRAIN_TEXT_ONLY=1
export VERL_DSA_IMPLEMENTATION=ascendc
export TRAIN_FILE="$TRAIN_FILE"
export TEST_FILE="$TEST_FILE"
export TRAIN_BATCH_SIZE="$TRAIN_BATCH_SIZE"
export ROLLOUT_N="$ROLLOUT_N"
export PPO_MINI_BATCH_SIZE="$PPO_MINI_BATCH_SIZE"
export KIMI_USE_DYNAMIC_BSZ=True
export KIMI_USE_TND=True
export VERL_MAX_PROMPT_LENGTH="$PROMPT_LENGTH"
export VERL_MAX_RESPONSE_LENGTH="$RESPONSE_LENGTH"
export VERL_VLLM_MAX_MODEL_LEN="$MAX_MODEL_LEN"
export VERL_VLLM_MULTIMODAL_TOKEN_MARGIN=0
export VERL_MAX_TOKEN_LEN_PER_GPU="$MAX_MODEL_LEN"
export VERL_VLLM_MAX_NUM_SEQS="$MAX_NUM_SEQS"
export VERL_VLLM_MAX_NUM_BATCHED_TOKENS="$MAX_MODEL_LEN"
export VERL_VLLM_ENFORCE_EAGER=False
export VERL_OPTIMIZER=AdamWSwap
export VERL_OPTIMIZER_IMPL=fsdp_turbo.memory.swap_optimizer
export KIMI_CPU_OFFLOAD=False
export KIMI_SWAP_ACTIVATION=False
export KIMI_TRAIN_PIN_MEMORY=False
export KIMI_OPTIMIZER_PIN_MEMORY=0
export VERL_VLLM_SLEEP_LEVEL=2
export VERL_WEIGHT_SYNC_BUCKET_MB=1024
export VERL_ROLLOUT_EXPORT_CPU_STAGE=0
export VERL_VLLM_LAYERWISE_RELOAD_CPU=0
export VERL_TOTAL_TRAINING_STEPS="$STEPS"
export VERL_TOTAL_EPOCHS=100
export VERL_SAVE_FREQ="$SAVE_FREQ"
export VERL_RESUME_MODE="$RESUME_MODE"
export VERL_EXPERIMENT_NAME="${OUTPUT##*/}"
export KIMI_OUTPUT_ROOT="$OUTPUT"
export KIMI_RESULT_DIR="$OUTPUT"
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VERL_MAX_ACTOR_CKPT_TO_KEEP=2 VERL_RESUME_FROM_PATH="$RESUME_PATH"
export KIMI_CONFIG_DRY_RUN=0
unset KIMI_CONFIG_DRY_RUN_OUTPUT
export HCCL_SOCKET_IFNAME="$HCCL_IFNAME" GLOO_SOCKET_IFNAME="$GLOO_IFNAME"
export RAY_ADDRESS="${RAY_ENDPOINT:-127.0.0.1:1}"
export KIMI_PLAN_JSON="$PLAN_JSON"
# Include the shared UDMA extension after final PYTHONPATH reconstruction.
# Embedded native extension environment.
# Source this file after the Kimi runtime environment and final PYTHONPATH setup.
# It exposes the native package; selecting an EP dispatcher remains explicit.
export KIMI_UDMA_EXTENSION_ROOT="${KIMI_UDMA_EXTENSION_ROOT:-/mnt/share/g00815994/kimi-k31/runtime-multinode/udma-extension-0.4.0/python}"
if [[ ! -f "$KIMI_UDMA_EXTENSION_ROOT/ops_transformer_catccos_udma/_C.abi3.so" ]]; then
    echo "Missing pinned UDMA package: $KIMI_UDMA_EXTENSION_ROOT" >&2
    exit 1
fi
case ":${PYTHONPATH:-}:" in
    *":$KIMI_UDMA_EXTENSION_ROOT:"*) ;;
    *) export PYTHONPATH="$KIMI_UDMA_EXTENSION_ROOT${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

# Disable rollout dumps after every shared environment initializer.
unset VERL_ROLLOUT_DATA_DIR

[[ ! -e $OUTPUT ]] || { echo "Output directory already exists: $OUTPUT" >&2; exit 2; }
mkdir -p "$OUTPUT"
printf '%s\n' "$PLAN_JSON" > "$OUTPUT/plan.json"

if [[ $MODE == run ]]; then
    [[ -f $TRAIN_FILE && -f $TEST_FILE ]] || { echo 'Missing TRAIN_FILE or TEST_FILE' >&2; exit 2; }
    # The following CPU-only Ray probes run on every node before launching the trainer.
    python3 - <<'PREFLIGHT_PY'
"""Read RAM and visible cgroup memory headroom; never count disk swap as RAM."""
from pathlib import Path, PurePosixPath
import re
import math

GIB = 1024 ** 3


def _unescape(value):
    return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), value)


def memory_snapshot(proc=Path('/proc'), fs_root=Path('/')):
    """fs_root/proc are injectable to test v1/v2 namespace mount mappings."""
    mem = {line.split(':')[0]: int(line.split()[1]) * 1024
           for line in (proc / 'meminfo').read_text().splitlines()
           if line.startswith(('MemTotal:', 'MemAvailable:'))}
    available = mem['MemAvailable']
    memberships = {}
    for line in (proc / 'self/cgroup').read_text().splitlines():
        _, controllers, path = line.split(':', 2)
        for controller in controllers.split(','):
            memberships[controller] = path
    groups = []
    found = False
    for line in (proc / 'self/mountinfo').read_text().splitlines():
        before, after = line.split(' - ', 1)
        fields, options = before.split(), after.split()
        version = 2 if options[0] == 'cgroup2' else 1
        if options[0] == 'cgroup2' and '' in memberships:
            member = memberships['']
        elif options[0] == 'cgroup' and 'memory' in options[2].split(',') and 'memory' in memberships:
            member = memberships['memory']
        else:
            continue
        found = True
        mount_root = PurePosixPath(_unescape(fields[3]))
        member_path = PurePosixPath(member)
        try:
            relative = member_path.relative_to(mount_root)
        except ValueError:
            # A cgroup namespace may expose membership relative to its mount root.
            if member != '/':
                raise RuntimeError(f'Cannot map memory cgroup {member} to mount root {mount_root}')
            relative = PurePosixPath('.')
        if '..' in relative.parts:
            raise RuntimeError('Unsafe cgroup membership path')
        mount = fs_root / _unescape(fields[4]).lstrip('/')
        current = mount / str(relative)
        while True:
            limit_name, usage_name = (('memory.max', 'memory.current') if version == 2
                                      else ('memory.limit_in_bytes', 'memory.usage_in_bytes'))
            raw = (current / limit_name).read_text().strip()
            limit = None if raw == 'max' or int(raw) >= 2 ** 60 else int(raw)
            usage = int((current / usage_name).read_text())
            entry = {'version': version, 'path': str(current), 'limit_bytes': limit, 'usage_bytes': usage}
            if limit is not None:
                entry['headroom_bytes'] = max(0, limit - usage)
                available = min(available, entry['headroom_bytes'])
            if version == 1:
                stat = current / 'memory.stat'
                if stat.is_file():
                    values = dict(x.split() for x in stat.read_text().splitlines())
                    hierarchical = int(values.get('hierarchical_memory_limit', 2 ** 63))
                    if hierarchical < 2 ** 60 and (limit is None or hierarchical < limit):
                        raise RuntimeError('Hidden ancestor cgroup memory limit; inspect parent usage before launch')
            for name in ('memory.events', 'memory.failcnt', 'memory.oom_control'):
                if (current / name).is_file():
                    entry[name] = (current / name).read_text().strip()
            groups.append(entry)
            if current == mount:
                break
            current = current.parent
    if not found:
        raise RuntimeError('No readable memory cgroup mount; cannot validate container limit')
    return {'mem_total_gib': round(mem['MemTotal'] / GIB, 2),
            'mem_available_gib': round(mem['MemAvailable'] / GIB, 2),
            'effective_available_gib': round(available / GIB, 2),
            'effective_available_bytes': available, 'cgroups': groups}



import os,json,ray,subprocess
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
e=os.environ;plan=json.loads(e['KIMI_PLAN_JSON'])
ray.init(address=e['RAY_ADDRESS'],ignore_reinit_error=True)
nodes=[n for n in ray.nodes() if n.get('Alive')]
assert len(nodes)==plan['nodes'], 'Live Ray node count mismatch'
assert all(n.get('Resources',{}).get('NPU',0)==8 for n in nodes), 'Each node must advertise NPU:8'
assert ray.available_resources().get('NPU',0)>=plan['world_size'], 'Cluster NPUs already reserved'
paths=[e['MODEL_PATH']+'/config.json',e['KIMI_UDMA_EXTENSION_ROOT']+'/ops_transformer_catccos_udma/_C.abi3.so']
ifaces=[e['HCCL_SOCKET_IFNAME'],e['GLOO_SOCKET_IFNAME']]
def probe():
    import os,subprocess
    missing=[p for p in paths if not os.path.isfile(p)]
    missing += ['interface:'+i for i in ifaces if not os.path.isdir('/sys/class/net/'+i)]
    try: memory={'host_memory':memory_snapshot()}
    except Exception as ex: memory={'memory_error':str(ex)}
    status=subprocess.check_output(['npu-smi','info'],text=True)
    return {'missing':missing,'idle_npus':status.count('No running processes found in NPU'),'critical':'Critical' in status,**memory}
task=ray.remote(num_cpus=0.1)(probe)
checks=ray.get([task.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=n['NodeID'],soft=False)).remote() for n in nodes],timeout=120)
for node,check in zip(nodes,checks):check['node_id']=node['NodeID'];check['node_ip']=node['NodeManagerAddress']
Path(e['OUTPUT']+'/node-preflight.json').write_text(json.dumps(checks,indent=2))
required=plan['host_memory']['required_available_per_host']*1024**3
assert all('memory_error' not in c and c['host_memory']['effective_available_bytes']>=required for c in checks), 'Host RAM/cgroup headroom insufficient; see node-preflight.json'
assert all(not c['missing'] and c['idle_npus']==8 and not c['critical'] for c in checks), json.dumps(checks)
print('RAY_NODE_PREFLIGHT',len(checks),'passed');ray.shutdown()
PREFLIGHT_PY
fi

# Direct trainer command: all Hydra parameters are visible here.
CMD=(python3 -m verl.trainer.main_ppo --config-path=config --config-name=ppo_trainer.yaml
    model_engine=dp
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.rollout_correction.bypass_mode=False
    "data.train_files=$TRAIN_FILE"
    "data.val_files=$TEST_FILE"
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.max_prompt_length=$PROMPT_LENGTH"
    "data.max_response_length=$RESPONSE_LENGTH"
    data.filter_overlong_prompts=True
    data.filter_overlong_prompts_workers=null
    data.truncation=error
    data.image_key=images
    data.shuffle=False
    data.validation_shuffle=False
    data.trust_remote_code=True
    +data.apply_chat_template_kwargs.thinking=False
    +actor_rollout_ref.model.override_config.mm_merge_chunk_tokens=256
    "actor_rollout_ref.model.path=$MODEL_PATH"
    "actor_rollout_ref.model.tokenizer_path=$MODEL_PATH"
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    +actor_rollout_ref.model.override_config.text_config.dsa_config.implementation=ascendc
    +actor_rollout_ref.model.override_config.text_config.kda_implementation=ascendc
    +actor_rollout_ref.model.override_config.text_config.causal_conv1d_implementation=ascendc
    +actor_rollout_ref.model.override_config.text_config.situ_glu_implementation=ascendc
    +actor_rollout_ref.model.override_config.text_config.attn_res_implementation=ascendc
    +actor_rollout_ref.model.override_config.text_config.skip_kda_recompute=True
    +actor_rollout_ref.model.override_config.text_config.use_cache=False
    'actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra]'
    'actor_rollout_ref.actor.checkpoint.load_contents=['"'"'model'"'"','"'"'optimizer'"'"','"'"'extra'"'"']'
    "actor_rollout_ref.actor.optim.lr=$LR"
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0
    actor_rollout_ref.actor.optim.weight_decay=0.01
    actor_rollout_ref.actor.optim.clip_grad=1.0
    actor_rollout_ref.actor.optim.optimizer=AdamWSwap
    actor_rollout_ref.actor.optim.optimizer_impl=fsdp_turbo.memory.swap_optimizer
    "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=null
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.use_dynamic_bsz=True
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_MODEL_LEN"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP"
    "actor_rollout_ref.rollout.data_parallel_size=$ROLLOUT_DP"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_tp_mode=data
    "actor_rollout_ref.rollout.expert_parallel_size=$ROLLOUT_EP"
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.ignore_eos=False
    "actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_MEMORY"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=$ROLLOUT_KV_CACHE_BYTES"
    actor_rollout_ref.rollout.enable_rollout_routing_replay=False
    "actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN"
    "actor_rollout_ref.rollout.max_num_seqs=$MAX_NUM_SEQS"
    "actor_rollout_ref.rollout.n=$ROLLOUT_N"
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    "actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_MODEL_LEN"
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.enforce_eager=False
    # Capture sizes apply when eager execution is disabled.
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[8,16,32]'
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.max_cudagraph_capture_size=32
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=1024
    actor_rollout_ref.rollout.load_format=dummy
    actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.actor.strategy=fsdp_turbo
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16
    actor_rollout_ref.actor.fsdp_config.dtype=bfloat16
    +actor_rollout_ref.actor.fsdp_config.turbo_config.model.attn_implementation=flash_attention_2
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.ignored_modules=[]'
    '++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.apply_modules={vision_tower.encoder.blocks.\{*\}:{},mm_projector:{},language_model.model.embed_tokens:{},language_model.model.layers.\{*\}.self_attn:{},language_model.model.layers.\{*\}.mlp:{},language_model.model.layers.\{*\}.block_sparse_moe:{},language_model.lm_head:{}}'
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=bf16
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=1
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.pin_memory=False
    +actor_rollout_ref.actor.fsdp_config.turbo_config.data.pin_memory=False
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.fsdp_implementation=native
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fully_shard_parallel_size=$WORLD_SIZE"
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ulysses_parallel_size=1
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.expert_parallel_size=$ACTOR_EP"
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.apply_modules=['"'"'language_model.model.layers.{*}.block_sparse_moe.experts'"'"']'
    ++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.dispatcher=custom_ep_forward_fused
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.expert_fully_shard_parallel_size=$EXPERT_FSDP"
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.apply_efsdp_modules=['"'"'language_model.model.layers.{*}.block_sparse_moe.experts'"'"']'
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.actor.fsdp_config.offload_policy=False
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.ref.strategy=fsdp_turbo
    actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16
    actor_rollout_ref.ref.fsdp_config.dtype=bfloat16
    +actor_rollout_ref.ref.fsdp_config.turbo_config.model.attn_implementation=flash_attention_2
    '+actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.ignored_modules=[]'
    '++actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.apply_modules={vision_tower.encoder.blocks.\{*\}:{},mm_projector:{},language_model.model.embed_tokens:{},language_model.model.layers.\{*\}.self_attn:{},language_model.model.layers.\{*\}.mlp:{},language_model.model.layers.\{*\}.block_sparse_moe:{},language_model.lm_head:{}}'
    actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=bf16
    actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1
    actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=1
    +actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.pin_memory=False
    +actor_rollout_ref.ref.fsdp_config.turbo_config.data.pin_memory=False
    actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.fsdp_implementation=native
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fully_shard_parallel_size=$WORLD_SIZE"
    actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.ulysses_parallel_size=1
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.expert_parallel_size=$ACTOR_EP"
    '+actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.ep_plan.apply_modules=['"'"'language_model.model.layers.{*}.block_sparse_moe.experts'"'"']'
    ++actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.ep_plan.dispatcher=custom_ep_forward_fused
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.expert_fully_shard_parallel_size=$EXPERT_FSDP"
    '+actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.ep_plan.apply_efsdp_modules=['"'"'language_model.model.layers.{*}.block_sparse_moe.experts'"'"']'
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.ref.fsdp_config.offload_policy=False
    actor_rollout_ref.ref.fsdp_config.param_offload=False
    actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
    actor_rollout_ref.ref.use_torch_compile=False
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.prefetch_wait_a2a=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.reuse_dispatch_splits=True
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.fixed_router=False
    +actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute=True
    +actor_rollout_ref.actor.fsdp_config.turbo_config.memory.swap_activation=False
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.memory.swap_activation_plan.apply_modules=["language_model.model.layers.{*}"]'
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute_plan=["language_model.model.layers.{*}","vision_tower.encoder.blocks.{*}"]'
    actor_rollout_ref.ref.fsdp_config.wrap_policy.min_num_params=0
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$MAX_MODEL_LEN"
    "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$MAX_MODEL_LEN"
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    ++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.cpu_offload=False
    ++actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.cpu_offload=False
    trainer.critic_warmup=0
    'trainer.logger=["console"]'
    trainer.project_name=GRPO-Kimi-K3-A3B
    "trainer.experiment_name=${OUTPUT##*/}"
    "trainer.n_gpus_per_node=$NPUS_PER_NODE"
    "trainer.nnodes=$NNODES"
    trainer.balance_batch=True
    "trainer.resume_from_path=$RESUME_PATH"
    "trainer.resume_mode=$RESUME_MODE"
    "trainer.save_freq=$SAVE_FREQ"
    "trainer.default_local_dir=$CHECKPOINT_DIR"
    trainer.max_actor_ckpt_to_keep=2
    trainer.test_freq=-1
    trainer.val_before_train=False
    trainer.total_epochs=100
    "trainer.total_training_steps=$STEPS"
    trainer.rollout_data_dir=null
    actor_rollout_ref.model.lora_rank=0
    actor_rollout_ref.model.use_fused_kernels=False
    +actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=128
    actor_rollout_ref.ref.fsdp_config.optimizer_offload=False
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.split_com_groups=True
    +actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.split_com_groups=True
    global_profiler.tool=npu
    'global_profiler.steps=[2]'
    global_profiler.profile_continuous_steps=False
    "global_profiler.save_path=$OUTPUT/profiling"
    actor_rollout_ref.actor.profiler.enable=True
    actor_rollout_ref.actor.profiler.tool=npu
    actor_rollout_ref.actor.profiler.all_ranks=False
    'actor_rollout_ref.actor.profiler.ranks=[0,8]'
    "actor_rollout_ref.actor.profiler.save_path=$OUTPUT/profiling"
    actor_rollout_ref.actor.profiler.tool_config.npu.analysis=True
    'actor_rollout_ref.actor.profiler.tool_config.npu.contents=[npu]'
    actor_rollout_ref.actor.profiler.tool_config.npu.discrete=False
    actor_rollout_ref.actor.profiler.tool_config.npu.level=level0
    actor_rollout_ref.ref.profiler.enable=True
    actor_rollout_ref.ref.profiler.tool=npu
    actor_rollout_ref.ref.profiler.all_ranks=False
    'actor_rollout_ref.ref.profiler.ranks=[0,8]'
    "actor_rollout_ref.ref.profiler.save_path=$OUTPUT/profiling"
    actor_rollout_ref.ref.profiler.tool_config.npu.analysis=True
    'actor_rollout_ref.ref.profiler.tool_config.npu.contents=[npu]'
    actor_rollout_ref.ref.profiler.tool_config.npu.discrete=False
    actor_rollout_ref.ref.profiler.tool_config.npu.level=level0
    actor_rollout_ref.rollout.profiler.enable=True
    actor_rollout_ref.rollout.profiler.tool=npu
    actor_rollout_ref.rollout.profiler.all_ranks=False
    'actor_rollout_ref.rollout.profiler.ranks=[0,8]'
    "actor_rollout_ref.rollout.profiler.save_path=$OUTPUT/profiling"
    actor_rollout_ref.rollout.profiler.tool_config.npu.analysis=True
    'actor_rollout_ref.rollout.profiler.tool_config.npu.contents=[npu]'
    actor_rollout_ref.rollout.profiler.tool_config.npu.discrete=False
    actor_rollout_ref.rollout.profiler.tool_config.npu.level=level0
)
# BEGIN KIMI_NATIVE96_TRAINING_VENDORS
# Match the successful two-node native-96 baseline, before NPU initialization.
_kimi_native96_root=/mnt/share/z00951140/ws/training-turbo-kimi/runtime
for _kimi_native96_vendor in \
    "$_kimi_native96_root/sfa-sfag/vendors/k31sfa_transformer" \
    "$_kimi_native96_root/sfa-sfag/vendors/k31sfag_transformer" \
    "$_kimi_native96_root/kl96/vendors/k31sligk_transformer"; do
    [[ -r "$_kimi_native96_vendor/op_api/lib/libcust_opapi.so" ]] || {
        echo "Missing native-96 training operator: $_kimi_native96_vendor" >&2; exit 2;
    }
    case ":${ASCEND_CUSTOM_OPP_PATH:-}:" in
        *":$_kimi_native96_vendor:"*) ;;
        *) export ASCEND_CUSTOM_OPP_PATH="$_kimi_native96_vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}" ;;
    esac
    _kimi_native96_lib="$_kimi_native96_vendor/op_api/lib"
    case ":${LD_LIBRARY_PATH:-}:" in
        *":$_kimi_native96_lib:"*|*":$_kimi_native96_lib/:"*) ;;
        *) export LD_LIBRARY_PATH="$_kimi_native96_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
done
export TORCH_NPU_DEVICE_CAPABILITY="${TORCH_NPU_DEVICE_CAPABILITY:-8.0}"
export KIMI_LIG_PAD96=0
unset _kimi_native96_root _kimi_native96_vendor _kimi_native96_lib
# END KIMI_NATIVE96_TRAINING_VENDORS

# Send the current container environment to Ray workers, not a baked copy from another run.
while IFS= read -r name; do
    case "$name" in
        KIMI_PLAN_JSON) continue ;;
        LD_LIBRARY_PATH|PYTHON*|NON_MEGATRON|FSDP_TURBO*|VLLM*|VERL*|ASCEND*|HCCL*|GLOO*|KIMI*|OMP*|CPU_AFFINITY_CONF|TOKENIZERS*|TMPDIR|XDG_CACHE_HOME|HF_HOME|HF_MODULES_CACHE|HF_DATASETS_CACHE|TRITON_CACHE_DIR|TORCHINDUCTOR_CACHE_DIR)
            value=${!name}; value=${value//\\/\\\\}; value=${value//\"/\\\"}
            CMD+=("++ray_kwargs.ray_init.runtime_env.env_vars.$name=\"$value\"") ;;
    esac
done < <(compgen -e)
CMD+=("++ray_kwargs.ray_init.address=$RAY_ADDRESS")
printf '%s\0' "${CMD[@]:1}" > "$OUTPUT/argv.bin"
printf '%q ' "${CMD[@]}" > "$OUTPUT/command.txt"
printf '\n' >> "$OUTPUT/command.txt"
if [[ $MODE == dry-run ]]; then
    echo "Dry-run only: $OUTPUT/command.txt"
    exit 0
fi
cd "$VERL_REPO_ROOT"
python3 - <<'FEATURE_PY'
"""Check requested Kimi training backends without creating a model or tensors."""
"""Fail before model initialization if a task lost its persistent HYBM isolation."""
from pathlib import Path
import os,json
if os.environ.get('KIMI_REQUIRE_HYBM_ISOLATION')=='1':
    root=Path(os.environ['ASCEND_HOME_PATH']);cust=root/'opp/vendors/cust'
    assert not cust.exists() or (cust.is_dir() and not list(cust.iterdir())),f'Unexpected optional HYBM vendor visible at {cust}; recreate with ensure-top32-task-container.sh'
    hits=[]
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
     fields=line.split()
     if fields[4]==str(cust) or (not cust.exists() and fields[4]==str(root)):hits.append(fields)
    assert hits and any('ro'in x[5].split(',')for x in hits),'Missing readonly task-local CANN vendor mount; a runtime-only mount is not a persistent fix'
    print('KIMI_CANN_ISOLATION_GUARD_PASS '+json.dumps({'cann':str(root),'masked_vendor':str(cust),'readonly':True}),flush=True)

import json
from fsdp_turbo.ops.npu import chunk_kda as kda
from fsdp_turbo.ops.npu import causal_conv1d as conv
from fsdp_turbo.ops.npu import attn_res as residual
from fsdp_turbo.ops.npu import situ_glu as situ
assert hasattr(situ.torch.ops.cann_ops_nn, "situ_glu_grad"), "Missing fused SiTU backward"
checks = {
    "kda": kda._CHUNK_KDA_BACKEND,
    "causal_conv1d": conv._CAUSAL_CONV1D_BACKEND,
    "attn_res": getattr(residual, "ATTN_RES_BACKEND", getattr(residual, "_ATTN_RES_BACKEND", None)),
    "situ_glu": "ascendc" if situ._HAS_CANN_OPS_NN else "eager",
}
for name, backend in checks.items():
    if backend != "ascendc":
        raise RuntimeError(f"Requested AscendC {name}, but selected {backend}")
print("KIMI_TRAINING_FEATURE_BACKENDS " + json.dumps(checks), flush=True)

FEATURE_PY
"${CMD[@]}" 2>&1 | tee "$OUTPUT/train.log"
