#!/usr/bin/env bash
# Qwen4-35B-A3B GRPO with FSDP-Turbo on Ascend. Pass a3 or a5, then optional --dry-run.
# Frozen CPU n-gram lookup. Rollout baseline: vLLM ebf0f0c0, vLLM-Ascend 0ec97ef2, Transformers 5.26.0.
# R3 is enabled by default. It requires the native Qwen4 replay router in FSDP-Turbo
# (Ascend/FSDPTurbo#610) and a vLLM build that returns routed expert IDs.
# A5 needs fla_npu and MindSpeed-OPS (ad91dee6). Set MINDSPEED_OPS_PATH for a source checkout.
# Activate the training environment and source CANN before running this script.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/../../.." && pwd)
cd "$root"
case "${1:-}" in
    a5)
        devices=8; tp=4; validate=True; test_freq=10
        MODEL_PATH=${MODEL_PATH:-/mnt/weight/Qwen4-35B-A3B}
        # Use the mounted dataset when available, otherwise the Geo3K preprocessing output.
        geo3k=/inputs/geo3k
        [[ -d $geo3k ]] || geo3k=${HOME:-$root}/data/geo3k
        TRAIN_FILE=${TRAIN_FILE:-$geo3k/train.parquet}
        TEST_FILE=${TEST_FILE:-$geo3k/test.parquet}
        ;;
    a3)
        devices=16; tp=8; validate=False; test_freq=-1
        MODEL_PATH=${MODEL_PATH:-/mnt/share/weight/Qwen4-35B-A3B}
        TRAIN_FILE=${TRAIN_FILE:-/mnt/share/weight/datasets/dapo-math-17k/dapo-math-17k.parquet}
        TEST_FILE=${TEST_FILE:-$root/../datasets/aime2025/test.parquet}
        ;;
    *) echo "Usage: bash run_qwen4_35b_fsdp_turbo.sh a3|a5 [--dry-run] [Hydra overrides ...]" >&2; exit 2 ;;
esac
target=$1
shift
dry_run=0
if [[ ${1:-} == --dry-run ]]; then dry_run=1; shift; fi

# This example permits custom Python code from the checkpoint. Use reviewed checkpoints only.
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-True}
export MODEL_PATH TRAIN_FILE TEST_FILE
export RAY_TMPDIR=${RAY_TMPDIR:-/tmp}
NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-$devices}
NNODES=${NNODES:-1}
FSDP_SIZE=${FSDP_SIZE:-$NDEVICES_PER_NODE}
EP_SIZE=${EP_SIZE:-$NDEVICES_PER_NODE}
GEN_TP=${GEN_TP:-$tp}
GEN_PP=${GEN_PP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.5}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
ROLLOUT_N=${ROLLOUT_N:-5}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-10}
SAVE_FREQ=${SAVE_FREQ:-10}
PROJECT_NAME=${PROJECT_NAME:-GRPO-Qwen4}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen4-frozen-ngram-$target-r3}
LOG_DIR=${LOG_DIR:-logs}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-$root/checkpoints/$EXPERIMENT_NAME}

for key in NNODES NDEVICES_PER_NODE FSDP_SIZE EP_SIZE GEN_TP GEN_PP; do
    [[ ${!key} =~ ^[1-9][0-9]*$ ]] || { echo "$key must be a positive integer" >&2; exit 2; }
done
world_size=$((NNODES * NDEVICES_PER_NODE))
if (( world_size % FSDP_SIZE || world_size % EP_SIZE || world_size % (GEN_TP * GEN_PP) )); then
    echo "FSDP, EP and rollout TP x PP must each divide world size $world_size" >&2
    exit 2
fi

if (( !dry_run )); then
    for path in "$MODEL_PATH/model.safetensors.index.json" "$MODEL_PATH/config.json" "$TRAIN_FILE" "$TEST_FILE"; do
        if [[ ! -f "$path" ]]; then echo "File not found: $path" >&2; exit 1; fi
    done
    mkdir -p "$LOG_DIR"
fi

# Set defaults once for the driver and for workers on an already running Ray cluster.
RUNTIME_ENV=()
worker_env() {
    local key=$1
    local value=${!key:-${2:-}}
    [[ -n $value ]] || return 0
    export "$key=$value"
    RUNTIME_ENV+=("++ray_kwargs.ray_init.runtime_env.env_vars.$key=\"$value\"")
}

worker_env HCCL_CONNECT_TIMEOUT 1500
worker_env HCCL_HOST_SOCKET_PORT_RANGE 60000-60050
worker_env HCCL_NPU_SOCKET_PORT_RANGE 61000-61050
worker_env RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES 1
worker_env CPU_AFFINITY_CONF 1
worker_env VLLM_ASCEND_TASK_QUEUE_ENABLE 1
worker_env TASK_QUEUE_ENABLE 2
worker_env MULTI_STREAM_MEMORY_REUSE 1
worker_env HCCL_OP_EXPANSION_MODE AIV
worker_env VLLM_BATCH_INVARIANT 0
worker_env OMP_NUM_THREADS 1
worker_env PYTHONUNBUFFERED 1
worker_env HYDRA_FULL_ERROR 1
worker_env PYTHONDONTWRITEBYTECODE 1
worker_env PYTHONNOUSERSITE 1
worker_env USE_HUB_KERNELS 0
worker_env HF_HUB_OFFLINE 1
worker_env XDG_CACHE_HOME "${HOME:-$root}/.cache"
worker_env HF_HOME "$XDG_CACHE_HOME/huggingface"
worker_env HF_MODULES_CACHE "$HF_HOME/modules"
worker_env TRITON_CACHE_DIR "$XDG_CACHE_HOME/triton"
worker_env TORCH_EXTENSIONS_DIR
worker_env VERL_NGRAM_DIR
worker_env VERL_LOGGING_LEVEL INFO

# Keep the active environment and any paths supplied by CANN.
export PYTHONPATH="$root${MINDSPEED_OPS_PATH:+:$MINDSPEED_OPS_PATH}${PYTHONPATH:+:$PYTHONPATH}:$HF_MODULES_CACHE"
worker_env PYTHONPATH

prepend_dir() {
    local key=$1 dir=$2
    if [[ -d $dir && :${!key:-}: != *":$dir:"* ]]; then
        export "$key=$dir${!key:+:${!key}}"
    fi
}
driver_lib=${ASCEND_DRIVER_HOME:-/usr/local/Ascend/driver}/lib64
prepend_dir LD_LIBRARY_PATH "$driver_lib/common"
prepend_dir LD_LIBRARY_PATH "$driver_lib/driver"
if [[ $target == a5 ]]; then
    worker_env TORCH_NPU_DEVICE_CAPABILITY 8.0
    worker_env SOC_VERSION ascend950dt_9582

    # Resolve vendor operators from this Python environment without importing torch_npu.
    opp_dirs=$(python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

for package, vendor in (
    ("vllm_ascend", "_cann_ops_custom/vendors/custom_transformer"),
    ("fla_npu", "opp/vendors/fla_npu_transformer"),
):
    for root in getattr(find_spec(package), "submodule_search_locations", None) or ():
        print(Path(root) / vendor)
PY
    )
    while IFS= read -r opp; do
        [[ -n $opp ]] || continue
        prepend_dir ASCEND_CUSTOM_OPP_PATH "$opp"
        prepend_dir LD_LIBRARY_PATH "$opp/op_api/lib"
    done <<< "$opp_dirs"
fi
worker_env ASCEND_CUSTOM_OPP_PATH
worker_env LD_LIBRARY_PATH

layers='model.language_model.layers.{*}'
expert_list="['${layers}.mlp.experts']"
fsdp_modules='{model.visual.blocks.\{*\}:{},model.visual.patch_embed:{},model.visual.pos_embed:{},model.language_model.embed_tokens:{},model.language_model.layers.\{*\}:{},lm_head:{}}'

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
)

DATA=(
    "data.train_files=\"$TRAIN_FILE\""
    "data.val_files=\"$TEST_FILE\""
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.max_prompt_length=$MAX_PROMPT_LENGTH"
    "data.max_response_length=$MAX_RESPONSE_LENGTH"
    data.filter_overlong_prompts=True
    data.filter_overlong_prompts_workers=null
    data.shuffle=False
)

MODEL=(
    "actor_rollout_ref.model.path=\"$MODEL_PATH\""
    "actor_rollout_ref.model.trust_remote_code=$TRUST_REMOTE_CODE"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa
    +actor_rollout_ref.model.override_config.head_dtype=float32
    actor_rollout_ref.model.use_fused_kernels=False
)
if [[ $target == a5 ]]; then
    MODEL+=(
        +actor_rollout_ref.model.override_config.text_config.gdn_implementation=ascendc
        +actor_rollout_ref.model.override_config.text_config.causal_conv1d_implementation=ascendc
    )
fi

# Share the parallelism and offload settings. Only the actor replays routes.
TURBO=()
for role in actor ref; do
    worker="actor_rollout_ref.$role"
    turbo="$worker.fsdp_config.turbo_config"

    TURBO+=(
        "$worker.strategy=fsdp_turbo"
        "$worker.fsdp_config.freeze_ple_embeddings=True"
        "$turbo.distributed.fully_shard_parallel_size=$FSDP_SIZE"
        "$turbo.distributed.expert_parallel_size=$EP_SIZE"
        "+$turbo.distributed.fsdp_plan.apply_modules=$fsdp_modules"
        "+$turbo.distributed.fsdp_plan.hook_modules=['$layers']"
        "+$turbo.distributed.ep_plan.apply_modules=$expert_list"
        "+$turbo.distributed.ep_plan.dispatcher=all2all"
        "+$turbo.distributed.ep_plan.use_fused_ops=True"
        "+$turbo.distributed.ep_plan.apply_efsdp_modules=$expert_list"
        "+$turbo.memory.recompute=True"
        "+$turbo.memory.recompute_plan=['$layers','model.visual.blocks.{*}']"
        "+$turbo.model.use_fused_causal_conv1d=True"
        "+$turbo.model.use_fused_gdn=True"
        "+$turbo.model.model_name_or_path=qwen4_moe"
        "$worker.fsdp_config.offload_policy=True"
        "$worker.fsdp_config.param_offload=True"
        "$worker.entropy_from_logits_with_chunking=True"
        "$worker.use_torch_compile=False"
        "+$turbo.distributed.vocab_parallel_size=1"
    )
done

ACTOR=(
    actor_rollout_ref.actor.optim.lr=1e-6
    "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.output_dtype=null
    +actor_rollout_ref.actor.fsdp_config.router_replay.mode=R3
    "+actor_rollout_ref.actor.fsdp_config.turbo_config.rl_accelerate.router_replay_plan={apply_modules:['${layers}.mlp.gate'],num_experts:256}"
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    # The vLLM worker restores the frozen table from the indexed checkpoint on first sync.
    actor_rollout_ref.rollout.load_format=dummy
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$GEN_TP"
    "actor_rollout_ref.rollout.pipeline_model_parallel_size=$GEN_PP"
    "actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEM_UTIL"
    "actor_rollout_ref.rollout.n=$ROLLOUT_N"
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True
    "actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype=float32
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0'
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[4,8,12,16,24,32,48,56,64]'
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
)

TRAINER=(
    trainer.device=npu
    "trainer.logger=['console']"
    "trainer.project_name=$PROJECT_NAME"
    "trainer.experiment_name=$EXPERIMENT_NAME"
    "trainer.n_gpus_per_node=$NDEVICES_PER_NODE"
    "trainer.nnodes=$NNODES"
    trainer.balance_batch=False
    "trainer.val_before_train=$validate"
    "trainer.save_freq=$SAVE_FREQ"
    "trainer.test_freq=$test_freq"
    "trainer.total_training_steps=$TOTAL_TRAINING_STEPS"
    "trainer.default_local_dir=\"$CHECKPOINT_DIR\""
)

args=(
    "${ALGORITHM[@]}"
    "${DATA[@]}"
    "${MODEL[@]}"
    "${TURBO[@]}"
    "${ACTOR[@]}"
    "${REF[@]}"
    "${ROLLOUT[@]}"
    "${TRAINER[@]}"
    "${RUNTIME_ENV[@]}"
)
# Existing +env_vars overrides may now replace a launcher default.
for arg in "$@"; do
    if [[ $arg == +ray_kwargs.ray_init.runtime_env.env_vars.* ]]; then arg="+$arg"; fi
    args+=("$arg")
done
if (( dry_run )); then
    printf '%s\n' "${args[@]}"
    exit 0
fi
run_name="${EXPERIMENT_NAME}-$(date +%Y%m%d_%H%M%S)"
log_file="$LOG_DIR/$run_name.log"
echo "Qwen4 Turbo $target: FSDP=$FSDP_SIZE EP=$EP_SIZE frozen CPU n-grams, rollout TP=$GEN_TP"
echo "Python: $(command -v python3)"
echo "Log: $log_file"
python3 -m verl.trainer.main_ppo "${args[@]}" 2>&1 | tee "$log_file"
