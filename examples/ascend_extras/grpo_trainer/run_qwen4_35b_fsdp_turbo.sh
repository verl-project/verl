#!/usr/bin/env bash
# Qwen4-35B-A3B GRPO with FSDP-Turbo R3 on Ascend. Pass a3 or a5, then optional --dry-run.
# Tested on A5 with FSDPTurbo fa2310c4, vLLM ebf0f0c0, vLLM-Ascend 0ec97ef2 and Transformers 5.26.0.
# AscendC GDN needs fla_npu and the MindSpeed-OPS ad91dee6 Python sources on PYTHONPATH.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/../../.." && pwd)
cd "$root"
case "${1:-}" in
    a5)
        devices=8; tp=4; validate=True; test_freq=10
        MODEL_PATH=${MODEL_PATH:-/mnt/weight/Qwen4-35B-A3B}
        TRAIN_FILE=${TRAIN_FILE:-/inputs/geo3k/train.parquet}
        TEST_FILE=${TEST_FILE:-/inputs/geo3k/test.parquet}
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
export MODEL_PATH TRAIN_FILE TEST_FILE
export USE_HUB_KERNELS=0 PYTHONUNBUFFERED=1
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$root/.cache/torch_extensions_$target}
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-$devices}
NNODES=${NNODES:-1}
FSDP_SIZE=${FSDP_SIZE:-$NDEVICES_PER_NODE}
EP_SIZE=${EP_SIZE:-$NDEVICES_PER_NODE}
VP_SIZE=${VP_SIZE:-$NDEVICES_PER_NODE}
GEN_TP=${GEN_TP:-$tp}
GEN_PP=${GEN_PP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.5}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
ROLLOUT_N=${ROLLOUT_N:-5}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-10}
PROJECT_NAME=${PROJECT_NAME:-GRPO-Qwen4}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen4-fsdp-turbo-$target}
LOG_DIR=${LOG_DIR:-logs}


world_size=$((NNODES * NDEVICES_PER_NODE))
for size in "$GEN_TP" "$GEN_PP" "$FSDP_SIZE" "$EP_SIZE" "$VP_SIZE"; do
    if ! [[ "$size" =~ ^[1-9][0-9]*$ ]] || (( world_size % size != 0 )); then
        echo "Parallel size $size must be positive and divide world size $world_size" >&2
        exit 1
    fi
done
if (( VP_SIZE == 1 || world_size % (GEN_TP * GEN_PP) != 0 )); then
    echo "Use VP > 1 and rollout TP x PP dividing the world size" >&2
    exit 1
fi

if (( !dry_run )); then
    for path in "$MODEL_PATH/config.json" "$TRAIN_FILE" "$TEST_FILE"; do
        if [[ ! -f "$path" ]]; then echo "File not found: $path" >&2; exit 1; fi
    done
    mkdir -p "$TORCH_EXTENSIONS_DIR" "$LOG_DIR"
    python3 - "$MODEL_PATH/config.json" <<'CHECK'
import json
import sys
from importlib.util import find_spec

with open(sys.argv[1], encoding="utf-8") as f:
    model = json.load(f)
text = model["text_config"]
if model["model_type"] != "qwen4_moe" or not text.get("ple_layer_ids"):
    raise ValueError("Expected a Qwen4 MoE checkpoint with PLE")
for package in ("verl", "fsdp_turbo", "vllm", "vllm_ascend"):
    print(package, find_spec(package).origin)
CHECK
    hf_modules_cache=$(python3 -c 'from transformers.utils import HF_MODULES_CACHE; print(HF_MODULES_CACHE)')
    export PYTHONPATH="$PYTHONPATH:$hf_modules_cache"
fi

export HCCL_CONNECT_TIMEOUT=1500
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export CPU_AFFINITY_CONF=1
export VLLM_ASCEND_TASK_QUEUE_ENABLE=1
export TASK_QUEUE_ENABLE=2
export MULTI_STREAM_MEMORY_REUSE=1
export HCCL_OP_EXPANSION_MODE=AIV

layers='model.language_model.layers.{*}'
ple_exclusion="$layers.ple.ple_embedding.ngram_embedding"
expert_list="['${layers}.mlp.experts']"
fsdp_modules='{model.visual.blocks.\{*\}:{},model.visual.patch_embed:{},model.visual.pos_embed:{},model.language_model.embed_tokens:{},model.language_model.layers.\{*\}:{},lm_head:{}}'

model_args=(
    "actor_rollout_ref.model.path=$MODEL_PATH"
    # Set TRUST_REMOTE_CODE=True only after reviewing the checkpoint's Python code.
    "actor_rollout_ref.model.trust_remote_code=${TRUST_REMOTE_CODE:-False}"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa
    +actor_rollout_ref.model.override_config.head_dtype=float32
    +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype=float32
    actor_rollout_ref.model.use_fused_kernels=False
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.output_dtype=null
    actor_rollout_ref.actor.fsdp_config.qwen4_ple_sharded_load=True
    '+actor_rollout_ref.actor.fsdp_config.router_replay={_target_:verl.workers.config.EngineRouterReplayConfig,mode:R3}'
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True
)
if [[ $target == a5 ]]; then
    model_args+=(
        +actor_rollout_ref.model.override_config.text_config.gdn_implementation=ascendc
        +actor_rollout_ref.model.override_config.text_config.causal_conv1d_implementation=ascendc
    )
fi

turbo_args=()
for role in actor ref; do
    worker="actor_rollout_ref.$role"
    turbo="$worker.fsdp_config.turbo_config"

    turbo_args+=(
        "$worker.strategy=fsdp_turbo"
        "$turbo.distributed.fully_shard_parallel_size=$FSDP_SIZE"
        "$turbo.distributed.expert_parallel_size=$EP_SIZE"
        "$turbo.distributed.ulysses_parallel_size=1"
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
        "$worker.fsdp_config.reshard_after_forward=True"
        "$worker.fsdp_config.offload_policy=True"
        "$worker.fsdp_config.param_offload=True"
        "$worker.entropy_from_logits_with_chunking=True"
        "$worker.use_torch_compile=False"
        "+$turbo.distributed.vocab_parallel_size=$VP_SIZE"
        "+$turbo.distributed.vp_plan.apply_modules=['${layers}.ple.ple_embedding.ngram_embedding']"
        "+$turbo.distributed.fsdp_plan.ignored_modules=['$ple_exclusion']"
    )
done

run_name="${EXPERIMENT_NAME}-$(date +%Y%m%d_%H%M%S)"
log_file="$LOG_DIR/$run_name.log"

# PROFILE_STEP=5 bash run_qwen4_35b_fsdp_turbo.sh a3 enables the usual rollout-only NPU capture.
# Explicit Hydra overrides take precedence over these defaults.
profile_args=()
profile_step=${PROFILE_STEP:-}
profile_dir=${PROFILE_DIR:-}
rollout_profile=false
vllm_profile_key=actor_rollout_ref.rollout.engine_kwargs.vllm.profiler_config
for arg in "$@"; do
    case "$arg" in
        global_profiler.save_path=*) profile_dir=${arg#*=} ;;
        actor_rollout_ref.rollout.profiler.enable=*) rollout_profile=${arg#*=} ;;
    esac
done
if [[ -n "$profile_step" ]]; then
    if [[ ! "$profile_step" =~ ^[1-9][0-9]*$ ]]; then
        echo "PROFILE_STEP must be a positive integer" >&2
        exit 1
    fi
    profile_args+=(
        global_profiler.tool=npu
        "global_profiler.steps=[$profile_step]"
        actor_rollout_ref.actor.profiler.enable=False
        actor_rollout_ref.rollout.profiler.enable=True
        actor_rollout_ref.rollout.profiler.all_ranks=False
        'actor_rollout_ref.rollout.profiler.ranks=[0]'
        actor_rollout_ref.rollout.profiler.tool_config.npu.discrete=True
    )
fi
if [[ -n "$profile_step" || "$rollout_profile" =~ ^[Tt]rue$ ]]; then
    profile_dir=${profile_dir:-$script_dir/profiles/$run_name}
    profile_args+=("global_profiler.save_path=$profile_dir")
    if [[ " $* " != *"$vllm_profile_key="* ]]; then
        profile_args+=("+$vllm_profile_key={profiler:torch,torch_profiler_dir:$profile_dir,delay_iterations:128,max_iterations:10,ignore_frontend:true,torch_profiler_with_stack:false,torch_profiler_with_memory:false,torch_profiler_record_shapes:false}")
    fi
fi

args=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    "data.train_files=$TRAIN_FILE"
    "data.val_files=$TEST_FILE"
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.max_prompt_length=$MAX_PROMPT_LENGTH"
    "data.max_response_length=$MAX_RESPONSE_LENGTH"
    data.filter_overlong_prompts=True
    data.filter_overlong_prompts_workers=null
    data.truncation=error
    data.image_key=images
    data.shuffle=False
    "${model_args[@]}"
    "${turbo_args[@]}"
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.optimizer=AdamW
    "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$GEN_TP"
    "actor_rollout_ref.rollout.pipeline_model_parallel_size=$GEN_PP"
    "actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEM_UTIL"
    "actor_rollout_ref.rollout.n=$ROLLOUT_N"
    actor_rollout_ref.rollout.ignore_eos=False
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_batched_tokens=8192
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.enable_prefix_caching=True
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[4,8,12,16,24,32,48,56,64]'
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
    trainer.device=npu
    trainer.critic_warmup=0
    "trainer.logger=['console']"
    "trainer.project_name=$PROJECT_NAME"
    "trainer.experiment_name=$EXPERIMENT_NAME"
    "trainer.n_gpus_per_node=$NDEVICES_PER_NODE"
    "trainer.nnodes=$NNODES"
    trainer.balance_batch=False
    trainer.resume_mode=disable
    "trainer.val_before_train=$validate"
    trainer.save_freq=-1
    "trainer.test_freq=$test_freq"
    "trainer.total_training_steps=$TOTAL_TRAINING_STEPS"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR"
    "trainer.default_local_dir=$root/checkpoints/$EXPERIMENT_NAME"

    "actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))"
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0'
    '+ray_kwargs.ray_init.runtime_env.env_vars.USE_HUB_KERNELS="0"'
)
if (( ${#profile_args[@]} )); then args+=("${profile_args[@]}"); fi
args+=("$@")
if (( dry_run )); then
    printf '%s\n' "${args[@]}"
    exit 0
fi
echo "Qwen4 Hook R3 $target: FSDP=$FSDP_SIZE EP=$EP_SIZE VP=$VP_SIZE rollout TP=$GEN_TP"
echo "Log: $log_file"
python3 -m verl.trainer.main_ppo "${args[@]}" 2>&1 | tee "$log_file"
