#!/usr/bin/env bash
set -euo pipefail

# Qwen4-35B-A3B GRPO with FSDP-Turbo, frozen Host VP tables and R3.
# Run from the verl root after setting up Python, CANN and the custom operators.
# On hosts with multiple NUMA nodes, try this if actor update times vary widely.
# numactl --interleave=all bash examples/ascend_extras/grpo_trainer/run_qwen4_35b_fsdp_turbo.sh

########################### Environment ###########################

# Ray workers can exhaust the default 1024 file descriptors on an 8-NPU node.
nofile=$(ulimit -Sn)
if [[ $nofile != unlimited ]] && (( nofile < 65536 )); then
    ulimit -Sn 65536 2>/dev/null || ulimit -n 65536
fi

export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1500}
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}
export VLLM_ASCEND_TASK_QUEUE_ENABLE=${VLLM_ASCEND_TASK_QUEUE_ENABLE:-1}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}
export MULTI_STREAM_MEMORY_REUSE=${MULTI_STREAM_MEMORY_REUSE:-1}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export TORCH_NPU_DEVICE_CAPABILITY=${TORCH_NPU_DEVICE_CAPABILITY:-8.0}
export USE_HUB_KERNELS=${USE_HUB_KERNELS:-0}

hf_modules_cache=$(python3 -c 'from transformers.utils import HF_MODULES_CACHE; print(HF_MODULES_CACHE)')
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$hf_modules_cache"

########################### Quick Config ###########################

# Node Info
NNODES=${NNODES:-1}
NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-8}

# ---- user-adjustable ----

RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
HF_MODEL_PATH=${HF_MODEL_PATH:-"${RAY_DATA_HOME}/models/Qwen4-35B-A3B"}
train_path=${train_path:-"${RAY_DATA_HOME}/datasets/geo3k/train.parquet"}
test_path=${test_path:-"${RAY_DATA_HOME}/datasets/geo3k/test.parquet"}

# Training and rollout parallelism
FSDP=${FSDP:-$NDEVICES_PER_NODE}
EP=${EP:-$NDEVICES_PER_NODE}
VP=${VP:-$NDEVICES_PER_NODE}
GEN_TP=${GEN_TP:-4}
GEN_PP=${GEN_PP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.5}

# This example permits custom Python code from the checkpoint. Use reviewed checkpoints only.
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-True}

# Batch sizes and sequence lengths
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
ROLLOUT_N=${ROLLOUT_N:-5}

# Training schedule and outputs
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-10}
SAVE_FREQ=${SAVE_FREQ:-10}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-True}
TEST_FREQ=${TEST_FREQ:-10}
PROJECT_NAME=${PROJECT_NAME:-GRPO-Qwen4}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen4-frozen-host-vp-r3}
LOG_DIR=${LOG_DIR:-logs}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-$PWD/checkpoints/$EXPERIMENT_NAME}

# ---- end user-adjustable ----

for key in NNODES NDEVICES_PER_NODE FSDP EP VP GEN_TP GEN_PP; do
    [[ ${!key} =~ ^[1-9][0-9]*$ ]] || { echo "$key must be a positive integer" >&2; exit 2; }
done
world_size=$((NNODES * NDEVICES_PER_NODE))
if (( world_size % FSDP || world_size % EP || world_size % VP || world_size % (GEN_TP * GEN_PP) )); then
    echo "FSDP, EP, Host VP and rollout TP x PP must each divide world size $world_size" >&2
    exit 2
fi

########################### Parameter Arrays ###########################

DATA=(
    "data.train_files=\"$train_path\""
    "data.val_files=\"$test_path\""
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.max_prompt_length=$MAX_PROMPT_LENGTH"
    "data.max_response_length=$MAX_RESPONSE_LENGTH"
    data.filter_overlong_prompts=True
    data.filter_overlong_prompts_workers=null
    data.shuffle=False
)

MODEL=(
    "actor_rollout_ref.model.path=\"$HF_MODEL_PATH\""
    "actor_rollout_ref.model.trust_remote_code=$TRUST_REMOTE_CODE"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa
    +actor_rollout_ref.model.override_config.head_dtype=float32
    actor_rollout_ref.model.use_fused_kernels=False
    "+actor_rollout_ref.model.override_config.text_config.gdn_implementation=${GDN_IMPLEMENTATION:-ascendc}"
    "+actor_rollout_ref.model.override_config.text_config.causal_conv1d_implementation=${CAUSAL_CONV1D_IMPLEMENTATION:-ascendc}"
)

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
)

layers='model.language_model.layers.{*}'
expert_list="['${layers}.mlp.experts']"
fsdp_modules='{model.visual.blocks.\{*\}:{},model.visual.patch_embed:{},model.visual.pos_embed:{},model.language_model.embed_tokens:{},model.language_model.layers.\{*\}:{},lm_head:{}}'

# Shared FSDP-Turbo settings for the actor and reference model.
TURBO=()
for role in actor ref; do
    worker="actor_rollout_ref.$role"
    turbo="$worker.fsdp_config.turbo_config"

    TURBO+=(
        "$worker.strategy=fsdp_turbo"
        "$turbo.distributed.fully_shard_parallel_size=$FSDP"
        "$turbo.distributed.expert_parallel_size=$EP"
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
        "+$turbo.distributed.vocab_parallel_size=$VP"
        "+$turbo.distributed.vocab_fully_shard_parallel_size=1"
        "+$turbo.distributed.vp_plan.apply_modules=['${layers}.ple.ple_embedding.ngram_embedding']"
        "+$turbo.distributed.vp_plan.host_by_cpu=True"
        "+$turbo.distributed.vp_plan.freeze=True"
        "+$turbo.distributed.vp_plan.prefetch=True"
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

    # Only the actor replays expert IDs returned by vLLM.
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
    "trainer.val_before_train=$VAL_BEFORE_TRAIN"
    "trainer.save_freq=$SAVE_FREQ"
    "trainer.test_freq=$TEST_FREQ"
    "trainer.total_training_steps=$TOTAL_TRAINING_STEPS"
    "trainer.default_local_dir=\"$CHECKPOINT_DIR\""
)

########################### Launch ###########################

for path in "$HF_MODEL_PATH/model.safetensors.index.json" "$HF_MODEL_PATH/config.json" "$train_path" "$test_path"; do
    if [[ ! -f "$path" ]]; then echo "File not found: $path" >&2; exit 1; fi
done
mkdir -p "$LOG_DIR"

run_name="${EXPERIMENT_NAME}-$(date +%Y%m%d_%H%M%S)"
log_file="$LOG_DIR/$run_name.log"
echo "Log: $log_file"

python3 -m verl.trainer.main_ppo \
    "${ALGORITHM[@]}" \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${TURBO[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "$@" 2>&1 | tee "$log_file"
