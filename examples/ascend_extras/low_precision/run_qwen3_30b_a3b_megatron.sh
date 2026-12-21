#!/usr/bin/env bash
# GRPO | Qwen3-30B-A3B | DAPO-Math-17k | Megatron and vLLM-Ascend | Ascend A5
# Run from the repository root in an Ascend environment with CANN, Megatron, MindSpeed and vLLM-Ascend.
# Use the default fused training backend and replay vLLM expert routes on the actor (R3).
# PRECISION=mxfp8 uses the MXFP8 actor recipe and compressed-tensors rollout.
# MXFP8 weight export uses CANN with scale_alg=0. Override either option on the command line.
#   actor_rollout_ref.rollout.quantization.kernel_options.scale_alg=1
#   actor_rollout_ref.rollout.quantization.kernel_options.impl_backend=tilelang
# PRECISION=bf16 uses the same starting checkpoint and runs both stages in BF16.
# Run a two-step check with
#   PRECISION=mxfp8 TOTAL_TRAINING_STEPS=2 bash examples/ascend_extras/low_precision/run_qwen3_30b_a3b_megatron.sh

set -xeuo pipefail

########################### user-adjustable ###########################
PRECISION=${PRECISION:-mxfp8}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-30B-A3B}
TRAIN_FILE=${TRAIN_FILE:-$HOME/data/dapo-math-17k/train.parquet}
VAL_FILE=${VAL_FILE:-$TRAIN_FILE}
NNODES=${NNODES:-1}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-80}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-20}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-12288}
MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU:-16384}

ACTOR_LR=${ACTOR_LR:-1e-6}
ACTOR_TP=${ACTOR_TP:-2}
ACTOR_PP=${ACTOR_PP:-1}
ACTOR_EP=${ACTOR_EP:-8}
OFFLOAD=${OFFLOAD:-True}

ROLLOUT_TP=${ROLLOUT_TP:-2}
ROLLOUT_N=${ROLLOUT_N:-8}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.84}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-256}

TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-null}
SAVE_FREQ=${SAVE_FREQ:--1}
TEST_FREQ=${TEST_FREQ:--1}
PROJECT_NAME=${PROJECT_NAME:-verl_grpo_dapo_mxfp8}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_30b_a3b_megatron_vllm_${PRECISION}}
########################### end user-adjustable ###########################

export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
# Use separate task queues for the Megatron actor and graph-mode rollout.
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}
export VLLM_ASCEND_TASK_QUEUE_ENABLE=${VLLM_ASCEND_TASK_QUEUE_ENABLE:-1}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-max_split_size_mb:128}

########################### parameter arrays ###########################

TF=actor_rollout_ref.actor.megatron.override_transformer_config
case "${PRECISION}" in
    mxfp8)
        PRECISION_ARGS=(
            "++${TF}.fp8=e4m3"
            "++${TF}.fp8_recipe=mxfp8"
            actor_rollout_ref.rollout.quantization.linear=mxfp8
            actor_rollout_ref.rollout.quantization.moe=mxfp8
            actor_rollout_ref.rollout.quantization.kernel_options.impl_backend=cann
            actor_rollout_ref.rollout.quantization.kernel_options.scale_alg=0
        )
        ;;
    bf16)
        PRECISION_ARGS=()
        ;;
    *)
        echo "PRECISION must be mxfp8 or bf16, got '${PRECISION}'" >&2
        exit 1
        ;;
esac

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="${TRAIN_FILE}"
    data.val_files="${VAL_FILE}"
    data.train_batch_size="${TRAIN_BATCH_SIZE}"
    data.max_prompt_length="${MAX_PROMPT_LENGTH}"
    data.max_response_length="${MAX_RESPONSE_LENGTH}"
    data.filter_overlong_prompts=False
    data.truncation=left
    data.shuffle=False
    ++data.apply_chat_template_kwargs.enable_thinking=True
)

ACTOR=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.actor.optim.lr="${ACTOR_LR}"
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}"
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size="${ACTOR_TP}"
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size="${ACTOR_PP}"
    actor_rollout_ref.actor.megatron.expert_model_parallel_size="${ACTOR_EP}"
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1
    actor_rollout_ref.actor.megatron.param_offload="${OFFLOAD}"
    actor_rollout_ref.actor.megatron.optimizer_offload="${OFFLOAD}"
    actor_rollout_ref.actor.megatron.router_replay.mode=R3
    "++${TF}.transformer_impl=transformer_engine"
    "++${TF}.recompute_granularity=full"
    "++${TF}.recompute_method=uniform"
    "++${TF}.recompute_num_layers=1"
    "++${TF}.recompute_modules=[]"
    "++${TF}.moe_grouped_gemm=True"
    "++${TF}.moe_token_dispatcher_type=alltoall"
    "++${TF}.moe_router_dtype=fp32"
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}"
    # Keep full-token routing visible to the V2 R3 capturer on Ascend.
    actor_rollout_ref.rollout.expert_parallel_size=1
    actor_rollout_ref.rollout.n="${ROLLOUT_N}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL}"
    actor_rollout_ref.rollout.max_num_seqs="${ROLLOUT_MAX_NUM_SEQS}"
    actor_rollout_ref.rollout.max_model_len="$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))"
    actor_rollout_ref.rollout.max_num_batched_tokens=16384
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=24576
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
)

REF=(
    actor_rollout_ref.ref.use_torch_compile=False
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=18432
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size="${ACTOR_TP}"
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size="${ACTOR_PP}"
    actor_rollout_ref.ref.megatron.expert_model_parallel_size="${ACTOR_EP}"
    actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=1
    actor_rollout_ref.ref.megatron.param_offload=False
)

TRAINER=(
    trainer.device=npu
    'trainer.logger=[console]'
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.nnodes="${NNODES}"
    trainer.n_gpus_per_node="${NPUS_PER_NODE}"
    trainer.total_epochs="${TOTAL_EPOCHS}"
    trainer.total_training_steps="${TOTAL_TRAINING_STEPS}"
    trainer.save_freq="${SAVE_FREQ}"
    trainer.test_freq="${TEST_FREQ}"
    trainer.val_before_train=False
    trainer.resume_mode=disable
)

RAY=(
    # vLLM-Ascend captures expert indices for R3 on Model Runner V2.
    '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_V2_MODEL_RUNNER="1"'
    "++ray_kwargs.ray_init.runtime_env.env_vars.TASK_QUEUE_ENABLE=\"${TASK_QUEUE_ENABLE}\""
    "++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ASCEND_TASK_QUEUE_ENABLE=\"${VLLM_ASCEND_TASK_QUEUE_ENABLE}\""
)

########################### launch ###########################
python3 -m verl.trainer.main_ppo model_engine=megatron \
    "${DATA[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${TRAINER[@]}" \
    "${PRECISION_ARGS[@]}" \
    "${RAY[@]}" \
    "$@"
