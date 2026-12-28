#!/usr/bin/env bash
# GRPO | Qwen3-30B-A3B (MoE) | DAPO-Math-17k | Megatron training | MXFP4 routed experts | AMD gfx950 (4 GPUs)
#
# MXFP4 quantization applies to the routed experts only. PRECISION:
#   bf16             BF16 baseline
#   mxfp4            W4A8 rollout
#   mxfp4_qat        W4A8 rollout and QAT
#   mxfp4_w4a16      W4A16 rollout
#   mxfp4_w4a16_qat  W4A16 rollout and QAT
#
# See docs/low_precision/mxfp4_qat.md for requirements and usage.

set -xeuo pipefail
export CUDA_DEVICE_MAX_CONNECTIONS=1

########################### user-adjustable ###########################
INFER_BACKEND=${INFER_BACKEND:-vllm}
PRECISION=${PRECISION:-mxfp4_qat}

MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-30B-A3B}
TRAIN_FILE=${TRAIN_FILE:-$HOME/data/dapo-math-17k/train.parquet}
# only read when TEST_FREQ > 0
VAL_FILE=${VAL_FILE:-$TRAIN_FILE}
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-4}

train_batch_size=${TRAIN_BATCH_SIZE:-64}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-32}
max_prompt_length=${MAX_PROMPT_LENGTH:-1024}
max_response_length=${MAX_RESPONSE_LENGTH:-8192}
max_token_len_per_gpu=${MAX_TOKEN_LEN_PER_GPU:-20480}
# token budget per GPU for the forward-only log-prob passes (old log-probs, reference); defaults to the training one
logprob_max_token_len_per_gpu=${LOGPROB_MAX_TOKEN_LEN_PER_GPU:-$max_token_len_per_gpu}
# data shuffle seed; set it to pair steps across runs (null: unseeded, as upstream)
seed=${SEED:-null}

actor_lr=${ACTOR_LR:-1e-6}
kl_loss_coef=${KL_LOSS_COEF:-0.001}
entropy_coeff=${ENTROPY_COEFF:-0}

# 4 GPUs: dense layers TP1 x DP4, experts EP4 x ETP1 (32 experts per GPU)
actor_tp=${ACTOR_TP:-1}
actor_pp=${ACTOR_PP:-1}
actor_ep=${ACTOR_EP:-4}
actor_etp=${ACTOR_ETP:-1}
# offload parameters and optimizer state while the rollout runs
offload=${OFFLOAD:-True}
# keep the optimizer on the CPU to avoid GPU OOM during actor updates
optimizer_cpu_offload=${OPTIMIZER_CPU_OFFLOAD:-True}
# activation recompute: selective (RECOMPUTE_MODULES only) | full (every layer, as upstream) | none
recompute=${RECOMPUTE:-selective}
recompute_modules=${RECOMPUTE_MODULES:-"[core_attn,moe_act]"}

rollout_tp=${ROLLOUT_TP:-1}
rollout_gpu_mem_util=${ROLLOUT_GPU_MEM_UTIL:-0.6}
# vLLM attention backend of the rollout; "auto" lets vLLM choose
rollout_attn_backend=${ROLLOUT_ATTN_BACKEND:-ROCM_AITER_UNIFIED_ATTN}
rollout_max_num_seqs=${ROLLOUT_MAX_NUM_SEQS:-256}
rollout_n=${ROLLOUT_N:-8}

total_epochs=${TOTAL_EPOCHS:-1}
total_training_steps=${TOTAL_TRAINING_STEPS:-null}
save_freq=${SAVE_FREQ:--1}
test_freq=${TEST_FREQ:--1}

project_name=${PROJECT_NAME:-verl_grpo_dapo_mxfp4}
experiment_name=${EXPERIMENT_NAME:-qwen3_30b_a3b_megatron_${INFER_BACKEND}_${PRECISION}_rocm}
########################### end user-adjustable ###########################

if [ "$(python3 -c 'import torch; print(int(torch.version.hip is not None))')" != 1 ]; then
    echo "This is the ROCm script; on NVIDIA GPUs use examples/mxfp4/run_qwen3_30b_a3b_megatron.sh" >&2
    exit 1
fi

########################### parameter arrays ###########################

TF=actor_rollout_ref.actor.megatron.override_transformer_config
REF_TF=actor_rollout_ref.ref.megatron.override_transformer_config
case "${PRECISION}" in
    mxfp4_qat)
        PRECISION_ARGS=(
            # W4A8 QAT: fake-quantize the expert weights to MXFP4 and their inputs to MXFP8, as in the rollout
            actor_rollout_ref.rollout.quantization.moe=MXFP4
            actor_rollout_ref.actor.megatron.qat.enable=True
            actor_rollout_ref.actor.megatron.qat.mode=mxfp4
        )
        ;;
    mxfp4_w4a16_qat)
        PRECISION_ARGS=(
            # W4A16 QAT: fake-quantize the expert weights only and keep their inputs in BF16, as in the rollout
            actor_rollout_ref.rollout.quantization.moe=MXFP4
            actor_rollout_ref.rollout.quantization.moe_activation=bf16
            actor_rollout_ref.actor.megatron.qat.enable=True
            actor_rollout_ref.actor.megatron.qat.mode=mxfp4_w4a16
        )
        ;;
    mxfp4)
        PRECISION_ARGS=(
            actor_rollout_ref.rollout.quantization.moe=MXFP4
        )
        ;;
    mxfp4_w4a16)
        PRECISION_ARGS=(
            actor_rollout_ref.rollout.quantization.moe=MXFP4
            actor_rollout_ref.rollout.quantization.moe_activation=bf16
        )
        ;;
    bf16)
        # run the BF16 expert GEMMs on Transformer Engine's CK grouped GEMM
        export NVTE_USE_CK_GROUPED_GEMM=1
        PRECISION_ARGS=()
        ;;
    *)
        echo "PRECISION must be mxfp4_qat, mxfp4_w4a16_qat, mxfp4, mxfp4_w4a16 or bf16, got '${PRECISION}'" >&2
        exit 1
        ;;
esac

if [ "${PRECISION}" != bf16 ]; then
    export VLLM_ROCM_USE_AITER=${VLLM_ROCM_USE_AITER:-1} VLLM_ROCM_USE_AITER_MOE=${VLLM_ROCM_USE_AITER_MOE:-1}
    # training stays in BF16: the experts' GEMMs on CK grouped GEMM, as in the bf16 arm
    export NVTE_USE_CK_GROUPED_GEMM=1
fi

case "${recompute}" in
    full)
        RECOMPUTE_ARGS=(
            ++${TF}.recompute_granularity=full
            ++${TF}.recompute_method=uniform
            ++${TF}.recompute_num_layers=1
        )
        ;;
    selective)
        RECOMPUTE_ARGS=(
            ++${TF}.recompute_granularity=selective
            "++${TF}.recompute_modules=${recompute_modules}"
        )
        ;;
    none)
        RECOMPUTE_ARGS=()
        ;;
    *)
        echo "RECOMPUTE must be full, selective or none, got '${recompute}'" >&2
        exit 1
        ;;
esac

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="$TRAIN_FILE"
    data.val_files="$VAL_FILE"
    data.train_batch_size=${train_batch_size}
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.filter_overlong_prompts=True
    data.truncation='error'
    data.seed=${seed}
)

MODEL=(
    actor_rollout_ref.model.path="$MODEL_PATH"
)

OPTIM=+actor_rollout_ref.actor.optim.override_optimizer_config
ACTOR=(
    actor_rollout_ref.actor.optim.lr=${actor_lr}
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${max_token_len_per_gpu}
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef}
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=${entropy_coeff}
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${actor_tp}
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=${actor_pp}
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=${actor_ep}
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=${actor_etp}
    actor_rollout_ref.actor.megatron.param_offload=${offload}
    actor_rollout_ref.actor.megatron.optimizer_offload=${offload}
    ${OPTIM}.optimizer_cpu_offload=${optimizer_cpu_offload}
    ${OPTIM}.overlap_cpu_optimizer_d2h_h2d=${optimizer_cpu_offload}
    ${OPTIM}.use_precision_aware_optimizer=${optimizer_cpu_offload}
    ${OPTIM}.optimizer_offload_fraction=1.0
    "${RECOMPUTE_ARGS[@]}"
    ++${TF}.moe_grouped_gemm=True
    ++${TF}.moe_token_dispatcher_type=alltoall
    ++${TF}.moe_router_dtype=fp32
    # Megatron asserts attention_backend agrees with the image's NVTE_FLASH_ATTN=0 / NVTE_FUSED_ATTN=1
    ++${TF}.attention_backend=fused
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${rollout_tp}
    actor_rollout_ref.rollout.gpu_memory_utilization=${rollout_gpu_mem_util}
    actor_rollout_ref.rollout.max_num_seqs=${rollout_max_num_seqs}
    actor_rollout_ref.rollout.n=${rollout_n}
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${logprob_max_token_len_per_gpu}
)
attn_key=actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend
# add the default unless the caller appends the key itself ("+key=..."): Hydra cannot append a key twice; plain and
# "++" overrides from the caller still apply on top of the default
add_attn_default=1
for arg in "$@"; do
    if [[ "${arg}" == "+${attn_key}="* ]]; then add_attn_default=0; fi
done
if [ "${rollout_attn_backend}" != auto ] && [ "${add_attn_default}" = 1 ]; then
    ROLLOUT+=(+${attn_key}=${rollout_attn_backend})
fi

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${logprob_max_token_len_per_gpu}
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=${actor_tp}
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=${actor_pp}
    actor_rollout_ref.ref.megatron.expert_model_parallel_size=${actor_ep}
    actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=${actor_etp}
    actor_rollout_ref.ref.megatron.param_offload=${offload}
    # Setting any ref override_transformer_config key replaces the dict the ref would otherwise inherit from the
    # actor (verl's megatron_ref.yaml), so the ref gets the actor's forward settings explicitly here; it runs in BF16
    # in every arm.
    ++${REF_TF}.moe_grouped_gemm=True
    ++${REF_TF}.moe_token_dispatcher_type=alltoall
    ++${REF_TF}.moe_router_dtype=fp32
    ++${REF_TF}.attention_backend=fused
)

TRAINER=(
    trainer.critic_warmup=0
    trainer.logger='["console","wandb"]'
    trainer.project_name=${project_name}
    trainer.experiment_name=${experiment_name}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.save_freq=${save_freq}
    trainer.test_freq=${test_freq}
    trainer.val_before_train=False
    trainer.total_epochs=${total_epochs}
    trainer.total_training_steps=${total_training_steps}
)

EXTRA=(
    model_engine=megatron
)

########################### launch ###########################
# system python of the ROCm image for the driver and every Ray worker
python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${TRAINER[@]}" \
    "${PRECISION_ARGS[@]}" \
    "${EXTRA[@]}" \
    ray_kwargs.ray_init.runtime_env.py_executable=null \
    "$@"
