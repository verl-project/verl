#!/usr/bin/env bash
# SAPO | text | vLLM rollout | FSDP2 training | Ascend 910C single node (16 NPUs) | RLVR (GSM8K + MATH)
#
# Model: Qwen4-35B-A3B (MoE, ~35B total / ~3B active, 256 routed experts with 8 routed
#        + 1 shared active; 40 layers = 30 Gated DeltaNet + 10 Qwen Sparse Attention,
#        ~20.5B PLE parameters, 1M context; natively multimodal, reasoning_effort levels).
# Task: RLVR on GSM8K + MATH with rule-based verifiable rewards (text-only).
#
# Ascend NPU notes (Gated Delta Net / GDN linear attention):
#   The packed-sequence (THD) path is not available on NPU, therefore:
#     - micro-batch sizes are set explicitly per NPU
#     - Ulysses SP stays 1 (FSDP2 requires use_remove_padding=True for SP > 1)
#   MTP drafter is disabled for training (actor/rollout only use the main LM).
#   reasoning_effort defaults to "off" for GSM8K/MATH RLVR so the model produces
#   final answers within a 2048-token response budget (set REASONING_EFFORT=low/high
#   and a larger MAX_RESPONSE_LENGTH if you want thinking-mode RL).
#
# Single-node layout (16 NPUs):
#   - FSDP2 full_shard across all 16 NPUs (FSDP_SIZE=16, DP=16).
#   - vLLM rollout uses GEN_TP=8 (2 rollout replicas on 16 NPUs) to shard the
#     large MoE weights (incl. PLE table) across 8 NPUs per replica.
#   - FSDP2 param/optimizer/policy offload enabled to fit Qwen4-35B-A3B + vLLM on 16 NPUs.
#
#   Make sure the installed transformers / vLLM / vllm-ascend versions support
#   the Qwen4 architecture (qwen4_moe) before launching.

set -xeuo pipefail

# This script runs on Ascend NPU only.
python3 -c 'import torch_npu' 2>/dev/null || { echo "torch_npu not available. This script requires Ascend NPU." >&2; exit 1; }

ulimit -n 65535
ulimit -a

export RAY_DEDUP_LOGS=0
export HYDRA_FULL_ERROR=1
export TASK_QUEUE_ENABLE=1
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=5400
export HCCL_ASYNC_ERROR_HANDLING=0
export HCCL_BUFFSIZE=300
export CPU_AFFINITY_CONF=1
export VLLM_USE_V1=1
export VLLM_ASCEND_ENABLE_NZ=0
export PYTORCH_NPU_ALLOC_CONF=garbage_collection_threshold:0.8
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_MAX_CONNECTIONS=1

# ---- user-adjustable ----
TRAIN_DIR=${TRAIN_DIR:-/workspace/train/qwen4_35b_a3b_vllm_sapo_fsdp2_rlvr_gsm8k_$(date +%Y%m%d_%H%M)}
LOG_DIR="${LOG_DIR:-${TRAIN_DIR}/logs}"
CKPTS_DIR=${CKPTS_DIR:-"${TRAIN_DIR}/ckpts"}
ROLLOUTS_DIR=${ROLLOUTS_DIR:-"${TRAIN_DIR}/rollouts"}
mkdir -p "${CKPTS_DIR}" "${ROLLOUTS_DIR}" ${LOG_DIR}
LOG_FILE=${LOG_DIR}/train.log

RAY_DATA_HOME=${RAY_DATA_HOME:-"/verl"}
MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen4-35B-A3B"}

# Dataset paths (GSM8K + MATH, training + validation). Env-overridable.
GSM8K_TRAIN_FILE=${GSM8K_TRAIN_FILE:-$HOME/data/gsm8k/train.parquet}
GSM8K_TEST_FILE=${GSM8K_TEST_FILE:-$HOME/data/gsm8k/test.parquet}
MATH_TRAIN_FILE=${MATH_TRAIN_FILE:-$HOME/data/math/train.parquet}
MATH_TEST_FILE=${MATH_TEST_FILE:-$HOME/data/math/test.parquet}
train_files="['$GSM8K_TRAIN_FILE', '$MATH_TRAIN_FILE']"
val_files="['$GSM8K_TEST_FILE', '$MATH_TEST_FILE']"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REWARD_FILE=${REWARD_FILE:-"${SCRIPT_DIR}/placeholder_reward.py"}

# Ascend 910C single node: 16 NPUs
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-16}

# FSDP2 parallel config
GEN_TP=${GEN_TP:-8}                    # vLLM rollout tensor parallel size
SP=${SP:-1}                            # must stay 1 when use_remove_padding=False
FSDP_SIZE=${FSDP_SIZE:-16}             # full_shard across all 16 NPUs
ALL_OFFLOAD=${ALL_OFFLOAD:-True}
UPDATE_WEIGHTS_BUCKET_MEGABYTES=${UPDATE_WEIGHTS_BUCKET_MEGABYTES:-6144}

# SAPO hyper-parameters
tau_pos=${TAU_POS:-1.0}
tau_neg=${TAU_NEG:-1.05}
ACTOR_LR=${ACTOR_LR:-1e-6}
ENTROPY_COEFF=${ENTROPY_COEFF:-0}

# KL 控制
KL_COEF=${KL_COEF:-0.001}

# GSM8K + MATH RLVR batch/length configuration
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-16}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}
ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-8192}

# Rollout sampling
ROLLOUT_N=${ROLLOUT_N:-5}                        # GRPO group size per prompt
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.55}
VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-4096}  # >= MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH
ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}
REASONING_EFFORT=${REASONING_EFFORT:-off}       # off / low / high / xhigh

# Training control
TOTAL_EPOCHS=${TOTAL_EPOCHS:-20}
SAVE_FREQ=${SAVE_FREQ:-5}
TEST_FREQ=${TEST_FREQ:-5}

PROJECT_NAME=${PROJECT_NAME:-verl_rlvr_gsm8k_math}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen4_35b_a3b_vllm_sapo_fsdp2_$(date +%Y%m%d_%H%M)}

use_dynamic_bsz=${USE_DYNAMIC_BSZ:-True}
use_remove_padding=${USE_REMOVE_PADDING:-True}
# ---- end user-adjustable ----

########################### parameter arrays ###########################

ALGO=(
    algorithm.adv_estimator=grpo
    # KL 控制: fixed KL penalty in reward against the reference policy
    algorithm.use_kl_in_reward=True
    algorithm.kl_ctrl.kl_coef=${KL_COEF}
    algorithm.kl_ctrl.type=fixed
)

DATA=(
    data.train_files="$train_files"
    data.val_files="$val_files"
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.filter_overlong_prompts=True
    data.truncation='error'
    +data.apply_chat_template_kwargs.reasoning_effort=${REASONING_EFFORT}
)

MODEL=(
    actor_rollout_ref.model.path="$MODEL_PATH"
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=${use_remove_padding}
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.mtp.enable=False
)

ACTOR=(
    actor_rollout_ref.actor.policy_loss.loss_mode=sapo
    actor_rollout_ref.actor.tau_pos=${tau_pos}
    actor_rollout_ref.actor.tau_neg=${tau_neg}
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR}
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU}
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz}
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=${ENTROPY_COEFF}
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.fsdp_config.fsdp_size=${FSDP_SIZE}
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True
    actor_rollout_ref.actor.fsdp_config.param_offload=${ALL_OFFLOAD}
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${ALL_OFFLOAD}
    actor_rollout_ref.actor.fsdp_config.offload_policy=${ALL_OFFLOAD}
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=${SP}
    actor_rollout_ref.actor.checkpoint.strict=False
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.max_model_len=${VLLM_MAX_MODEL_LEN}
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS}
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=${UPDATE_WEIGHTS_BUCKET_MEGABYTES}
)

REF=(
    actor_rollout_ref.ref.strategy=fsdp2
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.ref.use_torch_compile=False
    actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
    actor_rollout_ref.ref.fsdp_config.fsdp_size=${FSDP_SIZE}
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.ref.fsdp_config.param_offload=${ALL_OFFLOAD}
    actor_rollout_ref.ref.fsdp_config.offload_policy=${ALL_OFFLOAD}
    actor_rollout_ref.ref.fsdp_config.ulysses_sequence_parallel_size=${SP}
)

# ---- RLVR 规则奖励配置 ----
REWARD=(
    reward.custom_reward_function.path="${REWARD_FILE}"
    reward.custom_reward_function.name=compute_score
    custom_reward_function.path="${REWARD_FILE}"
    custom_reward_function.name=compute_score
)

TRAINER=(
    trainer.balance_batch=True
    trainer.critic_warmup=0
    trainer.logger='["console"]'
    trainer.project_name=${PROJECT_NAME}
    trainer.experiment_name=${EXPERIMENT_NAME}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.val_before_train=False
    trainer.save_freq=${SAVE_FREQ}
    trainer.test_freq=${TEST_FREQ}
    trainer.total_epochs=${TOTAL_EPOCHS}
    trainer.default_local_dir="${CKPTS_DIR}"
    trainer.rollout_data_dir="${ROLLOUTS_DIR}"
    trainer.device=npu
)

EXTRA=(
    actor_rollout_ref.nccl_timeout=10800
)

########################### launch ###########################
echo "=============================="
echo "Launching RLVR SAPO training on Ascend 910C: $NNODES node x $NGPUS_PER_NODE NPUs = $((NNODES * NGPUS_PER_NODE)) NPUs"
echo "  Model: $MODEL_PATH"
echo "  Dataset: GSM8K + MATH (train: [$GSM8K_TRAIN_FILE, $MATH_TRAIN_FILE])"
echo "  Reward: $REWARD_FILE (compute_score)"
echo "  FSDP2: fsdp_size=$FSDP_SIZE, SP=$SP, GEN_TP=$GEN_TP (vLLM TP)"
echo "  use_remove_padding=$use_remove_padding, use_dynamic_bsz=$use_dynamic_bsz"
echo "  train_batch_size=$TRAIN_BATCH_SIZE, ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE, rollout_n=$ROLLOUT_N"
echo "  max_prompt_length=$MAX_PROMPT_LENGTH, max_response_length=$MAX_RESPONSE_LENGTH"
echo "  KL control: use_kl_in_reward=True, type=fixed, kl_coef=$KL_COEF"
echo "  LOG_FILE=$LOG_FILE"
echo "=============================="

PYTHONUNBUFFERED=1 nohup python3 -m verl.trainer.main_ppo \
    "${ALGO[@]}" \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${REWARD[@]}" \
    "${TRAINER[@]}" \
    "${EXTRA[@]}" \
    "$@" \
    > "${LOG_FILE}" 2>&1 &
