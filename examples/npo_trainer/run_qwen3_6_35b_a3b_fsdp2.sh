#!/usr/bin/env bash
# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Nesterov Policy Optimization (NPO) | Qwen3.6-35B-A3B | DAPO-Math -> AIME 2024-2026
# V1 separate_async trainer (FSDP2) with standalone vLLM rollout nodes. Documentation: docs/algo/npo.md
#
# 1. Data and model (see docs/data/dapo_math_variants.md and docs/data/aime_variants.md):
#   hf download Qwen/Qwen3.6-35B-A3B --local-dir ${HOME}/models/Qwen3.6-35B-A3B
#   hf download Jiawei415/DPAO_filter train/dapo_filter.parquet --repo-type dataset \
#       --revision d4bb0f1f83c32cfa06424eee48bf0e4b90990ebd --local-dir ${HOME}/data/dapo_filter
#   python3 examples/data_preprocess/aime.py --output-dir ${HOME}/data/aime
#
# 2. Launch on the head node of a Ray cluster with TRAINER_NNODES + ROLLOUT_NNODES nodes of 8 GPUs
#    (model on storage shared by trainer and rollout nodes; data accessible to trainer nodes):
#   VERL_USE_UV=0 bash examples/npo_trainer/run_qwen3_6_35b_a3b_fsdp2.sh
#
# The asynchronous settings are verl's defaults for separate_async (docs/advance/v1_async_trainer.md).
# Runs with unquantized BF16 rollouts on upstream verl (for the paper's full baseline suite,
# simulated W4A16 rollout, and general-text perplexity monitor, see https://github.com/callsys/NPO/tree/verl-npo).

set -xeuo pipefail

# ---- user-adjustable ----
NPO_BETA=${NPO_BETA:-0.99}
NPO_ALPHA=${NPO_ALPHA:-0.9}

MODEL_PATH=${MODEL_PATH:-${HOME}/models/Qwen3.6-35B-A3B}
TRAIN_FILE=${TRAIN_FILE:-${HOME}/data/dapo_filter/train/dapo_filter.parquet}
VAL_FILE=${VAL_FILE:-${HOME}/data/aime/aime2024-2026.parquet}

TRAINER_NNODES=${TRAINER_NNODES:-2}
ROLLOUT_NNODES=${ROLLOUT_NNODES:-2}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
ACTOR_SP=${ACTOR_SP:-2}
ROLLOUT_TP=${ROLLOUT_TP:-2}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.75}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-8192}

# 16 prompts x 8 responses per optimizer step; the rollout servers get new weights every
# PARAMETER_SYNC_STEP optimizer steps (one "step" of the trainer). The run takes
# TOTAL_TRAINING_STEPS x PARAMETER_SYNC_STEP = 3200 optimizer steps.
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-16}
PARAMETER_SYNC_STEP=${PARAMETER_SYNC_STEP:-4}
ROLLOUT_N=${ROLLOUT_N:-8}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-800}
WATERMARK_BATCHES=${WATERMARK_BATCHES:-2}
MAX_OUTSTANDING_BATCHES=${MAX_OUTSTANDING_BATCHES:-4}
MAX_OFF_POLICY_THRESHOLD=${MAX_OFF_POLICY_THRESHOLD:-8}

MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-4096}
ENABLE_THINKING=${ENABLE_THINKING:-True}
ACTOR_LR=${ACTOR_LR:-2e-6}

TEST_FREQ=${TEST_FREQ:-40}
SAVE_FREQ=${SAVE_FREQ:--1}
VAL_N=${VAL_N:-8}
LOGGER=${LOGGER:-'["console","wandb"]'}
PROJECT_NAME=${PROJECT_NAME:-verl_npo_math}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_6_35b_a3b_npo}
SEED=${SEED:-42}
# ---- end user-adjustable ----

ALGO=(
    actor_rollout_ref.rollout.topk_log_probs=128
    algorithm.rollout_correction.bypass_mode=True
    actor_rollout_ref.actor.policy_loss.loss_mode=npo
    actor_rollout_ref.actor.policy_loss.npo_beta=${NPO_BETA}
    actor_rollout_ref.actor.policy_loss.npo_alpha=${NPO_ALPHA}
)

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.norm_adv_by_std_in_grpo=False
    algorithm.use_kl_in_reward=False
    data.train_files="${TRAIN_FILE}"
    data.val_files="${VAL_FILE}"
    data.train_batch_size=$((PPO_MINI_BATCH_SIZE * PARAMETER_SYNC_STEP))
    data.gen_batch_size=1
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.filter_overlong_prompts=True
    data.truncation=error
    data.seed=${SEED}
    +data.apply_chat_template_kwargs.enable_thinking=${ENABLE_THINKING}
    reward.preset=math_dapo
)

MODEL=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.use_fused_kernels=False
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR}
    actor_rollout_ref.actor.optim.weight_decay=0.01
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant
    actor_rollout_ref.actor.optim.clip_grad=1.0
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.shuffle=False
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.actor.loss_agg_mode=token-mean
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=${ACTOR_SP}
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.nnodes=${ROLLOUT_NNODES}
    actor_rollout_ref.rollout.n_gpus_per_node=${NGPUS_PER_NODE}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl
    actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.seed=${SEED}
    actor_rollout_ref.rollout.val_kwargs.n=${VAL_N}
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0
    actor_rollout_ref.rollout.val_kwargs.top_k=-1
)

TRAINER=(
    trainer.use_v1=True
    trainer.v1.trainer_mode=separate_async
    trainer.v1.separate_async.parameter_sync_step=${PARAMETER_SYNC_STEP}
    trainer.v1.separate_async.watermark_batches=${WATERMARK_BATCHES}
    trainer.v1.separate_async.max_outstanding_batches=${MAX_OUTSTANDING_BATCHES}
    trainer.v1.sampler.max_off_policy_threshold=${MAX_OFF_POLICY_THRESHOLD}
    trainer.v1.sampler.max_off_policy_strategy=drop
    transfer_queue.enable=True
    trainer.nnodes=${TRAINER_NNODES}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.logger="${LOGGER}"
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.val_before_train=True
    trainer.test_freq=${TEST_FREQ}
    trainer.save_freq=${SAVE_FREQ}
    trainer.resume_mode=disable
    trainer.total_epochs=10000
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS}
)

########################### launch ###########################
LAUNCH=(python3)
RAY=(ray_kwargs.ray_init.runtime_env.py_executable=null)
if [ "${VERL_USE_UV:-1}" != 0 ] && [ "${DEVICE:-gpu}" = gpu ]; then
    LAUNCH=(uv run --frozen --all-packages --extra vllm --extra fsdp --extra math python3)
    RAY=(ray_kwargs.ray_init.runtime_env.py_executable="uv -v run --frozen --all-packages --extra vllm --extra fsdp --extra math")
fi
if [ "${DRY_RUN:-0}" != 0 ]; then
    printf '%s\n' "${DATA[@]}" "${MODEL[@]}" "${ACTOR[@]}" "${ROLLOUT[@]}" "${TRAINER[@]}" "${ALGO[@]}" "${RAY[@]}" "$@"
    exit 0
fi
"${LAUNCH[@]}" -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "${ALGO[@]}" \
    "${RAY[@]}" \
    "$@"
