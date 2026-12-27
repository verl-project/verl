#!/usr/bin/env bash
# GRPO + LoRA | DeepSeek-V4-Flash / V4.1-Flash | RL-Kernel engine | NVIDIA Hopper GPUs
# Guide: docs/advance/rl_kernel_zero_mismatch.md

set -xeuo pipefail

# ---- user-adjustable ----
MODEL_PATH=${MODEL_PATH:?checkpoint directory}
DATA=${DATA:?directory with train.parquet / test.parquet}
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}

train_batch_size=${TRAIN_BATCH_SIZE:-32}
rollout_n=${ROLLOUT_N:-8}
max_prompt_length=${MAX_PROMPT_LENGTH:-1024}
max_response_length=${MAX_RESPONSE_LENGTH:-2048}
ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU:-8192}

actor_lr=${ACTOR_LR:-1e-4}
lora_rank=${LORA_RANK:-16}
lora_alpha=${LORA_ALPHA:-32}

actor_ep=${ACTOR_EP:-8}
rollout_dp=${ROLLOUT_DP:-8}
rollout_gpu_mem_util=${ROLLOUT_GPU_MEM_UTIL:-}
graph=${GRAPH:-1}

total_training_steps=${TOTAL_TRAINING_STEPS:-100}
save_freq=${SAVE_FREQ:--1}
test_freq=${TEST_FREQ:--1}
logger=${LOGGER:-'["console","wandb"]'}

PROJECT_NAME=${PROJECT_NAME:-verl_grpo_lora_dapo_math}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-deepseek_v4_grpo_lora_rlkernel_$(date +%Y%m%d_%H%M)}
# ---- end user-adjustable ----

########################### derived defaults ###########################
if [ -n "${VERL_ROOT:-}" ]; then
    export PYTHONPATH="${VERL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
fi
max_model_len=$((max_prompt_length + max_response_length))

# The checkpoint's architecture picks the family: dsv4 (DeepSeek-V4) or dsv41 (DeepSeek-V4.1).
family=dsv4
grep -q DeepseekV41ForCausalLM "$MODEL_PATH/config.json" && family=dsv41
worker=rl_engine.integrations.$family.vllm_worker

# The RL-Kernel switch.
rlkernel_args=(
    "hydra.searchpath=[pkg://rl_engine.integrations.dsv4.verl_config]"
    model_engine=rlkernel
    actor_rollout_ref.model.external_lib=rl_engine.integrations.dsv4.verl_engine
    actor_rollout_ref.actor.rlkernel.lora_rank=$lora_rank
    actor_rollout_ref.actor.rlkernel.lora_alpha=$lora_alpha
    actor_rollout_ref.actor.rlkernel.expert_parallel_size=$actor_ep
    actor_rollout_ref.actor.rlkernel.activation_recompute=True
    actor_rollout_ref.rollout.load_format=auto
    actor_rollout_ref.rollout.calculate_log_probs=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.worker_cls=$worker.RlkWorker
    +actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls=$worker.RlkWorkerExtension
    +actor_rollout_ref.rollout.engine_kwargs.vllm.enable_flashinfer_autotune=False
)
export RL_KERNEL_DSV4_PERSIST_W8=0
if [ "${family}" = dsv41 ]; then
    export RL_KERNEL_DSV41_ROLLOUT=1 RL_KERNEL_DSV41_GRAPH=$graph
    enforce_eager=True
    rollout_gpu_mem_util=${rollout_gpu_mem_util:-0.55}
    rlkernel_args+=(
        actor_rollout_ref.rollout.enable_prefix_caching=False
        actor_rollout_ref.actor.rlkernel.max_model_len=$max_model_len
    )
else
    export RL_KERNEL_DSV4_ROLLOUT=1 RL_KERNEL_DSV4_LORA=$lora_rank,$lora_alpha
    export DS4_BI_TOPK_LIB=${DS4_BI_TOPK_LIB:?vLLM ds4_bi_topk library}
    export VLLM_BATCH_INVARIANT=1 VLLM_DS4_DECODE_KERNEL=sparse
    if [ "${graph}" = 1 ]; then enforce_eager=False; else enforce_eager=True; fi
    rollout_gpu_mem_util=${rollout_gpu_mem_util:-0.4}
    rlkernel_args+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=fp8)
fi
########################### end derived defaults ###########################

########################### launch ###########################
python3 -m verl.trainer.main_ppo \
    "${rlkernel_args[@]}" \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="$DATA/train.parquet" \
    data.val_files="$DATA/test.parquet" \
    data.prompt_key=prompt \
    data.train_batch_size=$train_batch_size \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.filter_overlong_prompts=False \
    data.truncation=left \
    data.trust_remote_code=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    +data.continuous_token.enable=True \
    +data.continuous_token.model_family=deepseek${family#ds} \
    reward.reward_manager.name=dapo \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.actor.optim.lr=$actor_lr \
    actor_rollout_ref.actor.optim.weight_decay=0 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$train_batch_size \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ppo_max_token_len_per_gpu \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$ppo_max_token_len_per_gpu \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.data_parallel_size=$rollout_dp \
    actor_rollout_ref.rollout.expert_parallel_size=$rollout_dp \
    actor_rollout_ref.rollout.gpu_memory_utilization=$rollout_gpu_mem_util \
    actor_rollout_ref.rollout.n=$rollout_n \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.max_model_len=$max_model_len \
    actor_rollout_ref.rollout.max_num_seqs=64 \
    actor_rollout_ref.rollout.enforce_eager=$enforce_eager \
    trainer.balance_batch=True \
    trainer.logger="$logger" \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node=$NGPUS_PER_NODE \
    trainer.nnodes=$NNODES \
    trainer.val_before_train=False \
    trainer.test_freq=$test_freq \
    trainer.save_freq=$save_freq \
    trainer.total_training_steps=$total_training_steps \
    trainer.total_epochs=1 \
    "$@"
