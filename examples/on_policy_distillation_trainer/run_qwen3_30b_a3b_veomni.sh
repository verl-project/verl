#!/usr/bin/env bash
# Single-node R3 + top-k OPD | vLLM student and teacher | VeOmni (FSDP2)
# Point AUX_MOONCAKE_CONFIG at a running standalone store's JSON. See README.md.
set -euo pipefail

# ---- user-adjustable ----
STUDENT_MODEL=${STUDENT_MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}
TEACHER_MODEL=${TEACHER_MODEL:-Qwen/Qwen3-32B}
DATA_DIR=${DATA_DIR:-$HOME/data/gsm8k}
AUX_MOONCAKE_CONFIG=${AUX_MOONCAKE_CONFIG:-${MOONCAKE_CONFIG_PATH:-}}

# Three disjoint GPU pools, with one tensor-parallel replica per vLLM pool.
ACTOR_GPUS=${ACTOR_GPUS:-4}
ROLLOUT_TP=${ROLLOUT_TP:-2}
TEACHER_TP=${TEACHER_TP:-2}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.6}
OPTIM_STATE_OFFLOAD=${OPTIM_STATE_OFFLOAD:-cpu}

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-$ACTOR_GPUS}
ROLLOUT_N=${ROLLOUT_N:-2}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-512}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-256}
DISTILLATION_TOPK=${DISTILLATION_TOPK:-16}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-3}
# ---- end user-adjustable ----

if [[ -z "$AUX_MOONCAKE_CONFIG" ]]; then
    echo "Set AUX_MOONCAKE_CONFIG or MOONCAKE_CONFIG_PATH to the standalone Mooncake JSON file." >&2
    exit 2
fi
if [[ ! -f "$AUX_MOONCAKE_CONFIG" || ! -r "$AUX_MOONCAKE_CONFIG" ]]; then
    echo "Cannot read Mooncake config: $AUX_MOONCAKE_CONFIG" >&2
    exit 2
fi
# Ray workers may have a different working directory.
store_config=$(realpath -- "$AUX_MOONCAKE_CONFIG")

# The teacher scores the complete student sequence and generates one more token.
max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1))

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    "data.train_files=$DATA_DIR/train.parquet"
    "data.val_files=$DATA_DIR/test.parquet"
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.max_prompt_length=$MAX_PROMPT_LENGTH"
    "data.max_response_length=$MAX_RESPONSE_LENGTH"
    data.filter_overlong_prompts=True
    data.shuffle=False
)

ACTOR=(
    model_engine=veomni
    "actor_rollout_ref.model.path=$STUDENT_MODEL"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.use_fused_kernels=False
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.optim.lr=1e-6
    "actor_rollout_ref.actor.optim.state_offload=$OPTIM_STATE_OFFLOAD"
    "actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_BATCH_SIZE"
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=2048
    actor_rollout_ref.actor.veomni.broadcast_model_weights_from_rank0=True
    actor_rollout_ref.actor.veomni.router_replay.mode=R3
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.nnodes=1
    "actor_rollout_ref.rollout.n_gpus_per_node=$ROLLOUT_TP"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP"
    "actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEMORY_UTILIZATION"
    "actor_rollout_ref.rollout.n=$ROLLOUT_N"
    "actor_rollout_ref.rollout.max_model_len=$max_model_len"
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl
    actor_rollout_ref.rollout.enforce_eager=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.moe_backend=triton
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True
    actor_rollout_ref.rollout.enable_prefix_caching=True
    actor_rollout_ref.rollout.external_kv_cache_invalidation=salt
    actor_rollout_ref.rollout.agent.num_workers=2
)

DISTILLATION=(
    distillation.enabled=True
    distillation.nnodes=1
    "distillation.n_gpus_per_node=$TEACHER_TP"
    "distillation.teacher_models.teacher_model.model_path=$TEACHER_MODEL"
    distillation.teacher_models.teacher_model.inference.name=vllm
    "distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=$TEACHER_TP"
    "distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=$GPU_MEMORY_UTILIZATION"
    "distillation.teacher_models.teacher_model.inference.max_model_len=$max_model_len"
    distillation.teacher_models.teacher_model.inference.enable_prefix_caching=True
    distillation.distillation_loss.loss_mode=forward_kl_topk_tail
    "distillation.distillation_loss.topk=$DISTILLATION_TOPK"
    distillation.distillation_loss.use_task_rewards=True
    distillation.distillation_loss.use_policy_gradient=False
)

# Keep ordinary fields in SimpleStorage. verl configures both vLLM writers
# and the TransferQueue reader from the same auxiliary store settings.
AUX_REF=(
    transfer_queue.enable=True
    transfer_queue.backend.SimpleStorage.num_data_storage_units=2
    transfer_queue.aux_output.enable_routed_experts_aux_refs=True
    transfer_queue.aux_output.enable_teacher_topk_aux_refs=True
    transfer_queue.aux_output.object_store=mooncake
    "+transfer_queue.aux_output.extra_config.config_path='$store_config'"
    +transfer_queue.aux_output.extra_config.hard_pin=True
)

TRAINER=(
    trainer.v1.trainer_mode=separate_async
    trainer.v1.separate_async.watermark_batches=2
    trainer.v1.separate_async.max_outstanding_batches=3
    trainer.v1.separate_async.parameter_sync_step=1
    trainer.nnodes=1
    "trainer.n_gpus_per_node=$ACTOR_GPUS"
    "trainer.total_training_steps=$TOTAL_TRAINING_STEPS"
    trainer.val_before_train=False
    trainer.test_freq=-1
    trainer.save_freq=-1
    trainer.resume_mode=disable
    'trainer.logger=[console]'
    trainer.project_name=verl_distill_gsm8k
    trainer.experiment_name=qwen3_moe_r3_opd_aux_ref
)

# Keep Ray workers in the same environment as the AuxOutput-enabled driver.
python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" "${ACTOR[@]}" "${ROLLOUT[@]}" \
    "${DISTILLATION[@]}" "${AUX_REF[@]}" "${TRAINER[@]}" \
    ray_kwargs.ray_init.runtime_env.py_executable=null \
    "$@"
