#!/usr/bin/env bash
# Qwen3.5-9B GRPO on eight Ascend NPUs with SGLang and GSM8K.
set -euo pipefail

strategy=${STRATEGY:-fsdp2}
model_path=${MODEL_PATH:-$HOME/models/Qwen/Qwen3.5-9B}
train_file=${TRAIN_FILE:-$HOME/data/gsm8k/train.parquet}
test_file=${TEST_FILE:-$HOME/data/gsm8k/test.parquet}

export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1500}
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}
# Ascend's Gated DeltaNet kernel requires matching chunk and recurrent state dtypes.
export SGLANG_MAMBA_SSM_DTYPE=${SGLANG_MAMBA_SSM_DTYPE:-bfloat16}

case "$strategy" in
    fsdp2)
        engine=(
            actor_rollout_ref.actor.strategy=fsdp2
            actor_rollout_ref.actor.fsdp_config.param_offload=True
            actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
            actor_rollout_ref.ref.fsdp_config.param_offload=True
        )
        ;;
    megatron)
        engine=(
            model_engine=megatron
            actor_rollout_ref.actor.megatron.tensor_model_parallel_size=2
            # The Ascend GDN kernel supports the packed sequences used by verl.
            +actor_rollout_ref.actor.megatron.override_transformer_config.use_ascend_gdn=True
            actor_rollout_ref.actor.megatron.param_offload=True
            actor_rollout_ref.actor.megatron.optimizer_offload=True
        )
        ;;
    *) echo "STRATEGY must be fsdp2 or megatron" >&2; exit 2 ;;
esac

exec python3 -m verl.trainer.main_ppo \
    "${engine[@]}" \
    algorithm.adv_estimator=grpo \
    data.train_files="$train_file" data.val_files="$test_file" \
    data.train_batch_size=16 data.max_prompt_length=1024 data.max_response_length=2048 \
    data.filter_overlong_prompts=True data.truncation=error \
    actor_rollout_ref.model.path="$model_path" actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=False actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=sglang actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 actor_rollout_ref.rollout.load_format=safetensors \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.device=npu \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=ascend \
    trainer.device=npu trainer.nnodes=1 trainer.n_gpus_per_node=8 \
    trainer.project_name=verl_grpo_gsm8k trainer.experiment_name="qwen3_5_9b_${strategy}_sglang" \
    trainer.logger='["console"]' trainer.val_before_train=False \
    trainer.save_freq=-1 trainer.test_freq=-1 trainer.total_training_steps=15 \
    "$@"
