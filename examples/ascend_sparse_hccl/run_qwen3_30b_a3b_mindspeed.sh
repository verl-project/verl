#!/usr/bin/env bash
set -eo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u

run_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
verl_root="$(cd "${run_dir}/../.." && pwd)"
work_dir=${RUN_WORK_DIR:-/tmp/verl-sparse-hccl}
backend=${CHECKPOINT_BACKEND:-vllm_sparse_hccl}
runtime="${RUN_RUNTIME:-${work_dir}/${backend}}"
ray_dir="${work_dir}/.r"
vllm_root=${VLLM_ROOT:-/vllm}
ascend_root=${VLLM_ASCEND_ROOT:-/vllm-ascend}
# Dedicated rollout cards have room for the decode KV pool during sparse updates.
# Set FREE_CACHE_ENGINE=True to release it during synchronization.
backend_args=(
    "actor_rollout_ref.rollout.checkpoint_engine.backend=${backend}"
    "actor_rollout_ref.rollout.free_cache_engine=${FREE_CACHE_ENGINE:-False}"
)
case "$backend" in
    vllm_sparse_hccl)
        sparse_kwargs=actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.vllm_sparse_hccl
        backend_args+=(
            "+${sparse_kwargs}.skip_seed=${SPARSE_HCCL_SKIP_SEED:-True}"
            "+${sparse_kwargs}.batch_gather=16"
        )
        ;;
    nccl)
        # veRL registers HCCLCheckpointEngine under nccl on Ascend.
        ;;
    *)
        echo "Unsupported Ascend comparison backend: ${backend}" >&2
        exit 2
        ;;
esac
mkdir -p "${runtime}"/{cache,ascend_logs,checkpoints,gsm8k} "${runtime}/.t" "${ray_dir}"
export PYTHONPATH="${verl_root}:${ascend_root}:${vllm_root}:/MindSpeed:/Megatron-LM${PYTHONPATH:+:${PYTHONPATH}}"
export DEVICE=npu VERL_USE_UV=0 ACTOR_STRATEGY=megatron
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="${runtime}/.t" XDG_CACHE_HOME="${runtime}/cache"
export HF_HOME="${runtime}/cache/huggingface" TRITON_CACHE_DIR="${runtime}/cache/triton"
export RAY_ADDRESS=local RAY_TMPDIR="${ray_dir}" ASCEND_PROCESS_LOG_PATH="${runtime}/ascend_logs"
export MODEL_ID=Qwen/Qwen3-30B-A3B MODEL_PATH=${MODEL_PATH:-/mnt/weight/Qwen3-30B-A3B}
export GSM8K_SOURCE=${GSM8K_SOURCE:-/mnt/share/datasets/gsm8k} GSM8K_PARQUET="${GSM8K_PARQUET:-${work_dir}/gsm8k}"
export TRAIN_FILES="${GSM8K_PARQUET}/train.parquet" VAL_FILES="${GSM8K_PARQUET}/test.parquet"
export N_GPUS_TRAINING=8 N_GPUS_ROLLOUT=8 NUM_GPUS=16
export TRAIN_TP=2 TRAIN_PP=2 ROLLOUT_TP=4
export PARAMETER_SYNC_STEP=1 TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-3}
export PPO_MINI_BATCH_SIZE=4 N_RESP_PER_PROMPT=2
export MAX_PROMPT_LENGTH=512 MAX_RESPONSE_LENGTH=4096
export ROLLOUT_GPU_MEMORY_UTILIZATION=0.55

cd "$verl_root"
if [[ ! -s "$TRAIN_FILES" || ! -s "$VAL_FILES" ]]; then
    python "${run_dir}/prepare_gsm8k.py"
fi

exec bash tests/special_e2e/run_v1_separate_async.sh \
    trainer.device=npu \
    ++ray_kwargs.ray_init._temp_dir="${ray_dir}" \
    trainer.experiment_name=qwen3-30b-a3b-mindspeed-sparse-hccl-4k \
    trainer.default_local_dir="${runtime}/checkpoints" \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=2 \
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=2 \
    actor_rollout_ref.actor.megatron.param_offload=True \
    actor_rollout_ref.actor.megatron.optimizer_offload=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=1.0 \
    +actor_rollout_ref.actor.optim.override_optimizer_config.use_precision_aware_optimizer=True \
    actor_rollout_ref.actor.use_torch_compile=False \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4608 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=4608 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.max_model_len=4608 \
    actor_rollout_ref.rollout.load_format=safetensors \
    "${backend_args[@]}" \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=128 \
    "$@"
