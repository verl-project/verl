#!/usr/bin/env bash
# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.
#
# GRPO | Qwen3.5-35B-A3B (MoE) | GSM8K 4K | TorchTitan TpuGraphTrainer & vLLM FP8 MoE Rollout | TPU v7x
# Default topology: 24 chips = 8T (1x 2x2x2 trainer slice) + 16R (4x 2x2x1 rollout slices).
# Set ROLLOUT_FP8_MOE=False for BF16 rollout. See examples/tpu/grpo/README.md for build and launch steps.

set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Topology & paths (MODEL_PATH must be a text-only Qwen3.5 checkpoint: Qwen3_5MoeForCausalLM)
export TPU_ACCELERATOR_TYPE="${TPU_ACCELERATOR_TYPE:-tpu7x}"
export NNODES_TRAINER="${NNODES_TRAINER:-2}"
export N_CHIPS_TRAINER="${N_CHIPS_TRAINER:-8}"
export NNODES_ROLLOUT="${NNODES_ROLLOUT:-4}"
export N_CHIPS_ROLLOUT="${N_CHIPS_ROLLOUT:-8}"
export ROLLOUT_TENSOR_PARALLEL_SIZE="${ROLLOUT_TENSOR_PARALLEL_SIZE:-2}"
export ROLLOUT_EXPERT_PARALLEL_SIZE="${ROLLOUT_EXPERT_PARALLEL_SIZE:-2}"
export ROLLOUT_LOAD_FORMAT="${ROLLOUT_LOAD_FORMAT:-dummy}"
export MODEL_NAME="${MODEL_NAME:-Qwen3.5-35B-A3B}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_5_35b_a3b_gsm8k_4k_grpo}"

# Training, context, and separate_async overlap (128 x 16 @ 4K; wm=2 / mo=2 / th=3 wait)
export USE_KL_LOSS="${USE_KL_LOSS:-False}"
export OPTIM_IMPL="${OPTIM_IMPL:-fused}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-128}"
export ROLLOUT_N="${ROLLOUT_N:-16}"
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
export USE_DYNAMIC_BSZ="${USE_DYNAMIC_BSZ:-True}"
export MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-32768}"
export STATIC_MICRO_BATCH_LEN="${STATIC_MICRO_BATCH_LEN:-32768}"
export STATIC_MAX_RESPONSE_LEN="${STATIC_MAX_RESPONSE_LEN:-4096}"
export LEARNING_RATE="${LEARNING_RATE:-2.5e-6}"
export LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-10}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-30}"
export TEST_FREQ="${TEST_FREQ:-10}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-1319}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
export MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-256}"
export MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-4096}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.70}"
export WATERMARK_BATCHES="${WATERMARK_BATCHES:-2}"
export SPARSECORE_OFFLOAD="${SPARSECORE_OFFLOAD:-True}"
export TRAINER_SCOPED_VMEM_LIMIT_KIB="${TRAINER_SCOPED_VMEM_LIMIT_KIB:-65472}"
export TRAINER_MODE="${TRAINER_MODE:-graph_trainer}"
export MODEL_KERNELS="${MODEL_KERNELS:-all}"
export GRAPH_TRAINER_SPLIT_LAYERS="${GRAPH_TRAINER_SPLIT_LAYERS:-1}"

MAX_OUTSTANDING_BATCHES="${MAX_OUTSTANDING_BATCHES:-2}"
MAX_OFF_POLICY_THRESHOLD="${MAX_OFF_POLICY_THRESHOLD:-3}"
ROLLOUT_FP8_MOE="${ROLLOUT_FP8_MOE:-True}"
VERL_TPU_BIN_SLOT_LEN="${VERL_TPU_BIN_SLOT_LEN:-0}"
TQ_REQUIRED_NODE_RESOURCE="${TQ_REQUIRED_NODE_RESOURCE-TPU}"

EXTRA_OVERRIDES=()
_VLLM_COPY_LIST=(
    LIBTPU_INIT_ARGS TPU_ACCELERATOR_TYPE TPU_MOE_SKIP_PADDED_TOKENS
    TPU_ENABLE_GDN_DYNAMIC_TILING TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL
    FUSED_MOE_DECODE_KERNEL USE_MOE_FUSED_EP_KERNEL VLLM_ASYNC_SCHEDULING
)
if [[ "${ROLLOUT_FP8_MOE,,}" == "true" ]]; then
    _VLLM_COPY_LIST+=(QUANTIZE_ON_LOAD_PREFIXES FUSED_MOE_DECODE_KERNEL_MAX_TOKENS)
    EXTRA_OVERRIDES+=(
        ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.rollout_fp8_moe=True
        "++ray_kwargs.ray_init.runtime_env.env_vars.QUANTIZE_ON_LOAD_PREFIXES='experts,shared_expert'"
        "++ray_kwargs.ray_init.runtime_env.env_vars.FUSED_MOE_DECODE_KERNEL='1'"
        "++ray_kwargs.ray_init.runtime_env.env_vars.FUSED_MOE_DECODE_KERNEL_MAX_TOKENS='256'"
    )
else
    EXTRA_OVERRIDES+=(
        ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.rollout_fp8_moe=False
        "++ray_kwargs.ray_init.runtime_env.env_vars.FUSED_MOE_DECODE_KERNEL='0'"
    )
fi

_copy_vars="${VLLM_RAY_EXTRA_ENV_VARS_TO_COPY:-}"
for _v in "${_VLLM_COPY_LIST[@]}"; do
    if [[ ",${_copy_vars}," != *",${_v},"* ]]; then
        _copy_vars="${_copy_vars:+${_copy_vars},}${_v}"
    fi
done

if [[ -n "${TQ_REQUIRED_NODE_RESOURCE}" ]]; then
    EXTRA_OVERRIDES+=("++transfer_queue.backend.SimpleStorage.required_node_resource=${TQ_REQUIRED_NODE_RESOURCE}")
fi

exec bash "${SCRIPT_DIR}/run_qwen3_5_torchtitan.sh" \
    ++data.apply_chat_template_kwargs.enable_thinking=False \
    algorithm.rollout_correction.bypass_mode=True \
    algorithm.rollout_correction.loss_type=reinforce \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=3.0 \
    actor_rollout_ref.actor.optim.weight_decay=0.0 \
    actor_rollout_ref.actor.optim.min_lr_factor=0.84 \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.seq_bucket_size=2048 \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.mixed_precision_reduce=bfloat16 \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.gdn_fused_chunk_size=128 \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.kda_document_budget=160 \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.precompile_train_step=True \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.fp32_logits=True \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_router_vpu_gather_bwd=True \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_paired_fused_dinput=True \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_bf16_combine=True \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_reuse_inverse_perm=True \
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.lce_fwd_block_sizes=[1024,2048,2560]" \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.save_last_n_layers.gated_delta=1 \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.optimizer_compile=separate_graph \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.compile_grad_norm=True \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.foreach_grad_accum=True \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.expert_all_gathers_under_splash=True \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.expert_all_gathers_under_gdn=True \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_use_tokamax=True \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_tokamax_num_stacked_q_heads=4 \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_tokamax_fwd_use_experimental_scheduler=True \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.use_transposed_bwd=False \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_q_override=1024 \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_kv_override=2048 \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_max_compute_block=512 \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_q_dkv_override=2048 \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_kv_dkv_override=2048 \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_max_block=2048 \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=CUSTOM \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=True \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.seed=null \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs=0 \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype=float32 \
    ++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.verify_parity=norm \
    ++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.release_buffers_after_sync=True \
    trainer.v1.separate_async.max_outstanding_batches="${MAX_OUTSTANDING_BATCHES}" \
    trainer.v1.sampler.poll_interval=0.1 \
    trainer.v1.sampler.max_off_policy_threshold="${MAX_OFF_POLICY_THRESHOLD}" \
    trainer.v1.sampler.max_off_policy_strategy=wait \
    trainer.log_val_generations=0 \
    trainer.rollout_data_dir=null \
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_MOE_TILE_M='512'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_SCALE_BEFORE_W2='1'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_LCE_BLOCKS='1024,256,2560'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_BIN_SLOT_LEN='${VERL_TPU_BIN_SLOT_LEN}'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_ASYNC_MB_ENQUEUE='1'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_COMPILED_OPT_STEP='1'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_CPU_OPT_THREADS='24'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.TPU_MOE_SKIP_PADDED_TOKENS='1'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.TPU_ENABLE_GDN_DYNAMIC_TILING='1'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.USE_MOE_FUSED_EP_KERNEL='0'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL='30m'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ASYNC_SCHEDULING='True'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_RAY_EXTRA_ENV_VARS_TO_COPY='${_copy_vars}'" \
    "${EXTRA_OVERRIDES[@]}" \
    "$@"
