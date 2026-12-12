#!/usr/bin/env bash
# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.
#
# GRPO | Qwen3.5 (hybrid GatedDeltaNet + full attention; dense or MoE, default Qwen3.5-35B-A3B) | GSM8K |
# TorchTitan Training & vLLM Rollout | TPU v7x (Ironwood): a trainer slice and a rollout slice.
# V1 PPOTrainer (Separate Async Overlap) - requires verl-hardware-plugin.
# See examples/tpu/grpo/README.md (Qwen3.5 on TPU v7x) for full instructions.
#
# MODEL_PATH must be a text-only Qwen3.5 checkpoint (Qwen3_5[Moe]ForCausalLM): the TorchTitan trainer
# and the vLLM rollout train / serve the language model only.

set -xeuo pipefail

export VERL_PLATFORM=tpu
export VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin
export TPU_ACCELERATOR_TYPE="${TPU_ACCELERATOR_TYPE:-tpu7x}"
export RAY_OVERRIDE_JOB_RUNTIME_ENV=1
# RL timeline: per-step trainer / weight-sync / rollout spans and TPU HBM usage in the job log; verl-hardware-plugin's
# profilers.make_report turns the log into an HTML report. Set VERL_TPU_TIMELINE=0 to turn it off.
export VERL_TPU_TIMELINE="${VERL_TPU_TIMELINE:-1}"
export RAY_memory_monitor_refresh_ms=0
export RAY_memory_usage_threshold=0.99
# vllm-torchtpu's unified block pool aligns Qwen3.5's hybrid GatedDeltaNet + full-attention KV pages
# (via update_block_size_for_backend after load_model in verl-hardware-plugin) and avoids the non-unified
# compact-slot rollout corruption seen above ~128 concurrent sequences. It goes to every Ray worker through
# ray_kwargs.ray_init.runtime_env.env_vars (see the overrides below).
TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL="${TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL:-1}"
# PROMOTE_F32: TPU 7x otherwise evaluates bf16 sigmoid/SiLU/GELU chains natively in bf16 (v6e promotes them
# to f32), which inflates the trainer / rollout logits mismatch. Internal XLA flag, pinned with the image's libtpu;
# the same as the Qwen3 recipes (verl-project/verl#8301).
LIBTPU_INIT_ARGS="--xla_tpu_use_enhanced_launch_barrier=false --xla_tpu_enable_bitcast_reduce_fusion_graduation=false --xla_tpu_enable_sublane_major_scaling_bitcast_fusion=false --xla_tpu_bf16_emission_mode=PROMOTE_F32"
if [[ -n "${SCOPED_VMEM_LIMIT_KIB:-}" ]]; then
    LIBTPU_INIT_ARGS+=" --xla_tpu_scoped_vmem_limit_kib=${SCOPED_VMEM_LIMIT_KIB}"
fi
if [[ -n "${TPU_DVFS_P_STATE:-}" ]]; then
    LIBTPU_INIT_ARGS+=" --xla_tpu_dvfs_p_state=${TPU_DVFS_P_STATE}"
fi
if [[ -n "${EXTRA_LIBTPU_INIT_ARGS:-}" ]]; then
    LIBTPU_INIT_ARGS+=" ${EXTRA_LIBTPU_INIT_ARGS}"
fi
export LIBTPU_INIT_ARGS

# Trainer-only libtpu flags (applied via PlatformTPU.get_worker_env_vars on RayWorkerGroup trainer/ref actors only,
# leaving vLLM rollout workers untouched so scoped-VMEM / SparseCore trainer flags never slow vLLM compilation):
# - TRAINER_SCOPED_VMEM_LIMIT_KIB (e.g. 65472 on TPU v7x for Pallas Ring-of-Experts and double-buffered LCE kernels)
# - SPARSECORE_OFFLOAD=True: TorchTitan Qwen3.5 fast-EP SparseCore collective offload + TensorCore gather/copy flags
# - TRAINER_EXTRA_LIBTPU_INIT_ARGS: any additional trainer-only XLA/libtpu flags.
VERL_TPU_TRAINER_LIBTPU_INIT_ARGS=""
VERL_TPU_TRAINER_XLA_FLAGS=""
if [[ -n "${TRAINER_SCOPED_VMEM_LIMIT_KIB:-}" ]]; then
    VERL_TPU_TRAINER_LIBTPU_INIT_ARGS+=" --xla_tpu_scoped_vmem_limit_kib=${TRAINER_SCOPED_VMEM_LIMIT_KIB}"
fi
if [[ "${SPARSECORE_OFFLOAD:-False}" == "True" ]]; then
    # torchtitan#142 SparseCore collective offload + latency-hiding scheduler flags (MaxText MoE recipe).
    SPARSECORE_FLAGS=(
        --xla_tpu_enable_latency_hiding_layer_scheduler=true
        --xla_enable_async_all_gather=true
        --xla_tpu_prefer_async_allgather_to_allreduce=true
        --xla_tpu_enable_sparse_core_collective_aggregator=true
        --xla_tpu_enable_sparse_core_offload_queuing_in_lhs=true
        --xla_tpu_enable_sparse_core_collective_offload_all_gather=true
        --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true
        --xla_tpu_enable_sparse_core_collective_offload_3d_all_gather=true
        --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true
        --xla_tpu_enable_sparse_core_reduce_scatter_v2=true
        --xla_tpu_use_single_sparse_core_for_reduce_scatter_offload=false
        --xla_tpu_enable_layer_scheduler_for_dependent_collectives=true
        --xla_tpu_enable_offloading_gather_to_sparsecore=false
        --xla_tpu_enable_offloading_copy_to_sparsecore=false
    )
    VERL_TPU_TRAINER_LIBTPU_INIT_ARGS+=" ${SPARSECORE_FLAGS[*]}"
    VERL_TPU_TRAINER_XLA_FLAGS+=" --xla_enable_hlo_sharding_v3=false"
fi
if [[ -n "${TRAINER_EXTRA_LIBTPU_INIT_ARGS:-}" ]]; then
    VERL_TPU_TRAINER_LIBTPU_INIT_ARGS+=" ${TRAINER_EXTRA_LIBTPU_INIT_ARGS}"
fi
if [[ -n "${TRAINER_EXTRA_XLA_FLAGS:-}" ]]; then
    VERL_TPU_TRAINER_XLA_FLAGS+=" ${TRAINER_EXTRA_XLA_FLAGS}"
fi
VERL_TPU_TRAINER_LIBTPU_INIT_ARGS="${VERL_TPU_TRAINER_LIBTPU_INIT_ARGS# }"
if [[ -n "${VERL_TPU_TRAINER_LIBTPU_INIT_ARGS}" ]]; then
    export VERL_TPU_TRAINER_LIBTPU_INIT_ARGS
fi
VERL_TPU_TRAINER_XLA_FLAGS="${VERL_TPU_TRAINER_XLA_FLAGS# }"
if [[ -n "${VERL_TPU_TRAINER_XLA_FLAGS}" ]]; then
    export VERL_TPU_TRAINER_XLA_FLAGS
fi

project_name="${PROJECT_NAME:-verl_tpu_grpo}"
MODEL_NAME="${MODEL_NAME:-Qwen3.5-35B-A3B}"
exp_name="${EXPERIMENT_NAME:-qwen3_5_gsm8k_grpo}"
SEED="${SEED:-1}"

# Paths
RAY_DATA_HOME="${RAY_DATA_HOME:-/data}"
MODEL_PATH="${MODEL_PATH:-${RAY_DATA_HOME}/assets/hf/${MODEL_NAME}}"
TRAIN_FILE="${TRAIN_FILE:-${RAY_DATA_HOME}/data/gsm8k/train.parquet}"
TEST_FILE="${TEST_FILE:-${RAY_DATA_HOME}/data/gsm8k/test.parquet}"
LOG_ROOT="${LOG_ROOT:-/tmp/verl_dump/${exp_name}}"

# TPU topology. N_CHIPS_* counts torch_tpu processes per host: 8 on v7x (4 chips x 2 TensorCores).
# Default: a 2x2x1 trainer slice (1 host, 8 TensorCores) and a 2x2x1 rollout slice (1 host, 8 TensorCores).
export NNODES_TRAINER="${NNODES_TRAINER:-1}"
export N_CHIPS_TRAINER="${N_CHIPS_TRAINER:-8}"
export NNODES_ROLLOUT="${NNODES_ROLLOUT:-1}"
export N_CHIPS_ROLLOUT="${N_CHIPS_ROLLOUT:-8}"

TOTAL_TRAINER_CHIPS=$((NNODES_TRAINER * N_CHIPS_TRAINER))
TOTAL_ROLLOUT_CHIPS=$((NNODES_ROLLOUT * N_CHIPS_ROLLOUT))

TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
CONTEXT_PARALLEL_SIZE="${CONTEXT_PARALLEL_SIZE:-1}"
# all_gather: load-balanced KV all-gather CP with Splash Attention; ulysses: DeepSpeed-Ulysses all-to-all CP.
CONTEXT_PARALLEL_STRATEGY="${CONTEXT_PARALLEL_STRATEGY:-all_gather}"
if (( TENSOR_PARALLEL_SIZE < 1 || CONTEXT_PARALLEL_SIZE < 1 || TOTAL_TRAINER_CHIPS % (TENSOR_PARALLEL_SIZE * CONTEXT_PARALLEL_SIZE) != 0 )); then
    echo "ERROR: TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE} x CONTEXT_PARALLEL_SIZE=${CONTEXT_PARALLEL_SIZE} must be a positive divisor of the ${TOTAL_TRAINER_CHIPS} trainer chips." >&2
    exit 1
fi
DATA_PARALLEL_SHARD_SIZE="${DATA_PARALLEL_SHARD_SIZE:-$((TOTAL_TRAINER_CHIPS / TENSOR_PARALLEL_SIZE / CONTEXT_PARALLEL_SIZE))}"
# Default: a single rollout replica spanning all rollout chips; set ROLLOUT_TENSOR_PARALLEL_SIZE to divide
# TOTAL_ROLLOUT_CHIPS across multiple rollout replicas (each pinned to its own TPU slice / tpu-group-<n>).
ROLLOUT_TENSOR_PARALLEL_SIZE="${ROLLOUT_TENSOR_PARALLEL_SIZE:-${TOTAL_ROLLOUT_CHIPS}}"
FUSE_QKV="${FUSE_QKV:-True}"

# Memory settings for very large MoE models (e.g. Qwen3.5-397B-A17B on 24 chips): USE_KL_LOSS=False drops the
# reference model; EXPERT_PARALLEL_SIZE shards the trainer's routed experts; PARAM_DTYPE=bfloat16 keeps bf16
# parameters and gradients, and FP32_MASTER=True adds fp32 master weights and fp32 AdamW states to it;
# OPTIMIZER_HOST_OFFLOAD=True keeps the optimizer states (and masters) in host memory; ROLLOUT_EXPERT_PARALLEL_SIZE
# (= ROLLOUT_TENSOR_PARALLEL_SIZE) runs vLLM expert parallelism, which tpu-sync then fills without a staging copy; and
# ROLLOUT_LOAD_FORMAT=dummy skips the rollout's checkpoint load (the first weight sync writes every weight).
USE_KL_LOSS="${USE_KL_LOSS:-True}"
EXPERT_PARALLEL_SIZE="${EXPERT_PARALLEL_SIZE:-1}"
EP_CAPACITY_FACTOR="${EP_CAPACITY_FACTOR:-4.0}"
PARAM_DTYPE="${PARAM_DTYPE:-float32}"
OPTIMIZER_HOST_OFFLOAD="${OPTIMIZER_HOST_OFFLOAD:-False}"
FP32_MASTER="${FP32_MASTER:-False}"
ROLLOUT_EXPERT_PARALLEL_SIZE="${ROLLOUT_EXPERT_PARALLEL_SIZE:-1}"
ROLLOUT_LOAD_FORMAT="${ROLLOUT_LOAD_FORMAT:-safetensors}"
ROLLOUT_EXPERT_PARALLEL=$( (( ROLLOUT_EXPERT_PARALLEL_SIZE > 1 )) && echo True || echo False )
# Opt-in FP8 MoE rollout (experts + shared_expert) with fused_moe_decode kernel (requires
# verl-project/verl-hardware-plugin#201, #202 and vllm-project/vllm-torchtpu#3648). Keep False for dense models (e.g. 0.8B).
ROLLOUT_FP8_MOE="${ROLLOUT_FP8_MOE:-False}"
# Opt-in vLLM async scheduling (requires vLLM >= 0.34.0 / vllm-project/vllm-torchtpu#3735, or
# verl-project/verl-hardware-plugin#223 on vLLM 0.33.0); leave unset to keep vLLM's default.
VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING:-}"
# FP32 lm_head on rollout (~0-1% steady cost on 35B) keeps train/rollout logprobs aligned with the
# trainer's fused FP32 cross-entropy kernel. Defaults to float32 only when ROLLOUT_FP8_MOE=True so
# small dense models (e.g. 0.8B, where lm_head is a larger share of compute) are unaffected unless
# VLLM_HEAD_DTYPE is set explicitly; set VLLM_HEAD_DTYPE="" to disable even with FP8 MoE.
if [[ -z "${VLLM_HEAD_DTYPE+x}" ]]; then
    if [[ "${ROLLOUT_FP8_MOE,,}" == "true" ]]; then
        VLLM_HEAD_DTYPE="float32"
    else
        VLLM_HEAD_DTYPE=""
    fi
fi

# Training & validation settings
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-16}"
# Sequences per micro-batch, packed into one row (use_remove_padding=True): torchtitan's TPU GatedDeltaNet
# restarts its causal conv1d and recurrent state at every sequence start (from the position ids). With
# 2560-token thinking sequences (512 prompt + 2048 response), 1 fits within HBM on an 8-TensorCore trainer
# next to the 35B-A3B actor, Adam and reference states.
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
OPTIM_IMPL="${OPTIM_IMPL:-foreach}"
ROLLOUT_N="${ROLLOUT_N:-4}"
LEARNING_RATE="${LEARNING_RATE:-1e-6}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-5}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-100}"

VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-64}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-128}"
TEST_FREQ="${TEST_FREQ:-20}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"

MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-512}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-2048}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"

# Rollout & training overlap settings
WATERMARK_BATCHES="${WATERMARK_BATCHES:-2}"
# Optional cap on in-flight batches in V1 separate_async (verl#8203); unset keeps verl's default (4).
MAX_OUTSTANDING_BATCHES="${MAX_OUTSTANDING_BATCHES:-}"
# Optional TransferQueue storage placement tag (e.g. "TPU" on GKE clusters where the Ray head has no allocatable CPU).
TQ_REQUIRED_NODE_RESOURCE="${TQ_REQUIRED_NODE_RESOURCE:-}"
# Off-policy loss under bypass_mode=True: reinforce + token TIS avoids the ~13 pp drop seen with
# ppo_clip under WATERMARK_BATCHES>=2. Set ROLLOUT_CORRECTION_LOSS_TYPE=ppo_clip to restore clipping.
ROLLOUT_CORRECTION_LOSS_TYPE="${ROLLOUT_CORRECTION_LOSS_TYPE:-reinforce}"
# Dual-clip lower bound (only used when ROLLOUT_CORRECTION_LOSS_TYPE=ppo_clip).
CLIP_RATIO_C="${CLIP_RATIO_C:-3.0}"
ENABLE_THINKING="${ENABLE_THINKING:-True}"
ACTIVATION_CHECKPOINT="${ACTIVATION_CHECKPOINT:-full}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
PAD_TO_LENGTH_BUCKET="${PAD_TO_LENGTH_BUCKET:-512}"
DATA_MAX_LENGTH="${DATA_MAX_LENGTH:-$(( MAX_MODEL_LEN > 8192 ? MAX_MODEL_LEN : 8192 ))}"
MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-$(( MAX_MODEL_LEN * MICRO_BATCH_SIZE > 8192 ? MAX_MODEL_LEN * MICRO_BATCH_SIZE : 8192 ))}"
# USE_DYNAMIC_BSZ=True packs each micro-batch up to MAX_TOKEN_LEN_PER_GPU tokens (instead of MICRO_BATCH_SIZE
# sequences) for the actor update and the rollout / reference log-probs; verl requires the three to agree.
USE_DYNAMIC_BSZ="${USE_DYNAMIC_BSZ:-False}"
# Trainer mode: unset (eager) or graph_trainer (TorchTitan TpuGraphTrainer; needs USE_KL_LOSS=False,
# EXPERT_PARALLEL_SIZE=1 and STATIC_MICRO_BATCH_LEN). The graph-mode settings below apply only to graph_trainer.
TRAINER_MODE="${TRAINER_MODE:-}"
MODEL_KERNELS="${MODEL_KERNELS:-moe,lce}"
# Layers per compiled forward / backward executable; unset compiles the whole model as one graph.
GRAPH_TRAINER_SPLIT_LAYERS="${GRAPH_TRAINER_SPLIT_LAYERS:-}"
GRAPH_TRAINER_FSDP_BARRIER_POLICY="${GRAPH_TRAINER_FSDP_BARRIER_POLICY:-interleave}"  # one-graph mode only

# Optional verl-hardware-plugin options (engine_kwargs.tpu.<lowercase name>), passed only when set:
# EP_TRANSPORT (auto / ring_of_experts / ragged_all_to_all), EP_TOKEN_CHUNKS, EP_PAIRED_GROUPED_MM,
# AC_SAVE_SPLASH_AND_ROUTING, SEQ_BUCKET_SIZE, STATIC_MICRO_BATCH_LEN / STATIC_MAX_RESPONSE_LEN,
# TRAINER_MODE, FP32_LOGITS.
TPU_KW="+actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu"
EXTRA_TPU_OVERRIDES=()
for opt in EP_TRANSPORT EP_TOKEN_CHUNKS EP_PAIRED_GROUPED_MM AC_SAVE_SPLASH_AND_ROUTING \
    SEQ_BUCKET_SIZE STATIC_MICRO_BATCH_LEN STATIC_MAX_RESPONSE_LEN TRAINER_MODE FP32_LOGITS; do
    if [[ -n "${!opt:-}" ]]; then
        EXTRA_TPU_OVERRIDES+=("${TPU_KW}.${opt,,}=${!opt}")
    fi
done

if [[ -n "${MAX_OUTSTANDING_BATCHES}" ]]; then
    EXTRA_TPU_OVERRIDES+=("trainer.v1.separate_async.max_outstanding_batches=${MAX_OUTSTANDING_BATCHES}")
fi

if [[ -n "${TQ_REQUIRED_NODE_RESOURCE}" ]]; then
    EXTRA_TPU_OVERRIDES+=("++transfer_queue.backend.SimpleStorage.required_node_resource=${TQ_REQUIRED_NODE_RESOURCE}")
fi

if [[ -n "${VLLM_HEAD_DTYPE}" ]]; then
    EXTRA_TPU_OVERRIDES+=("++actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype=${VLLM_HEAD_DTYPE}")
fi

_EXTRA_VLLM_COPY_VARS=()
if [[ "${ROLLOUT_FP8_MOE,,}" == "true" ]]; then
    export QUANTIZE_ON_LOAD_PREFIXES="${QUANTIZE_ON_LOAD_PREFIXES:-experts,shared_expert}"
    export USE_MOE_FUSED_EP_KERNEL="${USE_MOE_FUSED_EP_KERNEL:-0}"
    export FUSED_MOE_DECODE_KERNEL="${FUSED_MOE_DECODE_KERNEL:-1}"
    export FUSED_MOE_DECODE_KERNEL_MAX_TOKENS="${FUSED_MOE_DECODE_KERNEL_MAX_TOKENS:-256}"
    _EXTRA_VLLM_COPY_VARS+=(
        LIBTPU_INIT_ARGS TPU_ACCELERATOR_TYPE QUANTIZE_ON_LOAD_PREFIXES
        USE_MOE_FUSED_EP_KERNEL FUSED_MOE_DECODE_KERNEL FUSED_MOE_DECODE_KERNEL_MAX_TOKENS
    )
    EXTRA_TPU_OVERRIDES+=(
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.rollout_fp8_moe=True"
        "++ray_kwargs.ray_init.runtime_env.env_vars.QUANTIZE_ON_LOAD_PREFIXES='${QUANTIZE_ON_LOAD_PREFIXES}'"
        "++ray_kwargs.ray_init.runtime_env.env_vars.USE_MOE_FUSED_EP_KERNEL='${USE_MOE_FUSED_EP_KERNEL}'"
        "++ray_kwargs.ray_init.runtime_env.env_vars.FUSED_MOE_DECODE_KERNEL='${FUSED_MOE_DECODE_KERNEL}'"
        "++ray_kwargs.ray_init.runtime_env.env_vars.FUSED_MOE_DECODE_KERNEL_MAX_TOKENS='${FUSED_MOE_DECODE_KERNEL_MAX_TOKENS}'"
    )
fi

if [[ -n "${VLLM_ASYNC_SCHEDULING}" ]]; then
    export VLLM_ASYNC_SCHEDULING
    _EXTRA_VLLM_COPY_VARS+=(LIBTPU_INIT_ARGS TPU_ACCELERATOR_TYPE VLLM_ASYNC_SCHEDULING)
    EXTRA_TPU_OVERRIDES+=(
        "++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=${VLLM_ASYNC_SCHEDULING}"
        "++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ASYNC_SCHEDULING='${VLLM_ASYNC_SCHEDULING}'"
    )
fi

if (( ${#_EXTRA_VLLM_COPY_VARS[@]} > 0 )); then
    _copy_vars="${VLLM_RAY_EXTRA_ENV_VARS_TO_COPY:-}"
    for _v in "${_EXTRA_VLLM_COPY_VARS[@]}"; do
        if [[ ",${_copy_vars}," != *",${_v},"* ]]; then
            _copy_vars="${_copy_vars:+${_copy_vars},}${_v}"
        fi
    done
    export VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="${_copy_vars}"
    EXTRA_TPU_OVERRIDES+=(
        "++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_RAY_EXTRA_ENV_VARS_TO_COPY='${VLLM_RAY_EXTRA_ENV_VARS_TO_COPY}'"
    )
fi

if [[ "${TRAINER_MODE}" == "graph_trainer" ]]; then
    GT="${TPU_KW}.graph_trainer"
    EXTRA_TPU_OVERRIDES+=(
        "${TPU_KW}.model_kernels='${MODEL_KERNELS}'"
        "${GT}.memory_policy=tpu_selective"
        "${GT}.save_regions='moe.routing,attention.inner_attention'"
    )
    if [[ -n "${GRAPH_TRAINER_SPLIT_LAYERS}" ]]; then
        # Split graph: each executable is self-contained, so no remat or FSDP barriers.
        EXTRA_TPU_OVERRIDES+=(
            "${GT}.enable_remat_barriers=false"
            "${GT}.fsdp_barrier_policy=none"
            "${GT}.graph_split.enabled=true"
            "${GT}.graph_split.forward_layers_per_executable=${GRAPH_TRAINER_SPLIT_LAYERS}"
            "${GT}.graph_split.backward_layers_per_executable=${GRAPH_TRAINER_SPLIT_LAYERS}"
            "${GT}.graph_split.forward_isolate_prefix=true"
            "${GT}.graph_split.backward_partition_mode=fsdp_pipeline"
        )
    else
        EXTRA_TPU_OVERRIDES+=("${GT}.fsdp_barrier_policy=${GRAPH_TRAINER_FSDP_BARRIER_POLICY}")
    fi
fi

python3 -m verl.trainer.main_ppo \
    trainer.v1.trainer_mode=separate_async \
    trainer.v1.separate_async.watermark_batches="${WATERMARK_BATCHES}" \
    trainer.v1.separate_async.parameter_sync_step=1 \
    transfer_queue.enable=True \
    transfer_queue.backend.SimpleStorage.total_storage_size=100000 \
    model_engine=torchtitan \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.rollout_correction.bypass_mode=True \
    algorithm.rollout_correction.loss_type="${ROLLOUT_CORRECTION_LOSS_TYPE}" \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=3.0 \
    algorithm.rollout_correction.rollout_is_batch_normalize=False \
    algorithm.rollout_correction.rollout_rs=null \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.val_batch_size="${VAL_BATCH_SIZE}" \
    data.val_max_samples="${VAL_MAX_SAMPLES}" \
    data.max_prompt_length="${MAX_PROMPT_LEN}" \
    data.max_response_length="${MAX_RESPONSE_LEN}" \
    +data.max_length="${DATA_MAX_LENGTH}" \
    +data.max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    +data.pad_mode=no_padding \
    data.dataloader_num_workers=0 \
    data.seed="${SEED}" \
    +data.apply_chat_template_kwargs.enable_thinking="${ENABLE_THINKING}" \
    actor_rollout_ref.actor.strategy=torchtitan \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.use_torch_compile=True \
    actor_rollout_ref.actor.torchtitan.use_torch_compile=True \
    +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.use_splash_attention=True \
    +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.tpu_eager_mode=DEFER_AND_FUSE \
    +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.use_simple_fsdp=True \
    +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.fuse_qkv="${FUSE_QKV}" \
    +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.optim_impl="${OPTIM_IMPL}" \
    +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.param_dtype="${PARAM_DTYPE}" \
    +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.optimizer_host_offload="${OPTIMIZER_HOST_OFFLOAD}" \
    +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.fp32_master="${FP32_MASTER}" \
    +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.ep_capacity_factor="${EP_CAPACITY_FACTOR}" \
    +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.rollout_expert_parallel="${ROLLOUT_EXPERT_PARALLEL}" \
    actor_rollout_ref.actor.torchtitan.expert_parallel_size="${EXPERT_PARALLEL_SIZE}" \
    actor_rollout_ref.actor.optim.lr="${LEARNING_RATE}" \
    actor_rollout_ref.actor.optim.lr_warmup_steps="${LR_WARMUP_STEPS}" \
    actor_rollout_ref.actor.optim.decay_type=cosine \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
    actor_rollout_ref.actor.use_dynamic_bsz="${USE_DYNAMIC_BSZ}" \
    actor_rollout_ref.actor.data_loader_seed="${SEED}" \
    actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode \
    '+actor_rollout_ref.actor.policy_loss.rollout_correction=${algorithm.rollout_correction}' \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.clip_ratio_c="${CLIP_RATIO_C}" \
    actor_rollout_ref.actor.use_kl_loss="${USE_KL_LOSS}" \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.hybrid_engine=False \
    actor_rollout_ref.actor.torchtitan.seed="${SEED}" \
    actor_rollout_ref.actor.torchtitan.tensor_parallel_size="${TENSOR_PARALLEL_SIZE}" \
    actor_rollout_ref.actor.torchtitan.context_parallel_size="${CONTEXT_PARALLEL_SIZE}" \
    +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.context_parallel_strategy="${CONTEXT_PARALLEL_STRATEGY}" \
    +actor_rollout_ref.ref.torchtitan.engine_kwargs.tpu.context_parallel_strategy="${CONTEXT_PARALLEL_STRATEGY}" \
    +actor_rollout_ref.ref.torchtitan.engine_kwargs.tpu.fuse_qkv="${FUSE_QKV}" \
    actor_rollout_ref.actor.torchtitan.data_parallel_shard_size="${DATA_PARALLEL_SHARD_SIZE}" \
    actor_rollout_ref.actor.torchtitan.pipeline_parallel_size=1 \
    actor_rollout_ref.actor.torchtitan.attn_type=varlen \
    actor_rollout_ref.actor.torchtitan.activation_checkpoint="${ACTIVATION_CHECKPOINT}" \
    actor_rollout_ref.actor.torchtitan.reshard_after_forward=always \
    actor_rollout_ref.actor.torchtitan.max_seq_len="${MAX_MODEL_LEN}" \
    actor_rollout_ref.actor.torchtitan.pad_to_length=True \
    actor_rollout_ref.actor.torchtitan.pad_to_length_bucket="${PAD_TO_LENGTH_BUCKET}" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH_SIZE}" \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz="${USE_DYNAMIC_BSZ}" \
    actor_rollout_ref.ref.torchtitan.seed="${SEED}" \
    actor_rollout_ref.ref.torchtitan.use_torch_compile=True \
    actor_rollout_ref.ref.torchtitan.max_seq_len="${MAX_MODEL_LEN}" \
    actor_rollout_ref.ref.torchtitan.pad_to_length=True \
    actor_rollout_ref.ref.torchtitan.pad_to_length_bucket="${PAD_TO_LENGTH_BUCKET}" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TENSOR_PARALLEL_SIZE}" \
    actor_rollout_ref.rollout.data_parallel_size=1 \
    actor_rollout_ref.rollout.expert_parallel_size="${ROLLOUT_EXPERT_PARALLEL_SIZE}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION}" \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.load_format="${ROLLOUT_LOAD_FORMAT}" \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.seed="${SEED}" \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.seed="${SEED}" \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.no_enable_prefix_caching=True \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz="${USE_DYNAMIC_BSZ}" \
    actor_rollout_ref.rollout.checkpoint_engine.backend=tpu-sync \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.prompt_length="${MAX_PROMPT_LEN}" \
    actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}" \
    actor_rollout_ref.rollout.max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS}" \
    actor_rollout_ref.rollout.response_length="${MAX_RESPONSE_LEN}" \
    actor_rollout_ref.rollout.max_num_seqs="${MAX_NUM_SEQS}" \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    trainer.val_before_train="${VAL_BEFORE_TRAIN}" \
    trainer.logger="['console','tensorboard','file']" \
    +ray_kwargs.ray_init.runtime_env.env_vars.TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL="'${TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL}'" \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.log_val_generations=4 \
    trainer.rollout_data_dir="${LOG_ROOT}/rollout" \
    trainer.validation_data_dir="${LOG_ROOT}/validation" \
    trainer.default_local_dir="/tmp/verl_checkpoints/${exp_name}" \
    hydra.run.dir="/tmp/verl_hydra/${exp_name}" \
    trainer.save_freq=-1 \
    trainer.resume_mode=disable \
    trainer.test_freq="${TEST_FREQ}" \
    trainer.total_epochs=10 \
    trainer.total_training_steps="${TOTAL_TRAINING_STEPS}" \
    trainer.nnodes="${NNODES_TRAINER}" \
    trainer.n_gpus_per_node="${N_CHIPS_TRAINER}" \
    actor_rollout_ref.rollout.nnodes="${NNODES_ROLLOUT}" \
    actor_rollout_ref.rollout.n_gpus_per_node="${N_CHIPS_ROLLOUT}" \
    +rollout.nnodes="${NNODES_ROLLOUT}" \
    +rollout.n_gpus_per_node="${N_CHIPS_ROLLOUT}" ${EXTRA_TPU_OVERRIDES[@]+"${EXTRA_TPU_OVERRIDES[@]}"} "$@"
