#!/usr/bin/env bash
# DeepSeek-V4.1-Flash Multimodal RL Training with Score Centering + colocate_async
# (VeOmni + vLLM-Ascend on Ascend 950DT / NPU)
#
# Reference:
#   - Score Centering: examples/rollout_correction/run_qwen3_30b_a3b_score_centering.sh
#                      examples/rollout_correction/run_qwen3_30b_score_centering_megatron.sh
#   - SFT setup:       examples/sft/vlm/run_deepseek_v41_veomni.sh
#   - Dataset:         geo3k (/mnt/hdfs/wuxibin_wl/dataset/geo3k)
#
# Default configuration (8 nodes x 8 Ascend 950DT = 64 NPUs):
#   1. Parallelism: VeOmni Actor EP=16, CP=2, SP=1, EMB=64 (DP=32); vLLM Rollout DP=8, TP=1, EP=8
#   2. Non-eager kernels on both training (Ascend Stage-1 CANN + TileLang) and rollout (FULL_DECODE_ONLY ACLGraph)
#   3. QAT enabled (32x32 FP8 dense/shared, FP4 routed experts, Triton KV round)
#   4. Frozen quantized Engram (host-offloaded in vLLM, EMB=64 in VeOmni)
#   5. R3 rollout routing replay enabled
#   6. Score Centering (SC_MODE=sc_tis: SC + token-level TIS cap=2.0, RLOO, bypass_mode REINFORCE, topk_log_probs=128)
#   7. Asynchronous colocated training (trainer.v1.trainer_mode=colocate_async, watermark_batches=4)
#
# Score Centering modes (select via SC_MODE):
#   - SC_MODE=sc      : Score Centering without IS weights (rollout_is=null)
#   - SC_MODE=sc_tis  : Score Centering + Token-level TIS, cap=2.0 (default)
#   - SC_MODE=sc_mis  : Score Centering + Token-level MIS in [0.5, 5.0]
#
# Usage:
#   bash examples/grpo_trainer/run_deepseek_v41_veomni.sh
#
# Extra Hydra overrides can be passed as trailing CLI arguments:
#   bash examples/grpo_trainer/run_deepseek_v41_veomni.sh trainer.total_training_steps=100

set -xeuo pipefail

########################### Ray config #######################################
RAY_ADDRESS=${RAY_ADDRESS:-http://127.0.0.1:${RAY_DASHBOARD_PORT:-11734}}
WORKING_DIR=${WORKING_DIR:-$(pwd)}
RUNTIME_ENV=${RUNTIME_ENV:-${WORKING_DIR}/examples/grpo_trainer/runtime_env_deepseek_v41_veomni.yaml}

########################### Cluster & parallelism ############################
NNODES=${NNODES:-8}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
# VeOmni Actor parallelism (64 NPUs total: EP=16, CP=2, SP=1, EMB=64 -> DP=32)
EP_SIZE=${EP_SIZE:-16}
CP_SIZE=${CP_SIZE:-2}
SP_SIZE=${SP_SIZE:-1}
EMB_SIZE=${EMB_SIZE:-64}
# vLLM-Ascend Rollout parallelism (per-node replica: DP=8, TP=1, EP=8 -> 8 replicas across 8 nodes)
ROLLOUT_DP=${ROLLOUT_DP:-8}
ROLLOUT_TP=${ROLLOUT_TP:-1}
ROLLOUT_EP=${ROLLOUT_EP:-8}

########################### Model & dataset ##################################
MODEL_PATH=${MODEL_PATH:-/mnt/hdfs/veomni/models/DeepSeek/DeepSeek-V4.1-Flash}
DATA_DIR=${DATA_DIR:-/mnt/hdfs/wuxibin_wl/dataset/geo3k}
TRAIN_FILES=${TRAIN_FILES:-${DATA_DIR}/train.parquet}
VAL_FILES=${VAL_FILES:-${DATA_DIR}/test.parquet}

ENABLE_ENGRAM=${ENABLE_ENGRAM:-true}
FREEZE_ENGRAM=${FREEZE_ENGRAM:-true}
ENGRAM_QUANTIZED=${ENGRAM_QUANTIZED:-true}
USE_FUSED_KERNELS=${USE_FUSED_KERNELS:-true}
FUSED_KERNEL_BACKEND=${FUSED_KERNEL_BACKEND:-tilelang}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-true}
FORWARD_PREFETCH=${FORWARD_PREFETCH:-false}

########################### Memory optimizations #############################
# FSDP2 CPUOffloadPolicy keeps sharded FP32 weights, FP32 grads, and AdamW states on CPU
# so 64x 91.75 GiB NPUs stay below the ~65.2 GiB PyTorch ceiling under colocated vLLM sleep.
# When enabled, it replaces manual param_offload / optimizer_offload / SwapAdamW state_offload,
# disables pin_memory (avoiding >1 TiB CANN kernel DMA memory against the 1900 GiB pod cgroup),
# and disables async activation offload (NPU HBM has ample headroom, saving 8x32 GiB host RAM).
ENABLE_FSDP_OFFLOAD=${ENABLE_FSDP_OFFLOAD:-true}
if [[ "${ENABLE_FSDP_OFFLOAD}" == "true" ]]; then
    PARAM_OFFLOAD=false
    OPTIMIZER_OFFLOAD=false
    OPTIM_STATE_OFFLOAD=none
    FSDP_OFFLOAD_PIN_MEMORY=${FSDP_OFFLOAD_PIN_MEMORY:-false}
    ENABLE_ASYNC_ACTIVATION_OFFLOAD=${ENABLE_ASYNC_ACTIVATION_OFFLOAD:-false}
else
    PARAM_OFFLOAD=${PARAM_OFFLOAD:-true}
    OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-false}
    OPTIM_STATE_OFFLOAD=${OPTIM_STATE_OFFLOAD:-cpu}
    FSDP_OFFLOAD_PIN_MEMORY=${FSDP_OFFLOAD_PIN_MEMORY:-true}
    ENABLE_ASYNC_ACTIVATION_OFFLOAD=${ENABLE_ASYNC_ACTIVATION_OFFLOAD:-true}
fi
OPTIM_STATE_OFFLOAD_MEM_FRACTION=${OPTIM_STATE_OFFLOAD_MEM_FRACTION:-0.5}
ACTIVATION_OFFLOAD_MODULES=${ACTIVATION_OFFLOAD_MODULES:-[]}
ACTIVATION_OFFLOAD_HOST_CACHE_LIMIT_GB=${ACTIVATION_OFFLOAD_HOST_CACHE_LIMIT_GB:-32.0}

########################### Score Centering & async hyperparams ##############
SC_MODE=${SC_MODE:-sc_tis}
case "${SC_MODE}" in
    sc)
        ROLLOUT_IS=null
        ROLLOUT_IS_THRESHOLD=2.0
        ;;
    sc_tis)
        ROLLOUT_IS=token
        ROLLOUT_IS_THRESHOLD=2.0
        ;;
    sc_mis)
        ROLLOUT_IS=token
        ROLLOUT_IS_THRESHOLD="0.5_5.0"
        ;;
    *)
        echo "Unsupported SC_MODE='${SC_MODE}'. Choose from: sc | sc_tis | sc_mis" >&2
        exit 1
        ;;
esac

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-64}
ROLLOUT_N=${ROLLOUT_N:-8}
VAL_ROLLOUT_N=${VAL_ROLLOUT_N:-1}
TOPK_LOG_PROBS=${TOPK_LOG_PROBS:-128}
WATERMARK_BATCHES=${WATERMARK_BATCHES:-4}
MAX_OFF_POLICY_THRESHOLD=${MAX_OFF_POLICY_THRESHOLD:-null}
LOSS_AGG_MODE=${LOSS_AGG_MODE:-token-mean}
LOSS_SCALE_FACTOR=${LOSS_SCALE_FACTOR:-null}
ACTOR_LR=${ACTOR_LR:-1e-6}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-constant}
SEED=${SEED:-42}

MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-4096}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-64}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.75}
ROLLOUT_UPDATE_WEIGHTS_BUCKET_MB=${ROLLOUT_UPDATE_WEIGHTS_BUCKET_MB:-1024}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((MAX_MODEL_LEN * 4 / CP_SIZE))}

TOTAL_EPOCHS=${TOTAL_EPOCHS:-15}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-50}
TEST_FREQ=${TEST_FREQ:-10}
SAVE_FREQ=${SAVE_FREQ:--1}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-true}

########################### Operator backends (Ascend Stage-1) ###############
# Non-eager NPU kernels matching validated SFT (examples/sft/vlm/run_deepseek_v41_veomni.sh):
ATTN_IMPL=${ATTN_IMPL:-flash_attention_2}
CE_IMPL=${CE_IMPL:-chunk_loss}
RMS_NORM_IMPL=${RMS_NORM_IMPL:-torch_npu}
DSA_INDEXER_IMPL=${DSA_INDEXER_IMPL:-cann}
DSA_ATTN_IMPL=${DSA_ATTN_IMPL:-cann}
MHC_IMPL=${MHC_IMPL:-tilelang}
ENGRAM_IMPL=${ENGRAM_IMPL:-tilelang}
MOE_ROUTER_IMPL=${MOE_ROUTER_IMPL:-tilelang}
ROPE_IMPL=${ROPE_IMPL:-cann}
ROPE_VISION_IMPL=${ROPE_VISION_IMPL:-torch_npu}

# Per-family QAT enabled by default (32x32 FP8 dense/shared, FP4 routed experts, Triton KV round)
ENABLE_QAT=${ENABLE_QAT:-true}
QAT_BLOCK_SIZE=${QAT_BLOCK_SIZE:-32}
QAT_MOE_DTYPE=${QAT_MOE_DTYPE:-fp4}
if [[ "${ENABLE_QAT}" == "true" ]]; then
    LINEAR_IMPL=${LINEAR_IMPL:-"{name: qat, kwargs: {block_size: ${QAT_BLOCK_SIZE}}}"}
    GATED_MLP_IMPL=${GATED_MLP_IMPL:-"{name: qat, kwargs: {block_size: ${QAT_BLOCK_SIZE}}}"}
    MOE_IMPL=${MOE_IMPL:-"{name: qat, kwargs: {block_size: ${QAT_BLOCK_SIZE}, dtype: ${QAT_MOE_DTYPE}}}"}
    KV_ROUND_IMPL=${KV_ROUND_IMPL:-triton}
else
    LINEAR_IMPL=${LINEAR_IMPL:-eager}
    GATED_MLP_IMPL=${GATED_MLP_IMPL:-tilelang}
    MOE_IMPL=${MOE_IMPL:-fused_npu}
    KV_ROUND_IMPL=${KV_ROUND_IMPL:-none}
fi

########################### Logging ##########################################
PROJECT_NAME=${PROJECT_NAME:-deepseek_v41_grpo}
QAT_TAG=$([[ "${ENABLE_QAT}" == "true" ]] && echo "_qat" || echo "")
EXPERIMENT_NAME=${EXPERIMENT_NAME:-dsv41_geo3k_ep${EP_SIZE}_cp${CP_SIZE}_emb${EMB_SIZE}${QAT_TAG}_${SC_MODE}_colocate_async}
LOGGER=${LOGGER:-[console,wandb]}

########################### Hydra overrides ##################################
HYDRA_OVERRIDES=(
    model_engine=veomni

    # Algorithm (RLOO + Score Centering, bypass-mode REINFORCE, no ref model)
    algorithm.adv_estimator=rloo
    algorithm.gamma=1.0
    algorithm.use_kl_in_reward=false
    algorithm.rollout_correction.bypass_mode=true
    algorithm.rollout_correction.loss_type=reinforce
    algorithm.rollout_correction.rollout_is="${ROLLOUT_IS}"
    algorithm.rollout_correction.rollout_is_threshold="${ROLLOUT_IS_THRESHOLD}"
    algorithm.rollout_correction.rollout_rs=null
    algorithm.rollout_correction.score_centering=true

    # Dataset (geo3k VLM)
    data.train_files="${TRAIN_FILES}"
    data.val_files="${VAL_FILES}"
    data.return_raw_chat=true
    data.image_key=images
    data.train_batch_size="${TRAIN_BATCH_SIZE}"
    data.max_prompt_length="${MAX_PROMPT_LENGTH}"
    data.max_response_length="${MAX_RESPONSE_LENGTH}"
    data.filter_overlong_prompts=true
    data.truncation=error
    data.seed="${SEED}"

    # Model & frozen Engram
    actor_rollout_ref.nccl_timeout=3600
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.trust_remote_code=true
    actor_rollout_ref.model.use_remove_padding=true
    actor_rollout_ref.model.use_fused_kernels="${USE_FUSED_KERNELS}"
    actor_rollout_ref.model.fused_kernel_options.impl_backend="${FUSED_KERNEL_BACKEND}"
    actor_rollout_ref.model.enable_gradient_checkpointing="${GRADIENT_CHECKPOINTING}"
    +actor_rollout_ref.model.override_config.enable_engram="${ENABLE_ENGRAM}"
    +actor_rollout_ref.model.override_config.freeze_engram="${FREEZE_ENGRAM}"
    +actor_rollout_ref.model.override_config.engram_quantized="${ENGRAM_QUANTIZED}"

    # Actor optimization & Score Centering bypass-mode REINFORCE loss
    actor_rollout_ref.actor.use_kl_loss=false
    actor_rollout_ref.actor.entropy_coeff=0.0
    actor_rollout_ref.actor.calculate_entropy=true
    actor_rollout_ref.actor.optim.lr="${ACTOR_LR}"
    actor_rollout_ref.actor.optim.lr_scheduler_type="${LR_SCHEDULER_TYPE}"
    actor_rollout_ref.actor.optim.weight_decay=0.01
    actor_rollout_ref.actor.optim.clip_grad=1.0
    actor_rollout_ref.actor.optim.state_offload="${OPTIM_STATE_OFFLOAD}"
    actor_rollout_ref.actor.optim.state_offload_device_memory_fraction="${OPTIM_STATE_OFFLOAD_MEM_FRACTION}"
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.shuffle=false
    actor_rollout_ref.actor.data_loader_seed="${SEED}"
    actor_rollout_ref.actor.use_dynamic_bsz=true
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}"
    actor_rollout_ref.actor.loss_agg_mode="${LOSS_AGG_MODE}"
    actor_rollout_ref.actor.loss_scale_factor="${LOSS_SCALE_FACTOR}"
    actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode
    +actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=true
    +actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=reinforce
    +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is="${ROLLOUT_IS}"
    +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold="${ROLLOUT_IS_THRESHOLD}"
    +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs=null
    +actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering=true

    # VeOmni Actor parallelism & non-eager Ascend Stage-1 ops
    actor_rollout_ref.actor.veomni.enable_fsdp_offload="${ENABLE_FSDP_OFFLOAD}"
    actor_rollout_ref.actor.veomni.fsdp_offload_pin_memory="${FSDP_OFFLOAD_PIN_MEMORY}"
    actor_rollout_ref.actor.veomni.param_offload="${PARAM_OFFLOAD}"
    actor_rollout_ref.actor.veomni.optimizer_offload="${OPTIMIZER_OFFLOAD}"
    actor_rollout_ref.actor.veomni.expert_parallel_size="${EP_SIZE}"
    actor_rollout_ref.actor.veomni.context_parallel_size="${CP_SIZE}"
    actor_rollout_ref.actor.veomni.ulysses_parallel_size="${SP_SIZE}"
    actor_rollout_ref.actor.veomni.emb_parallel_size="${EMB_SIZE}"
    actor_rollout_ref.actor.veomni.seed="${SEED}"
    actor_rollout_ref.actor.veomni.ep_sharded_stream_load=true
    actor_rollout_ref.actor.veomni.broadcast_model_weights_from_rank0=false
    actor_rollout_ref.actor.veomni.enable_full_shard=true
    actor_rollout_ref.actor.veomni.forward_prefetch="${FORWARD_PREFETCH}"
    actor_rollout_ref.actor.veomni.enable_async_activation_offload="${ENABLE_ASYNC_ACTIVATION_OFFLOAD}"
    actor_rollout_ref.actor.veomni.activation_offload_modules="${ACTIVATION_OFFLOAD_MODULES}"
    actor_rollout_ref.actor.veomni.activation_offload_host_cache_limit_gb="${ACTIVATION_OFFLOAD_HOST_CACHE_LIMIT_GB}"
    actor_rollout_ref.actor.veomni.router_replay.mode=R3
    actor_rollout_ref.actor.veomni.attn_implementation="${ATTN_IMPL}"
    actor_rollout_ref.actor.veomni.moe_implementation="${MOE_IMPL}"
    actor_rollout_ref.actor.veomni.cross_entropy_loss_implementation="${CE_IMPL}"
    actor_rollout_ref.actor.veomni.rms_norm_implementation="${RMS_NORM_IMPL}"
    actor_rollout_ref.actor.veomni.dsa_indexer_implementation="${DSA_INDEXER_IMPL}"
    actor_rollout_ref.actor.veomni.dsa_attention_implementation="${DSA_ATTN_IMPL}"
    actor_rollout_ref.actor.veomni.mhc_implementation="${MHC_IMPL}"
    actor_rollout_ref.actor.veomni.linear_implementation="${LINEAR_IMPL}"
    actor_rollout_ref.actor.veomni.gated_mlp_implementation="${GATED_MLP_IMPL}"
    actor_rollout_ref.actor.veomni.kv_round_implementation="${KV_ROUND_IMPL}"
    actor_rollout_ref.actor.veomni.engram_implementation="${ENGRAM_IMPL}"
    actor_rollout_ref.actor.veomni.moe_router_implementation="${MOE_ROUTER_IMPL}"
    actor_rollout_ref.actor.veomni.rotary_pos_emb_implementation="${ROPE_IMPL}"
    actor_rollout_ref.actor.veomni.rotary_pos_emb_vision_implementation="${ROPE_VISION_IMPL}"
    actor_rollout_ref.actor.veomni.rms_norm_gated_implementation=eager
    actor_rollout_ref.actor.veomni.causal_conv1d_implementation=eager
    actor_rollout_ref.actor.veomni.chunk_gated_delta_rule_implementation=eager

    # vLLM-Ascend Rollout (950DT DP8/TP1/EP8, non-eager FULL_DECODE_ONLY, MXFP8/MXFP4, host-offloaded Engram)
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}"
    actor_rollout_ref.rollout.data_parallel_size="${ROLLOUT_DP}"
    actor_rollout_ref.rollout.expert_parallel_size="${ROLLOUT_EP}"
    actor_rollout_ref.rollout.enforce_eager=false
    actor_rollout_ref.rollout.free_cache_engine=true
    actor_rollout_ref.rollout.calculate_log_probs=true
    actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
    actor_rollout_ref.rollout.topk_log_probs="${TOPK_LOG_PROBS}"
    actor_rollout_ref.rollout.enable_rollout_routing_replay=true
    actor_rollout_ref.rollout.n="${ROLLOUT_N}"
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.seed="${SEED}"
    actor_rollout_ref.rollout.prompt_length="${MAX_PROMPT_LENGTH}"
    actor_rollout_ref.rollout.response_length="${MAX_RESPONSE_LENGTH}"
    actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}"
    actor_rollout_ref.rollout.max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS}"
    actor_rollout_ref.rollout.max_num_seqs="${MAX_NUM_SEQS}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL}"
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}"
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.val_kwargs.n="${VAL_ROLLOUT_N}"
    actor_rollout_ref.rollout.val_kwargs.do_sample=true
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95
    actor_rollout_ref.rollout.val_kwargs.top_k=-1
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="${ROLLOUT_UPDATE_WEIGHTS_BUCKET_MB}"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=128
    +actor_rollout_ref.rollout.engine_kwargs.vllm.quantization=deepseek_v4_fp8
    +actor_rollout_ref.rollout.engine_kwargs.vllm.tokenizer_mode=deepseek_v41
    +actor_rollout_ref.rollout.engine_kwargs.vllm.swa_bounded_replay=false
    +actor_rollout_ref.rollout.engine_kwargs.vllm.engram_config.cpu_offload=true
    +actor_rollout_ref.rollout.engine_kwargs.vllm.engram_config.dp_shared_memory=true
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.multistream_overlap_shared_expert=true
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.combine_quant_mode=4

    # Trainer (V1 colocate_async)
    trainer.use_v1=true
    trainer.v1.trainer_mode=colocate_async
    trainer.v1.colocate_async.watermark_batches="${WATERMARK_BATCHES}"
    trainer.v1.sampler.max_off_policy_threshold="${MAX_OFF_POLICY_THRESHOLD}"
    trainer.balance_batch=true
    trainer.nnodes="${NNODES}"
    trainer.n_gpus_per_node="${NPUS_PER_NODE}"
    trainer.critic_warmup=0
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    "trainer.logger=${LOGGER}"
    trainer.val_before_train="${VAL_BEFORE_TRAIN}"
    trainer.test_freq="${TEST_FREQ}"
    trainer.save_freq="${SAVE_FREQ}"
    trainer.total_epochs="${TOTAL_EPOCHS}"
    trainer.total_training_steps="${TOTAL_TRAINING_STEPS}"
)

########################### Submit Ray job ###################################
export RAY_AUTH_MODE=${RAY_AUTH_MODE:-disabled}
ray job submit \
    --address "${RAY_ADDRESS}" \
    --working-dir "${WORKING_DIR}" \
    --runtime-env "${RUNTIME_ENV}" \
    --no-wait \
    -- python3 -m verl.trainer.main_ppo \
        "${HYDRA_OVERRIDES[@]}" \
        "$@"
