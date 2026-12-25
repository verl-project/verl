#!/usr/bin/env bash
# DeepSeek-V4.1-Flash VeOmni ↔ vLLM-Ascend weight sync & rollout log-prob diff alignment (Ascend 950DT / NPU)
#
# Reference:
#   - SFT setup: examples/sft/vlm/run_deepseek_v41_veomni.sh, examples/sft/vlm/runtime_env.yaml
#   - Alignment guide: docs/low_precision/qat.md
#   - Harness: scripts/rollout_logprob_diff.py
#
# Requirements enforced by default:
#   1. All kernels non-eager (VeOmni Ascend Stage-1 + vLLM FULL_DECODE_ONLY ACLGraph, enforce_eager=false)
#   2. Freeze Engram (VeOmni EMB=64 frozen FP8 tables, skipped in IPC weight sync; vLLM streams directly from safetensors)
#   3. R3 router replay enabled (--r3-router-replay)
#   4. QAT disabled (ENABLE_QAT=false)
#
# Usage:
#   bash examples/grpo_trainer/run_deepseek_v41_veomni_logprob_diff.sh
#
# Extra Hydra overrides can be passed as trailing CLI arguments:
#   bash examples/grpo_trainer/run_deepseek_v41_veomni_logprob_diff.sh actor_rollout_ref.rollout.response_length=512

set -xeuo pipefail

########################### Ray config #######################################
RAY_ADDRESS=${RAY_ADDRESS:-http://127.0.0.1:${RAY_DASHBOARD_PORT:-11734}}
WORKING_DIR=${WORKING_DIR:-$(pwd)}
RUNTIME_ENV=${RUNTIME_ENV:-${WORKING_DIR}/examples/grpo_trainer/runtime_env_deepseek_v41_veomni.yaml}

########################### Cluster & parallelism ############################
NNODES=${NNODES:-8}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
# VeOmni Actor parallelism (64 NPUs total: EP=16, CP=1, SP=1, EMB=64 -> DP=64)
EP_SIZE=${EP_SIZE:-16}
CP_SIZE=${CP_SIZE:-1}
SP_SIZE=${SP_SIZE:-1}
EMB_SIZE=${EMB_SIZE:-64}
# vLLM-Ascend Rollout parallelism (per-node replica: DP=8, TP=1, EP=8 -> 8 replicas across 8 nodes)
ROLLOUT_DP=${ROLLOUT_DP:-8}
ROLLOUT_TP=${ROLLOUT_TP:-1}
ROLLOUT_EP=${ROLLOUT_EP:-8}

########################### Model & rollout settings #########################
MODEL_PATH=${MODEL_PATH:-/mnt/hdfs/veomni/models/DeepSeek/DeepSeek-V4.1-Flash}
ENABLE_ENGRAM=${ENABLE_ENGRAM:-true}
FREEZE_ENGRAM=${FREEZE_ENGRAM:-true}
ENGRAM_QUANTIZED=${ENGRAM_QUANTIZED:-true}
USE_FUSED_KERNELS=${USE_FUSED_KERNELS:-true}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-true}
FORWARD_PREFETCH=${FORWARD_PREFETCH:-false}
ACTOR_FORWARD_ONLY=${ACTOR_FORWARD_ONLY:-true}

# 8 built-in QUESTIONS x ROLLOUT_N=8 = 64 sequences (1 per DP rank across 64 NPUs)
ROLLOUT_N=${ROLLOUT_N:-8}
PROMPT_LENGTH=${PROMPT_LENGTH:-1024}
RESPONSE_LENGTH=${RESPONSE_LENGTH:-1024}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-4096}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-64}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.75}
ROLLOUT_UPDATE_WEIGHTS_BUCKET_MB=${ROLLOUT_UPDATE_WEIGHTS_BUCKET_MB:-1024}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-4096}
REFIT_ROUNDS=${REFIT_ROUNDS:-1}
MAX_K3_KL=${MAX_K3_KL:-1e-2}
OUTPUT_JSON=${OUTPUT_JSON:-${WORKING_DIR}/rollout_logprob_diff_dsv41.json}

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

# QAT disabled by default (ENABLE_QAT=false)
ENABLE_QAT=${ENABLE_QAT:-false}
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

########################### Hydra overrides ##################################
HYDRA_OVERRIDES=(
    trainer.nnodes="${NNODES}"
    trainer.n_gpus_per_node="${NPUS_PER_NODE}"
    actor_rollout_ref.nccl_timeout=3600

    # Model & frozen Engram
    actor_rollout_ref.model.trust_remote_code=true
    actor_rollout_ref.model.use_remove_padding=true
    actor_rollout_ref.model.use_fused_kernels="${USE_FUSED_KERNELS}"
    actor_rollout_ref.model.enable_gradient_checkpointing="${GRADIENT_CHECKPOINTING}"
    +actor_rollout_ref.model.override_config.enable_engram="${ENABLE_ENGRAM}"
    +actor_rollout_ref.model.override_config.freeze_engram="${FREEZE_ENGRAM}"
    +actor_rollout_ref.model.override_config.engram_quantized="${ENGRAM_QUANTIZED}"

    # VeOmni Actor parallelism & non-eager Ascend Stage-1 ops
    actor_rollout_ref.actor.veomni.forward_only="${ACTOR_FORWARD_ONLY}"
    actor_rollout_ref.actor.veomni.expert_parallel_size="${EP_SIZE}"
    actor_rollout_ref.actor.veomni.context_parallel_size="${CP_SIZE}"
    actor_rollout_ref.actor.veomni.ulysses_parallel_size="${SP_SIZE}"
    actor_rollout_ref.actor.veomni.emb_parallel_size="${EMB_SIZE}"
    actor_rollout_ref.actor.veomni.ep_sharded_stream_load=true
    actor_rollout_ref.actor.veomni.broadcast_model_weights_from_rank0=false
    actor_rollout_ref.actor.veomni.enable_full_shard=true
    actor_rollout_ref.actor.veomni.forward_prefetch="${FORWARD_PREFETCH}"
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
    # Clear unused CUDA/Qwen3.5 fla defaults injected by scripts/rollout_logprob_diff.py
    actor_rollout_ref.actor.veomni.rms_norm_gated_implementation=eager
    actor_rollout_ref.actor.veomni.causal_conv1d_implementation=eager
    actor_rollout_ref.actor.veomni.chunk_gated_delta_rule_implementation=eager
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1

    # vLLM-Ascend Rollout (950DT DP8/TP1/EP8, non-eager FULL_DECODE_ONLY, MXFP8/MXFP4, host-offloaded Engram)
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}"
    actor_rollout_ref.rollout.data_parallel_size="${ROLLOUT_DP}"
    actor_rollout_ref.rollout.expert_parallel_size="${ROLLOUT_EP}"
    actor_rollout_ref.rollout.enforce_eager=false
    actor_rollout_ref.rollout.calculate_log_probs=true
    actor_rollout_ref.rollout.n="${ROLLOUT_N}"
    actor_rollout_ref.rollout.prompt_length="${PROMPT_LENGTH}"
    actor_rollout_ref.rollout.response_length="${RESPONSE_LENGTH}"
    actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}"
    actor_rollout_ref.rollout.max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS}"
    actor_rollout_ref.rollout.max_num_seqs="${MAX_NUM_SEQS}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL}"
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}"
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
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
)

########################### Submit Ray job ###################################
export RAY_AUTH_MODE=${RAY_AUTH_MODE:-disabled}
ray job submit \
    --address "${RAY_ADDRESS}" \
    --working-dir "${WORKING_DIR}" \
    --runtime-env "${RUNTIME_ENV}" \
    -- python3 scripts/rollout_logprob_diff.py \
        --backend veomni \
        --engine vllm \
        --model-path "${MODEL_PATH}" \
        --n-gpus "${NPUS_PER_NODE}" \
        --ep "${EP_SIZE}" \
        --cp "${SP_SIZE}" \
        --gen-tp "${ROLLOUT_TP}" \
        --r3-router-replay \
        --refit-rounds "${REFIT_ROUNDS}" \
        --max-k3-kl "${MAX_K3_KL}" \
        --output-json "${OUTPUT_JSON}" \
        "${HYDRA_OVERRIDES[@]}" \
        "$@"
