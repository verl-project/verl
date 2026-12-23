#!/usr/bin/env bash
# DeepSeek-V4.1 Multimodal SFT via VeOmniEngine + Ray (Ascend 950DT / NPU)
#
# Submits `verl.trainer.sft_trainer_ray` to an existing Ray cluster via `ray job submit`.
# Operator backends default to Ascend Stage-1 non-eager kernels (CANN + tile_kernels).
#
# Usage:
#   # Full 40-layer run (default: 8 nodes x 8 NPUs, EP=16, CP=2, EMB=64):
#   bash examples/sft/vlm/run_deepseek_v41_veomni.sh
#
#   # Layer-pruned debug run (2 layers):
#   NUM_HIDDEN_LAYERS=2 TOTAL_TRAINING_STEPS=5 \
#     bash examples/sft/vlm/run_deepseek_v41_veomni.sh
#
# Extra Hydra overrides can be passed as trailing CLI arguments:
#   bash examples/sft/vlm/run_deepseek_v41_veomni.sh trainer.total_training_steps=10 optim.lr=2e-5
#
# Note: Do NOT set HCCL_NPU_SOCKET_PORT_RANGE=auto on CANN 9.2.1 / Ascend 950; leaving it
# unset uses default port 16666 on both sides so intra-node EP=8/16 P2P channels connect.

set -xeuo pipefail

########################### Ray config #######################################
RAY_ADDRESS=${RAY_ADDRESS:-http://127.0.0.1:${RAY_DASHBOARD_PORT:-11377}}
WORKING_DIR=${WORKING_DIR:-$(pwd)}
RUNTIME_ENV=${RUNTIME_ENV:-${WORKING_DIR}/examples/sft/vlm/runtime_env.yaml}

########################### Cluster & parallelism ############################
NNODES=${NNODES:-8}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
EP_SIZE=${EP_SIZE:-16}
# DeepSeek-V4.1 uses DSA Context Parallel (`CP_SIZE`, mutually exclusive with `SP_SIZE > 1`).
CP_SIZE=${CP_SIZE:-2}
SP_SIZE=${SP_SIZE:-1}
# Engram ExtraParallel size (`emb` mesh axis); requires ENABLE_ENGRAM=true.
# FP8 n-gram weight_scale has dim-1 = head_dim // 32 = 8, so emb_fsdp = world_size / EMB_SIZE
# must divide 8 (on 64 NPUs: EMB_SIZE in {8, 16, 32, 64}; EMB_SIZE=64 -> emb_fsdp=1, zero FSDP
# all-gather and ~1.48 GiB/table; use EMB_SIZE=8 for strictly intra-node Emb All-to-All).
EMB_SIZE=${EMB_SIZE:-64}

########################### Model & dataset ##################################
MODEL_PATH=${MODEL_PATH:-/mnt/hdfs/veomni/models/DeepSeek/DeepSeek-V4.1-Flash}
# Empty ("") runs the full 40-layer model; set NUM_HIDDEN_LAYERS=2 for fast layer-pruned debugging.
NUM_HIDDEN_LAYERS=${NUM_HIDDEN_LAYERS-}
ENABLE_ENGRAM=${ENABLE_ENGRAM:-true}
FREEZE_ENGRAM=${FREEZE_ENGRAM:-true}
ENGRAM_QUANTIZED=${ENGRAM_QUANTIZED:-true}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-true}

########################### Memory optimizations #############################
# Optimizer state offload: "none" (on-device) or "cpu" (VeOmni SwapAdamW host streaming).
OPTIM_STATE_OFFLOAD=${OPTIM_STATE_OFFLOAD:-cpu}
# Fraction of live free NPU memory SwapAdamW may use per streamed batch (0.5 leaves headroom for 40-layer full runs).
OPTIM_STATE_OFFLOAD_MEM_FRACTION=${OPTIM_STATE_OFFLOAD_MEM_FRACTION:-0.5}
# Disable FSDP2 next-layer forward all-gather prefetch to save ~2.2 GiB peak HBM on 40-layer runs.
FORWARD_PREFETCH=${FORWARD_PREFETCH:-false}
# Async activation offload to pinned host memory (auto-discovers _no_split_modules when [] ).
ENABLE_ASYNC_ACTIVATION_OFFLOAD=${ENABLE_ASYNC_ACTIVATION_OFFLOAD:-false}
ACTIVATION_OFFLOAD_MODULES=${ACTIVATION_OFFLOAD_MODULES:-[]}
ACTIVATION_OFFLOAD_HOST_CACHE_LIMIT_GB=${ACTIVATION_OFFLOAD_HOST_CACHE_LIMIT_GB:-32.0}

TRAIN_FILES=${TRAIN_FILES:-/mnt/hdfs/wuxibin_wl/dataset/llamafactory/pokemon-gpt4o-captions/train.parquet}
VAL_FILES=${VAL_FILES:-/mnt/hdfs/wuxibin_wl/dataset/llamafactory/pokemon-gpt4o-captions/test.parquet}

########################### Training hyperparams #############################
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
MICRO_BATCH_SIZE_PER_GPU=${MICRO_BATCH_SIZE_PER_GPU:-1}
MAX_LENGTH=${MAX_LENGTH:-2048}
MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU:-4096}
USE_DYNAMIC_BSZ=${USE_DYNAMIC_BSZ:-true}
USE_FUSED_KERNELS=${USE_FUSED_KERNELS:-true}
LR=${LR:-1e-5}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-10}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-100}
TEST_FREQ=${TEST_FREQ:-5}
SAVE_FREQ=${SAVE_FREQ:--1}
RESUME_MODE=${RESUME_MODE:-auto}

########################### Operator backends (Ascend Stage-1) ###############
# Verified non-eager NPU rows (VeOmni OP_REGISTRY):
#   attention/standard          -> flash_attention_2
#   rms_norm/{standard,unweighted} -> torch_npu
#   rope/{deepseek_v4,full,partial,wan} -> eager
#     (torch_npu registered but segfaults in aclnnInplacePartialRotaryMulGetWorkspaceSize
#      on Ascend 950PR / CANN 9.2.1 during first forward; only non-eager rope backend today)
#   dsa_attention/deepseek_v4   -> cann
#   dsa_indexer/deepseek_v41    -> cann
#   moe_experts/standard        -> fused_npu
#   cross_entropy_loss/standard -> chunk_loss
#   mhc/{pre,post,head,collapse}-> tilelang (tile_kernels)
#   gated_mlp/standard          -> tilelang (tile_kernels)
#   engram/gate                 -> tilelang (tile_kernels)
#   moe_router/deepseek_v41     -> tilelang (tile_kernels)
ATTN_IMPL=${ATTN_IMPL:-flash_attention_2}
CE_IMPL=${CE_IMPL:-chunk_loss}
RMS_NORM_IMPL=${RMS_NORM_IMPL:-torch_npu}
DSA_INDEXER_IMPL=${DSA_INDEXER_IMPL:-cann}
DSA_ATTN_IMPL=${DSA_ATTN_IMPL:-cann}
MHC_IMPL=${MHC_IMPL:-tilelang}
ENGRAM_IMPL=${ENGRAM_IMPL:-tilelang}
MOE_ROUTER_IMPL=${MOE_ROUTER_IMPL:-tilelang}
# Override with ROPE_IMPL=torch_npu once InplacePartialRotaryMul is fixed on this stack.
ROPE_IMPL=${ROPE_IMPL:-eager}
ROPE_VISION_IMPL=${ROPE_VISION_IMPL:-eager}

# Per-family QAT toggle (Ascend NPU TileLang FP8/FP4 quantizers).
# DeepSeek-V4.1 uses 32x32 FP8 blocks for dense/shared projections and FP4 for routed experts.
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

PROJECT_NAME=${PROJECT_NAME:-deepseek_v41_sft}
LAYER_TAG=${NUM_HIDDEN_LAYERS:+${NUM_HIDDEN_LAYERS}layer}
LAYER_TAG=${LAYER_TAG:-full40layer}
QAT_TAG=$([[ "${ENABLE_QAT}" == "true" ]] && echo "_qat" || echo "")
EXPERIMENT_NAME=${EXPERIMENT_NAME:-dsv41_${NNODES}n_${NPUS_PER_NODE}npu_ep${EP_SIZE}_cp${CP_SIZE}_emb${EMB_SIZE}_${LAYER_TAG}_stage1${QAT_TAG}}
CKPT_DIR=${CKPT_DIR:-/mnt/hdfs/wuxibin_wl/checkpoint/${PROJECT_NAME}/${EXPERIMENT_NAME}}

########################### Hydra args #######################################
MODEL_ARGS=(
    model.path="${MODEL_PATH}"
    model.trust_remote_code=true
    model.use_remove_padding=true
    model.use_fused_kernels="${USE_FUSED_KERNELS}"
    model.enable_gradient_checkpointing="${GRADIENT_CHECKPOINTING}"
    +model.override_config.enable_engram="${ENABLE_ENGRAM}"
    +model.override_config.freeze_engram="${FREEZE_ENGRAM}"
    +model.override_config.engram_quantized="${ENGRAM_QUANTIZED}"
)
if [[ -n "${NUM_HIDDEN_LAYERS}" ]]; then
    MODEL_ARGS+=(+model.override_config.num_hidden_layers="${NUM_HIDDEN_LAYERS}")
fi

ENGINE_ARGS=(
    engine=veomni
    optim=veomni
    engine.expert_parallel_size="${EP_SIZE}"
    engine.context_parallel_size="${CP_SIZE}"
    engine.ulysses_parallel_size="${SP_SIZE}"
    engine.emb_parallel_size="${EMB_SIZE}"
    engine.ep_sharded_stream_load=true
    engine.enable_full_shard=true
    engine.forward_prefetch="${FORWARD_PREFETCH}"
    engine.enable_async_activation_offload="${ENABLE_ASYNC_ACTIVATION_OFFLOAD}"
    engine.activation_offload_modules="${ACTIVATION_OFFLOAD_MODULES}"
    engine.activation_offload_host_cache_limit_gb="${ACTIVATION_OFFLOAD_HOST_CACHE_LIMIT_GB}"
    engine.attn_implementation="${ATTN_IMPL}"
    engine.moe_implementation="${MOE_IMPL}"
    engine.cross_entropy_loss_implementation="${CE_IMPL}"
    engine.rms_norm_implementation="${RMS_NORM_IMPL}"
    engine.dsa_indexer_implementation="${DSA_INDEXER_IMPL}"
    engine.dsa_attention_implementation="${DSA_ATTN_IMPL}"
    engine.mhc_implementation="${MHC_IMPL}"
    engine.linear_implementation="${LINEAR_IMPL}"
    engine.gated_mlp_implementation="${GATED_MLP_IMPL}"
    engine.kv_round_implementation="${KV_ROUND_IMPL}"
    engine.engram_implementation="${ENGRAM_IMPL}"
    engine.moe_router_implementation="${MOE_ROUTER_IMPL}"
    engine.rotary_pos_emb_implementation="${ROPE_IMPL}"
    engine.rotary_pos_emb_vision_implementation="${ROPE_VISION_IMPL}"
    optim.lr="${LR}"
    optim.state_offload="${OPTIM_STATE_OFFLOAD}"
    optim.state_offload_device_memory_fraction="${OPTIM_STATE_OFFLOAD_MEM_FRACTION}"
)

DATA_ARGS=(
    data.train_files="${TRAIN_FILES}"
    data.val_files="${VAL_FILES}"
    data.train_batch_size="${TRAIN_BATCH_SIZE}"
    data.micro_batch_size_per_gpu="${MICRO_BATCH_SIZE_PER_GPU}"
    data.use_dynamic_bsz="${USE_DYNAMIC_BSZ}"
    data.max_length="${MAX_LENGTH}"
    data.max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}"
    data.truncation=right
    data.ignore_input_ids_mismatch=true
    data.num_workers=4
)

LOGGER=${LOGGER:-[console]}

TRAINER_ARGS=(
    trainer.nnodes="${NNODES}"
    trainer.n_gpus_per_node="${NPUS_PER_NODE}"
    trainer.total_epochs="${TOTAL_EPOCHS}"
    trainer.total_training_steps="${TOTAL_TRAINING_STEPS}"
    trainer.test_freq="${TEST_FREQ}"
    trainer.save_freq="${SAVE_FREQ}"
    trainer.resume_mode="${RESUME_MODE}"
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.default_local_dir="${CKPT_DIR}"
    "trainer.logger=${LOGGER}"
)

########################### Submit Ray job ###################################
export RAY_AUTH_MODE=${RAY_AUTH_MODE:-disabled}
ray job submit \
    --address "${RAY_ADDRESS}" \
    --working-dir "${WORKING_DIR}" \
    --runtime-env "${RUNTIME_ENV}" \
    --no-wait \
    -- python3 -m verl.trainer.sft_trainer_ray \
        "${MODEL_ARGS[@]}" \
        "${ENGINE_ARGS[@]}" \
        "${DATA_ARGS[@]}" \
        "${TRAINER_ARGS[@]}" \
        "$@"
