#!/usr/bin/env bash
# DeepSeek-V4.1-Flash GRPO RL training with verl + VeOmni SeedOmni (`model_engine=veomni_omni`).
# Default recipe: 16 nodes x 8 H100, QAT, R3, vLLM, AdamW (set MODULES_CONFIG to
# modules_rl_deepgemm.yaml or modules_rl_bf16.yaml for DeepGEMM FP8 or BF16).
# To switch LLM optimizer to Muon, append:
#   +actor_rollout_ref.actor.veomni_omni.module_overrides.deepseek_v41_llm.optimizer.type=muon

set -x

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RECIPE_DIR="${SCRIPT_DIR}/../veomni_omni/deepseek_v41_flash"

MODEL_PATH=${MODEL_PATH:-"/path/to/DeepSeek-V4.1-Flash"}
TRAIN_FILE=${TRAIN_FILE:-"/path/to/train.parquet"}
VAL_FILE=${VAL_FILE:-"/path/to/val.parquet"}
NNODES=${NNODES:-16}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}

MODULES_CONFIG=${MODULES_CONFIG:-"${RECIPE_DIR}/modules_rl_qat.yaml"}
TRAIN_GRAPH=${TRAIN_GRAPH:-"${RECIPE_DIR}/graph_rl_text.yaml"}

# DeepGEMM's MXFP8 linear and MXFP4 MoE kernels require Blackwell (SM100+).
# On Hopper (H100/SM90), override verl's default `deep_gemm` backend with `auto`
# so vLLM selects its SM90 MXFP8/MXFP4 kernels (Humming/Marlin/Emulation).
# Override to `deep_gemm` when running on Blackwell (SM100+).
ROLLOUT_LINEAR_BACKEND=${ROLLOUT_LINEAR_BACKEND:-"auto"}
ROLLOUT_MOE_BACKEND=${ROLLOUT_MOE_BACKEND:-"auto"}

python3 -m verl.trainer.main_ppo \
    model_engine=veomni_omni \
    algorithm.adv_estimator=grpo \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.train_batch_size=128 \
    data.max_prompt_length=4096 \
    data.max_response_length=28672 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.actor.strategy=veomni_omni \
    actor_rollout_ref.actor.pad_to_length=True \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
    actor_rollout_ref.actor.optim.optimizer=adamw \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    actor_rollout_ref.actor.veomni_omni.modules_config="${MODULES_CONFIG}" \
    actor_rollout_ref.actor.veomni_omni.train_graph="${TRAIN_GRAPH}" \
    actor_rollout_ref.actor.veomni_omni.enable_fsdp_offload=True \
    actor_rollout_ref.actor.veomni_omni.enable_async_activation_offload=True \
    actor_rollout_ref.actor.veomni_omni.activation_offload_host_cache_limit_gb=4.0 \
    actor_rollout_ref.actor.veomni_omni.pad_to_length_bucket=32768 \
    actor_rollout_ref.actor.veomni_omni.enable_full_shard=True \
    actor_rollout_ref.actor.veomni_omni.param_offload=True \
    actor_rollout_ref.actor.veomni_omni.optimizer_offload=True \
    actor_rollout_ref.actor.veomni_omni.router_replay.mode=R3 \
    actor_rollout_ref.ref.strategy=veomni_omni \
    actor_rollout_ref.ref.pad_to_length=True \
    actor_rollout_ref.ref.use_dynamic_bsz=True \
    actor_rollout_ref.ref.ppo_max_token_len_per_gpu=32768 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
    actor_rollout_ref.rollout.data_parallel_size=1 \
    actor_rollout_ref.rollout.expert_parallel_size=8 \
    actor_rollout_ref.rollout.kv_cache_dtype=fp8 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.linear_backend="${ROLLOUT_LINEAR_BACKEND}" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.moe_backend="${ROLLOUT_MOE_BACKEND}" \
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True \
    actor_rollout_ref.rollout.n=8 \
    trainer.n_gpus_per_node="${GPUS_PER_NODE}" \
    trainer.nnodes="${NNODES}" \
    trainer.total_epochs=1 \
    "$@"
