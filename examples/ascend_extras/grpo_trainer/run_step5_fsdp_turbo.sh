#!/usr/bin/env bash
# GRPO | Step5 | vLLM-Ascend rollout | FSDPTurbo training | Ascend NPU
# with FSDPTurbo: https://gitcode.com/Ascend/FSDPTurbo

set -xeuo pipefail

PROJECT_NAME=${PROJECT_NAME:-GRPO-Step5}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-GRPO-Step5-FSDPTurbo}

MODEL_PATH=${MODEL_PATH:?"Set MODEL_PATH to the Hugging Face Step5 checkpoint directory"}
TRAIN_FILE=${TRAIN_FILE:?"Set TRAIN_FILE to the training parquet path"}
TEST_FILE=${TEST_FILE:-"${TRAIN_FILE}"}

NNODES=${NNODES:-1}
NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-8}

GEN_TP=${GEN_TP:-4}
FSDP_SIZE=${FSDP_SIZE:-8}
EP_SIZE=${EP_SIZE:-8}
EP_DISPATCHER=${EP_DISPATCHER:-all2all}
ENABLE_R3=${ENABLE_R3:-true}
MOE_NUM_EXPERTS=${MOE_NUM_EXPERTS:-16}
USE_SWAP_ADAMW=${USE_SWAP_ADAMW:-true}
USE_SWAP_PIN_MEMORY=${USE_SWAP_PIN_MEMORY:-False}
USE_REMOVE_PADDING=${USE_REMOVE_PADDING:-true}

max_prompt_length=${MAX_PROMPT_LENGTH:-1024}
max_response_length=${MAX_RESPONSE_LENGTH:-2048}
max_model_len=$((max_prompt_length + max_response_length))

: "${FSDPTURBO_ROOT:?Set FSDPTURBO_ROOT to the FSDPTurbo checkout path available on every Ray node}"
FSDPTURBO_ROOT=$(cd -- "${FSDPTURBO_ROOT}" && pwd -P)
if [[ ! -f "${FSDPTURBO_ROOT}/fsdp_turbo/fsdp_turbo.py" ]]; then
    printf 'Invalid FSDPTurbo checkout: %s\n' "${FSDPTURBO_ROOT}" >&2
    exit 1
fi
export PYTHONPATH="${FSDPTURBO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

ACTOR_TURBO="actor_rollout_ref.actor.fsdp_config.turbo_config"
MODEL_NAME="step5"

# Preserve FP32 residuals on decoder layers and shard FP32 norms and indexer weights separately.
FSDP_APPLY_MODULES='{model.embed_tokens:{},'\
'model.layers.\{*\}:{mp_policy:{output_dtype:null,cast_forward_inputs:false}},'\
'model.layers.\{*\}.self_attn.sparse_indexer_q_norm:{mp_policy:{output_dtype:null,cast_forward_inputs:false}},'\
'model.layers.\{*\}.self_attn.sparse_indexer_k_norm:{mp_policy:{output_dtype:null,cast_forward_inputs:false}},'\
'model.layers.\{*\}.self_attn.q_norm:{mp_policy:{param_dtype:fp32,reduce_dtype:fp32,output_dtype:null,cast_forward_inputs:false}},'\
'model.layers.\{*\}.self_attn.k_norm:{mp_policy:{param_dtype:fp32,reduce_dtype:fp32,output_dtype:null,cast_forward_inputs:false}},'\
'model.layers.\{*\}.self_attn.sparse_indexer_w:{mp_policy:{param_dtype:fp32,reduce_dtype:fp32,output_dtype:null,cast_forward_inputs:false}},'\
'model.layers.\{*\}.input_layernorm:{mp_policy:{param_dtype:fp32,reduce_dtype:fp32,output_dtype:null,cast_forward_inputs:false}},'\
'model.layers.\{*\}.post_attention_layernorm:{mp_policy:{param_dtype:fp32,reduce_dtype:fp32,output_dtype:null,cast_forward_inputs:false}},'\
'model.norm:{mp_policy:{param_dtype:fp32,reduce_dtype:fp32,output_dtype:null,cast_forward_inputs:false}},'\
'lm_head:{}}'
HOOK_MODULES="['model.layers.{*}']"
EXPERT_APPLY_MODULES="['model.layers.{*}.moe.experts']"
ROUTER_REPLAY_MODULES="['model.layers.{*}.moe']"
# Vision resblocks recompute takes effect when vision encoder freezing is disabled.
RECOMPUTE_PLAN="['model.layers.{*}','vision_model.transformer.resblocks.{*}']"

ROUTER_REPLAY_MODE="disabled"
if [[ "${ENABLE_R3}" == "true" ]]; then
    ROUTER_REPLAY_MODE="R3"
fi

USE_DEEPEP_LAYOUT=False
if [[ "${EP_DISPATCHER}" == "deepep" || "${EP_DISPATCHER}" == "custom_deepep_forward" || "${EP_DISPATCHER}" == "custom_native_deepep_mc2_forward" ]]; then
    EP_DISPATCHER="custom_deepep_forward"
    USE_DEEPEP_LAYOUT=True
fi

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False

    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size=16
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.filter_overlong_prompts=True
    data.shuffle=True
)

MODEL=(
    actor_rollout_ref.model.external_lib=fsdp_turbo.models.step.step5:register_step5_hf
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=${USE_REMOVE_PADDING}
    actor_rollout_ref.model.use_fused_kernels=False
    actor_rollout_ref.model.use_liger=False
    actor_rollout_ref.model.enable_gradient_checkpointing=False

    +actor_rollout_ref.model.override_config.attn_implementation=eager
    +actor_rollout_ref.model.override_config.prepare_for_fsdp=True
    +actor_rollout_ref.model.override_config.defer_weight_loading=True
    +actor_rollout_ref.model.override_config.freeze_vision_encoder=True
    +actor_rollout_ref.model.override_config.freeze_vision_projector=True
    +actor_rollout_ref.model.override_config.use_deepep_layout=${USE_DEEPEP_LAYOUT}
    +actor_rollout_ref.model.override_config.text_config.ops.flash_attention=ascendc
    +actor_rollout_ref.model.override_config.text_config.ops.block_sparse_attention_tnd=ascendc
    +actor_rollout_ref.model.override_config.text_config.ops.select_indexer_regions=ascendc
    +actor_rollout_ref.model.override_config.text_config.ops.csa_compress_regions=triton
    +actor_rollout_ref.model.override_config.text_config.ops.region_attention_logsumexp=triton
    +actor_rollout_ref.model.override_config.text_config.ops.rms_norm=ascendc
    +actor_rollout_ref.model.override_config.text_config.ops.rotary_mul=ascendc
    +actor_rollout_ref.model.override_config.text_config.ops.clipped_swiglu=ascendc
    +actor_rollout_ref.model.override_config.text_config.use_dsa_all_select_fast_path=True
    +actor_rollout_ref.model.override_config.text_config.use_dsa_vectorized_aux_loss=True
    +actor_rollout_ref.model.override_config.text_config.use_dsa_hybrid_prefix_fast_path=True
    +actor_rollout_ref.model.override_config.text_config.enable_dsa_aux_loss=False
)

ACTOR=(
    actor_rollout_ref.actor.strategy=fsdp_turbo
    actor_rollout_ref.actor.ppo_mini_batch_size=16
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${max_model_len}
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.entropy_coeff=0.0
    actor_rollout_ref.actor.optim.lr=1.0e-6
    actor_rollout_ref.actor.optim.weight_decay=0.0
    +actor_rollout_ref.actor.optim.override_optimizer_config.foreach=True

    +actor_rollout_ref.actor.fsdp_config.router_replay.mode=${ROUTER_REPLAY_MODE}
    actor_rollout_ref.actor.fsdp_config.fsdp_size=${FSDP_SIZE}
    actor_rollout_ref.actor.fsdp_config.model_dtype=fp32
    actor_rollout_ref.actor.fsdp_config.dtype=bfloat16
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.actor.optim.optimizer_impl=fsdp_turbo.optimizer.adamw
    actor_rollout_ref.actor.optim.optimizer=AdamW
    +actor_rollout_ref.actor.optim.override_optimizer_config.swap=${USE_SWAP_ADAMW}
    +actor_rollout_ref.actor.optim.override_optimizer_config.pin_memory=${USE_SWAP_PIN_MEMORY}
    +actor_rollout_ref.actor.optim.override_optimizer_config.swap_batch_bytes=268435456

    "+${ACTOR_TURBO}.model.model_name_or_path=${MODEL_NAME}"
    "${ACTOR_TURBO}.distributed.fully_shard_parallel_size=${FSDP_SIZE}"
    "+${ACTOR_TURBO}.distributed.data_parallel_size=1"
    "${ACTOR_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${ACTOR_TURBO}.distributed.expert_fully_shard_parallel_size=1"
    "+${ACTOR_TURBO}.distributed.expert_data_parallel_size=1"

    "${ACTOR_TURBO}.distributed.fsdp_plan.fsdp_implementation=native"
    "${ACTOR_TURBO}.distributed.fsdp_plan.param_dtype=bf16"
    "${ACTOR_TURBO}.distributed.fsdp_plan.output_dtype=bf16"
    "${ACTOR_TURBO}.distributed.fsdp_plan.reduce_dtype=fp32"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.cast_forward_inputs=True"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "${ACTOR_TURBO}.distributed.fsdp_plan.num_to_forward_prefetch=0"
    "${ACTOR_TURBO}.distributed.fsdp_plan.num_to_backward_prefetch=0"

    "+${ACTOR_TURBO}.distributed.ep_plan.dispatcher=${EP_DISPATCHER}"
    "+${ACTOR_TURBO}.distributed.ep_plan.use_swiglu=False"
    "+${ACTOR_TURBO}.distributed.ep_plan.fixed_router=False"
    "+${ACTOR_TURBO}.rl_accelerate.router_replay_plan.apply_modules=${ROUTER_REPLAY_MODULES}"
    "+${ACTOR_TURBO}.rl_accelerate.router_replay_plan.num_experts=${MOE_NUM_EXPERTS}"
    "+${ACTOR_TURBO}.distributed.ep_plan.enable_efsdp_prefetch=False"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_modules=${EXPERT_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_efsdp_modules=${EXPERT_APPLY_MODULES}"

    "+${ACTOR_TURBO}.memory.recompute=True"
    "+${ACTOR_TURBO}.memory.recompute_plan=${RECOMPUTE_PLAN}"
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.n=8
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP}
    actor_rollout_ref.rollout.dtype=bfloat16
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=0.9
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.max_model_len=${max_model_len}
    actor_rollout_ref.rollout.max_num_batched_tokens=${max_model_len}
    actor_rollout_ref.rollout.max_num_seqs=64
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.enable_prefix_caching=True
    actor_rollout_ref.rollout.enable_rollout_routing_replay=${ENABLE_R3}
    actor_rollout_ref.rollout.free_cache_engine=True
    +actor_rollout_ref.rollout.enable_sleep_mode=True
    actor_rollout_ref.rollout.gpu_memory_utilization=0.65
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.logprobs_mode=raw_logprobs
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${max_model_len}
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048
    +actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.image=1
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
    +actor_rollout_ref.rollout.engine_kwargs.vllm.generation_config=vllm
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0
)

TRAINER=(
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.logger='[console]'
    trainer.device=npu
    trainer.n_gpus_per_node=${NDEVICES_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.balance_batch=False
    trainer.total_epochs=100
    trainer.total_training_steps=100
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
)

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=${PYTHONPATH}" \
    "$@"
