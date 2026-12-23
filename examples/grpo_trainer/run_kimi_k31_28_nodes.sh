#!/usr/bin/env bash
# Kimi K3.1: 93 layers, 896 experts, top16; 28 nodes x 8 NPUs.
# Run from the Ray head container after starting the same image on every node.
set -euo pipefail

NNODES=28
NPUS_PER_NODE=8
WORLD_SIZE=$((NNODES * NPUS_PER_NODE))
ACTOR_EP=112
EXPERT_FSDP=$((WORLD_SIZE / ACTOR_EP))
ROLLOUT_TP=8
ROLLOUT_DP=28
ROLLOUT_EP=$((ROLLOUT_TP * ROLLOUT_DP))
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-112}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-112}
ROLLOUT_N=${ROLLOUT_N:-4}
STEPS=${STEPS:-50}
LR=${LR:-1e-5}
PROMPT_LENGTH=${PROMPT_LENGTH:-1024}
RESPONSE_LENGTH=${RESPONSE_LENGTH:-2048}
MAX_MODEL_LEN=$((PROMPT_LENGTH + RESPONSE_LENGTH))
MAX_NUM_SEQS=${MAX_NUM_SEQS:-16}
ROLLOUT_MAX_BATCHED_TOKENS=${ROLLOUT_MAX_BATCHED_TOKENS:-2500}
ROLLOUT_MEMORY=${ROLLOUT_MEMORY:-0.65}
ROLLOUT_KV_CACHE_BYTES=${ROLLOUT_KV_CACHE_BYTES:-2147483648}
OUTPUT=${OUTPUT:-$PWD/outputs/kimi-k31-28nodes-$(date +%Y%m%d_%H%M%S)}
OUTPUT=$(realpath -m -- "$OUTPUT")
: "${MODEL_PATH:?Set MODEL_PATH to the full Kimi K3.1 BF16 checkpoint}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the training parquet}"
: "${TEST_FILE:?Set TEST_FILE to the validation parquet}"
: "${RAY_ADDRESS:?Set RAY_ADDRESS to the existing Ray head IP:port}"
: "${HCCL_SOCKET_IFNAME:?Set HCCL_SOCKET_IFNAME to the cluster network interface}"
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
VERL_REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd -P)
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source "${CANN_ENV_SCRIPT:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
export ASCEND_CUSTOM_OPP_PATH="/opt/fla-npu-opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="/opt/fla-npu-opp/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$VERL_REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NON_MEGATRON=true RAY_USAGE_STATS_ENABLED=0
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ASCEND_ENABLE_NZ=0
export KIMI_INFER_FUSED_SITU=1
export HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=1800 HCCL_EXEC_TIMEOUT=1800

CMD=(
    python3
    -m
    verl.trainer.main_ppo
    --config-path=config
    --config-name=ppo_trainer.yaml
    model_engine=dp
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.rollout_correction.bypass_mode=False
    "data.train_files=$TRAIN_FILE"
    "data.val_files=$TEST_FILE"
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.max_prompt_length=$PROMPT_LENGTH"
    "data.max_response_length=$RESPONSE_LENGTH"
    data.filter_overlong_prompts=True
    data.filter_overlong_prompts_workers=null
    data.truncation=error
    data.image_key=images
    data.shuffle=False
    data.validation_shuffle=False
    data.trust_remote_code=True
    +data.apply_chat_template_kwargs.thinking=False
    +actor_rollout_ref.model.override_config.mm_merge_chunk_tokens=256
    "actor_rollout_ref.model.path=$MODEL_PATH"
    "actor_rollout_ref.model.tokenizer_path=$MODEL_PATH"
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    +actor_rollout_ref.model.override_config.text_config.dsa_config.implementation=ascendc
    +actor_rollout_ref.model.override_config.text_config.kda_implementation=ascendc
    +actor_rollout_ref.model.override_config.text_config.causal_conv1d_implementation=ascendc
    +actor_rollout_ref.model.override_config.text_config.situ_glu_implementation=ascendc
    +actor_rollout_ref.model.override_config.text_config.attn_res_implementation=ascendc
    +actor_rollout_ref.model.override_config.text_config.skip_kda_recompute=True
    +actor_rollout_ref.model.override_config.text_config.use_cache=False
    "actor_rollout_ref.actor.optim.lr=$LR"
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0
    actor_rollout_ref.actor.optim.weight_decay=0.01
    actor_rollout_ref.actor.optim.clip_grad=1.0
    actor_rollout_ref.actor.optim.optimizer=AdamWSwap
    actor_rollout_ref.actor.optim.optimizer_impl=fsdp_turbo.memory.swap_optimizer
    "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=null
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.use_dynamic_bsz=True
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_MODEL_LEN"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP"
    "actor_rollout_ref.rollout.data_parallel_size=$ROLLOUT_DP"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_tp_mode=data
    "actor_rollout_ref.rollout.expert_parallel_size=$ROLLOUT_EP"
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.ignore_eos=False
    "actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_MEMORY"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=$ROLLOUT_KV_CACHE_BYTES"
    actor_rollout_ref.rollout.enable_rollout_routing_replay=False
    "actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN"
    "actor_rollout_ref.rollout.max_num_seqs=$MAX_NUM_SEQS"
    "actor_rollout_ref.rollout.n=$ROLLOUT_N"
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    "actor_rollout_ref.rollout.max_num_batched_tokens=$ROLLOUT_MAX_BATCHED_TOKENS"
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.enforce_eager=False
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[4,8,16,28]'
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.max_cudagraph_capture_size=28
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=1024
    actor_rollout_ref.rollout.load_format=auto
    +actor_rollout_ref.rollout.engine_kwargs.vllm.enable_ep_weight_filter=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.distributed_timeout_seconds=1800
    +actor_rollout_ref.rollout.engine_kwargs.vllm.cpu_distributed_timeout_seconds=1800
    actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.actor.strategy=fsdp_turbo
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16
    actor_rollout_ref.actor.fsdp_config.dtype=bfloat16
    +actor_rollout_ref.actor.fsdp_config.turbo_config.model.attn_implementation=flash_attention_2
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.ignored_modules=[]'
    '++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.apply_modules={vision_tower.encoder.blocks.\{*\}:{},mm_projector:{},language_model.model.embed_tokens:{},language_model.model.layers.\{*\}.self_attn:{},language_model.model.layers.\{*\}.mlp:{},language_model.model.layers.\{*\}.block_sparse_moe:{},language_model.lm_head:{}}'
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=bf16
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=1
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.pin_memory=False
    +actor_rollout_ref.actor.fsdp_config.turbo_config.data.pin_memory=False
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.fsdp_implementation=native
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fully_shard_parallel_size=$WORLD_SIZE"
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ulysses_parallel_size=1
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.expert_parallel_size=$ACTOR_EP"
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.apply_modules=['"'"'language_model.model.layers.{*}.block_sparse_moe.experts'"'"']'
    ++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.dispatcher=custom_ep_forward_eager
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.expert_fully_shard_parallel_size=$EXPERT_FSDP"
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.apply_efsdp_modules=['"'"'language_model.model.layers.{*}.block_sparse_moe.experts'"'"']'
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.actor.fsdp_config.offload_policy=False
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.ref.strategy=fsdp_turbo
    actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16
    actor_rollout_ref.ref.fsdp_config.dtype=bfloat16
    +actor_rollout_ref.ref.fsdp_config.turbo_config.model.attn_implementation=flash_attention_2
    '+actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.ignored_modules=[]'
    '++actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.apply_modules={vision_tower.encoder.blocks.\{*\}:{},mm_projector:{},language_model.model.embed_tokens:{},language_model.model.layers.\{*\}.self_attn:{},language_model.model.layers.\{*\}.mlp:{},language_model.model.layers.\{*\}.block_sparse_moe:{},language_model.lm_head:{}}'
    actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=bf16
    actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1
    actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=1
    +actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.pin_memory=False
    +actor_rollout_ref.ref.fsdp_config.turbo_config.data.pin_memory=False
    actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.fsdp_implementation=native
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fully_shard_parallel_size=$WORLD_SIZE"
    actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.ulysses_parallel_size=1
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.expert_parallel_size=$ACTOR_EP"
    '+actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.ep_plan.apply_modules=['"'"'language_model.model.layers.{*}.block_sparse_moe.experts'"'"']'
    ++actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.ep_plan.dispatcher=custom_ep_forward_eager
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.expert_fully_shard_parallel_size=$EXPERT_FSDP"
    '+actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.ep_plan.apply_efsdp_modules=['"'"'language_model.model.layers.{*}.block_sparse_moe.experts'"'"']'
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.ref.fsdp_config.offload_policy=True
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
    actor_rollout_ref.ref.use_torch_compile=False
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.prefetch_wait_a2a=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.reuse_dispatch_splits=True
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.fixed_router=False
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.enable_ep_balance=False
    +actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.ep_plan.enable_ep_balance=False
    +actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.ep_plan.fixed_router=False
    +actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute=True
    +actor_rollout_ref.actor.fsdp_config.turbo_config.memory.swap_activation=False
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.memory.swap_activation_plan.apply_modules=["language_model.model.layers.{*}"]'
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute_plan={apply_modules:["language_model.model.layers.{*}","vision_tower.encoder.blocks.{*}"],flatten_inputs:True,swap_inputs:False}'
    actor_rollout_ref.ref.fsdp_config.wrap_policy.min_num_params=0
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$MAX_MODEL_LEN"
    "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$MAX_MODEL_LEN"
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    ++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.cpu_offload=True
    ++actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.cpu_offload=True
    trainer.critic_warmup=0
    'trainer.logger=["console"]'
    trainer.project_name=GRPO-Kimi-K31
    "trainer.experiment_name=${OUTPUT##*/}"
    "trainer.n_gpus_per_node=$NPUS_PER_NODE"
    "trainer.nnodes=$NNODES"
    trainer.balance_batch=True
    trainer.resume_mode=disable
    trainer.save_freq=-1
    "trainer.default_local_dir=$OUTPUT/checkpoints"
    trainer.test_freq=-1
    trainer.val_before_train=False
    trainer.total_epochs=100
    "trainer.total_training_steps=$STEPS"
    trainer.rollout_data_dir=null
    actor_rollout_ref.model.lora_rank=0
    actor_rollout_ref.model.use_fused_kernels=False
    +actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=128
    actor_rollout_ref.ref.fsdp_config.optimizer_offload=False
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.split_com_groups=True
    +actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.split_com_groups=True
    global_profiler.tool=null
    'global_profiler.steps=[]'
    actor_rollout_ref.actor.profiler.enable=False
    actor_rollout_ref.ref.profiler.enable=False
    actor_rollout_ref.rollout.profiler.enable=False
)

# Propagate this image's environment to workers on the existing Ray cluster.
for name in PATH PYTHONPATH LD_LIBRARY_PATH ASCEND_HOME_PATH ASCEND_OPP_PATH ASCEND_CUSTOM_OPP_PATH \
    ASCEND_RT_VISIBLE_DEVICES HCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME HCCL_OP_EXPANSION_MODE \
    HCCL_CONNECT_TIMEOUT HCCL_EXEC_TIMEOUT PYTORCH_NPU_ALLOC_CONF OMP_NUM_THREADS \
    NON_MEGATRON TOKENIZERS_PARALLELISM VLLM_USE_V2_MODEL_RUNNER VLLM_ASCEND_ENABLE_NZ \
    KIMI_INFER_FUSED_SITU RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES; do
    [[ -v $name ]] || continue
    value=${!name}; value=${value//\\/\\\\}; value=${value//\"/\\\"}
    CMD+=("++ray_kwargs.ray_init.runtime_env.env_vars.$name=\"$value\"")
done
CMD+=("++ray_kwargs.ray_init.address=$RAY_ADDRESS")
if [[ ${1:-} == --dry-run ]]; then
    printf '%q ' "${CMD[@]}"; printf '\n'
    exit 0
fi
ulimit -n 65536
ulimit -l unlimited 2>/dev/null || true
mkdir -p "$OUTPUT"
cd "$VERL_REPO_ROOT"
"${CMD[@]}" "$@" 2>&1 | tee "$OUTPUT/train.log"
