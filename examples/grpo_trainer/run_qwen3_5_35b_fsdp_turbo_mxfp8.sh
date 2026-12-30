#!/usr/bin/env bash
# Qwen3.5-35B-A3B GRPO on Ascend NPUs using FSDPTurbo and vLLM V2.
# Use the original BF16 checkpoint. The actor compresses weights for rollout.
#   bash examples/grpo_trainer/run_qwen3_5_35b_fsdp_turbo_mxfp8.sh --mxfp8-opt 1 --total-steps 3
# Append --cfg job to inspect the Hydra configuration without starting training.
set -euo pipefail

# Paths and batch sizes
RAY_DATA_HOME=${RAY_DATA_HOME:-"$HOME"}
MODEL_PATH=${MODEL_PATH:-"$RAY_DATA_HOME/models/Qwen3.5-35B-A3B"}
TRAIN_FILE=${TRAIN_FILE:-"$RAY_DATA_HOME/data/geo3k/train.parquet"}
TEST_FILE=${TEST_FILE:-"${VAL_FILE:-$RAY_DATA_HOME/data/geo3k/test.parquet}"}
TOTAL_STEPS=${TOTAL_STEPS:-1}
train_batch_size=128
responses_per_prompt=5
max_prompt_length=2048
max_response_length=6144
actor_micro_batch=4
old_log_prob_micro_batch=1
ref_micro_batch=2

# With two 8-device nodes, ROLLOUT_TP=1 and ROLLOUT_DP=8 give two EP8
# replicas. Set ROLLOUT_DP=16 to span both nodes with a single EP16 replica.
# Training uses independent expert meshes. For EP4/eFSDP2 on 8 devices set
# TRAIN_EP=4 TRAIN_EFSDP=2. Any remaining factor is expert data parallelism.
nodes=${NNODES:-1}
devices=${NPUS_PER_NODE:-8}
rollout_tp=${ROLLOUT_TP:-1}
rollout_dp=${ROLLOUT_DP:-$devices}
train_ep=${TRAIN_EP:-$devices}
train_efsdp=${TRAIN_EFSDP:-1}
for size in "$nodes" "$devices" "$rollout_tp" "$rollout_dp" "$train_ep" "$train_efsdp"; do
    [[ "$size" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid parallel size: $size" >&2; exit 2; }
done
world_size=$((nodes * devices))
rollout_ep=$((rollout_tp * rollout_dp))
if ((world_size % rollout_ep || world_size % (train_ep * train_efsdp) || devices % rollout_tp ||
    (devices % rollout_ep && rollout_ep % devices))); then
    echo "Check training EP x eFSDP, rollout replica size, TP and per-node device alignment" >&2
    exit 2
fi
if ((train_ep == 1 && train_efsdp > 1)); then
    echo "FSDPTurbo requires TRAIN_EP > 1 for a separate expert FSDP mesh" >&2
    exit 2
fi

# Pass unrecognized arguments through to Hydra.
opt=0
cache_bytes=null
# --mxfp8-opt 1 reuses weights after staging. Opt into early lookup separately.
linear_cache=0
weight_cache=1
expert_cache=0
overrides=()
while (($#)); do
    case "$1" in
        --mxfp8-opt) opt=${2:?expected 0 or 1}; shift 2 ;;
        --expert-pre-h2d) expert_cache=${2:?expected 0 or 1}; shift 2 ;;
        --weight-cache) weight_cache=${2:?expected 0 or 1}; shift 2 ;;
        --linear-pre-h2d) linear_cache=${2:?expected 0 or 1}; shift 2 ;;
        --cache-bytes) cache_bytes=${2:?expected bytes}; shift 2 ;;
        --total-steps) TOTAL_STEPS=${2:?expected step count}; shift 2 ;;
        *) overrides+=("$1"); shift ;;
    esac
done

for flag in "$opt" "$weight_cache" "$linear_cache" "$expert_cache"; do
    [[ "$flag" =~ ^[01]$ ]] || { echo "Expected 0 or 1, got $flag" >&2; exit 2; }
done
if (( (linear_cache || expert_cache) && (!opt || !weight_cache) )); then
    echo "Pre-H2D lookup requires --mxfp8-opt 1 and --weight-cache 1" >&2
    exit 2
fi
[[ "$TOTAL_STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive step count" >&2; exit 2; }
[[ "$cache_bytes" =~ ^(null|[1-9][0-9]*)$ ]] || { echo "Expected null or a positive byte budget" >&2; exit 2; }
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-512}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1500}"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ALLREDUCE_USE_SYMM_MEM=0

DATA_CONFIG=(
    "data.train_files='$TRAIN_FILE'"
    "data.val_files='$TEST_FILE'"
    "data.train_batch_size=${train_batch_size}"
    "data.max_prompt_length=${max_prompt_length}"
    "data.max_response_length=${max_response_length}"
    data.filter_overlong_prompts=True
    data.truncation=error
    data.image_key=images
    data.shuffle=False
)

MODEL_CONFIG=(
    "actor_rollout_ref.model.path='$MODEL_PATH'"
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
)

ALGORITHM_CONFIG=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.rollout_correction.bypass_mode=False
    algorithm.rollout_correction.loss_type=ppo_clip
)

ACTOR_CONFIG=(
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.optimizer=AdamW
    "actor_rollout_ref.actor.ppo_mini_batch_size=${train_batch_size}"
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${actor_micro_batch}"
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=28672
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.strategy=fsdp_turbo
    ++actor_rollout_ref.actor.fsdp_config.strategy=fsdp_turbo
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=bf16
    ++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.backward_prefetch_on_moe_input=False
    ++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.reuse_dispatch_splits=True
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.offload_policy=True
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
)

REF_CONFIG=(
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${ref_micro_batch}"
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384
    actor_rollout_ref.ref.strategy=fsdp_turbo
    ++actor_rollout_ref.ref.fsdp_config.strategy=fsdp_turbo
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
    actor_rollout_ref.ref.use_torch_compile=False
    actor_rollout_ref.ref.fsdp_config.offload_policy=True
    actor_rollout_ref.ref.fsdp_config.param_offload=True
)

ROLLOUT_CONFIG=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.ignore_eos=True
    "actor_rollout_ref.rollout.max_model_len=$((max_prompt_length + max_response_length))"
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${old_log_prob_micro_batch}"
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384
    actor_rollout_ref.rollout.dtype=bfloat16
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${rollout_tp}"
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6
    "actor_rollout_ref.rollout.n=${responses_per_prompt}"
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.enforce_eager=False
    # vLLM AuxOutput requires prefix caching for routed expert replay.
    actor_rollout_ref.rollout.enable_prefix_caching=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=true
    "actor_rollout_ref.rollout.data_parallel_size=${rollout_dp}"
    "actor_rollout_ref.rollout.expert_parallel_size=${rollout_ep}"
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=True
    actor_rollout_ref.rollout.max_num_seqs=320
    actor_rollout_ref.rollout.max_num_batched_tokens=16384
    '++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[4,12,24,48,64,96,128,152,182,200,256,300,320]'
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.mm_device_do_normalize=False
)

TRAINER_CONFIG=(
    "trainer.total_training_steps=$TOTAL_STEPS"
    trainer.critic_warmup=0
    'trainer.logger=[console]'
    trainer.project_name=GRPO-Qwen3_5
    "trainer.experiment_name=Qwen35-Geo3K-2K6K-MXFP8"
    "trainer.n_gpus_per_node=$devices"
    "trainer.nnodes=$nodes"
    trainer.balance_batch=True
    trainer.resume_mode=disable
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
    trainer.total_epochs=100
    +ray_kwargs.ray_init.address=local
)

REPLAY_CONFIG=(
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True
    ++actor_rollout_ref.actor.fsdp_config.router_replay.mode=R3
    '++actor_rollout_ref.actor.fsdp_config.turbo_config.rl_accelerate.router_replay_plan.apply_modules=["model.language_model.layers.{*}.mlp"]'
    ++actor_rollout_ref.actor.fsdp_config.turbo_config.rl_accelerate.router_replay_plan.num_experts=256
)

TURBO_CONFIG=()
QUANT_CONFIG=(
    actor_rollout_ref.rollout.quantization.linear=mxfp8
    actor_rollout_ref.rollout.quantization.moe=mxfp8
    'actor_rollout_ref.rollout.quantization.ignore=["re:.*[.]linear_attn[.].*"]'
)

# Keep the training and reference model partition and quantization plans in sync.
for role in actor ref; do
    turbo="actor_rollout_ref.$role.fsdp_config.turbo_config"
    TURBO_CONFIG+=(
        "++$turbo.distributed.fully_shard_parallel_size=$world_size"
        "++$turbo.distributed.expert_parallel_size=${train_ep}"
        "++$turbo.distributed.expert_fully_shard_parallel_size=${train_efsdp}"
        "++$turbo.distributed.split_com_groups=True"
        "++$turbo.distributed.ulysses_parallel_size=1"
        "++$turbo.distributed.fsdp_plan.apply_modules={model.visual.blocks.\{*\}:{},model.visual.patch_embed:{},model.visual.pos_embed:{},model.language_model.embed_tokens:{},model.language_model.layers.\{*\}:{},lm_head:{}}"
        "++$turbo.distributed.fsdp_plan.hook_modules=['model.language_model.layers.{*}']"
        "++$turbo.distributed.ep_plan.apply_modules=['model.language_model.layers.{*}.mlp.experts']"
        "++$turbo.distributed.ep_plan.dispatcher=all2all"
        "++$turbo.distributed.ep_plan.use_fused_ops=True"
        "++$turbo.distributed.ep_plan.apply_efsdp_modules=['model.language_model.layers.{*}.mlp.experts']"
        "++$turbo.memory.recompute=True"
        "++$turbo.memory.recompute_plan=['model.language_model.layers.{*}','model.visual.blocks.{*}']"
        "++$turbo.model.use_fused_causal_conv1d=True"
        "++$turbo.model.use_fused_gdn=True"
        "++$turbo.model.model_name_or_path=qwen3_5_moe"
    )
    QUANT_CONFIG+=(
        "++$turbo.quantization.quantization_plan.quant_recipe=mxfp8"
        "++$turbo.quantization.quantization_plan.quant_format=E4M3"
        "++$turbo.quantization.quantization_plan.converters=['quantize.linear.mx','quantize.moe.mx']"
        "++$turbo.quantization.quantization_plan.quant_apply_modules=['model.language_model.layers.{*}']"
        "++$turbo.quantization.quantization_plan.quant_ignored_modules=['model.language_model.layers.{*}.linear_attn.*']"
        "++$turbo.quantization.quantization_plan.enable_fsdp_low_precision_all_gather=True"
        "++$turbo.quantization.quantization_plan.fsdp_low_precision_all_gather_mode=on-demand"
    )
done

# FSDPTurbo, torchao-ascend and vLLM-Ascend must expose the optional interfaces.
if [[ "$opt" == 1 ]]; then
    QUANT_CONFIG+=(
        ++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.explicit_mxfp8_ag_quant=True
        ++actor_rollout_ref.rollout.ep_local_expert_export=True
        ++actor_rollout_ref.rollout.mxfp8_export_bf16=True
    )
    for role in actor ref; do
        engine="actor_rollout_ref.$role.fsdp_config"
        QUANT_CONFIG+=("++$engine.reuse_mxfp8_qkv_inputs=True")
        if [[ "$weight_cache" == 0 ]]; then
            continue
        fi
        if [[ "$linear_cache" == 1 ]]; then
            QUANT_CONFIG+=("++$engine.linear_pre_h2d_cache=True")
        fi
        if [[ "$expert_cache" == 1 ]]; then
            QUANT_CONFIG+=("++$engine.expert_pre_h2d_cache=True")
        fi
        QUANT_CONFIG+=(
            "++$engine.weight_quant_cache_enabled=True"
            "++$engine.weight_quant_cache_max_bytes=$cache_bytes"
        )
    done
fi

exec python3 -m verl.trainer.main_ppo \
    "${DATA_CONFIG[@]}" \
    "${MODEL_CONFIG[@]}" \
    "${ALGORITHM_CONFIG[@]}" \
    "${ACTOR_CONFIG[@]}" \
    "${REF_CONFIG[@]}" \
    "${ROLLOUT_CONFIG[@]}" \
    "${TRAINER_CONFIG[@]}" \
    "${REPLAY_CONFIG[@]}" \
    "${TURBO_CONFIG[@]}" \
    "${QUANT_CONFIG[@]}" \
    "${overrides[@]}"
