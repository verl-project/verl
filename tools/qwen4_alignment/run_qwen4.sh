#!/usr/bin/env bash
set -euo pipefail

# Use absolute paths so that Ray workers resolve the same files.
: "${MODEL_PATH:?Set MODEL_PATH to the Qwen4-35B-A3B checkpoint}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the training data}"
: "${TEST_FILE:?Set TEST_FILE to the validation data}"
: "${ALIGN_RUNTIME:?Set ALIGN_RUNTIME to the directory produced by prepare.py}"
runtime=$(realpath "$ALIGN_RUNTIME")
for package in vllm vllm_ascend verl fsdp_turbo; do
    test -f "$runtime/$package/__init__.py" || { echo "Missing $package in $runtime" >&2; exit 1; }
done
export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
vendor="$runtime/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
if [[ -f "$vendor/op_api/lib/libcust_opapi.so" ]]; then
    export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    export LD_LIBRARY_PATH="$vendor/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export VLLM_BATCH_INVARIANT=0 HF_DEACTIVATE_ASYNC_LOAD=1
export Q4_EXACT_EVIDENCE
Q4_EXACT_EVIDENCE=$(mktemp -d "$PWD/qwen4-evidence.XXXXXXXX")
touch "$Q4_EXACT_EVIDENCE/FAIL_ON_NONZERO"
echo "Token audit output in $Q4_EXACT_EVIDENCE"
NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-8}
NNODES=${NNODES:-1}
FSDP_SIZE=${FSDP_SIZE:-$NDEVICES_PER_NODE}
EP_SIZE=${EP_SIZE:-$NDEVICES_PER_NODE}
VP_SIZE=${VP_SIZE:-}
GEN_TP=${GEN_TP:-4}
GEN_PP=${GEN_PP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.5}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
ROLLOUT_N=${ROLLOUT_N:-5}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-50}
PROJECT_NAME=${PROJECT_NAME:-GRPO-Qwen4}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen4-alignment}
LOG_DIR=${LOG_DIR:-logs}

for path in "$MODEL_PATH/config.json" "$TRAIN_FILE" "$TEST_FILE"; do
    if [[ ! -f "$path" ]]; then
        echo "File not found: $path" >&2
        exit 1
    fi
done

model_info=$(python3 - "$MODEL_PATH/config.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    config = json.load(f)

model_type = config.get("model_type")
if model_type not in ("qwen4_exp", "qwen4_moe"):
    raise SystemExit(f"Expected qwen4_exp or qwen4_moe in {sys.argv[1]}, got {model_type!r}")

print(model_type, int(bool(config.get("text_config", {}).get("ple_layer_ids"))))
PY
)

read -r model_type has_ple <<< "$model_info"
world_size=$((NNODES * NDEVICES_PER_NODE))

if [[ -z "$VP_SIZE" ]]; then
    VP_SIZE=1
    if [[ "$has_ple" == 1 ]] && (( world_size % 8 == 0 )); then
        VP_SIZE=8
    fi
fi

for size in "$GEN_TP" "$GEN_PP" "$FSDP_SIZE" "$EP_SIZE" "$VP_SIZE"; do
    if ! [[ "$size" =~ ^[1-9][0-9]*$ ]] || (( world_size % size != 0 )); then
        echo "Parallel size $size must be positive and divide world size $world_size" >&2
        exit 1
    fi
done

if (( world_size % (GEN_TP * GEN_PP) != 0 )); then
    echo "Rollout TP x PP must divide world size $world_size" >&2
    exit 1
fi

if (( VP_SIZE > 1 && !has_ple )); then
    echo "VP_SIZE=$VP_SIZE requires ple_layer_ids in the checkpoint's text_config" >&2
    exit 1
fi

# Ray workers import the checkpoint's tokenizer and processor when unpickling them.
hf_modules_cache=$(python3 -c 'from transformers.utils import HF_MODULES_CACHE; print(HF_MODULES_CACHE)')
export PYTHONPATH="$hf_modules_cache${PYTHONPATH:+:$PYTHONPATH}"

export HCCL_CONNECT_TIMEOUT=1500
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export CPU_AFFINITY_CONF=1
export VLLM_ASCEND_TASK_QUEUE_ENABLE=1
export TASK_QUEUE_ENABLE=2
export MULTI_STREAM_MEMORY_REUSE=1
export HCCL_OP_EXPANSION_MODE=AIV

# Actor and reference use the same sharding plan.
layers='model.language_model.layers.{*}'
ple_exclusion="$layers.ple.ple_embedding"
if [[ $model_type == qwen4_moe ]]; then
    ple_exclusion+=.ngram_embedding
fi
expert_list="['${layers}.mlp.experts']"
fsdp_modules='{model.visual.blocks.\{*\}:{},model.visual.patch_embed:{},model.visual.pos_embed:{},model.language_model.embed_tokens:{},model.language_model.layers.\{*\}:{},lm_head:{}}'

model_args=(
    "actor_rollout_ref.model.path=$MODEL_PATH"
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
)

if [[ "$model_type" == qwen4_moe ]]; then
    model_args+=(+actor_rollout_ref.model.override_config.attn_implementation=sdpa)
fi

if [[ "$model_type" == qwen4_exp ]]; then
    model_args+=(
        +actor_rollout_ref.model.override_config.attn_implementation=sdpa
        +actor_rollout_ref.model.override_config.text_config.qsa_implementation=triton
        +actor_rollout_ref.model.override_config.text_config.gdn_implementation=triton
        +actor_rollout_ref.model.override_config.text_config.causal_conv1d_implementation=triton
        +actor_rollout_ref.model.override_config.text_config.use_grouped_expert_matmul=True
        +actor_rollout_ref.model.override_config.text_config.ple_embedding_on_cpu=False
    )
fi

turbo_args=()
for role in actor ref; do
    worker="actor_rollout_ref.$role"
    turbo="$worker.fsdp_config.turbo_config"

    turbo_args+=(
        "$worker.strategy=fsdp_turbo"
        "$turbo.distributed.fully_shard_parallel_size=$FSDP_SIZE"
        "$turbo.distributed.expert_parallel_size=$EP_SIZE"
        "$turbo.distributed.ulysses_parallel_size=1"
        "+$turbo.distributed.fsdp_plan.apply_modules=$fsdp_modules"
        "+$turbo.distributed.fsdp_plan.hook_modules=['$layers']"
        "+$turbo.distributed.ep_plan.apply_modules=$expert_list"
        "+$turbo.distributed.ep_plan.dispatcher=all2all"
        "+$turbo.distributed.ep_plan.use_fused_ops=True"
        "+$turbo.distributed.ep_plan.apply_efsdp_modules=$expert_list"
        "+$turbo.memory.recompute=True"
        "+$turbo.memory.recompute_plan=['$layers','model.visual.blocks.{*}']"
        "+$turbo.model.use_fused_causal_conv1d=True"
        "+$turbo.model.use_fused_gdn=True"
        "+$turbo.model.model_name_or_path=$model_type"
        "$worker.fsdp_config.reshard_after_forward=True"
        "$worker.fsdp_config.offload_policy=True"
        "$worker.fsdp_config.param_offload=True"
        "$worker.entropy_from_logits_with_chunking=True"
        "$worker.use_torch_compile=False"
    )

    if (( VP_SIZE > 1 )); then
        turbo_args+=(
            "+$turbo.distributed.vocab_parallel_size=$VP_SIZE"
            "+$turbo.distributed.vp_plan.apply_modules=['${layers}.ple.ple_embedding.ngram_embedding']"
            "+$turbo.distributed.fsdp_plan.ignored_modules=['$ple_exclusion']"
        )
    fi
done

mkdir -p "$LOG_DIR"
log_file="$LOG_DIR/${EXPERIMENT_NAME}-$(date +%Y%m%d_%H%M%S).log"

echo "Model=$MODEL_PATH ($model_type), NPU=$NNODES x $NDEVICES_PER_NODE, FSDP=$FSDP_SIZE EP=$EP_SIZE VP=$VP_SIZE, rollout TP=$GEN_TP PP=$GEN_PP"
echo "Log: $log_file"

export Q4_POLICY_STEPS="$TOTAL_TRAINING_STEPS"
ray_path=$(python3 -c 'import json, os; print(json.dumps(os.environ["PYTHONPATH"]))')
python3 -m verl.trainer.main_ppo \
    '++ray_kwargs.ray_init.address=local' \
    "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=$ray_path" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.Q4_EXACT_EVIDENCE=$Q4_EXACT_EVIDENCE" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.Q4_POLICY_STEPS=\"$Q4_POLICY_STEPS\"" \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0' \
    algorithm.rollout_correction.bypass_mode=False \
    data.seed=42 \
    data.validation_shuffle=False \
    trainer.total_epochs=30 \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    "data.train_files=$TRAIN_FILE" \
    "data.val_files=$TEST_FILE" \
    "data.train_batch_size=$TRAIN_BATCH_SIZE" \
    "data.max_prompt_length=$MAX_PROMPT_LENGTH" \
    "data.max_response_length=$MAX_RESPONSE_LENGTH" \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.image_key=images \
    data.shuffle=False \
    "${model_args[@]}" \
    "${turbo_args[@]}" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.optimizer=AdamW \
    "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$GEN_TP" \
    "actor_rollout_ref.rollout.pipeline_model_parallel_size=$GEN_PP" \
    "actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEM_UTIL" \
    "actor_rollout_ref.rollout.n=$ROLLOUT_N" \
    actor_rollout_ref.rollout.ignore_eos=False \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY \
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[4,8,12,16,24,32,48,56,64]' \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0 \
    trainer.device=npu \
    trainer.critic_warmup=0 \
    "trainer.logger=['console']" \
    "trainer.project_name=$PROJECT_NAME" \
    "trainer.experiment_name=$EXPERIMENT_NAME" \
    "trainer.n_gpus_per_node=$NDEVICES_PER_NODE" \
    "trainer.nnodes=$NNODES" \
    trainer.balance_batch=False \
    trainer.resume_mode=disable \
    trainer.val_before_train=False \
    trainer.save_freq=-1 \
    trainer.test_freq=10 \
    "trainer.total_training_steps=$TOTAL_TRAINING_STEPS" \
    "$@" 2>&1 | tee "$log_file"
