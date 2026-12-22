#!/usr/bin/env bash
# Single-node Qwen4-35B-A3B GRPO on 16 logical Ascend A3 devices.
# See docs/ascend_tutorial/en/model_support/examples/qwen4_35b_veomni.md.
set -euo pipefail

data_home=${RAY_DATA_HOME:-"$HOME/verl"}
MODEL_PATH=${MODEL_PATH:-"${HF_MODEL_PATH:-$data_home/models/Qwen4-35B-A3B}"}
TRAIN_FILE=${TRAIN_FILE:-"$data_home/datasets/dapo-math-17k/data/dapo-math-17k.parquet"}
TEST_FILE=${TEST_FILE:-"$data_home/datasets/aime/aime2025.parquet"}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-10}
TRAIN_MAX_SAMPLES=${TRAIN_MAX_SAMPLES:-10000}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen4-veomni-grpo}
# Only enable remote code after reviewing the checkpoint's Python files.
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-False}

for input in "$MODEL_PATH/config.json" "$MODEL_PATH/model.safetensors.index.json" "$TRAIN_FILE" "$TEST_FILE"; do
    if [[ ! -f "$input" || ! -r "$input" ]]; then
        echo "Missing or unreadable file: $input" >&2
        exit 1
    fi
done
MODEL_PATH=$(realpath "$MODEL_PATH")
TRAIN_FILE=$(realpath "$TRAIN_FILE")
TEST_FILE=$(realpath "$TEST_FILE")
RUN_DIR=${RUN_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/qwen4-grpo.XXXXXXXX")}
RUN_DIR=$(realpath -m "$RUN_DIR")
if [[ "$RUN_DIR/" == "$MODEL_PATH/"* || -e "$RUN_DIR/actor-config" ]]; then
    echo "Use a fresh RUN_DIR outside the model directory: $RUN_DIR" >&2
    exit 1
fi
echo "Run directory: $RUN_DIR" >&2
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

export MODELING_BACKEND=veomni USE_HUB_KERNELS=0 PYTHONUNBUFFERED=1
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$RUN_DIR/torch_extensions}"
export RAY_TMPDIR="${RAY_TMPDIR:-$RUN_DIR/ray}"
mkdir -p "$RUN_DIR" "$TORCH_EXTENSIONS_DIR" "$RAY_TMPDIR"
hf_modules_cache=$(python3 -c 'from transformers.utils import HF_MODULES_CACHE; print(HF_MODULES_CACHE)')
export PYTHONPATH="$hf_modules_cache${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1500}
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 CPU_AFFINITY_CONF=1
export VLLM_ASCEND_TASK_QUEUE_ENABLE=1 TASK_QUEUE_ENABLE=2 MULTI_STREAM_MEMORY_REUSE=1 HCCL_OP_EXPANSION_MODE=AIV

# Share the same parallelism and frozen PLE settings across actor and reference.
engine=()
for role in actor ref; do
    p="actor_rollout_ref.$role.veomni"
    engine+=(
        "$p.fsdp_size=16" "$p.expert_parallel_size=16" "$p.ple_parallel_size=16"
        "$p.freeze_ple_embeddings=True" "$p.frozen_ple_dtype=bfloat16"
        "$p.ulysses_parallel_size=1" "$p.param_offload=True" "$p.enable_fsdp_offload=False"
        "$p.attn_implementation=sdpa" "$p.moe_implementation=fused_npu"
        "$p.use_torch_compile=False" "$p.entropy_from_logits_with_chunking=True"
    )
done

# The VeOmni engine reloads hf_config_path. Keep its FP32 projection policy in a per-run config.
export MODEL_PATH RUN_DIR
python3 - <<'PY'
import json
import os
from pathlib import Path

model = Path(os.environ["MODEL_PATH"])
dst = Path(os.environ["RUN_DIR"]) / "actor-config"
config = json.loads((model / "config.json").read_text())
if config.get("model_type") != "qwen4_moe":
    raise SystemExit(f"Expected a qwen4_moe checkpoint in {model}")
dst.mkdir(exist_ok=False)
config["head_dtype"] = "float32"
(dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
if (model / "generation_config.json").is_file():
    (dst / "generation_config.json").symlink_to((model / "generation_config.json").resolve())
PY
export HCCL_BUFFSIZE=1024 PYTORCH_NPU_ALLOC_CONF=expandable_segments:False VLLM_ENGINE_READY_TIMEOUT_S=1200
export TORCH_NPU_DEVICE_CAPABILITY=8.0
ray_env=()
for key in HCCL_OP_EXPANSION_MODE HCCL_BUFFSIZE PYTORCH_NPU_ALLOC_CONF VLLM_ENGINE_READY_TIMEOUT_S TORCH_NPU_DEVICE_CAPABILITY PYTHONPATH; do
    ray_env+=("++ray_kwargs.ray_init.runtime_env.env_vars.$key=\"${!key}\"")
done

# R3 replays rollout routing decisions during the actor forward pass.
# vLLM loads the frozen tables once and preserves them when sleeping.
exec python3 -m verl.trainer.main_ppo "${ray_env[@]}" \
    model_engine=veomni algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
    "data.train_files=$TRAIN_FILE" "data.val_files=$TEST_FILE" "data.train_max_samples=$TRAIN_MAX_SAMPLES" \
    data.train_batch_size=16 data.max_prompt_length=1024 data.max_response_length=2048 \
    data.filter_overlong_prompts=True data.filter_overlong_prompts_workers=null \
    data.truncation=error data.image_key=images data.shuffle=False \
    "actor_rollout_ref.model.path=$MODEL_PATH" "actor_rollout_ref.model.trust_remote_code=$TRUST_REMOTE_CODE" \
    "actor_rollout_ref.model.hf_config_path=$RUN_DIR/actor-config" \
    actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    +actor_rollout_ref.model.override_config.head_dtype=float32 \
    "${engine[@]}" actor_rollout_ref.actor.veomni.optimizer_offload=False \
    actor_rollout_ref.actor.veomni.entropy_checkpointing=True actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.veomni.router_replay.mode=R3 \
    actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer=adamw \
    actor_rollout_ref.actor.veomni.chunk_gated_delta_rule_implementation=fla_npu \
    actor_rollout_ref.actor.veomni.causal_conv1d_implementation=triton \
    actor_rollout_ref.actor.veomni.qsa_attention_implementation=torch_npu \
    actor_rollout_ref.actor.veomni.rms_norm_gated_implementation=torch_npu \
    actor_rollout_ref.actor.optim.state_offload_device_memory_fraction=0.125 \
    actor_rollout_ref.actor.optim.state_offload=cpu \
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 actor_rollout_ref.rollout.data_parallel_size=1 \
    actor_rollout_ref.rollout.expert_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 \
    actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.calculate_log_probs=True \
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.sleep_preserve_parameter_names=["*.ple.ple_embedding.ngram_embedding.*"]' \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.50 actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.rollout.ignore_eos=False actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 actor_rollout_ref.rollout.max_model_len=3072 \
    actor_rollout_ref.rollout.free_cache_engine=True actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.enable_prefix_caching=True actor_rollout_ref.rollout.enable_rollout_routing_replay=True \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY \
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[4,8,12,16,24,32,48,56,64]' \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype=float32 \
    trainer.device=npu trainer.critic_warmup=0 "trainer.logger=['console']" \
    trainer.project_name=GRPO-Qwen4 "trainer.experiment_name=$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node=16 trainer.nnodes=1 trainer.balance_batch=False trainer.resume_mode=disable \
    trainer.val_before_train=False trainer.save_freq=-1 trainer.test_freq=-1 \
    "trainer.total_training_steps=$TOTAL_TRAINING_STEPS" "trainer.default_local_dir=$RUN_DIR/checkpoints" \
    "hydra.run.dir=$RUN_DIR/hydra" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR" \
    '+ray_kwargs.ray_init.runtime_env.env_vars.USE_HUB_KERNELS="0"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.MODELING_BACKEND="veomni"' \
    "$@"
