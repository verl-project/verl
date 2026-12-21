#!/usr/bin/env bash
# MiniMax M3 VL full-parameter GRPO with R3 + VeOmni SwapAdamW on an existing 4 x 8 Ascend 950DT (144G HBM) Ray cluster.
# Run once on the head node. All nodes need the same packages and shared paths.
# MODEL_PATH=/shared/m3 DATA_DIR=/shared/geo3k bash examples/grpo_trainer/run_minimax_m3_veomni.sh
# Append --cfg job --resolve to inspect the config without starting Ray or training.
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the full MiniMax M3 VL checkpoint (training EP32, not the 8-expert test model)}"
DATA_DIR=${DATA_DIR:-$HOME/data/geo3k}
TRAIN_FILE=${TRAIN_FILE:-$DATA_DIR/train.parquet}
VAL_FILE=${VAL_FILE:-$DATA_DIR/val.parquet}
RAY_ADDRESS=${RAY_ADDRESS:-auto}

# Ray workers inherit their own network interfaces and device visibility from each node.
# Forward only job-wide settings. Single quotes inside the Hydra overrides keep values
# such as "2" and comma-separated allocator options as strings.
export VERL_PLATFORM=huawei
export MODELING_BACKEND=veomni
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-ERROR}
export RAY_DEDUP_LOGS=${RAY_DEDUP_LOGS:-1}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False,segment_size_mb:256}
export MULTI_STREAM_MEMORY_REUSE=2
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-128}
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=7200
export VERL_ROLLOUT_HCCL_OP_EXPANSION_MODE=${VERL_ROLLOUT_HCCL_OP_EXPANSION_MODE:-AIV}

ray_env=()
for key in VERL_PLATFORM MODELING_BACKEND VLLM_USE_V2_MODEL_RUNNER VLLM_WORKER_MULTIPROC_METHOD \
    VLLM_LOGGING_LEVEL PYTORCH_NPU_ALLOC_CONF MULTI_STREAM_MEMORY_REUSE TASK_QUEUE_ENABLE \
    CPU_AFFINITY_CONF OMP_NUM_THREADS HCCL_BUFFSIZE HCCL_CONNECT_TIMEOUT HCCL_EXEC_TIMEOUT \
    VERL_ROLLOUT_HCCL_OP_EXPANSION_MODE; do
    ray_env+=("++ray_kwargs.ray_init.runtime_env.env_vars.$key='${!key}'")
done

# Existing Ray workers do not inherit the head node's THP policy.
# Ship only the setup hook. Set M3_DISABLE_THP=0 to keep the host default.
if [[ ${M3_DISABLE_THP:-1} == 1 ]]; then
    thp_hook="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/minimax_m3_thp.py"
    ray_env+=("++ray_kwargs.ray_init.runtime_env.py_modules=['$thp_hook']"
              "++ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=minimax_m3_thp.disable_thp")
fi

# 32 prompts x 8 responses = 256 responses per step, two PPO minibatches of 128 responses (4 per NPU).
# Actor/Ref use FSDP32 + EP32 (4 experts/NPU for 128-expert M3.1-Flash) with native VeOmni SwapAdamW CPU state offload.
# Rollout uses 1 replica across all 32 NPUs (TP8 x DP4, EP32).
python -m verl.trainer.main_ppo \
    "+ray_kwargs.ray_init.address='$RAY_ADDRESS'" \
    "${ray_env[@]}" \
    model_engine=veomni \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.norm_adv_by_std_in_grpo=True \
    algorithm.filter_groups.enable=False \
    data.gen_batch_size=null \
    "data.train_files='$TRAIN_FILE'" \
    "data.val_files='$VAL_FILE'" \
    data.train_batch_size=32 \
    data.max_prompt_length=1024 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=True \
    data.filter_overlong_prompts_workers=null \
    data.truncation=error \
    data.dataloader_num_workers=0 \
    "actor_rollout_ref.model.path='$MODEL_PATH'" \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.nccl_timeout=7200 \
    actor_rollout_ref.actor.freeze_vision_tower=True \
    actor_rollout_ref.actor.optim.optimizer=adamw \
    actor_rollout_ref.actor.optim.state_offload=cpu \
    actor_rollout_ref.actor.optim.state_offload_device_memory_fraction=0.5 \
    actor_rollout_ref.actor.optim.state_offload_pin_memory=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_scheduler_type=cosine \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.use_torch_compile=False \
    'actor_rollout_ref.actor.veomni.basic_modules=[model.language_model.embed_tokens.Embedding,model.vision_tower.MiniMaxM3VLVisionModel]' \
    actor_rollout_ref.actor.veomni.fsdp_size=32 \
    actor_rollout_ref.actor.veomni.ulysses_parallel_size=1 \
    actor_rollout_ref.actor.veomni.expert_parallel_size=32 \
    actor_rollout_ref.actor.veomni.router_replay.mode=R3 \
    actor_rollout_ref.actor.veomni.moe_implementation=fused_npu \
    actor_rollout_ref.actor.veomni.attn_implementation=flash_attention_2 \
    actor_rollout_ref.actor.veomni.minimax_sparse_attention_implementation=torch_npu \
    actor_rollout_ref.actor.veomni.rms_norm_implementation=torch_npu \
    actor_rollout_ref.actor.veomni.broadcast_model_weights_from_rank0=True \
    actor_rollout_ref.actor.veomni.ep_sharded_stream_load=False \
    actor_rollout_ref.actor.veomni.enable_full_shard=True \
    actor_rollout_ref.actor.veomni.forward_prefetch=True \
    actor_rollout_ref.actor.veomni.param_offload=True \
    actor_rollout_ref.actor.veomni.optimizer_offload=False \
    actor_rollout_ref.ref.veomni.fsdp_size=32 \
    actor_rollout_ref.ref.veomni.ulysses_parallel_size=1 \
    actor_rollout_ref.ref.veomni.expert_parallel_size=32 \
    actor_rollout_ref.ref.veomni.minimax_sparse_attention_implementation=torch_npu \
    actor_rollout_ref.ref.veomni.rms_norm_implementation=torch_npu \
    actor_rollout_ref.ref.veomni.broadcast_model_weights_from_rank0=True \
    actor_rollout_ref.ref.veomni.ep_sharded_stream_load=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=3072 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.load_format=auto \
    actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
    actor_rollout_ref.rollout.data_parallel_size=4 \
    actor_rollout_ref.rollout.expert_parallel_size=32 \
    actor_rollout_ref.rollout.pipeline_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.86 \
    actor_rollout_ref.rollout.standalone_gpu_memory_utilization=0.86 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.cudagraph_capture_sizes=null \
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config={cudagraph_mode:FULL_DECODE_ONLY}' \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.max_model_len=3072 \
    actor_rollout_ref.rollout.max_num_batched_tokens=3072 \
    actor_rollout_ref.rollout.max_num_seqs=64 \
    actor_rollout_ref.rollout.agent.num_workers=16 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=6144 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.checkpoint_engine.backend=naive \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=128 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.reasoning_parser=minimax_m3 \
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt={image:1,video:0}' \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_tp_mode=weights \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_cpu_binding=False \
    trainer.use_v1=True \
    trainer.v1.trainer_mode=sync \
    trainer.device=npu \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=4 \
    'trainer.logger=[console]' \
    trainer.project_name=verl_grpo_geo3k \
    trainer.experiment_name=minimax_m3_veomni_r3_32p \
    trainer.resume_mode=disable \
    trainer.val_before_train=False \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.total_epochs=200 \
    "$@"
