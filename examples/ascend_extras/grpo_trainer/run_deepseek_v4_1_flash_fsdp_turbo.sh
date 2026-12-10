#!/usr/bin/env bash
# GRPO | DeepSeek-V4.1-Flash | vLLM rollout | FSDPTurbo training | Ascend NPU
# with FSDPTurbo: https://gitcode.com/Ascend/FSDPTurbo
#
# DeepSeek-V4.1 keeps its own training model (host-offload Engram tables, packed
# expert tensors, packed-TND attention). This recipe drives it through the
# `fsdp_turbo_dsv41` engine:
#
#   * every micro-batch is one packed TND token stream; the KV-AllGather
#     context-parallel group cuts it inside the model and re-gathers the local
#     log-probs;
#   * the chunked log-prob head keeps the [tokens, 129280] fp32 logits out of
#     HBM, and the ref engine computes its log-probs with the same head;
#   * parameters and gradients stay on the device while AdamWSwapSafe keeps the
#     Adam moments on the host. The host moments cannot be restored yet, so
#     trainer.save_freq must stay -1.
#
# Prerequisites:
#   * FSDPTurbo with the DeepSeek-V4.1 packed-TND runtime
#     (`fsdp_turbo.distributed.context_parallel.kv_allgather.tnd`) on every Ray
#     node; set FSDPTURBO_ROOT to that checkout.
#   * The Ascend fused operator packages that back the `ops` map and the
#     `use_fused_clipped_swiglu` switch below must be installed into the image.
#     Stage the packages in one directory and install them once per node
#     (CANN 9.3, aarch64):
#       bash cann-ops-transformer-custom_exp_linux-aarch64.run -q
#       bash cann-ops-transformer-custom_li_linux-aarch64.run -q
#       bash compressor_grad_A3_910_93_cann920.run -q
#       pip install --no-index --no-deps cann_ops_transformer_custom-1.0.0-py3-none-any.whl \
#                                        cann_ops_transformer_custom_li-1.0.0-py3-none-any.whl
#     The wheels' JIT builder also needs two ACL handle typedefs that their
#     acl_shim header predates; append them once, behind a guard, to
#     <site-packages>/cann_ops_transformer_custom/common/acl_shim/acl/acl_base.h:
#       #ifndef ACL_BASE_RT_TYPEDEF_SHIM_1204
#       #define ACL_BASE_RT_TYPEDEF_SHIM_1204
#       typedef void *aclmdlRITask;
#       typedef void *aclrtCntNotify;
#       #endif
#     The .run installers only drop the kernels under $ASCEND_OPP_PATH/vendors;
#     the environment section below adds those vendor directories to the aclnn
#     loader search path. Without the packages, drop the `ops` map and the
#     `use_fused_clipped_swiglu` switch to run the eager implementations.
#   * The checkpoint ships its own tokenizer files. No tokenizer_path is
#     needed: the DeepSeek-V4.x Continuous Token builder renders the prompts
#     (`deepseek_v41` resolves to it through config.json model_type).
#
# Multi-node: run this command on every node with these variables injected by
# your job scheduler or launcher:
#   NNODES     total number of nodes (default 4: this recipe's size)
#   NODE_RANK  0-based index of this node
#   HEAD_HOST  address of rank 0 (rank 0 may omit it and uses LOCAL_IP)
#   LOCAL_IP   this node's inter-node address (required for multi-node)
# Rank 0 starts the Ray head and the trainer, the other ranks join it and idle;
# NNODES=1 skips this bootstrap. To attach to an existing Ray cluster, set
# RAY_ADDRESS=<head>:<port> instead (the bootstrap is skipped; run this
# command on the driver node only). When the inter-node NIC is not the
# default one, also inject GLOO_SOCKET_IFNAME / HCCL_SOCKET_IFNAME /
# HCCL_IF_IP.

set -xeuo pipefail

########################### user-adjustable ###########################
PROJECT_NAME=${PROJECT_NAME:-GRPO-DeepSeekV41}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-GRPO-DeepSeekV41-Flash}

MODEL_PATH=${MODEL_PATH:-/models/DeepSeek-V4.1-Flash-BF16}
TRAIN_FILE=${TRAIN_FILE:-/datasets/dapo-math-17k.parquet}
TEST_FILE=${TEST_FILE:-/datasets/dapo-math-17k.parquet}
CKPTS_DIR=${CKPTS_DIR:-${PWD}/ckpts/${PROJECT_NAME}/${EXPERIMENT_NAME}}

# 4 nodes x 16 chips = 64 trainer ranks (FSDP 64 / TP 1 / EP 64), 64 rollout
# ranks (TP 8 x DP 8, EP 64) and a 4-way KV-AllGather context-parallel group.
NNODES=${NNODES:-4}
NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-16}
FSDP_SIZE=${FSDP_SIZE:-64}
TP_SIZE=${TP_SIZE:-1}
EP_SIZE=${EP_SIZE:-64}
EFSDP_SIZE=${EFSDP_SIZE:-1}
GEN_TP=${GEN_TP:-8}
# One logical rollout engine over all 64 chips: TP 8 x DP 8, EP 64. Expert
# parallelism spans TP x DP, so each rank holds 384/64 experts; a smaller EP
# would multiply the per-die expert weights 8x and no longer fit in HBM.
GEN_DP=${GEN_DP:-8}
GEN_EP=${GEN_EP:-64}
CP_SIZE=${CP_SIZE:-4}

TRAIN_BSZ=${TRAIN_BSZ:-64}
SAMPLE_N=${SAMPLE_N:-8}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-2048}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-6144}
TOTAL_STEPS=${TOTAL_STEPS:-100}
LR=${LR:-5e-6}
KL_COEF=${KL_COEF:-0.001}

# Dynamic per-GPU token budget of the two trainer log-prob paths. The ref
# engine onloads its offloaded parameters once per micro-batch, so its budget
# keeps the whole rollout batch in a single micro-batch.
ACTOR_DYN_TOKEN_BUDGET=${ACTOR_DYN_TOKEN_BUDGET:-12288}
REF_DYN_TOKEN_BUDGET=${REF_DYN_TOKEN_BUDGET:-24576}

# Explicit KV pool in bytes; vllm-ascend ignores gpu_memory_utilization when
# it is set. Decode runs in FULL_DECODE_ONLY ACL graphs with the capture sizes
# below (they also bound the graph memory next to the training engine).
KV_CACHE_BYTES=${KV_CACHE_BYTES:-2073741824}
CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-[1,2,4,8,16,24,32,48,64,80,96,112,128]}
CACHE_ROOT=${CACHE_ROOT:-${TMPDIR:-/tmp}/verl_dsv41_cache}
RAY_PORT=${RAY_PORT:-6390}
RAY_OBJ_STORE_BYTES=${RAY_OBJ_STORE_BYTES:-8000000000}
########################### end user-adjustable ###########################

max_model_len=$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))

########################### environment ###########################
# Per-host compile caches: multi-node jobs must never share one Triton /
# Inductor directory (concurrent compiles corrupt it).
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-${CACHE_ROOT}/triton/$(hostname)}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-${CACHE_ROOT}/torchinductor/$(hostname)}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-${CACHE_ROOT}/torch_extensions/$(hostname)}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-${CACHE_ROOT}/vllm/$(hostname)}
mkdir -p "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}" "${VLLM_CACHE_ROOT}"
ulimit -n 1048576 2>/dev/null || ulimit -n 655350 2>/dev/null || true

# Ascend runtime
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 $((NDEVICES_PER_NODE - 1)))}
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export HCCL_CONNECT_TIMEOUT=1500
export HCCL_EXEC_TIMEOUT=3600
export HCCL_ASYNC_ERROR_HANDLING=0
# Inter-node NIC/IP come from the environment (GLOO_SOCKET_IFNAME /
# HCCL_SOCKET_IFNAME / HCCL_IF_IP); see the header.
# HCCL_*_SOCKET_PORT_RANGE is deliberately not pinned here: verl's
# get_ppo_ray_runtime_env() forwards "auto" to every worker (HCCL then
# picks disjoint ports per process, so the colocated rollout engine and the
# training CP group do not collide with EI0020), and it suppresses that
# default whenever the launcher already exports the variable.
export HCCL_BUFFSIZE=1024
export ASCEND_CONNECT_TIMEOUT=10000
export ASCEND_TRANSFER_TIMEOUT=10000
# torch_npu reports no device capability by default; dynamo's TMA probe compares
# it with (9, 0) and raises TypeError. 8.0 keeps the CUDA-only TMA branch off
# (Ascend has no TMA); it only affects compile feature detection.
export TORCH_NPU_DEVICE_CAPABILITY=8.0

# vLLM / vllm-ascend
export VLLM_VERSION=${VLLM_VERSION:-0.30.0}
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export TASK_QUEUE_ENABLE=1
# verl / FSDPTurbo switches of this recipe
export VERL_DISABLE_THP=1                 # large anonymous host buffers: skip kernel THP stalls
export VERL_LOGGING_LEVEL=INFO
export VLLM_LOGGING_LEVEL=INFO
export VERL_DSV41_LOCAL_EXPERT_EXPORT=1  # colocated sync: stream this rank's expert shard
export FSDP_TURBO_CMP_MASK_MODE_WITHOUT_KV=3  # 910B/A2/A3 mask mode; A5 needs 0

# The fused operator .run installers drop their aclnn libraries under
# $ASCEND_OPP_PATH/vendors/<vendor> without registering them. The wheels' JIT
# extension resolves aclnn symbols only through ASCEND_CUSTOM_OPP_PATH and
# LD_LIBRARY_PATH (aclnn_common.h: TryLoadCustOpApiFromEnv), so expose every
# installed vendor.
VENDORS=""
VENDOR_LIBS=""
for vendor in custom_exp_transformer custom_li_transformer custom_transformer; do
    vendor_root="${ASCEND_OPP_PATH:-}/vendors/${vendor}"
    [[ -f "${vendor_root}/op_api/lib/libcust_opapi.so" ]] || continue
    VENDORS=${VENDORS:+${VENDORS}:}${vendor_root}
    VENDOR_LIBS=${VENDOR_LIBS:+${VENDOR_LIBS}:}${vendor_root}/op_api/lib
done
if [[ -n "${VENDORS}" ]]; then
    export ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH:+${ASCEND_CUSTOM_OPP_PATH}:}${VENDORS}
    export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${VENDOR_LIBS}
fi

# Ray: keep the object store small (the Engram tables and the host-swapped
# optimizer moments own the host memory) and disable dashboard/usage stats.
export RAY_PORT RAY_OBJ_STORE_BYTES
export RAY_AUTH_MODE=disabled
export RAY_memory_usage_threshold=0.99
export RAY_memory_monitor_refresh_ms=1000

########################### FSDPTurbo checkout ###########################
: "${FSDPTURBO_ROOT:?Set FSDPTURBO_ROOT to the FSDPTurbo checkout path available on every Ray node}"
FSDPTURBO_ROOT=$(cd -- "${FSDPTURBO_ROOT}" && pwd -P)
if [[ ! -f "${FSDPTURBO_ROOT}/fsdp_turbo/fsdp_turbo.py" ||
      ! -f "${FSDPTURBO_ROOT}/fsdp_turbo/models/deepseek/deepseek_v41/adapter.py" ]]; then
    printf 'Invalid FSDPTurbo checkout: %s\n' "${FSDPTURBO_ROOT}" >&2
    exit 1
fi
export PYTHONPATH="${FSDPTURBO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

########################### shared turbo config values ###########################
ACTOR_TURBO="actor_rollout_ref.actor.fsdp_config.turbo_config"
REF_TURBO="actor_rollout_ref.ref.fsdp_config.turbo_config"

# Module names as seen by FSDPTurbo: the adapter wraps the backbone as `model`
# (embed / layers.{N} / norm / head). The pre-FSDP hook moves the Engram tables
# to immutable host storage and adds them to ignored_modules, so covering
# `model.layers.{*}` here is safe.
FSDP_APPLY_MODULES='{model.embed:{},model.layers.\{*\}:{},model.norm:{},model.head:{}}'

HOOK_MODULES="['model.layers.{*}']"
EXPERT_APPLY_MODULES="['model.layers.{*}.ffn.experts']"
RECOMPUTE_PLAN="['model.layers.{*}']"

# Vision tower/aligner sit outside the FSDP plan: list them in
# fsdp_plan.ignored_modules so the engine moves them to the compute device (and
# freezes them there). Text-only batches still instantiate the tower, so the
# entries and the VL agent loop below are applied unconditionally; real image
# arms need CP_SIZE=1 (packed-TND CP>1 cannot cut image spans yet).
VISION_IGNORED="['model.vision','model.aligner']"

# All 9 fused-op pins. dispatch_op does not fall back on an explicit pin: a
# missing backend raises at the first call (step 1, ~50 min in), so keep this
# map in sync with the installed vendors.
OPS_MAP="{mhc_post: ascendc, mhc_pre_sinkhorn_premix: ascendc, clipped_swiglu: ascendc, compressor: ascendc, inplace_rope: ascendc, engram_gate: eager, lightning_indexer_v2: ascendc, sparse_lightning_indexer: ascendc, partial_rope: ascendc}"

########################### parameter arrays ###########################
DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False

    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size=${TRAIN_BSZ}
    data.val_batch_size=8
    data.max_prompt_length=${MAX_PROMPT_LEN}
    data.max_response_length=${MAX_RESPONSE_LEN}
    data.filter_overlong_prompts=False
    data.truncation='error'
    data.shuffle=False
    +data.apply_chat_template_kwargs.enable_thinking=false
)

MODEL=(
    actor_rollout_ref.model.path=${MODEL_PATH}
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    # fsdp_turbo_dsv41 computes log-probs with its own chunked head; the
    # upstream default (True) routes through the fused-kernel path and
    # raises at the first rollout log-prob computation.
    actor_rollout_ref.model.use_fused_kernels=False
)

ACTOR=(
    actor_rollout_ref.actor.strategy=fsdp_turbo_dsv41

    actor_rollout_ref.actor.optim.lr=${LR}
    actor_rollout_ref.actor.optim.optimizer_impl=verl.workers.engine.fsdp.utils.dsv41_swap_optim
    actor_rollout_ref.actor.optim.optimizer=AdamWSwapSafe
    "actor_rollout_ref.actor.optim.override_optimizer_config={mem_fraction_static: 0.5}"

    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BSZ}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_DYN_TOKEN_BUDGET}

    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=${KL_COEF}
    actor_rollout_ref.actor.entropy_coeff=0
    # Entropy from chunked logits with checkpointing: the full [tokens, vocab]
    # entropy tensor never materializes.
    "++actor_rollout_ref.actor.entropy_checkpointing=True"
    "++actor_rollout_ref.actor.entropy_from_logits_with_chunking=True"
    actor_rollout_ref.actor.use_torch_compile=False

    # Parameters and gradients stay on the device; the host-swap optimizer owns
    # the moments, so all three verl offload switches are off.
    actor_rollout_ref.actor.fsdp_config.offload_policy=False
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False

    "${ACTOR_TURBO}.distributed.fully_shard_parallel_size=${FSDP_SIZE}"
    "${ACTOR_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
    "${ACTOR_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${ACTOR_TURBO}.distributed.expert_fully_shard_parallel_size=${EFSDP_SIZE}"
    "${ACTOR_TURBO}.distributed.ulysses_parallel_size=1"
    "+${ACTOR_TURBO}.distributed.kv_allgather_parallel_size=${CP_SIZE}"

    "+${ACTOR_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.cast_forward_inputs=False"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.pin_memory=false"
    "++${ACTOR_TURBO}.distributed.fsdp_plan.ignored_modules=${VISION_IGNORED}"
    "${ACTOR_TURBO}.distributed.fsdp_plan.output_dtype=null"
    "${ACTOR_TURBO}.distributed.fsdp_plan.reduce_dtype=bf16"

    "+${ACTOR_TURBO}.distributed.ep_plan.apply_modules=${EXPERT_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.ep_plan.dispatcher=chunkmoe"
    "+${ACTOR_TURBO}.distributed.ep_plan.moe_num_chunks=4"
    "+${ACTOR_TURBO}.distributed.ep_plan.chunk_moe_recompute=True"

    # Whole-layer activation recompute: the mHC residuals are held per layer,
    # and sub-layer plans keep one input per sub-module instead of one per layer.
    "+${ACTOR_TURBO}.memory.recompute=True"
    "+${ACTOR_TURBO}.memory.recompute_plan=${RECOMPUTE_PLAN}"

    # Packed TND with host-offload Engram and the fused kernels this image ships.
    "+${ACTOR_TURBO}.model.use_sparse_flash_attn=True"
    "+${ACTOR_TURBO}.model.engram_storage_backend=host_offload"
    "+${ACTOR_TURBO}.model.use_fused_clipped_swiglu=True"
    # Chunked lm head: the [tokens, 129280] logits stay in vocab chunks and the
    # per-chunk cast bounds the fp32 transient.
    "++${ACTOR_TURBO}.model.head_cast=per_chunk"
    "++${ACTOR_TURBO}.model.head_vocab_chunk=16384"
    "+${ACTOR_TURBO}.ops=${OPS_MAP}"
    "+${ACTOR_TURBO}.data.sfa_layout=TND"
    "+${ACTOR_TURBO}.data.max_seq_length=${max_model_len}"
)

REF=(
    actor_rollout_ref.ref.strategy=fsdp_turbo_dsv41
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${REF_DYN_TOKEN_BUDGET}
    actor_rollout_ref.ref.use_torch_compile=False

    # The ref engine is forward-only and onloads its parameters per micro-batch.
    actor_rollout_ref.ref.fsdp_config.offload_policy=True
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.ref.fsdp_config.use_torch_compile=False

    "${REF_TURBO}.distributed.fully_shard_parallel_size=${FSDP_SIZE}"
    "${REF_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
    "${REF_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${REF_TURBO}.distributed.expert_fully_shard_parallel_size=${EFSDP_SIZE}"
    "${REF_TURBO}.distributed.ulysses_parallel_size=1"
    "+${REF_TURBO}.distributed.kv_allgather_parallel_size=${CP_SIZE}"

    "+${REF_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${REF_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "+${REF_TURBO}.distributed.fsdp_plan.cast_forward_inputs=False"
    "+${REF_TURBO}.distributed.fsdp_plan.pin_memory=false"
    "++${REF_TURBO}.distributed.fsdp_plan.ignored_modules=${VISION_IGNORED}"
    "${REF_TURBO}.distributed.fsdp_plan.output_dtype=null"
    "${REF_TURBO}.distributed.fsdp_plan.reduce_dtype=bf16"

    "+${REF_TURBO}.distributed.ep_plan.apply_modules=${EXPERT_APPLY_MODULES}"
    "+${REF_TURBO}.distributed.ep_plan.dispatcher=all2all"

    "+${REF_TURBO}.model.use_sparse_flash_attn=True"
    "+${REF_TURBO}.model.engram_storage_backend=host_offload"
    "+${REF_TURBO}.model.use_fused_clipped_swiglu=True"
    "++${REF_TURBO}.model.head_cast=per_chunk"
    "++${REF_TURBO}.model.head_vocab_chunk=16384"
    "+${REF_TURBO}.ops=${OPS_MAP}"
    "+${REF_TURBO}.data.sfa_layout=TND"
    "+${REF_TURBO}.data.max_seq_length=${max_model_len}"
)

# vllm-ascend compilation switches share this engine-kwargs namespace.
ASCEND_COMPILE="actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.ascend_compilation_config"

ROLLOUT=(
    actor_rollout_ref.rollout.name=${INFER_BACKEND:-vllm}
    actor_rollout_ref.rollout.load_format=auto

    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP}
    actor_rollout_ref.rollout.data_parallel_size=${GEN_DP}
    actor_rollout_ref.rollout.expert_parallel_size=${GEN_EP}

    actor_rollout_ref.rollout.n=${SAMPLE_N}
    actor_rollout_ref.rollout.ignore_eos=False
    # Keep the rollout throughput/timing lines (main disables them by default).
    actor_rollout_ref.rollout.disable_log_stats=False
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    # Rollout log-probs run through the same chunked head as the trainer.
    "++actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=12288"
    # VL single-turn agent loop (prompts render through the DeepSeek-V4.x
    # continuous tokenizer; no image column in this dataset).
    "++actor_rollout_ref.rollout.agent.default_agent_loop=deepseek_v41_vl_single_turn"

    actor_rollout_ref.rollout.gpu_memory_utilization=0.6
    actor_rollout_ref.rollout.max_model_len=${max_model_len}
    # One prompt+response-long chunk per prefill step, as in the 4-node recipe.
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_batched_tokens=${max_model_len}
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.enforce_eager=False
    "actor_rollout_ref.rollout.cudagraph_capture_sizes=${CUDAGRAPH_CAPTURE_SIZES}"

    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512

    "+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=${KV_CACHE_BYTES}"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.mc2_comm_alg=fullmesh_v2"
    "+${ASCEND_COMPILE}.enable_static_kernel=false"
    "+${ASCEND_COMPILE}.enable_npugraph_ex=true"
    # RL defaults (weight_nz_mode=0, expandable_segments off for sleep/wake):
    # vLLM applies them only when rl_config.enabled is set; verl auto-enables
    # it only when the vllm version metadata is >=0.27.1, which a source
    # checkout (0.1.dev*) does not carry. Set it explicitly: metadata-agnostic.
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=true"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enable_batch_invariant=true"
)

TRAINER=(
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.logger=['console']

    trainer.n_gpus_per_node=${NDEVICES_PER_NODE}
    trainer.nnodes=${NNODES}

    trainer.critic_warmup=0
    trainer.balance_batch=False
    trainer.total_epochs=1000
    trainer.total_training_steps=${TOTAL_STEPS}
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
    trainer.default_local_dir="${CKPTS_DIR}"

    trainer.use_v1=True
    trainer.v1.trainer_mode=colocate_async
    # This recipe keeps one batch of lookahead: two batches doubles the in-flight
    # session inventory and slowed generation 2.8x here. The library default stays 2.
    "++trainer.v1.colocate_async.watermark_batches=1"
    trainer.v1.sampler.sync_refill_failed_groups=True
)

########################### multi-node bootstrap ###########################
# NNODES / NODE_RANK / LOCAL_IP / HEAD_HOST are injected per node (see the
# header). The environment section above runs before `ray start`, so every Ray
# worker inherits it. Rank 0 starts the head; the other ranks join it and
# idle. A RAY_ADDRESS that points at an existing cluster skips this block.
if [[ "${NNODES}" -gt 1 ]] && [[ -z "${RAY_ADDRESS:-}" || "${RAY_ADDRESS}" == "local" ]]; then
    if [[ -z "${NODE_RANK:-}" ]]; then
        echo "NNODES=${NNODES}: export NODE_RANK (0..$((NNODES - 1))) on every node" >&2
        exit 1
    fi
    if [[ -z "${LOCAL_IP:-}" ]]; then
        echo "NNODES=${NNODES}: export LOCAL_IP (this node's inter-node address)" >&2
        exit 1
    fi
    if [[ -z "${HEAD_HOST:-}" ]]; then
        if [[ "${NODE_RANK}" -ne 0 ]]; then
            echo "NNODES=${NNODES}: node ${NODE_RANK} needs HEAD_HOST (rank 0's address)" >&2
            exit 1
        fi
        HEAD_HOST=${LOCAL_IP}
    fi

    if [[ "${NODE_RANK}" -ne 0 ]]; then
        ray stop --force >/dev/null 2>&1 || true
        joined=0
        for _ in $(seq 1 60); do
            if ray start --address="${HEAD_HOST}:${RAY_PORT}" --node-ip-address="${LOCAL_IP}" \
                 --disable-usage-stats --object-store-memory="${RAY_OBJ_STORE_BYTES}"; then
                joined=1
                break
            fi
            sleep 5
        done
        if [[ "${joined}" -ne 1 ]]; then
            echo "Node ${NODE_RANK}/${NNODES} failed to join ${HEAD_HOST}:${RAY_PORT}" >&2
            exit 1
        fi
        echo "Node ${NODE_RANK}/${NNODES} joined ${HEAD_HOST}:${RAY_PORT}"
        sleep infinity
    fi

    ray stop --force >/dev/null 2>&1 || true
    ray start --head --port="${RAY_PORT}" --node-ip-address="${HEAD_HOST}" \
              --disable-usage-stats --include-dashboard=false \
              --object-store-memory="${RAY_OBJ_STORE_BYTES}"
    export RAY_ADDRESS="${HEAD_HOST}:${RAY_PORT}"

    want=$((NNODES * NDEVICES_PER_NODE))
    got=0
    for _ in $(seq 1 120); do
        got=$(ray status 2>/dev/null | awk '/NPU/{split($1,a,"/"); s+=a[2]} END{print int(s)}') || true
        [[ "${got:-0}" -ge "${want}" ]] && break
        sleep 5
    done
    if [[ "${got:-0}" -lt "${want}" ]]; then
        echo "Ray cluster is missing NPUs: ${got:-0}/${want}" >&2
        exit 1
    fi
    echo "Ray cluster ready: ${got}/${want} NPUs"
fi

########################### launch ###########################
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=${PYTHONPATH}" \
    "$@"
