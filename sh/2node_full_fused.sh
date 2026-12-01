#!/usr/bin/env bash
# set -xeuo pipefail

# Two-node, full 43-layer DeepSeek-V4 run derived from 1node_fused.sh.
# It expects an already connected two-node Ray cluster (16 NPUs total).

# Ascend host allocations used by FSDP pin CPU tensors. The container's
# inherited 64 MiB memlock limit is too small during multi-rank model init.
if ! ulimit -l unlimited; then
    echo "ERROR: failed to raise the memlock limit required by Ascend pinned host memory." >&2
    exit 1
fi

CANN_DIR=${CANN_DIR:-/usr/local/Ascend}
if [[ -f "${CANN_DIR}/ascend-toolkit/set_env.sh" ]]; then
    source "${CANN_DIR}/ascend-toolkit/set_env.sh"
else
    echo "ERROR: CANN set_env.sh was not found under ${CANN_DIR}." >&2
    exit 1
fi

# CUSTOM_TRANSFORMER_OP_API_LIB="${ASCEND_HOME_PATH}/opp/vendors/custom_transformer/op_api/lib"
# if [[ ! -d "${CUSTOM_TRANSFORMER_OP_API_LIB}" ]]; then
#     echo "ERROR: cann_ops_transformer custom operator library was not found at ${CUSTOM_TRANSFORMER_OP_API_LIB}." >&2
#     exit 1
# fi
# export LD_LIBRARY_PATH="${CUSTOM_TRANSFORMER_OP_API_LIB}:${LD_LIBRARY_PATH:-}"

# Restore the image's own OpenSSL 3.5.6 (host /usr/lib64 mount shadows it with 3.0.12).
export LD_LIBRARY_PATH="/mnt/share/y00943488/v4/turbo/openssl356:${LD_LIBRARY_PATH:-}"
CANN_DIR=${CANN_DIR:-/usr/local/Ascend}
if [[ -f "${CANN_DIR}/nnal/atb/set_env.sh" ]]; then
    source "${CANN_DIR}/nnal/atb/set_env.sh" --cxx_abi=1
fi

python3 - <<'PY'
import os
import re
import subprocess


result = subprocess.run(["/usr/local/sbin/npu-smi", "info"], capture_output=True, text=True, check=True)
if "Process id" not in result.stdout:
    raise RuntimeError("Cannot verify the NPU process table; refusing to start.")
process_table = result.stdout.split("Process id", 1)[1]
processes = []
for line in process_table.splitlines():
    if re.match(r"^\|\s*\d", line):
        match = re.match(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|", line)
        if match is None:
            raise RuntimeError(f"Unrecognized NPU process row: {line}; refusing to start.")
        process = match.groups()
        if os.path.exists(f"/proc/{process[2]}"):
            processes.append(process)
if processes:
    raise RuntimeError(f"NPU devices are already in use: {processes}; refusing to stop the active Ray job.")
print("NPU resource guard passed: no existing device processes", flush=True)
PY
resource_guard_status=$?
if (( resource_guard_status != 0 )); then
    exit "${resource_guard_status}"
fi

if [[ -z "${RAY_ADDRESS:-}" ]]; then
    echo "ERROR: RAY_ADDRESS must point at the pre-started two-node Ray head." >&2
    exit 1
fi
########################### user-adjustable ###########################
# DEVICE is auto-detected by probing torch_npu; override only for special cases.
DEVICE=${DEVICE:-$(python3 -c 'import torch_npu' 2>/dev/null && echo npu || echo gpu)}
if [[ "${DEVICE}" != "npu" ]]; then
    echo "ERROR: this script verifies the NPU SparseFlashMla path and requires DEVICE=npu." >&2
    exit 1
fi
INFER_BACKEND=${INFER_BACKEND:-vllm}
PROJECT_NAME=${PROJECT_NAME:-GRPO-DeepSeekV4}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-GRPO-DeepSeekV4-Full43-2Node-FSDP16-CP1-Offload}
NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-}
NNODES=${NNODES:-2}

GEN_TP=${GEN_TP:-8}
GEN_DP=${GEN_DP:-2}
GEN_EP=${GEN_EP:-8}
SP_SIZE=${SP_SIZE:-1}
EP_SIZE=${EP_SIZE:-8}
EXPERT_FSDP_SIZE=${EXPERT_FSDP_SIZE:-2}
TP_SIZE=${TP_SIZE:-1}
FSDP_SIZE=${FSDP_SIZE:-16}

# Full model by default. These knobs permit smaller capacity probes without
# changing the script.
NUM_HIDDEN_LAYERS=${NUM_HIDDEN_LAYERS:-43}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-512}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-1024}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-16}
ROLLOUT_N=${ROLLOUT_N:-2}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-4}
ROLLOUT_MAX_BATCHED_TOKENS=${ROLLOUT_MAX_BATCHED_TOKENS:-1024}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.95}
ROLLOUT_KV_CACHE_BYTES=${ROLLOUT_KV_CACHE_BYTES:-536870912}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1}

LOG_DIR=/mnt/share/y00943488/v4/turbo/log/$(date -u -d '+8 hours' +'%Y%m%d_%H%M%S')-vllm030
mkdir -p $LOG_DIR

export HF_DEACTIVATE_ASYNC_LOAD=1
export RAY_memory_usage_threshold=0.98
export MALLOC_CONF=${MALLOC_CONF:-dirty_decay_ms:0,muzzy_decay_ms:0,background_thread:true}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-max_split_size_mb:512}

LOG_PATH=$LOG_DIR/${EXPERIMENT_NAME}_$(date -u -d '+8 hours' +'%Y%m%d_%H%M%S').log
SFA_TRACE_FILE=${SFA_TRACE_FILE:-"${LOG_DIR}/npu_sparse_flash_mla.executed"}
SFA_VERIFY_MODULE_DIR="${LOG_DIR}/sfa_verify"
mkdir -p "${SFA_VERIFY_MODULE_DIR}"
rm -f "${SFA_TRACE_FILE}"
export FSDP_TURBO_SFA_TRACE_FILE="${SFA_TRACE_FILE}"
cat >"${SFA_VERIFY_MODULE_DIR}/dsv4_sfa_verify.py" <<'PY'
import os
import torch

import examples.deepseekv4.register_sfa_cp  # noqa: F401
from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.ops.sparse_flash_mla.sparse_flash_mla_ascendc import sparse_flash_mla_ascendc

_trace_written = False


@register_op("sparse_flash_mla", "ascendc", devices=("npu",))
def verified_sparse_flash_mla(query, *args, **kwargs):
    """Record completed AscendC execution and reject internal eager execution."""
    global _trace_written
    if query.device.type != "npu":
        raise RuntimeError(f"SFA verification requires NPU query, got {query.device}.")
    if kwargs.get("operation", "forward") == "attention" and kwargs.get("window_size", 128) is None:
        raise RuntimeError("SFA verification forbids the arbitrary-index eager path.")
    output = sparse_flash_mla_ascendc(query, *args, **kwargs)
    if not _trace_written:
        torch.accelerator.synchronize()
        trace_file = os.environ["FSDP_TURBO_SFA_TRACE_FILE"]
        line = (
            f"pid={os.getpid()} op=sparse_flash_mla backend=ascendc "
            f"impl={sparse_flash_mla_ascendc.__module__}.{sparse_flash_mla_ascendc.__name__}\n"
        ).encode()
        fd = os.open(trace_file, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
        _trace_written = True
    return output


@register_op("sparse_flash_mla", "eager")
def reject_eager(*args, **kwargs):
    """Fail instead of silently falling back."""
    raise RuntimeError("SFA verification requires sparse_flash_mla/ascendc; eager fallback is forbidden.")
PY
cp $(readlink -f "$0") $LOG_DIR
# export ASCEND_PROCESS_LOG_PATH=$LOG_DIR/ascend_log


RAY_DATA_HOME="/efs_rl/z00886395"
# MODEL_PATH="/efs_rl/l50062496/ex/DeepSeek-V4-Flash"
# A5-weights checkpoint is fp8-quantized (int8 experts + E8M0 scales) and breaks BF16 training.
MODEL_PATH=${MODEL_PATH:-/mnt/share/deepseekv4_base_bf16}
CKPTS_DIR=${CKPTS_DIR:-"${RAY_DATA_HOME}/ckpts/${PROJECT_NAME}/${EXPERIMENT_NAME}"}
TRAIN_FILE="/mnt/share/y00943488/dataset/dapo-math-17k.parquet"
TEST_FILE="/mnt/share/y00943488/dataset/dapo-math-17k.parquet"

FSDP_TURBO_REPO=${FSDP_TURBO_REPO:-/mnt/share/y00943488/v4/turbo/env-su/FSDPTurbo}
VERL_REPO=${VERL_REPO:-/mnt/share/y00943488/v4/turbo/env-su/verl}
export FSDP_TURBO_REPO VERL_REPO
if [[ ! -f "${VERL_REPO}/verl/trainer/runtime_env.yaml" ]]; then
    echo "ERROR: env242 VERL workspace was not found under ${VERL_REPO}." >&2
    exit 1
fi
WORKING_DIR=${WORKING_DIR:-"${VERL_REPO}"}
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}

export HYDRA_FULL_ERROR=1
export TRANSFORMERS_VERBOSITY=error
export ASCEND_GLOBAL_LOG_LEVEL=2
export FSDP_TURBO_VALIDATE_SPARSE_FLASH_MLA=${FSDP_TURBO_VALIDATE_SPARSE_FLASH_MLA:-1}
export VERL_VLLM_SLEEP_LEVEL=${VERL_VLLM_SLEEP_LEVEL:-2}
#export LD_PRELOAD="/efs_rl/z00886395_2/jemalloc/jemalloc-5.3.0/lib/libjemalloc.so.2"
export HF_DEACTIVATE_ASYNC_LOAD=1
export PYTHONPATH="${PYTHONPATH:-}"

# 云道平台的镜像需要显式指定vllm路径
# export PYTHONPATH=/vllm:${PYTHONPATH}
export PYTHONPATH=/mnt/share/y00943488/v4/turbo/env-su/vllm-ascend:${PYTHONPATH}

export PYTHONPATH=${FSDP_TURBO_REPO}:${PYTHONPATH}
export PYTHONPATH=${SFA_VERIFY_MODULE_DIR}:${PYTHONPATH}
export PYTHONPATH=${VERL_REPO}:${PYTHONPATH}

########################### end user-adjustable ###########################

########################### derived defaults ###########################
n_devices_per_node=${NDEVICES_PER_NODE:-8}
fsdp_size=${FSDP_SIZE}
ep_dispatcher=all2all
SP_SIZE=${SP_SIZE:-1}
KV_CP_SIZE=${KV_CP_SIZE:-1}

case "${DEVICE}" in
    gpu)
        ;;
    npu)
        export HCCL_CONNECT_TIMEOUT=1500
        export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
        export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
        export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
        n_devices_per_node=8
        fsdp_size=${FSDP_SIZE}
        ep_dispatcher=all2all
        ;;
    *)
        echo "Unsupported DEVICE=${DEVICE}. Expected 'gpu' or 'npu'." >&2
        exit 1
        ;;
esac

if (( fsdp_size * KV_CP_SIZE * SP_SIZE * TP_SIZE != n_devices_per_node * NNODES )); then
    echo "ERROR: FSDP_SIZE*KV_CP_SIZE*SP_SIZE*TP_SIZE must equal the global device count $((n_devices_per_node * NNODES)); got ${fsdp_size}*${KV_CP_SIZE}*${SP_SIZE}*${TP_SIZE}." >&2
    exit 1
fi
if (( EXPERT_FSDP_SIZE * EP_SIZE != n_devices_per_node * NNODES )); then
    echo "ERROR: EXPERT_FSDP_SIZE*EP_SIZE must equal the global device count $((n_devices_per_node * NNODES)); got ${EXPERT_FSDP_SIZE}*${EP_SIZE}." >&2
    exit 1
fi

start_time=$(date +%Y%m%d)_$(date +%H%M%S)
mkdir -p logs

########################### shared turbo config values ###########################
ACTOR_TURBO="actor_rollout_ref.actor.fsdp_config.turbo_config"
REF_TURBO="actor_rollout_ref.ref.fsdp_config.turbo_config"

# DeepSeekV4 is a pure-text model: no model.visual.* blocks.
FSDP_APPLY_MODULES='{model.embed_tokens:{},'\
'model.layers.\{*\}:{},'\
'lm_head:{}}'

HOOK_MODULES="['model.layers.{*}']"
EXPERT_APPLY_MODULES="['model.layers.{*}.mlp.experts']"
RECOMPUTE_PLAN="['model.layers.{*}']"

# Native CP constructs Turbo components without patches.
MODULE_PATCHES="[]"
ULYSSES_FUNCTION_PATCHES="[]"

########################### parameter arrays ###########################

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.filter_overlong_prompts=False
    data.filter_overlong_prompts_workers=256
    data.truncation='left'
    data.shuffle=True
)

MODEL=(
    actor_rollout_ref.model.path=${MODEL_PATH}
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    # Load the real DeepSeek-V4-Flash weights but keep only the first
    # NUM_HIDDEN_LAYERS transformer blocks (smoke-run down-size).
    # +actor_rollout_ref.model.ignore_mismatched_sizes=True
    +actor_rollout_ref.model.override_config.attn_implementation=eager
    +actor_rollout_ref.model.override_config.use_sparse_flash_attn=True
    +actor_rollout_ref.model.override_config._experts_implementation=eager
    +actor_rollout_ref.model.override_config.num_hidden_layers=${NUM_HIDDEN_LAYERS}
    actor_rollout_ref.model.external_lib='[examples.deepseekv4.register_sfa_cp,dsv4_sfa_verify]'
    +actor_rollout_ref.model.override_config.use_fused_lightning_indexer=True
    +actor_rollout_ref.model.override_config.num_nextn_predict_layers=0
    +actor_rollout_ref.model.override_config.indexer_loss_coeff=0.0
    +actor_rollout_ref.model.override_config.use_fused_rmsnorm=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.optimizer=AdamWSwap
    actor_rollout_ref.actor.optim.optimizer_impl=fsdp_turbo.memory.swap_optimizer
    'actor_rollout_ref.actor.optim.override_optimizer_config={resident_states_ratio:0.0,param_prefetch:False,chunk_numel:4194304,mem_fraction_static:0.8}'
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    # Full reference policy would add about 272 GiB host memory per node.
    # GRPO remains valid without reference KL and this is required for safe
    # two-node host-memory headroom.
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.strategy=fsdp_turbo
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1"
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=1"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.prefetch_wait_a2a=True"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.backward_prefetch_on_moe_input=True"
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=bf16"
    "${ACTOR_TURBO}.distributed.fully_shard_parallel_size=${fsdp_size}"
    "${ACTOR_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${ACTOR_TURBO}.distributed.expert_fully_shard_parallel_size=${EXPERT_FSDP_SIZE}"
    "${ACTOR_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
    "+${ACTOR_TURBO}.model.use_sparse_flash_attn=True"
    "++${ACTOR_TURBO}.ops.sparse_flash_mla=ascendc"
    "++${ACTOR_TURBO}.ops.rms_norm=ascendc"
    "++${ACTOR_TURBO}.ops.rope=ascendc"
    "++${ACTOR_TURBO}.ops.clipped_swiglu=ascendc"
    "++${ACTOR_TURBO}.ops.mhc_pre_sinkhorn=ascendc"
    "++${ACTOR_TURBO}.ops.mhc_post=ascendc"
    "++${ACTOR_TURBO}.ops.lightning_indexer_v2=ascendc"
    "++${ACTOR_TURBO}.ops.sparse_lightning_indexer_kl_loss_grad=ascendc"
    "++${ACTOR_TURBO}.ops.compressor=ascendc"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_modules=${EXPERT_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.ep_plan.dispatcher=${ep_dispatcher}"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_efsdp_modules=${EXPERT_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.ep_plan.enable_efsdp_prefetch=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.use_fused_ops=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.use_swiglu=True"
    "+${ACTOR_TURBO}.memory.recompute=True"
    "+${ACTOR_TURBO}.memory.recompute_plan=${RECOMPUTE_PLAN}"
    # FSDPTurbo CP
    "${ACTOR_TURBO}.distributed.ulysses_parallel_size=${SP_SIZE}"
    "++${ACTOR_TURBO}.distributed.kv_allgather_parallel_size=${KV_CP_SIZE}"
    "+${ACTOR_TURBO}.distributed.cp_plan.ulysses_function_patches=${ULYSSES_FUNCTION_PATCHES}"
    "+${ACTOR_TURBO}.distributed.cp_plan.kv_allgather_native=True"
    "+${ACTOR_TURBO}.distributed.cp_plan.kv_allgather_function_patches=[]"
    # "+${ACTOR_TURBO}.memory.recompute_plan=${RECOMPUTE_PLAN}"

    "+${ACTOR_TURBO}.module_patches=${MODULE_PATCHES}"
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    "+${ACTOR_TURBO}.distributed.fsdp_plan.pin_memory=False"
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=False
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    # Full FSDP8 BF16 shard is about 68 GiB/card and cannot coexist with its
    # gradient shard. FSDPTurbo CPU offload policy streams wrapped modules and
    # is required for the full-model single-node capacity experiment.
    actor_rollout_ref.actor.fsdp_config.offload_policy=True
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    # AdamWSwap owns state transfers; disable the generic whole-state offload.
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.strategy=fsdp_turbo
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1"
    "+${REF_TURBO}.distributed.fsdp_plan.prefetch_wait_a2a=True"
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=0"
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=bf16"
    # The four-layer reference model has multi-GiB FSDP shards. Pinning every
    # rank's CPU-offloaded shards concurrently exhausts the Ascend host-memory
    # registration pool even though pageable system RAM is still available.
    "+${REF_TURBO}.distributed.fsdp_plan.pin_memory=False"
    "${REF_TURBO}.distributed.fully_shard_parallel_size=${fsdp_size}"
    "${REF_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${REF_TURBO}.distributed.expert_fully_shard_parallel_size=${EXPERT_FSDP_SIZE}"
    "${REF_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
    "+${REF_TURBO}.model.use_sparse_flash_attn=True"
    "++${REF_TURBO}.ops.sparse_flash_mla=ascendc"
    "++${REF_TURBO}.ops.rms_norm=ascendc"
    "++${REF_TURBO}.ops.rope=ascendc"
    "++${REF_TURBO}.ops.clipped_swiglu=ascendc"
    "++${REF_TURBO}.ops.mhc_pre_sinkhorn=ascendc"
    "++${REF_TURBO}.ops.mhc_post=ascendc"
    "++${REF_TURBO}.ops.lightning_indexer_v2=ascendc"
    "++${REF_TURBO}.ops.sparse_lightning_indexer_kl_loss_grad=ascendc"
    "++${REF_TURBO}.ops.compressor=ascendc"
    "+${REF_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${REF_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "+${REF_TURBO}.distributed.ep_plan.apply_modules=${EXPERT_APPLY_MODULES}"
    "+${REF_TURBO}.distributed.ep_plan.dispatcher=${ep_dispatcher}"
    "+${REF_TURBO}.distributed.ep_plan.apply_efsdp_modules=${EXPERT_APPLY_MODULES}"
    "+${REF_TURBO}.distributed.ep_plan.enable_efsdp_prefetch=True"
    "+${REF_TURBO}.distributed.ep_plan.use_fused_ops=True"
    "+${REF_TURBO}.distributed.ep_plan.use_swiglu=True"
    "+${REF_TURBO}.memory.recompute=False"
    # FSDPTurbo CP
    "${REF_TURBO}.distributed.ulysses_parallel_size=${SP_SIZE}"
    "++${REF_TURBO}.distributed.kv_allgather_parallel_size=${KV_CP_SIZE}"
    "+${REF_TURBO}.distributed.cp_plan.ulysses_function_patches=${ULYSSES_FUNCTION_PATCHES}"
    "+${REF_TURBO}.distributed.cp_plan.kv_allgather_native=True"
    "+${REF_TURBO}.distributed.cp_plan.kv_allgather_function_patches=[]"
    # "+${REF_TURBO}.memory.recompute_plan=${RECOMPUTE_PLAN}"

    "+${REF_TURBO}.module_patches=${MODULE_PATCHES}"
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
    actor_rollout_ref.ref.use_torch_compile=False
    actor_rollout_ref.ref.fsdp_config.use_torch_compile=False
    actor_rollout_ref.ref.fsdp_config.offload_policy=True
    actor_rollout_ref.ref.fsdp_config.param_offload=False
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    actor_rollout_ref.rollout.ignore_eos=False
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP}
    actor_rollout_ref.rollout.data_parallel_size=${GEN_DP}
    actor_rollout_ref.rollout.expert_parallel_size=${GEN_EP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION}
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_BATCHED_TOKENS}
    # Bound KV cache planning to the configured prompt + response budget.
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}
    actor_rollout_ref.rollout.free_cache_engine=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.enable_sleep_mode=True
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.enable_prefix_caching=True
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=256
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY"
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes="[4,8,12,16,24,32,48,56,64]"

    # +actor_rollout_ref.rollout.engine_kwargs.vllm.max_model_len=128
    # Match the actor layer count and keep the checkpoint's MTP block disabled.
    +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.num_hidden_layers=${NUM_HIDDEN_LAYERS}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.num_nextn_predict_layers=0
    +actor_rollout_ref.rollout.engine_kwargs.vllm.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS}
    # async scheduling + TP>1 + sampling caused intermittent corrupted decode logits
    # (train/infer logprob divergence). Root cause fixed in deployed vllm-ascend source
    # (patch 0023: random_sample global-stream q buffer write-side sync), so the
    # async_scheduling=False workaround from patch 0022 is commented out and rollout
    # goes back to the vLLM default (async scheduling ON).
    +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False
    +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=${ROLLOUT_KV_CACHE_BYTES}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=bfloat16
    actor_rollout_ref.rollout.load_format="safetensors"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0
)

TRAINER=(
    trainer.critic_warmup=0
    trainer.logger=['console']
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node=${n_devices_per_node}
    trainer.nnodes=${NNODES}
    trainer.balance_batch=False
    trainer.resume_mode=disable
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
    trainer.total_epochs=100
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS}
    trainer.use_v1=True
    trainer.v1.trainer_mode=sync
    # 推理侧dump开关
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config={dump_config_path:"${MSPROBE_INFER_CONFIG}"}
    # actor_rollout_ref.actor.profiler.enable=True
    # actor_rollout_ref.actor.profiler.tool=precision_debugger
    # global_profiler.tool=precision_debugger
    # global_profiler.save_path=${LOG_DIR}/msprobe_train
    # global_profiler.global_tool_config.precision_debugger.config_path=/efs_rl/z00886395/codes/verl/msprobe_tensor_l0.json
    # global_profiler.global_tool_config.precision_debugger.stages=[actor_update]
    # global_profiler.global_tool_config.precision_debugger.strict=True
    # actor_rollout_ref.actor.profiler.save_path=${LOG_DIR}/msprobe_train
    # actor_rollout_ref.actor.profiler.tool_config.precision_debugger.config_path=/efs_rl/z00886395/codes/verl/msprobe_tensor_l0.json
    # actor_rollout_ref.actor.profiler.tool_config.precision_debugger.stages=[actor_update]
)

case "${DEVICE}" in
    gpu)
        ;;
    npu)
        ROLLOUT+=(
            +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
        )
        ;;
    *)
        echo "Unsupported DEVICE=${DEVICE}. Expected 'gpu' or 'npu'." >&2
        exit 1
        ;;
esac

########################### launch ###########################
# DeepSeek V4 training must not use torch grouped_mm on Ascend.  That path
# currently causes ACL vector-core/invalid-GM-address failures during FSDP
# recompute.  Fail early if this safety override is accidentally removed.

if [[ "${DEVICE}" == "npu" ]]; then
    python3 - <<'PY'
import os

import torch
import torch_npu  # noqa: F401

import fsdp_turbo
from fsdp_turbo.ops.sparse_flash_mla.sparse_flash_mla_ascendc import _get_cann_ops
from fsdp_turbo.models.deepseek.deepseek_v4.sfa_context_parallel import DeepseekV4SFAForCausalLM


expected_repo = os.path.realpath(os.environ["FSDP_TURBO_REPO"])
loaded_package = os.path.realpath(fsdp_turbo.__file__)
if not loaded_package.startswith(expected_repo + os.sep):
    raise RuntimeError(f"Loaded the wrong fsdp_turbo package: {loaded_package}; expected {expected_repo}.")
accelerator = torch.accelerator.current_accelerator()
if accelerator is None or accelerator.type != "npu":
    raise RuntimeError(f"Expected current accelerator npu, got {accelerator}.")
if not callable(getattr(DeepseekV4SFAForCausalLM, "set_context_parallel_group", None)):
    raise RuntimeError("The registered SFA model does not expose the native CP API.")
cann_ops = _get_cann_ops()
required = ("sparse_flash_mla", "sparse_flash_mla_grad", "sparse_flash_mla_metadata", "sparse_flash_mla_grad_metadata")
missing = [name for name in required if not hasattr(cann_ops, name)]
if missing:
    raise RuntimeError(f"cann_ops_transformer is missing required SparseFlashMla APIs: {missing}")
print(f"SFA preflight passed: {loaded_package}; CANN APIs available (execution verified during training)", flush=True)
PY
    preflight_status=$?
    if (( preflight_status != 0 )); then
        echo "ERROR: env242 NPU SFA preflight failed." >&2
        exit "${preflight_status}"
    fi
fi

python3 - <<'PY'
import os
import ray

ray.init(address=os.environ["RAY_ADDRESS"], ignore_reinit_error=True)
resources = ray.cluster_resources()
alive_nodes = [node for node in ray.nodes() if node.get("Alive")]
npu_count = int(resources.get("NPU", 0))
if len(alive_nodes) < 2 or npu_count < 16:
    raise RuntimeError(
        f"Two-node preflight failed: alive_nodes={len(alive_nodes)}, "
        f"NPU={npu_count}, resources={resources}"
    )
print(f"Two-node Ray preflight passed: alive_nodes={len(alive_nodes)}, NPU={npu_count}", flush=True)
ray.shutdown()
PY
cluster_status=$?
if (( cluster_status != 0 )); then
    exit "${cluster_status}"
fi

HBM_LOG="${LOG_DIR}/npu_smi_10s.log"
(
    while true; do
        date -Ins
        /usr/local/sbin/npu-smi info
        sleep 10
    done
) >>"${HBM_LOG}" 2>&1 &
NPU_SAMPLER_PID=$!

cleanup_full_run() {
    kill "${NPU_SAMPLER_PID}" 2>/dev/null || true
    wait "${NPU_SAMPLER_PID}" 2>/dev/null || true
}
trap cleanup_full_run EXIT INT TERM

set +e
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "$@" 2>&1 | tee $LOG_PATH
train_status=${PIPESTATUS[0]}
set -e

if [[ -s "${SFA_TRACE_FILE}" ]] && grep -Fq 'op=sparse_flash_mla backend=ascendc' "${SFA_TRACE_FILE}"; then
    echo "SFA verification passed: sparse_flash_mla/ascendc completed; evidence: ${SFA_TRACE_FILE}"
    sfa_status=0
else
    echo "ERROR: SFA verification failed: no sparse_flash_mla/ascendc execution evidence at ${SFA_TRACE_FILE}." >&2
    sfa_status=1
fi

if (( train_status != 0 )); then
    exit "${train_status}"
fi
exit "${sfa_status}"
