#!/usr/bin/env bash
# Source this before Python, Ray or the first NPU initialization.
export CANN_ENV_SCRIPT="${CANN_ENV_SCRIPT:-/usr/local/Ascend/cann-9.2.0/set_env.sh}"
if [[ -f "$CANN_ENV_SCRIPT" ]]; then
    kimi_shell_flags=$-
    set +u
    source "$CANN_ENV_SCRIPT"
    if [[ "$kimi_shell_flags" == *u* ]]; then set -u; fi
elif [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "Set CANN_ENV_SCRIPT to your CANN set_env.sh, or initialize CANN first." >&2
    return 2
fi

verl_path="${PROJECT_ROOT}/verl"
fsdp_turbo_path="${PROJECT_ROOT}/FSDPTurbo"
vllm_path="${PROJECT_ROOT}/vllm"
vllm_ascend_path="${VLLM_ASCEND_PATH:-${PROJECT_ROOT}/vllm-ascend}"
if [[ ! -d "$vllm_ascend_path/vllm_ascend" && -d "${PROJECT_ROOT}/vllm-ascend-kimi-k3.1-kimi-k3.1/vllm_ascend" ]]; then
    vllm_ascend_path="${PROJECT_ROOT}/vllm-ascend-kimi-k3.1-kimi-k3.1"
fi
export VLLM_ASCEND_PATH="$vllm_ascend_path"
export FSDP_TURBO_ROOT="$fsdp_turbo_path"

# Keep other vendors, but resolve this plugin's custom operators first.
kimi_custom_opp="$vllm_ascend_path/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
if [[ -d "$kimi_custom_opp" ]]; then
    IFS=: read -r -a kimi_existing_opp <<< "${ASCEND_CUSTOM_OPP_PATH:-}"
    export ASCEND_CUSTOM_OPP_PATH="$kimi_custom_opp"
    for kimi_opp in "${kimi_existing_opp[@]}"; do
        if [[ -n "$kimi_opp" && "$kimi_opp" != "$kimi_custom_opp" ]]; then
            export ASCEND_CUSTOM_OPP_PATH="$ASCEND_CUSTOM_OPP_PATH:$kimi_opp"
        fi
    done
fi

cann_python_site="${ASCEND_HOME_PATH}/python/site-packages"
export PYTHONPATH="${PROJECT_ROOT}/.python_deps/modelopt-0.46.0:${PROJECT_ROOT}/.runtime-site:${verl_path}:${vllm_path}:${vllm_ascend_path}:${fsdp_turbo_path}:${fsdp_turbo_path}/examples:${cann_python_site}:${PYTHONPATH:-}"
export VLLM_PLUGINS="${VLLM_PLUGINS:-ascend,ascend_model,ascend_service_profiling}"
export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-1}"
export VLLM_WEIGHT_OFFLOADING_DISABLE_UVA="${VLLM_WEIGHT_OFFLOADING_DISABLE_UVA:-1}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

runtime_cache="${KIMI_RUNTIME_CACHE:-/tmp/verl-kimi-k31}"
mkdir -p "$runtime_cache/tmp"
export TEMP="${TEMP:-$runtime_cache/tmp}" TMP="${TMP:-$runtime_cache/tmp}" TMPDIR="${TMPDIR:-$runtime_cache/tmp}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$runtime_cache/pycache}"
export HF_HOME="${HF_HOME:-$runtime_cache/hf}" HF_MODULES_CACHE="${HF_MODULES_CACHE:-$runtime_cache/hf/modules}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$runtime_cache/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$runtime_cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$runtime_cache/torchinductor}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$runtime_cache/xdg}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$runtime_cache/uv}" PIP_CACHE_DIR="${PIP_CACHE_DIR:-$runtime_cache/pip}"

echo "Kimi runtime: CANN=${ASCEND_HOME_PATH} plugin=${VLLM_ASCEND_PATH} custom_opp=${ASCEND_CUSTOM_OPP_PATH:-<plugin-managed>}"
