#!/usr/bin/env bash
set -eo pipefail

source /home/cann/920_b111/ascend-toolkit/set_env.sh
runtime=/opt/kimi-runtime
site="$runtime/runtime-multinode/python-site"
export ASCEND_TOOLKIT_LATEST_HOME=/home/cann/920_b111/cann-9.2.0
export PYTHONPATH="/opt/verl:$runtime/compat:$site:$runtime/FSDPTurbo:$runtime/runtime-verify3/vllm:$runtime/runtime-verify3/vllm-ascend:$runtime/triton-ascend-kernels:$runtime/udma:/home/cann/920_b111/cann-9.2.0/python/site-packages"
export LD_LIBRARY_PATH="$site/torch/lib:$site/torch_npu/lib:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$site/fla_npu/opp/vendors/fla_npu_transformer"
for vendor in \
    "$runtime/training-ops/sfa-sfag/vendors/k31sfa_transformer" \
    "$runtime/training-ops/sfa-sfag/vendors/k31sfag_transformer" \
    "$runtime/training-ops/kl96/vendors/k31sligk_transformer"; do
    export ASCEND_CUSTOM_OPP_PATH="$vendor:$ASCEND_CUSTOM_OPP_PATH"
    export LD_LIBRARY_PATH="$vendor/op_api/lib:$LD_LIBRARY_PATH"
done
export LD_LIBRARY_PATH="$site/fla_npu/opp/vendors/fla_npu_transformer/op_api/lib:$LD_LIBRARY_PATH"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export RAY_USAGE_STATS_ENABLED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NON_MEGATRON=true
export VLLM_USE_V2_MODEL_RUNNER=1
export VERL_METRICS_GATHER_ON_NPU=1
export VERL_TRANSFER_QUEUE_ENABLE_MOONCAKE=0

exec "$@"
