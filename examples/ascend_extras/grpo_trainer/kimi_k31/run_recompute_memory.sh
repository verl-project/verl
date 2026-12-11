#!/usr/bin/env bash
# Real reduced-Kimi decoder activation diagnostic; no rollout/optimizer step.
set -euo pipefail
root=${KIMI_BACKEND_ROOT:-/mnt/share/g00815994/kimi-k31}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
set +u  # Vendor environment scripts read optional unset variables.
source "$root/runtime-multinode/runtime-env.sh"
p="$root/runtime-multinode/results/top32-top16-four-node-tune100-20261109_212240/profiler-post6-isolated"
test -d "$p/torch_npu"
export PYTHONPATH="$root/verl:$root/runtime-multinode/fsdpturbo-k31-mc2-udma-20261120:$p:$PYTHONPATH"
export LD_LIBRARY_PATH="$p/torch_npu/lib:$LD_LIBRARY_PATH"
runtime=/mnt/share/z00951140/ws/training-turbo-kimi/runtime
source "$runtime/sfa-sfag/vendors/k31sfa_transformer/bin/set_env.bash"
source "$runtime/sfa-sfag/vendors/k31sfag_transformer/bin/set_env.bash"
source "$runtime/kl96/vendors/k31sligk_transformer/bin/set_env.bash"
set -u
export TORCH_NPU_DEVICE_CAPABILITY=8.0 TASK_QUEUE_ENABLE=1
probe_device=${KIMI_MEMORY_PROBE_NPU:-0}
wait_args=()
if [[ "$probe_device" == auto ]]; then
  export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  wait_args=(--wait-idle-seconds 3600)
else
  export ASCEND_RT_VISIBLE_DEVICES=$probe_device
fi
output=${KIMI_MEMORY_PROBE_OUTPUT:-$root/runtime-multinode/results/recompute-memory-$(date +%Y%m%d-%H%M%S)}
# BEGIN KIMI_NATIVE96_TRAINING_VENDORS
# Match the successful two-node native-96 baseline, before NPU initialization.
_kimi_native96_root=/mnt/share/z00951140/ws/training-turbo-kimi/runtime
for _kimi_native96_vendor in \
    "$_kimi_native96_root/sfa-sfag/vendors/k31sfa_transformer" \
    "$_kimi_native96_root/sfa-sfag/vendors/k31sfag_transformer" \
    "$_kimi_native96_root/kl96/vendors/k31sligk_transformer"; do
    [[ -r "$_kimi_native96_vendor/op_api/lib/libcust_opapi.so" ]] || {
        echo "Missing native-96 training operator: $_kimi_native96_vendor" >&2; exit 2;
    }
    case ":${ASCEND_CUSTOM_OPP_PATH:-}:" in
        *":$_kimi_native96_vendor:"*) ;;
        *) export ASCEND_CUSTOM_OPP_PATH="$_kimi_native96_vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}" ;;
    esac
    _kimi_native96_lib="$_kimi_native96_vendor/op_api/lib"
    case ":${LD_LIBRARY_PATH:-}:" in
        *":$_kimi_native96_lib:"*|*":$_kimi_native96_lib/:"*) ;;
        *) export LD_LIBRARY_PATH="$_kimi_native96_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
done
export TORCH_NPU_DEVICE_CAPABILITY="${TORCH_NPU_DEVICE_CAPABILITY:-8.0}"
export KIMI_LIG_PAD96=0
unset _kimi_native96_root _kimi_native96_vendor _kimi_native96_lib
# END KIMI_NATIVE96_TRAINING_VENDORS

exec python3 "$here/measure_recompute_memory.py" \
  --model "${MODEL_PATH:-$root/runtime-multinode/models/Kimi-K3.1-top16-bf16-4layers-r3-fp32-view}" \
  --output "$output" "${wait_args[@]}" "$@"
