#!/usr/bin/env bash
set -eo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_CUSTOM_OPP_PATH="/opt/fla-npu-opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="/opt/fla-npu-opp/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$@"
