#!/usr/bin/env bash
set -eo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u

run_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SPARSE_HCCL_TEST_CARDS=${SPARSE_HCCL_TEST_CARDS:-0,8}
export PYTHONPATH="${VLLM_ASCEND_ROOT:-/vllm-ascend}:${VLLM_ROOT:-/vllm}${PYTHONPATH:+:${PYTHONPATH}}"
exec python "${run_dir}/sparse_hccl_smoke.py"
