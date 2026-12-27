#!/usr/bin/env bash
# Run on a dedicated single-node Ascend test machine with at least eight NPUs.
set -euo pipefail

export VERL_ASCEND_PD_ST_REQUIRED=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_NPU_SOCKET_PORT_RANGE=auto

python -m pytest -v -s tests/workers/rollout/test_vllm_pd_on_npu.py \
    --junitxml=ascend-pd-st.xml "$@"
