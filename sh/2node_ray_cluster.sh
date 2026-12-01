#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    echo "Usage: NODE_IP=<this-node-ip> HEAD_IP=<head-ip> $0 {head|worker|status|stop}" >&2
    exit 2
fi

ROLE=$1
RAY_PORT=${RAY_PORT:-6379}
CANN_DIR=${CANN_DIR:-/usr/local/Ascend}

ulimit -l unlimited
source "${CANN_DIR}/ascend-toolkit/set_env.sh"
source "${CANN_DIR}/nnal/atb/set_env.sh" --cxx_abi=1
export LD_LIBRARY_PATH="/mnt/share/y00943488/v4/turbo/openssl356:${LD_LIBRARY_PATH:-}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1

case "${ROLE}" in
    head)
        : "${NODE_IP:?Set NODE_IP to the head node IP visible to the worker}"
        ray stop --force || true
        ray start --head \
            --node-ip-address="${NODE_IP}" \
            --port="${RAY_PORT}" \
            --dashboard-host=0.0.0.0
        echo "Head ready. On the worker run: NODE_IP=<worker-ip> HEAD_IP=${NODE_IP} $0 worker"
        echo "After the worker joins, launch with: RAY_ADDRESS=${NODE_IP}:${RAY_PORT} bash /mnt/share/y00943488/v4/turbo/env-su/sh/2node_full_fused.sh"
        ;;
    worker)
        : "${NODE_IP:?Set NODE_IP to the worker node IP visible to the head}"
        : "${HEAD_IP:?Set HEAD_IP to the Ray head node IP}"
        ray stop --force || true
        ray start \
            --address="${HEAD_IP}:${RAY_PORT}" \
            --node-ip-address="${NODE_IP}"
        ;;
    status)
        : "${HEAD_IP:?Set HEAD_IP to the Ray head node IP}"
        ray status --address="${HEAD_IP}:${RAY_PORT}"
        ;;
    stop)
        ray stop --force
        ;;
    *)
        echo "Unknown role: ${ROLE}; expected head, worker, status, or stop." >&2
        exit 2
        ;;
esac
