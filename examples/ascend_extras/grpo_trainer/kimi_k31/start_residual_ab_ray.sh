set -euo pipefail
node=${1:?177.42.26.1 or 177.42.27.1}
[[ "$node" == 177.42.26.1 || "$node" == 177.42.27.1 ]]
source /mnt/share/g00815994/kimi-k31/runtime-multinode/runtime-env.sh
export RAY_TMPDIR=/tmp/kr28 RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
unset RAY_ADDRESS
args=(--node-ip-address="$node" --num-cpus=64 --num-gpus=0 --resources='{"NPU":8}' --object-store-memory=8589934592 --node-manager-port=29629 --object-manager-port=29630 --metrics-export-port=29631 --dashboard-agent-grpc-port=29632 --dashboard-agent-listen-port=29633 --runtime-env-agent-port=29634 --min-worker-port=31300 --max-worker-port=31499 --disable-usage-stats)
if [[ "$node" == 177.42.26.1 ]]; then
 args+=(--head --port=29628 --include-dashboard=false --dashboard-port=29635 --temp-dir=/tmp/kr28)
else
 args+=(--address=177.42.26.1:29628)
fi
exec ray start "${args[@]}"
