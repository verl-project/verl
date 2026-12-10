#!/usr/bin/env bash
set -euo pipefail
nic=${1:?HCCL Host interface}
case_name=${2:?fresh case name}
master_port=${3:?rendezvous port}
[[ $nic == enp35s0f2 || $nic == enp39s0f0 ]]
[[ $case_name =~ ^[a-zA-Z0-9_-]+$ && $master_port =~ ^[0-9]+$ ]]
case "$(hostname)" in
    rack09os6) node=26; node_rank=0 ;;
    rack09os7) node=27; node_rank=1 ;;
    *) exit 2 ;;
esac
base=/mnt/share/g00815994/kimi-k31
out=$base/runtime-multinode/results/hccl-host-nic-2627-20261128/$case_name
export DOCKER_HOST=unix:///run/g00815994-docker-42-$node.sock
[[ $(npu-smi info | grep -c 'No running processes found in NPU') == 8 ]]
mkdir -p "$out"
[[ ! -e $out/node$node.log ]]
nohup docker exec -e NODE_RANK="$node_rank" -e K31_BENCH_NIC="$nic" -e K31_BENCH_OUT="$out" -e K31_BENCH_PORT="$master_port" kimi-k31-42-$node bash -c '
set +e
set +u
source /mnt/share/g00815994/kimi-k31/runtime-multinode/runtime-env.sh
source /mnt/share/g00815994/kimi-k31/runtime-multinode/udma-extension-0.4.0/env.sh
runtime=/mnt/share/z00951140/ws/training-turbo-kimi/runtime
source "$runtime/sfa-sfag/vendors/k31sfa_transformer/bin/set_env.bash"
source "$runtime/sfa-sfag/vendors/k31sfag_transformer/bin/set_env.bash"
source "$runtime/kl96/vendors/k31sligk_transformer/bin/set_env.bash"
p=/mnt/share/g00815994/kimi-k31/runtime-multinode/results/top32-top16-four-node-tune100-20261109_212240/profiler-post6-isolated
export PYTHONPATH="$p:$PYTHONPATH" LD_LIBRARY_PATH="$p/torch_npu/lib:$LD_LIBRARY_PATH"
export GLOO_SOCKET_IFNAME=enp39s0f0 HCCL_SOCKET_IFNAME="$K31_BENCH_NIC"
export HCCL_BUFFSIZE=256 HCCL_OP_EXPANSION_MODE=AIV HCCL_IF_BASE_PORT=65000
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 ASCEND_LAUNCH_BLOCKING=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TORCH_NPU_DEVICE_CAPABILITY=8.0
python3 -m torch.distributed.run --nnodes=2 --nproc_per_node=8 --node_rank="$NODE_RANK" --master_addr=177.42.26.1 --master_port="$K31_BENCH_PORT" /mnt/share/g00815994/kimi-k31/verl/examples/ascend_extras/grpo_trainer/kimi_k31/benchmark_k31_hccl_nic.py --output "$K31_BENCH_OUT" --warmup 5 --iterations 30
rc=$?
printf "%s\n" "$rc" > "$K31_BENCH_OUT/node$NODE_RANK.exit"
exit "$rc"
' > "$out/node$node.log" 2>&1 < /dev/null &
echo HCCL_NIC_BENCHMARK_STARTED "$nic" "$case_name" "$node" "$!"
