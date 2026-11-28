多机任务拉起操作指南
====================

Last updated: 11/19/2026.

前置条件
--------

在每个节点的专用任务容器或作业分配中执行。先按 `昇腾安装指南 <../../get_start/install_guidance.rst>`_ 安装匹配的 verl、Ray、torch/torch_npu 和 CANN，各节点的仓库、模型、数据与 checkpoint 路径应一致。宿主机需安装驱动，容器需映射设备及驱动/CANN 库，并在容器内启动 Ray 前加载 CANN 环境。

节点之间需放行 Ray head 端口（本例 6766）、Ray worker/object-manager 端口、Dashboard 端口（8260）及配置的 HCCL 端口范围，不能只用 ping 判断连通性。各节点应同步系统时间和软件版本。示例依赖 Bash、``ip``（iproute2）、``timeout``（coreutils）、``awk``、Python 和 Ray。

.. code-block:: bash

   export CANN_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh
   source "$CANN_ENV"
   npu-smi info
   python3 -c "import torch, torch_npu; print(torch.npu.device_count()); assert torch.npu.is_available()"
   ip -o -4 addr show scope global


配置每个节点
------------

执行前必须将下方示例 IPv4 地址和网卡名替换为实际值。所有节点使用相同的 ``MASTER_ADDR``，``SOCKET_IFNAME`` 按各节点网卡设置；网卡有多个 IPv4 地址时还需显式设置 ``CURRENT_IP``。``NPUS_PER_NODE`` 为可见的逻辑 NPU 设备数，不是物理卡数：8 张双 Die A3 卡对应 16 个设备，4 张对应 8 个。训练脚本的设备数、可见设备列表和并行配置需与硬件一致。

.. code-block:: bash

   export MASTER_ADDR="192.0.2.10"  # Replace with the head node IPv4 address
   export SOCKET_IFNAME="eth0"     # Replace with this node's interface
   export NNODES=2
   export NPUS_PER_NODE=8           # Example only; match visible logical NPUs
   export DEFAULT_SH=tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_vllm_ascend.sh
   export RAY_WAIT_TIMEOUT=300
   export RAY_DEDUP_LOGS=0
   export HYDRA_FULL_ERROR=1
   export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
   export HCCL_SOCKET_IFNAME="$SOCKET_IFNAME"
   export GLOO_SOCKET_IFNAME="$SOCKET_IFNAME"
   export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
   export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050

``DEFAULT_SH`` 必须指向一个真实训练脚本，不能使用通配符；若位于 recipe 中，先初始化子模块。选择部分设备时设置 ``ASCEND_RT_VISIBLE_DEVICES``，并将相同数量填入 ``NPUS_PER_NODE``。启动器会检查可见设备数，并向训练脚本传递 ``NDEVICES_PER_NODE``。启动前检查模型和数据文件。

启动 Ray 前必须确认文件描述符软限制足够（Ray 节点建议不低于 32768；Linux 容器默认常为 1024，不足时 raylet 会因 Too many open files 直接崩溃）：先检查 ``ulimit -Hn``，再执行 ``ulimit -Sn 32768``；硬限制较低时需由管理员调整宿主机或容器限制。

启动脚本
--------

将下方示例保存为 verl 仓库根目录的 ``ray_start.sh``，再执行下一节的命令。示例检查设备与网卡，为 head 连接等待设置超时，并通过 ``ray.nodes()`` 查询存活的 NPU 资源。

.. code-block:: bash

   set -euo pipefail

   : "${MASTER_ADDR:?Set MASTER_ADDR to the head node IPv4 address}"
   : "${SOCKET_IFNAME:?Set SOCKET_IFNAME to the local communication interface}"
   : "${DEFAULT_SH:?Set DEFAULT_SH to one existing training script, without wildcards}"
   NNODES=${NNODES:-2}
   RAY_PORT=${RAY_PORT:-6766}
   RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-8260}
   RAY_WAIT_TIMEOUT=${RAY_WAIT_TIMEOUT:-300}

   if [[ -n "${CANN_ENV:-}" ]]; then
       # Some CANN setup scripts reference unset variables.
       set +u
       source "$CANN_ENV"
       set -u
   fi

   visible_npus=$(python3 - <<'PY'
   import torch
   import torch_npu  # noqa: F401

   if not torch.npu.is_available():
       raise SystemExit("NPU unavailable: check driver/CANN mounts and source set_env.sh")
   print(torch.npu.device_count())
   PY
   )
   NPUS_PER_NODE=${NPUS_PER_NODE:-$visible_npus}
   for value in "$NNODES" "$NPUS_PER_NODE" "$RAY_PORT" "$RAY_DASHBOARD_PORT" "$RAY_WAIT_TIMEOUT"; do
       if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
           echo "Node/device counts, ports and timeout must be positive integers: $value" >&2
           exit 1
       fi
   done
   if (( NPUS_PER_NODE > visible_npus )); then
       echo "Requested $NPUS_PER_NODE NPUs, but only $visible_npus logical devices are visible" >&2
       exit 1
   fi
   if [[ ! -f "$DEFAULT_SH" ]]; then
       echo "Training script does not exist: $DEFAULT_SH (use one explicit path)" >&2
       exit 1
   fi

   interface_info=$(ip -o -4 addr show dev "$SOCKET_IFNAME" scope global)
   if [[ -z "$interface_info" ]]; then
       echo "No IPv4 address on interface $SOCKET_IFNAME" >&2
       exit 1
   fi
   CURRENT_IP=${CURRENT_IP:-$(awk 'NR == 1 {split($4, a, "/"); print a[1]}' <<< "$interface_info")}
   if ! awk -v selected="$CURRENT_IP" '{split($4, a, "/"); if (a[1] == selected) found = 1} END {exit !found}' <<< "$interface_info"; then
       echo "CURRENT_IP=$CURRENT_IP does not belong to $SOCKET_IFNAME" >&2
       exit 1
   fi
   export HCCL_SOCKET_IFNAME="$SOCKET_IFNAME"
   export GLOO_SOCKET_IFNAME="$SOCKET_IFNAME"
   export NNODES NPUS_PER_NODE MASTER_ADDR CURRENT_IP RAY_WAIT_TIMEOUT
   export NDEVICES_PER_NODE="$NPUS_PER_NODE"

   # Refuse to disrupt an existing local Ray instance. Stop only a previous
   # instance owned by this job, in its dedicated environment, before retrying.
   if ray status --address=auto >/dev/null 2>&1; then
       echo "A local Ray instance already exists; use a fresh job environment" >&2
       exit 1
   fi
   export RAY_ADDRESS="${MASTER_ADDR}:${RAY_PORT}"
   ray_args=(--node-ip-address="$CURRENT_IP" --resources="{\"NPU\": $NPUS_PER_NODE}")

   if [[ "$MASTER_ADDR" == "$CURRENT_IP" ]]; then
       timeout "$RAY_WAIT_TIMEOUT" ray start --head --port="$RAY_PORT" \
           --dashboard-host="$MASTER_ADDR" --dashboard-port="$RAY_DASHBOARD_PORT" "${ray_args[@]}"

       # Query structured resources instead of parsing Ray's human-readable status.
       timeout "$((RAY_WAIT_TIMEOUT + 10))" python3 - <<'PY'
   import os
   import time

   import ray

   ray.init(address=os.environ["RAY_ADDRESS"], logging_level="ERROR")
   expected_nodes = int(os.environ["NNODES"])
   devices_per_node = int(os.environ["NPUS_PER_NODE"])
   deadline = time.monotonic() + int(os.environ.get("RAY_WAIT_TIMEOUT", "300"))
   while time.monotonic() < deadline:
       nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("NPU", 0) > 0]
       if len(nodes) == expected_nodes and all(n["Resources"]["NPU"] >= devices_per_node for n in nodes):
           print(f"Ray ready: {len(nodes)} nodes, at least {devices_per_node} NPUs per node", flush=True)
           ray.shutdown()
           break
       print(f"Waiting for {expected_nodes} NPU nodes; currently {len(nodes)}", flush=True)
       time.sleep(5)
   else:
       ray.shutdown()
       raise SystemExit("Timed out waiting for the expected Ray NPU nodes")
   PY
       ray status --address="$RAY_ADDRESS"
       exec bash "$DEFAULT_SH" "$@"
   else
       deadline=$((SECONDS + RAY_WAIT_TIMEOUT))
       until timeout 3 bash -c 'exec 3<>/dev/tcp/"$1"/"$2"' _ "$MASTER_ADDR" "$RAY_PORT" 2>/dev/null; do
           if (( SECONDS >= deadline )); then
               echo "Timed out connecting to $RAY_ADDRESS; check head startup and firewall ports" >&2
               exit 1
           fi
           sleep 2
       done
       remaining=$((deadline - SECONDS))
       if (( remaining <= 0 )); then
           echo "Timed out before Ray worker registration" >&2
           exit 1
       fi
       timeout "$remaining" ray start --address="$RAY_ADDRESS" "${ray_args[@]}"
       echo "Worker registered at $RAY_ADDRESS; Ray daemons continue running"
   fi


执行训练
--------

.. code-block:: bash

   mkdir -p logs
   set -o pipefail
   bash ray_start.sh 2>&1 | tee logs/ray_start.log

先在 head 节点执行，再在所有 worker 节点执行。仅当恰好有 ``NNODES`` 个存活 NPU 节点且每个至少提供 ``NPUS_PER_NODE`` 个资源时，head 才启动训练。训练在前台运行并传递退出码；注册或资源等待会在 ``RAY_WAIT_TIMEOUT`` 秒后失败。worker 脚本注册后返回，Ray 守护进程继续运行，训练期间需保持 worker 容器或作业分配存活。

使用新的专用任务环境；若本任务上次运行的 Ray 仍存在，先在其容器内用 ``ray stop`` 停止，再重新启动。不要终止所有 Python 进程，也不要删除共享的 ``/tmp/ray``。``ray stop`` 是清理操作，无需将已有集群作为其执行前提。

监控训练
--------

集群启动后运行以下命令，启动前 ``ray status`` 提示找不到集群属于正常情况。

.. code-block:: bash

   ray status --address="${MASTER_ADDR}:${RAY_PORT:-6766}"
   tail -f logs/ray_start.log

在浏览器访问 ``http://<head-node-ip>:8260``，其中 ``<head-node-ip>`` 必须替换为实际 ``MASTER_ADDR``。上面的 ``logs/ray_start.log`` 保存本节点启动输出，head 日志还包含训练标准输出和错误；训练脚本可能另写日志到自己的目录。
