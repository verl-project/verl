Multi-Node Task Startup Guide
=============================

Last updated: 11/19/2026.

Prerequisites
-------------

Run these steps on every node in a dedicated job container or allocation. Install matching verl, Ray, torch/torch_npu and CANN versions using the `Ascend installation guide <../../get_start/install_guidance.rst>`_. Use the same repository, model, data and checkpoint paths on all nodes. Install host drivers, expose NPU devices and driver/CANN libraries to containers, and source CANN inside each container before starting Ray.

Allow TCP traffic between nodes on the Ray head port (6766 here), Ray worker/object-manager ports, the dashboard port (8260), and your configured HCCL port ranges. ``ping`` alone does not verify these ports. Use the same system time and software versions on all nodes. The example needs Bash, ``ip`` (iproute2), ``timeout`` (coreutils), ``awk``, Python and Ray.

.. code-block:: bash

   export CANN_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh
   source "$CANN_ENV"
   npu-smi info
   python3 -c "import torch, torch_npu; print(torch.npu.device_count()); assert torch.npu.is_available()"
   ip -o -4 addr show scope global


Configure Each Node
-------------------

Replace the example IPv4 address and interface below with real values before running. Use the same ``MASTER_ADDR`` on every node; ``SOCKET_IFNAME`` is local to each node. For interfaces with multiple IPv4 addresses, also export ``CURRENT_IP`` explicitly. ``NPUS_PER_NODE`` counts visible **logical NPU devices**, not physical cards: eight dual-die A3 cards expose 16, four expose 8. Match the training script's device count, visible-device list and parallelism to your hardware.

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

``DEFAULT_SH`` must be one existing training script, not a wildcard. Initialize the recipe submodule if that script lives there. Set ``ASCEND_RT_VISIBLE_DEVICES`` if selecting a device subset, and use the same count in ``NPUS_PER_NODE``. The launcher checks the visible device count and passes ``NDEVICES_PER_NODE`` to the training script. Check model/data files before launch.

Ray's ``raylet`` aborts with ``Too many open files`` when the soft file-descriptor limit is low, so raise it in every node/container before launching ``ray_start.sh``: run ``ulimit -Sn 32768`` and first check ``ulimit -Hn``. Raising the soft limit up to the hard limit does not normally require root; a lower hard limit must be changed through the host/container limits by an administrator.

Startup Script
--------------

Save the following example as ``ray_start.sh`` in the verl repository root before running the commands in the next section. It checks devices and the interface, bounds the head connection wait, and queries ``ray.nodes()`` for live NPU resources.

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

   interface_info=$(ip -o -4 addr show dev "$SOCKET_IFNAME" scope global || true)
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


Run Training
------------

.. code-block:: bash

   mkdir -p logs
   set -o pipefail
   bash ray_start.sh 2>&1 | tee logs/ray_start.log

Run on the head node first, then on every worker. The head starts training only when exactly ``NNODES`` live NPU nodes each provide at least ``NPUS_PER_NODE`` resources. The training command runs in the foreground and its exit status is propagated. Worker registration failures and resource waits fail after ``RAY_WAIT_TIMEOUT`` seconds. Worker scripts return after registration; Ray daemons keep running. Keep the worker containers/job allocations alive for the duration of training.

Use a fresh dedicated job environment. If a previous instance belonging to this job remains, stop that instance with ``ray stop`` in its container before relaunching. Do not kill all Python processes or delete a shared ``/tmp/ray`` directory. ``ray stop`` is cleanup, not a prerequisite that requires a live cluster.

Monitor Training
----------------

After the cluster has started, run the following command. Before startup, ``ray status`` may report that no cluster is available.

.. code-block:: bash

   ray status --address="${MASTER_ADDR}:6766"
   tail -f logs/ray_start.log

Open the dashboard at ``http://<head-node-ip>:8260``, replacing ``<head-node-ip>`` with the actual ``MASTER_ADDR``. ``logs/ray_start.log`` above captures this node's launcher output; the head log also contains training stdout/stderr. Training scripts may write additional logs to their own paths.
