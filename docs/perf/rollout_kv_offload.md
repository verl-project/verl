# Rollout KV cache offload with Mooncake Store

Last updated: 12/14/2026.

Use this profile when vLLM rollouts repeatedly prefill **long, identical prefixes
under the same weights** and local GPU caching misses. Typical examples are
multi-turn tool histories and prompts routed to different replicas. Short,
unique prompts or frequent weight changes may not repay the cost of lookups,
transfers and memory registration. Measure end-to-end training throughput.

Store is **off by default**. The examples use verl's CUDA `vllm` extra
(vLLM 0.35.0), host DRAM, and a working GPUDirect RDMA fabric. The optional
`mooncake` extra adds `mooncake-transfer-engine-cuda13==0.3.14`. From a
standalone verl checkout, sync it alongside your training backend (replace
`fsdp` with `megatron` as needed):

```bash
uv sync --locked --extra fsdp --extra vllm --extra mooncake
source .venv/bin/activate
python -c 'import mooncake.store'
```

Use the same extras on subsequent `uv run` or `uv sync` invocations. Check
that each service host has `mooncake_master` or `mooncake_client` on `PATH`
as appropriate.

## Enable the profile

1. Use the same address family on all hosts. For IPv4, **unset** `MC_USE_IPV6`
   before starting Ray and the daemons: SDK 0.3.14 treats even `0` as enabled.
   verl removes false values in Store rollout processes, but cannot change
   already-running services. For IPv6, use `MC_USE_IPV6=1` and IPv6 addresses.
   Start **one** master for the job with its routable address:

   ```bash
   unset MC_USE_IPV6
   export MASTER_HOST=10.0.0.10
   mooncake_master --rpc_address="$MASTER_HOST" --rpc_port=50051 \
     --allocation_strategy=random --enable_metric_reporting=true --metrics_port=9003
   ```

2. For a first run use `embedded`: every worker contributes DRAM, so no
   storage daemon is needed. Put this file at the **same absolute path** on
   each rollout node. Replace the address and NIC list for that node.

   ```json
   {
     "mode": "embedded",
     "metadata_server": "P2PHANDSHAKE",
     "master_server_address": "10.0.0.10:50051",
     "protocol": "rdma",
     "device_name_per_gpu": ["mlx5_0", "mlx5_0", "mlx5_1", "mlx5_1",
                             "mlx5_2", "mlx5_2", "mlx5_3", "mlx5_3"],
     "global_segment_size": "16GB",
     "local_buffer_size": "512MB",
     "enable_offload": false
   }
   ```

   Use `nvidia-smi topo -m` and the fabric configuration to choose one nearby
   **data** HCA per physical GPU. Exclude management interfaces by topology,
   not by name. Supply the full host map: `CUDA_VISIBLE_DEVICES=4,5` indexes
   entries 4 and 5. Do not also set a nonempty `device_name`.

   Both sizes are **per worker**. Eight workers request 8 × (16 GiB + 512 MiB)
   = **132 GiB** before other host allocations. Budget for peak trainer CPU
   offload, weight backups, Ray and the OS. Sleep does not release Store DRAM.
   Reduce the segment size before launching if this exceeds available headroom.

3. Set the path on the driver. Check the composed config without launching
   training, then append `+kv_offload=mooncake` to your existing PPO command.

   ```bash
   export MOONCAKE_CONFIG_PATH=/etc/mooncake/store.json
   python -m verl.trainer.main_ppo +kv_offload=mooncake \
     --cfg job --package actor_rollout_ref.rollout
   ```

The [Hydra profile](../../verl/trainer/config/kv_offload/mooncake.yaml) selects
vLLM, prefix caching, stats, `kv_both` and policy-version `salt`. It saves full
decode blocks for later turns, uses asynchronous load and lookup, and requests
recomputation on KV load failure. This does **not** recover from bad topology,
a missing SDK or a failed engine startup. The lookup settings (64 prefetched
requests, 30 s result TTL, 5 s timeout) are a starting point for concurrent
rollouts, not a guarantee or a TTL for stored KV. Leave them alone initially.

## Correctness boundaries

- The verl Ray `generate` path assigns `<run>:<global_steps>` after the
  admission gate. Under `salt`, local cache resets and sleep leave the shared
  Store intact. Publish a new weight version on every weight change. Do not
  send training traffic directly to vLLM's OpenAI HTTP endpoints: they bypass
  this gate and salt injection.
- Keep `salt` for shared, multi-replica or async Store use. `reset` can clear
  other clients' entries and is only safe for an exclusive synchronous owner.
  The generic `reset` default still applies without this profile. Other
  connectors must support salted block hashes before using `salt`.
- Do not combine this profile with verl prefill/decode disaggregation.
  Its `MooncakeConnector` transport is **not** `MooncakeStoreConnector`.
  For hybrid attention keep prefill context parallelism at 1; do not pass
  the removed `mamba_cache_mode` flag to vLLM 0.35.
- Sleep requires RDMA, explicit device selection, `MC_MS_AUTO_DISC` unset
  or `0`, and `MC_USE_TENT` / `MC_USE_TEV1` unset. Do not set `custom_mem_pool`
  with sleep or `free_cache_engine`. Prefer one local HCA per worker to keep
  repeated GPU KV registration costs down.

## External storage on dual-socket hosts

Choose `standalone-store` to manage storage capacity and lifetime separately
from vLLM workers. Keep the same master and profile. In the **complete** JSON
above change `mode` to `standalone-store` and `global_segment_size` to `0`.
The vLLM `local_buffer_size` must still be positive. On every storage host,
start two daemons with distinct client, HTTP and transfer ports:

```bash
MASTER_HOST=10.0.0.10
NODE_IP=10.0.0.11  # This storage host's address, not necessarily the master's
devices=("mlx5_0,mlx5_1" "mlx5_2,mlx5_3")  # Replace with NUMA-local data HCAs
for numa in 0 1; do
  MOONCAKE_HOST_ID="$(hostname)" MOONCAKE_DEVICE="${devices[$numa]}" \
  MOONCAKE_LOCAL_HOSTNAME="${NODE_IP}:$((12300 + numa))" \
  MOONCAKE_CLIENT_HTTP_PORT="$((9300 + numa))" MC_ENABLE_DEST_DEVICE_AFFINITY=1 \
  numactl --cpunodebind="$numa" --membind="$numa" mooncake_client \
    --host="$NODE_IP" --port="$((50152 + numa))" \
    --enable_http_server=true --http_port="$((9300 + numa))" \
    --metadata_server=P2PHANDSHAKE --master_server_address="${MASTER_HOST}:50051" \
    --protocol=rdma --device_names="${devices[$numa]}" \
    --global_segment_size=32GB --local_buffer_size=0 &
done
wait
```

Check both daemons and the master's reported capacity before starting workers.
These daemons add 64 GiB per storage host, **in addition** to any colocated
worker buffers. `--local_buffer_size=0` above is for storage daemons only.
If strict NUMA memory binding is unavailable, test `--localalloc` and verify
placement. Do not force one preferred segment across both sockets.
SSD is outside this example: enabling it requires matching offload settings
on the master, storage daemons and workers.

The driver forwards an allowlist of shared settings, including the JSON path.
Set host IDs and bind addresses **locally**, never in cluster-wide Ray env vars.
Workers default to the local hostname. The profile fixes `PYTHONHASHSEED` for
consistent initialization, including non-cryptographic hashing. Omit
`lookup_rpc_port` or set it to zero for a per-server IPC identifier. Enable
2 MiB HugeTLB only after checking free pages on **each NUMA node** and container
limits. Try parallel registration only for processes using multiple HCAs.

## Verify and roll back

V1 logs counter deltas over server-time windows, not exact batch membership.
Warmup and validation windows are drained separately; async work overlapping
validation can be discarded. Rates use summed tokens, not a mean of replicas.
Zero denominators produce no rate. Check `rollout/telemetry/*_replica_coverage`
and `mooncake_worker_coverage` first: idle or unreachable replicas may not
contribute, and worker coverage is relative to returned worker slots.

- `rollout/prefix_cache/hit_rate` = `cached_tokens / prompt_tokens` (all tiers).
  With stats disabled only the completed Ray request fallback is available.
  For ordinary vLLM PD rollouts without Store, only prefill engines count;
  decode handoffs are not a second prompt.
- `rollout/prefix_cache/local_hit_rate` and `external_hit_rate` use each
  tier's own queried tokens. **Do not add them.** `external_share` uses
  externally supplied prompt tokens divided by all prompt tokens, and is
  omitted if source attribution is incomplete.
- `mooncake/init/store_setup_s_max`, `gpu_kv_reg_s_max` and optional
  `daemon_ready_s_max` separate Store setup, GPU registration and daemon
  startup to TCP readiness. For the latter make `MOONCAKE_DAEMON_METRICS_FILE`
  readable on the Ray manager node. Readiness is not registration time.
- Compare `mooncake/step/wakeup_kv_cache_wall_s_max` with
  `wakeup_gpu_kv_reg_s_max` and `sleep_gpu_kv_dereg_s_max`. These measure
  the last observed wake/sleep cycle, not cumulative time for all cycles.
- Under `mooncake/transfer/`, inspect `get_api_failed_keys`, `put_api_failed_keys`
  and `*_api_ok_gb`. `*_api_duration_weighted_GBps` divides successful decimal
  GB by summed API seconds, including failed calls. Calls may overlap: this
  is **not** aggregate link bandwidth. Use vLLM's `vllm:mooncake_store_operation_*`
  Prometheus series for connector operations and NIC counters for wire traffic.

Compare matched runs with Store off and on, keeping stats enabled in both.
Repeat a long prefix on a second replica under the same weights, verify
external tokens, then publish new weights and check that the first request
cannot reuse old KV. Test a failed load and a sleep/wake cycle. Compare
step time, rollout tokens/s, tail latency and peak host memory. If the gain
does not cover the overhead, remove the profile and any manual connector
overrides, retain `actor_rollout_ref.rollout.name=vllm`, restart the job, and
stop only services owned by that job.
