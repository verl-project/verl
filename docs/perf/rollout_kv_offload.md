# Rollout KV cache offload with Mooncake Store

Last updated: 12/14/2026.

Use this recipe when vLLM rollouts repeatedly prefill **long, identical prefixes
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

## Enable the example

1. Use the same address family on all hosts. For IPv4, **unset** `MC_USE_IPV6`
   before starting Ray and the daemons: SDK 0.3.14 treats even `0` as enabled.
   For IPv6, enable `MC_USE_IPV6=1` in the recipe and on the services. On
   dual-stack nodes, set `MC_TCP_BIND_ADDRESS` and `MOONCAKE_REQUESTER_LOCAL_HOSTNAME`
   locally if the SDK or vLLM selects the wrong address. Start **one** master
   for the job with its routable address (IPv4 example):

   ```bash
   unset MC_USE_IPV6
   export MASTER_HOST=10.0.0.10
   mooncake_master --rpc_address="$MASTER_HOST" --rpc_port=50051 \
     --allocation_strategy=random --enable_metric_reporting=true --metrics_port=9003
   ```

2. For a first run use `embedded`: every worker contributes DRAM, so no
   storage daemon is needed. Save `/etc/mooncake/store.json` at the **same
   absolute path** on each rollout node. Replace the address and NIC list
   for that node.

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

3. From the verl repository root, inspect the [Hydra recipe](../../examples/kv_offload/mooncake_store.yaml)
   without launching training. To train, replace `--cfg job` with your PPO or
   GRPO overrides. Keep `--config-dir` **before** all `key=value` arguments.

   ```bash
   python -m verl.trainer.main_ppo --config-dir "$PWD/examples" \
     +kv_offload=mooncake_store --cfg job
   ```

   If a launcher only accepts trailing overrides, append
   `+kv_offload=mooncake_store --config-dir "$PWD/examples"` with the directory
   option last. Ensure the launcher uses the `mooncake` extra on all workers.

## Override connector and deployment settings

Edit the YAML or override individual keys on the command line. This example
changes the JSON path and lookup timeout, and removes the lookup result TTL
override so vLLM supplies its default:

```bash
python -m verl.trainer.main_ppo --config-dir "$PWD/examples" +kv_offload=mooncake_store \
  ray_kwargs.ray_init.runtime_env.env_vars.MOONCAKE_CONFIG_PATH=/opt/store.json \
  actor_rollout_ref.rollout.engine_kwargs.vllm.kv_transfer_config.kv_connector_extra_config.lookup_timeout_s=10.0 \
  '~actor_rollout_ref.rollout.engine_kwargs.vllm.kv_transfer_config.kv_connector_extra_config.lookup_prefetch_ttl_s' \
  --cfg job
```

The recipe uses `kv_both`, saves full decode blocks for later turns and enables
asynchronous lookup with up to 64 prefetched requests, a 30 s result TTL (not a
KV lifetime) and a 5 s timeout. `recompute` lets vLLM recompute blocks that
fail to load. Without those overrides, vLLM 0.35.0 uses synchronous lookup,
no prefetch, a 2 s result TTL, a 1 s timeout, no decode caching and `fail` on
load errors. Keep `load_async` enabled (the vLLM default): the Store worker
requires it even for synchronous lookup. You can also pass `kv_transfer_config`
directly as a mapping or JSON string.

The recipe sets `MOONCAKE_CONFIG_PATH`, `MC_ENABLE_DEST_DEVICE_AFFINITY` and
a shared `PYTHONHASHSEED` in Ray's job environment. A driver shell export alone
does not configure remote nodes. To enable IPv6, uncomment its YAML entry or
pass `'++ray_kwargs.ray_init.runtime_env.env_vars.MC_USE_IPV6="1"'`.
Keep environment values **strings**. If Ray is already initialized, provide
these settings at job creation. Configure externally launched services separately.

## Correctness boundaries

- The verl Ray `generate` path assigns `<run>:<global_steps>` after the
  admission gate. Under `salt`, local cache resets and sleep leave the shared
  Store intact. Publish a new weight version on every weight change. Do not
  send training traffic directly to vLLM's OpenAI HTTP endpoints: they bypass
  this gate and salt injection.
- Keep `salt` for shared, multi-replica or async Store use. `reset` can clear
  other clients' entries and is only safe for an exclusive synchronous owner.
  The generic `reset` default still applies without this recipe. Other
  connectors must support salted block hashes before using `salt`.
- Omit `lookup_rpc_port` or set it to zero for per-server IPC isolation.
  An explicit nonzero value must be unique across servers on the same host.
- Do not combine this recipe with verl prefill/decode disaggregation.
  Its `MooncakeConnector` transport is **not** `MooncakeStoreConnector`.
  For hybrid attention keep prefill context parallelism at 1; do not pass
  the removed `mamba_cache_mode` flag to vLLM 0.35.
- Sleep requires RDMA, explicit device selection, `MC_MS_AUTO_DISC` unset
  or `0`, and `MC_USE_TENT` / `MC_USE_TEV1` unset. Do not set `custom_mem_pool`
  with sleep or `free_cache_engine`. Prefer one local HCA per worker to keep
  repeated GPU KV registration costs down.

## External storage on dual-socket hosts

Choose `standalone-store` to manage storage capacity and lifetime separately
from vLLM workers. Keep the same master and recipe. In the **complete** JSON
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

Set host IDs and bind addresses **locally**, never in cluster-wide Ray env vars.
Match `MOONCAKE_HOST_ID` for colocated workers and daemons on each host.
Try `MC_ENABLE_PARALLEL_REG_MR=1` only for processes using multiple HCAs.
If only storage daemons use multiple HCAs, enable it there, not in the Ray job.
Enable 2 MiB HugeTLB only after checking free pages on **each NUMA node** and
container limits.

## Verify and roll back

V1 logs counter deltas over server-time windows, not exact batch membership.
Warmup and validation windows are drained separately; async work overlapping
validation can be discarded. Rates use summed tokens, not a mean of replicas.
Zero denominators produce no rate. Check `rollout/telemetry/prefix_cache_replica_coverage`
first: idle or unreachable replicas may not contribute.

- `rollout/prefix_cache/hit_rate` = `cached_tokens / prompt_tokens` (all tiers).
  With stats disabled only the completed Ray request fallback is available.
  For ordinary vLLM PD rollouts without Store, only prefill engines count;
  decode handoffs are not a second prompt.
- `rollout/prefix_cache/local_hit_rate` and `external_hit_rate` use each
  tier's own queried tokens. **Do not add them.** `external_share` uses
  externally supplied prompt tokens divided by all prompt tokens, and is
  omitted if source attribution is incomplete.

For connector operations and failures, use vLLM's native Prometheus metrics
and the Store service logs. Use NIC counters for wire traffic.

Compare matched runs with Store off and on, keeping stats enabled in both.
Repeat a long prefix on a second replica under the same weights, verify
external tokens, then publish new weights and check that the first request
cannot reuse old KV. Test a failed load and a sleep/wake cycle. Compare
step time, rollout tokens/s, tail latency and peak host memory. If the gain
does not cover the overhead, remove the recipe and any manual connector
overrides, retain `actor_rollout_ref.rollout.name=vllm`, restart the job, and
stop only services owned by that job.
