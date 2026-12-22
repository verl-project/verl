# Rollout KV Cache Offload via Mooncake-Store

Last updated: 12/19/2026.

Offload prefix KV blocks from the vLLM rollout engine to a shared
[Mooncake](https://github.com/kvcache-ai/Mooncake) store so long shared
prefixes (system prompt, agentic tool history, `rollout.n` samples per prompt)
get deduplicated across requests and rollout replicas. This also helps
long-tail load balancing: when work migrates to idle rollout replicas, shared
prefix KV reduces the re-prefill cost.

`actor_rollout_ref.rollout.kv_cache_pool` is off by default. When it is enabled,
verl starts one `mooncake_master` for the Ray job, writes the Mooncake JSON,
and attaches a Store connector. A hand-written
`engine_kwargs.vllm.kv_transfer_config` still works while `kv_cache_pool` stays
off. The two cannot be set together.

## Setup Mooncake + vLLM

Follow vLLM's official guide for installing the Mooncake client, starting a
master, and writing the JSON config:
**<https://docs.vllm.ai/en/latest/features/mooncake_store_connector_usage/>**

Install `mooncake-transfer-engine` on GPU or `mooncake-transfer-engine-npu` on
NPU. With `kv_cache_pool` left off, verl only consumes the JSON from that guide.
With `kv_cache_pool.mooncake_master.auto_start=true`, verl launches `mooncake_master` on
the driver and writes `kv_cache_pool.mooncake_master.address`.

## Enable `kv_cache_pool`

Requirements: `rollout.name=vllm`, `enable_prefix_caching=true`, and no
`engine_kwargs.vllm.kv_transfer_config`.

GPU sleep mode requires RDMA. Set `kv_cache_pool.mooncake_store.device_name`
to your RDMA NIC (for example, `mlx5_0`). For standalone rollout without
sleep, set `enable_sleep_mode=False`. Use this setting for TCP.

```yaml
actor_rollout_ref:
  rollout:
    name: vllm
    enable_prefix_caching: true
    kv_cache_pool:
      enabled: true
      mooncake_store:
        device_name: mlx5_0  # Replace with your GPU host's RDMA NIC.
```

Non-PD rollout attaches one Store connector with `kv_role=kv_both`. GPU uses
`MooncakeStoreConnector` (protocol defaults to `rdma`). NPU uses
`AscendStoreConnector` (protocol defaults to `ascend`; `global_segment_size`
must be 1GB-aligned). Each server receives `PYTHONHASHSEED`, `MOONCAKE_CONFIG_PATH`,
and `VERL_RAY_JOB_ID`. Reward and teacher replicas reject the pool.

With PD enabled, each prefill and each decode gets a `MultiConnector`: the P2P
connector first, then the Store connector. GPU P2P stays `MooncakeConnector`.
Ascend P2P is `MooncakeConnectorV2`. Field comments live in
`verl/trainer/config/rollout/rollout.yaml`.

## Manual `kv_transfer_config`

Leave `kv_cache_pool.enabled` false. verl forwards `engine_kwargs.vllm.*` straight
to `vllm serve` as CLI flags. To attach the Mooncake connector, set
`kv_transfer_config`:

```yaml
actor_rollout_ref:
  rollout:
    engine_kwargs:
      vllm:
        kv_transfer_config: |-
          {
            "kv_connector": "MooncakeStoreConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
              "mooncake_config_path": "/path/to/mooncake_config.json"
            }
          }
```

Or as a Hydra CLI override:

```bash
+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_transfer_config.kv_connector=MooncakeStoreConnector \
+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_transfer_config.kv_role=kv_both \
+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_transfer_config.kv_connector_extra_config.mooncake_config_path=/path/to/mooncake_config.json
```

## RL correctness: hard reset on every weight update

With managed `reset`, verl pauses every replica (including both PD roles)
and clears local caches before one engine clears the store. Standalone drivers
must call `abort_rollout_replicas(replicas)` from `verl.workers.rollout.replica`
with every client before changing weights. A replica-local abort only clears
local caches. Managed sleep requires vLLM support for `sleep(reset_connector=False)`.

Give each independently paused pool an exclusive master. For non-PD connectors
that support salt, both pools can instead use `external_kv_cache_invalidation=salt`
to share a master. PD requires reset.

**Required vLLM version**: use vLLM 0.22 or newer. Older builds may leave stale
KV in the Mooncake master after a weight update.

## Salting weight versions instead of a reset

Rollout engines increasingly keep prefix KV beyond GPU memory (KV connectors,
HiCache storage), where the hard reset is either missing or too coarse. In vLLM
0.29 (and still in 0.31), `LMCacheMPConnector` and `HF3FSKVConnector` have no
`reset_cache()`, so the reset is a silent no-op and they keep serving KV from the
previous policy. On SGLang, verl's reset leaves HiCache storage in place. Where
the reset does work, an unmanaged connector's replica-local pause, including fully-async rebalance
aborts that change no weights, wipes a store that other replicas may still be
reading or writing. Set

```yaml
actor_rollout_ref:
  rollout:
    external_kv_cache_invalidation: salt  # default: reset
```

to salt weight versions instead of resetting the external store. Each request
carries the engine's native `cache_salt`, set to `<run id>:<global_steps>`. The
engine mixes it into every prefix block hash, so a store keyed by those hashes
never matches entries written under earlier weights (or by an earlier run),
whether or not it can be reset. Those entries are never read again, so
LRU-style eviction reclaims them ahead of entries still in use. GPU-local caches
are still cleared on every weight update, as with `reset`; only the external
store is kept. vLLM's own sleep (`free_cache_engine`) resets the connector by
default; under `salt` verl passes `reset_connector=False`, so the store also
survives sleep, including `separate_async` switching, which sleeps hybrid
replicas while standalone replicas keep using the same store at the same weight
version. This needs a vLLM with
[vllm#57810](https://github.com/vllm-project/vllm/pull/57810) (after 0.33.0).
On older vLLM, sleep still resets the store and verl logs a warning; results
stay correct, only the cached entries are lost.

Things to know before enabling it:

- **Weight versions come from `global_steps`.** Every weight update must pass a
  new `global_steps`, which all verl trainers do; the checkpoint-engine update
  path raises if it is missing.
- **Nothing is reused across runs.** The run id is drawn per driver process, so a
  resumed job starts with a cold store.
- **Only salt-keyed stores.** On vLLM the KV connector must key its store by
  vLLM's block hashes: `MooncakeStoreConnector`, `OffloadingConnector` (what
  vLLM's `kv_offloading_size` sets up), `LMCacheMPConnector` or
  `HF3FSKVConnector`. Others, such as `LMCacheConnectorV1`, which looks blocks
  up by token ids, are rejected at startup. PD disaggregation is not supported yet.
- **Old entries are evicted, not deleted.** The store needs an eviction policy
  (vLLM's CPU offloading, for example, evicts LRU) and room for at least one
  step's worth of blocks.
- **Backends.** vLLM, SGLang and TRT-LLM all accept the salt. On SGLang it also
  covers HiCache storage (verified with the `file` storage backend), which
  `reset` does not clear. On TRT-LLM the mode only adds the salt; verl
  configures no external store for it.
- The salt is computed when a request passes the server's pause gate, so a
  request held across a weight update is salted with the weights it runs on.

## GPU validation

On 19 December 2026, **all nine cases passed** at [`20100105`](https://github.com/ElenaViewSynthesis/verl/commit/201001052d23f6fdf42ce76a97e75a9da266cf51) with Qwen2.5-0.5B-Instruct on NVIDIA H100 80 GB HBM3 GPUs (driver 620.70.10). Mooncake used TCP with sleep disabled.

| Test case | H100s allocated | Pytest call (s) | Result |
|---|---:|---:|---|
| Two-replica Mooncake pool, reset | 2 | 113.78 | Pass |
| Two-replica Mooncake pool, salt | 2 | 78.04 | Pass |
| CPU-offload prefix versioning, reset | 2 | 66.01 | Pass |
| CPU-offload prefix versioning, salt | 2 | 57.29 | Pass |
| Mooncake 1P1D, TP1 | 4 | 99.30 | Pass |
| Mooncake 1P1D, TP2 | 4 | 80.85 | Pass |
| Mooncake 1P1D with pool, TP1 | 4 | 82.35 | Pass |
| NIXL 1P1D, TP1 | 4 | 74.21 | Pass with UCX override |
| NIXL 1P1D, TP2 | 4 | 80.25 | Pass with UCX override |

The counts show the GPUs allocated per job. Each 1P1D test ran one prefill and one decode engine, using two GPUs at TP1 and four at TP2. Times exclude pytest setup and teardown. They measure test execution, not rollout throughput.

Only the two NIXL cases used `kv_connector_extra_config.ucx_backend_params.ucx_error_handling_mode="none"` in the Modal container. This disables UCX peer failure reporting. The tests kept all assertions. Neither case establishes a pass with default UCX settings.
