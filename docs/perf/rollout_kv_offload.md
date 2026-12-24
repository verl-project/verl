# Rollout KV Cache Offload via Mooncake-Store

Last updated: 12/24/2026.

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
`engine_kwargs.vllm.kv_transfer_config`. `trainer.v1.trainer_mode=separate_async`
does not support `kv_cache_pool` yet: startup rejects
`kv_cache_pool.enabled=true` in that mode. Use `sync` or `colocate_async`, or
leave the pool off.

```yaml
actor_rollout_ref:
  rollout:
    name: vllm
    enable_prefix_caching: true
    kv_cache_pool:
      enabled: true
      mooncake_store:
        device_name: mlx5_0
```

`rollout.enable_sleep_mode` defaults to `true`. On GPU, vLLM's
`MooncakeStoreConnector` then requires Mooncake `protocol: rdma` (the default)
and a non-empty `kv_cache_pool.mooncake_store.device_name`, or
`device_name_per_gpu` in a hand-written JSON. `protocol: tcp` with sleep left
on is rejected before the engine starts. Set `enable_sleep_mode: false`, or
`engine_kwargs.vllm.enable_sleep_mode: false`, to keep an empty device name.
The hyphenated `enable-sleep-mode` key overrides the same flag, and on PD so
do `disaggregation.prefill_engine_kwargs` / `decode_engine_kwargs`. NPU does
not use this check. In CUDA Mooncake PD, the Store borrows the P2P
TransferEngine by default. Only when borrowing the engine does vLLM ignore
the Store JSON's protocol and device for sleep compatibility. A flat Store has
no P2P engine to borrow.

Non-PD rollout attaches one Store connector with `kv_role=kv_both`. GPU uses
`MooncakeStoreConnector` (protocol defaults to `rdma`). NPU uses
`AscendStoreConnector` (protocol defaults to `ascend`; `global_segment_size`
must be 1GB-aligned). Each server receives `PYTHONHASHSEED`, `MOONCAKE_CONFIG_PATH`,
and `VERL_RAY_JOB_ID`. Reward and teacher replicas reject the pool.

Mooncake mixes Python's `hash()` of the prefix into the block key, and that hash
follows `PYTHONHASHSEED`. The value is fixed when the Python process starts.
Every process that computes those hashes must start with the same value. verl
uses `0`.

With `kv_cache_pool.enabled=true`, verl sets `PYTHONHASHSEED=0` on each rollout
server actor before that process starts:

- the non-PD rollout server
- the PD prefill server
- the PD decode server

vLLM worker processes under each of those servers inherit the server environment,
so they start with `0` as well. The trainer process, and reward or teacher
replicas, do not join the store and do not need this setting.

With PD enabled, GPU and NPU both require `disaggregation.transfer_backend: mooncake`.
The default `nixl` is rejected while `kv_cache_pool` is on. Each prefill and each
decode gets a `MultiConnector`: the P2P connector first, then the Store connector.
GPU P2P stays `MooncakeConnector`. By default, the Store reuses its engine to
avoid registering GPU KV memory twice. Set `kv_cache_pool.extra_config.reuse_pd_transfer_engine: false`
to use a separate Store engine; verl logs a warning about the extra registration. Ascend P2P stays
`MooncakeConnectorV2` and uses its own Store lifecycle. Field comments live in `verl/trainer/config/rollout/rollout.yaml`.

On Ascend with `kv_cache_pool.enabled=true`, vLLM `sleep()` and
`release_kv_cache()` disconnect Mooncake peers before the engine unregisters
KV memory. A pool drains every replica, then disconnects every replica that
supports it, and only then sleeps or releases them.

## Use an external GPU Store

For a non-PD vLLM rollout, provision the Store first and put each node's Mooncake
JSON at the same path. Use a Python environment with the CUDA 13 SDK on the driver
and rollout nodes (`uv sync --locked --extra fsdp --extra vllm --extra mooncake`).
From the verl root, activate that environment and pass four overrides to the existing GRPO script:

```bash
VERL_USE_UV=0 bash examples/grpo_trainer/run_qwen2_5_32b_fsdp.sh \
  actor_rollout_ref.rollout.kv_cache_pool.enabled=true \
  actor_rollout_ref.rollout.kv_cache_pool.mooncake_master.auto_start=false \
  actor_rollout_ref.rollout.kv_cache_pool.mooncake_store.config_path=/etc/mooncake/store.json \
  actor_rollout_ref.rollout.external_kv_cache_invalidation=salt
```

`VERL_USE_UV=0` keeps the script in the prepared environment. `salt` keeps one replica's
weight update from clearing the shared Store; direct OpenAI HTTP requests bypass this salt.
To see local and external hit rates separately, add `actor_rollout_ref.rollout.disable_log_stats=false`.

In the worker JSON, set `global_segment_size` to `0` for `standalone-store`, or to a positive
per-rank size for `embedded` (this memory stays pinned during sleep). Both need a positive
`local_buffer_size`. For RDMA, map physical GPU IDs to NUMA-local HCAs with `device_name_per_gpu`;
on dual-socket storage hosts, bind one storage client per socket. Lookup prefetch and NIC affinity
are optional tuning, not prerequisites.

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

verl does not set `PYTHONHASHSEED` on this path. Start the rollout server and its
vLLM workers with `PYTHONHASHSEED=0`. `main_ppo` forwards `PYTHONHASHSEED` to Ray
actors only when the driver process already has it. For a direct driver launch,
export the variable in the shell that starts `main_ppo`:

```bash
export PYTHONHASHSEED=0
```

A `ray job submit` runtime env does not inherit the submit shell. Put the
variable in the runtime environment file passed to that job, typically
`verl/trainer/runtime_env.yaml`:

```yaml
env_vars:
  PYTHONHASHSEED: "0"
```

## RL correctness: hard reset on every weight update

verl clears both local and Mooncake KV caches at every weight update boundary
to avoid reusing KV from the previous policy.

**Required vLLM version**: use vLLM 0.22 or newer. Older builds may leave stale
KV in the Mooncake master after a weight update.

## Salting weight versions instead of a reset

Rollout engines increasingly keep prefix KV beyond GPU memory (KV connectors,
HiCache storage), where the hard reset is either missing or too coarse. In vLLM
0.29 (and still in 0.31), `LMCacheMPConnector` and `HF3FSKVConnector` have no
`reset_cache()`, so the reset is a silent no-op and they keep serving KV from the
previous policy. On SGLang, verl's reset leaves HiCache storage in place. Where
the reset does work, each replica's pause, including fully-async rebalance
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
  vLLM's block hashes: `MooncakeStoreConnector`, `AscendStoreConnector`,
  `OffloadingConnector` (what vLLM's `kv_offloading_size` sets up),
  `LMCacheMPConnector` or `HF3FSKVConnector`. `kv_cache_pool` emits the first
  on GPU and the second on NPU. Others, such as `LMCacheConnectorV1`, which looks blocks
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

## Verify prefix reuse

V1 reports `rollout/prefix_cache/hit_rate` as total cached tokens divided by
prompt tokens, summed across reporting replicas. With vLLM statistics enabled,
`local_hit_rate` and `external_hit_rate` each use the queries to **that tier**;
do not add them. `external_share` is externally supplied tokens divided by all
prompt tokens when attribution is complete. Check
`rollout/telemetry/prefix_cache_replica_coverage` before comparing steps.
When statistics are disabled only completed verl requests contribute to the
total hit rate. PD counts prefill engines only. These are server-time windows,
not exact training batches; draining validation may exclude overlapping async work.

Test a repeated long prefix on a second replica at the same step, then publish
new weights and verify that old KV no longer hits. For sleep/wake registration,
RDMA traffic and failed loads, consult vLLM and Store metrics/logs; a local
prefix hit alone is not evidence of an external read.
