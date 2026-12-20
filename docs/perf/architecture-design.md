# Mooncake KV cache pool architecture for vLLM rollout

Last updated: 12/20/2026.

Two replicas can reuse the same prompt prefix while serving one policy version.
After a weight update, neither replica may use KV computed with the old weights.
The implementation splits responsibility between Ray, which coordinates the
replicas, and the vLLM connectors, which move KV blocks. See the
[rollout setup guide](rollout_kv_offload.md) for configuration.

## How Ray starts one master

```text
Driver
  |-- setup_kv_cache_pool() --> named MooncakeMasterActor on the driver node
  |                                 |-- launches mooncake_master
  |<---------- ready address -------|
  |
  +-- LLMServerManager actor
        |-- hybrid pool      --> replica --> vLLM server actors
        +-- standalone pool  --> replica --> vLLM server actors

vLLM engine A <-- Store connector --> Mooncake Store <-- Store connector --> vLLM engine B
```

[LLMServerManager.create](../../verl/workers/rollout/llm_server.py) runs setup
on the driver before launching the manager actor. A driver that constructs
standalone replicas directly must call
[`setup_kv_cache_pool(rollout_cfg)`](../../verl/workers/rollout/vllm/kv_cache_pool.py)
before `init_standalone()`. With `auto_start=False`, the caller supplies a
master address or JSON file.

### Concurrent callers

A separate lookup followed by creation lets two callers miss the same actor
and race to register its name. The fix covers two distinct operations.

1. **Acquire one actor.** Ray resolves `get_if_exists=True` for the name
   `verl_mooncake_master_<job_id>` in the current namespace. Hard node affinity
   (`soft=False`) places the actor on the driver's node. `num_cpus=0` matches
   the manager's scheduling convention. It reserves no logical CPU for the
   actor and does not fix a hang or limit CPU usage by the subprocess.
2. **Start one child.** Every caller invokes `actor.start.remote(master_cfg)`.
   Ray serializes calls to this synchronous actor. The first call launches
   `mooncake_master`, checks the child is alive and probes its TCP listener.
   Subsequent calls return the cached address while the child is alive.
   The first successful start therefore determines the live master's settings.

The driver waits with `ray.get` and writes the returned address into
`kv_cache_pool.mooncake_master.address`. If startup fails, setup kills the
actor and propagates the exception. A later call can start a new master.
Existing engines do not automatically reconnect to a replacement address.

### Lifetime and configuration isolation

The driver's `atexit` callback retains a strong reference to the actor handle.
The hook registry uses both node ID and actor name because a new local Ray
cluster can reuse a job ID. Keying only by name could leave the new actor
without a retained handle. Shutdown is best effort if Ray has already stopped.

The [standard launcher](../../verl/workers/rollout/vllm/vllm_async_server.py)
and [prefill/decode launcher](../../verl/workers/rollout/vllm/vllm_pd_replica.py)
set `MOONCAKE_CONFIG_PATH` in the server's Ray runtime environment. Generated
paths include the job ID and SHA-256 digest of the effective JSON, including the
master address. Identical settings reuse a file. Different settings get distinct
files even when engines start concurrently on one host. Atomic replacement
keeps readers from seeing a partial file. An explicit `config_path` is preserved.

## What happens at a weight update

The [checkpoint engine](../../verl/checkpoint_engine/base.py) and manager use
[`abort_rollout_replicas`](../../verl/workers/rollout/replica.py) to coordinate
the replicas. The key ordering constraint is that **the last successful pause
must precede the first global reset**.

1. The manager serializes pool pause and resume operations with `_pool_lock`.
   Each server closes admission, lets pending submissions reach the engine,
   pauses generation and clears local caches with `reset_connector=False`.
2. In prefill/decode (PD) mode, decode stays available while prefill releases
   outstanding KV blocks. The replica waits for all prefill aborts to settle,
   then attempts every decode abort even if a prefill RPC failed. It propagates
   the error after cleanup. A failed pause prevents the global reset.
3. With `reset`, after every replica returns successfully, the coordinator asks
   the first replica's first server to call `reset_managed_store` once. That
   server checks the pause state and invalidation policy. A failed reset stops
   the update. Standalone callers must include every store client in the barrier.
4. With `salt`, the store stays intact. The request's run namespace and
   `global_steps` determine its cache key. The trainer must advance the step
   before resuming after a weight change. Old entries age out through eviction.

A manager lock cannot pause external clients. Independently paused pools need
exclusive masters for reset. The manager rejects ambiguous or shared addresses
unless both pools use salt. PD requires reset. The generated GPU Store connector
supports salt. The Ascend connector is outside the allowlist and needs NPU
validation. Managed sleep requires `sleep(reset_connector=False)` so sleeping
one engine cannot clear another engine's store.

## Connector selection and test coverage

Non-PD rollout uses a Store connector and rejects `save_decode_cache=True`
through either the typed field or `extra_config`. PD with a managed pool uses
a MultiConnector for Mooncake prefill-to-decode transfer and prefix storage.
The NIXL cases exercise standalone PD transport without a managed pool.

### GPU validation

**Nine passed, zero failed, zero skipped** on 19 December 2026 at
[`20100105`](https://github.com/ElenaViewSynthesis/verl/commit/201001052d23f6fdf42ce76a97e75a9da266cf51).
Two parallel Modal jobs ran Qwen2.5-0.5B-Instruct on NVIDIA H100 80 GB HBM3
GPUs with driver 620.70.10. Mooncake used TCP with sleep disabled.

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

One prefill and one decode engine (1P1D) used two devices at tensor parallel
size 1 and four at size 2. The table lists the job allocation. Pytest call
times exclude setup and teardown and measure test duration only.

The two NIXL cases passed with the Modal-only setting
`kv_connector_extra_config.ucx_backend_params.ucx_error_handling_mode="none"`.
This disables UCX peer failure reporting. The original assertions stayed in
place. Default NIXL behavior, RDMA and Ascend remain unverified by this run.

The [pool test](../../tests/workers/rollout/rollout_vllm/test_vllm_kv_cache_pool.py)
checks cross-replica hits, a cold cache after a simulated version change, and
same-version reuse with salt versus eviction with reset. The
[CPU-offload baseline](../../tests/workers/rollout/rollout_vllm/test_vllm_prefix_cache_versioning.py)
checks versioning independently of Mooncake. The
[PD tests](../../tests/workers/rollout/test_vllm_pd_on_gpu.py) exercise working
transfers. The [CPU contracts](../../tests/workers/rollout/test_multi_pd_contracts_on_cpu.py)
cover failed prefill cancellation and reset guards. The GPU run did not inject
RPC failures or measure training throughput.
