Checkpoint Engine
---

### Overview

Checkpoint Engine is an unified abstract layer to synchronize weights between various training backends and inference backends. It provides three unified APIs:
- send_weights: get named tensors from generator and send them in streaming manner.
- receive_weights: return a tensor generator that yield named tensors in streaming manner.
- get_weights: return a tensor generator that yield named tensors in streaming manner, used for each inference instance update weight independently from local cache (e.g share memory, disk).

![checkpoint-engine](https://github.com/wuxibin89/verl/blob/wuxibin/doc_images/docs/_static/checkpoint_engine.png?raw=true)

### Supported Backends

||Comm Library|Topology|Hardware|Performance|Elastic|Use case|
|----|----|----|----|----|----|----|
|naive|torch.distributed|all_gather|NVIDIA/AMD/Ascend|Very High|NA|On-policy training<br>- Actor/rollout colocated
|nccl|NCCL|all_gather+broadcast|NVIDIA GPU & NCCL|Very High|Low: rebuild nccl group|Off-policy training<br>- Actor/rollout disaggregated<br>- Fixed clusters
|hccl|HCCL|all_gather+broadcast|Ascend NPU & HCCL| High|Low: rebuild hccl group|Off-policy training<br>- Actor/rollout disaggregated<br>- Fixed clusters
|nixl|NIXL|all_gather+ring p2p|Various transport backends (D2D, H2H, H2D, etc)<br>- UCX<br>- UCCL<br>- Mooncacke|Medium/High|High: dynamic adjust ring topology|Off-policy training<br>- Actor/rollout disaggregated<br>- Elastic rollout<br>- Rollout fault tolerance<br>- Heterogeneous hardware rollout
|kimi_ckpt_engine|MOONCAKE+NCCL/HCCL|p2p+broadcast|NVIDIA/Ascend|High|Low: rebuild communication group|Off-policy training<br>- Actor/rollout disaggregated<br>- Save checkpoint each time
|mooncake|Mooncake Transfer Engine|all_gather+ring p2p|NVIDIA/Ascend|High|High: dynamic adjust ring topology|Off-policy training<br>- Actor/rollout disaggregated<br>- Fixed clusters
|sharded_p2p|P2PEngine (NIXL / HIXL)|One-sided P2P WRITE from every trainer rank, filtered by rollout TP/EP ownership (direct into vLLM WorkerProc)|NVIDIA/AMD GPU (NIXL/UCX) & Ascend NPU (HIXL)|Very High|High: peers updated per sync, buffers registered once (0 CEWorker on vLLM)|On-policy & off-policy training<br>- Actor/rollout colocated (hybrid) & disaggregated (standalone)<br>- Large MoE with rollout EP & TP

##### kimi_ckpt_engine detail:

In the kimi_ckpt_engine workflow, the actor first offloads the weights to the CPU, and the rollout creates a sub communication group that includes all the cards for the rollout. Then, using Mooncake transfer engine, these weights are transmitted via P2P to a specific worker in the rollout, followed by a broadcast to all other rollout workers.

<img src="https://github.com/kip-cxj/verl/blob/cxj/doc_imgs/docs/_static/kimi_ckpt_engine.png?raw=true" alt="kimi-ckpt-engine" width="50%">

This mode requires the P2P feature of checkpoint_engine. Please ensure you have installed it via pip install 'checkpoint-engine[p2p]' and that your version is 0.4.0 or higher.

In addition, during the installation of checkpoint-engine[p2p], the transfer engine will be installed. However, This library has no prebuilt packages for Ascend devices and must be compiled from source. For detailed compilation instructions, see: [transfer-engine: ascend direct](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/ascend_direct_transport.md)

Note: Important Configuration for Ascend Devices
1. In Ascend 950, you need enable whitelist to support kimi-checkpoint-engine. you should set the following environment variable and create
a json file to add your device ip addresses.

```bash
export HCCL_WHITELIST_DISABLE=0
export HCCL_WHITELIST_FILE=/path/to/whitelist.json
```

In whitelist json file, you need to add IP addresses using the following format.

```json
{ "host_ip": ["ip1"], ["ip2"] }
```

2. If you are using CANN version >= 8.5.0 on Ascend devices, you must set the following environment variable to enable intra-node ROCE:

```bash
export HCCL_INTRA_ROCE_ENABLE=1
```

### Benchmark
1. benchmark setup
- model: Qwen/Qwen3-30B-A3B-Base
- actor: fsdp world_size=2 (we used world_size=4 on the tested Atlas A3 training products, where each NPU had 64 GB of HBM)
- rollout: num_rollout=30 (only receive weight without cuda ipc to vllm/sglang)
```bash
pytest tests/checkpoint_engine/test_correctness_on_gpu.py
pytest tests/checkpoint_engine/test_correctness_on_npu.py
pytest tests/checkpoint_engine/test_special_server_adapter.py
```

2. benchmark result

| hardware | backend | time cost (s) | Bandwidth(GB/s) |
|----|----|----|----|
|4*8 H100, ConnectX-7 400 Gbps (InfiniBand)| NCCL | ~7 | 8.25|
|4*8 H100, ConnectX-7 400 Gbps (InfiniBand)| NIXL | ~7 | 8.25|
|Atlas A3 training products (2 × 16 NPUs within one supernode)| HCCL | ~11 | 5.3|
|Atlas A3 training products (2 × 16 NPUs within one supernode)| kimi_ckpt_engine | offload: 7 update: 3.5 | 16.5|
|2*8 H100, ConnectX-7 400 Gbps (InfiniBand)| mooncake | 5.93 | 9.44|

---

## Sharded P2P (`sharded_p2p`)

### 1. Overview

`sharded_p2p` (`ShardedP2PCheckpointEngine`) is a hardware-neutral, ownership-aware weight synchronization engine designed for large dense and MoE models across both **colocated/hybrid** and **standalone/separate-async** deployments:

- **No trainer-side all-gather:** `send_weights(engine, global_steps)` exports only each trainer rank's local HF-mapped parameter shards via the unified `get_per_tensor_param_shard()` contract across FSDP, VeOmni, and Megatron/MindSpeed (each backend performs pure `weight -> HF safetensor` mapping, and `ShardedP2PCheckpointEngine` applies sharded block quantization uniformly outside the backends). All trainer ranks transmit in parallel.
- **One-sided P2P `WRITE` over pluggable `P2PEngine`:** Uses `verl.plugin.platform.p2p` — **NIXL/UCX** on NVIDIA/AMD GPUs, **HIXL** on Ascend NPUs, and **Loopback** for CPU CI — writing directly into each rollout worker's registered staging ring buffers without creating a cross-cluster NCCL/HCCL communicator.
- **Ownership filtering & rank-local TP slicing:** Each rollout worker advertises its `RolloutLayout` (`get_weight_ownership()`: TP/PP/EP ranks and resident experts) and receives only the parameters it loads. When vLLM reports per-rank TP slice tables (`rank_local_named_tensors`, produced via single-pass `rank_local_bake` dry-run), each TP rank receives only its slice and scatters weights directly into parameter views; `TP=1` or layerwise reload automatically falls back to `named_tensors`.
- **Direct server-driven vLLM receiver (zero `CEWorker` / zero `ServerAdapter`):** On vLLM (`rollout.name=vllm`, `checkpoint_engine.backend=sharded_p2p`, `disaggregation.enabled=False`), `ShardedP2PWeightReceiver` runs directly inside every model-owning vLLM `WorkerProc`, eliminating both the `ServerAdapter` IPC hop in colocated mode and all `CheckpointEngineWorker` actors in standalone mode.
- **Static cached bucket layout:** Control-plane metadata is computed and cached on Step 1 (shrinking broadcast metadata from ~345–567 MB on cold start to ~1.18 MB in steady state), and multi-replica fan-out deduplicates shared sender slices via `merge_box_plans`.

See [`docs/advance/sharded_p2p_weight_sync.md`](../../docs/advance/sharded_p2p_weight_sync.md) for protocol internals.

### 2. Architecture (Colocated / Hybrid & Standalone / Separate Async)

Both deployment modes share a single direct control-plane orchestration path in `CheckpointEngineManager._update_weights_direct_sharded_p2p()` via `RolloutPoolHandle` (`LLMServerManager`) and `vLLMHttpServer._dispatch_sharded_p2p()` -> `vLLMColocateWorkerExtension.sharded_p2p_rpc()`:

![Direct Sharded P2P Architecture (Colocated / Hybrid & Standalone / Separate Async)](../../docs/advance/images/sharded_p2p/sharded_p2p_architecture.svg)

#### Per-Sync Wire Protocol (Double-Buffered Ring, `NB = num_buffers >= 2`)

```text
  rollout worker g -> all trainers:   hello{sync_id, RolloutLayout or digest, cached digests}   (ZMQ)
  trainer rank 0   -> all workers:    sync{sync_id, layout_digest, num_buckets [, layout]}      (ZMQ)
  trainer rank r   -> worker g:       plan{sync_id, plan_key}  (only on cache miss)             (ZMQ)
  for bucket k in 0 .. num_buckets - 1:
      trainer r:  wait ACK(sync_id, k - NB) from every g;
                  pack local slices into send_buf[k % NB];
                  P2P WRITE -> g.recv_buf[k % NB]; send SNX{sync_id, k, r}                      (P2P + ZMQ)
      worker g:   wait SNX from all trainers;
                  receive_buckets(): reassemble >bucket tensors -> on_bucket() -> device sync;
                  send ACK{sync_id, k} to all trainers                                          (ZMQ)
```

> **Note:** Non-vLLM rollouts or PD-disaggregated setups (`disaggregation.enabled=True`) automatically fall back to the `CheckpointEngineWorker` path. On vLLM 0.34+ direct reload, `bind_layout()` runs inside `_weight_reload_context()` and `rank_local_bake.bake()` runs inside `_checkpoint_layout_for_bake()` so dry-run probes see checkpoint-layout parameter views for PWAL-transposed weights (e.g., `vllm-ascend` `FusedMoE`).

### 3. Configuration & Platform Notes

```yaml
actor_rollout_ref:
  rollout:
    name: vllm
    mode: async
    checkpoint_engine:
      backend: sharded_p2p
      update_weights_bucket_megabytes: 512
      engine_kwargs:
        sharded_p2p:
          device: auto             # "auto" (accelerator HBM, or "cpu" if backend lacks device RDMA), "cuda", "npu", or "cpu"
          p2p_backend: auto        # "auto" (nixl on GPU, hixl on NPU), "nixl", "hixl", or "loopback"
          rollout_dtype: bfloat16  # wire dtype for floating-point weights; match rollout model dtype
          ownership: adapter       # "adapter" (rollout ownership + rank-local TP slicing) or "all"
          ephemeral_buffers: true  # default: true in colocated mode, false in standalone mode
```

| Option | Default | Notes |
|---|---|---|
| `update_weights_bucket_megabytes` | `512` | Staging ring holds `num_buffers=2` buckets per process (`2 × bucket_size` on trainer and rollout). Lower to `256` under tight HBM. |
| `device` | `"auto"` | Uses `cuda`/`npu` HBM when supported by the P2P backend, falling back to pinned host `"cpu"` staging on Host-RoCE-only setups. |
| `p2p_backend` | `"auto"` | Selects `"nixl"` (CUDA/ROCm, requires `pip install nixl`) or `"hixl"` (Ascend CANN HIXL); `"loopback"` is available for CPU tests. |
| `ownership` | `"adapter"` | Enables `RolloutLayout` filtering and `rank_local_named_tensors` TP slicing (`"all"` disables filtering for debugging). |
| `ephemeral_buffers` | `True` (colocated)<br>`False` (standalone) | On CUDA/NIXL, `True` frees registered staging HBM in `finalize()` between syncs. On Ascend/HIXL (`supports_reregister=False`), staging buffers stay registered with a one-time warning if `True` is passed. |

### 4. Performance & Correctness Benchmarks

All evaluations below run end-to-end with real training engines (`VeOmni` / `Megatron-Core` / `MindSpeed` / `FSDP2`) and real **`vLLM 0.34.0`** (`VLLM_RELOAD_MODE=direct`, `bucket_mb=512`), reporting **steady-state median latency across Steps 2–4** (Step 1 cold start + Step 2 full weight mutation check + per-parameter bit-exact hash parity against the baseline backend + real `generate()` smoke verification).

![Direct Sharded P2P End-to-End Performance Benchmarks](../../docs/advance/images/sharded_p2p/sharded_p2p_benchmark.svg)

#### 4.1 Colocated / Hybrid Mode

##### A. Ascend 950DT 64-NPU Cluster (4 × 16 NPUs, Atlas 950 SuperPoD, CANN `9.3.0.P036`, HIXL, 23 runs)

| Model (BF16 Size) | Trainer Framework | Rollout Parallelism | `naive` IPC (s) | `sharded_p2p` (s) | Speedup | Steady Peak HBM Δ (`p2p − naive`) | Cross-Backend Bit-Exact |
|---|---|---|---:|---:|---:|---:|---|
| **Qwen3.5-122B-A10B** (245.1 GB) | VeOmni (`SP2/EP8`, `HSDP32/EP8`, `EP64`) | `TP4–16 / DP4–16 / EP64` | 12.20–12.61 | **3.81–4.38** | **2.78×–3.04×** | **-1.28 to -1.29 GB** | `67,584 / 67,584` (0 err) |
| **Qwen3.5-122B-A10B** (245.1 GB) | Megatron / MindSpeed (4D–6D) | `TP4–8 / DP8–16 / EP64` | 10.62–12.30 | **3.68–4.22** | **2.88×–2.91×** | **-8.29 to -8.60 GB** | Zero-override + Step-2 + gen PASS |
| **Qwen3-235B-A22B** (470.2 GB) | VeOmni (`SP2/EP16`, `HSDP32/EP16`, `EP64`) | `TP4–16 / DP4–16 / EP64` | 18.85–19.11 | **5.57–6.52** | **2.93×–3.15×** | **-0.83 GB** | `54,336 / 54,336` × 2 (0 err) |
| **Qwen3-235B-A22B** (470.2 GB) | Megatron / MindSpeed (4D–6D) | `TP4–8 / DP8–16 / EP64` | 17.89–20.79 | **5.68–6.28** | **3.15×–3.31×** | **-2.57 to -2.71 GB** | `54,336 / 54,336` × 2 (0 err) |
| **DeepSeek-V4.1-Flash** (552B / 1,104.1 GB) | VeOmni (`CP2/EP16`, `HSDP32/EP32`, `EP64`) | `TP1 / DP64 / EP64` (`2.02 TiB` wire) | 45.55–47.91 | **24.66–25.05** | **1.82×–1.91×** | **-1.00 to -2.66 GB** | `78,336 / 78,336` × 2 (0 err) |

- **Highlights:** Lower steady-state peak HBM in **10/10** pairs (under Megatron 122B `TP2/PP2/EP8` at `gpu_memory_utilization=0.55`, `naive` OOMs while `sharded_p2p` succeeds at `3.83s`). On DeepSeek-V4.1-Flash 552B (`2.02 TiB` aggregate wire payload), `sharded_p2p` achieves **`~86.7–88.0 GB/s`** aggregate throughput and beats `naive` even on Step-1 cold start (`49.06–49.66s` vs `54.12–56.99s`). All 3 models achieve **`0 unsupported`** in `rank_local_bake` and shrink control-plane metadata from `345–567 MB` (Step 1) to `1.18 MB` (Steps 2–4).

##### B. NVIDIA H20 16-GPU Cluster (2 × 8 H20-96GB, NVLink + 8×200 Gb/s RoCEv2, NIXL `1.5.2`)

| Model (BF16 Size) | Trainer → Rollout Parallelism | `naive` IPC (s) | `vllm_ipc` (s) | `sharded_p2p` (s) | Speedup vs `naive` / `vllm_ipc` | Eff. Model Throughput |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3.5-35B-A3B** (70.2 GB) | VeOmni `SP2/EP8` → `TP4/DP4/EP16` | 3.16 | 3.21 | **1.22** (send `0.69`) | **2.59× / 2.63×** | **57.7 GB/s** |
| **Qwen3.5-122B-A10B** (245.1 GB) | VeOmni `SP2/EP8` → `TP4/DP4/EP16` | 6.63 | 5.96 | **2.39** (send `1.84`) | **2.78× / 2.50×** | **102.8 GB/s** |
| **Qwen3-235B-A22B** (470.2 GB) | VeOmni `SP2/EP8` → `TP8/DP2/EP16` | 10.02 | 9.03 | **3.71** (send `3.08`) | **2.71× / 2.44×** | **126.9 GB/s** |
| **Qwen3-235B-A22B** (470.2 GB) | VeOmni `EP16` (aligned) → `TP8/DP2/EP16` | 10.02 | 9.03 | **2.42** (send `1.68`) | **4.14× / 3.73×** | **194.3 GB/s** |
| **Qwen3-235B-A22B** (470.2 GB) | Megatron `TP2/PP4/EP4` → `TP8/DP2/EP16` | 11.63 | 10.98 | **4.75** (send `4.00`) | **2.45× / 2.31×** | **99.0 GB/s** |

#### 4.2 Standalone / Separate Async Mode (Cross-Node Disaggregated)

##### Ascend 950DT 32-NPU Cross-Node (2 × 16 NPUs, `16T → 16R`, `sharded_p2p` [`ce_workers=0`] vs `HCCLCheckpointEngine` [`ce_workers=16`], 10 pairs / 20 runs)

| Model (BF16 Size) | Trainer Framework & Parallelism | Rollout Parallelism | `HCCL` Sync1 / Steady (s) | `sharded_p2p` Sync1 / Steady (s) | Model Throughput | Steady Speedup | Cross-Backend Bit-Exact |
|---|---|---|---:|---:|---:|---:|---|
| **Qwen3.5-122B** (245.1 GB) | VeOmni `SP2/EP8/FSDP16` | `TP8 / DP2 / EP16` | 22.98 / 11.61 | **12.89 / 2.55** | **96.31 GB/s** | **4.56×** | `16,896 / 16,896` (0 err) |
| **Qwen3.5-122B** (245.1 GB) | VeOmni `HSDP8(rep=2)/EP8` | `TP4 / DP4 / EP16` | 22.15 / 11.76 | **12.57 / 2.55** | **96.06 GB/s** | **4.61×** | `16,896 / 16,896` (0 err) |
| **Qwen3.5-122B** (245.1 GB) | VeOmni `EP16/FSDP16` (aligned) | `TP16 / DP1 / EP16` | 22.06 / 11.32 | **12.59 / 2.36** | **103.73 GB/s** | **4.79×** | `16,896 / 16,896` (0 err) |
| **Qwen3.5-122B** (245.1 GB) | VeOmni `SP2/EP8/FSDP16` | `TP2 / DP8 / EP16` | 23.36 / 11.55 | **13.30 / 2.50** | **98.24 GB/s** | **4.63×** | `16,896 / 16,896` (0 err) |
| **Qwen3.5-122B** (245.1 GB) | Megatron `TP2/PP2/EP4/DP4` | `TP8 / DP2 / EP16` | 34.87 / 13.59 | 111.41 / **2.51** | **97.65 GB/s** | **5.41×** | `16,896 / 16,896` (0 err) |
| **Qwen3.5-122B** (245.1 GB) | Megatron `TP2/PP2/CP2/EP2/ETP2/DP2` | `TP4 / DP4 / EP16` | 53.20 / 19.10 | 115.49 / **4.24** | **57.84 GB/s** | **4.51×** | `16,896 / 16,896` (0 err) |
| **Qwen3-235B** (470.2 GB) | VeOmni `SP2/EP8/FSDP16` | `TP8 / DP2 / EP16` | 29.02 / 17.34 | **14.22 / 3.91** | **120.12 GB/s** | **4.43×** | `13,584 / 13,584` (0 err) |
| **Qwen3-235B** (470.2 GB) | VeOmni `HSDP8(rep=2)/EP8` | `TP4 / DP4 / EP16` | 28.38 / 18.07 | **14.10 / 3.84** | **122.54 GB/s** | **4.71×** | `13,584 / 13,584` (0 err) |
| **Qwen3-235B** (470.2 GB) | Megatron `TP2/PP4/EP2/DP2` | `TP8 / DP2 / EP16` | 53.18 / 17.43 | 73.97 / **3.85** | **122.05 GB/s** | **4.53×** | `13,584 / 13,584` (0 err) |
| **Qwen3-235B** (470.2 GB) | Megatron `TP2/PP2/CP2/EP2/ETP2/DP2` | `TP4 / DP4 / EP16` | 47.19 / 19.39 | 108.89 / **5.41** | **86.89 GB/s** | **3.58×** | `13,584 / 13,584` (0 err) |

- **Highlights:** **100% bit-exact across 10/10 pairs (`155,712 / 155,712` parameter slots, `0 mismatch`)** with `ce_workers = 0` (vs `16` in HCCL). On VeOmni, `sharded_p2p` is already **`1.75×–2.04×` faster on Sync 1** and reduces Trainer peak HBM by **`1.32–1.78 GB`**.
- **64-NPU (`32T → 32R`) HCCL scaling reference:** On Qwen3.5-122B VeOmni `SP2/EP8/FSDP32 → TP8/DP4/EP32`, `HCCLCheckpointEngine` (`ce_workers=32`) slows down from `11.61s` (`16T→16R`) to **`12.95s`** (`+11.5%`) because of single-root Rank-0 broadcast, whereas `sharded_p2p` scales aggregate cross-node bandwidth across all participating ranks.

#### 4.3 Multi-Replica Rollout Pools (Colocated & Standalone)

Verified through `LLMServerManager` (`init_hybrid_pool` / `init_standalone_pool`) across `num_replicas = 2, 3, 4, 8` (all runs **100% inter-replica & cross-backend bit-exact**, `0 mismatch`):

| Platform & Mode | Replicas | Model & Parallelism | Baseline (s) | `sharded_p2p` (s) | Speedup | Peak HBM (`base` → `p2p`) |
|---|:-:|---|---:|---:|---:|---|
| Ascend 32-NPU Colocated | `r = 2` | 122B VeOmni → `2 × (TP8/DP2/EP16)` | 11.72 (`naive`) | **3.21** | **3.65×** | 9.43 → **8.15 GB** |
| Ascend 32-NPU Colocated | `r = 2` | 235B Megatron → `2 × (TP8/DP2/EP16)` | 18.19 (`naive`) | **4.61** | **3.94×** | 33.18 → **30.12 GB** |
| Ascend 32-NPU Colocated | `r = 4` (2/node) | 122B VeOmni → `4 × (TP4/DP2/EP8)` | 11.72 (`naive`) | **3.55** | **3.30×** | 16.57 → **15.29 GB** |
| Ascend 32-NPU Colocated | `r = 8` (4/node) | 122B VeOmni (offload) → `8 × (TP4/DP1/EP4)` (`1.89 TiB` fan-out) | 20.78 (`naive`) | **13.15** | **1.58×** | 9.43 → **8.15 GB** |
| NVIDIA H20 8-GPU Standalone | `r = 2, 3, 4` | Qwen3-8B FSDP2 (`4T→4R`, `2T→6R` asymmetric) | 0.54–0.69 (`NCCL`) | **0.40–0.55** | **1.24×–1.41×** | 1.95–2.24 → **0.33–0.76 GB** |
| NVIDIA H20 8-GPU Standalone | `r = 2` | Qwen3-30B-A3B FSDP2 → `2 × (TP2/DP1/EP2)` | 2.31 (`NCCL`) | **0.98** | **2.37×** | 2.19 → **0.34 GB** |

> **Engineering note (Megatron Step-1 cold start):** On Megatron-Bridge models, Step 1 carries a one-time export/planning cost (`74–115s` in 32-NPU standalone, `202–352s` in 64-NPU colocated, with transient Step-1 HBM overhead) before dropping `33–95×` to `2.51–6.28s` steady-state on Steps 2–4.

### 5. Low-Precision Quantized Weight Sync

`sharded_p2p` supports trainer-side sharded block quantization (aligned with [`docs/low_precision/qat.md`](../../docs/low_precision/qat.md) and RFC [#8919](https://github.com/verl-project/verl/issues/8919)), quantizing BF16 parameter shards directly on each trainer rank **without** trainer-side BF16 weight `all_gather`. This shrinks wire payload and staging HBM by **~1.94×** (FP8 / MXFP8) to **~3.76×** (MXFP4) while preserving bit-exact equivalence with full-tensor export.

![Low-Precision Quantized Sharded P2P Architecture](../../docs/advance/images/sharded_p2p/sharded_p2p_quant_architecture.svg)

#### 5.1 Architecture & Dataflow

Quantization is decoupled from both training backends and the P2P transport through four clean layers:

1. **Pure Backend HF Shard Export (`get_per_tensor_param_shard`):** Every training backend (`FSDP2`, `VeOmni`, `Megatron / MindSpeed`) exposes only unquantized local shards mapped to canonical HF safetensor names and global placements (`BlockPlacement` or `IndexedPlacement`), without performing weight gathers or quantization. Models with custom HF layouts (e.g., Kimi-K3, DeepSeek-V4 / V4.1) provide a collective-free `ExportNameMapper`.
2. **Unified Sharded Quantizer (`ShardedWeightQuantizer`):** Sits in `verl/workers/qat/` outside the training backends and transforms `(hf_name, bf16_shard, ShardSpec)` into quantized `(weight, scale)` shard pairs with `preserve_dtype=True`. It supports two execution paths:
   - **Rank-local block quantization (default, zero collectives):** Validates `(B_r, B_c)` shard boundary alignment and runs local TileLang `fp8_quant` / `fp4_quant` kernels directly on each rank's shard.
   - **Cross-rank 2D row-cut quantization (VeOmni / FSDP2 dense `Shard(0)` only):** When a 2D block-quantized dense linear weight is row-sharded across `dp_shard_sp` with `chunk % B_r != 0`, interior complete blocks stay on the local fast path while at most two partial boundary row bands exchange tiny FP32 `amax` vectors via `all_reduce(MAX)` over `dp_shard_sp`. Each global block row `b` is written by the unique rank owning row `b * B_r` (producing one contiguous scale slice `[ceil(r0 / B_r), ceil((r0 + nr) / B_r))` and `0` bytes on non-owning ranks).
   - **Zero-compute layout pass (`meta_only=True`):** Step-1 `_build_layout()` invokes the same stream with `device="meta"` tensors, validating alignment and emitting exact output names, wire dtypes, and placements with zero quantization kernels and zero collectives.
3. **Dtype-Preserving P2P Transport (`ShardedP2PCheckpointEngine`):** Compiles static `BucketLayout` and `WriteSlice` / `BoxWriteSlice` plans once on Step 1, preserves quantized (`fp8`, packed `uint8` `fp4`, `e8m0`/`fp32` scales) and FP32 parameter dtypes without casting to `rollout_dtype`, skips non-contributing HSDP replicas (`contributes=False`), and streams buckets via one-sided P2P `WRITE` (NIXL / HIXL).
4. **Ownership-Filtered vLLM Receiver (`ShardedP2PWeightReceiver`):** Filters incoming shards by rollout EP/PP ownership (`owned_name_filter()` matches `.weight`, `.weight_packed`, `.weight_scale`, `.weight_scale_inv`, and `.scale`) and loads buckets inside `_weight_reload_context()` so `process_weights_after_loading()` runs once after all buckets arrive.

#### 5.2 Supported Precision Formats

All supported schemes share a parameterized 2D block descriptor `(B_r, B_c, pack_factor, scale_dtype, scale_fmt, wire_keys)`:

| Precision / Config | Block `(B_r, B_c)` | Scale / Wire Layout | Target Modules | Support Status |
|---|---|---|---|---|
| **`MXFP8`** (`compressed-tensors`) | `(1, 32)` | `uint8` E8M0, `pack=1` (`weight`, `weight_scale` / `weight_scale_inv`) | Dense Linear + MoE | Supported (rank-local) |
| **`MXFP4`** (`compressed-tensors`) | `(1, 32)` | `uint8` E8M0, `pack=2` (`weight_packed`, `weight_scale`) | MoE routed experts (Linear: BF16 or `MXFP8`) | Supported (rank-local) |
| **`FP8_BLOCK` / Native `fp8`** | `(128, 128)` | `float32` (`weight_scale` / `weight_scale_inv`), `pack=1` | Dense Linear + MoE | Supported (local + VeOmni/FSDP2 dense cross-rank) |
| **DeepSeek-V4 / V4.1 Native** | Linear: `(32, 32)` FP8<br>MoE: `(1, 32)` FP4 | `uint8` UE8M0, `.scale` suffix (`pack=1` dense / `pack=2` MoE) | Native HF release checkpoint | Supported (local + VeOmni/FSDP2 dense cross-rank) |
| **`NVFP4` (`1×16` / `16×16`)** | Requires per-tensor `global_scale` | `float8_e4m3fn` + `fp32` `global_scale` | MoE / Linear | Unsupported (fail-fast `NotImplementedError`) |

#### 5.3 Alignment Constraints & Design Tradeoffs

**Core Constraint — Single Supported Cross-Rank Case:**
Only **VeOmni / FSDP2 dense linear 2D block quantization under `Shard(0)` (including HSDP `(Replicate(), Shard(0))`)** supports cross-rank quantization blocks. Every other backend and sharding axis — all `1×32` schemes, **Megatron TP / EP / ETP**, and **VeOmni MoE `ep_fsdp`** — is strictly constrained to **rank-local block quantization** (`r0 % B_r == 0`, `nr % B_r == 0`, `c0 % B_c == 0`, `nc % B_c == 0`) and fails fast with a diagnostic `ValueError` at layout time if a shard crosses a block boundary.

| Backend | Parameter Kind | Trainer Sharding | Local Shard Geometry (`[M, N]`) | `1×32` (`MXFP8` / `MXFP4`) | 2D `(B_r, B_c)` (`32×32` / `128×128`) | Cross-Rank Policy |
|---|---|---|---|---|---|---|
| **VeOmni / FSDP2** | Dense / Attn / MLP / Shared Expert | `Shard(0)` or HSDP `(Replicate(), Shard(0))` | `[M_local, N]`, offset `(r0, 0)` | Always aligned (local) | Aligned when `chunk % B_r == 0`; otherwise boundary `amax` `all_reduce(MAX)` over `dp_shard_sp` | **Supported (sole cross-rank case)** |
| **VeOmni** | MoE Experts `[E, out, in]` | `EP=1 Shard(0)` or `EP + FSDP Shard(0)` | Whole experts `[E_l / ep_fsdp, out, in]` | Always aligned (local) | Always aligned (local) | Local only |
| **VeOmni** | MoE Experts `[E, out, in]` | `EP + FSDP Shard(1)` (default) | `[E_l, out / ep_fsdp, in]` | Always aligned (local) | Aligned iff per-projection row cuts divide `B_r` (respecting `gate`/`up` seam) | **Fail-fast if unaligned** (use aligned `ep_fsdp` or `expert_fsdp_shard_dim=0`) |
| **VeOmni** | Transposed MoE `[E, in, out]` (`gpt_oss`) | `EP + FSDP Shard(1)` | `[E_l, in / ep_fsdp, out]` | Local if `in` cut 32-aligned | Local if `in` cut `B_c`-aligned | **Fail-fast if unaligned** |
| **Megatron** | Dense / Attn / MLP | TP ColumnParallel (`[M/TP, N]`) / RowParallel (`[M, N/TP]`) | Rectangular TP cut | Local (`(N/TP) % 32 == 0`) | Local (`(M/TP) % B_r == 0` or `(N/TP) % B_c == 0`) | **Fail-fast if unaligned** |
| **Megatron** | MoE Experts | `EP` (`ETP=1`), or `EP + ETP` (`fc1` ColParallel, `fc2` `etp_coalesce`) | `[I/ETP, H]` / coalesced `[H, I]` | Always aligned (local) | Local (`(I/ETP) % B_r == 0`; `fc2` always aligned) | **Fail-fast if unaligned** |

**Key Architectural Tradeoffs:**

1. **Why cross-rank 2D blocks are supported *only* for VeOmni / FSDP2 dense `Shard(0)`:**
   - Under large `dp_shard_sp` (e.g., `FSDP=8/16/64`), small dense projections such as `Qwen3.5` `k_proj`/`v_proj` `(512, 2048)` or `DeepSeek-V4.1` `wq_a` `(1280, 5120)` inevitably shard below `B_r` (`nr = 64, 32, 20`). Because FSDP2 dense sharding is a uniform 1D row split, boundary `amax` reduction requires only one `all_reduce(MAX)` of a few KB over `dp_shard_sp` (with empty tail ranks participating to prevent deadlock) and guarantees a single contiguous owner per scale tile.
   - By contrast, Megatron TP/ETP and VeOmni MoE `ep_fsdp` dimensions are naturally multiples of `32`/`128` in practical training topologies (and VeOmni MoE can always fall back to `expert_fsdp_shard_dim=0` for whole-expert sharding). Supporting cross-rank reductions across arbitrary column cuts, TP/ETP axes, and fused `gate`/`up` MoE seams would introduce multi-group collective coordination and non-contiguous scale ownership for negligible practical gain, so those paths deliberately enforce local alignment and fail fast.
2. **`amax`-only exchange vs. BF16 weight `all_gather`:**
   - Exchanging only boundary block `amax` values preserves the core `sharded_p2p` memory invariant: trainer ranks never materialize full BF16 dense weights, yet produce bit-identical FP8 payloads and scales to full-tensor quantization.
3. **Fail-fast over silent fallback:**
   - Unsupported unaligned cuts and per-tensor `global_scale` schemes (`NVFP4`) raise immediately during Step-1 `meta_only=True` planning rather than silently emitting mismatched scales or triggering an unexpected OOM-prone BF16 gather.

#### 5.4 Rollout Receiver Scope & Known Limitations

- **Ownership filtering (`named_tensors` + EP/PP):** Quantized refits currently use `named_tensors` with EP/PP ownership filtering (`layer_range`, `local_experts`), immediately achieving `1/EP` traffic filtering on MoE expert weights and scales while remaining compatible with both direct reload and layerwise reload (e.g., `vllm-ascend` native `fp8` `128×128`, where PWAL replaces `weight_scale_inv` with transposed `weight_scale`).
- **Quantized `TP > 1` slicing (follow-up):** `rank_local_named_tensors` TP slicing is currently disabled for quantized weights (every TP rank receives the full linear weight + scale and slices inside `load_weights()`). Pairing each weight box `((r0, nr), (c0, nc))` with its scale box `((r0 // B_r, nr // B_r), (c0 // B_c, nc // B_c))` (or adopting vLLM 0.34+ `BoxSource`) is left as a clean follow-up.

#### 5.5 Ascend 950DT / 950PR VeOmni Verification Plan & Results (`R3=ON`, `QAT=OFF`)

All runs below use `scripts/rollout_logprob_diff.py --backend veomni --engine vllm --r3-router-replay` (QAT disabled) on Ascend 950DT (`96 GiB` HBM per NPU) or Ascend 950PR (`128 GiB` HBM per NPU, noted per row). For `Qwen3.5-35B-A3B-Base` / `Qwen3.5-35B-A3B` (`qwen3_5_moe`, 40 layers, 256 experts, `H=2048, I_moe=512, I_shared=512`), `linear_attn.in_proj_[ab]` (`(32, 2048)`) is ignored via `--quant-ignore 're:.*linear_attn\.in_proj_[ab]$'` (or `ignored_layers` for native `fp8`).

##### A. `Qwen/Qwen3.5-35B-A3B-Base` & `Qwen/Qwen3.5-35B-A3B` (Ascend 950DT 1×8 / Ascend 950PR 1×8 & 1×16)

| ID | VeOmni Parallelism | vLLM Rollout | Quant (`linear` / `moe`) | Block / Group Format | Sync Backend | Refit Rounds | `k3_kl` (text / mm) | Status |
|---|---|---|---|---|---|---|---|---|
| **Q1a** | `EP=8, FSDP=8` | `TP=2` | `BF16` / `BF16` | BF16 + FP32 `A_log`/`norm` | `naive` | 1 | `0.000240` / `0.000504` | ✅ PASS |
| **Q1b** | `EP=8, FSDP=8` | `TP=2` | `BF16` / `BF16` | BF16 + FP32 `A_log`/`norm` | `sharded_p2p` | 2 | `0.000212` / `0.000538` (`overall=0.000431`; r1=`0.000404`, r2=`0.000431`) | ✅ PASS |
| **Q2a** | `EP=8, FSDP=8` | `TP=2` | `MXFP8` / `MXFP8` | Linear `1×32` E8M0 + MoE `1×32` E8M0 | `naive` | 1 | `0.002982` / `0.004390` | ✅ PASS |
| **Q2b** | `EP=8, FSDP=8` | `TP=2` | `MXFP8` / `MXFP8` | Linear `1×32` E8M0 + MoE `1×32` E8M0 | `sharded_p2p` | 2 | `0.002855` / `0.004031` (`overall=0.003602`; r1=`0.003790`, r2=`0.003602`) | ✅ PASS |
| **Q3** | `EP=8, FSDP=8` | `TP=2` | `MXFP8` / `BF16` | Linear `1×32` E8M0, MoE BF16 | `sharded_p2p` | 1 | `0.002013` / `0.003705` (`overall=0.003108`) | ✅ PASS |
| **Q4** | `EP=8, FSDP=8` | `TP=2` | `BF16` / `MXFP8` | Linear BF16, MoE `1×32` E8M0 | `sharded_p2p` | 1 | `0.000942` / `0.001405` (`overall=0.001226`) | ✅ PASS |
| **Q5a** | `EP=8, FSDP=8` | `TP=2` | `BF16` / `MXFP4` | Linear BF16, MoE `1×32` FP4 (`pack=2`, W4A8) | `naive` | 1 | `0.005047` / `0.007216` (`overall=0.006460`) | ✅ PASS |
| **Q5b** | `EP=8, FSDP=8` | `TP=2` | `BF16` / `MXFP4` | Linear BF16, MoE `1×32` FP4 (`pack=2`, W4A8) | `sharded_p2p` | 2 | `0.005292` / `0.006765` (`overall=0.006197`; r1=`0.005984`, r2=`0.006197`) | ✅ PASS |
| **Q6a** | `EP=8, FSDP=8` | `TP=2` | `MXFP8` / `MXFP4` | Linear `1×32` FP8 + MoE `1×32` FP4 (`pack=2`) | `naive` | 1 | `0.007013` / `0.009177` (`overall=0.008342`) | ✅ PASS |
| **Q6b** | `EP=8, FSDP=8` | `TP=2` | `MXFP8` / `MXFP4` | Linear `1×32` FP8 + MoE `1×32` FP4 (`pack=2`) | `sharded_p2p` | 2 | `0.006755` / `0.009886` (`overall=0.008761`; r1=`0.008470`, r2=`0.008761`) | ✅ PASS |
| **Q7** | `EP=4, FSDP=8` (`ep_fsdp=2`) | `TP=2` | `MXFP8` / `MXFP4` | 2D `EP×FSDP2` MoE sharding (`1×32`) | `sharded_p2p` | 2 | `0.007846` / `0.010173` (`overall=0.009221`; r1=`0.008768`, r2=`0.009221`) | ✅ PASS (sync & 2-round parity OK; `mm` +0.00017 over default 0.010 gate under `QAT=OFF` W4A8) |
| **Q8** | `EP=4, HSDP 2×4` (`fsdp_size=4`) | `TP=2` | `MXFP8` / `MXFP4` | HSDP replica dedup (`contributes=False`) | `sharded_p2p` | 1 | `0.007331` / `0.009475` (`overall=0.008716`) | ✅ PASS |
| **Q9** | `EP=8, FSDP=8` | `DP=4, TP=2, EP=8` | `MXFP8` / `MXFP4` | Rollout EP ownership filtering on `.weight_packed`/`.weight_scale` | `sharded_p2p` | 2 | `0.007356` / `0.009927` (`overall=0.009072`) | ✅ PASS |
| **Q10** | `EP=8, FSDP=8` vs `fsdp_size=4` | `TP=2` | `FP8_BLOCK` / `FP8_BLOCK` | 2D `128×128` block (`compressed-tensors`) | `sharded_p2p` | 1 | *N/A* | ⚠️ Unsupported in `vllm-ascend` (`AscendCompressedTensorsConfig._detect_quant_type()` raises `NotImplementedError` on `128×128` `FP8_BLOCK`) |
| **Q10a** | `EP=8, FSDP=8` (1×8 950PR) | `TP=2` | Native `fp8` `128×128` | 2D `128×128` FP32 (`quant_method=fp8`, `fp8_mode=native` baseline) | `naive` | 1 | `0.002099` / `0.003435` (`overall=0.002796`) | ✅ PASS |
| **Q10b** | `EP=8, FSDP=8` (1×8 950PR) | `TP=2` | Native `fp8` `128×128` | Stage-2 2-rank cross-boundary (`nr=64 < 128` on `(512, 2048)` dense weights) | `sharded_p2p` | 2 | `0.002169` / `0.003178` (`overall=0.002703`; r1=`0.002702`, r2=`0.002703`) | ✅ PASS |
| **Q10c** | `EP=16, FSDP=16` (1×16 950PR) | `TP=2` | Native `fp8` `128×128` | Stage-2 4-rank cross-boundary (`nr=32 < 128`, `own_nb=0` on 3/4 ranks) | `sharded_p2p` | 2 | `0.002275` / `0.003314` (`overall=0.002806`; r1=`0.002748`, r2=`0.002806`) | ✅ PASS |
| **Q10d** | `EP=8, HSDP 2×8` (`fsdp_size=8`, 1×16 950PR) | `TP=2` | Native `fp8` `128×128` | Stage-2 2-rank cross-boundary (`nr=64`) + HSDP replica dedup (`contributes=False`) | `sharded_p2p` | 2 | `0.002121` / `0.003371` (`overall=0.002740`; r1=`0.002718`, r2=`0.002740`) | ✅ PASS |

> **Notes on Q10a–Q10d (Stage-2 2D Cross-Rank Verification on Ascend 950PR)**: While `vllm-ascend` rejects `compressed-tensors` `FP8_BLOCK` (**Q10**), it natively supports HF `quant_method="fp8"` with `weight_block_size=[128, 128]`, `activation_scheme="dynamic"`, and `additional_config.fp8_mode="native"` (`AscendNativeFp8BlockLinearMethod` / `AscendNativeFp8BlockFusedMoEMethod`, running with `VLLM_RELOAD_MODE=layerwise` / `VERL_VLLM_USE_LOAD_PLAN=0` because `process_weights_after_loading()` deletes `weight_scale_inv` and registers transposed `weight_scale`). On `Qwen3.5-35B-A3B`, dense `self_attn.{k_proj,v_proj}` and `mlp.shared_expert.{gate_proj,up_proj}` have `full_shape=(512, 2048)`: `FSDP=8` (**Q10b**, **Q10d**) shards them to `nr=64` (every `128×128` block spans 2 ranks, `own_nb=0` on odd ranks) and `FSDP=16` (**Q10c**) shards them to `nr=32` (every `128×128` block spans 4 ranks, `own_nb=0` on 3/4 ranks). Across all three Stage-2 topologies and 2 refit rounds, `sharded_p2p` matches the `naive` baseline (**Q10a**, `overall=0.002796`) with `overall k3_kl = 0.002702–0.002806`.

##### B. `DeepSeek/DeepSeek-V4.1-Flash` (8 nodes × Ascend 950DT)

Native checkpoint quantization (`quant_method=fp8`, `weight_block_size=[32, 32]`, `scale_fmt=ue8m0`, `expert_dtype=fp4`): dense/shared linears use **2D `32×32` UE8M0 FP8**, routed experts use **`1×32` E8M0 FP4**, vision tower remains BF16, frozen quantized Engram skipped (reloaded on vLLM via shared host memory), FP32 suffixes preserved. Note that in VeOmni dense FSDP2 shards across `dp_shard_sp = fsdp_size * cp_size`, and `gcd` of all `32×32` dense row dimensions (`512, 1280, 2304, 4096, 5120, 8192, 32768`) is `256 = 8 × 32`, so `dp_shard_sp=8` (`fsdp_size=4, CP=2, EP=8, EMB=8`) guarantees 100% Stage-1 `32×32` alignment on every rank, whereas default `dp_shard_sp=64` (`fsdp_size=-1, CP=2`) shards `wq_a (1280, 5120)` to `nr=20` crossing `(32, 32)` boundaries.

| ID | VeOmni Parallelism | vLLM Rollout | Quant Scheme | Sync Backend | Refit Rounds | `k3_kl` (`text` / `mm`) | Status |
|---|---|---|---|---|---|---|---|
| **D1** | `EP=16, CP=2, EMB=64, dp_shard_sp=64` (8×8=64 NPUs) | `DP=8, TP=1, EP=8` | Native `32×32` FP8 + `1×32` FP4 | `naive` | 1 | `0.007448` / `0.008225` (`overall=0.007922`) | ✅ PASS |
| **D2** | `EP=8, CP=2, EMB=8, fsdp_size=4` (`dp_shard_sp=8`, `HSDP 4×4`, 8×4=32 NPUs) | `DP=4, TP=1, EP=4` (512 MiB P2P bucket) | Native `32×32` FP8 + `1×32` FP4 (Stage-1 aligned) | `sharded_p2p` | 1 | `0.006738` / `0.008212` (`overall=0.007668`) | ✅ PASS |
| **D3** | `EP=16, CP=2, EMB=64, dp_shard_sp=64` (`fsdp_size=-1`, 8×8=64 NPUs) | `DP=8, TP=1, EP=8` | Native `32×32` FP8 + `1×32` FP4 (Stage-1 fail-fast guard check) | `sharded_p2p` | 1 | *N/A* | ✅ PASS (fail-fast `ValueError` on `layers.0.attn.wq_a.weight`: `full_shape=(1280, 5120)`, `local_shape=(20, 5120)`, `global_offset=(20, 0)` crossing `(32, 32)`) |

> **Notes on D2 topology**: On 8×8=64 NPUs with `EP=8` and FP32 master weights (`mixed_precision=true`), 8 ranks/node × 48 FP32 experts exceeds the `2.2 TiB` host RAM budget, whereas 8×4=32 NPUs (`HSDP 4×4`, single-node `DP=4, EP=4` rollout replicas) fits comfortably (`~1.3 TiB / 2.2 TiB` host RAM, `78.6 GiB / 91.8 GiB` NPU HBM with `update_weights_bucket_megabytes=512`). Note also that `DP=4, EP=4` leaves tight HBM headroom for a second `wake_up(tags=["weights"])` because `HixlEngine` retains persistent staging buffers across rounds (`ephemeral_buffers=True` ignored), so 2-round reuse is verified on Q1b/Q2b/Q5b/Q6b/Q7/Q9 while D2 verifies full 1-round end-to-end 552B cross-node HIXL + same-NPU IPC parity against D1 (`overall k3_kl`: `0.007668` vs `0.007922`, `mm`: `0.008212` vs `0.008225`).

##### C. Hardware Bugs Found & Fixed During Ascend 950DT Verification

1. **IPv6 node IP propagation to non-Ray spawned vLLM workers** (`verl/workers/rollout/vllm/vllm_async_server.py`, `verl/plugin/platform/p2p/backends/hixl.py`, `verl/checkpoint_engine/sharded_p2p_checkpoint_engine.py`): propagate `ray.util.get_node_ip_address()` via `VERL_ZMQ_IP` / `VERL_P2P_HOST` and reuse `net_utils.is_valid_ipv6_address` / `get_free_port` instead of socket probing.
2. **vLLM-Ascend `W4A8_MXFP` unpacked `w13_weight`/`w2_weight` naming for `compressed-tensors` MXFP4** (`verl/workers/rollout/vllm/patch/npu_patch.py`, `verl/workers/rollout/vllm/utils/vllm_utils.py`): rewrite `*.weight_packed` → `*.weight` when the target NPU model exposes unpacked fused MoE parameter names.
3. **CANN 9.3.0.P036 HIXL `UB_D2D` same-physical-NPU cross-process transfer failure in colocated mode** (`verl/plugin/platform/p2p/backends/hixl.py`): route same-`(host_boot_id, phy_dev_id)` cross-process device transfers over cached `torch_npu` IPC while keeping all cross-NPU and cross-node transfers on HIXL RDMA.
4. **DeepSeek-V4.1 vision tower falsely matched by FP8 dense suffixes** (`verl/workers/qat/compressed_tensors.py`): `vision.blocks.{0..31}.attn.wo.weight` matched `.attn.wo.weight` and emitted spurious `.scale` tensors; skip `vision.`/`visual.` prefixes in `Fp8ConfigWeightQuantizer.recipe_for_shard()` for `deepseek_v4`.

#### 5.6 NVIDIA GPU Megatron Verification Plan & Results (`R3=ON`, `QAT=OFF`)

All runs below use `scripts/rollout_logprob_diff.py --backend megatron --engine vllm --r3-router-replay` (QAT disabled) on NVIDIA GPUs (2 nodes × 8 GPUs, NIXL/UCX RDMA) with `Qwen/Qwen3.5-35B-A3B` (`qwen3_5_moe`, 40 layers, 256 experts, `H=2048, I_moe=512, I_shared=512`). `linear_attn.in_proj_[ab]` (`(32, 2048)`) is ignored via `--quant-ignore 're:.*linear_attn\.in_proj_[ab]$'`.

##### A. 1-Node 8×GPU — Block Quantization Matrix & `naive` vs `sharded_p2p` Parity (`TP=2, PP=1, EP=8, ETP=1` → Rollout `TP=2`)

| ID | Megatron Parallelism | vLLM Rollout | Quant (`linear` / `moe`) | Block / Group Format | Sync Backend | Refit Rounds | `k3_kl` (text / mm) | Status |
|---|---|---|---|---|---|---|---|---|
| **M1a** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `BF16` / `BF16` | BF16 + FP32 `A_log`/`norm` (baseline) | `naive` | 1 | `0.000462` (`0.000209` / `0.000723`) | ✅ |
| **M1b** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `BF16` / `BF16` | BF16 + FP32 `A_log`/`norm` (unified shard export + Step-2 cached) | `sharded_p2p` | 2 | `0.000440→0.000414` (`0.000226` / `0.000633`) | ✅ |
| **M2a** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `FP8_BLOCK` / `FP8_BLOCK` | Linear `128×128` FP32 + MoE `128×128` FP32 (DeepGEMM) | `naive` | 1 | `0.003193` (`0.002597` / `0.003768`) | ✅ |
| **M2b** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `FP8_BLOCK` / `FP8_BLOCK` | Linear `128×128` FP32 + MoE `128×128` FP32 (Stage-1 aligned `TP=2`) | `sharded_p2p` | 2 | `0.003215→0.003166` (`0.002552` / `0.003762`) | ✅ |
| **M3** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `FP8_BLOCK` / `BF16` | Linear `128×128` FP32, MoE BF16 | `sharded_p2p` | 1 | `0.002194` (`0.001552` / `0.002861`) | ✅ |
| **M4** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `BF16` / `FP8_BLOCK` | Linear BF16, MoE `128×128` FP32 | `sharded_p2p` | 1 | `0.001411` (`0.001126` / `0.001676`) | ✅ |
| **M5a** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `MXFP8` / `MXFP8` | Linear `1×32` E8M0 (CuteDSL) + MoE `1×32` E8M0 (DeepGEMM) | `naive` | 1 | `0.003300` (`0.002765` / `0.003863`) | ✅ |
| **M5b** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `MXFP8` / `MXFP8` | Linear `1×32` E8M0 + MoE `1×32` E8M0 | `sharded_p2p` | 2 | `0.003432→0.003367` (`0.002731` / `0.003969`) | ✅ |
| **M6** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `MXFP8` / `BF16` | Linear `1×32` E8M0, MoE BF16 | `sharded_p2p` | 1 | `0.002666` (`0.002142` / `0.003215`) | ✅ |
| **M7** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `BF16` / `MXFP8` | Linear BF16, MoE `1×32` E8M0 | `sharded_p2p` | 1 | `0.001147` (`0.000878` / `0.001379`) | ✅ |
| **M8a** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `BF16` / `MXFP4` | Linear BF16, MoE `1×32` FP4 (`pack=2`, W4A8 DeepGEMM) | `naive` | 1 | `0.006904` (`0.006093` / `0.007669`) | ✅ |
| **M8b** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `BF16` / `MXFP4` | Linear BF16, MoE `1×32` FP4 (`pack=2`, W4A8 DeepGEMM) | `sharded_p2p` | 2 | `0.006944→0.007072` (`0.006553` / `0.007561`) | ✅ |
| **M9a** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `MXFP8` / `MXFP4` | Linear `1×32` FP8 + MoE `1×32` FP4 (`pack=2`) | `naive` | 1 | `0.009208` (`0.009020` / `0.009372`) | ✅ |
| **M9b** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `MXFP8` / `MXFP4` | Linear `1×32` FP8 + MoE `1×32` FP4 (`pack=2`) | `sharded_p2p` | 2 | `0.009496→0.009378` (`0.008504` / `0.010176`*) | ✅ (parity w/ M9a) |
| **M10** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `FP8_BLOCK` / `MXFP4` | Mixed 2D+1D: Linear `128×128` FP8 + MoE `1×32` FP4 (`pack=2`) | `sharded_p2p` | 2 | `0.009018→0.009140` (`0.008306` / `0.009914`) | ✅ |
| **M11** | `TP=2, PP=1, EP=8, ETP=1` | `TP=2` | `BF16` / `NVFP4` | Fail-fast guard check (`NotImplementedError` on `NVFP4PerTokenWeightQuantizer`) | `sharded_p2p` | 1 | `NotImplementedError` (`NVFP4PerTokenWeightQuantizer`) | ✅ (fail-fast) |

##### B. Megatron 4D/5D Parallelism, Rollout EP Filtering, Stage-1 Guards & 2-Node 16×GPU Cross-Node NIXL

| ID | Nodes × GPUs | Megatron Parallelism | vLLM Rollout | Quant (`linear` / `moe`) | Focus | Sync Backend | Refit Rounds | `k3_kl` (text / mm) | Status |
|---|---|---|---|---|---|---|---|---|---|
| **M12** | 1 × 8 | `TP=2, PP=2, EP=4, ETP=1` | `TP=2` | `MXFP8` / `MXFP4` | PP stage layer partitioning + `1×32` FP8/FP4 | `sharded_p2p` | 2 | `0.009167→0.009213` (`0.008240` / `0.010272`*) | ✅ (parity w/ M9a) |
| **M13** | 1 × 8 | `TP=2, PP=1, EP=4, ETP=2` | `TP=2` | `MXFP8` / `MXFP4` | `ETP=2` (`fc1` `[256, 2048]` ColParallel + `fc2` `etp_coalesce`) | `sharded_p2p` | 2 | `0.009192→0.009223` (`0.008366` / `0.010104`*) | ✅ (parity w/ M9a; `gpu_mem=0.4`) |
| **M14** | 1 × 8 | `TP=2, PP=1, EP=4, ETP=2` | `TP=2` | `FP8_BLOCK` / `FP8_BLOCK` | `ETP=2` with 2D `128×128` (`fc1` `256 % 128 == 0` + `fc2` coalesced) | `sharded_p2p` | 2 | `0.003274→0.003167` (`0.002630` / `0.003709`) | ✅ (`gpu_mem=0.4`) |
| **M15** | 1 × 8 | `TP=2, PP=1, EP=8, ETP=1` | `DP=4, TP=2, EP=8` | `MXFP8` / `MXFP4` | Rollout EP ownership filtering on `.weight_packed`/`.weight_scale` | `sharded_p2p` | 2 | `0.009357→0.009427` (`0.008951` / `0.009828`) | ✅ |
| **M16** | 1 × 8 | `TP=2, PP=1, EP=1, ETP=8` | `TP=2` | `FP8_BLOCK` / `FP8_BLOCK` | Stage-1 2D `(128×128)` boundary fail-fast guard on `fc1` (`nr=512/8=64 < 128`) | `sharded_p2p` | 1 | `ValueError` on `experts.0.gate_proj.weight` `(64, 2048)` | ✅ (fail-fast) |
| **M17** | 2 × 8 (16) | `TP=2, PP=2, EP=8, ETP=1` (`DP=4`) | `DP=8, TP=2, EP=16` | `MXFP8` / `MXFP4` | Cross-node 16-GPU NIXL RDMA + Megatron DP replica dedup + Rollout `EP=16` | `sharded_p2p` | 2 | `0.009484→0.009342` (`0.008713` / `0.009934`) | ✅ |
| **M18** | 2 × 8 (16) | `TP=2, PP=2, CP=2, EP=4, ETP=2` (`DP=2`) | `DP=8, TP=2, EP=16` | `FP8_BLOCK` / `FP8_BLOCK` | Full 5D Megatron (`TP×PP×CP×EP×ETP`) + Cross-node 16-GPU NIXL `128×128` | `sharded_p2p` | 2 | `0.003380→0.003174` (`0.002549` / `0.003768`) | ✅ |

*\*Note: For un-QAT'd `MXFP8 / MXFP4` (`R3=ON, QAT=OFF`), overall `k3_kl` is consistently `~0.0092–0.0095` across `naive` (`M9a`) and `sharded_p2p` (`M9b, M12, M13, M15, M17`), while the multimodal split fluctuates near the default `0.01` threshold (`0.0094–0.0103`).*
