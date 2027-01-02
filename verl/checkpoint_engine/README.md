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
|sharded_p2p|P2PEngine (NIXL / HIXL)|One-sided P2P READ from trainer canonical slabs, reader-selected TP/EP/PP boxes (direct into vLLM WorkerProc)|NVIDIA/AMD GPU (NIXL/UCX) & Ascend NPU (HIXL)|Very High|High: rollout-agnostic trainers, peers updated per sync (0 CEWorker on vLLM)|On-policy & off-policy training<br>- Actor/rollout colocated (hybrid) & disaggregated (standalone)<br>- Large MoE with rollout EP & TP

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

`sharded_p2p` (`ShardedP2PCheckpointEngine` + `ShardedP2PWeightReceiver`) is a hardware-neutral, one-sided **READ** weight synchronization engine designed for large dense and MoE models across both **colocated/hybrid** and **standalone/separate-async** deployments:

- **No trainer-side all-gather:** `send_weights(engine, global_steps)` exports only each trainer rank's local HF parameter shards via the unified `get_per_tensor_param_shard()` interface (FSDP, VeOmni, Megatron, and MindSpeed). All trainer ranks publish in parallel without knowing rollout topology.
- **One-sided P2P `READ` over pluggable `P2PEngine`:** Uses `verl.plugin.platform.p2p` — **NIXL/UCX** on NVIDIA/AMD GPUs, **HIXL** on Ascend NPUs, and **Loopback** for CPU CI. Each trainer packs canonical slab windows into registered staging buffers, and each rollout worker pulls only its needed byte ranges via `read_ranges`.
- **Reader-side `BoxSource` ownership & TP/EP/PP slicing:** Each rollout worker resolves its own local boxes and scatter views inside vLLM's `_weight_reload_context()` via `PlanLoadsSource` (vLLM native `reload.plan.plan_loads`), `RankLocalBakeSource` (`rank_local_bake.py` dry-run), or full-tensor `BoxSource` fallback (automatically used for EPLB, speculative decoding, layerwise reload, or non-vLLM backends).
- **Direct server-driven vLLM receiver (zero `CEWorker` / zero `ServerAdapter`):** On vLLM (`rollout.name=vllm`, `checkpoint_engine.backend=sharded_p2p`, `disaggregation.enabled=False`), `ShardedP2PWeightReceiver` runs directly inside every model-owning vLLM `WorkerProc`, eliminating both the `ServerAdapter` IPC hop in colocated mode and all `CheckpointEngineWorker` actors in standalone mode.

See [`docs/advance/sharded_p2p_weight_sync.md`](../../docs/advance/sharded_p2p_weight_sync.md) for protocol internals.

### 2. Architecture (Colocated / Hybrid & Standalone / Separate Async)

Both deployment modes share a single direct control-plane orchestration path in `CheckpointEngineManager._update_weights_direct_sharded_p2p()` via `RolloutPoolHandle` (`LLMServerManager`) and `vLLMHttpServer._dispatch_sharded_p2p()` -> `vLLMColocateWorkerExtension.sharded_p2p_rpc()`.

#### Per-Sync Wire Protocol (Streaming One-Sided READ, `NB = num_buffers >= 2`)

```text
  Manager -> trainers & rollouts:  prepare() -> trainer target metas + canonical window layouts
  rollout worker g -> trainers:    JOIN{session_id}                                             (ZMQ)
  for window w in 0 .. num_windows - 1:
      trainer r:  wait CONSUMED(session_id, w - NB) from all joined readers;
                  pack local shards for window w into send_buf[w % NB];
                  broadcast READY{session_id, w} to readers                                     (ZMQ)
      worker g:   wait READY{session_id, w} from all trainers;
                  for each compiled ReadBatch:
                      P2P READ read_ranges(recv_buf, trainer[r].region[w % NB], ranges)         (P2P)
                      WeightInstaller.install_segments(recv_buf, segs)
                  send CONSUMED{session_id, w} to all trainers                                  (ZMQ)
```

> **Note:** Non-vLLM rollouts (such as SGLang) or PD-disaggregated setups (`disaggregation.enabled=True`) automatically fall back to the `CheckpointEngineWorker` path using deterministic canonical batch order.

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
          publish_mode: stream     # "stream" (windowed streaming READ)
          device: auto             # "auto" (accelerator HBM, or "cpu" if backend lacks device RDMA), "cuda", "npu", or "cpu"
          p2p_backend: auto        # "auto" (nixl on GPU, hixl on NPU), "nixl", "hixl", or "loopback"
          num_buffers: 2           # staging ring slots per trainer rank
          recv_buffers: 2          # double-buffered receive staging slots per rollout worker
          ephemeral_buffers: true  # default: true in colocated mode, false in standalone mode
```

| Option | Default | Notes |
|---|---|---|
| `update_weights_bucket_megabytes` | `512` | Staging ring holds `num_buffers=2` windows per trainer rank (`2 × bucket_size`) and `recv_buffers=2` double-buffered receive slots (`2 × bucket_size`) per rollout worker. Lower to `256` (or `recv_buffers=1`) under tight HBM. |
| `publish_mode` | `"stream"` | Streaming windowed one-sided READ protocol. |
| `device` | `"auto"` | Uses `cuda`/`npu` HBM when supported by the P2P backend, falling back to pinned host `"cpu"` staging on Host-RoCE-only setups. |
| `p2p_backend` | `"auto"` | Selects `"nixl"` (CUDA/ROCm, requires `pip install nixl`) or `"hixl"` (Ascend CANN HIXL); `"loopback"` is available for CPU tests. |
| `box_source` | `None` (auto) | Optional override (`"plan_loads"`, `"rank_local_bake"`, `"full"`); defaults to `PlanLoadsSource` -> `RankLocalBakeSource` -> `BoxSource` fallback. |
| `layout_mode` | `"auto"` | Slab layout mode (`"auto"`, `"canonical"`, or `"raw"`). `"auto"` selects `"raw"` when rollout `TP == 1` (skipping column-major `w2`/scale transposes on trainer & rollout) and `"canonical"` when `TP > 1` or unknown. |
| `ephemeral_buffers` | `True` (colocated)<br>`False` (standalone) | On CUDA/NIXL, `True` frees registered staging HBM in `finalize()` between syncs. On Ascend/HIXL (`supports_reregister=False`), staging buffers stay registered with a one-time warning if `True` is passed. |

### 4. Performance & Correctness Benchmarks (Historical Pre-Cutover WRITE-Mode Reference)

> **Note:** The tables below are historical reference evaluations collected on the pre-cutover one-sided WRITE implementation prior to the unified one-sided READ cutover. They are retained as baseline scaling references with real training engines (`VeOmni` / `Megatron-Core` / `MindSpeed` / `FSDP2`) and **`vLLM 0.34.0`** (`VLLM_RELOAD_MODE=direct`, `bucket_mb=512`), reporting **steady-state median latency across Steps 2–4** (Step 1 cold start + Step 2 full weight mutation check + per-parameter bit-exact hash parity against the baseline backend + real `generate()` smoke verification).

#### 4.1 Colocated / Hybrid Mode

##### A. Ascend 950 64-NPU SuperPod Cluster (4 × 16 NPUs, CANN `9.3`, HIXL, 23 runs)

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

##### Ascend 950 32-NPU Cross-Node (2 × 16 NPUs, `16T → 16R`, `sharded_p2p` [`ce_workers=0`] vs `HCCLCheckpointEngine` [`ce_workers=16`], 10 pairs / 20 runs)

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
2. **Unified Sharded Quantizer (`ShardedWeightQuantizer`):** Sits in `verl/workers/qat/` outside the training backends (invoked inside `ShardSpecHFShardSource`) and transforms `(hf_name, bf16_shard, ShardSpec)` into quantized `(weight, scale)` shard pairs with `preserve_dtype=True`. It supports two execution paths:
   - **Rank-local block quantization (default, zero collectives):** Validates `(B_r, B_c)` shard boundary alignment and runs local TileLang `fp8_quant` / `fp4_quant` kernels directly on each rank's shard.
   - **Cross-rank 2D row-cut quantization (VeOmni / FSDP2 dense `Shard(0)` only):** When a 2D block-quantized dense linear weight is row-sharded across `dp_shard_sp` with `chunk % B_r != 0`, interior complete blocks stay on the local fast path while at most two partial boundary row bands exchange tiny FP32 `amax` vectors via `all_reduce(MAX)` over `dp_shard_sp`. Each global block row `b` is written by the unique rank owning row `b * B_r` (producing one contiguous scale slice `[ceil(r0 / B_r), ceil((r0 + nr) / B_r))` and `0` bytes on non-owning ranks).
   - **Low-overhead cold planning (`meta_only=True`):** Step-1 `ShardSpecHFShardSource.plan()` invokes the same stream with `device="meta"` tensors, validating alignment and emitting exact output names, wire dtypes, and placements (compiling global lockstep `StreamWindow`s and marking `ExportGroup.collective=True` for Megatron `etp_coalesce`, Stage-2 cross-boundary FP8, and agreed non-rectangular fallbacks) without running quantization kernels or runtime tensor collectives.
3. **Dtype-Preserving P2P Transport (`ShardedP2PCheckpointEngine`):** Compiles static canonical `StreamWindow` / `SlabLayout` plans once on Step 1, preserves native quantized (`fp8`, packed `uint8` `fp4`, `e8m0`/`fp32` scales) and FP32 parameter dtypes without casting, skips non-contributing HSDP replicas (`contributes=False`), and serves windows via one-sided P2P `READ` (NIXL / HIXL).
4. **Box- & Ownership-Filtered vLLM Receiver (`ShardedP2PWeightReceiver`):** Resolves per-worker load boxes inside `_weight_reload_context()` via `PlanLoadsSource` (native vLLM direct reload), `OwnershipFilterBoxSource` (`box_source="ownership"`, skipping unowned PP layers and EP experts — both weights and scales — for quantized, layerwise, or `vllm-ascend` reloads), or unfiltered `BoxSource()`, so `process_weights_after_loading()` runs once after all windows arrive.

#### 5.2 Supported Precision Formats

All supported schemes share a parameterized 2D block descriptor `(B_r, B_c, pack_factor, scale_dtype, scale_fmt, wire_keys)`:

| Precision / Config | Block `(B_r, B_c)` | Scale / Wire Layout | Target Modules | Support Status |
|---|---|---|---|---|
| **`MXFP8`** (`compressed-tensors`) | `(1, 32)` | `uint8` E8M0, `pack=1` (`weight`, `weight_scale` / `weight_scale_inv`) | Dense Linear + MoE | Supported (rank-local) |
| **`MXFP4`** (`compressed-tensors`) | `(1, 32)` | `uint8` E8M0, `pack=2` (`weight_packed`, `weight_scale`) | MoE routed experts (Linear: BF16 or `MXFP8`) | Supported (rank-local) |
| **`FP8_BLOCK` / Native `fp8`** | `(128, 128)` | `float32` (`weight_scale` / `weight_scale_inv`), `pack=1` | Dense Linear + MoE | Supported (Megatron local + VeOmni dense cross-rank; `FSDPEngine` fail-fast) |
| **DeepSeek-V4 / V4.1 Native** | Linear: `(32, 32)` FP8<br>MoE: `(1, 32)` FP4 | `uint8` / `float8_e8m0fnu` UE8M0, `.scale` suffix (`pack=1` dense / `pack=2` MoE) | Native HF release checkpoint | Supported (Megatron local + VeOmni dense cross-rank; `FSDPEngine` fail-fast) |
| **`NVFP4` (`1×16` / `16×16`)** | Requires per-tensor `global_scale` | `float8_e4m3fn` + `fp32` `global_scale` | MoE / Linear | Unsupported (fail-fast `NotImplementedError`) |

#### 5.3 Alignment Constraints & Design Tradeoffs

**Core Constraint — Single Supported Cross-Rank Case:**
Only **VeOmni / FSDP2 dense linear 2D block quantization under `Shard(0)` (including HSDP `(Replicate(), Shard(0))`)** supports cross-rank quantization blocks. Every other backend and sharding axis — all `1×32` schemes, **Megatron TP / EP / ETP**, and **VeOmni MoE `ep_fsdp`** — is strictly constrained to **rank-local block quantization** (`r0 % B_r == 0`, `nr % B_r == 0`, `c0 % B_c == 0`, `nc % B_c == 0`) and fails fast with a diagnostic `ValueError` at layout time if a shard crosses a block boundary.

| Backend | Parameter Kind | Trainer Sharding | Local Shard Geometry (`[M, N]`) | `1×32` (`MXFP8` / `MXFP4`) | 2D `(B_r, B_c)` (`32×32` / `128×128`) | Cross-Rank Policy |
|---|---|---|---|---|---|---|
| **VeOmni / FSDP2** | Dense / Attn / MLP / Shared Expert | `Shard(0)` or HSDP `(Replicate(), Shard(0))` | `[M_local, N]`, offset `(r0, 0)` | Always aligned (local) | Aligned when `chunk % B_r == 0`; otherwise boundary `amax` `all_reduce(MAX)` over `dp_shard_sp` | **Supported (sole cross-rank case)** |
| **VeOmni** | MoE Experts `[E, out, in]` | `EP=1 Shard(0)` or `EP + FSDP Shard(0)` | Whole experts `[E_l / ep_fsdp, out, in]` | Always aligned (local) | Always aligned (local) | Local only |
| **VeOmni** | MoE Experts `[E, out, in]` | `EP + FSDP Shard(1)` (default) | `[E_l, out / ep_fsdp, in]` | Always aligned (local) | Aligned iff per-projection row cuts divide `B_r` (respecting `gate`/`up` seam) | **Fail-fast if unaligned** (use aligned `ep_fsdp` or `expert_fsdp_shard_dim=0`) |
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

- **Direct quantized slicing (`PlanLoadsSource`):** On vLLM >= 0.34 with active direct reload (`direct_reload_active(model)`), `PlanLoadsSource` (`reload.plan_loads`) derives exact per-rank weight + scale scatter boxes (including quantized `TP > 1` slicing and PP/EP skips) and writes directly into destination parameter views.
- **Ownership filtering fallback (`OwnershipFilterBoxSource`):** When `PlanLoadsSource` is unavailable (e.g., layerwise reload such as `vllm-ascend` native `fp8` `128×128`, where PWAL replaces `weight_scale_inv` with transposed `weight_scale`), `OwnershipFilterBoxSource` (`box_source="ownership"`) skips unowned PP layers and EP experts (both weights and scales), immediately achieving `1/EP` MoE traffic filtering while loading owned tensors via `model.load_weights()`.

#### 5.5 Ascend 950 VeOmni Verification Plan & Results (`R3=ON`)

##### A. `Qwen/Qwen3.5-35B-A3B` — Non-Eager + `QAT=ON` + `R3=ON` (Ascend 950 `2×4` = 8 NPUs & `4×4` = 16 NPUs)

All runs below use `scripts/rollout_logprob_diff.py --backend veomni --engine vllm --r3-router-replay` on Ascend 950 (cross-node Host RoCE + adaptive NPU IPC) with **non-eager VeOmni** (`attn=flash_attention_2`, `rms_norm/rotary_pos_emb=torch_npu`, `rms_norm_gated/causal_conv1d/chunk_gated_delta_rule=triton`, `cross_entropy=chunk_loss`, **QAT** on quantized `gated_mlp`/`moe`, `tilelang`/`fused_npu` on BF16) and **non-eager vLLM-Ascend** (`enforce_eager=false`, `VLLM_RELOAD_MODE=direct` for Q1–Q9, `layerwise` for Q10a–Q10d). `linear_attn.in_proj_[ab]` (`(32, 2048)`) is ignored via `--quant-ignore 're:.*linear_attn\.in_proj_[ab]$'` (or `ignored_layers` for native `fp8`). `Sync Time` reports wall-clock `checkpoint_manager.update_weights()` latency (with pure `sharded_p2p` `sync_s` in parentheses; Q1–Q10d ran in concurrent waves sharing the cluster).

| ID | VeOmni Parallelism | vLLM Rollout | Quant (`linear` / `moe`) | Block / Group Format | Sync Backend | Refit Rounds | Sync Time (`r1` / `r2`) | `k3_kl` (`text` / `mm`) | Status |
|---|---|---|---|---|---|---|---|---|---|
| **Q1a** | `EP=8, FSDP=8` (`2×4`) | `TP=2` | `BF16` / `BF16` | BF16 + FP32 `A_log`/`norm` | `naive` | 1 | `12.93s` | `0.000220` / `0.000633` (`overall=0.000421`) | ✅ PASS |
| **Q1b** | `EP=8, FSDP=8` (`2×4`) | `TP=2` | `BF16` / `BF16` | BF16 + FP32 `A_log`/`norm` | `sharded_p2p` | 2 | `26.66s` (`9.49s`) / **`4.22s`** (`3.25s`) | `0.000213` / `0.000566` (`overall=0.000395`; r1=`0.000377`, r2=`0.000395`) | ✅ PASS |
| **Q2a** | `EP=8, FSDP=8` (`2×4`) | `TP=2` | `MXFP8` / `MXFP8` | Linear `1×32` E8M0 + MoE `1×32` E8M0 | `naive` | 1 | `30.64s` | `0.003595` / `0.005197` (`overall=0.004429`) | ✅ PASS |
| **Q2b** | `EP=8, FSDP=8` (`2×4`) | `TP=2` | `MXFP8` / `MXFP8` | Linear `1×32` E8M0 + MoE `1×32` E8M0 | `sharded_p2p` | 2 | `39.74s` (`16.36s`) / `32.42s` (`31.23s`)* | `0.003521` / `0.005174` (`overall=0.004359`; r1=`0.004006`, r2=`0.004359`) | ✅ PASS |
| **Q3** | `EP=8, FSDP=8` (`2×4`) | `TP=2` | `MXFP8` / `BF16` | Linear `1×32` E8M0, MoE BF16 | `sharded_p2p` | 1 | `27.83s` (`9.74s`) | `0.002965` / `0.004049` (`overall=0.003532`) | ✅ PASS |
| **Q4** | `EP=8, FSDP=8` (`2×4`) | `TP=2` | `BF16` / `MXFP8` | Linear BF16, MoE `1×32` E8M0 | `sharded_p2p` | 1 | `45.67s` (`24.47s`) | `0.000840` / `0.001342` (`overall=0.001115`) | ✅ PASS |
| **Q5a** | `EP=8, FSDP=8` (`2×4`) | `TP=2` | `BF16` / `MXFP4` | Linear BF16, MoE `1×32` FP4 (`pack=2`, W4A8) | `naive` | 1 | `31.03s` | `0.000866` / `0.001267` (`overall=0.001068`) | ✅ PASS |
| **Q5b** | `EP=8, FSDP=8` (`2×4`) | `TP=2` | `BF16` / `MXFP4` | Linear BF16, MoE `1×32` FP4 (`pack=2`, W4A8) | `sharded_p2p` | 2 | `40.46s` (`16.29s`) / **`7.29s`** (`6.18s`) | `0.000851` / `0.001217` (`overall=0.001026`; r1=`0.001085`, r2=`0.001026`) | ✅ PASS |
| **Q6a** | `EP=8, FSDP=8` (`2×4`) | `TP=2` | `MXFP8` / `MXFP4` | Linear `1×32` FP8 + MoE `1×32` FP4 (`pack=2`) | `naive` | 1 | `44.69s` | `0.003757` / `0.005020` (`overall=0.004451`) | ✅ PASS |
| **Q6b** | `EP=8, FSDP=8` (`2×4`) | `TP=2` | `MXFP8` / `MXFP4` | Linear `1×32` FP8 + MoE `1×32` FP4 (`pack=2`) | `sharded_p2p` | 2 | `40.69s` (`15.91s`) / **`7.31s`** (`6.14s`) | `0.003688` / `0.004785` (`overall=0.004281`; r1=`0.004107`, r2=`0.004281`) | ✅ PASS |
| **Q7** | `EP=4, FSDP=8` (`ep_fsdp=2`, `2×4`) | `TP=2` | `MXFP8` / `MXFP4` | 2D `EP×FSDP2` MoE sharding (`1×32`) | `sharded_p2p` | 2 | `43.66s` (`17.25s`) / **`8.66s`** (`7.29s`) | `0.003546` / `0.004832` (`overall=0.004220`; r1=`0.004181`, r2=`0.004220`) | ✅ PASS |
| **Q8** | `EP=4, HSDP 2×4` (`fsdp_size=4`, `2×4`) | `TP=2` | `MXFP8` / `MXFP4` | HSDP replica dedup (`contributes=False`) | `sharded_p2p` | 1 | `44.71s` (`18.63s`) | `0.003621` / `0.005031` (`overall=0.004326`) | ✅ PASS |
| **Q9** | `EP=8, FSDP=8` (`2×4`) | `DP=4, TP=2, EP=8` | `MXFP8` / `MXFP4` | Rollout EP ownership filtering on `.weight_packed`/`.weight_scale` | `sharded_p2p` | 2 | `36.50s` (`13.23s`) / **`5.96s`** (`4.70s`) | `0.003706` / `0.004725` (`overall=0.004232`; r1=`0.004281`, r2=`0.004232`) | ✅ PASS |
| **Q10** | `EP=8, FSDP=8` vs `fsdp_size=4` | `TP=2` | `FP8_BLOCK` / `FP8_BLOCK` | 2D `128×128` block (`compressed-tensors`) | `sharded_p2p` | 1 | *N/A* | *N/A* | ⚠️ Unsupported in `vllm-ascend` (`AscendCompressedTensorsConfig._detect_quant_type()` raises `NotImplementedError` on `128×128` `FP8_BLOCK`) |
| **Q10a** | `EP=8, FSDP=8` (`2×4`) | `TP=2` | Native `fp8` `128×128` | 2D `128×128` FP32 (`quant_method=fp8`, `fp8_mode=native` baseline) | `naive` | 1 | `31.03s` | `0.001961` / `0.003104` (`overall=0.002596`) | ✅ PASS |
| **Q10b** | `EP=8, FSDP=8` (`2×4`) | `TP=2` | Native `fp8` `128×128` | Stage-2 2-rank cross-boundary (`nr=64 < 128` on `(512, 2048)` dense weights) | `sharded_p2p` | 2 | `32.83s` (`12.92s`) / **`13.74s`** (`11.82s`) | `0.002041` / `0.003274` (`overall=0.002679`; r1=`0.002594`, r2=`0.002679`) | ✅ PASS |
| **Q10c** | `EP=16, FSDP=16` (`4×4`) | `TP=2` | Native `fp8` `128×128` | Stage-2 4-rank cross-boundary (`nr=32 < 128`, `own_nb=0` on 3/4 ranks) | `sharded_p2p` | 2 | `41.71s` (`15.38s`) / **`18.71s`** (`13.48s`) | `0.002109` / `0.003079` (`overall=0.002565`; r1=`0.002580`, r2=`0.002565`) | ✅ PASS |
| **Q10d** | `EP=8, HSDP 2×8` (`fsdp_size=8`, `4×4`) | `TP=2` | Native `fp8` `128×128` | Stage-2 2-rank cross-boundary (`nr=64`) + HSDP replica dedup (`contributes=False`) | `sharded_p2p` | 2 | `45.31s` (`21.52s`) / **`25.33s`** (`20.06s`) | `0.001943` / `0.003213` (`overall=0.002547`; r1=`0.002567`, r2=`0.002547`) | ✅ PASS |

> **Notes on Phase 1B (`Q1a–Q10d`, Non-Eager + `QAT=ON` + `R3=ON`)**:
> - **QAT accuracy impact**: Enabling VeOmni QAT cuts `BF16 / MXFP4` (`Q5a/Q5b`) `overall k3_kl` by ~6× (`~0.0062–0.0065` → `0.001026–0.001068`) and `MXFP8 / MXFP4` (`Q6a–Q9`) by ~2× (`~0.0083–0.0092` → `0.004220–0.004451`), matching `naive` baselines across every scheme.
> - **Steady-state sync speedup**: Once Round 1 compiles and caches the `sharded_p2p` plan, Round 2 `update_weights()` drops to **`4.22s`** on BF16 (`3.06×` vs `naive 12.93s`), **`7.29s`** on `BF16/MXFP4` (`4.26×` vs `31.03s`), **`7.31s`** on `MXFP8/MXFP4` (`6.11×` vs `44.69s`), and **`5.96s`** under Rollout `EP=8` (`Q9`). (*`Q2b` Round 2 overlapped with concurrent wave traffic on the shared Host RoCE fabric.)
> - **Stage-2 2D Cross-Rank (`Q10a–Q10d`)**: While `vllm-ascend` rejects `compressed-tensors` `FP8_BLOCK` (**Q10**), it natively supports HF `quant_method="fp8"` with `weight_block_size=[128, 128]`, `activation_scheme="dynamic"`, and `additional_config.fp8_mode="native"` (`VLLM_RELOAD_MODE=layerwise` / `VERL_VLLM_USE_LOAD_PLAN=0` on vLLM-Ascend 0.34 because `process_weights_after_loading()` deletes `weight_scale_inv` and registers transposed `weight_scale`). On `Qwen3.5-35B-A3B`, dense `self_attn.{k_proj,v_proj}` and `mlp.shared_expert.{gate_proj,up_proj}` have `full_shape=(512, 2048)`: `FSDP=8` (**Q10b**, **Q10d**) shards them to `nr=64` (every `128×128` block spans 2 ranks, `own_nb=0` on odd ranks) and `FSDP=16` (**Q10c**) shards them to `nr=32` (every `128×128` block spans 4 ranks, `own_nb=0` on 3/4 ranks). Across all three Stage-2 topologies and 2 refit rounds, `sharded_p2p` matches the `naive` baseline (**Q10a**, `overall=0.002596`) with `overall k3_kl = 0.002547–0.002679`.

##### B. `DeepSeek/DeepSeek-V4.1-Flash` — Ascend 950 (`R3=ON`, `QAT=OFF` & Non-Eager `QAT=ON`)

Native checkpoint quantization (`quant_method=fp8`, `weight_block_size=[32, 32]`, `scale_fmt=ue8m0`, `expert_dtype=fp4`): dense/shared linears use **2D `32×32` UE8M0 FP8**, routed experts use **`1×32` E8M0 FP4**, vision tower remains BF16, frozen quantized Engram skipped (reloaded on vLLM via shared host memory), FP32 suffixes preserved. Note that in VeOmni dense FSDP2 shards across `dp_shard_sp = fsdp_size * cp_size`, and `gcd` of all `32×32` dense row dimensions (`512, 1280, 2304, 4096, 5120, 8192, 32768`) is `256 = 8 × 32`, so `dp_shard_sp=8` (`fsdp_size=4, CP=2, EP=8, EMB=8`) is 100% Stage-1 `32×32` aligned on every rank, whereas `dp_shard_sp=64` (`fsdp_size=-1, CP=2`) shards `wq_a (1280, 5120)` to `nr=20` and exercises Stage-2 cross-rank boundary `amax` reduction across all 64 ranks.

| ID | Topology & Mode | VeOmni Parallelism | vLLM Rollout | Quant Scheme | Sync Backend | Refit Rounds | Sync Time (`r1` / `r2`) | `k3_kl` (`text` / `mm`) | Status |
|---|---|---|---|---|---|---|---|---|---|
| **D1** | 8×8 (64 NPUs), `QAT=OFF` | `EP=16, CP=2, EMB=64, dp_shard_sp=64` | `DP=8, TP=1, EP=8` | Native `32×32` FP8 + `1×32` FP4 | `naive` | 1 | — | `0.007448` / `0.008225` (`overall=0.007922`) | ✅ PASS |
| **D2** | 8×4 (32 NPUs), `QAT=OFF` | `EP=8, CP=2, EMB=8, fsdp_size=4` (`dp_shard_sp=8`, `HSDP 4×4`) | `DP=4, TP=1, EP=4` (`512 MiB` bucket) | Native `32×32` FP8 + `1×32` FP4 (Stage-1 aligned) | `sharded_p2p` | 1 | — | `0.006738` / `0.008212` (`overall=0.007668`) | ✅ PASS |
| **D2-QAT** | 16×4 (64 NPUs), Non-Eager + `QAT=ON` + `R3=ON` | `EP=16, CP=2, EMB=64, dp_shard_sp=64` + FSDP2 CPUOffload | `DP=8, TP=1, EP=8` (`512 MiB`, `VLLM_RELOAD_MODE=direct`, `FULL_DECODE_ONLY`, `layout_mode=raw`) | Native `32×32` FP8 (Stage-2 cross-rank) + `1×32` FP4 | `sharded_p2p` | 2 | `332.17s` (`65.43s`) / **`60.43s`** (`53.00s`) | r1: `0.009133` / `0.009609` (`overall=0.009427`)<br>r2: `0.008197` / `0.011589` (`overall=0.010300`) | ✅ PASS |
| **D1-QAT** | 16×4 (64 NPUs), Non-Eager + `QAT=ON` + `R3=ON` | `EP=16, CP=2, EMB=64, dp_shard_sp=64` + FSDP2 CPUOffload | `DP=8, TP=1, EP=8` (`VLLM_RELOAD_MODE=direct`, `FULL_DECODE_ONLY`) | Native `32×32` FP8 + `1×32` FP4 | `naive` | 1 | *TBD* | *TBD* | ⏳ PENDING |

> **Notes on `D2-QAT` (64-NPU 16×4, `vllm 0.34.0` + `VLLM_RELOAD_MODE=direct`)**:
> - **2-round zero-leak verification**: Across all 64 NPUs with non-eager VeOmni (`flash_attention_2`, `cann` DSA/RoPE, `tilelang` MHC/Engram/Router, `torch_npu` RMSNorm, QAT ON, R3 ON, FSDP2 `CPUOffloadPolicy`) and non-eager vLLM-Ascend (`enforce_eager=false`, `FULL_DECODE_ONLY` ACLGraph, `732` tensors viewed back in-place per worker), both refit rounds complete with **0 OOM / 0 errors** and **`0.00 GiB` vLLM memory leak** (`Sleep mode (level=2)` frees `73.12 GiB` at init → `73.20 GiB` post-Round 1 → `73.20 GiB` post-Round 2).
> - **Direct scatter & steady-state speedup**: Enabling `PlanLoadsSource` direct scatter (`99.92%` hit rate per worker: `12,701` direct tensors / `44,704.8 MiB`, `339` fallback / `36.4 MiB`, `80,640` unowned experts skipped, `0s` re-trace on Round 2 via `PlanLoadsSource.is_valid()`) plus automatic `layout_mode="raw"` for rollout `TP=1` cuts steady-state Round 2 wall-clock `update_weights()` by **25.9%** (`81.52s` → **`60.43s`**), pure `sharded_p2p` `sync_s` by **26.5%** (`72.10s` → **`53.00s`**), and receiver `wait_s` by **32.0%** (`58.70s` → **`39.89s`**) across 9 windows over Host RoCE, with `ppl_ratio = 1.0101` (r1) / `1.0154` (r2) and `pearson_corr = 0.9880` (r1) / `0.9881` (r2).
> - **Notes on earlier `D2` (`QAT=OFF`, 8×4=32 NPUs)**: With `EP=8` and FP32 master weights (`mixed_precision=true`), packing 8 ranks/node × 48 FP32 experts exceeds the per-node host RAM budget, whereas 8×4=32 NPUs (`HSDP 4×4`, single-node `DP=4, EP=4` rollout replicas) fits comfortably within host RAM and NPU HBM and verifies 1-round end-to-end 552B cross-node HIXL + same-NPU IPC parity against D1 (`overall k3_kl`: `0.007668` vs `0.007922`, `mm`: `0.008212` vs `0.008225`).

##### C. Hardware Bugs Found & Fixed During Ascend 950 Verification

1. **IPv6 node IP propagation to non-Ray spawned vLLM workers** (`verl/workers/rollout/vllm/vllm_async_server.py`, `verl/plugin/platform/p2p/backends/hixl.py`, `verl/checkpoint_engine/sharded_p2p_checkpoint_engine.py`): propagate `ray.util.get_node_ip_address()` via `VERL_ZMQ_IP` / `VERL_P2P_HOST` and reuse `net_utils.is_valid_ipv6_address` / `get_free_port` instead of socket probing.
2. **vLLM-Ascend `W4A8_MXFP` unpacked `w13_weight`/`w2_weight` naming for `compressed-tensors` MXFP4** (`verl/workers/rollout/vllm/patch/npu_patch.py`, `verl/workers/rollout/vllm/utils/vllm_utils.py`): rewrite `*.weight_packed` → `*.weight` when the target NPU model exposes unpacked fused MoE parameter names.
3. **DeepSeek-V4.1 vision tower falsely matched by FP8 dense suffixes** (`verl/workers/qat/compressed_tensors.py`): `vision.blocks.{0..31}.attn.wo.weight` matched `.attn.wo.weight` and emitted spurious `.scale` tensors; skip `vision.`/`visual.` prefixes in `Fp8ConfigWeightQuantizer.recipe_for_shard()` for `deepseek_v4`.
4. **Adaptive Host RoCE NIC affinity, native backend, and intra-node UB IPC routing** (`verl/plugin/platform/p2p/utils.py`, `verl/plugin/platform/p2p/backends/hixl.py`): detect non-SuperPod nodes via `ACL_DEV_ATTR_SUPER_POD_ID` (with `VERL_P2P_HIXL_ROCE_IP=auto` override for multi-SuperPod clusters), parse `npu-smi info -t topo` with PCIe BDF tie-breaking for NIC affinity (supporting RDMA device names, multi-netdev listings, and IPv4/IPv6-only RoCE fabrics), auto-enable CANN >= 9.3 native `HostRoceChannel`, enable same-NPU IPC regardless of Host RoCE mode, and route intra-node UB-domain peers (`UB` / `UB_SW*`) over `torch_npu` IPC.
5. **Zero-copy DLPack `FRACTAL_NZ` → ND aliasing & in-place buffer preservation for `VLLM_RELOAD_MODE=direct`** (`verl/workers/rollout/vllm/patch/npu_patch.py`): alias `FRACTAL_NZ` `CaMemAllocator` MoE / `DeepseekV41Indexer` buffers as ND in-place via DLPack (`0 GiB` extra HBM instead of `~32 GiB` across 40 MoE layers), skip reallocating already-ND scales (`~2 GiB` saved), copy freshly allocated `AscendW8A8MXFP8DSDynamicLinearMethod` (`weight_scale`/`wo_a`/`wo_b`, eliminating `~3.95 GiB` non-`CaMemAllocator` leak) and `DeepseekV41Indexer` (`wq_b`/`weights_proj`) tensors back into the original ACLGraph buffers in-place, handle `uint8 ↔ float8_e8m0fnu` direct loaders, and call `torch.npu.empty_cache()` after reload.
6. **FSDP2 `CPUOffloadPolicy` recursive submodule `reshard()` + cache flush** (`verl/workers/engine/veomni/transformer_impl.py`): `FSDPModule.reshard()` is non-recursive, so `VeOmniEngine.to("cpu")` explicitly reshards all FSDP2 submodules and runs `aggressive_empty_cache(force_sync=True)` when `_uses_fsdp2_cpu_offload_policy` is enabled, reclaiming `~18–25 GiB` HBM before colocated vLLM wakes up.
7. **Zero-copy same-width `Tensor.view(dtype)` under `mindspeed.megatron_adaptor`** (`verl/workers/engine/__init__.py`, `verl/workers/rollout/vllm/patch/npu_patch.py`): bypass `ensure_contiguous_wrapper`'s `.contiguous()` copy for same-element-size dtype views (e.g. vLLM-Ascend `write_attention_cache` calling `cache.view(torch.float8_e4m3fn)` on a `4+ GiB` non-contiguous KV slice) and for `torch.Tensor` subclasses (`TraceTensor`), preventing both `4+ GiB` temporary HBM OOM and dropped in-place KV writes.
8. **`PlanLoadsSource` direct scatter on NPU (`vLLM >= 0.34.0 + VLLM_RELOAD_MODE=direct`) & `TP=1` raw slab layout** (`verl/workers/rollout/vllm/patch/npu_patch.py`, `verl/workers/rollout/vllm/vllm_async_server.py`, `verl/checkpoint_engine/sharded_p2p/transport.py`, `verl/checkpoint_engine/base.py`, `verl/workers/rollout/replica.py`): sync wrapped and unwrapped `torch.Tensor.view` into `vllm.model_executor.model_loader.reload.trace.VIEW_OPS`, preserve `_ckpt` metadata on zero-copy DLPack MXFP4 aliases, skip E8M0→FP32 decoding for unowned meta experts during tracing, handle `uint8 ↔ float8_e8m0fnu` byte copies via `_as_uint8_view`, default NPU rollouts to `VLLM_RELOAD_MODE=direct` while removing legacy layerwise-only NPU patches, and auto-select `layout_mode="raw"` when rollout `TP == 1`.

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
