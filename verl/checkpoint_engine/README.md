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
| `ephemeral_buffers` | `True` (colocated)<br>`False` (standalone) | On CUDA/NIXL, `True` frees registered staging HBM in `finalize()` between syncs. On Ascend/HIXL (`supports_reregister=False`), staging buffers stay registered with a one-time warning if `True` is passed. |

### 4. Performance & Correctness Benchmarks (Historical Pre-Cutover WRITE-Mode Reference)

> **Note:** The tables below are historical reference evaluations collected on the pre-cutover one-sided WRITE implementation prior to the unified one-sided READ cutover. They are retained as baseline scaling references with real training engines (`VeOmni` / `Megatron-Core` / `MindSpeed` / `FSDP2`) and **`vLLM 0.34.0`** (`VLLM_RELOAD_MODE=direct`, `bucket_mb=512`), reporting **steady-state median latency across Steps 2–4** (Step 1 cold start + Step 2 full weight mutation check + per-parameter bit-exact hash parity against the baseline backend + real `generate()` smoke verification).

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

`sharded_p2p` supports trainer-side Stage-1/2 sharded block quantization (aligned with [`docs/low_precision/qat.md`](../../docs/low_precision/qat.md) and RFC [#8919](https://github.com/verl-project/verl/issues/8919)), quantizing parameter shards directly on each trainer rank inside `ShardSpecHFShardSource` **without** trainer-side BF16 weight `all_gather`. This shrinks wire payload and staging HBM by **~1.94×** (FP8 / MXFP8) to **~3.76×** (MXFP4) while preserving bit-exact equivalence with full-tensor export.

![Low-Precision Quantized Sharded P2P Architecture](../../docs/advance/images/sharded_p2p/sharded_p2p_quant_architecture.svg)

| Precision / Config | Block `(B_r, B_c)` | Scale / Wire Layout | Target Modules | Support Status |
|---|---|---|---|---|
| **`MXFP8`** (`compressed-tensors`) | `(1, 32)` | `uint8` E8M0, `pack=1` (`weight`, `weight_scale` / `weight_scale_inv`) | Dense Linear + MoE | Supported (rank-local) |
| **`MXFP4`** (`compressed-tensors`) | `(1, 32)` | `uint8` E8M0, `pack=2` (`weight_packed`, `weight_scale`) | MoE routed experts (Linear: BF16 or `MXFP8`) | Supported (rank-local) |
| **`FP8_BLOCK` / Native `fp8`** | `(128, 128)` | `float32` (`weight_scale` / `weight_scale_inv`), `pack=1` | Dense Linear + MoE | Supported (local + VeOmni/FSDP2 dense cross-rank) |
| **DeepSeek-V4 / V4.1 Native** | Linear: `(32, 32)` FP8<br>MoE: `(1, 32)` FP4 | `uint8` / `float8_e8m0fnu` UE8M0, `.scale` suffix (`pack=1` dense / `pack=2` MoE) | Native HF release checkpoint | Supported (local + VeOmni/FSDP2 dense cross-rank) |
| **`NVFP4` (`1×16` / `16×16`)** | Requires per-tensor `global_scale` | `float8_e4m3fn` + `fp32` `global_scale` | MoE / Linear | Unsupported (fail-fast `NotImplementedError`) |

- **Low-overhead cold planning (`meta_only=True`):** `ShardSpecHFShardSource.plan()` runs with exact `device="meta"` local shards, validating block alignment and compiling global lockstep `StreamWindow`s (marking `ExportGroup.collective=True` for Megatron `etp_coalesce`, Stage-2 cross-boundary FP8, and agreed non-rectangular fallbacks) without running quantization kernels or runtime tensor collectives (only lightweight metadata agreement / one-time Megatron probe).
- **Rollout box & ownership selection (`BoxSource`):** vLLM workers select `PlanLoadsSource` (when direct reload is active), `RankLocalBakeSource` (plain BF16 PP=1), `OwnershipFilterBoxSource` (`box_source="ownership"`, skipping unowned PP layers and EP experts — both weights and scales — for quantized, layerwise, or `vllm-ascend` reloads), or unfiltered `BoxSource()` (`box_source="none"`).
