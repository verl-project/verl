# Sharded P2P Weight Sync (``sharded_p2p``)

Last updated: 12/28/2026.

Design doc for the unified one-sided **READ** ``sharded_p2p`` checkpoint engine: trainer-to-rollout weight
sync in which every trainer rank publishes its local HF shards into registered staging slabs and every
rollout worker independently pulls only the sub-boxes it owns over a pluggable L0 ``P2PEngine`` transport
(NIXL on NVIDIA/AMD GPUs, HIXL on Ascend NPUs, Loopback for CPU CI), with no trainer-side all-gather and
no ``RolloutLayout`` push from rollout to trainer.

Code lives under ``verl/checkpoint_engine/sharded_p2p_checkpoint_engine.py`` and
``verl/checkpoint_engine/sharded_p2p/``:

- ``verl/workers/engine/hf_shard.py`` — canonical HF shard descriptors (``HFShard``, ``ExportGroup``,
  ``ShardSpecHFShardSource``) built uniformly on ``engine.get_per_tensor_param_shard()`` across
  FSDP / VeOmni / Megatron / MindSpeed.
- ``verl/checkpoint_engine/sharded_p2p/layout.py`` & ``moe.py`` — canonical slab packing, stream window
  compilation, MoE fused/unfused coordinate expansion, and reader-side ``compile_read_batches()``.
- ``verl/checkpoint_engine/sharded_p2p/flow.py`` — minimal ZMQ flow control
  (``JOIN`` / ``READY`` / ``CONSUMED``).
- ``verl/checkpoint_engine/sharded_p2p/wire.py`` & ``transport.py`` — wire metadata/plan serialization
  (``ShardedP2PTargetMeta``, ``layout_*_wire``, ``stream_plan_*_wire``) and shared P2P engine,
  staging buffer, and accelerator event helpers.
- ``verl/checkpoint_engine/sharded_p2p/publisher.py`` — trainer-side ``StreamPublisher`` (multi-buffered
  registered staging ring).
- ``verl/checkpoint_engine/sharded_p2p/puller.py`` — rollout-side ``StreamPuller`` driving one-sided
  ``P2PEngine.read_ranges``.
- ``verl/checkpoint_engine/sharded_p2p/installer.py`` — rollout-side ``BoxSource`` hierarchy
  (``PlanLoadsSource`` via vLLM native ``reload.plan.plan_loads()``, ``RankLocalBakeSource`` via
  ``verl/workers/rollout/rank_local_bake.py``, and ``BoxSource`` full-tensor fallback) + ``WeightInstaller``.
- ``verl/checkpoint_engine/sharded_p2p/receiver.py`` — in-worker ``ShardedP2PWeightReceiver`` facade
  (direct server-driven vLLM path).
- ``verl/checkpoint_engine/sharded_p2p_checkpoint_engine.py`` — ``ShardedP2PCheckpointEngine``
  (registered ``"sharded_p2p"`` backend and fallback ``CheckpointEngineWorker`` path for non-vLLM
  rollouts such as SGLang).

## Motivation

In disaggregated and hybrid RL setups, naive/NCCL/NIXL checkpoint engines all-gather full parameters on
trainer rank 0 and broadcast every parameter to every rollout worker. Two bottlenecks follow:

- **Single sender:** Sync throughput is capped by rank 0's gather and NIC/interconnect bandwidth, so
  adding trainer ranks does not speed up weight sync.
- **Full-model fan-out:** Every rollout worker receives every tensor even when rollout EP loads only its
  local experts, PP loads only its layers, and TP loads only a slice of each tensor.

With one-sided **READ**, trainers stay completely rollout-agnostic: each trainer rank simply packs and
publishes its local shards once into canonical slabs, while each rollout worker compiles its own local
``read_ranges`` plan from its local ``BoxSource`` (TP/PP/EP slices) and pulls only what it needs.

## Design

### 1. Trainer-Side Export & Canonical Slab Layout

``ShardedP2PCheckpointEngine`` sets ``send_weights_takes_engine = True`` so ``send_weights(engine,
global_steps)`` receives the training engine directly instead of an all-gathered tensor iterator:

- **Unified shard export:** FSDP, VeOmni, Megatron, and MindSpeed all expose local HF shards via
  ``get_per_tensor_param_shard()``, consumed by ``ShardSpecHFShardSource`` (which layers on
  Stage-1/2 block quantization, FSDP2 MoE expansion, and Megatron ``etp_coalesce``).

Each trainer rank packs its owned shards into fixed-size canonical ``SlabLayout`` windows (up to
``bucket_size``, double-buffered with ``num_buffers >= 2``). Trainers do not know rollout parallelism,
replica count, or TP/EP/PP layouts.

### 2. Rollout-Side ``BoxSource`` & ``WeightInstaller``

On direct vLLM rollouts (``rollout.name=vllm``, ``checkpoint_engine.backend=sharded_p2p``,
``disaggregation.enabled=False``), ``ShardedP2PWeightReceiver`` runs directly inside every model-owning
vLLM ``WorkerProc`` (zero ``CheckpointEngineWorker`` actors and zero ``ServerAdapter`` IPC hops).

Each receiver selects a ``BoxSource`` inside vLLM's ``_weight_reload_context()``:

1. ``PlanLoadsSource`` (preferred when vLLM exposes ``reload.plan.plan_loads``): asks vLLM directly for
   the exact destination parameter views and checkpoint sub-boxes owned by this worker.
2. ``RankLocalBakeSource``: falls back to ``verl/workers/rollout/rank_local_bake.py`` dry-run probing to
   discover per-rank TP/EP/PP boxes and direct parameter scatter views.
3. ``BoxSource``: full-tensor fallback used automatically for EPLB, speculative decoding, layerwise reload,
   quantized/unsupported parameters, or non-direct ``CheckpointEngineWorker`` rollouts (e.g., SGLang).

``compile_read_batches()`` intersects the trainer ``SlabLayout`` windows (with automatic MoE fused/unfused
coordinate translation) against the local ``BoxSource`` boxes to produce minimal coalesced ``read_ranges``
byte descriptors. ``WeightInstaller`` scatters pulled boxes directly into destination parameter views and
routes any non-boxable tensors through ``model.load_weights()``.

### 3. Per-Sync Wire Protocol (Streaming One-Sided READ)

Per sync (``S`` = monotonic session ID, ``NB = num_buffers >= 2`` staging slots per trainer rank):

```text
  Manager -> trainers & rollouts:  prepare()  -> trainer target metas + canonical window layouts
  rollout worker g -> trainers:    JOIN{S}                                                     (ZMQ)
  for window w in 0 .. W - 1:
      trainer r:  wait CONSUMED(S, w - NB) from all joined readers;
                  pack local shards for window w into send_buf[w % NB];
                  broadcast READY{S, w} to readers                                             (ZMQ)
      worker g:   wait READY{S, w} from all trainer ranks;
                  for each compiled ReadBatch:
                      P2P READ read_ranges(recv_buf, trainer[r].region[w % NB], ranges)        (P2P)
                      WeightInstaller.install_segments(recv_buf, segs)
                  send CONSUMED{S, w} to trainer ranks                                         (ZMQ)
```

- **No cross-cluster NCCL/HCCL communicator:** Data movement is purely one-sided ``P2PEngine.read_ranges``
  over NIXL/UCX (GPU), HIXL (Ascend NPU), or Loopback (CPU CI).
- **Failure cleanup:** ``CheckpointEngineManager`` races trainer and rollout tasks with
  ``FIRST_EXCEPTION``, cancels in-flight Ray tasks on failure, and runs bounded ``finalize()`` cleanup
  (rollout initiators before trainer targets) so transports and staging buffers are not left wedged.
- **Deterministic non-direct fallback:** On non-direct ``CheckpointEngineWorker`` rollouts (such as
  SGLang), ``ShardedP2PCheckpointEngine.receive_weights()`` pulls in deterministic canonical order so
  collective TP weight-update RPCs remain synchronized across ranks.

## Usage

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
          device: auto             # "auto" (accelerator HBM, or "cpu" on Host-RoCE-only backends), "cuda", "npu", or "cpu"
          p2p_backend: auto        # "auto" (nixl on GPU, hixl on NPU), "nixl", "hixl", or "loopback"
          num_buffers: 2           # staging ring slots per trainer rank
          ephemeral_buffers: true  # default: true in colocated mode, false in standalone mode
          box_source: auto         # optional override: "plan_loads", "rank_local_bake", "ownership", or "none"
```

Legacy WRITE-mode kwargs (``ownership``, ``rollout_dtype``, ``align``, ``ack_timeout_s``,
``notif_timeout_s``) are no longer used and raise ``ValueError`` if passed.

## Low-Precision Quantized Weight Sync

``ShardSpecHFShardSource`` integrates Stage-1/2 sharded block quantization directly on each trainer
rank's local HF-mapped shard stream (without trainer-side BF16 ``all_gather``):

- **Formats:** ``MXFP8`` (``1x32`` E8M0), ``MXFP4`` (``1x32`` E8M0, ``pack=2``), ``FP8_BLOCK`` / native
  ``fp8`` (``128x128`` FP32 scales), and DeepSeek-V4 / V4.1 native mixed ``32x32`` UE8M0 FP8 dense +
  ``1x32`` E8M0 FP4 routed experts.
- **Stage-1 rank-local & Stage-2 cross-boundary:** All backends (FSDP2, VeOmni, Megatron) quantize
  block-aligned shards locally with zero collectives; FSDP2 / VeOmni dense ``Shard(0)`` (including HSDP)
  also supports cross-boundary 2D FP8 row cuts via a tiny boundary-block ``all_reduce(MAX)`` scheduled in
  lockstep by ``ExportGroup.collective``.
- **Rollout ownership & reload:** vLLM workers use ``PlanLoadsSource`` when direct reload is active, and
  fall back to ``OwnershipFilterBoxSource`` (``box_source: ownership``) under PP>1 / EP>1 for layerwise,
  ``vllm-ascend``, or unplannable quantized reloads so unowned layers/experts (both weights and scales)
  pull 0 bytes.

## Limitations

- Requires a platform P2P transport (``pip install nixl`` on CUDA/ROCm, or CANN ``hixl`` on Ascend NPU).
- EPLB and speculative decoding fall back to unfiltered ``BoxSource()`` loading via ``model.load_weights()``;
  layerwise and unplannable quantized reloads use ``OwnershipFilterBoxSource`` under PP>1 / EP>1.
- verl CPU CI runs planning, ``BoxSource``, quantization, and end-to-end ``LoopbackEngine`` tests; vLLM
  ``BoxSource`` reload tests run in the vLLM CI job.
