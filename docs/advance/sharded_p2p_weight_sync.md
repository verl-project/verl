# Sharded P2P Weight Sync (``sharded_p2p``)

Last updated: 12/25/2026.

Design doc for the ``sharded_p2p`` checkpoint engine: trainer-to-rollout weight sync in which every trainer
rank writes the shards it holds straight into the rollout workers' buffers over a pluggable L0 ``P2PEngine``
transport (NIXL on NVIDIA/AMD GPUs, HIXL on Ascend NPUs), with no trainer-side all-gather. Code:
``verl/checkpoint_engine/sharded_p2p_checkpoint_engine.py`` (protocol),
``verl/checkpoint_engine/sharded_p2p_layout.py`` (planning) and
``verl/workers/rollout/rank_local_bake.py`` (rank-local TP slices).

## Motivation

In a disaggregated setup (``hybrid_engine=False``) every step ends with a full weight sync. The ``nccl``
and ``nixl`` engines all-gather full tensors on the trainer and send the whole model from trainer rank 0
to every rollout worker. Two costs follow:

- **One sender.** The sync is bounded by rank 0's gather and link, so a larger trainer does not make it
  faster: at Qwen3-235B-A22B both engines take ~20 s whether the trainer has 16 or 32 GPUs.
- **Everything to everyone.** Every rollout worker receives every parameter, although with rollout EP it
  loads only its experts, with PP only its layers, and with TP only a slice of each tensor.

The weights are already sharded on the trainer; ``sharded_p2p`` keeps them sharded on the wire.

## Design

``sharded_p2p`` is a ``CheckpointEngine`` backend, so it plugs into the same
``CheckpointEngineManager`` -> ``CheckpointEngineWorker`` flow as the other engines.

**Export.** The engine takes the training engine in ``send_weights(engine, global_steps)`` and exports
each rank's local shards: ``get_per_tensor_param_shard()`` for FSDP (a ``Shard(0)`` or replicated shard
is one byte interval of the flattened tensor) and ``get_per_tensor_param_hf_shard()`` for Megatron (local
shards in final HF coordinates, reusing the ``delta_sharded`` Megatron-Bridge probe). Nothing is sent
twice: TP-sharded Megatron parameters come from data-parallel rank 0 only, and replicated experts
round-robin over the expert-data-parallel group.

**Ownership.** Before the first sync every rollout worker reports a ``RolloutLayout`` through
``BaseRollout.get_weight_ownership()``: TP/PP/EP ranks, layer range, resident experts and accepted wire
formats. The engine drops what a worker does not load, and expands fused MoE tensors into the per-expert
HF names vLLM loads. A rollout that returns ``None`` receives everything.

**Static layout.** Every trainer rank exports the same ``(name, shape, dtype)`` sequence, so all ranks
compute the same bucket layout without communicating. Each trainer caches each worker's ``RolloutLayout``
and keeps its per-slice write tables local. Rollout workers cache the bucket layout and confirm each
trainer's plan key, which covers the layout, ownership and wire format.

**Transport.** Per sync (S = sync id, NB staging buffers per worker):

```text
rollout worker g -> every trainer rank: hello{S, rollout layout or its digest, cached digests} (ZMQ)
trainer rank 0   -> every worker:       sync{S, layout digest, num_buckets}                   (ZMQ)
trainer rank r   -> worker g:           plan{S, plan key} if not cached                      (ZMQ)
for bucket k:
    trainer rank r: wait ACK(S, k-NB) from every worker; pack its slices into buffer k % NB;
                    P2P WRITE them into every worker's buffer k % NB, then send SNX{S, k, r} (ZMQ)
    worker g:       wait SNX from every trainer rank; load bucket k; send ACK{S, k}
```

Writes are one-sided, so there is no NCCL/HCCL group between trainer and rollout and every trainer rank sends
in parallel. Staging buffers live in accelerator memory (GPUDirect RDMA / HCCS) or pinned host memory.

**Rank-local TP slices.** When every rollout worker advertises ``rank_local_named_tensors`` with a table
of the slices it keeps, the engine plans a second layout over those local shapes, and each TP rank
receives only its slices; pieces that several workers need are packed once. By default the slices come from
a dry run of ``model.load_weights`` that feeds each checkpoint tensor as a storage-less stand-in that
records ``narrow()`` calls and catches the final ``copy_``. A name copied as one strict sub-box of one
parameter gets a slice; anything else is sent whole and goes through ``load_weights``. Received slices
are copied straight into their parameter views.

**Completion and failure.** Sync ids combine a monotonic attempt counter with the step and must match.
The engine relies on the P2P transport for data integrity; it does not independently detect silent
payload corruption. A trainer sends the fixed-size SNX only after ``write_ranges`` succeeds, or
immediately if it has no slices for that worker. A failed WRITE raises without sending SNX. Workers
acknowledge a bucket only after its consumer has finished copying the data.

A sync that fails part-way leaves a mix of old and new weights, so ``CheckpointEngineManager`` keeps
``resume_generation_replicas`` raising until a later ``update_weights`` completes; every sync is dense, so
that retry repairs every weight. Before the retry, ``prepare`` cancels the failed sync's leftover send or
receive, waits for any in-flight P2P WRITEs to quiesce before reusing staging buffers, and drops stale
notifications.

**API.** Two opt-in ``CheckpointEngine`` class attributes, both ``False`` by default:
``send_weights_takes_engine`` (``send_weights`` gets the training engine instead of an all-gathered
iterator; ``delta_sharded`` now uses it too) and ``needs_rollout_layout`` (the worker's ``RolloutLayout``
goes to ``set_rollout_layout`` before the first receive). ``BaseRollout.get_weight_ownership()`` returns
``None`` by default; the vLLM ``ServerAdapter`` implements it.

## Alternatives considered

- **NCCL resharding (#7432, #7552, #8087, #8088).** The same goal, each worker receiving only its
  destination shards, over NCCL collectives between trainer and rollout. #8087 uses the same
  ``rank_local_named_tensors`` wire format name, so the two vLLM receive paths could be shared.
- **Mooncake P2P (#7108).** Per-rank RDMA writes from Megatron to SGLang over Mooncake. This RFC targets
  vLLM over NIXL and also supports FSDP trainers.
- **Sparse deltas (``delta_sharded``).** Orthogonal: it shrinks what is sent, not who sends it, and still
  funnels through rank 0. Combining the two is future work.

## Measured results

B300 nodes, 400 Gb/s RoCE, GPUDirect RDMA, NIXL 1.4.1 (UCX), vLLM 0.24.0, 512 MB buckets.

| Setup | ``nixl`` | ``nccl`` | ``sharded_p2p`` |
|---|---|---|---|
| Qwen3-235B-A22B, Megatron TP=4/PP=2/CP=2/EP=8 (16 GPUs) to vLLM TP=16/EP=16 (16 GPUs) | 21.1 s | 21.7 s | **6.35 s** |
| Same, trainer TP=4/PP=4/CP=2/EP=8 (32 GPUs) | 19.8 s | 21.5 s | **6.36 s** |
| GRPO, Qwen3-30B-A3B, Megatron TP=4/PP=2/EP=4 to 2 x vLLM TP=4/EP=4 | 9.3 s | 9.4 s | **7.5 s** |

The 235B rows come from a standalone benchmark that checks vLLM's greedy output against reference tokens
after every sync; they were measured with slice hashing off. The GRPO row is the median ``update_weights`` time over 6 steps of
``tests/special_e2e/run_v1_separate_async.sh`` on GSM8K, where rollout-vs-trainer log-prob agreement
matched ``nccl`` and ``nixl``. At 235B the network is far from saturated (~87 GB/s across 16 workers);
most of the sync is the rollout side loading each bucket into vLLM.

## Usage

```yaml
actor_rollout_ref:
  rollout:
    checkpoint_engine:
      backend: sharded_p2p
      update_weights_bucket_megabytes: 512
      engine_kwargs:
        sharded_p2p:
          device: auto             # staging buffers: auto (accelerator, or cpu on Host-RoCE-only backends), cuda, npu, or cpu
          p2p_backend: auto        # L0 P2P transport: auto (nixl on GPU, hixl on NPU), nixl, hixl, loopback
          rollout_dtype: bfloat16  # wire dtype of floating-point weights; match the rollout dtype
          ownership: adapter       # send each rollout worker only what it loads; "all" sends everything
```

It needs a platform P2P transport (``pip install nixl`` on CUDA/ROCm, or CANN ``hixl`` on Ascend NPU) and a
trainer mode with a separate rollout, such as v1 ``separate_async``.

### Rollout box sources

A rollout backend supplies a ``BoxSource`` on each inference worker. Its ``boxes`` map uses
``(start, length)`` per dimension. An absent name requests a whole tensor and ``None``
means this worker can skip it. Only serializable slice descriptions cross the worker boundary.
The writable views from ``targets()`` stay local and are used only during weight reload.
The default ``RankLocalBakeSource`` wraps the existing PyTorch dry run.

With vLLM 0.35 CUDA Direct Reload, opt into ``PlanLoadsSource`` with
``+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.use_load_plan=true``.
Use a stable checkpoint stream. This option defaults to off.

1. When the worker can bake TP slices from local safetensors, the trainer can send those
   slices from the first update. Other tensors travel whole. The worker records checkpoint
   names, original shapes and received dtypes across buckets.
2. The next update keeps the same wire layout while vLLM traces the loader after
   ``start_reload``. The worker uses ``load_planned`` for whole tensors. Without a usable
   bake, both warm-up updates use whole tensors.
3. After ``finish_reload`` succeeds, the third update negotiates native slices using the
   existing layout digest. Until then, ``slices_pending`` keeps layout discovery active.
   A single rectangular 1-D or 2-D slice with one writable view can travel directly.
   Multi-target writes and other unsupported slices still receive whole tensors.
   P2P has no per-name skip marker, so vLLM skips unused names on receipt.

The worker rebinds views if storage moves. Changed boxes require restarting weight sync.
Before native slices are advertised, a change to whole-tensor metadata sends the affected and remaining
buckets through the regular loader. The worker then learns a fresh manifest. Once native slices are
advertised, a checkpoint dtype or shape change requires restarting weight sync. The destination
dtype can still differ from the checkpoint dtype when the native plan calls for a conversion.
If ``check_plannable`` rejects the requested plan (for example, under Layerwise Reload), the
worker requests whole tensors. The default bake path is unchanged when the option is off.

## Limitations and roadmap

- LoRA, quantized rollouts / QAT and vLLM EPLB (redundant/rebalanced experts) are rejected at startup
  until shard export and dynamic expert ownership support them.
- The default rank-local bake needs vLLM with plain bf16, TP>1 and a local checkpoint; quantization, LoRA,
  speculative decoding and PP fall back to full tensors.
- The fail-closed marker lives in ``CheckpointEngineManager``, so a replica resumed through another
  handle (the ``fully_async`` rollouter's rebalance) bypasses it; moving it onto the rollout server actors
  would close that gap.
- Tested with FSDP and Megatron trainers, vLLM rollout and v1 ``separate_async``; SGLang, ``fully_async``
  and ``one_step_off`` are untested.
- On small dense models the per-sync overhead dominates and ``nccl`` stays faster; this is not investigated
  yet.
- verl CI does not install NIXL/HIXL, so the accelerator tests skip there; planning and end-to-end
  ``LoopbackEngine`` tests run on CPU CI, and the vLLM bake test runs in the vLLM CI job.
