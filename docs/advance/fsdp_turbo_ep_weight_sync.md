# FSDP-Turbo EP expert fragment synchronization

Last updated: 12/21/2026.

This experimental path sends packed DeepSeek-V4 experts from their local
EP/E-FSDP shards to colocated vLLM workers. It avoids `DTensor.full_tensor()`
and E-FSDP redistribution for expert parameters during rollout synchronization.
Ordinary parameters and checkpoint exports keep their existing tensor protocol.

## Activation and supported layouts

The naive worker automatically enables the internal `expert_fragments` protocol
when all of these conditions hold:

- The actor is `FSDPTurboEngineWithLMHead`, on NPU, with HF model type
  `deepseek_v4`.
- There is no PEFT model or actor-side rollout weight quantizer.
- Packed `.mlp.experts.gate_up_proj` and `.mlp.experts.down_proj` parameters
  are DTensors with an `ep` mesh dimension.
- Rollout is vLLM with no configured rollout quantization.
- The effective checkpoint backend is `naive`.

For an otherwise working DeepSeek-V4 Turbo setup, the relevant options are:

```bash
actor_rollout_ref.actor.strategy=fsdp_turbo \
actor_rollout_ref.rollout.name=vllm \
actor_rollout_ref.rollout.quantization=null \
actor_rollout_ref.rollout.checkpoint_engine.backend=naive \
actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512
```

This is a weight synchronization feature, not a complete model training recipe.
No user-facing fragment flag is required. The actor passes the same internal
flag to the exporter and vLLM RPC before sending buckets. Calls without it,
including HF checkpoint export, still return complete tensors.

The exporter validates these constraints collectively before broadcasting
expert payloads:

| Property | Supported |
| --- | --- |
| Packed shapes | gate/up `[E, 2I, H]`, down `[E, H, I]` |
| Training dtype | FP32 or BF16 |
| EP placement | `Shard(0)` |
| E-FSDP placement | `Shard(1)`, or an earlier `_StridedShard(0)` with EP split factor |
| Replication | Only singleton replicated mesh dimensions |
| Communication group | Exactly the expert parameter mesh, in matching rank order |
| Padding | No padded or inconsistent local shards |

The current engine uses the world group for expert broadcasts. Nontrivial EDP
replication, expert meshes smaller than the world, other placements and
incompatible geometry fail explicitly. All ranks must iterate parameters in the
same order. A helper-level `metadata_group` can separate control collectives
from payload collectives, but the engine does not currently configure one.

The receiver uses the model's native expert mapping, each layer's global-to-local
expert map, and its actual MoE TP size/rank. Supported destinations are unpadded,
unquantized FP32/BF16/FP16 `w13_weight`/`w2_weight` parameters with ordinary or
transposed HF-compatible axes. NPU parameters must use ND format (0 or 2).
When transpose metadata is missing, the loader recognizes the Ascend 0.30
unquantized expert method that replaces both parameters after transposition.
NZ, quantized, interleaved, redundant and dynamic EPLB layouts are rejected. Main-model and synchronized MTP routes are resolved
independently; every participating model must satisfy the adapter's constraints.

## Transfer and memory lifetime

1. Each rank describes its physical local shard. Collective validation checks
   agreement, exact volume and non-overlapping shard coverage.
2. Source ranks broadcast HF-coordinate rectangles directly from their local
   shards through a reusable buffer, at most **4 MiB** by default. Packed
   gate/up halves are split geometrically without reconstructing the tensor.
3. The bucket sender copies each rectangle before advancing the iterator.
   Coordinate metadata uses a unique key, so multiple fragments of the same HF
   parameter survive in one bucket. Ordinary tensors can share the bucket.
4. The vLLM adapter intersects each rectangle with the local EP/TP view and
   copies into existing inference storage. It retains coverage coordinates,
   not payload tensors.
5. Fragment layers bypass Ascend checkpoint staging and repeated expert
   transposition. Other layers retain the existing reload behavior.
6. On the final bucket, every local expert matrix must have complete,
   non-overlapping coverage. Post-processing finishes and the device synchronizes
   before the success ACK releases the sender's buffer.

The 4 MiB limit applies only to the reusable expert broadcast buffer. It is
**not** a bound on total extra memory. The configured IPC/SHM bucket, received
device copies, ordinary parameter materialization, collective workspace and
coverage metadata also consume memory. Use a bucket of at least 4 MiB.

All ranks must use the same bucket size and weight order. Fragment senders reduce
the failure flag after each ACK so a rejected bucket stops all ranks before the
next broadcast. Updates are in place without rollback. After failure, the
rollout must not generate from partially updated weights. Recover with a
complete successful synchronization or restart. Process death or a broken collective can still require job-level recovery.

## Validation

The CPU tests use real PyTorch DTensors/Gloo and real ZMQ/SHM transport, plus
CPU stand-ins for vLLM modules. In a configured verl CPU environment:

```bash
python -m pytest -q \
  tests/utils/test_expert_fragment_sync_on_cpu.py \
  tests/workers/engine/test_fsdp_turbo_expert_export_on_cpu.py \
  tests/workers/test_engine_workers_expert_sync_on_cpu.py \
  tests/workers/rollout/test_vllm_weight_update_utils_on_cpu.py \
  tests/utils/test_bucketed_weight_transfer.py \
  -k 'not TestBucketedWeightTransferIPC and not TestBucketedWeightTransferSHM'

PYTHONPATH=. python \
  docs/advance/examples/fsdp_turbo_ep_weight_sync_check.py
```

The tests cover ordinary/transposed storage, FP32/BF16, EP ownership, MoE TP
intersections, repeated updates with stable addresses, malformed/duplicate/missing
fragments, real multi-bucket transfers, early and final error ACKs, checkpoint
export compatibility, protocol negotiation, and reload/post-processing order.
The geometry script checks shuffled mesh ranks and bounded allocations. The CPU tests
are discovered by the existing `*_on_cpu.py` CI convention.

Before production use, validate on the target NPU/vLLM-Ascend stack:

- HCCL payload/control groups and offloaded shard copies on the current device.
- Real expert mappings, TP sizes, transpose metadata and post-processing.
- Initial synchronization and at least two optimizer updates, with EP/E-FSDP
  configurations such as 32×2 and 16×4.
- Gate/up/down values, actor versus rollout log-probabilities, stable storage
  addresses, peak memory and synchronization latency on every rank.

CPU results do not establish NPU correctness, memory savings or throughput.

## Related implementations

- [#6612](https://github.com/verl-project/verl/pull/6612) uses sequential
  VeOmni broadcasts but still restores EP-local complete expert weights.
- [#9104](https://github.com/verl-project/verl/pull/9104) adds broader
  DeepSeek-V4.1 training support and export hooks; its default expert exporter
  calls `full_tensor()` per block. The local-expert option requires a different
  ownership layout. Shared exporter hooks may need coordination if it lands.
- [#9000](https://github.com/verl-project/verl/pull/9000) introduces a
  Mooncake checkpoint backend with sparse generation publication and ranged
  reads. This implementation uses colocated naive synchronization and bounded
  raw EP/E-FSDP shard broadcasts.
- [#9209](https://github.com/verl-project/verl/pull/9209) decomposes multidimensional
  VeOmni shards into contiguous byte ranges for disaggregated transfer. This
  colocated path streams HF matrix rectangles through existing vLLM IPC buckets.
