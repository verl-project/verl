Last updated: 12/03/2026.

# Mooncake sparse weight resharding

`mooncake_sparse_reshard` is an experimental checkpoint-engine backend for
disaggregated FSDP training and vLLM rollout. It avoids assembling a full model
on any trainer rank:

1. Each FSDP rank exports the rectangular HF-coordinate shards it physically
   owns. Replicated non-owner copies are omitted.
2. The first generation publishes the owned dense shards for bootstrap. Later
   generations compare against rank-local CPU snapshots and publish exact
   current values in a tiled COO layout.
3. The writer publishes no TP/EP destination shape. Each vLLM worker discovers
   its live TP/EP and fused-parameter views, then asks Mooncake to plan the
   ranges needed by that placement.
4. The reader fetches tile-offset metadata first and only then fetches the
   selected coordinate/value ranges. It writes the values in place and ACKs
   only after the CUDA stream has completed.
5. The trainer advances its snapshot only after publication succeeds and
   releases the immutable generation only after rollout commit.

Publication uses the public structured-object API. Each member is a
contiguous CPU uint8 buffer with the same bytes as the writer tensor, including
bfloat16 and non-finite patterns. Public Mooncake encodes a torch.Tensor with a
serialization header, so this adapter does not pass tensors or registered source
descriptors. Sparse reads fetch only the ranges required by the live placement.
Dense bootstrap and dense fallback may transfer every column of the selected
source rows; the reader writes only the columns owned by the live view. Layout
plans and offset-read templates are cached; generation keys and current offset
contents are rebound
on every read.

This separation is intentional: VERL owns FSDP export and vLLM placement
discovery; Mooncake owns framework-neutral structured objects, tiled COO range
planning, and transport.

## Current scope

- FSDP trainer and vLLM rollout.
- Unquantized rank-one or rank-two HF tensors. QKV, merged gate/up, vocab
  parallel, row/column TP, and unquantized fused MoE views are supported.
- Different trainer and rollout parallel sizes are allowed. The same published
  generation can be read by different rollout placements.
- Values are current weight values, not arithmetic deltas. The sparse path
  preserves the exported rollout representation bit-for-bit.
- Quantized rollout models, speculative draft models, and non-identity FSDP HF
  converters are rejected instead of silently using an unsafe fallback.

An HSDP rank that owns no tensors still publishes one object on every
generation, including bootstrap. Its manifest sets `empty_writer` and carries
no layout. Readers still wait for every rank in `writer_world_size`; an empty
writer is a no-op rather than a missing rank.

A dense bootstrap or dense fallback fragment may contain every column of the source rows selected
for that placement. The reader writes only the column range owned by the live
vLLM view. Unselected columns stay in the staging buffer and are not copied
into the target.

Object, manifest, and layout keys use the SHA-256 digest of the original
namespace. Replacing `/` or `:` with `_` is not used, so namespaces such as
`job/model` and `job_model` cannot share a key.

## Mooncake runtime dependency

This backend is not covered by `mooncake-transfer-engine==0.3.12.post1`.
There is no PyPI extra for it yet. Install a Mooncake build that provides
these public imports:

- `mooncake.store.MooncakeDistributedStore`
- `mooncake.structured_object_store.MooncakeBundleTransfer`
- `mooncake.structured_object_store.StructuredObjectPayload`
- `mooncake.structured_object_store.StructuredMemberRange`
- `mooncake.structured_object_store.raw_destination`
- ranged `MooncakeBundleTransfer.materialize_ranges_into`
- `mooncake.reshard.weight.TiledCOOLayout`
- `mooncake.reshard.weight.plan_tiled_coo_read`
- `mooncake.reshard.weight.ParallelRank`
- `mooncake.reshard.weight.PlacementFragment`
- `mooncake.reshard.weight.DEFAULT_TILE_SHAPE`

A transport that lacks ranged reads is an error. The backend does not fetch an
entire member as a fallback. `transport_staging: cpu` is the only supported
mode, and `pre_registered: true` is rejected because the public
structured-object API has no registered-source put descriptor.

## Configuration

The backend options are nested under the backend name because VERL shares one
`engine_kwargs` map across checkpoint engines:

```yaml
actor_rollout_ref:
  rollout:
    name: vllm
    checkpoint_engine:
      backend: mooncake_sparse_reshard
      engine_kwargs:
        mooncake_sparse_reshard:
          namespace: ${oc.env:VERL_MOONCAKE_NAMESPACE}
          tile_shape: [128, 64]
          pre_registered: false
          transport_staging: cpu
          sparse_threshold: 0.002
          store_options:
            client_mode: real
            storage_host: ${oc.env:MOONCAKE_STORAGE_HOST}
            storage_port: ${oc.env:MOONCAKE_STORAGE_PORT}
            master_host: ${oc.env:MOONCAKE_MASTER_HOST}
            master_port: ${oc.env:MOONCAKE_MASTER_PORT}
            segment_size: 8589934592
            local_buffer_size: 2147483648
            protocol: rdma
            interface: ""
```

`transport_staging: cpu` is the supported mode. Publication always stages
writer tensors to CPU uint8 buffers before the public put. Destination reads
also use CPU staging in that mode. `pre_registered: true` is rejected because
the public structured-object API has no registered-source put descriptor.

`namespace` must be unique for a live job. For a sidecar real client, set
`client_mode: dummy` and provide `segment_size`, `local_buffer_size`, and
`real_client_addr` instead.

The bootstrap generation is dense but remains rank-local and gather-free. It
must not be used as a steady-state sparse performance sample.

`sparse_threshold` is evaluated independently on each writer's owned elements.
When a writer exceeds the threshold, only that writer publishes a dense object;
other writers may remain sparse. The fallback therefore adds no gather or
destination dependency.

The CPU baseline remains writer-local. After a sparse publication, VERL copies
only the compact coordinates/current values plus two tile-boundary entries per
record back to CPU and patches the snapshot in place; it does not copy the full
weight shard or the full tile directory.
