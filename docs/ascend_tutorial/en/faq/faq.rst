NPU FAQ
=======

Last updated: 11/17/2026.

This document summarizes common issues and solutions encountered when running verl training and inference on NPU.

Environment Configuration Issues
--------------------------------

Q1: What should I do if the NPU device is not visible?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Symptom**: ``torch_npu.npu.is_available()`` returns ``False``

**Solution**:

.. code-block:: bash

   # Check device visibility
   echo $ASCEND_RT_VISIBLE_DEVICES

   # Set visible devices and disable automatic setting by ray
   export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
   export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1

   # Check driver status
   npu-smi info

Debugging and Diagnostics
-------------------------

Q2: How do I enable NPU profiling?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Append these Hydra overrides to the training command (see the profiling guide for other workers):

.. code-block:: text

   global_profiler.tool=npu \
   global_profiler.steps=[1] \
   actor_rollout_ref.actor.profiler.tool=npu \
   actor_rollout_ref.actor.profiler.enable=true \
   actor_rollout_ref.actor.profiler.all_ranks=true \
   actor_rollout_ref.actor.profiler.save_path=/path/to/output \
   actor_rollout_ref.actor.profiler.tool_config.npu.discrete=true \
   'actor_rollout_ref.actor.profiler.tool_config.npu.contents=[npu,cpu]' \
   actor_rollout_ref.actor.profiler.tool_config.npu.level=level1 \
   actor_rollout_ref.actor.profiler.tool_config.npu.analysis=true

Q3: How do I troubleshoot NPU training failures?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Troubleshooting steps**:

1. Check environment variable configuration
2. Verify device visibility
3. Check CANN version compatibility
4. Review the specific error messages in the logs
5. Reproduce the issue with a minimal example

**Enable verbose logging**:

.. code-block:: bash

   # verl framework logs
   export VERL_LOGGING_LEVEL=DEBUG

   # Ascend NPU logs (0=DEBUG, 1=INFO, 2=WARNING, 3=ERROR)
   export ASCEND_GLOBAL_LOG_LEVEL=0
   export ASCEND_SLOG_PRINT_TO_STDOUT=1

   # HCCL communication logs
   export HCCL_DEBUG=INFO

Common Error Messages
---------------------

Q4: "torch_npu detected, but NPU device is not available or visible"
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause**: The NPU driver is not installed correctly, or the device is not visible.

**Solution**: Check the driver installation status and the ``ASCEND_RT_VISIBLE_DEVICES`` setting.

Q5: "KeyError: decoder.layers.0.self_attention.q_layernorm.weight"
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause**: MindSpeed version is too old.

**Solution**: Switch MindSpeed to ``2.3.0_core_r0.12.1``.

Q6: "AssertionError: Weight ... is too large to fit in the bucket"
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Symptom**: The following error occurs during weight synchronization in distributed training:

.. code-block:: text

   AssertionError: Weight model.embed_tokens.weight(torch.Size([151936, 4096]), torch.float32) is too large to fit in the bucket.
   Please increase rollout.update_weights_bucket_megabytes(2048 MB).

**Cause**: The size of a weight tensor exceeds the default capacity (2048 MB) of the weight-transfer bucket. In verl, model weights are transferred in chunks through buckets (buffers). When a single weight tensor is larger than the bucket size, the assertion check fails.

**How to compute the weight size**:

The memory footprint (in bytes) of a weight tensor = the product of all dimension sizes × the number of bytes per element.

The number of bytes for each data type is:

- ``torch.float32`` → 4 bytes
- ``torch.float16`` / ``torch.bfloat16`` → 2 bytes
- ``torch.int8`` → 1 byte

Taking ``model.embed_tokens.weight`` from this example:

.. code-block:: text

   Tensor shape: torch.Size([151936, 4096])
   Data type: torch.float32 (4 bytes)
   Weight size = 151936 × 4096 × 4 = 2,489,319,424 bytes ≈ 2374 MB

   Default bucket size = 2048 MB < 2374 MB → assertion failure triggered

**Solution**: Increase the ``update_weights_bucket_megabytes`` parameter when starting training so that the bucket capacity is larger than the memory footprint of the largest weight tensor:

.. code-block:: text

   actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096

**Recommendations for choosing the parameter value**:

1. **Compute the memory footprint of the largest weight tensor in the model**: Iterate over all model parameters, find the one with the largest ``nbytes``, and convert it to MB (divide by 1024²).

2. **Round up to the next power of two**: For easier memory allocation and management, round the result up to the nearest power of two (for example, 2048, 4096, 8192). For example, if the largest weight is 2374 MB, choose 4096 MB.

3. **Leave an appropriate margin**: Considering memory alignment and runtime overhead, the bucket size should be at least 1.2–1.5× the size of the largest weight, then rounded up to the next power of two.

4. **Be aware of memory limits**: The bucket size directly affects the memory usage of worker nodes. Setting it too large will cause OOM. Choose the smallest value that still satisfies the weight-transfer requirement.

**Recommended values for common models**:

.. list-table::
   :header-rows: 1

   * - Model Size
     - Typical Largest Weight Shape
     - Recommended Bucket Size
   * - 7B (Qwen2, and so on)
     - [151936, 4096] float32
     - 4096 MB
   * - 14B
     - [152064, 5120] float32
     - 4096 MB
   * - 72B
     - [152064, 8192] float32
     - 8192 MB

Q7: Checkpoint files are missing on non-shared storage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause**: Every rank must be able to read the checkpoint metadata and the shards
needed to restore its state. A checkpoint distributed over node-local directories
is not automatically a complete checkpoint on every node.

The current Megatron checkpoint layout includes:

.. code-block:: text

   /path/to/ckpt/
   ├── ckpt_contents.json
   ├── transformer_config.json   # when extra is saved
   ├── model/dist_ckpt/          # when model shards are saved
   ├── optimizer/dist_ckpt/      # when optimizer state is saved
   └── extra/dist_ckpt/          # when extra state is saved

Read ``ckpt_contents.json`` to locate the saved contents. Megatron manages
``.metadata`` and other distributed-checkpoint metadata inside the relevant
``dist_ckpt/`` subdirectories; do not assume that they live at the checkpoint root.
HF model exports, when enabled, are under ``model/huggingface/``.

**Solution**: Prefer shared storage accessible at the same path on all nodes.
For node-local storage, collect all required shards from the saving nodes and
synchronize the complete checkpoint tree, including the manifest, transformer
configuration (when present), and each saved subtree's metadata. Copying only
root-level metadata files is insufficient. Wait for checkpoint saving to finish
before synchronizing, and repeat this after each save.

See `Checkpoint management <../../../advance/checkpoint.rst>`_ for the layout and
legacy-checkpoint migration instructions.

References
----------

- `Ascend Performance Tuning Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/dev_guide/performance/perf_tuning_on_ascend.html>`_
- `Ascend Quick Start Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/quick_start.html>`_
- `NPU-CI Contribution Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/contribution_guide/ascend_ci_guide.html>`_
- Ascend NPU documentation: https://www.hiascend.com/en/document
- CANN toolkit documentation: https://www.hiascend.com/eng/cann

Getting More Help
-----------------

If the above FAQ does not resolve your issue:

1. Review the complete error log
2. Search for similar issues in GitHub Issues
3. Provide detailed error information and environment configuration
4. Provide a minimal reproducible example
