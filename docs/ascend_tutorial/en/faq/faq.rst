NPU frequently asked questions
==============================

Last updated: 11/17/2026.

This document summarizes common issues and solutions that you may encounter when running VERL training and inference on an NPU.

Environment configuration issues
--------------------------------

Q1: What should I do if the NPU device is not visible?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Symptom**: torch_npu.npu.is_available() returns False

**Solution**:

.. code-block:: bash

   # Check device visibility
   echo $ASCEND_RT_VISIBLE_DEVICES

   # Set visible devices and disable automatic Ray settings
   export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
   export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1

   # Check the driver status
   npu-smi info

Debugging and diagnostics
-------------------------

Q2: How do I enable NPU performance profiling?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Append the following Hydra configuration overrides to the training command. For the configuration of other workers, refer to the performance collection guide:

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

1. Check the environment variable configuration.
2. Verify the device visibility.
3. Check the CANN version compatibility.
4. View the specific error messages in the logs.
5. Use a minimal sample to reproduce the issue.

**Enable verbose logging**:

.. code-block:: bash

   # VERL framework logs
   export VERL_LOGGING_LEVEL=DEBUG

   # Ascend NPU log level (0=DEBUG, 1=INFO, 2=WARNING, 3=ERROR)
   export ASCEND_GLOBAL_LOG_LEVEL=0
   export ASCEND_SLOG_PRINT_TO_STDOUT=1

   # HCCL communication log
   export HCCL_DEBUG=INFO

Common error messages
---------------------

Q4： "torch_npu detected, but NPU device is not available or visible"
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause**: The NPU driver is not installed correctly or the device is not visible.

**Solution**: Check the driver installation status and the ASCEND_RT_VISIBLE_DEVICES setting

Q5： "KeyError: decoder.layers.0.self_attention.q_layernorm.weight"
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause**: The MindSpeed version is too low.

**Solution**: Switch MindSpeed to version ``26.2.0_core_r0.18.0`` (that is, core_r0.18.0) supported by the installation guide for this branch. This error requires a new version of MindSpeed that includes q_layernorm. The old version core_r0.12.1 is not supported by the current dependency matrix.

Q6： "AssertionError: Weight ... is too large to fit in the bucket"
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Symptom**: During weight synchronization in distributed training, the following error occurs:

.. code-block:: text

   AssertionError: Weight model.embed_tokens.weight(torch.Size([151936, 4096]), torch.float32) is too large to fit in the bucket.
   Please increase rollout.update_weights_bucket_megabytes(2048 MB).

**Cause**: The size of a model weight tensor exceeds the default capacity of the weight transmission bucket (2048 MB). In the verl framework, model weights are transmitted in chunks through a bucket (buffer). When a single weight tensor exceeds the bucket size, the assertion check fails.

**Weight size calculation method**:

The memory usage (in bytes) of a weight tensor = the product of the dimension sizes × the number of bytes per element

The number of bytes corresponding to the data type is:

- ``torch.float32`` → 4 bytes
- ``torch.float16`` / ``torch.bfloat16`` → 2 bytes
- ``torch.int8`` → 1 byte

Take ``model.embed_tokens.weight`` in this example as an example:

.. code-block:: text

   Tensor shape: torch.Size([151936, 4096])
   Data type: torch.float32 (4 bytes)
   Weight size = 151936 × 4096 × 4 = 2,489,319,424 bytes ≈ 2374 MB

   Default bucket size = 2048 MB < 2374 MB → triggers an assertion failure

**Solution**: Add the ``update_weights_bucket_megabytes`` parameter when starting training to ensure the bucket capacity is larger than the memory usage of the largest weight tensor:

.. code-block:: text

   actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096

**Recommended parameter values**:

1. **Calculate the memory usage of the largest weight tensor in the model**: Iterate through all model parameters, find the one with the largest ``nbytes``, and convert it to MB (divide by 1024²).

2. **Round up to a power of 2**: To facilitate memory allocation and management, we recommend rounding the calculation result up to the nearest power of 2 (such as 2048, 4096, 8192, and so on). For example, if the maximum weight is 2374 MB, use 4096 MB.

3. **Reserve an appropriate margin**: To account for memory alignment and runtime overhead, set the bucket size to at least 1.2 to 1.5 times the maximum weight size, and round it up to the nearest power of 2.

4. **Note memory limits**: The bucket size directly affects the memory usage of worker nodes. Setting it too large causes OOM. Choose a smaller value while still meeting the weight transmission requirements.

**Recommended values for common models**:

.. list-table::
   :header-rows: 1

   * - Model size
     - Typical maximum weight shape
     - Recommended bucket size
   * - 7B (Qwen2 and so on)
     - [151936, 4096] float32
     - 4096 MB
   * - 14B
     - [152064, 5120] float32
     - 4096 MB
   * - 72B
     - [152064, 8192] float32
     - 8192 MB

Q7: Missing checkpoint files in non-shared storage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Reason**: Each rank must be able to read the metadata and shards required to restore the state. Checkpoints saved in the local directories of each node
do not automatically become fully readable checkpoints on every node.

The current Megatron checkpoint directory structure includes:

.. code-block:: text

   /path/to/ckpt/
   ├── ckpt_contents.json
   ├── transformer_config.json   # Exists when saving extra
   ├── model/dist_ckpt/          # Exists when saving model shards
   ├── optimizer/dist_ckpt/      # Exists when saving optimizer state
   └── extra/dist_ckpt/          # Exists when saving extra state

First, read ``ckpt_contents.json`` to confirm the saved contents and paths. Megatron manages ``.metadata`` and other distributed checkpoint metadata in the corresponding ``dist_ckpt/``
subdirectory. Do not assume that these files are located in the checkpoint root directory.
When you enable HF weight export, the model files are located in ``model/huggingface/``.

**Solution**: Prefer shared storage that all nodes can access through the same path. When using node local storage, gather all necessary shards from the saving node
and synchronize the complete checkpoint directory tree, including the manifest, the transformer configuration when present,
and the metadata in each saved subdirectory. Copying only the root directory metadata is not sufficient to restore the checkpoint.
Wait for the saving to complete before synchronizing, and resynchronize after each save.

For the migration method of the directory structure and old checkpoints, refer to :doc:`Checkpoint Management </advance/checkpoint>`.

References
----------

- `Ascend Performance Tuning Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/dev_guide/performance/perf_tuning_on_ascend.html>`_
- `Ascend Quick Start Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/quick_start.html>`_
- `NPU-CI Addition Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/contribution_guide/ascend_ci_guide.html>`_
- Ascend NPU documentation: https://www.hiascend.com/document
- CANN toolkit documentation: https://www.hiascend.com/software/cann

Get more help
-------------

If the preceding FAQ does not resolve your issue, do the following:

1. Check the complete error logs.
2. Search for similar issues in GitHub Issues.
3. Provide detailed error information and the environment configuration.
4. Provide a minimal reproducible example.
