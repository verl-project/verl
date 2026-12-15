Ascend Performance Tuning Guide
====================================

Last updated:  11/17/2026.

Before trying the following operators, follow the `Running Environment Prerequisites <../../get_start/install_guidance.rst>`_ to install the matching torch/torch_npu, map the driver and CANN libraries in the container, and load the environment. An old checkout may not contain the current ``npu_patch.py`` implementation. API references are version-dependent. Use the manual that matches the installed stack. When offline, copy the manual or source code for that version.

Author: `Xiaobo Hu <https://github.com/tardis-key>`_, `Haozhe Li <https://github.com/ZLiao097>`_

The performance tuning methods described in `Perf Tuning <https://github.com/verl-project/verl/blob/main/docs/perf/perf_tuning.rst>`_ are also applicable to Ascend devices. This document focuses on Ascend-specific tuning methods, including fused operator optimization, specific hardware configurations, and Ascend-friendly features.

Fused operators
--------------------------

List of common fused operators
**********************************

The optimization principle of fused operators is to fuse the computation of multiple operators into a single operator through mathematically equivalent substitution. This reduces redundant computation and the number of dispatches, thereby improving performance. Several typical NPU fused operators are listed below. Currently, all of them have been replaced in npu_patch.py for the Qwen2 and Qwen3 series models.

For all fused operators currently used in verl, refer to `npu_patch.py <https://github.com/verl-project/verl/blob/main/verl/workers/engine/fsdp/models/npu_patch.py>`_

Matrix Computation-Communication operator fusion (MC2) 
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
MC2 is a general term for a series of computation-communication fusion operators in CANN. These operators fuse originally serial communication and computation operations together. They optimize performance through internal splitting and pipeline parallel execution.

In vLLM-Ascend ``releases/v0.30.0``, the ``enable_prefill_mc2``, ``enable_fused_mc2``, and ``mc2_comm_alg`` are all top-level keys for ``--additional-config``. For example, adding ``--additional-config '{"enable_prefill_mc2": true}'`` to the ``vllm serve`` command enables prefill MC2. The definitions of the keys are in ``vllm_ascend/ascend_config.py``. The ``VLLM_ASCEND_ENABLE_MATMUL_ALLREDUCE`` environment variable and the ``torch_npu.npu_mm_all_reduce_base`` path used in v0.13.0 are removed in v0.30.0.

`RotaryMul&RotaryMulGrad <https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_rotary_mul.md>`_
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

torch_npu API: ``torch_npu.npu_rotary_mul(x, r1, r2)``

Parameter description:

- x: A required four-dimensional Tensor, passed in as q or k, with common shapes of ``[B, N, S, D]``, ``[B, S, N, D]``, or ``[S, B, N, D]``.

- r1: A required four-dimensional Tensor representing the cosine value, with common shapes ``[1, 1, S, D]``, ``[1, S, 1, D]``, or ``[S, 1, 1, D]``.

- r2: A required four-dimensional Tensor representing sine values, with common shapes of ``[1, 1, S, D]``, ``[1, S, 1, D]``, or ``[S, 1, 1, D]``.

`RmsNorm&RmsNormGrad <https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/(beta)torch_npu-npu_rms_norm.md>`_
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

torch_npu interface: ``torch_npu.npu_rms_norm(self, gamma, epsilon=1e-06) -> (Tensor, Tensor)`` 
Parameter description:

- self: Tensor type, with the shape supporting 1 to 8 dimensions.

- gamma: Tensor type, usually weight. The shape must match the last few dimensions of self.

- epsilon: Float data type, used to prevent division by zero errors.

Output description:

- The first output is a Tensor, which is the final output y of the calculation formula.

- The second output is a Tensor, which is the intermediate result rstd of rms_norm and is used for backward computation.

`SwiGLU <https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/(beta)torch_npu-npu_swiglu.md>`_
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

torch_npu API: ``torch_npu.npu_swiglu(Tensor self, int dim=-1) -> (Tensor)``

Parameter description:

- self: Tensor type, with the shape supporting 1 to 8 dimensions.

- dim: Int type, default is -1.

Output description:

- The output is a Tensor, which is the final output y of the calculation formula.

`GroupMatMul <https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_grouped_matmul.md>`_
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Function prototype:

.. code:: python

    def npu_grouped_matmul(
        x, 
        weight, 
        *, 
        bias=None, 
        scale=None, 
        offset=None, 
        antiquant_scale=None, 
        antiquant_offset=None, 
        per_token_scale=None, 
        group_list=None, 
        activation_input=None, 
        activation_quant_scale=None, 
        activation_quant_offset=None, 
        split_item=0, group_type=None, 
        group_list_type=0, 
        act_type=0, 
        output_dtype=None, 
        tuning_config=None
    ) -> List[Tensor]:
        ...

For detailed usage instructions, see the document link in the title.

Using fused operators in the FSDP backend
*****************************************

In the ``verl/workers/engine/fsdp/models/npu_patch.py`` file, the available fused operators have been replaced through patches and can be used by default. However, when ``actor_rollout_ref.model.use_liger=True`` or FSDP uses the ``fsdp_turbo`` strategy, these NPU patches are not applied. You must disable these two options for the patches to take effect.

Using fused operators in the Megatron backend
*********************************************

Megatron's fused operators are integrated in MindSpeed, and you need to add specific parameters to enable them:

1. **Flash Attention (must be enabled)**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True

2. **RotaryMul**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.apply_rope_fusion=True
       +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rotary_pos_emb=True

3. **RMSNorm**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rmsnorm=True

4. **GroupMatMul**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm=True

5. **SwiGLU**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu=True

6. **Permute/Unpermute**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_moe_token_permute_and_unpermute=True

7. **MC2**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.use_ascend_mc2=True

Ascend General Configuration
----------------------------

`Operator Dispatch <https://www.hiascend.com/en-sg/document/detail/en/Pytorch/latest/apiref/ENV/docs/en/api/environment_variable/op_execution/TASK_QUEUE_ENABLE.md>`_
************************************************************************************************************************************************************************************************************

You can configure the task_queue operator dispatch queue optimization level using ``TASK_QUEUE_ENABLE``. The default is Level 1 optimization. This configuration reduces the Host dispatch time and can alleviate the overall excessive free time issue caused by dispatch.

.. image:: https://raw.githubusercontent.com/verl-project/verl-data/main/images/ascend/perf_tuning_task_queue.png
    :width: 500px

Level 0 : Dispatch pipeline optimization is not enabled.

Level 1 : Divides the operator dispatch task into two stages. It places a part of the tasks (mainly aclnn operator calls) on the newly added second-level pipeline. The first- and second-level pipelines pass tasks through an operator queue and run in parallel. This reduces the overall dispatch time through partial masking and improves end-to-end performance.

Level 2 : Based on Level 1 optimization, this level further balances the task load of the first-level and second-level pipelines. It mainly migrates workspace-related tasks to the second-level pipeline, achieving a better masking effect and greater performance gains. This configuration takes effect only in binary scenarios. The recommended configuration value is Level 2 optimization.

`Communication algorithm orchestration expansion <https://www.hiascend.com/document/detail/en/canncommercial/850/maintenref/envvar/envref_07_0096.html>`_
************************************************************************************************************************************************************************************************************
Use the environment variable ``HCCL_OP_EXPANSION_MODE=AIV`` to configure the orchestration expansion location for communication algorithms. The supported values are as follows:

- **AI_CPU:** Indicates that the orchestration and expansion location of the communication algorithm is on the AI CPU on the device side. The device side automatically selects the corresponding scheduler based on the hardware model.

- **AIV:** indicates that the communication algorithm is orchestrated and expanded on the Vector Core on the Device side, and execution also occurs on the Vector Core.

- **HOST:** Indicates that the communication algorithm is orchestrated and expanded on the host-side CPU. The device side automatically selects the corresponding scheduler based on the hardware model.

- **HOST_TS:** Indicates that the orchestration and expansion location of the communication algorithm is the CPU on the Host side. The Host sends tasks to the Task Scheduler on the Device, and the Task Scheduler schedules and executes the tasks.

Inference phase tuning
--------------------------

Chunked Prefill in V1
***************************

The current version of VLLM has VLLM V1 enabled by default. Use the following configuration to enable Chunked Prefill:

.. code-block:: text

    actor_rollout_ref.rollout.enable_chunked_prefill=True

For the principle, refer to `the official VLLM documentation <https://docs.vllm.ai/en/latest/configuration/optimization/#chunked-prefill>`_.

Graph Mode
***************************

Similar to CUDA, the NPU enables **ACL Graph** through the following configuration:

.. code-block:: text

    actor_rollout_ref.rollout.enforce_eager=False

.. note::
    ACL Graph and ``taskqueue Level 2`` conflict in principle, and **you cannot enable both at the same time**.

Training Phase Tuning
--------------------------

FSDP
**********************************

.. csv-table::
   :header: "FSDP", "Description"
   :widths: 30, 60

   SHARD_GRAD_OP,Shard gradients and optimizer (Zero-2)
   "HYBRID_SHARD","Shard weights, gradients, and optimizer (Zero-3)"
   "2D device_mesh+HYBRID_SHARD","Also known as HSDP (FSDP+DDP). For example, if device_mesh=[2,8], every 8 ranks form an FSDP group. FSDP sharding is performed within the group. There are two groups in total. DDP is performed between the two groups, and gradients are synchronized through allreduce."
   "2D device_mesh+HYBRID_SHARD_ZERO2","Zero2 version of HSDP"
   NO_SHARD,DDP

FSDP does not support Zero-1. VeRL determines the device mesh value based on the number of devices and ``actor_rollout_ref.actor.fsdp_config.fsdp_size``, and uses Zero-3 for sharding by default. If the model is small (less than 7B is recommended), set the parameter ``actor_rollout_ref.actor.fsdp_config.reshard_after_forward`` to ``False`` to use Zero-2 on FSDP/FSDP2 for performance optimization.

Megatron
**********************************

For large models, using Megatron as the training backend enables more flexible performance tuning.

When the device memory under DP parallelism cannot accommodate the model, enable TP first to split the model weights. If the model is still too large, enable PP for further splitting. If the sequence is too long and causes excessive activations, enable CP and SP for optimization. In MoE models, additionally enable EP to control expert splitting. If the experts are too small, enable ETP to avoid splitting the MoE part with TP. This distributes multiple complete experts across DP and TP instead.

TP, PP, EP, and ETP are used in the same way as in Megatron. The method to enable CP and SP on the NPU is as follows:

- SP: ``Sequence Parallel`` further improves computing efficiency based on Tensor Parallel. It is a parallel computing method that splits the sequence dimension of input data. On the NPU, you can call SP through MindSpeed:
  ::

      +actor_rollout_ref.actor.megatron.override_transformer_config.sequence_parallel=True

- CP: ``Context Parallel`` is a method for processing neural network activations in parallel across multiple GPUs/NPUs. It achieves this by partitioning the input tensor along the sequence dimension. On NPUs, you invoke CP using MindSpeed (both parameters must be added simultaneously):
  ::

      actor_rollout_ref.actor.megatron.context_parallel_size=2
      +actor_rollout_ref.actor.megatron.override_transformer_config.context_parallel_size=2

Megatron-distributed optimizer
**********************************

When dealing with larger models, you typically need to shard the optimizer across each device within a DP domain to save device memory. To enable the distributed optimizer on the NPU using the Megatron backend:

::

    actor_rollout_ref.actor.megatron.use_distributed_optimizer=True
