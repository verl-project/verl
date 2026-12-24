Adding Step5 support
====================

Last updated: 12/24/2026.

This guide describes the Step5 multimodal MoE integration using the
:doc:`FSDP-Turbo backend <fsdp_turbo_backend>` for actor training and
colocated vLLM-Ascend for rollout generation.

Prerequisites
-------------

The recipe requires the ``model.external_lib`` registration hook
(`#9438 <https://github.com/verl-project/verl/pull/9438>`_).

Use the same FSDPTurbo checkout on all Ray nodes. Include Step5 registration
(`!638 <https://gitcode.com/Ascend/FSDPTurbo/merge_requests/638>`_),
the Step5 ``from_pretrained_for_fsdp`` and ``load_sharded_hf_weights`` methods,
per-module FSDP mixed precision
(`!523 <https://gitcode.com/Ascend/FSDPTurbo/merge_requests/523>`_) and the
AdamW ``pin_memory`` option
(`!551 <https://gitcode.com/Ascend/FSDPTurbo/merge_requests/551>`_).

Multimodal actor configuration
------------------------------

The default ``HFModelConfig`` invokes the trusted registration function before
loading the tokenizer, processor and model configuration. Repeating registration
restores the local Transformers mappings if another library has changed them.
Keep the default model config class for both the trainer and the rollout server.

The actor keeps the expanded token sequence and requests image tensors without
decoding generated text when the processor declares
``image_inputs_independent_of_text=True``. For image-only media, the vLLM server
budgets against the expanded length, then calls ``collapse_image_tokens`` to
restore one placeholder per image. Processors without these capabilities keep
their existing input and token handling.

.. code-block:: bash

   actor_rollout_ref.actor.strategy=fsdp_turbo
   actor_rollout_ref.model.external_lib=fsdp_turbo.models.step.step5:register_step5_hf
   actor_rollout_ref.model.use_remove_padding=True
   actor_rollout_ref.model.use_fused_kernels=False
   actor_rollout_ref.model.use_liger=False
   +actor_rollout_ref.model.override_config.attn_implementation=eager
   actor_rollout_ref.actor.fsdp_config.model_dtype=fp32

* Use standard logits with Ulysses sequence parallel size 1. FSDPTurbo selects
  attention kernels through ``text_config.ops``.
* For full fine-tuning, each rank builds the model on meta and loads its local
  weights after sharding. For LoRA, the engine loads the base weights before
  wrapping the model with adapters.
* The model streams HF weights for rollout sync, preserving the FP32 policy of
  normalization and sparse-indexer parameters.
* For batches that mix text, overview images, and high-resolution crops across
  ranks, keep the vision tower and projector in the root FSDP unit so their
  all-gathers do not depend on per-rank image counts.
* Bucketed base-weight sync into vLLM skips per-bucket completeness checks
  automatically, so Step5's fused QKV/indexer projections can span transport
  buckets with the default ``vllm`` rollout config. When shared memory is used,
  size ``actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes``
  to fit the largest exported tensor.

Rollout router replay (R3)
--------------------------

For single-turn Step5 rollouts with padded or packed TND
(``use_remove_padding=True``) actor inputs and sequence parallel size 1, enable
R3 to reuse rollout expert selections during log-probability computation and
policy updates (the actor still computes its own router weights). With the
Ascend-verified vLLM revision ``ba15685``, enable prefix caching so the
auxiliary output connector can restore expert selections for prompt tokens
served from the prefix cache:

.. code-block:: bash

   actor_rollout_ref.rollout.enable_rollout_routing_replay=true
   actor_rollout_ref.rollout.enable_prefix_caching=true
   +actor_rollout_ref.actor.fsdp_config.router_replay.mode=R3

Runnable example
----------------

See ``examples/ascend_extras/gspo_trainer/run_step5_fsdp_turbo.sh`` for a
GSPO on 8 nodes with 8 NPUs per node. The example uses the GRPO advantage
estimator with sequence-level GSPO loss. Set ``EP_DISPATCHER=deepep`` to use
DeepEP when available.

.. code-block:: bash

   export FSDPTURBO_ROOT=/path/to/FSDPTurbo
   export MODEL_PATH=/path/to/Step5
   export TRAIN_FILE=/path/to/train.parquet
   export TEST_FILE=/path/to/val.parquet
   bash examples/ascend_extras/gspo_trainer/run_step5_fsdp_turbo.sh
