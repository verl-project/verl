Adding Step5 support
====================

Last updated: 12/2/2026.

This guide describes the Step5 multimodal MoE integration using the
:doc:`FSDP-Turbo backend <fsdp_turbo_backend>` for actor training and
colocated vLLM-Ascend for rollout generation.

Prerequisites
-------------

Use an FSDPTurbo installation that provides ``fsdp_turbo.models.step.step5``
(Step5 model, FSDP/EP sharding plan, and ``Step5Processor``).

Multimodal actor configuration
------------------------------

Select ``Step5HFModelConfig`` so FSDP-Turbo validates the Step5 sharding/EP
plan, constructs the model on rank zero (meta device on other ranks), preserves
Step5's FP32 normalization and sparse-indexer parameters during BF16 loading,
and exports gathered weights under Hugging Face checkpoint names for colocated
vLLM rollout sync:

.. code-block:: bash

   actor_rollout_ref.actor.strategy=fsdp_turbo
   actor_rollout_ref.model._target_=verl.workers.engine.fsdp.models.step5.Step5HFModelConfig
   actor_rollout_ref.model.use_remove_padding=True
   actor_rollout_ref.actor.fsdp_config.model_dtype=fp32

Key notes:

* Use standard logits with Ulysses sequence parallel size 1.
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

See ``examples/ascend_extras/grpo_trainer/run_step5_fsdp_turbo.sh`` for a
complete 8-NPU GRPO launch script:

.. code-block:: bash

   export MODEL_PATH=/path/to/Step5
   export TRAIN_FILE=/path/to/train.parquet
   export VAL_FILE=/path/to/val.parquet
   bash examples/ascend_extras/grpo_trainer/run_step5_fsdp_turbo.sh
